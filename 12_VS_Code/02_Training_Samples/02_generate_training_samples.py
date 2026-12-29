"""
Script 02: Spatially Stratified Training Sample Generation

Generates samples for:
1. Built-up
2. Vegetation
3. Water
4. Agricultural land
5. Barren land

IMPORTANT:
When external reference datasets are unavailable, labels are generated
using Landsat spectral indices and physical thresholds.

These are PSEUDO-LABELS, not independently verified ground truth.

Historical years: 2010, 2015, 2020
2025 imagery is deliberately excluded from historical training.
"""

import sys
import json
import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio

from shapely.geometry import Point
from rasterio.warp import reproject, Resampling

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from raster_utils import get_aligned_index_paths, read_feature_window, iter_windows


# ---------------------------------------------------------
# CLASS DEFINITIONS
# ---------------------------------------------------------

DEFAULT_EXTERNAL_REMAP = {
    10: 2,  # Tree cover -> Vegetation
    20: 2,  # Shrubland -> Vegetation
    30: 2,  # Grassland -> Vegetation
    40: 4,  # Cropland -> Agriculture
    50: 1,  # Built-up
    60: 5,  # Bare land
    80: 3,  # Water
    90: 3,  # Wetland -> Water

    1: 1,
    2: 2,
    3: 3,
    4: 4,
    5: 5,
}


# ---------------------------------------------------------
# REFERENCE DATASET LOADING
# ---------------------------------------------------------

def load_reference_label_grid(
    year: int,
    mb_path: Path,
    aligned_paths: Dict[str, Path],
    logger
) -> Tuple[np.ndarray, str]:

    with rasterio.open(mb_path) as ref:
        height = ref.height
        width = ref.width
        transform = ref.transform
        crs = ref.crs

    ref_ds = config.discover_reference_dataset(year)

    remap_file = config.DIRS["training"] / "reference_remap.json"

    remap = DEFAULT_EXTERNAL_REMAP.copy()

    if remap_file.exists():
        with open(remap_file, "r", encoding="utf-8") as f:
            user_remap = {
                int(k): int(v)
                for k, v in json.load(f).items()
            }

        remap.update(user_remap)

    # -----------------------------------------------------
    # OPTION A: EXTERNAL RASTER REFERENCE
    # -----------------------------------------------------

    if ref_ds is not None and ref_ds.exists():

        logger.info(
            f"[{year}] External reference detected: {ref_ds.name}"
        )

        if ref_ds.suffix.lower() in (".tif", ".tiff", ".vrt"):

            raw_ref = np.zeros(
                (height, width),
                dtype=np.int32
            )

            with rasterio.open(ref_ds) as src:

                reproject(
                    source=rasterio.band(src, 1),
                    destination=raw_ref,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=crs,
                    resampling=Resampling.nearest,
                    dst_nodata=0
                )

            mapped = np.zeros(
                (height, width),
                dtype=np.uint8
            )

            for src_code, dst_class in remap.items():

                if dst_class in config.CLASS_IDS:

                    mapped[
                        raw_ref == src_code
                    ] = dst_class

            return mapped, f"External_Raster:{ref_ds.name}"

        # -------------------------------------------------
        # OPTION B: EXTERNAL VECTOR REFERENCE
        # -------------------------------------------------

        elif ref_ds.suffix.lower() in (
            ".gpkg", ".shp", ".geojson"
        ):

            from rasterio.features import rasterize

            gdf = gpd.read_file(ref_ds)

            if gdf.crs != crs:
                gdf = gdf.to_crs(crs)

            class_col = next(
                (
                    c for c in [
                        "class_id",
                        "Class_ID",
                        "LULC",
                        "lulc",
                        "class",
                        "code",
                        "DN"
                    ]
                    if c in gdf.columns
                ),
                None
            )

            if class_col is None:

                raise ValueError(
                    f"No class ID field found in {ref_ds.name}"
                )

            shapes = []

            for geom, value in zip(
                gdf.geometry,
                gdf[class_col]
            ):

                if geom is None or geom.is_empty:
                    continue

                mapped_class = remap.get(
                    int(value),
                    0
                )

                if mapped_class in config.CLASS_IDS:

                    shapes.append(
                        (geom, mapped_class)
                    )

            mapped = rasterize(
                shapes=shapes,
                out_shape=(height, width),
                transform=transform,
                fill=0,
                dtype=np.uint8
            )

            return mapped, f"External_Vector:{ref_ds.name}"

    # -----------------------------------------------------
    # OPTION C: SPECTRAL PSEUDO-LABELS
    # -----------------------------------------------------

    logger.warning(
        f"[{year}] No external reference dataset found. "
        "Generating spectral pseudo-labels. "
        "These are NOT independently verified ground truth."
    )

    mapped = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    water_diagnostics = {
        "NDWI_candidates": 0,
        "NDVI_candidates": 0,
        "NIR_candidates": 0,
        "SWIR1_candidates": 0,
        "combined_water_candidates": 0
    }

    for win in iter_windows(
        height,
        width,
        config.BLOCK_SIZE
    ):

        feats, valid = read_feature_window(
            aligned_paths,
            win
        )

        if not np.any(valid):
            continue

        blue = feats[:, :, 0]
        green = feats[:, :, 1]
        red = feats[:, :, 2]
        nir = feats[:, :, 3]
        swir1 = feats[:, :, 4]
        swir2 = feats[:, :, 5]

        ndvi = feats[:, :, 6]
        ndwi = feats[:, :, 7]
        ndbi = feats[:, :, 8]

        # -------------------------------------------------
        # SURFACE REFLECTANCE NORMALIZATION
        # -------------------------------------------------

        # Correct Landsat Collection 2 Level-2 scaling
        SCALE_FACTOR = 0.0000275
        ADD_OFFSET = -0.2

        b_n = blue * SCALE_FACTOR + ADD_OFFSET
        g_n = green * SCALE_FACTOR + ADD_OFFSET
        r_n = red * SCALE_FACTOR + ADD_OFFSET
        nir_n = nir * SCALE_FACTOR + ADD_OFFSET
        s1_n = swir1 * SCALE_FACTOR + ADD_OFFSET
        s2_n = swir2 * SCALE_FACTOR + ADD_OFFSET

        block_lbl = np.zeros(
            (win.height, win.width),
            dtype=np.uint8
        )

        # -------------------------------------------------
        # CLASS 3: WATER
        # -------------------------------------------------
        #
        # Initial candidate conditions are deliberately
        # less restrictive than the previous version.
        #
        # This is a candidate mask, NOT proof of water.
        # Shadows and dark surfaces may also be detected.
        # -------------------------------------------------

        water_ndwi = (
            valid
            & (ndwi > 0.10)
        )

        water_ndvi = (
            valid
            & (ndvi < 0.15)
        )

        water_nir = (
            valid
            & (nir_n < 0.15)
        )

        water_swir = (
            valid
            & (s1_n < 0.12)
        )

        water_mask = (
            water_ndwi
            & water_ndvi
            & water_nir
            & water_swir
        )

        water_diagnostics["NDWI_candidates"] += int(
            np.count_nonzero(water_ndwi)
        )

        water_diagnostics["NDVI_candidates"] += int(
            np.count_nonzero(water_ndvi)
        )

        water_diagnostics["NIR_candidates"] += int(
            np.count_nonzero(water_nir)
        )

        water_diagnostics["SWIR1_candidates"] += int(
            np.count_nonzero(water_swir)
        )

        water_diagnostics["combined_water_candidates"] += int(
            np.count_nonzero(water_mask)
        )

        # -------------------------------------------------
        # CLASS 1: BUILT-UP
        # -------------------------------------------------

        builtup_mask = (
            valid
            & (~water_mask)
            & (ndbi > 0.06)
            & (ndvi < 0.22)
            & (ndwi < -0.05)
            & (s1_n > 0.14)
        )

        # -------------------------------------------------
        # CLASS 2: VEGETATION
        # -------------------------------------------------

        veg_mask = (
            valid
            & (~water_mask)
            & (~builtup_mask)
            & (ndvi > 0.52)
            & (ndbi < -0.12)
            & (ndwi < -0.15)
        )

        # -------------------------------------------------
        # CLASS 4: AGRICULTURAL LAND
        # -------------------------------------------------

        agri_mask = (
            valid
            & (~water_mask)
            & (~builtup_mask)
            & (~veg_mask)
            & (ndvi >= 0.30)
            & (ndvi <= 0.46)
            & (ndbi < -0.04)
            & (ndwi < -0.10)
        )

        # -------------------------------------------------
        # CLASS 5: BARREN LAND
        # -------------------------------------------------

        barren_mask = (
            valid
            & (~water_mask)
            & (~builtup_mask)
            & (~veg_mask)
            & (~agri_mask)
            & (ndvi >= 0.04)
            & (ndvi <= 0.20)
            & (ndbi >= -0.06)
            & (ndbi <= 0.03)
            & (ndwi < -0.08)
            & (r_n > 0.11)
        )

        # -------------------------------------------------
        # ASSIGN CLASS LABELS
        # -------------------------------------------------

        block_lbl[water_mask] = 3
        block_lbl[builtup_mask] = 1
        block_lbl[veg_mask] = 2
        block_lbl[agri_mask] = 4
        block_lbl[barren_mask] = 5

        r0 = win.row_off
        c0 = win.col_off

        mapped[
            r0:r0 + win.height,
            c0:c0 + win.width
        ] = block_lbl

    logger.info(
        f"[{year}] WATER DIAGNOSTICS: {water_diagnostics}"
    )

    return mapped, "Biophysical_Spectral_PseudoLabels"


# ---------------------------------------------------------
# MINIMUM DISTANCE SAMPLING
# ---------------------------------------------------------

def enforce_minimum_distance_sampling(
    rows,
    cols,
    n_target,
    min_dist_px,
    rng
):

    if len(rows) == 0:

        return (
            np.array([], dtype=int),
            np.array([], dtype=int)
        )

    perm = rng.permutation(len(rows))

    rows_shuffled = rows[perm]
    cols_shuffled = cols[perm]

    selected_r = []
    selected_c = []

    min_dist_sq = min_dist_px ** 2

    cell_size = max(
        1,
        int(np.ceil(min_dist_px))
    )

    occupied_cells = {}

    for r, c in zip(
        rows_shuffled,
        cols_shuffled
    ):

        gx = int(r // cell_size)
        gy = int(c // cell_size)

        too_close = False

        for dx in (-1, 0, 1):

            for dy in (-1, 0, 1):

                nearby = occupied_cells.get(
                    (gx + dx, gy + dy),
                    []
                )

                for pr, pc in nearby:

                    distance_sq = (
                        (r - pr) ** 2
                        + (c - pc) ** 2
                    )

                    if distance_sq < min_dist_sq:

                        too_close = True
                        break

                if too_close:
                    break

            if too_close:
                break

        if not too_close:

            selected_r.append(int(r))
            selected_c.append(int(c))

            occupied_cells.setdefault(
                (gx, gy),
                []
            ).append(
                (int(r), int(c))
            )

            if len(selected_r) >= n_target:
                break

    return (
        np.array(selected_r, dtype=int),
        np.array(selected_c, dtype=int)
    )


# ---------------------------------------------------------
# GENERATE SAMPLES FOR ONE YEAR
# ---------------------------------------------------------

def generate_samples_for_year(
    year,
    rng,
    logger
):

    logger.info(
        f"Starting sample generation for {year}"
    )

    aligned_paths = get_aligned_index_paths(
        year,
        logger
    )

    mb_path = aligned_paths["multiband"]

    label_grid, source_desc = load_reference_label_grid(
        year,
        mb_path,
        aligned_paths,
        logger
    )

    min_dist_px = (
        config.MIN_SAMPLE_DISTANCE_M
        / config.TARGET_RESOLUTION
    )

    with rasterio.open(mb_path) as src:

        transform = src.transform
        crs = src.crs

    records = []

    for cid in config.CLASS_IDS:

        cname = config.LULC_CLASSES[cid]

        cand_r, cand_c = np.where(
            label_grid == cid
        )

        logger.info(
            f"[{year}] Class {cid} ({cname}): "
            f"{len(cand_r):,} candidate pixels."
        )

        if len(cand_r) == 0:

            logger.warning(
                f"[{year}] No candidates for {cname}."
            )

            continue

        sel_r, sel_c = enforce_minimum_distance_sampling(
            cand_r,
            cand_c,
            config.SAMPLES_PER_CLASS,
            min_dist_px,
            rng
        )

        logger.info(
            f"[{year}] Class {cname}: "
            f"{len(sel_r)} samples selected."
        )

        xs, ys = rasterio.transform.xy(
            transform,
            sel_r,
            sel_c,
            offset="center"
        )

        for r, c, x, y in zip(
            sel_r,
            sel_c,
            xs,
            ys
        ):

            block_x = int(
                np.floor(
                    x / config.SPATIAL_BLOCK_SIZE_M
                )
            )

            block_y = int(
                np.floor(
                    y / config.SPATIAL_BLOCK_SIZE_M
                )
            )

            spatial_block = (
                f"B_{block_x}_{block_y}"
            )

            records.append({

                "sample_id": (
                    f"{year}_C{cid}_{len(records)+1:05d}"
                ),

                "year": year,

                "class_id": int(cid),

                "class_name": cname,

                "row": int(r),

                "col": int(c),

                "easting": float(x),

                "northing": float(y),

                "spatial_block": spatial_block,

                "label_source": source_desc,

                "geometry": Point(
                    float(x),
                    float(y)
                )
            })

    if len(records) == 0:

        raise RuntimeError(
            f"No samples generated for {year}."
        )

    gdf = gpd.GeoDataFrame(
        records,
        crs=crs
    )

    # -----------------------------------------------------
    # SPATIAL TRAIN / VALIDATION SPLIT
    # -----------------------------------------------------

    gdf["split"] = "train"

    for cid in config.CLASS_IDS:

        sub = gdf[
            gdf["class_id"] == cid
        ]

        if len(sub) == 0:
            continue

        unique_blocks = sub[
            "spatial_block"
        ].unique()

        if len(unique_blocks) > 1:

            shuffled_blocks = rng.permutation(
                unique_blocks
            )

            n_train_blocks = max(
                1,
                int(
                    round(
                        len(shuffled_blocks)
                        * config.TRAIN_SPLIT_RATIO
                    )
                )
            )

            train_blocks = set(
                shuffled_blocks[:n_train_blocks]
            )

            val_mask = (
                (gdf["class_id"] == cid)
                & (~gdf["spatial_block"].isin(train_blocks))
            )

            gdf.loc[
                val_mask,
                "split"
            ] = "validation"

        else:

            logger.warning(
                f"[{year}] Class {cid} occupies only one "
                "spatial block. Spatial validation is unavailable "
                "for this class."
            )

            idx = sub.index.to_numpy()

            perm_idx = rng.permutation(idx)

            n_train = int(
                round(
                    len(perm_idx)
                    * config.TRAIN_SPLIT_RATIO
                )
            )

            gdf.loc[
                perm_idx[n_train:],
                "split"
            ] = "validation"

    return gdf


# ---------------------------------------------------------
# SAVE OUTPUTS
# ---------------------------------------------------------

def save_year_outputs(
    gdf,
    year,
    logger
):

    training_dir = config.DIRS["training"]

    gpkg_path = (
        training_dir
        / f"samples_{year}.gpkg"
    )

    csv_path = (
        training_dir
        / f"samples_{year}.csv"
    )

    gdf.to_file(
        gpkg_path,
        driver="GPKG"
    )

    gdf.drop(
        columns=["geometry"]
    ).to_csv(
        csv_path,
        index=False
    )

    counts = (
        gdf.groupby(
            ["class_id", "class_name", "split"]
        )
        .size()
        .unstack(fill_value=0)
    )

    logger.info(
        f"[{year}] Sample summary:\n{counts.to_string()}"
    )

    logger.info(
        f"[{year}] Saved {len(gdf)} samples."
    )


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    config.ensure_directories()

    logger = config.setup_logger(
        "02_generate_training_samples",
        config.DIRS["step_02"]
        / "training_sample_generation.log"
    )

    logger.info("=" * 65)

    logger.info(
        "STEP 02: TRAINING SAMPLE GENERATION"
    )

    logger.info("=" * 65)

    logger.info(
        "Historical years: 2010, 2015, 2020"
    )

    logger.info(
        "2025 is excluded from historical training."
    )

    rng = np.random.default_rng(
        config.RANDOM_SEED
    )

    all_years_gdfs = []

    for year in config.HISTORICAL_YEARS:

        gdf_year = generate_samples_for_year(
            year,
            rng,
            logger
        )

        save_year_outputs(
            gdf_year,
            year,
            logger
        )

        all_years_gdfs.append(
            gdf_year
        )

    # -----------------------------------------------------
    # COMBINE HISTORICAL SAMPLES
    # -----------------------------------------------------

    combined_hist = pd.concat(
        all_years_gdfs,
        ignore_index=True
    )

    combined_gdf = gpd.GeoDataFrame(
        combined_hist,
        geometry="geometry",
        crs=all_years_gdfs[0].crs
    )

    combined_gpkg = (
        config.DIRS["training"]
        / "historical_samples_2010_2020.gpkg"
    )

    combined_csv = (
        config.DIRS["training"]
        / "historical_samples_2010_2020.csv"
    )

    combined_gdf.to_file(
        combined_gpkg,
        driver="GPKG"
    )

    combined_gdf.drop(
        columns=["geometry"]
    ).to_csv(
        combined_csv,
        index=False
    )

    # -----------------------------------------------------
    # FINAL CLASS COUNTS
    # -----------------------------------------------------

    logger.info(
        "FINAL HISTORICAL CLASS COUNTS:"
    )

    counts = pd.crosstab(
        combined_gdf["year"],
        combined_gdf["class_id"]
    )

    logger.info(
        "\n" + counts.to_string()
    )

    logger.info(
        f"Total historical samples: {len(combined_gdf)}"
    )

    logger.info(
        f"Combined CSV: {combined_csv}"
    )

    logger.info(
        f"Combined GPKG: {combined_gpkg}"
    )

    logger.info(
        "STEP 02 COMPLETED."
    )


if __name__ == "__main__":

    main()