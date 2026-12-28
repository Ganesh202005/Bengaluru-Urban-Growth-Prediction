"""
Script 01: Raster Inventory & Metadata Inspection
Scans existing project directories (01_Raw_Data, 02_Clipped_Data, 03_Processed_Data, 04_Indices)
without modifying original files, verifies CRS (EPSG:32643), 30m resolution, band counts,
NoData handling, spatial alignment across years (2010, 2015, 2020, and optional 2025),
and writes an inspection report + JSON manifest for downstream scripts.
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from raster_utils import check_raster_alignment, iter_windows


def inspect_single_raster(fpath: Path, year: int, layer_type: str) -> dict:
    """Extract metadata and sample pixel statistics for a raster file."""
    info = {
        "year": year,
        "sensor": config.SENSOR_MAP.get(year, "Unknown"),
        "layer_type": layer_type,
        "path": str(fpath),
        "exists": fpath.exists(),
        "crs": None,
        "crs_valid": False,
        "width": None,
        "height": None,
        "bands": None,
        "res_x": None,
        "res_y": None,
        "res_valid": False,
        "dtype": None,
        "nodata": None,
        "bounds": None,
        "valid_pixel_pct": None,
        "min_val": None,
        "max_val": None,
        "mean_val": None,
    }
    if not fpath.exists():
        return info

    with rasterio.open(fpath) as src:
        info["crs"] = str(src.crs)
        info["crs_valid"] = (str(src.crs).upper() == config.TARGET_CRS)
        info["width"] = src.width
        info["height"] = src.height
        info["bands"] = src.count
        info["res_x"] = round(float(src.res[0]), 4)
        info["res_y"] = round(float(src.res[1]), 4)
        info["res_valid"] = (
            np.isclose(src.res[0], config.TARGET_RESOLUTION, atol=0.1)
            and np.isclose(src.res[1], config.TARGET_RESOLUTION, atol=0.1)
        )
        info["dtype"] = str(src.dtypes[0])
        info["nodata"] = str(src.nodata)
        info["bounds"] = [round(float(b), 2) for b in src.bounds]

        # Windowed statistics on Band 1 to avoid loading large rasters into RAM
        total_px = src.height * src.width
        valid_px = 0
        running_sum = 0.0
        global_min = np.inf
        global_max = -np.inf

        for win in iter_windows(src.height, src.width, config.BLOCK_SIZE):
            arr = src.read(1, window=win).astype(np.float64)
            mask = np.isfinite(arr) & (arr > -9000.0) & (arr < 65535.0)
            if src.nodata is not None and not np.isnan(src.nodata):
                mask &= ~np.isclose(arr, src.nodata)
            cnt = int(np.count_nonzero(mask))
            if cnt > 0:
                valid_vals = arr[mask]
                valid_px += cnt
                running_sum += float(np.sum(valid_vals))
                global_min = min(global_min, float(np.min(valid_vals)))
                global_max = max(global_max, float(np.max(valid_vals)))

        info["valid_pixel_pct"] = round(100.0 * valid_px / max(total_px, 1), 2)
        if valid_px > 0:
            info["min_val"] = round(global_min, 4)
            info["max_val"] = round(global_max, 4)
            info["mean_val"] = round(running_sum / valid_px, 4)

    return info


def main() -> None:
    config.ensure_directories()
    logger = config.setup_logger("01_inspect_rasters", config.DIRS["step_01"] / "raster_inspection.log")
    logger.info("=" * 72)
    logger.info("STEP 01: BENGALURU LANDSAT & SPECTRAL INDICES RASTER INSPECTION")
    logger.info(f"Project Root: {config.PROJECT_ROOT}")
    logger.info("=" * 72)

    records = []
    manifest = {}
    reference_multiband = None

    for year in config.ALL_YEARS:
        logger.info(f"Scanning datasets for year {year} ({config.SENSOR_MAP[year]})...")
        rasters = config.get_year_rasters(year)
        manifest[str(year)] = {k: (str(v) if v else None) for k, v in rasters.items()}

        for layer_type in ["multiband", "NDVI", "NDWI", "NDBI"]:
            fpath = rasters[layer_type]
            if fpath is None:
                is_optional = (year == 2025)
                msg = (
                    f"[{year}] Optional {layer_type} raster not found yet (needed in Step 14 for 2025 validation)."
                    if is_optional
                    else f"[{year}] MISSING required {layer_type} raster! Check 03_Processed_Data / 04_Indices."
                )
                (logger.warning if is_optional else logger.error)(msg)
                records.append({
                    "year": year,
                    "sensor": config.SENSOR_MAP[year],
                    "layer_type": layer_type,
                    "path": "NOT_FOUND",
                    "exists": False,
                })
                continue

            info = inspect_single_raster(fpath, year, layer_type)
            records.append(info)
            logger.info(
                f"  -> {layer_type:10s} | File: {fpath.name} | CRS: {info['crs']} | "
                f"Shape: {info['height']}x{info['width']}x{info['bands']} | "
                f"Res: {info['res_x']}m | Valid: {info['valid_pixel_pct']}%"
            )

            if not info["crs_valid"]:
                logger.warning(f"     WARNING: Expected CRS {config.TARGET_CRS}, found {info['crs']}")
            if not info["res_valid"]:
                logger.warning(f"     WARNING: Expected {config.TARGET_RESOLUTION}m resolution, found {info['res_x']}m")
            if layer_type == "multiband" and info["bands"] is not None and info["bands"] < 6:
                logger.warning(
                    f"     WARNING: Multiband stack has {info['bands']} bands; 6 bands "
                    f"(Blue, Green, Red, NIR, SWIR1, SWIR2) are required."
                )

            if layer_type == "multiband" and year in config.HISTORICAL_YEARS:
                if reference_multiband is None:
                    reference_multiband = fpath
                else:
                    aligned, align_msg = check_raster_alignment(reference_multiband, fpath)
                    if aligned:
                        logger.info(f"     Alignment check vs {reference_multiband.name}: PASSED")
                    else:
                        logger.warning(f"     Alignment check vs {reference_multiband.name}: {align_msg}")

    # Check external reference land-cover files if provided
    for year in config.ALL_YEARS:
        ref_ds = config.discover_reference_dataset(year)
        manifest[str(year)]["reference_dataset"] = str(ref_ds) if ref_ds else None
        if ref_ds:
            logger.info(f"[{year}] Found external reference land-cover dataset: {ref_ds.name}")

    df = pd.DataFrame(records)
    csv_out = config.DIRS["step_01"] / "raster_inventory_summary.csv"
    json_out = config.DIRS["step_01"] / "discovered_rasters_manifest.json"
    df.to_csv(csv_out, index=False)
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info("-" * 72)
    logger.info(f"Inspection summary saved to: {csv_out}")
    logger.info(f"Raster manifest saved to:    {json_out}")
    logger.info("Step 01 completed successfully.")


if __name__ == "__main__":
    main()
