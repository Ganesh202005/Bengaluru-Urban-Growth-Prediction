"""
Script 10: Multi-Temporal Land-Cover Change Detection
Periods: 2010-2015, 2015-2020, 2010-2020

Generates:
- Pixel-level From-To change rasters
- Built-up expansion maps
- Vegetation loss maps
- Area change summaries (km²)
- Annual Urban Expansion Rates (km²/year and CAGR %)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from raster_utils import check_raster_alignment


INTERVALS = [
    (2010, 2015),
    (2015, 2020),
    (2010, 2020),
]


def analyze_interval(y1: int, y2: int, logger) -> dict:
    """Calculate land-cover changes between two years."""

    aligned_dir = config.DIRS["lulc"] / "Aligned_Common_Grid"

    p1 = aligned_dir / f"Bengaluru_LULC_{y1}_Aligned.tif"
    p2 = aligned_dir / f"Bengaluru_LULC_{y2}_Aligned.tif"

    if not p1.exists() or not p2.exists():
        raise FileNotFoundError(
            f"Missing classified LULC rasters for {y1} or {y2}."
        )

    # Check raster alignment
    aligned, msg = check_raster_alignment(p1, p2)

    if not aligned:
        raise RuntimeError(
            f"LULC rasters for {y1} and {y2} are misaligned: {msg}"
        )

    # Read the two rasters
    with rasterio.open(p1) as src1, rasterio.open(p2) as src2:
        arr1 = src1.read(1)
        arr2 = src2.read(1)
        profile = src1.profile.copy()

    # ---------------------------------------------------------
    # COMMON VALID-DATA FOOTPRINT ACROSS ALL THREE YEARS
    # ---------------------------------------------------------

    common_valid = np.ones(arr1.shape, dtype=bool)

    for year in [2010, 2015, 2020]:

        year_path = (
            aligned_dir / f"Bengaluru_LULC_{year}_Aligned.tif"
        )

        if not year_path.exists():
            raise FileNotFoundError(
                f"Missing aligned raster for {year}: {year_path}"
            )

        with rasterio.open(year_path) as src:
            year_data = src.read(1)

        if year_data.shape != arr1.shape:
            raise RuntimeError(
                f"Raster shape mismatch for {year}: "
                f"{year_data.shape} versus {arr1.shape}"
            )

        # Class 0 represents NoData
        common_valid &= (year_data != 0)

    valid = common_valid

    # Output raster profile
    profile.update(
        driver="GTiff",
        count=1,
        dtype="uint8",
        nodata=0,
        compress="lzw",
        tiled=True,
        blockxsize=256,
        blockysize=256,
    )

    # ---------------------------------------------------------
    # 1. FULL FROM-TO CHANGE RASTER
    # ---------------------------------------------------------

    # Example: 21 = Class 2 (Vegetation) -> Class 1 (Built-up)

    change_code = np.zeros_like(arr1, dtype=np.uint8)

    change_code[valid] = (
        arr1[valid] * 10 + arr2[valid]
    ).astype(np.uint8)

    change_path = (
        config.DIRS["lulc"] /
        f"Change_FromTo_{y1}_{y2}.tif"
    )

    with rasterio.open(change_path, "w", **profile) as dst:
        dst.write(change_code, 1)

    # ---------------------------------------------------------
    # 2. BUILT-UP EXPANSION MAP
    # ---------------------------------------------------------

    # 0 = NoData
    # 1 = Non-built-up in both years
    # 2 = Persistent built-up
    # 3 = New built-up expansion
    # 4 = Built-up loss

    bu_map = np.zeros_like(arr1, dtype=np.uint8)

    bu_map[
        valid & (arr1 != 1) & (arr2 != 1)
    ] = 1

    bu_map[
        valid & (arr1 == 1) & (arr2 == 1)
    ] = 2

    bu_map[
        valid & (arr1 != 1) & (arr2 == 1)
    ] = 3

    bu_map[
        valid & (arr1 == 1) & (arr2 != 1)
    ] = 4

    bu_path = (
        config.DIRS["lulc"] /
        f"Builtup_Expansion_{y1}_{y2}.tif"
    )

    with rasterio.open(bu_path, "w", **profile) as dst:
        dst.write(bu_map, 1)

    # ---------------------------------------------------------
    # 3. VEGETATION LOSS MAP
    # ---------------------------------------------------------

    # 0 = NoData
    # 1 = Non-vegetation in both years
    # 2 = Persistent vegetation
    # 3 = Vegetation converted to built-up
    # 4 = Vegetation converted to agriculture/barren/water
    # 5 = Vegetation gain

    veg_map = np.zeros_like(arr1, dtype=np.uint8)

    veg_map[
        valid & (arr1 != 2) & (arr2 != 2)
    ] = 1

    veg_map[
        valid & (arr1 == 2) & (arr2 == 2)
    ] = 2

    veg_map[
        valid & (arr1 == 2) & (arr2 == 1)
    ] = 3

    veg_map[
        valid & (arr1 == 2) & (arr2 != 1) & (arr2 != 2)
    ] = 4

    veg_map[
        valid & (arr1 != 2) & (arr2 == 2)
    ] = 5

    veg_path = (
        config.DIRS["lulc"] /
        f"Vegetation_Loss_{y1}_{y2}.tif"
    )

    with rasterio.open(veg_path, "w", **profile) as dst:
        dst.write(veg_map, 1)

    # ---------------------------------------------------------
    # 4. QUANTITATIVE CHANGE STATISTICS
    # ---------------------------------------------------------

    years_span = y2 - y1

    # Built-up area
    bu_y1_km2 = (
        float(np.count_nonzero(valid & (arr1 == 1)))
        * config.PIXEL_AREA_KM2
    )

    bu_y2_km2 = (
        float(np.count_nonzero(valid & (arr2 == 1)))
        * config.PIXEL_AREA_KM2
    )

    net_bu_gain_km2 = bu_y2_km2 - bu_y1_km2

    gross_bu_gain_km2 = (
        float(np.count_nonzero(bu_map == 3))
        * config.PIXEL_AREA_KM2
    )

    annual_expansion_km2 = (
        net_bu_gain_km2 / years_span
    )

    # Compound Annual Growth Rate
    cagr_pct = (
        (
            (bu_y2_km2 / max(bu_y1_km2, 1e-6))
            ** (1.0 / years_span)
        ) - 1.0
    ) * 100.0

    # Vegetation area
    veg_y1_km2 = (
        float(np.count_nonzero(valid & (arr1 == 2)))
        * config.PIXEL_AREA_KM2
    )

    veg_y2_km2 = (
        float(np.count_nonzero(valid & (arr2 == 2)))
        * config.PIXEL_AREA_KM2
    )

    # Land-cover conversions to built-up
    veg_to_bu_km2 = (
        float(np.count_nonzero(veg_map == 3))
        * config.PIXEL_AREA_KM2
    )

    agri_to_bu_km2 = (
        float(np.count_nonzero(valid & (arr1 == 4) & (arr2 == 1)))
        * config.PIXEL_AREA_KM2
    )

    barren_to_bu_km2 = (
        float(np.count_nonzero(valid & (arr1 == 5) & (arr2 == 1)))
        * config.PIXEL_AREA_KM2
    )

    water_to_bu_km2 = (
        float(np.count_nonzero(valid & (arr1 == 3) & (arr2 == 1)))
        * config.PIXEL_AREA_KM2
    )

    # ---------------------------------------------------------
    # 5. SUMMARY DICTIONARY
    # ---------------------------------------------------------

    summary = {
        "Period": f"{y1}-{y2}",
        "Years": years_span,
        "Builtup_Start_km2": round(bu_y1_km2, 3),
        "Builtup_End_km2": round(bu_y2_km2, 3),
        "Net_Builtup_Change_km2": round(net_bu_gain_km2, 3),
        "Gross_New_Builtup_km2": round(gross_bu_gain_km2, 3),
        "Annual_Expansion_km2_yr": round(annual_expansion_km2, 3),
        "Annual_Growth_Rate_pct": round(cagr_pct, 3),
        "Vegetation_Start_km2": round(veg_y1_km2, 3),
        "Vegetation_End_km2": round(veg_y2_km2, 3),
        "Net_Vegetation_Change_km2": round(
            veg_y2_km2 - veg_y1_km2, 3
        ),
        "Veg_to_Builtup_km2": round(veg_to_bu_km2, 3),
        "Agri_to_Builtup_km2": round(agri_to_bu_km2, 3),
        "Barren_to_Builtup_km2": round(barren_to_bu_km2, 3),
        "Water_to_Builtup_km2": round(water_to_bu_km2, 3),
    }

    # Log interval results
    logger.info(
        f"[{y1}-{y2}] Built-up: "
        f"{bu_y1_km2:.2f} -> {bu_y2_km2:.2f} km² "
        f"(Net change: {net_bu_gain_km2:.2f} km² | "
        f"{annual_expansion_km2:.2f} km²/year | "
        f"{cagr_pct:.2f}%/year)"
    )

    return summary


# =============================================================
# MAIN FUNCTION
# =============================================================

def main() -> None:

    config.ensure_directories()

    logger = config.setup_logger(
        "10_change_detection",
        config.DIRS["step_06"] / "change_detection.log",
    )

    logger.info("=" * 72)
    logger.info(
        "STEP 10: MULTI-TEMPORAL CHANGE DETECTION "
        "(2010-2015, 2015-2020, 2010-2020)"
    )
    logger.info("=" * 72)

    summaries = []

    for y1, y2 in INTERVALS:
        summaries.append(
            analyze_interval(y1, y2, logger)
        )

    df_summary = pd.DataFrame(summaries)

    out_csv = (
        config.DIRS["reports"] /
        "urban_expansion_change_summary.csv"
    )

    df_summary.to_csv(out_csv, index=False)

    logger.info(
        "Change Detection Summary:\n%s",
        df_summary.to_string(index=False),
    )

    logger.info(f"Saved change summary -> {out_csv}")
    logger.info("Step 10 completed successfully.")


if __name__ == "__main__":
    main()
