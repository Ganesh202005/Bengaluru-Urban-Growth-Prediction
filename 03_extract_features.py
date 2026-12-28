"""
Script 03: Raster Feature Extraction at Sample Locations
Extracts all 9 predictor features (Blue, Green, Red, NIR, SWIR1, SWIR2, NDVI, NDWI, NDBI)
for every sample point in 2010, 2015, 2020 (and 2025 if available), filters out any invalid
or NoData pixels, and saves clean feature tables in 06_Training_Data/.
"""

import sys
from pathlib import Path
from typing import List
import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as config
from raster_utils import get_aligned_index_paths


def extract_features_for_year(year: int, sample_csv: Path, logger) -> pd.DataFrame:
    """Sample all 6 spectral bands and 3 spectral indices at the sample coordinates for `year`."""
    df = pd.read_csv(sample_csv)
    if df.empty:
        raise ValueError(f"Sample table {sample_csv} is empty.")

    aligned_paths = get_aligned_index_paths(year, logger)
    coords = list(zip(df["easting"].values, df["northing"].values))

    feature_cols = {}
    # Extract 6 optical bands from multiband stack
    with rasterio.open(aligned_paths["multiband"]) as src:
        sampled_mb = np.array(list(src.sample(coords)), dtype=np.float32)
        for idx, band_name in enumerate(config.SPECTRAL_BANDS):
            band_pos = config.MULTIBAND_ORDER_BY_YEAR[year][band_name] - 1
            feature_cols[band_name] = sampled_mb[:, band_pos]

    # Extract precomputed NDVI, NDWI, NDBI
    for idx_name in config.SPECTRAL_INDICES:
        with rasterio.open(aligned_paths[idx_name]) as src:
            sampled_idx = np.array(list(src.sample(coords)), dtype=np.float32)[:, 0]
            feature_cols[idx_name] = sampled_idx

    feat_df = pd.DataFrame(feature_cols)
    out_df = pd.concat([df.reset_index(drop=True), feat_df], axis=1)

    # Filter invalid / NoData rows
    before_cnt = len(out_df)
    valid_mask = np.ones(before_cnt, dtype=bool)
    for col in config.FEATURE_NAMES:
        vals = out_df[col].to_numpy(dtype=np.float32)
        valid_mask &= np.isfinite(vals) & (vals > -9000.0) & (vals < 65535.0)
    for idx_name in config.SPECTRAL_INDICES:
        vals = out_df[idx_name].to_numpy(dtype=np.float32)
        valid_mask &= (vals >= -1.5) & (vals <= 1.5)

    out_df = out_df[valid_mask].reset_index(drop=True)
    dropped = before_cnt - len(out_df)
    if dropped > 0:
        logger.info(f"[{year}] Dropped {dropped} invalid/NoData sample pixels; {len(out_df)} valid rows retained.")
    else:
        logger.info(f"[{year}] Extracted features for all {len(out_df)} valid sample pixels.")

    return out_df


def main() -> None:
    config.ensure_directories()
    logger = config.setup_logger(
        "03_extract_features",
        config.DIRS["step_03"] / "feature_extraction.log",
    )
    logger.info("=" * 72)
    logger.info("STEP 03: SPECTRAL BAND & INDEX FEATURE EXTRACTION")
    logger.info("=" * 72)

    historical_dfs: List[pd.DataFrame] = []

    for year in config.ALL_YEARS:
        sample_csv = config.DIRS["training"] / f"samples_{year}.csv"
        if not sample_csv.exists():
            if year == config.PREDICTION_YEAR:
                logger.info(f"[{year}] No 2025 sample file found yet; skipping 2025 extraction.")
                continue
            raise FileNotFoundError(
                f"Required sample file {sample_csv} missing. Run 02_generate_training_samples.py first."
            )

        extracted_df = extract_features_for_year(year, sample_csv, logger)
        out_path = config.DIRS["training"] / f"extracted_features_{year}.csv"
        extracted_df.to_csv(out_path, index=False)
        logger.info(f"[{year}] Saved feature table -> {out_path}")

        if year in config.HISTORICAL_YEARS:
            historical_dfs.append(extracted_df)

    combined_hist = pd.concat(historical_dfs, ignore_index=True)
    combined_out = config.DIRS["training"] / "historical_extracted_features_2010_2020.csv"
    combined_hist.to_csv(combined_out, index=False)
    logger.info(f"Combined historical feature table ({len(combined_hist)} rows) saved -> {combined_out}")
    logger.info("Step 03 completed successfully.")


if __name__ == "__main__":
    main()
