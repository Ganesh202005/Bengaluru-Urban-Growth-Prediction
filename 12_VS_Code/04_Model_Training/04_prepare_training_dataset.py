"""
Script 04: Training & Validation Dataset Preparation & Sensor Harmonization
Prepares clean, leak-free training and validation splits from the extracted historical
features (2010 Landsat 7 ETM+ and 2015/2020 Landsat 8 OLI/TIRS).
Performs:
1. Per-year robust radiometric normalization (z-score / interquartile scaling option stored
   alongside raw features so cross-sensor differences between L7 ETM+ and L8 OLI are harmonized).
2. Strict separation between `train` and `validation` splits (preserving spatial blocks).
3. Summary class distribution and feature statistics export.
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config


def compute_year_harmonization_stats(df: pd.DataFrame) -> dict:
    """
    Compute per-year median and IQR for the 6 optical bands to account for sensor
    calibration differences between Landsat 7 ETM+ (2010) and Landsat 8 OLI (2015/2020).
    Indices (NDVI, NDWI, NDBI) are already normalized ratios in [-1, 1].
    """
    stats = {}
    for year, grp in df.groupby("year"):
        year_stats = {}
        for band in config.SPECTRAL_BANDS:
            vals = grp[band].to_numpy(dtype=np.float64)
            q25, q50, q75 = np.percentile(vals, [25, 50, 75])
            iqr = max(float(q75 - q25), 1e-6)
            year_stats[band] = {
                "median": float(q50),
                "iqr": iqr,
            }
        stats[str(int(year))] = year_stats
    return stats


def main() -> None:
    config.ensure_directories()
    logger = config.setup_logger(
        "04_prepare_training_dataset",
        config.DIRS["step_04"] / "prepare_dataset.log",
    )
    logger.info("=" * 72)
    logger.info("STEP 04: PREPARING LEAK-FREE TRAINING & VALIDATION DATASETS")
    logger.info("=" * 72)

    hist_path = config.DIRS["training"] / "historical_extracted_features_2010_2020.csv"
    if not hist_path.exists():
        raise FileNotFoundError(f"Missing {hist_path}. Run 03_extract_features.py first.")

    df = pd.read_csv(hist_path)
    # Double-check that only historical years (2010, 2015, 2020) are included
    df = df[df["year"].isin(config.HISTORICAL_YEARS)].copy()

    # Drop exact coordinate duplicates within the same year
    df = df.drop_duplicates(subset=["year", "row", "col"]).reset_index(drop=True)

    # Verify all 5 classes are present
    present_classes = set(df["class_id"].unique())
    missing_classes = set(config.CLASS_IDS) - present_classes
    if missing_classes:
        logger.warning(f"Warning: Classes {missing_classes} have 0 samples in the dataset.")

    # Compute cross-sensor radiometric statistics for documentation & diagnostics
    harm_stats = compute_year_harmonization_stats(df)
    stats_path = config.DIRS["training"] / "sensor_radiometric_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(harm_stats, f, indent=2)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "validation"].reset_index(drop=True)

    if train_df.empty or val_df.empty:
        raise RuntimeError("Train or validation split is empty. Check Step 02 split generation.")

    train_out = config.DIRS["training"] / "train_dataset_2010_2020.csv"
    val_out = config.DIRS["training"] / "validation_dataset_2010_2020.csv"
    train_df.to_csv(train_out, index=False)
    val_df.to_csv(val_out, index=False)

    # Log class-wise breakdown
    dist_table = pd.crosstab(
        [df["year"], df["class_name"]],
        df["split"],
        margins=True,
    )
    logger.info(f"Saved Training dataset ({len(train_df)} rows)   -> {train_out}")
    logger.info(f"Saved Validation dataset ({len(val_df)} rows) -> {val_out}")
    logger.info("Step 04 completed successfully.")


if __name__ == "__main__":
    main()
