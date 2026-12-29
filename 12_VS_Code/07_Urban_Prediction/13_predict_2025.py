"""
Script 13: Forecast 2025 Bengaluru LULC & Urban Expansion Probability Map

Uses historical data up to 2020:
- Aligned 2015 and 2020 LULC maps
- 2020 biophysical indices
- Trained RF urban transition model
- 2015-2020 Markov transition probability matrix

Generates:
1. Predicted_LULC_2025.tif
2. Urban_Expansion_Probability_2025.tif
3. predicted_2025_lulc_statistics.csv

Does NOT use 2025 satellite imagery.
"""

import sys
from pathlib import Path
from importlib import import_module

import joblib
import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config

mod12 = import_module("12_urban_expansion_modelling")


def main() -> None:

    # ---------------------------------------------------------
    # 1. INITIALIZATION
    # ---------------------------------------------------------

    config.ensure_directories()

    logger = config.setup_logger(
        "13_predict_2025",
        config.DIRS["step_07"] / "predict_2025.log",
    )

    logger.info("=" * 72)
    logger.info("STEP 13: PREDICTING 2025 BENGALURU LULC")
    logger.info("=" * 72)

    # Use the common aligned grid created during preprocessing.
    aligned_dir = (
        config.DIRS["lulc"] / "Aligned_Common_Grid"
    )

    p2015 = aligned_dir / "Bengaluru_LULC_2015_Aligned.tif"
    p2020 = aligned_dir / "Bengaluru_LULC_2020_Aligned.tif"

    trans_model_path = (
        config.DIRS["models"] / "rf_urban_transition_model.joblib"
    )

    markov_15_20_path = (
        config.DIRS["reports"]
        / "transition_probability_matrix_2015_2020.csv"
    )

    required_files = [
        p2015,
        p2020,
        trans_model_path,
        markov_15_20_path,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required input missing: {path}\n"
                "Run the previous modelling steps first."
            )

    logger.info("All required input files found.")

    # ---------------------------------------------------------
    # 2. LOAD ALIGNED LULC RASTERS
    # ---------------------------------------------------------

    with rasterio.open(p2015) as s15, rasterio.open(p2020) as s20:

        lulc_2015 = s15.read(1)
        lulc_2020 = s20.read(1)

        profile = s20.profile.copy()

        # Confirm both rasters use exactly the same grid.
        if lulc_2015.shape != lulc_2020.shape:
            raise ValueError(
                f"Raster shape mismatch: "
                f"2015={lulc_2015.shape}, "
                f"2020={lulc_2020.shape}"
            )

        if s15.transform != s20.transform:
            raise ValueError(
                "2015 and 2020 raster transforms do not match."
            )

        if s15.crs != s20.crs:
            raise ValueError(
                "2015 and 2020 raster CRS do not match."
            )

    h, w = lulc_2020.shape

    logger.info(f"Common raster shape: {h} x {w}")
    logger.info(f"CRS: {profile['crs']}")
    logger.info(f"Resolution: {profile['transform'].a} metres")

    # Valid pixels must contain one of the configured LULC classes.
       # Use the common valid-data footprint of 2015 and 2020.
    valid_2015 = np.isin(lulc_2015, config.CLASS_IDS)
    valid_2020 = np.isin(lulc_2020, config.CLASS_IDS)

    common_valid = valid_2015 & valid_2020

    common_pixels = int(np.count_nonzero(common_valid))
    excluded_pixels = int(
        np.count_nonzero(valid_2015 | valid_2020) - common_pixels
    )

    logger.info(
        f"Common valid pixels: {common_pixels}"
    )
    logger.info(
        f"Pixels excluded due to different NoData footprints: "
        f"{excluded_pixels}"
    )

    if common_pixels == 0:
        raise ValueError(
            "No common valid pixels found between 2015 and 2020."
        )

    # Exclude pixels that are invalid in either year.
    lulc_2015[~common_valid] = config.NODATA_LULC
    lulc_2020[~common_valid] = config.NODATA_LULC

    valid_2020 = common_valid
    # ---------------------------------------------------------
    # 3. LOAD TRAINED URBAN TRANSITION MODEL
    # ---------------------------------------------------------

    bundle = joblib.load(trans_model_path)

    if "rf_transition_2015_2020" not in bundle:
        raise KeyError(
            "The trained model file does not contain "
            "'rf_transition_2015_2020'."
        )

    rf_trans = bundle["rf_transition_2015_2020"]

    logger.info("Loaded RF urban transition model.")

    # ---------------------------------------------------------
    # 4. CALCULATE 2015-2020 URBAN GROWTH MOMENTUM
    # ---------------------------------------------------------

    gain_2015_2020 = (
        (lulc_2015 != 1)
        & (lulc_2020 == 1)
        & valid_2020
    ).astype(np.float32)

    gross_gain_15_20 = int(
        np.count_nonzero(gain_2015_2020)
    )

    logger.info(
        f"Gross built-up expansion, 2015-2020: "
        f"{gross_gain_15_20} pixels"
    )

    # ---------------------------------------------------------
    # 5. EXTRACT 2020 SPATIAL DRIVERS
    # ---------------------------------------------------------

    logger.info("Extracting 2020 spatial drivers...")

    drivers_2020 = mod12.extract_spatial_drivers(
        lulc_2020,
        2020,
        gain_2015_2020,
        logger,
    )

    if drivers_2020.shape[:2] != lulc_2020.shape:
        raise ValueError(
            f"Spatial driver shape mismatch: "
            f"drivers={drivers_2020.shape[:2]}, "
            f"LULC={lulc_2020.shape}"
        )

    # ---------------------------------------------------------
    # 6. CALCULATE URBAN EXPANSION PROBABILITY
    # ---------------------------------------------------------

    logger.info("Calculating 2025 urban expansion probabilities...")

    prob_2025 = np.full(
        (h, w),
        config.NODATA_FLOAT,
        dtype=np.float32,
    )

    vr, vc = np.where(valid_2020)

    X_2020_flat = drivers_2020[vr, vc]

    # Replace invalid feature values safely.
    X_2020_flat = np.nan_to_num(
        X_2020_flat,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    # Identify the probability column corresponding to built-up gain.
    model_classes = list(rf_trans.classes_)

    if 1 not in model_classes:
        raise ValueError(
            f"Built-up transition class 1 not found in model classes: "
            f"{model_classes}"
        )

    builtup_probability_column = model_classes.index(1)

    prob_values = rf_trans.predict_proba(X_2020_flat)[
        :, builtup_probability_column
    ].astype(np.float32)

    prob_2025[vr, vc] = prob_values

    # Existing built-up pixels remain built-up.
    prob_2025[lulc_2020 == 1] = 1.0

    logger.info("Urban expansion probability map calculated.")

    # ---------------------------------------------------------
    # 7. ESTIMATE 2025 BUILT-UP DEMAND
    # ---------------------------------------------------------

    logger.info("Estimating projected 2025 built-up demand...")

    bu_2015_px = int(
        np.count_nonzero(lulc_2015 == 1)
    )

    bu_2020_px = int(
        np.count_nonzero(lulc_2020 == 1)
    )

    if bu_2015_px == 0:
        raise ValueError(
            "No built-up pixels found in 2015. "
            "Cannot calculate the growth projection."
        )

    # Calculate the 2015-2020 built-up growth factor.
    growth_factor = bu_2020_px / bu_2015_px

    # Apply the same five-year growth factor to project 2025.
    projected_bu_2025_px = int(
        round(bu_2020_px * growth_factor)
    )

    # Only additional built-up pixels are passed to the CA model.
    target_new_bu_px = max(
        0,
        projected_bu_2025_px - bu_2020_px,
    )

    logger.info(f"Built-up pixels in 2015: {bu_2015_px}")
    logger.info(f"Built-up pixels in 2020: {bu_2020_px}")
    logger.info(f"Growth factor: {growth_factor:.4f}")
    logger.info(
        f"Projected 2025 built-up pixels: "
        f"{projected_bu_2025_px}"
    )
    logger.info(
        f"Target additional built-up pixels: "
        f"{target_new_bu_px}"
    )

    # ---------------------------------------------------------
    # 8. LOAD MARKOV TRANSITION PROBABILITY MATRIX
    # ---------------------------------------------------------

    logger.info("Loading 2015-2020 Markov transition matrix...")

        # ---------------------------------------------------------
    # 8. LOAD MARKOV TRANSITION PROBABILITY MATRIX
    # ---------------------------------------------------------

    logger.info("Loading 2015-2020 Markov transition matrix...")

    markov_df = pd.read_csv(
        markov_15_20_path,
        index_col=0,
    )

    class_ids = [int(cid) for cid in config.CLASS_IDS]

    # Convert class names and numeric labels into class IDs.
    def convert_class_label(label):

        label = str(label).strip()

        # Numeric class IDs.
        try:
            return int(float(label))
        except ValueError:
            pass

        # Match configured LULC class names.
        normalized_label = (
            label.lower()
            .replace("-", "")
            .replace("_", "")
            .replace(" ", "")
        )

        for cid, class_name in config.LULC_CLASSES.items():

            normalized_name = (
                str(class_name)
                .lower()
                .replace("-", "")
                .replace("_", "")
                .replace(" ", "")
            )

            if normalized_label == normalized_name:
                return int(cid)

        raise ValueError(
            f"Unknown LULC class label in Markov matrix: {label}"
        )

    try:

        markov_df.index = [
            convert_class_label(label)
            for label in markov_df.index
        ]

        markov_df.columns = [
            convert_class_label(label)
            for label in markov_df.columns
        ]

        # Arrange rows and columns in configured class order.
        markov_df = markov_df.loc[
            class_ids,
            class_ids,
        ]

    except (ValueError, KeyError) as exc:

        raise ValueError(
            "Could not match Markov matrix labels "
            "to configured LULC classes."
        ) from exc

    markov_15_20 = markov_df.to_numpy(dtype=np.float64)

    if markov_15_20.shape != (
        len(class_ids),
        len(class_ids),
    ):
        raise ValueError(
            f"Unexpected Markov matrix shape: "
            f"{markov_15_20.shape}"
        )

    if not np.all(np.isfinite(markov_15_20)):
        raise ValueError(
            "Markov matrix contains invalid or missing values."
        )

    if np.any(markov_15_20 < 0):
        raise ValueError(
            "Markov matrix contains negative probabilities."
        )

    # Calculate transition probability row sums.
    row_sums = markov_15_20.sum(axis=1)

    # Handle classes with no observed transitions.
    # If a class has an entirely zero row, assume it remains
    # in its existing class rather than inventing transitions.
    for i, row_sum in enumerate(row_sums):

        if np.isclose(row_sum, 0.0):

            markov_15_20[i, i] = 1.0

            logger.warning(
                f"Class {class_ids[i]} has no observed transitions. "
                "Assuming persistence in the same class."
            )

        else:

            # Normalize probabilities to account for CSV rounding.
            markov_15_20[i, :] /= row_sum

    # Verify that every row now sums to 1.
    if not np.allclose(
        markov_15_20.sum(axis=1),
        1.0,
        atol=0.000001,
    ):
        raise ValueError(
            "Markov transition probability rows do not sum to 1."
        )

    logger.info(
        f"Markov transition matrix loaded successfully. "
        f"Class order: {class_ids}"
    )

    if markov_15_20.shape != (
        len(class_ids),
        len(class_ids),
    ):
        raise ValueError(
            f"Unexpected Markov matrix shape: "
            f"{markov_15_20.shape}"
        )

    if not np.all(np.isfinite(markov_15_20)):
        raise ValueError(
            "Markov matrix contains invalid or missing values."
        )

    if np.any(markov_15_20 < 0):
        raise ValueError(
            "Markov matrix contains negative probabilities."
        )

    if not np.allclose(
        markov_15_20.sum(axis=1),
        1.0,
        atol=0.01,
    ):
        raise ValueError(
            "Markov transition probability rows do not sum "
            "approximately to 1. Check the CSV."
        )

    logger.info(
        f"Markov transition matrix loaded successfully. "
        f"Class order: {class_ids}"
    )

    # ---------------------------------------------------------
    # 9. RUN CA-MARKOV SIMULATION
    # ---------------------------------------------------------

    logger.info("Running CA-Markov simulation for 2025...")

    pred_lulc_2025 = mod12.simulate_ca_markov_step(
        lulc_start=lulc_2020,
        transition_prob_map=np.where(
            valid_2020,
            prob_2025,
            0.0,
        ),
        markov_prob_matrix=markov_15_20,
        target_new_builtup_pixels=target_new_bu_px,
    )

    if pred_lulc_2025.shape != lulc_2020.shape:
        raise ValueError(
            "Predicted LULC raster shape does not match "
            "the 2020 reference raster."
        )

    # ---------------------------------------------------------
    # 10. SAVE PREDICTED 2025 LULC RASTER
    # ---------------------------------------------------------

    lulc_out = (
        config.DIRS["predictions"]
        / "Predicted_LULC_2025.tif"
    )

    lulc_profile = profile.copy()

    lulc_profile.update(
        driver="GTiff",
        count=1,
        dtype="uint8",
        nodata=config.NODATA_LULC,
        compress="lzw",
    )

    with rasterio.open(
        lulc_out,
        "w",
        **lulc_profile,
    ) as dst:

        dst.write(
            pred_lulc_2025.astype(np.uint8),
            1,
        )

    logger.info(f"Saved predicted LULC raster: {lulc_out}")

    # ---------------------------------------------------------
    # 11. SAVE URBAN EXPANSION PROBABILITY RASTER
    # ---------------------------------------------------------

    prob_out = (
        config.DIRS["predictions"]
        / "Urban_Expansion_Probability_2025.tif"
    )

    prob_profile = profile.copy()

    prob_profile.update(
        driver="GTiff",
        count=1,
        dtype="float32",
        nodata=config.NODATA_FLOAT,
        compress="lzw",
    )

    with rasterio.open(
        prob_out,
        "w",
        **prob_profile,
    ) as dst:

        dst.write(
            prob_2025.astype(np.float32),
            1,
        )

    logger.info(
        f"Saved urban expansion probability raster: {prob_out}"
    )

    # ---------------------------------------------------------
    # 12. CALCULATE PREDICTED 2025 LULC STATISTICS
    # ---------------------------------------------------------

    logger.info("Calculating predicted 2025 LULC statistics...")

    total_valid = int(
        np.count_nonzero(
            np.isin(pred_lulc_2025, class_ids)
        )
    )

    stats_rows = []

    for cid in class_ids:

        px_2020 = int(
            np.count_nonzero(lulc_2020 == cid)
        )

        px_2025 = int(
            np.count_nonzero(pred_lulc_2025 == cid)
        )

        area_2020 = (
            px_2020 * config.PIXEL_AREA_KM2
        )

        area_2025 = (
            px_2025 * config.PIXEL_AREA_KM2
        )

        stats_rows.append({
            "Class_ID": cid,
            "Class_Name": config.LULC_CLASSES[cid],
            "Pixels_2020": px_2020,
            "Pixels_2025": px_2025,
            "Area_2020_km2": round(area_2020, 3),
            "Predicted_2025_km2": round(area_2025, 3),
            "Predicted_Change_km2": round(
                area_2025 - area_2020,
                3,
            ),
            "Predicted_Share_pct": round(
                100.0 * px_2025 / max(total_valid, 1),
                2,
            ),
        })

    df_pred_stats = pd.DataFrame(stats_rows)

    # Save statistics in predictions folder.
    stats_prediction_path = (
        config.DIRS["predictions"]
        / "predicted_2025_lulc_statistics.csv"
    )

    df_pred_stats.to_csv(
        stats_prediction_path,
        index=False,
    )

    # Also save a copy in reports folder.
    stats_report_path = (
        config.DIRS["reports"]
        / "predicted_2025_lulc_statistics.csv"
    )

    df_pred_stats.to_csv(
        stats_report_path,
        index=False,
    )

    # ---------------------------------------------------------
    # 13. FINAL SUMMARY
    # ---------------------------------------------------------

    bu_2025_px = int(
        np.count_nonzero(pred_lulc_2025 == 1)
    )

    bu_2025_km2 = (
        bu_2025_px * config.PIXEL_AREA_KM2
    )

    bu_2020_km2 = (
        bu_2020_px * config.PIXEL_AREA_KM2
    )

    logger.info(
        f"2020 Built-up area: {bu_2020_km2:.3f} km2"
    )

    logger.info(
        f"Predicted 2025 Built-up area: {bu_2025_km2:.3f} km2"
    )

    logger.info(
        f"Predicted Built-up change: "
        f"{bu_2025_km2 - bu_2020_km2:.3f} km2"
    )

    logger.info(
        "Predicted 2025 LULC Area Summary:\n"
        f"{df_pred_stats.to_string(index=False)}"
    )

    logger.info(f"Saved statistics: {stats_prediction_path}")
    logger.info(f"Saved report: {stats_report_path}")

    logger.info("=" * 72)
    logger.info("STEP 13 COMPLETED SUCCESSFULLY.")
    logger.info("=" * 72)


if __name__ == "__main__":
    main()