"""
Script 15: Independent Validation of Predicted 2025 LULC vs Actual 2025 LULC
Performs rigorous spatial alignment checks and compares:
- 08_Predictions/Predicted_LULC_2025.tif
- 09_Validation/2025_Predicted_vs_Actual/Actual_LULC_2025.tif
Computes:
- Overall Accuracy, Cohen's Kappa
- Per-class & Macro Precision, Recall, F1-score, IoU
- Commission Error & Omission Error
- Confusion Matrix
- Built-up Area Difference (km^2 and %)
- Spatial Agreement / Disagreement Map (Agreement_Map_2025.tif)
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from raster_utils import (
    check_raster_alignment,
    align_raster_to_reference,
    compute_classification_metrics,
)


def main() -> None:
    config.ensure_directories()
    logger = config.setup_logger(
        "15_validate_2025_prediction",
        config.DIRS["step_08"] / "validate_2025_prediction.log",
    )
    logger.info("=" * 72)
    logger.info("STEP 15: INDEPENDENT VALIDATION — PREDICTED 2025 VS ACTUAL 2025 LULC")
    logger.info("=" * 72)

    pred_path = config.DIRS["predictions"] / "Predicted_LULC_2025.tif"
    actual_path = config.DIRS["validation_2025"] / "Actual_LULC_2025.tif"

    if not pred_path.exists():
        raise FileNotFoundError(f"Predicted 2025 LULC missing at {pred_path}. Run Step 13 first.")
    if not actual_path.exists():
        raise FileNotFoundError(f"Actual 2025 LULC missing at {actual_path}. Run Step 14 first.")

    # Verify spatial alignment before pixel-to-pixel comparison
    aligned, msg = check_raster_alignment(actual_path, pred_path)
    if not aligned:
        logger.warning(f"Alignment discrepancy detected ({msg}). Resampling Predicted 2025 to Actual 2025 grid...")
        aligned_pred = config.DIRS["validation_2025"] / "Predicted_LULC_2025_aligned.tif"
        align_raster_to_reference(
            pred_path, actual_path, aligned_pred,
            resampling=Resampling.nearest, dst_nodata=config.NODATA_LULC
        )
        pred_path = aligned_pred
    else:
        logger.info("Raster alignment check (Predicted 2025 vs Actual 2025): PASSED")

    with rasterio.open(actual_path) as s_act, rasterio.open(pred_path) as s_pred:
        act_arr = s_act.read(1)
        pred_arr = s_pred.read(1)
        profile = s_act.profile.copy()

    valid = (act_arr != config.NODATA_LULC) & (pred_arr != config.NODATA_LULC)
    y_true = act_arr[valid].astype(np.int32)
    y_pred = pred_arr[valid].astype(np.int32)

    metrics = compute_classification_metrics(y_true, y_pred)

    # Built-up area comparison
    act_bu_km2 = float(np.count_nonzero(y_true == 1)) * config.PIXEL_AREA_KM2
    pred_bu_km2 = float(np.count_nonzero(y_pred == 1)) * config.PIXEL_AREA_KM2
    bu_diff_km2 = pred_bu_km2 - act_bu_km2
    bu_diff_pct = 100.0 * bu_diff_km2 / max(act_bu_km2, 1e-6)

    bu_metrics = next(m for m in metrics["per_class"] if m["Class_ID"] == 1)

    summary_report = {
        "Overall_Accuracy": metrics["overall_accuracy"],
        "Cohens_Kappa": metrics["kappa"],
        "Macro_Precision": metrics["macro_precision"],
        "Macro_Recall": metrics["macro_recall"],
        "Macro_F1": metrics["macro_f1"],
        "Mean_IoU": metrics["mean_iou"],
        "Builtup_Precision": bu_metrics["Precision"],
        "Builtup_Recall": bu_metrics["Recall"],
        "Builtup_F1": bu_metrics["F1_Score"],
        "Builtup_IoU": bu_metrics["IoU"],
        "Builtup_Commission_Error": bu_metrics["Commission_Error"],
        "Builtup_Omission_Error": bu_metrics["Omission_Error"],
        "Actual_2025_Builtup_km2": round(act_bu_km2, 3),
        "Predicted_2025_Builtup_km2": round(pred_bu_km2, 3),
        "Builtup_Area_Difference_km2": round(bu_diff_km2, 3),
        "Builtup_Area_Difference_pct": round(bu_diff_pct, 2),
    }

    # Generate Spatial Agreement / Disagreement Map
    # 0: NoData
    # 1: Correct Built-up Hit (Both Built-up)
    # 2: Correct Non-Built-up Agreement (Both Non-Built-up & Exact Class Match)
    # 3: Built-up Commission Error (Predicted Built-up, Actually Non-Built-up)
    # 4: Built-up Omission Error (Predicted Non-Built-up, Actually Built-up)
    # 5: Non-Urban Class Confusion (Both Non-Built-up, Different Classes)
    agree_map = np.zeros_like(act_arr, dtype=np.uint8)
    agree_map[valid & (act_arr == 1) & (pred_arr == 1)] = 1
    agree_map[valid & (act_arr != 1) & (pred_arr != 1) & (act_arr == pred_arr)] = 2
    agree_map[valid & (act_arr != 1) & (pred_arr == 1)] = 3
    agree_map[valid & (act_arr == 1) & (pred_arr != 1)] = 4
    agree_map[valid & (act_arr != 1) & (pred_arr != 1) & (act_arr != pred_arr)] = 5

    out_dir = config.DIRS["validation_2025"]
    agree_profile = profile.copy()
    agree_profile.update(driver="GTiff", count=1, dtype="uint8", nodata=0, compress="lzw")
    with rasterio.open(out_dir / "Predicted_vs_Actual_Agreement_2025.tif", "w", **agree_profile) as dst:
        dst.write(agree_map, 1)

    # Save tabular and JSON validation artifacts
    per_class_df = pd.DataFrame(metrics["per_class"])
    per_class_df.to_csv(out_dir / "2025_per_class_validation_metrics.csv", index=False)

    cm_df = pd.DataFrame(
        metrics["confusion_matrix"],
        index=[f"Actual_{c}" for c in config.CLASS_NAMES],
        columns=[f"Predicted_{c}" for c in config.CLASS_NAMES],
    )
    cm_df.to_csv(out_dir / "2025_confusion_matrix.csv")

    with open(out_dir / "2025_validation_summary.json", "w", encoding="utf-8") as f:
        json.dump({**summary_report, "per_class": metrics["per_class"]}, f, indent=2)
    logger.info("2025 Map Agreement Summary:\n%s", json.dumps(summary_report, indent=2))
    logger.info("Per-Class Metrics:\n%s", per_class_df.to_string(index=False))
    logger.info("Confusion Matrix:\n%s", cm_df)
    logger.info("All 2025 comparison outputs saved in -> %s", out_dir)
    logger.info("Step 15 completed successfully.")


if __name__ == "__main__":
    main()
