"""
Script 06: Independent Validation Evaluation of the Random Forest LULC Classifier
Evaluates the trained Random Forest model on the held-out spatial-block validation set
(overall across 2010–2020 AND stratified by individual year: 2010, 2015, 2020).
Computes Overall Accuracy, Kappa, Precision, Recall, F1-score, IoU, Commission/Omission
errors, and Confusion Matrices.
"""

import sys
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from raster_utils import compute_classification_metrics


def main() -> None:
    config.ensure_directories()
    logger = config.setup_logger(
        "06_evaluate_classifier",
        config.DIRS["step_08"] / "evaluate_classifier.log",
    )
    logger.info("=" * 72)
    logger.info("STEP 06: EVALUATING RANDOM FOREST LULC CLASSIFIER ON HELD-OUT VALIDATION SET")
    logger.info("=" * 72)

    model_path = config.DIRS["models"] / "rf_lulc_classifier.joblib"
    val_path = config.DIRS["training"] / "validation_dataset_2010_2020.csv"
    if not model_path.exists() or not val_path.exists():
        raise FileNotFoundError("Missing trained model or validation dataset. Run Steps 04 and 05 first.")

    bundle = joblib.load(model_path)
    rf_model = bundle["model"]
    val_df = pd.read_csv(val_path)

    X_val = val_df[config.FEATURE_NAMES].to_numpy(dtype=np.float32)
    y_val = val_df["class_id"].to_numpy(dtype=np.int32)
    y_pred = rf_model.predict(X_val)

    overall_metrics = compute_classification_metrics(y_val, y_pred)
    logger.info(f"Overall Validation Accuracy: {overall_metrics['overall_accuracy']:.4f}")
    logger.info(f"Cohen's Kappa:               {overall_metrics['kappa']:.4f}")
    logger.info(f"Macro F1-Score:              {overall_metrics['macro_f1']:.4f}")
    logger.info(f"Mean IoU (Jaccard):          {overall_metrics['mean_iou']:.4f}")

    per_class_df = pd.DataFrame(overall_metrics["per_class"])
    logger.info(
            "Per-Class Validation Metrics (All Historical Years):\n%s",
            per_class_df.to_string(index=False)
        )

    cm_df = pd.DataFrame(
        overall_metrics["confusion_matrix"],
        index=[f"True_{c}" for c in config.CLASS_NAMES],
        columns=[f"Pred_{c}" for c in config.CLASS_NAMES],
    )
    logger.info("Confusion Matrix:\n%s", cm_df.to_string())


    # Per-year breakdown (2010, 2015, 2020)
    yearly_metrics = {}
    for year in config.HISTORICAL_YEARS:
        sub_mask = (val_df["year"] == year).to_numpy()
        if np.any(sub_mask):
            ym = compute_classification_metrics(y_val[sub_mask], y_pred[sub_mask])
            yearly_metrics[str(year)] = ym
            logger.info(
                f"[{year}] OA: {ym['overall_accuracy']:.4f} | Kappa: {ym['kappa']:.4f} | "
                f"Macro F1: {ym['macro_f1']:.4f} | Mean IoU: {ym['mean_iou']:.4f}"
            )

    # Save reports to 09_Validation and 13_Reports
    per_class_df.to_csv(config.DIRS["validation"] / "rf_validation_per_class_metrics.csv", index=False)
    cm_df.to_csv(config.DIRS["validation"] / "rf_validation_confusion_matrix.csv")

    full_report = {
        "overall": overall_metrics,
        "by_year": yearly_metrics,
    }
    report_json = config.DIRS["validation"] / "rf_classifier_evaluation_report.json"
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    logger.info(f"Validation evaluation report saved -> {report_json}")
    logger.info("Step 06 completed successfully.")


if __name__ == "__main__":
    main()
