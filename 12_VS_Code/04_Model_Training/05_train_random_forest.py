"""
Script 05: Random Forest LULC Classifier Training
Trains a multi-temporal Random Forest classifier on the 9 spectral + index features
(Blue, Green, Red, NIR, SWIR1, SWIR2, NDVI, NDWI, NDBI) using spatial-block cross-validation
and saves the trained model artifact + feature importance diagnostics to 07_ML_Models/.
"""

from asyncio.log import logger
import sys
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config


def main() -> None:
    config.ensure_directories()
    logger = config.setup_logger(
        "05_train_random_forest",
        config.DIRS["step_04"] / "train_random_forest.log",
    )
    logger.info("=" * 72)
    logger.info("STEP 05: TRAINING RANDOM FOREST LULC CLASSIFIER")
    logger.info("=" * 72)

    train_path = config.DIRS["training"] / "train_dataset_2010_2020.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Missing {train_path}. Run 04_prepare_training_dataset.py first.")

    train_df = pd.read_csv(train_path)
    X_train = train_df[config.FEATURE_NAMES].to_numpy(dtype=np.float32)
    y_train = train_df["class_id"].to_numpy(dtype=np.int32)
    groups = train_df["spatial_block"].to_numpy()

    logger.info(f"Training samples: {len(train_df):,} | Features ({len(config.FEATURE_NAMES)}): {config.FEATURE_NAMES}")
    logger.info(f"Hyperparameters: {config.RF_CLASSIFIER_PARAMS}")

    # Spatial GroupKFold Cross-Validation on training set to verify generalization without spatial leakage
    n_groups = len(np.unique(groups))
    n_splits = min(5, n_groups)
    if n_splits >= 2:
        gkf = GroupKFold(n_splits=n_splits)
        cv_clf = RandomForestClassifier(**config.RF_CLASSIFIER_PARAMS)
        cv_scores = cross_val_score(cv_clf, X_train, y_train, cv=gkf, groups=groups, scoring="f1_macro", n_jobs=-1)
        logger.info(
            f"Spatial {n_splits}-Fold CV Macro-F1: {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores):.4f})"
        )
    else:
        cv_scores = np.array([])

    # Fit final Random Forest model on full training set
    rf_model = RandomForestClassifier(**config.RF_CLASSIFIER_PARAMS)
    rf_model.fit(X_train, y_train)

    oob_score = float(getattr(rf_model, "oob_score_", np.nan))
    logger.info(f"Out-of-Bag (OOB) Accuracy: {oob_score:.4f}")

            # Feature importances
    importance_df = pd.DataFrame({
            "Feature": config.FEATURE_NAMES,
            "Importance": rf_model.feature_importances_
        }).sort_values(by="Importance", ascending=False)

    logger.info(
            "Feature Importances:\n%s",
            importance_df.to_string(index=False)
        )

    model_bundle = {
        "model": rf_model,
        "feature_names": config.FEATURE_NAMES,
        "class_ids": config.CLASS_IDS,
        "class_names": config.LULC_CLASSES,
        "oob_score": oob_score,
        "spatial_cv_f1_mean": float(np.mean(cv_scores)) if len(cv_scores) else None,
        "spatial_cv_f1_std": float(np.std(cv_scores)) if len(cv_scores) else None,
        "params": config.RF_CLASSIFIER_PARAMS,
    }

    model_path = config.DIRS["models"] / "rf_lulc_classifier.joblib"
    joblib.dump(model_bundle, model_path, compress=3)
    importance_df.to_csv(config.DIRS["models"] / "rf_feature_importances.csv", index=False)
    meta_path = config.DIRS["models"] / "rf_model_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "feature_names": config.FEATURE_NAMES,
                "class_map": config.LULC_CLASSES,
                "oob_score": round(oob_score, 4),
                "spatial_cv_f1_mean": round(float(np.mean(cv_scores)), 4) if len(cv_scores) else None,
                "n_train_samples": int(len(train_df)),
            },
            f,
            indent=2,
        )

    logger.info(f"Trained Random Forest model saved -> {model_path}")
    logger.info("Step 05 completed successfully.")


if __name__ == "__main__":
    main()
