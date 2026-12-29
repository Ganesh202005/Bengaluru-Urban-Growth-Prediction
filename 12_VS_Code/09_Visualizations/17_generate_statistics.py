"""
Script 17: Master Consolidated Statistical Report & Executive Summary Generator
Compiles all multi-temporal LULC area tables, annual urban expansion rates,
transition summaries, RF model evaluation metrics, 2020 hindcast metrics,
2025 forecast statistics, and 2025 Predicted-vs-Actual validation metrics into
consolidated Excel/CSV tables and an executive Markdown report in 13_Reports/.
"""

import sys
import json
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config


def main() -> None:
    config.ensure_directories()
    logger = config.setup_logger(
        "17_generate_statistics",
        config.DIRS["step_09"] / "generate_statistics.log",
    )
    logger.info("=" * 72)
    logger.info("STEP 17: GENERATING CONSOLIDATED STATISTICAL TABLES & EXECUTIVE REPORT")
    logger.info("=" * 72)

    reports_dir = config.DIRS["reports"]

    # 1. Master Multi-Temporal LULC Area Table (km^2 and %)
    area_tables = []
    for year in config.HISTORICAL_YEARS:
        p = config.DIRS["lulc"] / f"Bengaluru_LULC_{year}_area_stats.csv"
        if p.exists():
            df = pd.read_csv(p)
            df["Dataset"] = f"{year}_Historical"
            area_tables.append(df[["Dataset", "Class_ID", "Class_Name", "Pixel_Count", "Area_km2", "Percentage"]])

    pred_p = config.DIRS["predictions"] / "predicted_2025_lulc_statistics.csv"
    if pred_p.exists():
        dfp = pd.read_csv(pred_p)
        dfp["Dataset"] = "2025_Predicted"
        dfp["Area_km2"] = dfp["Predicted_2025_km2"]
        dfp["Pixel_Count"] = (dfp["Area_km2"] / config.PIXEL_AREA_KM2).round().astype(int)
        dfp["Percentage"] = dfp["Predicted_Share_pct"]
        area_tables.append(dfp[["Dataset", "Class_ID", "Class_Name", "Pixel_Count", "Area_km2", "Percentage"]])

    act_p = config.DIRS["validation_2025"] / "Actual_LULC_2025_area_stats.csv"
    if act_p.exists():
        dfa = pd.read_csv(act_p)
        dfa["Dataset"] = "2025_Actual"
        area_tables.append(dfa[["Dataset", "Class_ID", "Class_Name", "Pixel_Count", "Area_km2", "Percentage"]])

    master_area_df = pd.concat(area_tables, ignore_index=True) if area_tables else pd.DataFrame()
    if not master_area_df.empty:
        master_area_df.to_csv(reports_dir / "master_lulc_area_statistics_2010_2025.csv", index=False)
        pivot_km2 = master_area_df.pivot(index="Class_Name", columns="Dataset", values="Area_km2")
        pivot_km2.to_csv(reports_dir / "master_lulc_area_pivot_km2.csv")

    # 2. Load JSON evaluation summaries
    rf_eval_path = config.DIRS["validation"] / "rf_classifier_evaluation_report.json"
    hc_eval_path = config.DIRS["validation"] / "hindcast_2020_evaluation.json"
    val_2025_path = config.DIRS["validation_2025"] / "2025_validation_summary.json"
    change_csv = reports_dir / "urban_expansion_change_summary.csv"

    rf_eval = json.loads(rf_eval_path.read_text(encoding="utf-8")) if rf_eval_path.exists() else {}
    hc_eval = json.loads(hc_eval_path.read_text(encoding="utf-8")) if hc_eval_path.exists() else {}
    val_2025 = json.loads(val_2025_path.read_text(encoding="utf-8")) if val_2025_path.exists() else {}
    change_df = pd.read_csv(change_csv) if change_csv.exists() else pd.DataFrame()

    # 3. Generate Executive Markdown Summary Report
    md_lines = [
        "# Bengaluru Urban Expansion Prediction (2010–2025) — Statistical & Validation Report",
        "",
        "## 1. Multi-Temporal LULC Area Summary (km²)",
        "",
    ]
    if not master_area_df.empty:
        md_lines.append(pivot_km2.round(3).to_markdown())
        md_lines.append("")

    if not change_df.empty:
        md_lines.extend([
            "## 2. Urban Expansion & Land-Cover Conversion Rates",
            "",
            change_df.to_markdown(index=False),
            "",
        ])

    if rf_eval:
        ov = rf_eval.get("overall", {})
        md_lines.extend([
            "## 3. Random Forest LULC Classifier Accuracy (Held-out Spatial Validation)",
            "",
            f"- **Overall Accuracy:** {ov.get('overall_accuracy')}",
            f"- **Cohen's Kappa:** {ov.get('kappa')}",
            f"- **Macro F1-Score:** {ov.get('macro_f1')}",
            f"- **Mean IoU:** {ov.get('mean_iou')}",
            "",
        ])

    if hc_eval:
        md_lines.extend([
            "## 4. Historical Hindcasting Validation (2015 → 2020 Simulation vs. Actual 2020)",
            "",
            f"- **Overall Accuracy:** {hc_eval.get('overall_accuracy')}",
            f"- **Built-up IoU:** {hc_eval.get('builtup_iou')}",
            f"- **Figure of Merit (Overall / Built-up):** {hc_eval.get('overall_fom')} / {hc_eval.get('builtup_expansion_fom')}",
            f"- **Actual vs. Hindcast 2020 Built-up Area:** {hc_eval.get('actual_2020_builtup_km2')} km² vs. {hc_eval.get('hindcast_2020_builtup_km2')} km² ({hc_eval.get('builtup_area_error_pct')}% error)",
            "",
        ])

    if val_2025:
        md_lines.extend([
            "## 5. Independent 2025 Validation (Predicted 2025 vs. Actual 2025 Satellite Classification)",
            "",
            f"- **Overall Accuracy:** {val_2025.get('Overall_Accuracy')}",
            f"- **Cohen's Kappa:** {val_2025.get('Cohens_Kappa')}",
            f"- **Macro F1-Score:** {val_2025.get('Macro_F1')}",
            f"- **Built-up Precision / Recall / F1 / IoU:** {val_2025.get('Builtup_Precision')} / {val_2025.get('Builtup_Recall')} / {val_2025.get('Builtup_F1')} / {val_2025.get('Builtup_IoU')}",
            f"- **Built-up Commission / Omission Error:** {val_2025.get('Builtup_Commission_Error')} / {val_2025.get('Builtup_Omission_Error')}",
            f"- **Actual vs. Predicted 2025 Built-up Area:** {val_2025.get('Actual_2025_Builtup_km2')} km² vs. {val_2025.get('Predicted_2025_Builtup_km2')} km² (Diff: {val_2025.get('Builtup_Area_Difference_km2')} km² / {val_2025.get('Builtup_Area_Difference_pct')}%)",
            "",
        ])
    else:
        md_lines.extend([
            "## 5. Independent 2025 Validation Status",
            "",
            "- Actual 2025 imagery validation has not yet been executed. Once 2025 imagery is placed in `03_Processed_Data/` and `04_Indices/`, run `14_classify_actual_2025.py` and `15_validate_2025_prediction.py`.",
            "",
        ])

    report_md_path = reports_dir / "Bengaluru_Urban_Expansion_Executive_Report.md"
    report_md_path.write_text("
".join(md_lines), encoding="utf-8")

    logger.info(f"Master statistical report saved -> {report_md_path}")
    logger.info("Step 17 completed successfully.")


if __name__ == "__main__":
    main()
