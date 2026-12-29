"""
Master Sequential Workflow Runner for Bengaluru Urban Expansion Prediction.
Executes Scripts 01 through 17 in exact dependency order.
If actual 2025 satellite imagery is not yet placed in 03_Processed_Data/ and 04_Indices/,
it gracefully runs Steps 01–13 (historical classification, 2020 hindcasting, and 2025 prediction),
then skips Steps 14–15 with a clear notice, and generates maps & statistics (Steps 16–17).
"""

import sys
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

SCRIPTS = [
    ("01", "01_Raster_Inspection/01_inspect_rasters.py", True),
    ("02", "02_Training_Samples/02_generate_training_samples.py", True),
    ("03", "03_Data_Preparation/03_extract_features.py", True),
    ("04", "04_Model_Training/04_prepare_training_dataset.py", True),
    ("05", "04_Model_Training/05_train_random_forest.py", True),
    ("06", "08_Accuracy_Assessment/06_evaluate_classifier.py", True),
    ("07", "05_LULC_Classification/07_classify_2010.py", True),
    ("08", "05_LULC_Classification/08_classify_2015.py", True),
    ("09", "05_LULC_Classification/09_classify_2020.py", True),
    ("10", "06_Change_Detection/10_change_detection.py", True),
    ("11", "06_Change_Detection/11_transition_matrix.py", True),
    ("12", "07_Urban_Prediction/12_urban_expansion_modelling.py", True),
    ("13", "07_Urban_Prediction/13_predict_2025.py", True),
    ("14", "08_Accuracy_Assessment/14_classify_actual_2025.py", False),
    ("15", "08_Accuracy_Assessment/15_validate_2025_prediction.py", False),
    ("16", "09_Visualizations/16_generate_maps.py", True),
    ("17", "09_Visualizations/17_generate_statistics.py", True),
]


def main() -> None:
    code_root = Path(__file__).resolve().parent
    rasters_2025 = config.get_year_rasters(2025)
    has_2025 = all(v is not None and Path(v).exists() for v in rasters_2025.values())

    for step_id, rel_path, required in SCRIPTS:
        if not required and not has_2025:
            print(f"[SKIP] Step {step_id} ({rel_path}): Actual 2025 imagery not yet present.")
            continue

        script_path = code_root / rel_path
        print(f"
>>> RUNNING STEP {step_id}: {rel_path}")
        res = subprocess.run([sys.executable, str(script_path)], check=False)
        if res.returncode != 0:
            print(f"[ERROR] Step {step_id} failed with exit code {res.returncode}. Halting pipeline.")
            sys.exit(res.returncode)

    print("
All available pipeline steps completed successfully!")


if __name__ == "__main__":
    main()
