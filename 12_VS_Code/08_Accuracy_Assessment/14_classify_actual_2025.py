
"""
Script 14: Classification of Actual 2025 Satellite Imagery.

Applies the existing trained Random Forest spectral classifier to 2025
Landsat imagery and saves the result to:

09_Validation/2025_Predicted_vs_Actual/Actual_LULC_2025.tif

Note:
This is a model-derived classification, not independent ground truth.
Comparison with the forecast measures map agreement.
"""

import sys
from pathlib import Path

# Add project code directory to Python path
CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

import config

# Import the shared classification function
sys.path.insert(0, str(config.DIRS["step_05"]))
from classify_raster_core import classify_year_imagery


def main() -> None:

    config.ensure_directories()

    logger = config.setup_logger(
        "14_classify_actual_2025",
        config.DIRS["step_08"] / "classify_actual_2025.log",
    )

    logger.info("=" * 72)
    logger.info("STEP 14: CLASSIFICATION OF ACTUAL 2025 SATELLITE IMAGERY")
    logger.info("=" * 72)

    # --------------------------------------------------
    # 1. Check 2025 input raster availability
    # --------------------------------------------------

    rasters_2025 = config.get_year_rasters(2025)

    missing = [
        name
        for name, raster_path in rasters_2025.items()
        if raster_path is None or not Path(raster_path).is_file()
    ]

    if missing:
        details = "\n".join(
            f"  {name}: {rasters_2025.get(name)}"
            for name in missing
        )

        raise FileNotFoundError(
            "2025 satellite inputs are missing:\n"
            f"{details}\n"
            "Check EXPLICIT_RASTER_PATHS in config.py."
        )

    logger.info("All 2025 input rasters found:")

    for name, raster_path in rasters_2025.items():
        logger.info("  %s: %s", name, raster_path)

    # --------------------------------------------------
    # 2. Define output path
    # --------------------------------------------------

    out_path = (
        config.DIRS["validation_2025"]
        / "Actual_LULC_2025.tif"
    )

    # Prevent accidental overwriting
    if out_path.exists():
        raise FileExistsError(
            f"Output already exists: {out_path}\n"
            "Rename or move the existing file before running again."
        )

    # --------------------------------------------------
    # 3. Classify actual 2025 imagery
    # --------------------------------------------------

    logger.info("Starting actual 2025 LULC classification...")

    classify_year_imagery(
        year=2025,
        output_tif=out_path,
        logger=logger,
        save_confidence_tif=True,
    )

    # --------------------------------------------------
    # 4. Completion
    # --------------------------------------------------

    logger.info("=" * 72)
    logger.info("STEP 14 COMPLETED SUCCESSFULLY")
    logger.info("Output: %s", out_path)
    logger.info("=" * 72)


if __name__ == "__main__":
    main()