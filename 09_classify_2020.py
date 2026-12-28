"""
Script 09: Classify Historical 2020 Landsat 8 OLI/TIRS Imagery into 5 LULC Classes
Saves classified GeoTIFF and area summary to 05_LULC_Classification/.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from classify_raster_core import classify_year_imagery


def main() -> None:
    config.ensure_directories()
    logger = config.setup_logger(
        "09_classify_2020",
        config.DIRS["step_05"] / "classify_2020.log",
    )
    logger.info("=" * 72)
    logger.info("STEP 09: LULC CLASSIFICATION FOR 2020 (LANDSAT 8 OLI/TIRS)")
    logger.info("=" * 72)

    out_path = config.DIRS["lulc"] / "Bengaluru_LULC_2020.tif"
    classify_year_imagery(year=2020, output_tif=out_path, logger=logger, save_confidence_tif=True)
    logger.info("Step 09 completed successfully.")


if __name__ == "__main__":
    main()
