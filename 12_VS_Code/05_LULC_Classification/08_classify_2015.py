"""
Script 08: Classify Historical 2015 Landsat 8 OLI/TIRS Imagery into 5 LULC Classes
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
        "08_classify_2015",
        config.DIRS["step_05"] / "classify_2015.log",
    )
    logger.info("=" * 72)
    logger.info("STEP 08: LULC CLASSIFICATION FOR 2015 (LANDSAT 8 OLI/TIRS)")
    logger.info("=" * 72)

    out_path = config.DIRS["lulc"] / "Bengaluru_LULC_2015.tif"
    classify_year_imagery(year=2015, output_tif=out_path, logger=logger, save_confidence_tif=True)
    logger.info("Step 08 completed successfully.")


if __name__ == "__main__":
    main()
