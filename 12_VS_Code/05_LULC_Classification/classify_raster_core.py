"""
Core memory-efficient raster classification engine using windowed GeoTIFF streaming.
Used by 07_classify_2010.py, 08_classify_2015.py, 09_classify_2020.py, and 14_classify_actual_2025.py.
"""

from pathlib import Path
from typing import Optional
import joblib
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import generic_filter
from tqdm import tqdm

import config
from raster_utils import get_aligned_index_paths, read_feature_window, iter_windows


def majority_postprocess(lulc_arr: np.ndarray, nodata_val: int = config.NODATA_LULC) -> np.ndarray:
    """
    Apply a gentle 3x3 modal filter to suppress isolated single-pixel salt-and-pepper noise
    while preserving urban road corridors, water bodies, and NoData boundaries.
    """
    def _mode_3x3(window_vals):
        center = window_vals[4]
        if center == nodata_val:
            return nodata_val
        valid = window_vals[window_vals != nodata_val].astype(np.int64)
        if len(valid) == 0:
            return nodata_val
        counts = np.bincount(valid)
        return int(np.argmax(counts))

    return generic_filter(lulc_arr, _mode_3x3, size=3, mode="nearest").astype(np.uint8)


def classify_year_imagery(
    year: int,
    output_tif: Path,
    logger,
    save_confidence_tif: bool = False,
    apply_majority_filter: bool = True,
) -> Path:
    """
    Classify the full-scene Bengaluru Landsat imagery for `year` in memory-efficient
    spatial blocks using the trained Random Forest model.
    """
    model_path = config.DIRS["models"] / "rf_lulc_classifier.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run 05_train_random_forest.py first.")

    bundle = joblib.load(model_path)
    rf_model = bundle["model"]

    aligned_paths = get_aligned_index_paths(year, logger)
    mb_path = aligned_paths["multiband"]
    output_tif.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(mb_path) as src:
        height, width = src.height, src.width
        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            count=1,
            dtype="uint8",
            nodata=config.NODATA_LULC,
            compress="lzw",
            tiled=True,
            blockxsize=256,
            blockysize=256,
        )

        conf_path: Optional[Path] = None
        if save_confidence_tif:
            conf_path = output_tif.with_name(output_tif.stem + "_confidence.tif")
            conf_profile = profile.copy()
            conf_profile.update(dtype="float32", nodata=config.NODATA_FLOAT)

        windows = list(iter_windows(height, width, config.BLOCK_SIZE))
        full_class_map = np.full((height, width), config.NODATA_LULC, dtype=np.uint8)
        full_conf_map = np.full((height, width), config.NODATA_FLOAT, dtype=np.float32) if save_confidence_tif else None

        logger.info(f"[{year}] Classifying {height}x{width} raster across {len(windows)} spatial blocks...")
        for win in tqdm(windows, desc=f"Classifying {year}", unit="block"):
            feats, valid = read_feature_window(aligned_paths, win)
            r0, c0 = win.row_off, win.col_off
            if not np.any(valid):
                continue

            X_block = feats[valid]
            preds = rf_model.predict(X_block).astype(np.uint8)

            block_out = np.full((win.height, win.width), config.NODATA_LULC, dtype=np.uint8)
            block_out[valid] = preds
            full_class_map[r0 : r0 + win.height, c0 : c0 + win.width] = block_out

            if save_confidence_tif and full_conf_map is not None:
                probs = rf_model.predict_proba(X_block)
                max_prob = np.max(probs, axis=1).astype(np.float32)
                block_conf = np.full((win.height, win.width), config.NODATA_FLOAT, dtype=np.float32)
                block_conf[valid] = max_prob
                full_conf_map[r0 : r0 + win.height, c0 : c0 + win.width] = block_conf

        if apply_majority_filter:
            logger.info(f"[{year}] Applying 3x3 modal post-classification filter...")
            full_class_map = majority_postprocess(full_class_map, config.NODATA_LULC)

        with rasterio.open(output_tif, "w", **profile) as dst:
            dst.write(full_class_map, 1)
            dst.update_tags(
                YEAR=str(year),
                SENSOR=config.SENSOR_MAP.get(year, "Landsat"),
                CLASSES=str(config.LULC_CLASSES),
            )

        if save_confidence_tif and conf_path is not None and full_conf_map is not None:
            with rasterio.open(conf_path, "w", **conf_profile) as cdst:
                cdst.write(full_conf_map, 1)

    # Compute and log class area summary (km^2)
    rows = []
    total_valid = int(np.count_nonzero(full_class_map != config.NODATA_LULC))
    for cid in config.CLASS_IDS:
        px_cnt = int(np.count_nonzero(full_class_map == cid))
        area_km2 = px_cnt * config.PIXEL_AREA_KM2
        pct = 100.0 * px_cnt / max(total_valid, 1)
        rows.append({
            "Year": year,
            "Class_ID": cid,
            "Class_Name": config.LULC_CLASSES[cid],
            "Pixel_Count": px_cnt,
            "Area_km2": round(area_km2, 4),
            "Percentage": round(pct, 2),
        })

    area_df = pd.DataFrame(rows)
    area_csv = output_tif.with_name(output_tif.stem + "_area_stats.csv")
    area_df.to_csv(area_csv, index=False)
    logger.info(f"[{year}] Classification saved -> {output_tif}")
    logger.info(
    "[%s] Area Summary:\n%s",
    year,
    area_df.to_string(index=False)
)
    return output_tif
