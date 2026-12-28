"""
Shared geospatial and raster I/O utilities for memory-efficient window processing,
raster alignment verification, band stacking, and metric computation.
"""

from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.warp import reproject, Resampling
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    jaccard_score,
    cohen_kappa_score,
)

import config


def check_raster_alignment(ref_path: Path, target_path: Path, tol: float = 1e-3) -> Tuple[bool, str]:
    """
    Verify that `target_path` matches `ref_path` in CRS, resolution, shape, and affine transform.
    Returns (is_aligned, diagnostic_message).
    """
    with rasterio.open(ref_path) as ref, rasterio.open(target_path) as tgt:
        if ref.crs != tgt.crs:
            return False, f"CRS mismatch: {ref.crs} vs {tgt.crs}"
        if ref.shape != tgt.shape:
            return False, f"Shape mismatch: {ref.shape} vs {tgt.shape}"
        if not np.allclose(ref.res, tgt.res, atol=tol):
            return False, f"Resolution mismatch: {ref.res} vs {tgt.res}"
        if not np.allclose(tuple(ref.transform)[:6], tuple(tgt.transform)[:6], atol=tol):
            return False, f"Transform origin mismatch: {ref.transform} vs {tgt.transform}"
    return True, "Aligned"


def align_raster_to_reference(
    src_path: Path,
    ref_path: Path,
    dst_path: Path,
    resampling: Resampling = Resampling.bilinear,
    dst_nodata: Optional[float] = None,
) -> Path:
    """
    Reproject/resample `src_path` onto the exact grid of `ref_path` and save to `dst_path`.
    Uses tiled GeoTIFF compression.
    """
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(ref_path) as ref, rasterio.open(src_path) as src:
        profile = ref.profile.copy()
        nodata = dst_nodata if dst_nodata is not None else (src.nodata if src.nodata is not None else config.NODATA_FLOAT)
        profile.update(
            driver="GTiff",
            count=src.count,
            dtype=src.dtypes[0],
            nodata=nodata,
            compress="lzw",
            tiled=True,
            blockxsize=256,
            blockysize=256,
        )
        with rasterio.open(dst_path, "w", **profile) as dst:
            for band_idx in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, band_idx),
                    destination=rasterio.band(dst, band_idx),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=ref.transform,
                    dst_crs=ref.crs,
                    resampling=resampling,
                    src_nodata=src.nodata,
                    dst_nodata=nodata,
                )
    return dst_path


def get_aligned_index_paths(year: int, logger) -> Dict[str, Path]:
    """
    Ensure multiband stack and NDVI/NDWI/NDBI rasters exist and are spatially aligned.
    If an index raster is slightly misaligned with the multiband stack, creates an aligned
    copy in 03_Processed_Data without modifying the original input file.
    """
    rasters = config.get_year_rasters(year)
    mb_path = rasters["multiband"]
    if mb_path is None or not mb_path.exists():
        raise FileNotFoundError(
            f"Multiband raster for {year} not found in {config.DIRS['processed']} or {config.DIRS['clipped']}. "
            f"Please check filenames or set EXPLICIT_RASTER_PATHS['multiband_{year}'] in config.py."
        )

    aligned_paths = {"multiband": mb_path}
    for idx_name in config.SPECTRAL_INDICES:
        idx_path = rasters[idx_name]
        if idx_path is None or not idx_path.exists():
            raise FileNotFoundError(
                f"Precomputed {idx_name} raster for {year} not found in {config.DIRS['indices']}. "
                f"Please check filenames or set EXPLICIT_RASTER_PATHS['{idx_name.lower()}_{year}'] in config.py."
            )
        ok, msg = check_raster_alignment(mb_path, idx_path)
        if ok:
            aligned_paths[idx_name] = idx_path
        else:
            logger.warning(f"[{year}] {idx_name} misaligned with multiband ({msg}). Creating aligned cache...")
            cached = config.DIRS["processed"] / f"{idx_name}_{year}_aligned.tif"
            if not cached.exists():
                align_raster_to_reference(idx_path, mb_path, cached, resampling=Resampling.bilinear)
            aligned_paths[idx_name] = cached

    return aligned_paths


def _resolve_year(raster_path, year=None):
    """
    Resolve the imagery year.
    Prefer the explicitly supplied year; otherwise detect it from the filename.
    """
    supported_years = (2010, 2015, 2020, 2025)

    if year is not None:
        year = int(year)
        if year in supported_years:
            return year
        raise ValueError(
            f"Unsupported image year: {year}. "
            f"Supported years: {supported_years}"
        )

    path_text = str(raster_path)

    for supported_year in supported_years:
        if str(supported_year) in path_text:
            return supported_year

    raise ValueError(
        f"Could not determine image year from {raster_path}. "
        f"Pass an explicit year from {supported_years}."
    )


def read_feature_window(
    raster_paths: Dict[str, Path],
    window: Window,
    year: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Read nine features (six surface-reflectance bands plus NDVI, NDWI, NDBI).

    Landsat Collection 2 Level-2 DNs are converted to surface reflectance using
    reflectance = DN * 0.0000275 - 0.2. The year-specific band map prevents
    Landsat 7's thermal band (band 6) from being mistaken for SWIR2 (band 7).

    Returns a float32 feature cube (height, width, 9) and a valid-data mask.
    """
    image_year = _resolve_year(raster_paths["multiband"], year)
    band_order = config.MULTIBAND_ORDER_BY_YEAR[image_year]

    h, w = int(window.height), int(window.width)
    features = np.empty((h, w, 9), dtype=np.float32)
    valid_mask = np.ones((h, w), dtype=bool)

    with rasterio.open(raster_paths["multiband"]) as src:
        required_band = max(band_order.values())
        if src.count < required_band:
            raise ValueError(
                f"Year {image_year} requires band {required_band} for the configured "
                f"spectral stack, but {raster_paths['multiband']} contains only {src.count} bands. "
                "Check the VRT band order before continuing."
            )

        mb_nodata = src.nodata
        for idx, band_name in enumerate(config.SPECTRAL_BANDS):
            band_num = band_order[band_name]
            dn = src.read(band_num, window=window).astype(np.float32)

            # Build validity mask from the original stored DN values before scaling.
            valid_mask &= np.isfinite(dn)
            if mb_nodata is not None and not np.isnan(mb_nodata):
                valid_mask &= ~np.isclose(dn, mb_nodata)
            valid_mask &= (dn > 0.0) & (dn < 65535.0)

            # Collection 2 Level-2 surface-reflectance conversion.
            reflectance = (dn * config.LANDSAT_SR_SCALE) + config.LANDSAT_SR_OFFSET
            features[:, :, idx] = reflectance

    # Index rasters are already dimensionless; do not apply SR scaling to them.
    for offset, idx_name in enumerate(config.SPECTRAL_INDICES):
        feat_idx = 6 + offset
        with rasterio.open(raster_paths[idx_name]) as src:
            arr = src.read(1, window=window).astype(np.float32)
            features[:, :, feat_idx] = arr
            valid_mask &= np.isfinite(arr)
            if src.nodata is not None and not np.isnan(src.nodata):
                valid_mask &= ~np.isclose(arr, src.nodata)
            valid_mask &= (arr >= -1.5) & (arr <= 1.5)

    # Reject pixels where all six reflectance bands are effectively zero.
    non_zero_bands = np.any(np.abs(features[:, :, :6]) > 1e-6, axis=2)
    valid_mask &= non_zero_bands

    return features, valid_mask


def iter_windows(height: int, width: int, block_size: int = config.BLOCK_SIZE):
    """Yield rasterio Window objects covering (height, width) in chunks of `block_size`."""
    for row in range(0, height, block_size):
        h = min(block_size, height - row)
        for col in range(0, width, block_size):
            w = min(block_size, width - col)
            yield Window(col_off=col, row_off=row, width=w, height=h)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[int] = config.CLASS_IDS,
) -> Dict:
    """
    Compute comprehensive accuracy metrics:
    - Overall Accuracy, Cohen's Kappa
    - Per-class & Macro/Weighted Precision, Recall, F1-score, IoU (Jaccard)
    - Commission Error (1 - Precision) and Omission Error (1 - Recall)
    - Confusion Matrix
    """
    oa = float(accuracy_score(y_true, y_pred))
    kappa = float(cohen_kappa_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    iou = jaccard_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

    per_class = []
    for i, cid in enumerate(labels):
        per_class.append({
            "Class_ID": int(cid),
            "Class_Name": config.LULC_CLASSES[cid],
            "Support": int(support[i]),
            "Precision": round(float(prec[i]), 4),
            "Recall": round(float(rec[i]), 4),
            "F1_Score": round(float(f1[i]), 4),
            "IoU": round(float(iou[i]), 4),
            "Commission_Error": round(float(1.0 - prec[i]), 4),
            "Omission_Error": round(float(1.0 - rec[i]), 4),
        })

    return {
        "overall_accuracy": round(oa, 4),
        "kappa": round(kappa, 4),
        "macro_precision": round(float(np.mean(prec)), 4),
        "macro_recall": round(float(np.mean(rec)), 4),
        "macro_f1": round(float(np.mean(f1)), 4),
        "mean_iou": round(float(np.mean(iou)), 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }
