"""
Configuration module for Bengaluru Urban Expansion Prediction Project.
Centralizes all directory paths, raster discovery rules, class definitions,
machine learning hyperparameters, and spatial modeling constants.
"""

import os
import sys
import glob
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ==============================================================================
# 1. PROJECT ROOT & DIRECTORY STRUCTURE
# ==============================================================================
# Automatically resolves D:\Bengaluru_Urban_Expansion when run from 12_VS_Code
# or any subfolder inside 12_VS_Code, with fallback to explicit path.
_CURRENT_FILE = Path(__file__).resolve()
if _CURRENT_FILE.parent.name == "12_VS_Code":
    PROJECT_ROOT = _CURRENT_FILE.parent.parent
elif "12_VS_Code" in _CURRENT_FILE.parts:
    idx = _CURRENT_FILE.parts.index("12_VS_Code")
    PROJECT_ROOT = Path(*_CURRENT_FILE.parts[:idx])
else:
    PROJECT_ROOT = Path(r"D:\Bengaluru_Urban_Expansion")

# Allow environment variable override if user moves the project directory
PROJECT_ROOT = Path(os.environ.get("BENGALURU_PROJECT_ROOT", str(PROJECT_ROOT)))

DIRS = {
    "raw": PROJECT_ROOT / "01_Raw_Data",
    "clipped": PROJECT_ROOT / "02_Clipped_Data",
    "processed": PROJECT_ROOT / "03_Processed_Data",
    "indices": PROJECT_ROOT / "04_Indices",
    "lulc": PROJECT_ROOT / "05_LULC_Classification",
    "training": PROJECT_ROOT / "06_Training_Data",
    "models": PROJECT_ROOT / "07_ML_Models",
    "predictions": PROJECT_ROOT / "08_Predictions",
    "validation": PROJECT_ROOT / "09_Validation",
    "validation_2025": PROJECT_ROOT / "09_Validation" / "2025_Predicted_vs_Actual",
    "maps": PROJECT_ROOT / "10_Maps_and_Layouts",
    "qgis": PROJECT_ROOT / "11_QGIS_Project",
    "code": PROJECT_ROOT / "12_VS_Code",
    "reports": PROJECT_ROOT / "13_Reports",
    "docs": PROJECT_ROOT / "14_Documentation",
    # Script-specific working/log subdirectories inside 12_VS_Code
    "step_01": PROJECT_ROOT / "12_VS_Code" / "01_Raster_Inspection",
    "step_02": PROJECT_ROOT / "12_VS_Code" / "02_Training_Samples",
    "step_03": PROJECT_ROOT / "12_VS_Code" / "03_Data_Preparation",
    "step_04": PROJECT_ROOT / "12_VS_Code" / "04_Model_Training",
    "step_05": PROJECT_ROOT / "12_VS_Code" / "05_LULC_Classification",
    "step_06": PROJECT_ROOT / "12_VS_Code" / "06_Change_Detection",
    "step_07": PROJECT_ROOT / "12_VS_Code" / "07_Urban_Prediction",
    "step_08": PROJECT_ROOT / "12_VS_Code" / "08_Accuracy_Assessment",
    "step_09": PROJECT_ROOT / "12_VS_Code" / "09_Visualizations",
}

def ensure_directories() -> None:
    """Create all project output directories if they do not exist."""
    for path in DIRS.values():
        path.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# 2. SPATIAL REFERENCE & TEMPORAL CONFIGURATION
# ==============================================================================
TARGET_CRS = "EPSG:32643"        # WGS 84 / UTM zone 43N (Bengaluru)
TARGET_RESOLUTION = 30.0         # 30 meters
PIXEL_AREA_M2 = TARGET_RESOLUTION * TARGET_RESOLUTION  # 900 m^2
PIXEL_AREA_KM2 = PIXEL_AREA_M2 / 1_000_000.0           # 0.0009 km^2

HISTORICAL_YEARS = [2010, 2015, 2020]
PREDICTION_YEAR = 2025
ALL_YEARS = [2010, 2015, 2020, 2025]

SENSOR_MAP = {
    2010: "Landsat 7 ETM+",
    2015: "Landsat 8 OLI/TIRS",
    2020: "Landsat 8 OLI/TIRS",
    2025: "Landsat 8/9 OLI/TIRS",
}

# ==============================================================================
# 3. LULC CLASS DEFINITIONS & PALETTE
# ==============================================================================
LULC_CLASSES: Dict[int, str] = {
    1: "Built-up",
    2: "Vegetation",
    3: "Water",
    4: "Agricultural land",
    5: "Barren land",
}

CLASS_IDS: List[int] = sorted(LULC_CLASSES.keys())
CLASS_NAMES: List[str] = [LULC_CLASSES[i] for i in CLASS_IDS]
NODATA_LULC: int = 0
NODATA_FLOAT: float = -9999.0

# Cartographic color palette (hex)
LULC_COLORS: Dict[int, str] = {
    1: "#D92B2B",  # Built-up: Crimson Red
    2: "#1B7837",  # Vegetation: Forest Green
    3: "#2166AC",  # Water: Deep Blue
    4: "#D9EF8B",  # Agricultural land: Pale Olive/Yellow-Green
    5: "#C2A578",  # Barren land: Tan/Sand
}

# ==============================================================================
# 4. RASTER BANDS, INDICES & AUTOMATIC FILE DISCOVERY
# ==============================================================================
SPECTRAL_BANDS = ["Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"]
SPECTRAL_INDICES = ["NDVI", "NDWI", "NDBI"]
FEATURE_NAMES = SPECTRAL_BANDS + SPECTRAL_INDICES  # 9 features total

# Band order is sensor/year-specific. These are 1-based band positions in the
# multiband VRT files created for this project.
# 2010 Landsat 7 stack contains SR_B1..SR_B5, ST_B6, SR_B7; therefore SWIR2 is 7.
# 2015/2020 Landsat 8 stacks contain SR_B2..SR_B7; therefore SWIR2 is 6.
MULTIBAND_ORDER_BY_YEAR = {
    2010: {"Blue": 1, "Green": 2, "Red": 3, "NIR": 4, "SWIR1": 5, "SWIR2": 7},
    2015: {"Blue": 1, "Green": 2, "Red": 3, "NIR": 4, "SWIR1": 5, "SWIR2": 6},
    2020: {"Blue": 1, "Green": 2, "Red": 3, "NIR": 4, "SWIR1": 5, "SWIR2": 6},
    2025: {"Blue": 1, "Green": 2, "Red": 3, "NIR": 4, "SWIR1": 5, "SWIR2": 6},
}

# Landsat Collection 2 Level-2 surface-reflectance scale and offset. Apply to
# spectral reflectance bands only; do not apply to NDVI/NDWI/NDBI rasters.
LANDSAT_SR_SCALE = 0.0000275
LANDSAT_SR_OFFSET = -0.2

# Optional explicit overrides (set Path objects here if auto-discovery needs guidance)
EXPLICIT_RASTER_PATHS: Dict[str, Optional[Path]] = {

    # Multiband rasters
    "multiband_2010": DIRS["processed"] / "2010" / "Bengaluru_2010_Multiband.vrt",
    "multiband_2015": DIRS["processed"] / "2015" / "Bengaluru_2015_Multiband.vrt",
    "multiband_2020": DIRS["processed"] / "2020" / "Bengaluru_2020_Multiband.vrt",
    "multiband_2025": DIRS["clipped"] / "2026" / "2025_vrt.vrt",

    "multiband_2025": DIRS["clipped"] / "2026" / "2025_vrt.vrt",

"ndvi_2025": DIRS["indices"] / "NDVI" / "NDVI_2025.tif",
"ndwi_2025": DIRS["indices"] / "NDWI" / "NDWI_2025.tif",
"ndbi_2025": DIRS["indices"] / "NDBI" / "NDBI_2025.tif",

    # NDVI
    "ndvi_2010": DIRS["indices"] / "NDVI" / "NDVI_2010.tif",
    "ndvi_2015": DIRS["indices"] / "NDVI" / "NDVI_2015.tif",
    "ndvi_2020": DIRS["indices"] / "NDVI" / "NDVI_2020.tif",
    "ndvi_2025": None,

    # NDWI
    "ndwi_2010": DIRS["indices"] / "NDWI" / "NDWI_2010.tif",
    "ndwi_2015": DIRS["indices"] / "NDWI" / "NDWI_2015.tif",
    "ndwi_2020": DIRS["indices"] / "NDWI" / "NDWI_2020.tif",
    "ndwi_2025": None,

    # NDBI
    "ndbi_2010": DIRS["indices"] / "NDBI" / "NDBI_2010.tif",
    "ndbi_2015": DIRS["indices"] / "NDBI" / "NDBI_2015.tif",
    "ndbi_2020": DIRS["indices"] / "NDBI" / "NDBI_2020.tif",
    "ndbi_2025": None,

    # Reference datasets
    "reference_2010": None,
    "reference_2015": None,
    "reference_2020": None,
    "reference_2025": None,

    # Bengaluru AOI
    "aoi_boundary": None,
}

def discover_raster(
    search_dirs: List[Path],
    year: int,
    keywords: List[str],
    extensions: Tuple[str, ...] = (".vrt", ".tif", ".tiff", ".img"),
    exclude_keywords: Optional[List[str]] = None,
) -> Optional[Path]:
    """
    Automatically locate a raster matching `year` and any of `keywords` across `search_dirs`.
    Prioritizes .vrt over .tif when multiband stacks are searched.
    """
    exclude_keywords = [k.lower() for k in (exclude_keywords or [])]
    year_str = str(year)
    candidates: List[Path] = []

    for directory in search_dirs:
        if not directory.exists():
            continue
        for root, _, filenames in os.walk(directory):
            for fname in filenames:
                fpath = Path(root) / fname
                if fpath.suffix.lower() not in extensions:
                    continue
                lower_name = fname.lower()
                if year_str not in lower_name:
                    continue
                if any(ex in lower_name for ex in exclude_keywords):
                    continue
                if any(kw.lower() in lower_name for kw in keywords):
                    candidates.append(fpath)

    if not candidates:
        return None

    # Sort by extension preference (.vrt first for multiband, then .tif) and shortest path
    ext_rank = {ext: idx for idx, ext in enumerate(extensions)}
    candidates.sort(key=lambda p: (ext_rank.get(p.suffix.lower(), 99), len(str(p))))
    return candidates[0]

def get_year_rasters(year: int) -> Dict[str, Optional[Path]]:
    """
    Retrieve paths for the multiband image and precomputed NDVI, NDWI, NDBI rasters
    for a given year, checking explicit configuration first and then auto-discovering.
    """
    multiband = EXPLICIT_RASTER_PATHS.get(f"multiband_{year}")
    if multiband is None or not Path(multiband).exists():
        multiband = discover_raster(
            search_dirs=[DIRS["processed"], DIRS["clipped"], DIRS["raw"]],
            year=year,
            keywords=["vrt", "stack", "multiband", "composite", "landsat", "clipped", "l7", "l8", "l9", "mosaic", "band"],
            extensions=(".vrt", ".tif", ".tiff"),
            exclude_keywords=["ndvi", "ndwi", "ndbi", "lulc", "class", "pred"],
        )

    indices_found: Dict[str, Optional[Path]] = {}
    for idx_name in SPECTRAL_INDICES:
        explicit = EXPLICIT_RASTER_PATHS.get(f"{idx_name.lower()}_{year}")
        if explicit is not None and Path(explicit).exists():
            indices_found[idx_name] = Path(explicit)
        else:
            indices_found[idx_name] = discover_raster(
                search_dirs=[DIRS["indices"], DIRS["processed"], DIRS["clipped"]],
                year=year,
                keywords=[idx_name.lower()],
                extensions=(".tif", ".tiff", ".vrt"),
            )

    return {
        "multiband": Path(multiband) if multiband else None,
        "NDVI": indices_found["NDVI"],
        "NDWI": indices_found["NDWI"],
        "NDBI": indices_found["NDBI"],
    }

def discover_reference_dataset(year: int) -> Optional[Path]:
    """
    Locate reliable external reference land-cover data (raster or vector) for `year`
    in 06_Training_Data or 01_Raw_Data (e.g., ESA WorldCover, Copernicus CGLS-LC100,
    GHSL, Dynamic World, or NRSC Bhuvan LULC).
    """
    explicit = EXPLICIT_RASTER_PATHS.get(f"reference_{year}")
    if explicit is not None and Path(explicit).exists():
        return Path(explicit)

    return discover_raster(
        search_dirs=[DIRS["training"], DIRS["raw"], DIRS["processed"]],
        year=year,
        keywords=["ref", "reference", "worldcover", "copernicus", "cgls", "ghsl", "dynamic", "bhuvan", "ground_truth", "truth", "label"],
        extensions=(".tif", ".tiff", ".vrt", ".gpkg", ".shp", ".geojson"),
        exclude_keywords=["sample", "candidate", "extracted", "pred"],
    )

# ==============================================================================
# 5. MACHINE LEARNING & MODELING PARAMETERS
# ==============================================================================
RANDOM_SEED = 42

# Sampling configuration
SAMPLES_PER_CLASS = 600          # Target stratified samples per class per year
MIN_SAMPLE_DISTANCE_M = 90.0     # Minimum 3-pixel (90m) spatial separation to reduce spatial autocorrelation
TRAIN_SPLIT_RATIO = 0.70         # 70% training, 30% validation (spatially blocked / stratified)
SPATIAL_BLOCK_SIZE_M = 1500.0    # 1.5 km spatial blocks for leak-free train/validation split

# Random Forest LULC Classifier hyperparameters
RF_CLASSIFIER_PARAMS = {
    "n_estimators": 300,
    "max_depth": 22,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "max_features": "sqrt",
    "class_weight": "balanced_subsample",
    "n_jobs": -1,
    "random_state": RANDOM_SEED,
    "oob_score": True,
}

# Random Forest Urban Transition Probability Model hyperparameters
RF_TRANSITION_PARAMS = {
    "n_estimators": 250,
    "max_depth": 16,
    "min_samples_split": 10,
    "min_samples_leaf": 5,
    "max_features": "sqrt",
    "class_weight": "balanced",
    "n_jobs": -1,
    "random_state": RANDOM_SEED,
}

# Cellular Automata (CA) + Markov + ML Transition Potential parameters
CA_NEIGHBORHOOD_RADIUS = 2       # 5x5 Moore neighborhood (2 pixels = 60m radius)
CA_ITERATIONS = 5                # Annual sub-steps for 5-year interval (1 step = 1 year)
CA_INERTIA_WEIGHT = 0.25         # Weight of neighborhood urban density vs ML transition probability

# Raster window processing block size (pixels) for memory efficiency
BLOCK_SIZE = 512

# ==============================================================================
# 6. LOGGING UTILITY
# ==============================================================================
def setup_logger(name: str, log_file: Optional[Path] = None) -> logging.Logger:
    """Configure standardized console and optional file logger."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    return logger