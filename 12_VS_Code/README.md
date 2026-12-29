# Bengaluru Urban Expansion Prediction Using Machine Learning and Landsat Satellite Imagery

## 1. Project Overview
This repository provides a complete, end-to-end geospatial machine learning and spatio-temporal cellular automata pipeline to map historical Land Use / Land Cover (LULC) dynamics in **Bengaluru, Karnataka, India** (`2010`, `2015`, `2020`), validate historical urban growth simulation via **2020 hindcasting**, forecast **2025** urban expansion, and perform an independent accuracy assessment against **actual 2025 satellite imagery**.

### LULC Classification Schema
| Class ID | Class Name | Description |
| :--- | :--- | :--- |
| **1** | Built-up | Residential, commercial, industrial, IT corridors, transportation infrastructure, impervious concrete/asphalt |
| **2** | Vegetation | Urban tree canopy, parks (Cubbon Park, Lalbagh), scrubland, agroforestry plantations |
| **3** | Water | Lakes/tanks (Bellandur, Varthur, Hebbal, Ulsoor, Yelahanka), reservoirs, open channels |
| **4** | Agricultural land | Peri-urban irrigated and rainfed croplands |
| **5** | Barren land | Exposed soil, rocky outcrops, cleared construction sites, dry fallow land |

---

## 2. Directory Structure (`D:\Bengaluru_Urban_Expansion`)
```text
Bengaluru_Urban_Expansion/
├── 01_Raw_Data/                  # Original Landsat scenes
├── 02_Clipped_Data/              # Bands clipped to Bengaluru AOI (EPSG:32643, 30m)
├── 03_Processed_Data/            # Multiband VRT / GeoTIFF stacks (2010, 2015, 2020, 2025)
├── 04_Indices/                   # Precomputed NDVI, NDWI, NDBI rasters per year
├── 05_LULC_Classification/       # Classified LULC GeoTIFFs & change detection rasters
├── 06_Training_Data/             # Automated stratified samples (.gpkg/.csv) & extracted features
├── 07_ML_Models/                 # Serialized Random Forest classifier & transition potential models
├── 08_Predictions/               # Predicted 2025 LULC & Urban Expansion Probability GeoTIFFs
├── 09_Validation/                # Classifier metrics, 2020 hindcast report & 2025 validation
│   └── 2025_Predicted_vs_Actual/ # Independent 2025 classification & comparison metrics
├── 10_Maps_and_Layouts/          # 300 DPI cartographic maps and statistical charts
├── 11_QGIS_Project/              # Existing QGIS workspace files
├── 12_VS_Code/                   # Complete Python codebase, config, notebook & docs
│   ├── config.py
│   ├── raster_utils.py
│   ├── run_all.py
│   ├── requirements.txt
│   ├── README.md
│   ├── Bengaluru_Urban_Expansion_Analysis.ipynb
│   ├── 01_Raster_Inspection/01_inspect_rasters.py
│   ├── 02_Training_Samples/02_generate_training_samples.py
│   ├── 03_Data_Preparation/03_extract_features.py
│   ├── 04_Model_Training/04_prepare_training_dataset.py
│   ├── 04_Model_Training/05_train_random_forest.py
│   ├── 05_LULC_Classification/07_classify_2010.py
│   ├── 05_LULC_Classification/08_classify_2015.py
│   ├── 05_LULC_Classification/09_classify_2020.py
│   ├── 06_Change_Detection/10_change_detection.py
│   ├── 06_Change_Detection/11_transition_matrix.py
│   ├── 07_Urban_Prediction/12_urban_expansion_modelling.py
│   ├── 07_Urban_Prediction/13_predict_2025.py
│   ├── 08_Accuracy_Assessment/06_evaluate_classifier.py
│   ├── 08_Accuracy_Assessment/14_classify_actual_2025.py
│   ├── 08_Accuracy_Assessment/15_validate_2025_prediction.py
│   ├── 09_Visualizations/16_generate_maps.py
│   └── 09_Visualizations/17_generate_statistics.py
├── 13_Reports/                   # Consolidated CSV/Markdown statistical reports
└── 14_Documentation/             # Methodology.md
```

---

## 3. Input Data Requirements
Place your existing QGIS-preprocessed files in `03_Processed_Data/` and `04_Indices/` with the year (`2010`, `2015`, `2020`, and `2025` for validation) in each filename:
1. **Multiband VRT/GeoTIFF (`03_Processed_Data/`):** 6 optical bands in order `1: Blue, 2: Green, 3: Red, 4: NIR, 5: SWIR1, 6: SWIR2` (`EPSG:32643`, `30 m`).
2. **Precomputed Spectral Indices (`04_Indices/`):** Single-band GeoTIFFs containing `ndvi`, `ndwi`, and `ndbi` plus the year in their filenames (e.g., `Bengaluru_2010_NDVI.tif`).
3. **Optional External Reference Land-Cover (`06_Training_Data/`):** If you have reference rasters/vectors (e.g., ESA WorldCover, Copernicus CGLS-LC100, GHSL, or NRSC Bhuvan LULC), place them in `06_Training_Data/` with `reference_<year>` in the filename. Otherwise, Script 02 automatically performs multi-index pure-pixel consensus masking.

*(If your filenames follow a custom convention, set `EXPLICIT_RASTER_PATHS` in `config.py`.)*

---

## 4. Installation Instructions (VS Code / Windows)
Open a terminal inside `D:\Bengaluru_Urban_Expansion\12_VS_Code`:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 5. How to Execute the Workflow
### Option A: Run the Entire Pipeline Automatically
```powershell
python run_all.py
```
### Option B: Run Individual Scripts Sequentially
```powershell
python 01_Raster_Inspection/01_inspect_rasters.py
python 02_Training_Samples/02_generate_training_samples.py
python 03_Data_Preparation/03_extract_features.py
python 04_Model_Training/04_prepare_training_dataset.py
python 04_Model_Training/05_train_random_forest.py
python 08_Accuracy_Assessment/06_evaluate_classifier.py
python 05_LULC_Classification/07_classify_2010.py
python 05_LULC_Classification/08_classify_2015.py
python 05_LULC_Classification/09_classify_2020.py
python 06_Change_Detection/10_change_detection.py
python 06_Change_Detection/11_transition_matrix.py
python 07_Urban_Prediction/12_urban_expansion_modelling.py
python 07_Urban_Prediction/13_predict_2025.py
# When actual 2025 satellite data is available:
python 08_Accuracy_Assessment/14_classify_actual_2025.py
python 08_Accuracy_Assessment/15_validate_2025_prediction.py
# Final visualizations and consolidated reports:
python 09_Visualizations/16_generate_maps.py
python 09_Visualizations/17_generate_statistics.py
```

---

## 6. Machine Learning & Evaluation Methodology
- **LULC Classifier:** Multi-temporal Random Forest (`300` trees, `max_depth=22`, `balanced_subsample` class weighting) trained on 9 predictors (`Blue, Green, Red, NIR, SWIR1, SWIR2, NDVI, NDWI, NDBI`) using **1.5 km spatial-block cross-validation** to eliminate spatial autocorrelation leakage.
- **Urban Expansion Model:** Hybrid **Random Forest Transition Potential + Cellular Automata + Markov Chain (RF-CA-Markov)** model incorporating Euclidean distance to existing urban cores and water bodies, multi-scale focal neighborhood urban densities (`3x3`, `7x7`, `15x15`), surrounding vegetation/agricultural shares, spectral indices, and prior 5-year urban expansion momentum.
- **Evaluation Metrics:** Overall Accuracy (OA), Cohen's $\kappa$, per-class & macro Precision, Recall, F1-score, Intersection-over-Union (IoU), Commission & Omission Errors, Pontius Figure of Merit (FoM), and Built-up Area Difference (km² and %).
