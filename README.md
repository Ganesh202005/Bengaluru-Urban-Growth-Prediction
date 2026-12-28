## Urban Growth Prediction Using Machine Learning

A geospatial machine learning project to analyse historical Land Use/Land Cover (LULC) changes and predict urban growth in Bengaluru, India, using Landsat satellite imagery, Random Forest classification, and geospatial analysis.

## 1. Project Overview

Urban expansion is an important indicator of urban development. This project explores how satellite remote sensing and machine learning can be used to understand historical urban growth and estimate future urban expansion.

The project uses multi-temporal Landsat imagery to:

- Classify Land Use/Land Cover (LULC).
- Extract spectral indices such as NDVI, NDWI and NDBI.
- Analyse historical land-use changes.
- Identify urban expansion patterns.
- Train Random Forest machine learning models.
- Predict future urban growth.
- Compare predicted LULC with a separately classified satellite image.

**Study Area:** Bengaluru, Karnataka, India  
**Satellite Data:** Landsat 7 ETM+ and Landsat 8/9 OLI  
**Spatial Resolution:** 30 metres  
**Coordinate Reference System:** EPSG:32643  
**Programming Language:** Python

## 2. Technologies Used

- Python
- QGIS
- Rasterio
- GeoPandas
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Joblib
- Landsat Collection 2 Level-2 imagery

## 3. Project Folder Structure

The repository contains the scripts, trained models, selected results and documentation.

```text
Bengaluru-Urban-Growth-Prediction/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── scripts/
│   ├── 01_Raster_Inspection/
│   ├── 02_Training_Samples/
│   ├── 03_Data_Preparation/
│   ├── 04_Model_Training/
│   ├── 05_LULC_Classification/
│   ├── 06_Change_Detection/
│   ├── 07_Urban_Prediction/
│   └── 08_Accuracy_Assessment/
│
├── models/
│   ├── rf_lulc_classifier.joblib
│   ├── rf_urban_transition_model.joblib
│   └── rf_model_metadata.json
│
├── results/
│   ├── maps/
│   ├── predictions/
│   ├── validation/
│   └── statistics/
│
├── figures/
├── documentation/
├── qgis/
└── notebooks/
```

Folder names may vary slightly depending on the scripts and outputs included in the repository.

## 4. Data Requirements

**Important: Satellite imagery is not included in this repository.**

Users must download their own satellite imagery before running the complete workflow.

Recommended data source:

- [USGS EarthExplorer](https://earthexplorer.usgs.gov/)

### Recommended Satellite Data

Download Landsat Collection 2 Level-2 Surface Reflectance imagery covering Bengaluru.

| Year | Recommended Satellite |
|---|---|
| 2010 | Landsat 7 ETM+ |
| 2015 | Landsat 8 OLI |
| 2020 | Landsat 8 OLI |
| 2025 | Landsat 8/9 OLI |

Choose imagery that:
- Covers the complete study area.
- Has minimal cloud cover.
- Uses Collection 2 Level-2 Surface Reflectance products.
- Contains the required spectral bands.

### Required Spectral Bands

| Band | Description |
|---|---|
| Blue | Blue wavelength |
| Green | Green wavelength |
| Red | Red wavelength |
| NIR | Near Infrared |
| SWIR1 | Shortwave Infrared 1 |
| SWIR2 | Shortwave Infrared 2 |

For Landsat 7 and Landsat 8/9, the corresponding band numbers differ. Ensure that the scripts use the correct band mapping for each satellite.

### Landsat Surface Reflectance Scaling

For Landsat Collection 2 Level-2 Surface Reflectance data, apply:

`Surface Reflectance = DN × 0.0000275 - 0.2`

Make sure the preprocessing scripts apply the appropriate scaling and quality masking.

## 5. Where to Place the Data

After downloading the satellite imagery, create a data directory in the project root.

Recommended structure:

```text
Bengaluru-Urban-Growth-Prediction/
│
├── data/
│   ├── raw/
│   │   ├── 2010/
│   │   ├── 2015/
│   │   ├── 2020/
│   │   └── 2025/
│   │
│   ├── processed/
│   │   ├── 2010/
│   │   ├── 2015/
│   │   ├── 2020/
│   │   └── 2025/
│   │
│   └── indices/
│       ├── NDVI/
│       ├── NDWI/
│       └── NDBI/
```

Place the original downloaded Landsat files in the appropriate `data/raw/` year folders.

**Note:** The repository's scripts and configuration may need to be updated to point to this data structure. Follow the paths and filenames specified in the configuration file before executing the workflow.

## 6. Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Bengaluru-Urban-Growth-Prediction.git
```

### Step 2: Enter the Project Directory

```bash
cd Bengaluru-Urban-Growth-Prediction
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

## 7. How to Run the Project

The scripts are organised into folders according to their processing stages.

Recommended execution order:

| Stage | Folder | Purpose |
|---|---|---|
| 1 | 01_Raster_Inspection | Inspect satellite imagery and raster properties |
| 2 | 02_Training_Samples | Generate training samples |
| 3 | 03_Data_Preparation | Prepare and align raster datasets |
| 4 | 04_Model_Training | Train machine learning models |
| 5 | 05_LULC_Classification | Generate LULC classifications |
| 6 | 06_Change_Detection | Analyse historical LULC changes |
| 7 | 07_Urban_Prediction | Predict future urban expansion |
| 8 | 08_Accuracy_Assessment | Compare predicted and reference classification maps |

### Running Individual Scripts

Navigate to the script directory:

```bash
cd scripts
```

Run the scripts using Python. For example:

```bash
python 01_Raster_Inspection/01_inspect_rasters.py
```

**Important:** Script filenames and execution order should be checked against the actual repository. Some scripts depend on outputs generated by earlier stages.

Before running:

1. Download and organise the required satellite imagery.
2. Update the data paths in the configuration file.
3. Check that all required input rasters are available.
4. Ensure all rasters use compatible CRS, resolution, extent and dimensions.
5. Execute the scripts in the correct workflow order.

## 8. Machine Learning Approach

The project uses Random Forest-based machine learning for LULC classification and urban transition modelling.

The spectral and derived features include:

- Blue
- Green
- Red
- Near Infrared (NIR)
- Shortwave Infrared 1 (SWIR1)
- Shortwave Infrared 2 (SWIR2)
- NDVI
- NDWI
- NDBI

### Spectral Indices

**NDVI – Normalized Difference Vegetation Index**

Used to identify vegetation distribution.

**NDWI – Normalized Difference Water Index**

Used to identify water-related features.

**NDBI – Normalized Difference Built-up Index**

Used to identify built-up areas.

### LULC Classification

The project considers five major classes:

1. Built-up
2. Vegetation
3. Water
4. Agricultural Land
5. Barren Land

## 9. Project Results

The project generates:

- Historical LULC classification maps.
- LULC change detection maps.
- Urban growth prediction maps.
- Predicted-versus-classified comparison maps.
- Confusion matrices.
- Per-class evaluation metrics.
- Statistical summaries of land-cover areas.

### 2025 Comparison Results

The current model-derived comparison produced the following results:

| Metric | Result |
|---|---:|
| Overall Agreement | 54.60% |
| Cohen's Kappa | 0.370 |
| Macro F1-Score | 0.4387 |
| Mean IoU | 0.3031 |
| Built-up Precision | 43.86% |
| Built-up Recall | 81.43% |
| Built-up F1-Score | 57.01% |

**Important interpretation:** These results measure agreement between the predicted 2025 map and a separately classified 2025 satellite image. The comparison image was classified using the same trained Random Forest model. Therefore, these metrics should not be interpreted as independent ground-truth validation or as a definitive measure of real-world forecasting accuracy.

Independent validation would require reliable reference data, such as manually interpreted samples or independently verified land-cover information.

## 10. Limitations

- Classification quality depends on satellite image quality and training samples.
- Cloud contamination and missing pixels can affect results.
- Different Landsat sensors may introduce spectral differences.
- Spatial alignment is essential for reliable change detection.
- Model-derived reference classifications can introduce evaluation bias.
- Urban growth predictions are estimates based on historical patterns and model assumptions.

## 11. Future Improvements

Potential improvements include:

- Incorporating road-network accessibility.
- Adding population density and demographic information.
- Including terrain and slope variables.
- Testing additional machine learning algorithms.
- Using independently verified training and validation samples.
- Comparing predictions across multiple future time periods.
- Developing interactive visualisation through QGIS or a web GIS platform.

## 12. Contributions

Contributions, suggestions and improvements are welcome.

You can fork this repository, experiment with different machine learning algorithms, use other study areas, or improve the geospatial processing workflow.

## 13. Author

**Project:** Bengaluru Urban Growth Prediction Using Machine Learning

**Field:** Geoinformatics | Remote Sensing | GIS | Machine Learning

---

If you find this project useful, consider giving the repository a ⭐ on GitHub.
