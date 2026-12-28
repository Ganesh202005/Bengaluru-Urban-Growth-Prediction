# Bengaluru Urban Growth Prediction Using Machine Learning

### A Geospatial Machine Learning Approach to Land Use/Land Cover Classification and Urban Expansion Prediction

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest-green)
![GIS](https://img.shields.io/badge/GIS-QGIS-brightgreen)
![Remote Sensing](https://img.shields.io/badge/Remote%20Sensing-Landsat-orange)
![Status](https://img.shields.io/badge/Project-Research%20Project-purple)

## Overview

Urban expansion is one of the major challenges associated with rapid urbanisation. Understanding how cities grow spatially is important for sustainable urban planning, infrastructure development and environmental management.

This project develops a machine learning-based geospatial workflow to analyse historical land use/land cover (LULC) patterns and predict potential urban expansion in Bengaluru, India.

Using Landsat satellite imagery, spectral indices, Random Forest classification and urban transition modelling, the project investigates changes in land cover and estimates future built-up areas.

The complete workflow combines remote sensing, GIS, Python programming and machine learning.

## Study Area

**Bengaluru, Karnataka, India**

Bengaluru is one of India's fastest-growing metropolitan regions. Its rapid urbanisation makes it an important case study for analysing land-cover transitions and urban growth patterns.

## Project Objectives

- Process and analyse Landsat satellite imagery.
- Generate spectral indices such as NDVI, NDWI and NDBI.
- Classify land use/land cover using Random Forest.
- Analyse historical LULC changes.
- Identify spatial patterns associated with urban expansion.
- Develop a machine learning-based urban transition model.
- Predict the 2025 LULC distribution.
- Compare the predicted 2025 map with a separately classified 2025 satellite image.

## Data Sources

The project uses Landsat satellite imagery for the following years:

| Year | Satellite data |
|---|---|
| 2010 | Landsat 7 ETM+ |
| 2015 | Landsat 8 OLI/TIRS |
| 2020 | Landsat 8 OLI/TIRS |
| 2025 | Landsat imagery |

The imagery is processed using a common projected coordinate reference system:

**EPSG:32643 — WGS 84 / UTM Zone 43N**

Spatial resolution: **30 metres**

Spectral indices:

- NDVI — Normalized Difference Vegetation Index
- NDWI — Normalized Difference Water Index
- NDBI — Normalized Difference Built-up Index

Data source: [USGS EarthExplorer](https://earthexplorer.usgs.gov/)

## Methodology

The project follows a multi-stage geospatial machine learning workflow.

### 1. Satellite Data Preprocessing

- Landsat imagery acquisition.
- Study-area clipping.
- Raster preparation and alignment.
- Multiband raster construction.
- Surface reflectance scaling.

### 2. Spectral Index Generation

Three spectral indices are calculated:

| Index | Purpose |
|---|---|
| NDVI | Vegetation identification |
| NDWI | Water feature identification |
| NDBI | Built-up area identification |

### 3. LULC Classification

A Random Forest classifier is used to classify the study area into five land-cover classes:

1. Built-up
2. Vegetation
3. Water
4. Agricultural land
5. Barren land

The classification workflow uses spectral bands and derived spectral indices as input features.

### 4. Historical Change Detection

Historical LULC maps are analysed to understand land-cover transitions and identify changes in built-up areas.

### 5. Urban Expansion Prediction

A machine learning-based urban transition model is developed to estimate the spatial distribution of potential urban growth.

The workflow uses historical land-cover information and spatial variables to model urban expansion.

### 6. 2025 Prediction and Comparison

The predicted 2025 LULC map is compared with a classification generated from 2025 satellite imagery.

The comparison includes:

- Confusion matrix
- Overall accuracy
- Cohen's Kappa
- Precision
- Recall
- F1-score
- Intersection over Union (IoU)
- Built-up area comparison

## Results

The predicted 2025 map and the separately classified 2025 map produced the following comparison results:

| Metric | Result |
|---|---:|
| Overall agreement | 54.60% |
| Cohen's Kappa | 0.370 |
| Macro F1-score | 0.4387 |
| Mean IoU | 0.3031 |
| Built-up precision | 43.86% |
| Built-up recall | 81.43% |
| Built-up F1-score | 57.01% |
| Built-up IoU | 39.87% |

### Built-up Area Comparison

| Map | Built-up area |
|---|---:|
| Predicted 2025 | 343.108 km² |
| Classified 2025 imagery | 184.797 km² |
| Difference | 158.311 km² |

The predicted map estimates a larger built-up area than the separately classified 2025 map. This difference highlights the challenges associated with modelling urban transitions and distinguishing built-up areas from other land-cover classes.

**Important validation note:** The comparison map is generated using the project's trained Random Forest classification workflow. Therefore, these metrics represent agreement between two model-derived maps, not independent ground-truth validation or independently established real-world prediction accuracy. Independent reference data and manually verified validation samples would be required for that.

## Technology Stack

| Technology | Application |
|---|---|
| Python | Main programming language |
| QGIS | Geospatial data processing and visualisation |
| Rasterio | Raster processing |
| GeoPandas | Geospatial vector operations |
| NumPy | Numerical operations |
| Pandas | Data analysis |
| Scikit-learn | Random Forest and machine learning |
| Matplotlib | Data visualisation |
| Joblib | Model persistence |
| Landsat | Satellite imagery |

## Repository Structure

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
│   ├── 08_Accuracy_Assessment/
│   └── 09_Visualizations/
│
├── models/
│
├── results/
│   ├── maps/
│   ├── statistics/
│   └── validation/
│
├── figures/
│
└── documentation/
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/Bengaluru-Urban-Growth-Prediction.git
```

Navigate into the project:

```bash
cd Bengaluru-Urban-Growth-Prediction
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

**Note:** The original satellite imagery and large intermediate raster files are not included. You must obtain the source data and configure the project paths before running the complete workflow.

## Limitations and Future Improvements

Potential improvements include:

- Independent validation using manually interpreted reference samples.
- Improved cloud and shadow masking.
- More robust training and validation sample design.
- Incorporation of road networks, population density and terrain variables.
- Comparison of Random Forest with XGBoost and other machine learning models.
- Scenario-based urban growth modelling.
- Integration of the results into an interactive GIS dashboard.

## Research Significance

This project demonstrates how remote sensing, GIS and machine learning can be integrated to investigate urban growth patterns.

It also provides a foundation for further research into spatial modelling, urban planning and geospatial artificial intelligence.

## Author

**MSc Geoinformatics Research Project**

Developed using Python, QGIS, Landsat satellite imagery and machine learning.

## Acknowledgements

- USGS for Landsat satellite imagery.
- QGIS for open-source geospatial analysis.
- The Python scientific computing and machine learning ecosystem.
