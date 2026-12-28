"""
Script 12: Spatio-Temporal Urban Expansion Modelling & Historical Hindcasting (2015 -> 2020)
Builds a hybrid Random Forest Transition Potential + Cellular Automata (RF-CA-Markov)
urban growth model:
1. Extracts spatial driving variables for non-urban pixels at time t:
   - Euclidean distance to existing Built-up core (km)
   - Euclidean distance to major arterial/ring-road proxy (linear high-NDBI/impervious corridors)
   - Euclidean distance to Water bodies (km)
   - Neighborhood Built-up density at 3x3 (90m), 7x7 (210m), and 15x15 (450m) focal windows
   - Neighborhood Vegetation & Agricultural share in 7x7 window
   - Local biophysical indicators (NDVI, NDWI, NDBI) at time t
   - Prior 5-year urban growth momentum (built-up expansion rate in surrounding 15x15 window)
2. Trains a Random Forest Urban Transition Potential Model on observed 2010 -> 2015 urban
   conversions (using 2010 spatial predictors + 2010->2015 transition target).
3. Performs MANDATORY HISTORICAL HINDCASTING:
   Uses ONLY pre-2020 information (2015 LULC + 2010–2015 Markov transition demand + RF model)
   to simulate 2020 LULC, and validates the hindcast against actual 2020 LULC (reporting
   Overall Accuracy, Figure of Merit (FoM), Built-up IoU, and Area Error) BEFORE forecasting 2025.
"""

import sys
import json
from pathlib import Path
from typing import Dict, Tuple
import joblib
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import distance_transform_edt, uniform_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, jaccard_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from raster_utils import align_raster_to_reference
from rasterio.enums import Resampling

SPATIAL_DRIVER_NAMES = [
    "initial_class",
    "dist_to_builtup_km",
    "dist_to_water_km",
    "nb_builtup_3x3",
    "nb_builtup_7x7",
    "nb_builtup_15x15",
    "nb_veg_7x7",
    "nb_agri_7x7",
    "nb_barren_7x7",
    "ndvi_t",
    "ndwi_t",
    "ndbi_t",
    "prior_urban_momentum_15x15",
]


def extract_spatial_drivers(
    lulc_t: np.ndarray,
    year_t: int,
    prior_bu_gain: np.ndarray,
    logger,
) -> np.ndarray:
    """
    Compute the 13 spatial & biophysical driving factor layers for all pixels at `year_t`.
    Returns float32 array of shape (height, width, 13).
    """
    h, w = lulc_t.shape
    valid = (lulc_t != config.NODATA_LULC)

    is_bu = (lulc_t == 1).astype(np.float32)
    is_veg = (lulc_t == 2).astype(np.float32)
    is_wat = (lulc_t == 3).astype(np.float32)
    is_agr = (lulc_t == 4).astype(np.float32)
    is_bar = (lulc_t == 5).astype(np.float32)

    # Distance transforms in kilometers (1 pixel = 0.03 km)
    dist_bu_km = distance_transform_edt(1.0 - is_bu).astype(np.float32) * (config.TARGET_RESOLUTION / 1000.0)
    dist_wat_km = distance_transform_edt(1.0 - is_wat).astype(np.float32) * (config.TARGET_RESOLUTION / 1000.0)

    # Multi-scale focal neighborhood densities
    nb_bu_3 = uniform_filter(is_bu, size=3, mode="nearest").astype(np.float32)
    nb_bu_7 = uniform_filter(is_bu, size=7, mode="nearest").astype(np.float32)
    nb_bu_15 = uniform_filter(is_bu, size=15, mode="nearest").astype(np.float32)

    nb_veg_7 = uniform_filter(is_veg, size=7, mode="nearest").astype(np.float32)
    nb_agr_7 = uniform_filter(is_agr, size=7, mode="nearest").astype(np.float32)
    nb_bar_7 = uniform_filter(is_bar, size=7, mode="nearest").astype(np.float32)

    momentum_15 = uniform_filter(prior_bu_gain.astype(np.float32), size=15, mode="nearest").astype(np.float32)

    # Align the three biophysical indices to the same common grid as the LULC raster.
    # This is essential because the original 2010 multiband grid differs from 2015/2020.
    reference_path = (
        config.DIRS["lulc"]
        / "Aligned_Common_Grid"
        / f"Bengaluru_LULC_{year_t}_Aligned.tif"
    )
    if not reference_path.exists():
        raise FileNotFoundError(
            f"Common-grid LULC reference missing for {year_t}: {reference_path}"
        )

    year_rasters = config.get_year_rasters(year_t)
    cache_dir = config.DIRS["processed"] / "Common_Grid_Indices"
    cache_dir.mkdir(parents=True, exist_ok=True)
    aligned_indices = {}

    for index_name in ("NDVI", "NDWI", "NDBI"):
        source_path = year_rasters.get(index_name)
        if source_path is None or not source_path.exists():
            raise FileNotFoundError(
                f"{index_name} raster missing for {year_t}: {source_path}"
            )

        aligned_path = cache_dir / f"{index_name}_{year_t}_CommonGrid.tif"
        align_raster_to_reference(
            source_path,
            reference_path,
            aligned_path,
            resampling=Resampling.bilinear,
            dst_nodata=config.NODATA_FLOAT,
        )
        aligned_indices[index_name] = aligned_path

    with rasterio.open(aligned_indices["NDVI"]) as src:
        ndvi_t = src.read(1).astype(np.float32)
    with rasterio.open(aligned_indices["NDWI"]) as src:
        ndwi_t = src.read(1).astype(np.float32)
    with rasterio.open(aligned_indices["NDBI"]) as src:
        ndbi_t = src.read(1).astype(np.float32)

    if ndvi_t.shape != (h, w) or ndwi_t.shape != (h, w) or ndbi_t.shape != (h, w):
        raise ValueError(
            f"Aligned index shape mismatch for {year_t}. "
            f"LULC={(h, w)}, NDVI={ndvi_t.shape}, "
            f"NDWI={ndwi_t.shape}, NDBI={ndbi_t.shape}"
        )

    # Sanitize any out-of-range index values
    ndvi_t = np.where((ndvi_t >= -1.5) & (ndvi_t <= 1.5), ndvi_t, 0.0)
    ndwi_t = np.where((ndwi_t >= -1.5) & (ndwi_t <= 1.5), ndwi_t, 0.0)
    ndbi_t = np.where((ndbi_t >= -1.5) & (ndbi_t <= 1.5), ndbi_t, 0.0)

    stack = np.stack(
        [
            lulc_t.astype(np.float32),
            dist_bu_km,
            dist_wat_km,
            nb_bu_3,
            nb_bu_7,
            nb_bu_15,
            nb_veg_7,
            nb_agr_7,
            nb_bar_7,
            ndvi_t,
            ndwi_t,
            ndbi_t,
            momentum_15,
        ],
        axis=-1,
    )
    stack[~valid] = np.nan
    return stack


def simulate_ca_markov_step(
    lulc_start: np.ndarray,
    transition_prob_map: np.ndarray,
    markov_prob_matrix: np.ndarray,
    target_new_builtup_pixels: int,
    n_iterations: int = config.CA_ITERATIONS,
    inertia_weight: float = config.CA_INERTIA_WEIGHT,
) -> np.ndarray:
    """
    Iterative Cellular Automata (CA) allocation combining:
    - ML-derived suitability probability (`transition_prob_map`)
    - Dynamic 5x5 neighborhood urban contagion at each annual sub-step
    - Water-body protection constraint (Water bodies are protected from urban conversion
      unless empirical transition matrix allows minor edge encroachment)
    - Markov chain macro-demand (`target_new_builtup_pixels`)
    """
    current_lulc = lulc_start.copy()
    valid = (current_lulc != config.NODATA_LULC)
    per_step_quota = max(1, int(round(target_new_builtup_pixels / max(n_iterations, 1))))

    for step in range(n_iterations):
        is_bu = (current_lulc == 1).astype(np.float32)
        dynamic_nb = uniform_filter(is_bu, size=2 * config.CA_NEIGHBORHOOD_RADIUS + 1, mode="nearest")

        # Eligible non-built-up pixels (protect core water bodies where NDWI/class==3)
        eligible = valid & (current_lulc != 1) & (current_lulc != 3)
        elig_r, elig_c = np.where(eligible)
        if len(elig_r) == 0:
            break

        # Combined CA-ML transition score
        scores = (
            (1.0 - inertia_weight) * transition_prob_map[elig_r, elig_c]
            + inertia_weight * dynamic_nb[elig_r, elig_c]
        )

        k = min(per_step_quota, len(scores))
        if k <= 0:
            break
        top_idx = np.argpartition(scores, -k)[-k:]
        current_lulc[elig_r[top_idx], elig_c[top_idx]] = 1

    # Also simulate non-urban class transitions (e.g., Agriculture <-> Barren / Vegetation)
    # using highest-probability off-diagonal Markov transitions on remaining non-urban pixels
    non_urban_unchanged = valid & (current_lulc != 1) & (current_lulc == lulc_start)
    for c_from in [2, 4, 5]:
        row_probs = markov_prob_matrix[c_from - 1].copy()
        row_probs[0] = 0.0  # Built-up already allocated via CA-ML
        row_probs[c_from - 1] = 0.0
        best_to = int(np.argmax(row_probs)) + 1
        conv_rate = float(row_probs[best_to - 1])
        if conv_rate > 0.05:
            cand_r, cand_c = np.where(non_urban_unchanged & (current_lulc == c_from))
            n_conv = int(round(len(cand_r) * conv_rate * 0.5))
            if n_conv > 0 and len(cand_r) > 0:
                rng = np.random.default_rng(config.RANDOM_SEED + c_from)
                chosen = rng.choice(len(cand_r), size=min(n_conv, len(cand_r)), replace=False)
                current_lulc[cand_r[chosen], cand_c[chosen]] = best_to

    return current_lulc


def compute_figure_of_merit(lulc_t0: np.ndarray, lulc_obs_t1: np.ndarray, lulc_sim_t1: np.ndarray) -> dict:
    """
    Compute Pontius et al. (2008) Figure of Merit (FoM) for land-change simulation:
      FoM = Hits / (Hits + Misses + False Alarms + Wrong Hits)
    """
    valid = (lulc_t0 != config.NODATA_LULC) & (lulc_obs_t1 != config.NODATA_LULC) & (lulc_sim_t1 != config.NODATA_LULC)
    obs_change = valid & (lulc_t0 != lulc_obs_t1)
    sim_change = valid & (lulc_t0 != lulc_sim_t1)

    hits = int(np.count_nonzero(obs_change & sim_change & (lulc_obs_t1 == lulc_sim_t1)))
    wrong_hits = int(np.count_nonzero(obs_change & sim_change & (lulc_obs_t1 != lulc_sim_t1)))
    misses = int(np.count_nonzero(obs_change & (~sim_change)))
    false_alarms = int(np.count_nonzero((~obs_change) & sim_change))

    denom = hits + wrong_hits + misses + false_alarms
    fom = hits / max(denom, 1)

    # Built-up specific change FoM
    obs_bu_gain = valid & (lulc_t0 != 1) & (lulc_obs_t1 == 1)
    sim_bu_gain = valid & (lulc_t0 != 1) & (lulc_sim_t1 == 1)
    bu_hits = int(np.count_nonzero(obs_bu_gain & sim_bu_gain))
    bu_misses = int(np.count_nonzero(obs_bu_gain & (~sim_bu_gain)))
    bu_fa = int(np.count_nonzero((~obs_bu_gain) & sim_bu_gain))
    bu_fom = bu_hits / max(bu_hits + bu_misses + bu_fa, 1)

    return {
        "overall_fom": round(float(fom), 4),
        "builtup_expansion_fom": round(float(bu_fom), 4),
        "hits_px": hits,
        "misses_px": misses,
        "false_alarms_px": false_alarms,
    }


def main() -> None:
    config.ensure_directories()
    logger = config.setup_logger(
        "12_urban_expansion_modelling",
        config.DIRS["step_07"] / "urban_expansion_modelling.log",
    )
    logger.info("=" * 72)
    logger.info("STEP 12: TEMPORAL URBAN EXPANSION MODELLING & 2020 HINDCAST VALIDATION")
    logger.info("=" * 72)

    aligned_dir = config.DIRS["lulc"] / "Aligned_Common_Grid"
    p2010 = aligned_dir / "Bengaluru_LULC_2010_Aligned.tif"
    p2015 = aligned_dir / "Bengaluru_LULC_2015_Aligned.tif"
    p2020 = aligned_dir / "Bengaluru_LULC_2020_Aligned.tif"
    for p in (p2010, p2015, p2020):
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}. Run Steps 07–09 first.")

    with rasterio.open(p2010) as s10, rasterio.open(p2015) as s15, rasterio.open(p2020) as s20:
        lulc_2010 = s10.read(1)
        lulc_2015 = s15.read(1)
        lulc_2020 = s20.read(1)
        profile = s20.profile.copy()

    if lulc_2010.shape != lulc_2015.shape or lulc_2015.shape != lulc_2020.shape:
        raise ValueError(
            "The aligned LULC rasters do not share the same dimensions: "
            f"2010={lulc_2010.shape}, 2015={lulc_2015.shape}, "
            f"2020={lulc_2020.shape}"
        )

    # 1. Extract spatial drivers for 2010 -> 2015 training epoch
    logger.info("Extracting spatial & biophysical drivers for 2010 (training epoch 2010->2015)...")
    zero_prior = np.zeros_like(lulc_2010, dtype=np.float32)
    drivers_2010 = extract_spatial_drivers(lulc_2010, 2010, zero_prior, logger)

    # Target: non-built-up in 2010 -> became Built-up (1) in 2015 vs remained non-built-up
    eligible_2010 = (
        (lulc_2010 != config.NODATA_LULC)
        & (lulc_2015 != config.NODATA_LULC)
        & (lulc_2010 != 1)
    )
    target_2010_2015 = (lulc_2015 == 1).astype(np.uint8)

    elig_r, elig_c = np.where(eligible_2010)
    X_all = drivers_2010[elig_r, elig_c]
    y_all = target_2010_2015[elig_r, elig_c]

    finite_mask = np.all(np.isfinite(X_all), axis=1)
    X_all = X_all[finite_mask]
    y_all = y_all[finite_mask]

    # Balanced stratified subsampling for fast, unbiased Random Forest transition fitting
    rng = np.random.default_rng(config.RANDOM_SEED)
    pos_idx = np.where(y_all == 1)[0]
    neg_idx = np.where(y_all == 0)[0]
    n_sample = min(len(pos_idx), len(neg_idx), 40000)
    if n_sample < 50:
        raise RuntimeError("Insufficient historical urban expansion pixels between 2010 and 2015 to train transition model.")

    sel_pos = rng.choice(pos_idx, size=n_sample, replace=False)
    sel_neg = rng.choice(neg_idx, size=n_sample, replace=False)
    train_idx = np.concatenate([sel_pos, sel_neg])

    logger.info(f"Training RF Urban Transition Potential Model on {len(train_idx):,} balanced pixels (2010->2015)...")
    rf_trans = RandomForestClassifier(**config.RF_TRANSITION_PARAMS)
    rf_trans.fit(X_all[train_idx], y_all[train_idx])

    imp_df = pd.DataFrame({
        "Driver": SPATIAL_DRIVER_NAMES,
        "Importance": rf_trans.feature_importances_,
    }).sort_values("Importance", ascending=False)
    logger.info(
        "Urban Transition Driver Importances:\\n"
        f"{imp_df.to_string(index=False)}"
    )

    # 2. HISTORICAL HINDCASTING: Predict 2020 using ONLY pre-2020 data (2010 & 2015)
    logger.info("Running Historical Hindcast (2015 -> 2020) using ONLY pre-2020 data...")
    gain_2010_2015 = ((lulc_2010 != 1) & (lulc_2015 == 1)).astype(np.float32)
    drivers_2015 = extract_spatial_drivers(lulc_2015, 2015, gain_2010_2015, logger)

    h, w = lulc_2015.shape
    prob_2020_hindcast = np.zeros((h, w), dtype=np.float32)
    valid_2015 = (lulc_2015 != config.NODATA_LULC)
    vr, vc = np.where(valid_2015)
    X_2015_flat = np.nan_to_num(drivers_2015[vr, vc], nan=0.0)
    prob_2020_hindcast[vr, vc] = rf_trans.predict_proba(X_2015_flat)[:, 1].astype(np.float32)
    # Existing built-up in 2015 has persistence probability 1.0
    prob_2020_hindcast[lulc_2015 == 1] = 1.0

    # Markov transition matrix from 2010->2015
    markov_10_15 = pd.read_csv(
        config.DIRS["reports"] / "transition_probability_matrix_2010_2015.csv", index_col=0
    ).to_numpy()
    bu_gain_10_15_px = int(np.count_nonzero((lulc_2010 != 1) & (lulc_2015 == 1) & (lulc_2010 != 0)))

    hindcast_lulc_2020 = simulate_ca_markov_step(
        lulc_start=lulc_2015,
        transition_prob_map=prob_2020_hindcast,
        markov_prob_matrix=markov_10_15,
        target_new_builtup_pixels=bu_gain_10_15_px,
    )

    # Evaluate 2020 Hindcast vs Actual 2020 LULC
    eval_mask = (lulc_2020 != config.NODATA_LULC) & (hindcast_lulc_2020 != config.NODATA_LULC)
    hc_oa = float(accuracy_score(lulc_2020[eval_mask], hindcast_lulc_2020[eval_mask]))
    hc_macro_f1 = float(f1_score(lulc_2020[eval_mask], hindcast_lulc_2020[eval_mask], average="macro"))
    hc_bu_iou = float(jaccard_score((lulc_2020[eval_mask] == 1), (hindcast_lulc_2020[eval_mask] == 1)))
    fom_metrics = compute_figure_of_merit(lulc_2015, lulc_2020, hindcast_lulc_2020)

    actual_2020_bu_km2 = float(np.count_nonzero(lulc_2020 == 1)) * config.PIXEL_AREA_KM2
    hindcast_2020_bu_km2 = float(np.count_nonzero(hindcast_lulc_2020 == 1)) * config.PIXEL_AREA_KM2
    bu_area_err_pct = 100.0 * (hindcast_2020_bu_km2 - actual_2020_bu_km2) / max(actual_2020_bu_km2, 1e-6)

    hindcast_report = {
        "hindcast_period": "2015->2020",
        "overall_accuracy": round(hc_oa, 4),
        "macro_f1": round(hc_macro_f1, 4),
        "builtup_iou": round(hc_bu_iou, 4),
        "actual_2020_builtup_km2": round(actual_2020_bu_km2, 3),
        "hindcast_2020_builtup_km2": round(hindcast_2020_bu_km2, 3),
        "builtup_area_error_pct": round(bu_area_err_pct, 2),
        **fom_metrics,
    }
    logger.info(
        "2020 Historical Hindcast Evaluation:\\n"
        f"{json.dumps(hindcast_report, indent=2)}"
    )

    # Save Hindcast raster & transition model bundle
    out_profile = profile.copy()
    out_profile.update(driver="GTiff", count=1, dtype="uint8", nodata=config.NODATA_LULC, compress="lzw")
    with rasterio.open(config.DIRS["predictions"] / "Hindcast_LULC_2020.tif", "w", **out_profile) as dst:
        dst.write(hindcast_lulc_2020, 1)

    with open(config.DIRS["validation"] / "hindcast_2020_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(hindcast_report, f, indent=2)

    # Re-fit transition model on full historical window (2015->2020 transitions) for 2025 forecast
    # while strictly NEVER touching 2025 data
    logger.info("Fitting final 2025 Urban Transition Potential Model on 2015->2020 historical transitions...")
    eligible_2015 = (
        (lulc_2015 != config.NODATA_LULC)
        & (lulc_2020 != config.NODATA_LULC)
        & (lulc_2015 != 1)
    )
    target_2015_2020 = (lulc_2020 == 1).astype(np.uint8)
    er15, ec15 = np.where(eligible_2015)
    X15 = drivers_2015[er15, ec15]
    y15 = target_2015_2020[er15, ec15]
    fm15 = np.all(np.isfinite(X15), axis=1)
    X15, y15 = X15[fm15], y15[fm15]

    p15 = np.where(y15 == 1)[0]
    n15 = np.where(y15 == 0)[0]
    ns15 = min(len(p15), len(n15), 40000)
    if ns15 < 50:
        raise RuntimeError(
            "Insufficient balanced 2015->2020 transition samples to fit the final 2025 model. "
            f"Positive pixels={len(p15)}, negative pixels={len(n15)}."
        )
    idx15 = np.concatenate([
        rng.choice(p15, ns15, replace=False),
        rng.choice(n15, ns15, replace=False),
    ])
    rf_trans_final = RandomForestClassifier(**config.RF_TRANSITION_PARAMS)
    rf_trans_final.fit(X15[idx15], y15[idx15])

    model_bundle = {
        "rf_transition_2010_2015": rf_trans,
        "rf_transition_2015_2020": rf_trans_final,
        "driver_names": SPATIAL_DRIVER_NAMES,
        "hindcast_2020_metrics": hindcast_report,
    }
    joblib.dump(model_bundle, config.DIRS["models"] / "rf_urban_transition_model.joblib", compress=3)
    imp_df.to_csv(config.DIRS["models"] / "urban_transition_driver_importances.csv", index=False)

    logger.info("Step 12 completed successfully.")


if __name__ == "__main__":
    main()
