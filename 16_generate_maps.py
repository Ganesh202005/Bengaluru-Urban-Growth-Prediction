"""
Script 16: Cartographic Map & Analytical Chart Generation
Generates high-resolution (300 DPI) publication-ready maps and figures in 10_Maps_and_Layouts/:
1. LULC_2010.png, LULC_2015.png, LULC_2020.png
2. Builtup_Expansion_2010_2020.png & Vegetation_Loss_2010_2020.png
3. Urban_Expansion_Probability_2025.png
4. Predicted_LULC_2025.png
5. Actual_LULC_2025.png (if available)
6. Predicted_vs_Actual_Comparison_2025.png (side-by-side + agreement/error map, if available)
7. Confusion_Matrices_RF_and_2025.png
8. LULC_Area_Comparison_2010_2025.png
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8


def _downsample_for_plot(arr: np.ndarray, max_dim: int = 1800) -> np.ndarray:
    """Stride-subsample huge rasters safely for crisp 300 DPI plotting without excessive RAM."""
    h, w = arr.shape
    step = max(1, int(np.ceil(max(h, w) / max_dim)))
    return arr[::step, ::step]


def plot_lulc_map(raster_path: Path, title: str, out_png: Path, logger) -> None:
    """Render a 5-class LULC map with UTM coordinates, scale bar, north arrow, and legend."""
    if not raster_path.exists():
        logger.warning(f"Skipping {out_png.name}: source raster {raster_path} not found.")
        return

    with rasterio.open(raster_path) as src:
        arr = _downsample_for_plot(src.read(1))
        bounds = src.bounds

    masked = np.ma.masked_where(arr == config.NODATA_LULC, arr)
    colors = [config.LULC_COLORS[cid] for cid in config.CLASS_IDS]
    cmap = ListedColormap(colors)
    cmap.set_bad(color="#F4F4F4")
    norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], cmap.N)

    fig, ax = plt.subplots(figsize=(10, 9), dpi=300)
    extent = [bounds.left / 1000.0, bounds.right / 1000.0, bounds.bottom / 1000.0, bounds.top / 1000.0]
    ax.imshow(masked, cmap=cmap, norm=norm, extent=extent, interpolation="nearest")

    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Easting (km, WGS 84 / UTM Zone 43N)", fontsize=10)
    ax.set_ylabel("Northing (km, WGS 84 / UTM Zone 43N)", fontsize=10)
    ax.tick_params(labelsize=9)
    ax.grid(True, linestyle="--", alpha=0.25, color="#555555")

    # North Arrow
    ax.annotate(
        "N
▲", xy=(0.95, 0.94), xycoords="axes fraction",
        ha="center", va="center", fontsize=13, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#333333", alpha=0.9)
    )

    legend_handles = [
        Patch(facecolor=config.LULC_COLORS[cid], edgecolor="#333333", label=f"{cid}: {config.LULC_CLASSES[cid]}")
        for cid in config.CLASS_IDS
    ]
    ax.legend(
        handles=legend_handles, loc="lower left", frameon=True,
        facecolor="white", edgecolor="#333333", fontsize=9, title="LULC Classes", title_fontsize=10
    )

    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close(fig)
    logger.info(f"Generated map -> {out_png}")


def plot_categorical_change_map(
    raster_path: Path,
    title: str,
    class_labels: dict,
    class_colors: dict,
    out_png: Path,
    logger,
) -> None:
    """Render change detection or agreement/error map."""
    if not raster_path.exists():
        logger.warning(f"Skipping {out_png.name}: source raster {raster_path} not found.")
        return

    with rasterio.open(raster_path) as src:
        arr = _downsample_for_plot(src.read(1))
        bounds = src.bounds

    masked = np.ma.masked_where(arr == 0, arr)
    cids = sorted(class_labels.keys())
    cmap = ListedColormap([class_colors[c] for c in cids])
    cmap.set_bad(color="#F4F4F4")
    boundaries = [c - 0.5 for c in cids] + [cids[-1] + 0.5]
    norm = BoundaryNorm(boundaries, cmap.N)

    fig, ax = plt.subplots(figsize=(10, 9), dpi=300)
    extent = [bounds.left / 1000.0, bounds.right / 1000.0, bounds.bottom / 1000.0, bounds.top / 1000.0]
    ax.imshow(masked, cmap=cmap, norm=norm, extent=extent, interpolation="nearest")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Easting (km, UTM 43N)", fontsize=10)
    ax.set_ylabel("Northing (km, UTM 43N)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.25)

    handles = [Patch(facecolor=class_colors[c], edgecolor="#333333", label=class_labels[c]) for c in cids]
    ax.legend(handles=handles, loc="lower left", frameon=True, facecolor="white", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close(fig)
    logger.info(f"Generated map -> {out_png}")


def plot_probability_map(prob_path: Path, out_png: Path, logger) -> None:
    """Render continuous 2025 Urban Expansion Probability map (0.0 to 1.0)."""
    if not prob_path.exists():
        logger.warning(f"Skipping {out_png.name}: {prob_path} not found.")
        return

    with rasterio.open(prob_path) as src:
        arr = _downsample_for_plot(src.read(1))
        bounds = src.bounds

    masked = np.ma.masked_where((arr < 0.0) | (~np.isfinite(arr)), arr)
    fig, ax = plt.subplots(figsize=(10, 9), dpi=300)
    extent = [bounds.left / 1000.0, bounds.right / 1000.0, bounds.bottom / 1000.0, bounds.top / 1000.0]
    im = ax.imshow(masked, cmap="YlOrRd", vmin=0.0, vmax=1.0, extent=extent, interpolation="nearest")
    cbar = plt.colorbar(im, ax=ax, fraction=0.038, pad=0.03)
    cbar.set_label("Urban Expansion Transition Probability (2025)", fontsize=10)

    ax.set_title("Bengaluru Urban Expansion Probability Map (2025 Forecast)", fontsize=13.5, fontweight="bold", pad=12)
    ax.set_xlabel("Easting (km, UTM 43N)", fontsize=10)
    ax.set_ylabel("Northing (km, UTM 43N)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close(fig)
    logger.info(f"Generated probability map -> {out_png}")


def plot_predicted_vs_actual_panel(pred_path: Path, actual_path: Path, agree_path: Path, out_png: Path, logger) -> None:
    """Render 3-panel side-by-side comparison: Predicted 2025 vs Actual 2025 vs Spatial Agreement."""
    if not (pred_path.exists() and actual_path.exists() and agree_path.exists()):
        logger.warning("Skipping 3-panel 2025 comparison map (2025 actual/validation files not yet present).")
        return

    with rasterio.open(pred_path) as sp, rasterio.open(actual_path) as sa, rasterio.open(agree_path) as sg:
        p_arr = _downsample_for_plot(sp.read(1))
        a_arr = _downsample_for_plot(sa.read(1))
        g_arr = _downsample_for_plot(sg.read(1))
        bounds = sa.bounds

    extent = [bounds.left / 1000.0, bounds.right / 1000.0, bounds.bottom / 1000.0, bounds.top / 1000.0]
    lulc_cmap = ListedColormap([config.LULC_COLORS[c] for c in config.CLASS_IDS])
    lulc_cmap.set_bad("#F4F4F4")
    lulc_norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], lulc_cmap.N)

    agree_colors = {1: "#B2182B", 2: "#D9F0D3", 3: "#FDB863", 4: "#2166AC", 5: "#CCCCCC"}
    agree_labels = {
        1: "Built-up Hit (Correct)",
        2: "Non-Urban Agreement",
        3: "Built-up Commission Error",
        4: "Built-up Omission Error",
        5: "Non-Urban Class Difference",
    }
    ag_cmap = ListedColormap([agree_colors[i] for i in range(1, 6)])
    ag_cmap.set_bad("#F4F4F4")
    ag_norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], ag_cmap.N)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5), dpi=300)
    panels = [
        (axes[0], np.ma.masked_where(p_arr == 0, p_arr), lulc_cmap, lulc_norm, "Predicted LULC 2025"),
        (axes[1], np.ma.masked_where(a_arr == 0, a_arr), lulc_cmap, lulc_norm, "Actual LULC 2025"),
        (axes[2], np.ma.masked_where(g_arr == 0, g_arr), ag_cmap, ag_norm, "Spatial Agreement & Error"),
    ]
    for ax, data, cm, nm, ttl in panels:
        ax.imshow(data, cmap=cm, norm=nm, extent=extent, interpolation="nearest")
        ax.set_title(ttl, fontsize=12, fontweight="bold")
        ax.set_xlabel("Easting (km)", fontsize=9)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Northing (km)", fontsize=9)

    lulc_handles = [Patch(facecolor=config.LULC_COLORS[c], label=config.LULC_CLASSES[c]) for c in config.CLASS_IDS]
    ag_handles = [Patch(facecolor=agree_colors[i], label=agree_labels[i]) for i in range(1, 6)]
    axes[0].legend(handles=lulc_handles, loc="lower left", fontsize=7.5, framealpha=0.9)
    axes[2].legend(handles=ag_handles, loc="lower left", fontsize=7.5, framealpha=0.9)

    plt.suptitle("Bengaluru 2025 Urban Expansion Prediction vs. Actual Satellite Classification", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close(fig)
    logger.info(f"Generated 3-panel comparison map -> {out_png}")


def plot_confusion_matrices(out_dir: Path, logger) -> None:
    """Plot normalized heatmaps for RF classifier validation and 2025 prediction validation."""
    rf_cm_path = config.DIRS["validation"] / "rf_validation_confusion_matrix.csv"
    if rf_cm_path.exists():
        cm_df = pd.read_csv(rf_cm_path, index_col=0)
        cm_norm = cm_df.div(cm_df.sum(axis=1).replace(0, 1), axis=0)
        fig, ax = plt.subplots(figsize=(8, 6.5), dpi=300)
        sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", cbar=True, ax=ax)
        ax.set_title("Random Forest LULC Validation Confusion Matrix (Row-Normalized)", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig(out_dir / "Confusion_Matrix_RF_Classifier.png", dpi=300)
        plt.close(fig)
        logger.info("Generated RF Confusion Matrix chart.")

    cm_2025_path = config.DIRS["validation_2025"] / "2025_confusion_matrix.csv"
    if cm_2025_path.exists():
        cm25 = pd.read_csv(cm_2025_path, index_col=0)
        cm25_norm = cm25.div(cm25.sum(axis=1).replace(0, 1), axis=0)
        fig, ax = plt.subplots(figsize=(8, 6.5), dpi=300)
        sns.heatmap(cm25_norm, annot=True, fmt=".2f", cmap="OrRd", cbar=True, ax=ax)
        ax.set_title("2025 Predicted vs. Actual LULC Confusion Matrix (Row-Normalized)", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig(out_dir / "Confusion_Matrix_2025_Predicted_vs_Actual.png", dpi=300)
        plt.close(fig)
        logger.info("Generated 2025 Validation Confusion Matrix chart.")


def plot_area_comparison_chart(out_dir: Path, logger) -> None:
    """Plot multi-year LULC area comparison (2010, 2015, 2020, Predicted 2025, and Actual 2025 if present)."""
    records = []
    for year in config.HISTORICAL_YEARS:
        stat_csv = config.DIRS["lulc"] / f"Bengaluru_LULC_{year}_area_stats.csv"
        if stat_csv.exists():
            df = pd.read_csv(stat_csv)
            df["Scenario"] = str(year)
            records.append(df[["Scenario", "Class_ID", "Class_Name", "Area_km2"]])

    pred_csv = config.DIRS["predictions"] / "predicted_2025_lulc_statistics.csv"
    if pred_csv.exists():
        dfp = pd.read_csv(pred_csv)
        dfp["Scenario"] = "2025 (Predicted)"
        dfp["Area_km2"] = dfp["Predicted_2025_km2"]
        records.append(dfp[["Scenario", "Class_ID", "Class_Name", "Area_km2"]])

    act_csv = config.DIRS["validation_2025"] / "Actual_LULC_2025_area_stats.csv"
    if act_csv.exists():
        dfa = pd.read_csv(act_csv)
        dfa["Scenario"] = "2025 (Actual)"
        records.append(dfa[["Scenario", "Class_ID", "Class_Name", "Area_km2"]])

    if not records:
        return

    all_df = pd.concat(records, ignore_index=True)
    pivot_df = all_df.pivot(index="Scenario", columns="Class_Name", values="Area_km2")[config.CLASS_NAMES]

    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=300)
    colors = [config.LULC_COLORS[cid] for cid in config.CLASS_IDS]
    pivot_df.plot(kind="bar", ax=ax, color=colors, edgecolor="#333333", width=0.78)
    ax.set_title("Bengaluru Land Use / Land Cover Area Trajectory (2010–2025)", fontsize=13.5, fontweight="bold")
    ax.set_ylabel("Area (km²)", fontsize=11)
    ax.set_xlabel("Year / Scenario", fontsize=11)
    ax.tick_params(axis="x", rotation=0, labelsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(title="LULC Class", frameon=True)

    plt.tight_layout()
    out_png = out_dir / "LULC_Area_Comparison_2010_2025.png"
    plt.savefig(out_png, dpi=300)
    plt.close(fig)
    logger.info(f"Generated LULC area comparison chart -> {out_png}")


def main() -> None:
    config.ensure_directories()
    logger = config.setup_logger(
        "16_generate_maps",
        config.DIRS["step_09"] / "generate_maps.log",
    )
    logger.info("=" * 72)
    logger.info("STEP 16: GENERATING CARTOGRAPHIC MAPS & ANALYTICAL CHARTS")
    logger.info("=" * 72)

    out_dir = config.DIRS["maps"]

    # Historical LULC Maps
    for year in config.HISTORICAL_YEARS:
        plot_lulc_map(
            config.DIRS["lulc"] / f"Bengaluru_LULC_{year}.tif",
            f"Bengaluru Land Use / Land Cover — {year} ({config.SENSOR_MAP[year]})",
            out_dir / f"LULC_{year}.png",
            logger,
        )

    # Change Detection Maps (2010-2020)
    plot_categorical_change_map(
        config.DIRS["lulc"] / "Builtup_Expansion_2010_2020.tif",
        "Bengaluru Built-up Expansion (2010–2020)",
        {
            1: "Non-Built-up",
            2: "Persistent Built-up (2010)",
            3: "New Built-up Expansion (2010–2020)",
            4: "Built-up Declassification",
        },
        {1: "#EAEAEA", 2: "#7F0000", 3: "#FF3B30", 4: "#377EB8"},
        out_dir / "Builtup_Expansion_2010_2020.png",
        logger,
    )

    plot_categorical_change_map(
        config.DIRS["lulc"] / "Vegetation_Loss_2010_2020.tif",
        "Bengaluru Vegetation Cover Dynamics (2010–2020)",
        {
            1: "Non-Vegetation",
            2: "Persistent Vegetation",
            3: "Vegetation Loss to Built-up",
            4: "Vegetation Loss to Agri/Barren",
            5: "Vegetation Gain",
        },
        {1: "#EAEAEA", 2: "#1B7837", 3: "#D92B2B", 4: "#FDB863", 5: "#66BD63"},
        out_dir / "Vegetation_Loss_2010_2020.png",
        logger,
    )

    # 2025 Forecast Maps
    plot_probability_map(
        config.DIRS["predictions"] / "Urban_Expansion_Probability_2025.tif",
        out_dir / "Urban_Expansion_Probability_2025.png",
        logger,
    )
    plot_lulc_map(
        config.DIRS["predictions"] / "Predicted_LULC_2025.tif",
        "Bengaluru Predicted Land Use / Land Cover — 2025 (RF-CA-Markov Forecast)",
        out_dir / "Predicted_LULC_2025.png",
        logger,
    )

    # Actual 2025 & Predicted vs Actual Comparison
    actual_2025_tif = config.DIRS["validation_2025"] / "Actual_LULC_2025.tif"
    plot_lulc_map(
        actual_2025_tif,
        "Bengaluru Actual Land Use / Land Cover — 2025 (Satellite Classification)",
        out_dir / "Actual_LULC_2025.png",
        logger,
    )
    plot_predicted_vs_actual_panel(
        config.DIRS["predictions"] / "Predicted_LULC_2025.tif",
        actual_2025_tif,
        config.DIRS["validation_2025"] / "Predicted_vs_Actual_Agreement_2025.tif",
        out_dir / "Predicted_vs_Actual_Comparison_2025.png",
        logger,
    )

    plot_confusion_matrices(out_dir, logger)
    plot_area_comparison_chart(out_dir, logger)

    logger.info(f"All visual deliverables saved to -> {out_dir}")
    logger.info("Step 16 completed successfully.")


if __name__ == "__main__":
    main()
