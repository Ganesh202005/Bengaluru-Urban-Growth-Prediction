"""
Script 11: Land-Cover Transition Matrices & Markov Transition
Probability Matrices.

Computes:
- Area transition matrices (km²)
- Row-normalized Markov transition probability matrices
- Class gains and losses
- Class persistence
- Net land-cover change

Periods:
- 2010-2015
- 2015-2020
- 2010-2020

All comparisons use the same common valid-data footprint
across 2010, 2015 and 2020.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config


INTERVALS = [
    (2010, 2015),
    (2015, 2020),
    (2010, 2020),
]

YEARS = [2010, 2015, 2020]


def compute_transition_matrices(y1: int, y2: int, logger) -> None:
    """Compute area and probability transition matrices."""

    aligned_dir = config.DIRS["lulc"] / "Aligned_Common_Grid"

    # ---------------------------------------------------------
    # 1. LOAD ALL THREE ALIGNED CLASSIFIED RASTERS
    # ---------------------------------------------------------

    raster_data = {}
    reference_profile = None
    reference_shape = None
    reference_transform = None
    reference_crs = None

    for year in YEARS:

        raster_path = (
            aligned_dir /
            f"Bengaluru_LULC_{year}_Aligned.tif"
        )

        if not raster_path.exists():
            raise FileNotFoundError(
                f"Missing aligned LULC raster for {year}: "
                f"{raster_path}"
            )

        with rasterio.open(raster_path) as src:

            data = src.read(1)

            if reference_shape is None:
                reference_shape = data.shape
                reference_transform = src.transform
                reference_crs = src.crs
                reference_profile = src.profile.copy()

            else:
                if data.shape != reference_shape:
                    raise RuntimeError(
                        f"Shape mismatch in {year}: "
                        f"{data.shape} != {reference_shape}"
                    )

                if src.transform != reference_transform:
                    raise RuntimeError(
                        f"Transform mismatch in {year}."
                    )

                if src.crs != reference_crs:
                    raise RuntimeError(
                        f"CRS mismatch in {year}."
                    )

            raster_data[year] = data

    # ---------------------------------------------------------
    # 2. CREATE COMMON VALID-DATA MASK
    # ---------------------------------------------------------

    common_valid = np.ones(
        reference_shape,
        dtype=bool
    )

    for year in YEARS:

        year_data = raster_data[year]

        common_valid &= (
            year_data != config.NODATA_LULC
        )

    # Select the two years being compared
    a1 = raster_data[y1]
    a2 = raster_data[y2]

    valid = common_valid

    valid_pixel_count = int(
        np.count_nonzero(valid)
    )

    if valid_pixel_count == 0:
        raise RuntimeError(
            "No common valid pixels across all three years."
        )

    v1 = a1[valid].astype(np.int64)
    v2 = a2[valid].astype(np.int64)

    logger.info(
        "[%s-%s] Common valid pixels: %s",
        y1,
        y2,
        valid_pixel_count
    )

    # ---------------------------------------------------------
    # 3. CALCULATE PIXEL TRANSITION MATRIX
    # ---------------------------------------------------------

    n_cls = len(config.CLASS_IDS)

    px_matrix = np.zeros(
        (n_cls, n_cls),
        dtype=np.int64
    )

    for i, c_from in enumerate(config.CLASS_IDS):

        mask_from = (v1 == c_from)

        for j, c_to in enumerate(config.CLASS_IDS):

            px_matrix[i, j] = int(
                np.count_nonzero(
                    mask_from & (v2 == c_to)
                )
            )

    # ---------------------------------------------------------
    # 4. AREA TRANSITION MATRIX
    # ---------------------------------------------------------

    area_matrix = (
        px_matrix * config.PIXEL_AREA_KM2
    )

    row_sums = px_matrix.sum(
        axis=1,
        keepdims=True
    )

    # ---------------------------------------------------------
    # 5. MARKOV TRANSITION PROBABILITY MATRIX
    # ---------------------------------------------------------

    prob_matrix = np.divide(
        px_matrix,
        np.maximum(row_sums, 1),
        dtype=np.float64
    )

    labels = config.CLASS_NAMES

    df_area = pd.DataFrame(
        area_matrix,
        index=labels,
        columns=labels
    )

    df_area["Total_" + str(y1)] = (
        df_area.sum(axis=1)
    )

    total_y2 = df_area[labels].sum(axis=0)

    total_y2["Total_" + str(y1)] = (
        df_area["Total_" + str(y1)].sum()
    )

    df_area.loc["Total_" + str(y2)] = total_y2

    df_area = df_area.round(4)

    df_prob = pd.DataFrame(
        prob_matrix,
        index=labels,
        columns=labels
    ).round(4)

    # ---------------------------------------------------------
    # 6. CLASS-LEVEL BUDGET TABLE
    # ---------------------------------------------------------

    budget_rows = []

    for i, cname in enumerate(labels):

        total_start = float(
            area_matrix[i, :].sum()
        )

        total_end = float(
            area_matrix[:, i].sum()
        )

        persistence = float(
            area_matrix[i, i]
        )

        gain = total_end - persistence

        loss = total_start - persistence

        net = total_end - total_start

        budget_rows.append({

            "Period": f"{y1}-{y2}",

            "Class_ID": config.CLASS_IDS[i],

            "Class_Name": cname,

            f"Area_{y1}_km2": round(
                total_start, 3
            ),

            f"Area_{y2}_km2": round(
                total_end, 3
            ),

            "Persistence_km2": round(
                persistence, 3
            ),

            "Gross_Gain_km2": round(
                gain, 3
            ),

            "Gross_Loss_km2": round(
                loss, 3
            ),

            "Net_Change_km2": round(
                net, 3
            ),

        })

    df_budget = pd.DataFrame(budget_rows)

    # ---------------------------------------------------------
    # 7. SAVE OUTPUT CSV FILES
    # ---------------------------------------------------------

    out_dir = config.DIRS["reports"]

    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    df_area.to_csv(
        out_dir /
        f"transition_matrix_area_km2_{y1}_{y2}.csv"
    )

    df_prob.to_csv(
        out_dir /
        f"transition_probability_matrix_{y1}_{y2}.csv"
    )

    df_budget.to_csv(
        out_dir /
        f"lulc_budget_{y1}_{y2}.csv",
        index=False
    )

    # ---------------------------------------------------------
    # 8. LOG RESULTS
    # ---------------------------------------------------------

    logger.info(
        "[%s-%s] Area Transition Matrix (km²):\n%s",
        y1,
        y2,
        df_area
    )

    logger.info(
        "[%s-%s] Markov Transition Probability Matrix:\n%s",
        y1,
        y2,
        df_prob
    )

    logger.info(
        "[%s-%s] Class budget table:\n%s",
        y1,
        y2,
        df_budget.to_string(index=False)
    )


# =============================================================
# MAIN FUNCTION
# =============================================================

def main() -> None:

    config.ensure_directories()

    logger = config.setup_logger(
        "11_transition_matrix",
        config.DIRS["step_06"] /
        "transition_matrices.log",
    )

    logger.info("=" * 72)

    logger.info(
        "STEP 11: LAND-COVER TRANSITION & "
        "MARKOV PROBABILITY MATRICES"
    )

    logger.info("=" * 72)

    for y1, y2 in INTERVALS:

        compute_transition_matrices(
            y1,
            y2,
            logger
        )

    logger.info(
        "Step 11 completed successfully."
    )


if __name__ == "__main__":
    main()