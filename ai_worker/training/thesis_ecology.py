"""Ecological & hydro-climatic analysis: Land-Cover Transition Matrix and CHIRPS rainfall correlation."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy import stats


def compute_transition_matrix(
    mask_t1: np.ndarray,
    mask_t2: np.ndarray,
    classes: Sequence[int] = (1, 2, 3, 4, 5, 6, 7),
    pixel_area_ha: float = 0.01,
    ignore_index: int = 255,
) -> Dict[str, object]:
    """Compute land-cover transition matrix (ha) from year t1 to year t2 inside valid AOI pixels."""
    m1 = mask_t1.reshape(-1)
    m2 = mask_t2.reshape(-1)
    valid = (m1 != ignore_index) & (m2 != ignore_index) & np.isin(m1, list(classes)) & np.isin(m2, list(classes))
    m1v, m2v = m1[valid], m2[valid]

    matrix_ha: Dict[str, Dict[str, float]] = {}
    for c1 in classes:
        row: Dict[str, float] = {}
        sel1 = m1v == c1
        for c2 in classes:
            row[str(c2)] = round(float(np.sum(sel1 & (m2v == c2))) * pixel_area_ha, 2)
        matrix_ha[str(c1)] = row

    net_change_ha = {}
    for c in classes:
        a1 = float(np.sum(m1v == c)) * pixel_area_ha
        a2 = float(np.sum(m2v == c)) * pixel_area_ha
        net_change_ha[str(c)] = round(a2 - a1, 2)

    return {
        "total_valid_ha": round(float(valid.sum()) * pixel_area_ha, 2),
        "matrix_ha": matrix_ha,
        "net_change_ha": net_change_ha,
    }


def correlate_rainfall_and_coverage(
    rainfall_mm: Sequence[float],
    melaleuca_ha: Sequence[float],
) -> Dict[str, float]:
    """Compute Pearson correlation between annual/seasonal CHIRPS rainfall and Melaleuca area."""
    r = np.asarray(rainfall_mm, dtype=np.float64)
    m = np.asarray(melaleuca_ha, dtype=np.float64)
    if len(r) < 3 or np.std(r) == 0 or np.std(m) == 0:
        return {"pearson_r": 0.0, "p_value": 1.0}
    res = stats.pearsonr(r, m)
    return {"pearson_r": round(float(res.statistic), 4), "p_value": round(float(res.pvalue), 4)}
