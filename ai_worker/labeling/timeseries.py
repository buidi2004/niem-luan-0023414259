"""Monthly NDVI / VH / VV series and the GPS class envelope (mean ± 1 std)."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def pixel_series(stack: np.ndarray, row: int, col: int) -> List[float]:
    """stack is (T, H, W)."""
    s = np.asarray(stack, dtype=np.float32)
    return [round(float(s[t, row, col]), 4) for t in range(s.shape[0])]


def class_envelope(samples: np.ndarray) -> Dict[str, List[float]]:
    """samples (N, T) of one class. Returns mean and ±1 std per month."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return {"mean": [], "low": [], "high": []}
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    return {
        "mean": [round(float(v), 4) for v in mean],
        "low": [round(float(v), 4) for v in (mean - std)],
        "high": [round(float(v), 4) for v in (mean + std)],
    }


def inspect_pixel(
    ndvi: np.ndarray,
    vh: np.ndarray,
    vv: np.ndarray,
    row: int,
    col: int,
    gps_by_class: Dict[int, Dict[str, np.ndarray]],
    months: Sequence[str],
) -> Dict[str, object]:
    """Build the chart payload for one pixel plus GPS class ribbons."""
    classes = {}
    for cid, bands in gps_by_class.items():
        classes[str(cid)] = {
            "ndvi": class_envelope(bands["ndvi"]),
            "vh": class_envelope(bands["vh"]),
            "vv": class_envelope(bands["vv"]),
        }
    return {
        "months": list(months),
        "pixel": {
            "ndvi": pixel_series(ndvi, row, col),
            "vh": pixel_series(vh, row, col),
            "vv": pixel_series(vv, row, col),
        },
        "gps_classes": classes,
    }
