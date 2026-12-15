"""Two-season physical features used by JM distance, rules and the teacher."""

from __future__ import annotations

from typing import Dict

import numpy as np

FEATURE_NAMES = (
    "ndvi_dry",
    "ndvi_flood",
    "mndwi_dry",
    "mndwi_flood",
    "ndmi_dry",
    "ndmi_flood",
    "vh_dry",
    "vh_flood",
    "vh_vv_dry",
    "vh_vv_flood",
)


def _idx(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return ((a - b) / np.maximum(np.abs(a) + np.abs(b), 1e-6)).astype(np.float32)


def physical_feature_stack(
    dry: Dict[str, np.ndarray],
    flood: Dict[str, np.ndarray],
) -> np.ndarray:
    """Stack 10 features (C=10, H, W). Keys: B8, B4, B3, B11, VH, VV."""
    def one(src: Dict[str, np.ndarray]) -> list:
        b8 = np.asarray(src["B8"], dtype=np.float32)
        b4 = np.asarray(src["B4"], dtype=np.float32)
        b3 = np.asarray(src["B3"], dtype=np.float32)
        b11 = np.asarray(src["B11"], dtype=np.float32)
        vh = np.asarray(src["VH"], dtype=np.float32)
        vv = np.asarray(src["VV"], dtype=np.float32)
        return [_idx(b8, b4), _idx(b3, b11), _idx(b8, b11), vh, vh - vv]

    bands = one(dry) + one(flood)
    return np.stack(bands, axis=0).astype(np.float32)
