"""High-confidence cores for water, burn and dike/canal. Transition edges become 255."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.ndimage import binary_erosion


IGNORE = 255


def otsu_threshold(values: np.ndarray, bins: int = 64) -> float:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < 16:
        return float(np.median(v)) if v.size else 0.0
    hist, edges = np.histogram(v, bins=bins)
    prob = hist.astype(np.float64) / max(1, hist.sum())
    omega = np.cumsum(prob)
    centers = 0.5 * (edges[:-1] + edges[1:])
    mu = np.cumsum(prob * centers)
    mu_t = mu[-1]
    sigma = (mu_t * omega - mu) ** 2 / np.maximum(omega * (1.0 - omega), 1e-12)
    k = int(np.nanargmax(sigma))
    return float(centers[k])


def _edge_ignore(core: np.ndarray) -> np.ndarray:
    """Mark the 1-pixel ring around a boolean core as ignore (255), core stays labeled."""
    eroded = binary_erosion(core, iterations=1, border_value=0)
    return eroded


def water_core(mndwi: np.ndarray, vv_db: np.ndarray) -> np.ndarray:
    """Otsu on MNDWI plus VV <= -15 dB. Returns boolean core (eroded by 1 px)."""
    m = np.asarray(mndwi, dtype=np.float32)
    vv = np.asarray(vv_db, dtype=np.float32)
    valid = np.isfinite(m) & np.isfinite(vv)
    thr = otsu_threshold(m[valid]) if np.any(valid) else 0.0
    raw = valid & (m >= thr) & (vv <= -15.0)
    return _edge_ignore(raw)


def burn_core(dnbr: np.ndarray, water: np.ndarray, dnbr_min: float = 0.2) -> np.ndarray:
    """Burned core from dNBR after removing water. Border of the raw core is ignored later."""
    d = np.asarray(dnbr, dtype=np.float32)
    raw = np.isfinite(d) & (d >= float(dnbr_min)) & (~np.asarray(water, dtype=bool))
    return _edge_ignore(raw)


def vector_core_erode(mask: np.ndarray) -> np.ndarray:
    """Erode a rasterized dike/canal mask by 1 pixel. The lost ring is the transition."""
    raw = np.asarray(mask, dtype=bool)
    return _edge_ignore(raw)


def paint_easy_classes(
    mndwi: np.ndarray,
    vv_db: np.ndarray,
    dnbr: np.ndarray,
    dike_mask: np.ndarray,
    water_id: int = 5,
    burn_id: int = 6,
    dike_id: int = 7,
    ignore_index: int = IGNORE,
) -> np.ndarray:
    """Return a label raster: easy cores keep their class, the 1 px transition is 255, else 0 (unlabeled)."""
    h, w = np.asarray(mndwi).shape
    out = np.zeros((h, w), dtype=np.uint8)
    water_raw = None
    m = np.asarray(mndwi, dtype=np.float32)
    vv = np.asarray(vv_db, dtype=np.float32)
    valid = np.isfinite(m) & np.isfinite(vv)
    thr = otsu_threshold(m[valid]) if np.any(valid) else 0.0
    water_raw = valid & (m >= thr) & (vv <= -15.0)
    water = _edge_ignore(water_raw)
    burn_raw = np.isfinite(dnbr) & (np.asarray(dnbr) >= 0.2) & (~water_raw)
    burn = _edge_ignore(burn_raw)
    dike_raw = np.asarray(dike_mask, dtype=bool)
    dike = _edge_ignore(dike_raw)

    ring = (water_raw & ~water) | (burn_raw & ~burn) | (dike_raw & ~dike)
    out[water] = np.uint8(water_id)
    out[burn & (out == 0)] = np.uint8(burn_id)
    out[dike & (out == 0)] = np.uint8(dike_id)
    out[ring] = np.uint8(ignore_index)
    return out
