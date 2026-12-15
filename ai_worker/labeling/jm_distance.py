"""Jeffries-Matusita distance with Ledoit-Wolf covariance (0..2 scale)."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.covariance import LedoitWolf


def _bhattacharyya(mu1, cov1, mu2, cov2) -> float:
    avg = 0.5 * (cov1 + cov2)
    # Ridge so a near-singular pair still returns a finite JM.
    avg = avg + np.eye(avg.shape[0]) * 1e-6
    diff = (mu1 - mu2).reshape(-1, 1)
    sign, logdet_avg = np.linalg.slogdet(avg)
    sign1, logdet1 = np.linalg.slogdet(cov1 + np.eye(cov1.shape[0]) * 1e-6)
    sign2, logdet2 = np.linalg.slogdet(cov2 + np.eye(cov2.shape[0]) * 1e-6)
    if sign <= 0 or sign1 <= 0 or sign2 <= 0:
        quad = float(np.asarray(diff.T @ np.linalg.pinv(avg) @ diff).item())
        b = 0.125 * quad
    else:
        quad = float(np.asarray(diff.T @ np.linalg.solve(avg, diff)).item())
        b = 0.125 * quad + 0.5 * (logdet_avg - 0.5 * (logdet1 + logdet2))
    return max(0.0, float(b))


def jeffries_matusita(x1: np.ndarray, x2: np.ndarray) -> float:
    """JM distance between two sample matrices shaped (N, F)."""
    a = np.asarray(x1, dtype=np.float64)
    b = np.asarray(x2, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("x1 and x2 must be (N, F) with the same F")
    if len(a) < 2 or len(b) < 2:
        return 0.0
    c1 = LedoitWolf().fit(a)
    c2 = LedoitWolf().fit(b)
    bhat = _bhattacharyya(c1.location_, c1.covariance_, c2.location_, c2.covariance_)
    return float(np.clip(2.0 * (1.0 - np.exp(-bhat)), 0.0, 2.0))


def jm_matrix(features: np.ndarray, labels: np.ndarray, class_ids: Sequence[int]) -> Dict[str, float]:
    """Pairwise JM on labeled pixels. features is (C, H, W) or (N, F); labels (H, W) or (N,)."""
    feat = np.asarray(features, dtype=np.float32)
    lab = np.asarray(labels)
    if feat.ndim == 3:
        c, h, w = feat.shape
        flat = feat.reshape(c, -1).T
        lab = lab.reshape(-1)
    else:
        flat = feat
        lab = lab.reshape(-1)
    ids = [int(c) for c in class_ids]
    out: Dict[str, float] = {}
    for i, a in enumerate(ids):
        xa = flat[lab == a]
        for b in ids[i + 1 :]:
            xb = flat[lab == b]
            key = f"{a}-{b}"
            out[key] = round(jeffries_matusita(xa, xb), 4) if len(xa) >= 2 and len(xb) >= 2 else 0.0
    return out


def merge_pairs_below(jm: Dict[str, float], threshold: float = 1.0) -> List[Tuple[int, int, float]]:
    """Return class pairs whose JM is below the separability threshold (default 1.0)."""
    pairs = []
    for key, val in jm.items():
        a, b = key.split("-")
        if float(val) < float(threshold):
            pairs.append((int(a), int(b), float(val)))
    return pairs
