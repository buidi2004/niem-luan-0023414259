"""Margin hotspots: drop a 1 px border, keep cores of >= 4 connected pixels, space them 150-200 m."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy.ndimage import binary_erosion, label


def suggest_margin_points(
    margin: np.ndarray,
    valid: np.ndarray,
    transform,
    pixel_size_m: float = 10.0,
    min_core_px: int = 4,
    min_spacing_m: float = 175.0,
    uncertainty_floor: float = 0.35,
    max_points: int = 8,
    top1_map: np.ndarray | None = None,
    top2_map: np.ndarray | None = None,
) -> List[Dict[str, float]]:
    """margin = p1 - p2. Low margin is uncertain. Return row/col of core centroids diversified across (top1, top2) pairs."""
    m = np.asarray(margin, dtype=np.float32)
    v = np.asarray(valid, dtype=bool)
    uncertain = v & (m <= (1.0 - uncertainty_floor))
    # Remove the 1-pixel border of every uncertain blob so only cores remain.
    core = binary_erosion(uncertain, iterations=1, border_value=0)
    labeled, n = label(core)
    candidates = []
    for comp_id in range(1, int(n) + 1):
        ys, xs = np.nonzero(labeled == comp_id)
        if ys.size < min_core_px:
            continue
        cy = float(ys.mean())
        cx = float(xs.mean())
        score = float(1.0 - m[ys, xs].mean())
        ry, rx = int(round(cy)), int(round(cx))
        pair = (
            (int(top1_map[ry, rx]), int(top2_map[ry, rx]))
            if top1_map is not None and top2_map is not None
            else (0, 0)
        )
        candidates.append((score, cy, cx, pair))
    candidates.sort(key=lambda t: t[0], reverse=True)
    min_px = float(min_spacing_m) / max(float(pixel_size_m), 1e-6)
    kept: List[Dict[str, float]] = []
    pair_counts: Dict[tuple, int] = {}
    # Round-robin across confused (top1, top2) pairs so points cover all difficult boundaries
    remaining = list(candidates)
    while remaining and len(kept) < max_points:
        remaining.sort(key=lambda t: (pair_counts.get(t[3], 0), -t[0]))
        score, cy, cx, pair = remaining.pop(0)
        if any((cy - p["row"]) ** 2 + (cx - p["col"]) ** 2 < min_px ** 2 for p in kept):
            continue
        pair_counts[pair] = pair_counts.get(pair, 0) + 1
        kept.append(
            {
                "row": cy,
                "col": cx,
                "uncertainty": round(score, 4),
                "top1_id": pair[0],
                "top2_id": pair[1],
            }
        )
    return kept
