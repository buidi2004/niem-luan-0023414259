"""Change-gated bi-directional temporal auto-labeling across 33 slices (2016-2026 x 3 seasons)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from labeling.physics_rules import otsu_threshold, paint_easy_classes

IGNORE = 255
SEMI_STABLE_CLASSES = (1, 7)
DYNAMIC_CLASSES = (2, 3, 4, 5, 6)


def temporal_confidence_weight(year: int, source_weight: float = 0.45, anchor_year: int = 2025) -> float:
    """Temporal decay weight w(t) = w_source * exp(-0.06 * |t - 2025|)."""
    return float(source_weight * math.exp(-0.06 * abs(int(year) - int(anchor_year))))


def propagate_semi_stable_step(
    anchor_mask: np.ndarray,
    ndvi_dry_src: np.ndarray,
    ndvi_dry_dst: np.ndarray,
    vh_dry_src: Optional[np.ndarray],
    vh_dry_dst: Optional[np.ndarray],
    max_delta_ndvi: float = 0.12,
    max_delta_vh_db: float = 1.5,
) -> np.ndarray:
    """Propagate semi-stable classes (1: Melaleuca, 7: Dike/Canal) only where spectral/SAR change is small."""
    out = np.full(anchor_mask.shape, IGNORE, dtype=np.uint8)
    ndvi_ok = (
        np.isfinite(ndvi_dry_src)
        & np.isfinite(ndvi_dry_dst)
        & (ndvi_dry_src > -2.0)
        & (ndvi_dry_dst > -2.0)
        & (np.abs(ndvi_dry_dst - ndvi_dry_src) < max_delta_ndvi)
    )
    if vh_dry_src is not None and vh_dry_dst is not None:
        vh_ok = (
            np.isfinite(vh_dry_src)
            & np.isfinite(vh_dry_dst)
            & (vh_dry_src > -50.0)
            & (vh_dry_dst > -50.0)
            & (np.abs(vh_dry_dst - vh_dry_src) < max_delta_vh_db)
        )
    else:
        vh_ok = np.ones_like(ndvi_ok, dtype=bool)

    gate = ndvi_ok & vh_ok
    for cid in SEMI_STABLE_CLASSES:
        keep = (anchor_mask == cid) & gate
        out[keep] = np.uint8(cid)
    return out


def _erode_1px_border(mask: np.ndarray, target_classes: Tuple[int, ...] = DYNAMIC_CLASSES) -> np.ndarray:
    """Set 1-pixel class transition boundaries to IGNORE (255)."""
    out = mask.copy()
    h, w = out.shape
    if h < 3 or w < 3:
        return out
    border = np.zeros_like(out, dtype=bool)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        shifted = np.roll(out, shift=(dy, dx), axis=(0, 1))
        border |= (out != shifted) & (out != IGNORE)
    for cid in target_classes:
        out[(out == cid) & border] = IGNORE
    return out


def assign_dynamic_classes_slice(
    s2_arr: np.ndarray,
    s1_arr: np.ndarray,
    inside_aoi: np.ndarray,
    prototypes: Optional[Dict[int, np.ndarray]] = None,
    teacher_probs: Optional[np.ndarray] = None,
    prob_threshold: float = 0.90,
    max_per_class: int = 8000,
    dry_nbr: Optional[np.ndarray] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assign dynamic classes (2..6) for a single (year, season) slice using physics + prototypes + EMA Teacher."""
    _, h, w = s2_arr.shape
    mask = np.full((h, w), IGNORE, dtype=np.uint8)
    conf = np.zeros((h, w), dtype=np.float32)

    mndwi = s2_arr[7] if s2_arr.shape[0] > 7 else s2_arr[5]
    ndvi = s2_arr[5]
    vv = s1_arr[0]

    # Adaptive dNBR against dry-season NBR if available
    if dry_nbr is not None and s2_arr.shape[0] > 8:
        dnbr = dry_nbr - s2_arr[8]
    else:
        dnbr = np.where((ndvi < 0.18) & (mndwi < -0.05) & np.isfinite(ndvi), 0.25, 0.0).astype(np.float32)

    phys = paint_easy_classes(
        mndwi=mndwi,
        vv_db=vv,
        dnbr=dnbr,
        dike_mask=np.zeros((h, w), dtype=bool),
        water_id=5,
        burn_id=6,
        dike_id=7,
        ignore_index=IGNORE,
    )
    water_burn = ((phys == 5) | (phys == 6)) & inside_aoi
    mask[water_burn] = phys[water_burn]
    conf[water_burn] = 0.65

    # Prototype matching + EMA Teacher calibrated probabilities (>= 0.90)
    if teacher_probs is not None:
        # teacher_probs: (C, H, W) where C=8 (0..7)
        best_cls = np.argmax(teacher_probs[1:8], axis=0) + 1
        best_p = np.max(teacher_probs[1:8], axis=0)
        eligible = (
            inside_aoi
            & (mask == IGNORE)
            & (best_p >= prob_threshold)
            & np.isin(best_cls, DYNAMIC_CLASSES)
        )
        rng = np.random.default_rng(seed)
        for cid in DYNAMIC_CLASSES:
            idx = np.flatnonzero((eligible & (best_cls == cid)).reshape(-1))
            if idx.size == 0:
                continue
            if idx.size > max_per_class:
                idx = rng.choice(idx, size=max_per_class, replace=False)
            flat_m = mask.reshape(-1)
            flat_c = conf.reshape(-1)
            flat_m[idx] = np.uint8(cid)
            flat_c[idx] = np.clip(best_p.reshape(-1)[idx], 0.3, 0.85)
    elif prototypes:
        # Nearest cosine/Euclidean prototype in normalized feature space
        feat = np.concatenate([s2_arr[[1, 2, 3, 4, 5, 7]], s1_arr[:2]], axis=0)  # (8, H, W)
        valid_f = inside_aoi & (mask == IGNORE) & np.all(np.isfinite(feat) & (feat > -9000.0), axis=0)
        if np.any(valid_f):
            flat_f = feat[:, valid_f].T  # (N, 8)
            best_d = np.full(flat_f.shape[0], np.inf, dtype=np.float32)
            best_c = np.full(flat_f.shape[0], IGNORE, dtype=np.uint8)
            for cid, proto in prototypes.items():
                if cid not in DYNAMIC_CLASSES or proto.shape[0] != flat_f.shape[1]:
                    continue
                d = np.linalg.norm(flat_f - proto[None, :], axis=1)
                better = d < best_d
                best_d[better] = d[better]
                best_c[better] = np.uint8(cid)
            # Keep only tight prototype matches (<= 35th percentile distance)
            if np.any(np.isfinite(best_d)):
                thr = float(np.percentile(best_d[np.isfinite(best_d)], 35))
                keep = best_d <= thr
                flat_m = mask.reshape(-1)
                flat_c = conf.reshape(-1)
                v_idx = np.flatnonzero(valid_f.reshape(-1))[keep]
                flat_m[v_idx] = best_c[keep]
                flat_c[v_idx] = 0.45

    mask = _erode_1px_border(mask, DYNAMIC_CLASSES)
    conf[mask == IGNORE] = 0.0
    mask[~inside_aoi] = IGNORE
    conf[~inside_aoi] = 0.0
    return mask, conf


def propagate_bidirectional_11yr(
    slices: Dict[Tuple[int, str], dict],
    anchor_mask_2025: np.ndarray,
    anchor_conf_2025: np.ndarray,
    is_test_block: np.ndarray,
    inside_aoi: np.ndarray,
    anchor_year: int = 2025,
    years: Tuple[int, ...] = tuple(range(2016, 2027)),
    seasons: Tuple[str, ...] = ("dry", "transition", "flood"),
) -> Dict[Tuple[int, str], Tuple[np.ndarray, np.ndarray]]:
    """Run change-gated bi-directional propagation from 2025 -> 2026 and backward -> 2016.

    Hard-locks `mask[is_test_block] = 255` and `conf[is_test_block] = 0.0` on ALL 33 slices.
    """
    results: Dict[Tuple[int, str], Tuple[np.ndarray, np.ndarray]] = {}
    semi_by_year: Dict[int, np.ndarray] = {anchor_year: np.where(np.isin(anchor_mask_2025, SEMI_STABLE_CLASSES), anchor_mask_2025, IGNORE).astype(np.uint8)}

    def _dry_fields(yr: int) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        info = slices.get((yr, "dry")) or {}
        s2 = info.get("s2")
        s1 = info.get("s1")
        ndvi = s2[5] if s2 is not None else np.full(anchor_mask_2025.shape, np.nan, dtype=np.float32)
        vh = s1[1] if (s1 is not None and s1.shape[0] > 1) else None
        return ndvi, vh

    # Forward: 2025 -> 2026
    for yr in sorted(y for y in years if y > anchor_year):
        prev_yr = yr - 1
        if prev_yr in semi_by_year:
            ndvi_src, vh_src = _dry_fields(prev_yr)
            ndvi_dst, vh_dst = _dry_fields(yr)
            semi_by_year[yr] = propagate_semi_stable_step(semi_by_year[prev_yr], ndvi_src, ndvi_dst, vh_src, vh_dst)
        else:
            semi_by_year[yr] = np.full(anchor_mask_2025.shape, IGNORE, dtype=np.uint8)

    # Backward: 2025 -> 2016
    for yr in sorted((y for y in years if y < anchor_year), reverse=True):
        next_yr = yr + 1
        if next_yr in semi_by_year:
            ndvi_src, vh_src = _dry_fields(next_yr)
            ndvi_dst, vh_dst = _dry_fields(yr)
            semi_by_year[yr] = propagate_semi_stable_step(semi_by_year[next_yr], ndvi_src, ndvi_dst, vh_src, vh_dst)
        else:
            semi_by_year[yr] = np.full(anchor_mask_2025.shape, IGNORE, dtype=np.uint8)

    for yr in years:
        w_decay = temporal_confidence_weight(yr, source_weight=1.0, anchor_year=anchor_year)
        semi_mask = semi_by_year.get(yr, np.full(anchor_mask_2025.shape, IGNORE, dtype=np.uint8))
        for season in seasons:
            key = (yr, season)
            info = slices.get(key)
            if info is not None and info.get("s2") is not None and info.get("s1") is not None:
                dyn_mask, dyn_conf = assign_dynamic_classes_slice(
                    s2_arr=info["s2"],
                    s1_arr=info["s1"],
                    inside_aoi=inside_aoi,
                    prototypes=info.get("prototypes"),
                    teacher_probs=info.get("teacher_probs"),
                )
            else:
                dyn_mask = np.full(anchor_mask_2025.shape, IGNORE, dtype=np.uint8)
                dyn_conf = np.zeros(anchor_mask_2025.shape, dtype=np.float32)

            merged_mask = dyn_mask.copy()
            merged_conf = (dyn_conf * w_decay).astype(np.float32)

            semi_valid = np.isin(semi_mask, SEMI_STABLE_CLASSES) & inside_aoi
            merged_mask[semi_valid] = semi_mask[semi_valid]
            merged_conf[semi_valid] = np.float32(0.55 * w_decay)

            if yr == anchor_year:
                anc_valid = (anchor_mask_2025 >= 1) & (anchor_mask_2025 <= 7) & inside_aoi
                merged_mask[anc_valid] = anchor_mask_2025[anc_valid]
                merged_conf[anc_valid] = anchor_conf_2025[anc_valid]

            # Hard lock Gold Test blocks across all 33 slices
            merged_mask[is_test_block] = IGNORE
            merged_conf[is_test_block] = 0.0
            merged_mask[~inside_aoi] = IGNORE
            merged_conf[~inside_aoi] = 0.0

            results[key] = (merged_mask, merged_conf)
    return results
