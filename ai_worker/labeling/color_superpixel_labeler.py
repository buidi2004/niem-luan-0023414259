"""SLIC Superpixel + 12-Cluster GMM Color Self-Labeler for 4-Class Tram Chim (10 m Sentinel-2 + S1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import rasterio
from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter
from skimage.segmentation import find_boundaries, slic
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from training.spatial_split import IGNORE_INDEX, build_split_masks

CLASS_NAMES_4 = {
    1: "Rừng tràm",
    2: "Cỏ ngập nước",
    3: "Mặt nước",
    4: "Đất trống / Đê kênh",
}
VALID_4 = [1, 2, 3, 4]


def _robust_norm(band: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vals = band[mask & np.isfinite(band)]
    if vals.size == 0:
        return np.zeros_like(band, dtype=np.float32)
    lo, hi = np.percentile(vals, [2.0, 98.0])
    return np.clip((band - lo) / max(1e-6, hi - lo), 0.0, 1.0).astype(np.float32)


def _classify_year_superpixels(
    s2_dry_p: Path,
    s2_flood_p: Path,
    s1_dry_p: Path,
    seg_flat: np.ndarray,
    counts_all: np.ndarray,
    kept_seg_ids_arr: np.ndarray,
    max_sid: int,
    shape_hw: Tuple[int, int],
    s1_flood_p: Path | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Quickly compute per-superpixel (class_id, ndvi_d, mndwi_d) for a given year."""
    H, W = shape_hw
    if not (s2_dry_p.is_file() and s2_flood_p.is_file() and s1_dry_p.is_file()):
        return None
    with rasterio.open(s2_dry_p) as s_d:
        if s_d.shape != (H, W):
            return None
        d_b2, d_b3, d_b4, d_b8, d_b11 = [
            np.where(np.isfinite(b) & (b > -100.0), b, 0.0).astype(np.float32)
            for b in (s_d.read(i) for i in (1, 2, 3, 4, 5))
        ]
    with rasterio.open(s2_flood_p) as s_f:
        if s_f.shape != (H, W):
            return None
        f_b3, f_b4, f_b8, f_b11 = [s_f.read(i).astype(np.float32) for i in (2, 3, 4, 5)]
    with rasterio.open(s1_dry_p) as r_d:
        if r_d.shape != (H, W):
            return None
        d_vv = np.clip(np.where(np.isfinite(r_d.read(1)) & (r_d.read(1) > -100.0), r_d.read(1), -11.5), -30.0, 5.0).astype(np.float32)
        d_vh = np.clip(np.where(np.isfinite(r_d.read(2)) & (r_d.read(2) > -100.0), r_d.read(2), -17.0), -30.0, 5.0).astype(np.float32)

    if s1_flood_p is not None and s1_flood_p.is_file():
        with rasterio.open(s1_flood_p) as r_f:
            f_vh = np.clip(np.where(np.isfinite(r_f.read(2)) & (r_f.read(2) > -100.0), r_f.read(2), d_vh), -30.0, 5.0).astype(np.float32)
    else:
        f_vh = d_vh

    ndvi_d = np.clip((d_b8 - d_b4) / (d_b8 + d_b4 + 1e-6), -1.0, 1.0)
    ndwi_d = np.clip((d_b3 - d_b8) / (d_b3 + d_b8 + 1e-6), -1.0, 1.0)
    mndwi_d = np.clip((d_b3 - d_b11) / (d_b3 + d_b11 + 1e-6), -1.0, 1.0)
    ndmi_d = np.clip((d_b8 - d_b11) / (d_b8 + d_b11 + 1e-6), -1.0, 1.0)
    bsi_d = np.clip(((d_b11 + d_b4) - (d_b8 + d_b2)) / (d_b11 + d_b4 + d_b8 + d_b2 + 1e-6), -1.0, 1.0)

    f_ok = np.isfinite(f_b8) & (f_b8 > -100.0) & np.isfinite(f_b4) & (f_b4 > -100.0) & ((f_b8 + f_b4) > 0.0)
    f_b3c = np.where(f_ok, f_b3, d_b3)
    f_b4c = np.where(f_ok, f_b4, d_b4)
    f_b8c = np.where(f_ok, f_b8, d_b8)
    f_b11c = np.where(f_ok & np.isfinite(f_b11) & (f_b11 > -100.0), f_b11, d_b11)
    ndvi_f = np.clip((f_b8c - f_b4c) / (f_b8c + f_b4c + 1e-6), -1.0, 1.0)
    mndwi_f = np.clip((f_b3c - f_b11c) / (f_b3c + f_b11c + 1e-6), -1.0, 1.0)

    b8_clean = np.where(np.isfinite(d_b8) & (d_b8 > 0.0), d_b8, 0.0)
    m1 = uniform_filter(b8_clean, size=3, mode="nearest")
    m2 = uniform_filter(b8_clean * b8_clean, size=3, mode="nearest")
    tex_b8 = np.sqrt(np.maximum(0.0, m2 - m1 * m1))

    def _m(arr2d: np.ndarray) -> np.ndarray:
        vals = np.nan_to_num(arr2d.ravel(), nan=0.0, posinf=0.0, neginf=0.0)
        sums = np.bincount(seg_flat, weights=vals, minlength=max_sid + 1)
        return (sums[kept_seg_ids_arr] / np.maximum(counts_all[kept_seg_ids_arr], 1)).astype(np.float32)

    s_ndvi_d = _m(ndvi_d)
    s_ndvi_f = _m(ndvi_f)
    s_ndwi_d = _m(ndwi_d)
    s_mndwi_d = _m(mndwi_d)
    s_mndwi_f = _m(mndwi_f)
    s_ndmi_d = _m(ndmi_d)
    s_bsi = _m(bsi_d)
    s_b4 = _m(d_b4)
    s_b8 = _m(d_b8)
    s_b11 = _m(d_b11)
    s_vh = _m(d_vh)
    s_vh_max = _m(np.maximum(d_vh, f_vh))
    s_vv = _m(d_vv)
    s_tex = _m(tex_b8)

    grass_cand = (s_ndvi_d >= 0.25) & (s_ndvi_d <= 0.55) & (s_vh <= -16.0)
    grass_tex_med = float(np.median(s_tex[grass_cand])) if np.any(grass_cand) else float(np.percentile(s_tex, 35))

    cls_arr = np.full(len(kept_seg_ids_arr), 2, dtype=np.uint8)
    is_water = (
        (s_mndwi_d > -0.10)
        | (s_ndwi_d > -0.08)
        | ((s_b11 < 1250.0) & (s_b8 < 1550.0))
        | ((s_vv < -15.8) & (s_mndwi_d > -0.25))
    ) & (s_ndvi_d < 0.30)
    is_bare = (
        (~is_water)
        & (s_ndvi_d < 0.23)
        & (s_ndvi_f < 0.25)
        & (s_mndwi_d < -0.15)
        & (s_mndwi_f < -0.05)
        & (s_bsi > 0.08)
        & (s_b4 > 950.0)
    )
    is_mel_1a = (
        (~is_water)
        & (~is_bare)
        & (s_ndvi_d > 0.54)
        & (s_ndvi_f > 0.48)
        & (s_vh_max > -15.6)
        & ((s_ndmi_d > -0.08) | (s_b4 < 620.0))
    )
    is_mel_1b = (
        (~is_water)
        & (~is_bare)
        & (~is_mel_1a)
        & (s_ndvi_d >= 0.42)
        & (s_ndvi_d <= 0.54)
        & (s_ndvi_f >= 0.38)
        & (s_vh > -15.7)
        & (s_tex >= grass_tex_med * 0.95)
    )
    cls_arr[is_water] = 3
    cls_arr[is_bare] = 4
    cls_arr[is_mel_1a | is_mel_1b] = 1
    return cls_arr, s_ndvi_d, s_mndwi_d


def generate_color_superpixel_labels(
    s2_dry_path: Path,
    s2_flood_path: Path,
    s1_dry_path: Path,
    s1_flood_path: Path,
    inside_aoi: np.ndarray,
    transform: Any,
    esa_wc_path: Path | None = None,
    ext_ref_path: Path | None = None,
    avg_px_per_seg: int = 20,
    purity_thresh: float = 0.90,
    seed: int = 42,
    multiyear_cache_dir: Path | None = None,
    holdout_mask: np.ndarray | None = None,
    human_train_mask: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Segment B8-B4-B3 & B11-B8-B4 via SLIC, fit 12-cluster GMM (1A dense + 1B sparse Melaleuca), filter 2024-2026 stability, erode 1 px, inject linear canal/dike seeds, and split 1x1 km."""
    with rasterio.open(s2_dry_path) as s_d:
        d_raw = [s_d.read(i).astype(np.float32) for i in (1, 2, 3, 4, 5)]
    with rasterio.open(s2_flood_path) as s_f:
        f_raw = [s_f.read(i).astype(np.float32) for i in (1, 2, 3, 4, 5)]
    with rasterio.open(s1_dry_path) as r_d:
        d_vv = np.clip(np.where(np.isfinite(r_d.read(1)) & (r_d.read(1) > -100.0), r_d.read(1), -11.5), -30.0, 5.0).astype(np.float32)
        d_vh = np.clip(np.where(np.isfinite(r_d.read(2)) & (r_d.read(2) > -100.0), r_d.read(2), -17.0), -30.0, 5.0).astype(np.float32)
    with rasterio.open(s1_flood_path) as r_f:
        f_vv = np.clip(np.where(np.isfinite(r_f.read(1)) & (r_f.read(1) > -100.0), r_f.read(1), d_vv), -30.0, 5.0).astype(np.float32)
        f_vh = np.clip(np.where(np.isfinite(r_f.read(2)) & (r_f.read(2) > -100.0), r_f.read(2), d_vh), -30.0, 5.0).astype(np.float32)

    H, W = d_raw[3].shape
    valid_px = inside_aoi & np.isfinite(d_raw[3]) & (d_raw[3] > -100.0) & (d_raw[2] > -100.0) & ((d_raw[3] + d_raw[2]) > 0.0)
    d_b2, d_b3, d_b4, d_b8, d_b11 = [np.clip(np.where(valid_px, b, 0.0), 0.0, 15000.0).astype(np.float32) for b in d_raw]

    f_valid = valid_px & np.isfinite(f_raw[3]) & (f_raw[3] > -100.0) & np.isfinite(f_raw[2]) & (f_raw[2] > -100.0) & ((f_raw[3] + f_raw[2]) > 0.0)
    f_b2, f_b3, f_b4, f_b8, f_b11 = [
        np.clip(np.where(f_valid & np.isfinite(fb) & (fb > -100.0), fb, db), 0.0, 15000.0).astype(np.float32)
        for fb, db in zip(f_raw, (d_b2, d_b3, d_b4, d_b8, d_b11))
    ]

    # Auxiliary ESA WorldCover & External Consensus priors (when aligned)
    wc = np.zeros((H, W), dtype=np.uint8)
    has_wc = False
    if esa_wc_path and esa_wc_path.is_file():
        with rasterio.open(esa_wc_path) as wsrc:
            if wsrc.shape == (H, W):
                wc = wsrc.read(1).astype(np.uint8)
                has_wc = True

    dw_trees = np.zeros((H, W), dtype=np.float32)
    dw_water = np.zeros((H, W), dtype=np.float32)
    dw_bare_built = np.zeros((H, W), dtype=np.float32)
    if ext_ref_path and ext_ref_path.is_file():
        with rasterio.open(ext_ref_path) as esrc:
            if esrc.shape == (H, W) and esrc.count >= 11:
                dw_water = np.nan_to_num(esrc.read(5).astype(np.float32), nan=0.0)
                dw_trees = np.nan_to_num(esrc.read(6).astype(np.float32), nan=0.0)
                dw_bare_built = np.nan_to_num(esrc.read(10).astype(np.float32) + esrc.read(11).astype(np.float32), nan=0.0)

    # Indices: NDVI, NDWI, MNDWI, NDMI, BSI
    ndvi_d = np.clip((d_b8 - d_b4) / (d_b8 + d_b4 + 1e-6), -1.0, 1.0)
    ndwi_d = np.clip((d_b3 - d_b8) / (d_b3 + d_b8 + 1e-6), -1.0, 1.0)
    mndwi_d = np.clip((d_b3 - d_b11) / (d_b3 + d_b11 + 1e-6), -1.0, 1.0)
    ndmi_d = np.clip((d_b8 - d_b11) / (d_b8 + d_b11 + 1e-6), -1.0, 1.0)
    bsi_d = np.clip(((d_b11 + d_b4) - (d_b8 + d_b2)) / (d_b11 + d_b4 + d_b8 + d_b2 + 1e-6), -1.0, 1.0)

    ndvi_f = np.clip((f_b8 - f_b4) / (f_b8 + f_b4 + 1e-6), -1.0, 1.0)
    mndwi_f = np.clip((f_b3 - f_b11) / (f_b3 + f_b11 + 1e-6), -1.0, 1.0)
    dmndwi = mndwi_f - mndwi_d

    # Local canopy texture (3x3 std of B8) & 9x9 contrast for linear canals/dikes
    b8_clean = np.where(valid_px, d_b8, 0.0)
    m1 = uniform_filter(b8_clean, size=3, mode="nearest")
    m2 = uniform_filter(b8_clean * b8_clean, size=3, mode="nearest")
    tex_b8 = np.sqrt(np.maximum(0.0, m2 - m1 * m1))

    fill_b11 = float(np.median(d_b11[valid_px])) if np.any(valid_px) else 2200.0
    fill_mndwi = float(np.median(mndwi_d[valid_px])) if np.any(valid_px) else -0.5
    fill_b4 = float(np.median(d_b4[valid_px])) if np.any(valid_px) else 700.0
    b11_loc9 = uniform_filter(np.where(valid_px, d_b11, fill_b11).astype(np.float32), size=9, mode="nearest")
    mndwi_loc9 = uniform_filter(np.where(valid_px, mndwi_d, fill_mndwi).astype(np.float32), size=9, mode="nearest")
    b4_loc9 = uniform_filter(np.where(valid_px, d_b4, fill_b4).astype(np.float32), size=9, mode="nearest")

    # Normalized 6-channel false-color stack: B8-B4-B3 + B11-B8-B4 for SLIC superpixels
    slic_stack = np.stack(
        [
            _robust_norm(d_b8, valid_px),
            _robust_norm(d_b4, valid_px),
            _robust_norm(d_b3, valid_px),
            _robust_norm(d_b11, valid_px),
            _robust_norm(f_b8, valid_px),
            _robust_norm(f_b3, valid_px),
        ],
        axis=-1,
    )

    n_segments = max(1200, int((H * W) / max(10, avg_px_per_seg)))
    segments = slic(
        slic_stack,
        n_segments=n_segments,
        compactness=0.15,
        sigma=0.8,
        max_num_iter=6,
        channel_axis=-1,
        start_label=1,
    )
    segments = np.where(valid_px, segments, 0)

    # Eroded interior of every superpixel (1 px = 10 m) to remove boundary mixed pixels
    seg_bounds = find_boundaries(segments, mode="inner")
    core_valid = valid_px & (segments > 0) & (~seg_bounds)

    seg_flat = np.where(core_valid, segments, 0).ravel()
    max_sid = int(seg_flat.max())
    counts_all = np.bincount(seg_flat, minlength=max_sid + 1)
    kept_seg_ids_arr = np.where((np.arange(max_sid + 1) > 0) & (counts_all >= 3))[0]
    kept_seg_ids = [int(x) for x in kept_seg_ids_arr]

    def _seg_means(arr2d: np.ndarray) -> np.ndarray:
        vals = np.nan_to_num(arr2d.ravel(), nan=0.0, posinf=0.0, neginf=0.0)
        sums = np.bincount(seg_flat, weights=vals, minlength=max_sid + 1)
        return (sums[kept_seg_ids_arr] / np.maximum(counts_all[kept_seg_ids_arr], 1)).astype(np.float32)

    m_ndvi_d = _seg_means(ndvi_d)
    m_ndvi_f = _seg_means(ndvi_f)
    m_ndwi_d = _seg_means(ndwi_d)
    m_mndwi_d = _seg_means(mndwi_d)
    m_mndwi_f = _seg_means(mndwi_f)
    m_ndmi_d = _seg_means(ndmi_d)
    m_dmndwi = _seg_means(dmndwi)
    m_bsi = _seg_means(bsi_d)
    m_tex = _seg_means(tex_b8)
    m_b8 = _seg_means(d_b8)
    m_b4 = _seg_means(d_b4)
    m_b11 = _seg_means(d_b11)
    m_vh = _seg_means(d_vh)
    m_vh_f = _seg_means(f_vh)
    m_vh_max = _seg_means(np.maximum(d_vh, f_vh))
    m_vv = _seg_means(d_vv)
    m_wc_tree = _seg_means((wc == 10).astype(np.float32)) if has_wc else np.zeros(len(kept_seg_ids), dtype=np.float32)
    m_wc_grass = _seg_means(np.isin(wc, (30, 40, 80, 90)).astype(np.float32)) if has_wc else np.zeros(len(kept_seg_ids), dtype=np.float32)
    m_wc_wetgrass = _seg_means(np.isin(wc, (30, 40, 90)).astype(np.float32)) if has_wc else np.zeros(len(kept_seg_ids), dtype=np.float32)
    m_dw_tree = _seg_means(dw_trees)

    X_seg = np.stack([m_ndvi_d, m_ndvi_f, m_mndwi_d, m_mndwi_f, m_dmndwi, m_bsi, m_tex, m_b8, m_b4, m_b11, m_vh, m_vv], axis=1)
    stats_list: List[Dict[str, float]] = [
        {
            "ndvi_d": float(m_ndvi_d[i]),
            "ndvi_f": float(m_ndvi_f[i]),
            "ndwi_d": float(m_ndwi_d[i]),
            "mndwi_d": float(m_mndwi_d[i]),
            "mndwi_f": float(m_mndwi_f[i]),
            "ndmi_d": float(m_ndmi_d[i]),
            "dmndwi": float(m_dmndwi[i]),
            "bsi": float(m_bsi[i]),
            "tex": float(m_tex[i]),
            "b8": float(m_b8[i]),
            "b4": float(m_b4[i]),
            "b11": float(m_b11[i]),
            "vh": float(m_vh[i]),
            "vh_f": float(m_vh_f[i]),
            "vh_max": float(m_vh_max[i]),
            "vv": float(m_vv[i]),
            "wc_tree": float(m_wc_tree[i]),
            "wc_grass": float(m_wc_grass[i]),
            "wc_wetgrass": float(m_wc_wetgrass[i]),
            "dw_tree": float(m_dw_tree[i]),
        }
        for i in range(len(kept_seg_ids))
    ]
    X_seg = np.nan_to_num(X_seg, nan=0.0, posinf=0.0, neginf=0.0)
    X_scaled = StandardScaler().fit_transform(X_seg).astype(np.float64)

    gmm = GaussianMixture(n_components=12, covariance_type="full", reg_covar=1e-4, random_state=seed, max_iter=200)
    gmm.fit(X_scaled)
    probs = gmm.predict_proba(X_scaled)
    comp_ids = np.argmax(probs, axis=1)
    comp_purity = np.max(probs, axis=1)

    grass_tex_vals = [s["tex"] for s in stats_list if 0.25 <= s["ndvi_d"] <= 0.55 and s["vh"] <= -16.5]
    grass_tex_med = float(np.median(grass_tex_vals)) if grass_tex_vals else float(np.percentile([s["tex"] for s in stats_list], 35))

    def _rule_segment(s: Dict[str, float]) -> Tuple[int, str]:
        is_w = (
            (s["mndwi_d"] > -0.10)
            or (s["ndwi_d"] > -0.08)
            or (s["b11"] < 1250.0 and s["b8"] < 1550.0)
            or (s["vv"] < -15.8 and s["mndwi_d"] > -0.25)
        ) and s["ndvi_d"] < 0.30
        if is_w:
            return 3, "3"

        is_b = (
            s["ndvi_d"] < 0.23
            and s["ndvi_f"] < 0.25
            and s["mndwi_d"] < -0.15
            and s["mndwi_f"] < -0.05
            and s["bsi"] > 0.08
            and s["b4"] > 950.0
        )
        if is_b:
            return 4, "4"

        strong_tree_override = (s["vh"] > -14.2) and (s["ndvi_d"] > 0.62) and (s["b11"] < 1900.0)
        pure_wc_grass = has_wc and (s["wc_grass"] >= 0.75) and (not strong_tree_override)

        is_1a = (
            (not pure_wc_grass)
            and s["ndvi_d"] > 0.54
            and s["ndvi_f"] > 0.48
            and s["vh_max"] > -15.6
            and (s["ndmi_d"] > -0.08 or s["b4"] < 620.0)
        )
        if is_1a:
            return 1, "1A"

        is_1b = (
            (not pure_wc_grass)
            and (0.42 <= s["ndvi_d"] <= 0.54)
            and s["ndvi_f"] >= 0.38
            and s["vh"] > -15.7
            and s["vh_f"] > -15.4
            and (s["tex"] >= grass_tex_med * 0.95 or s["wc_tree"] >= 0.60)
        )
        if is_1b:
            return 1, "1B"

        return 2, "2"

    cluster_to_class: Dict[int, int] = {}
    cluster_group_tag: Dict[int, str] = {}
    for k in range(12):
        idx_k = np.where(comp_ids == k)[0]
        if idx_k.size == 0:
            cluster_to_class[k] = 2
            cluster_group_tag[k] = "2"
            continue
        mean_stats = {
            key: float(np.mean([stats_list[i][key] for i in idx_k]))
            for key in stats_list[0]
        }
        cid_k, tag_k = _rule_segment(mean_stats)
        cluster_to_class[k] = cid_k
        cluster_group_tag[k] = tag_k

    # Per-superpixel assignment with woody/grass disambiguation guards
    seg_cls = np.full(len(kept_seg_ids), IGNORE_INDEX, dtype=np.uint8)
    seg_mel_group = np.zeros(len(kept_seg_ids), dtype=np.uint8)  # 1=1A dense, 2=1B sparse/young
    for i, s in enumerate(stats_list):
        rule_c, rule_tag = _rule_segment(s)
        is_1a = rule_tag == "1A"
        is_1b = rule_tag == "1B"
        is_dry_sedge = (
            0.18 <= s["ndvi_d"] < 0.34
            and s["mndwi_d"] < -0.18
            and (s["ndvi_f"] >= 0.32 or s["mndwi_f"] > -0.05 or s["wc_wetgrass"] >= 0.55)
        )
        is_lush_grass = (0.28 <= s["ndvi_d"] <= 0.68) and (s["vh"] <= -16.0)
        is_woody_conflicted = (s["wc_tree"] >= 0.60) or (s["dw_tree"] > 0.40) or (s["vh"] > -15.3)

        if comp_purity[i] >= purity_thresh:
            c_assigned = cluster_to_class[int(comp_ids[i])]
            tag_assigned = cluster_group_tag[int(comp_ids[i])]
            if c_assigned == 2 and (is_1a or is_1b):
                c_assigned = 1
                tag_assigned = "1A" if is_1a else "1B"
            elif c_assigned == 1 and rule_c == 2 and s["vh"] <= -16.2:
                c_assigned = 2
                tag_assigned = "2"
            elif c_assigned == 4 and is_dry_sedge:
                c_assigned = 2
                tag_assigned = "2"

            if c_assigned == 2 and is_woody_conflicted and (not is_lush_grass):
                c_assigned = IGNORE_INDEX
                tag_assigned = "ignore"

            seg_cls[i] = c_assigned
            if c_assigned == 1:
                seg_mel_group[i] = 2 if (tag_assigned == "1B" or is_1b) else 1
        elif (is_1a or is_1b) and comp_purity[i] >= max(0.75, purity_thresh - 0.12):
            seg_cls[i] = 1
            seg_mel_group[i] = 1 if is_1a else 2
        elif is_dry_sedge and (not is_woody_conflicted) and comp_purity[i] >= max(0.75, purity_thresh - 0.12):
            seg_cls[i] = 2

    # Multi-year stability filter (2024-2026) from data/raw/cache/multiyear_manifest.json
    if multiyear_cache_dir is None:
        for cand_dir in (s2_dry_path.parents[1], s2_dry_path.parents[2] / "raw" / "cache"):
            if (cand_dir / "multiyear_manifest.json").is_file():
                multiyear_cache_dir = cand_dir
                break

    multiyear_ignored_segs = 0
    if multiyear_cache_dir is not None and (multiyear_cache_dir / "multiyear_manifest.json").is_file():
        try:
            manifest = json.loads((multiyear_cache_dir / "multiyear_manifest.json").read_text(encoding="utf-8"))
            base_root = multiyear_cache_dir.parents[2] if len(multiyear_cache_dir.parents) >= 3 else multiyear_cache_dir.parent
            yr_outputs: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

            def _rp(rel: str) -> Path:
                p = Path(rel)
                return p if p.is_absolute() else (base_root / p)

            for yr_str in ("2024", "2025", "2026"):
                yf = (manifest.get("by_year") or {}).get(yr_str, {}).get("files") or {}
                if not yf:
                    continue
                s1f_rel = (yf.get("s1_flood") or {}).get("path")
                res_y = _classify_year_superpixels(
                    _rp(yf["s2_dry"]["path"]),
                    _rp(yf["s2_flood"]["path"]),
                    _rp(yf["s1_dry"]["path"]),
                    seg_flat,
                    counts_all,
                    kept_seg_ids_arr,
                    max_sid,
                    (H, W),
                    s1_flood_p=_rp(s1f_rel) if s1f_rel else None,
                )
                if res_y is not None:
                    yr_outputs[yr_str] = res_y

            if len(yr_outputs) >= 2:
                ndvi_26 = m_ndvi_d
                mndwi_26 = m_mndwi_d
                for i in range(len(kept_seg_ids)):
                    if seg_cls[i] == IGNORE_INDEX:
                        continue
                    c_cur = int(seg_cls[i])
                    votes = [int(yr_outputs[y][0][i]) for y in yr_outputs]
                    consistent_cnt = sum(1 for v in votes if v == c_cur)
                    spectral_stable = all(
                        abs(float(ndvi_26[i]) - float(y_ndvi[i])) <= 0.24
                        and abs(float(mndwi_26[i]) - float(y_mndwi[i])) <= 0.24
                        for _, (_, y_ndvi, y_mndwi) in yr_outputs.items()
                    )
                    if consistent_cnt < len(yr_outputs) or not spectral_stable:
                        if not (consistent_cnt >= max(2, len(yr_outputs) - 1) and spectral_stable):
                            seg_cls[i] = IGNORE_INDEX
                            seg_mel_group[i] = 0
                            multiyear_ignored_segs += 1
        except Exception:
            pass

    sid_to_cls = np.full(max_sid + 1, IGNORE_INDEX, dtype=np.uint8)
    sid_to_grp = np.zeros(max_sid + 1, dtype=np.uint8)
    for i, sid in enumerate(kept_seg_ids):
        sid_to_cls[sid] = seg_cls[i]
        sid_to_grp[sid] = seg_mel_group[i]
    seed_mask = sid_to_cls[seg_flat].reshape(H, W)
    mel_grp_mask = sid_to_grp[seg_flat].reshape(H, W)

    # First erode 1 px (10 m) at adjacent class borders on broad superpixel seeds BEFORE thin linear canal/dike injection
    valid_lbl = (seed_mask >= 1) & (seed_mask <= 4)
    border_conflict = np.zeros((H, W), dtype=bool)
    for c in VALID_4:
        other_cls = valid_lbl & (seed_mask != c)
        other_dil = maximum_filter(other_cls.astype(np.uint8), size=3) > 0
        border_conflict |= (seed_mask == c) & other_dil
    seed_mask[border_conflict] = IGNORE_INDEX
    mel_grp_mask[seed_mask != 1] = 0

    # Physical Class 3 (Water + narrow 10-20m canals) & Class 4 (Dry Dike/Road/Bare) seed injection
    w_open = valid_px & (
        ((mndwi_d > -0.12) & (ndvi_d < 0.28))
        | ((ndwi_d > -0.08) & (ndvi_d < 0.26))
        | ((d_b11 < 1180.0) & (d_b8 < 1480.0) & (ndvi_d < 0.30) & (d_b11 > 0.0))
        | ((wc == 80) & (ndvi_d < 0.32) & (d_b11 < 1650.0))
        | ((dw_water >= 0.35) & (ndvi_d < 0.30))
    )
    w_canal = (
        valid_px
        & (~w_open)
        & ((d_b11 - b11_loc9) < -320.0)
        & ((mndwi_d - mndwi_loc9) > 0.065)
        & (d_b11 < 1850.0)
        & (ndvi_d < 0.40)
    )
    water_cand = w_open | w_canal
    # Rank canals & open water into clean seeds (~6,000-7,500 px) without getting eroded away
    cur_w_cnt = int((seed_mask == 3).sum())
    if cur_w_cnt < 7200:
        avail_w = water_cand & ((seed_mask == IGNORE_INDEX) | (seed_mask == 4))
        ys_w, xs_w = np.where(avail_w)
        need_w = max(0, 7200 - cur_w_cnt)
        if ys_w.size > need_w and need_w > 0:
            w_score = (mndwi_d[ys_w, xs_w] - mndwi_loc9[ys_w, xs_w]) + mndwi_d[ys_w, xs_w] - 0.04 * np.clip(d_vv[ys_w, xs_w], -30.0, 0.0)
            top_w = np.argsort(w_score)[::-1][:need_w]
            seed_mask[ys_w[top_w], xs_w[top_w]] = 3
        elif ys_w.size > 0:
            seed_mask[ys_w, xs_w] = 3

    aoi_edge = valid_px & (~(minimum_filter(inside_aoi.astype(np.uint8), size=7) > 0))
    near_water_or_edge = aoi_edge | (maximum_filter(water_cand.astype(np.uint8), size=7) > 0)
    dike_linear = (
        valid_px
        & (~water_cand)
        & near_water_or_edge
        & (((d_b4 - b4_loc9) > 130.0) | (d_b4 > 980.0) | (d_b2 > 740.0))
        & (ndvi_d < 0.36)
        & (bsi_d > 0.05)
        & (mndwi_d < -0.15)
    )
    bare_persistent = (
        valid_px
        & (~water_cand)
        & (np.isin(wc, (50, 60)) | (dw_bare_built >= 0.22))
        & (ndvi_d < 0.32)
        & (mndwi_d < -0.15)
        & (bsi_d > 0.04)
    )
    bare_cand = dike_linear | bare_persistent
    cur_b_cnt = int((seed_mask == 4).sum())
    if cur_b_cnt < 5500:
        avail_b = bare_cand & (seed_mask == IGNORE_INDEX)
        ys_b, xs_b = np.where(avail_b)
        need_b = max(0, 5500 - cur_b_cnt)
        if ys_b.size > need_b and need_b > 0:
            b_score = bsi_d[ys_b, xs_b] + np.clip((d_b4[ys_b, xs_b] - b4_loc9[ys_b, xs_b]) / 1000.0, -0.5, 1.5)
            top_b = np.argsort(b_score)[::-1][:need_b]
            seed_mask[ys_b[top_b], xs_b[top_b]] = 4
        elif ys_b.size > 0:
            seed_mask[ys_b, xs_b] = 4

    # Fuse verified human train polygons/points (outside holdout)
    if human_train_mask is not None and human_train_mask.shape == (H, W):
        ht = valid_px & (human_train_mask >= 1) & (human_train_mask <= 4)
        seed_mask[ht] = human_train_mask[ht]

    # Strict anti-leakage holdout lock
    if holdout_mask is not None and holdout_mask.shape == (H, W):
        seed_mask[np.asarray(holdout_mask, dtype=bool)] = IGNORE_INDEX
    mel_grp_mask[seed_mask != 1] = 0

    # Balance cap per class (max 8000 px/class) so no class overwhelms training
    rng = np.random.default_rng(seed)
    for c in VALID_4:
        ys, xs = np.where(seed_mask == c)
        if ys.size > 8000:
            drop_idx = rng.choice(ys.size, size=ys.size - 8000, replace=False)
            seed_mask[ys[drop_idx], xs[drop_idx]] = IGNORE_INDEX
    mel_grp_mask[seed_mask != 1] = 0

    # Spatial 1x1 km split (250 m buffer) ensuring all 4 classes in both Train & Val
    chosen_fold = 0
    best_sc = (-1, -1)
    tr_mask, va_mask = None, None
    for f_try in range(5):
        tr_t, va_t, _, _ = build_split_masks(seed_mask, transform, fold=f_try, n_folds=5, block_size_m=1000.0, buffer_m=250.0, test_ratio=0.0)
        n_cls = sum(1 for c in VALID_4 if int((va_t == c).sum()) >= 20 and int((tr_t == c).sum()) >= 50)
        min_px = min(min(int((va_t == c).sum()), int((tr_t == c).sum())) for c in VALID_4)
        if (n_cls, min_px) > best_sc:
            best_sc = (n_cls, min_px)
            chosen_fold = f_try
            tr_mask, va_mask = tr_t, va_t

    return {
        "seed_mask": seed_mask,
        "train_mask": tr_mask,
        "val_mask": va_mask,
        "chosen_fold": chosen_fold,
        "n_superpixels": len(kept_seg_ids),
        "melaleuca_1a_pixels": int((mel_grp_mask == 1).sum()),
        "melaleuca_1b_pixels": int((mel_grp_mask == 2).sum()),
        "multiyear_ignored_segments": multiyear_ignored_segs,
        "seed_counts": {c: int((seed_mask == c).sum()) for c in VALID_4},
        "train_counts": {c: int((tr_mask == c).sum()) for c in VALID_4},
        "val_counts": {c: int((va_mask == c).sum()) for c in VALID_4},
    }
