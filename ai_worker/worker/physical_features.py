"""Scale-invariant physical spectral/SAR features & 4-class Tram Chim post-processing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import rasterio
from scipy.ndimage import label as cc_label
from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter

from worker.inference import fast_majority_filter, refine_water_vs_dike


def _safe_band_read(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read().astype(np.float32)


def _valid_s2_pixel_mask(arr: np.ndarray, inside_aoi: np.ndarray) -> np.ndarray:
    """Return True where S2 bands [B2,B3,B4,B8,B11] are finite and non-nodata."""
    b = arr[:5]
    return (
        inside_aoi
        & np.isfinite(b).all(axis=0)
        & (b > -100.0).all(axis=0)
        & (arr[:4].sum(axis=0) > 0.0)
    )


def _gap_fill_with_validity(
    primary_path: Path,
    fallback_paths: Tuple[Path, ...],
    inside_aoi: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Read S2 raster, record originally valid AOI pixels, then gap-fill missing AOI pixels."""
    arr = _safe_band_read(primary_path)
    orig_valid = _valid_s2_pixel_mask(arr, inside_aoi)
    clean = np.where(np.isfinite(arr) & (arr > -100.0), arr, 0.0).astype(np.float32)
    missing = inside_aoi & (~orig_valid)
    if np.any(missing):
        for fb_p in fallback_paths:
            if not fb_p.is_file():
                continue
            fb_arr = _safe_band_read(fb_p)
            fb_ok = _valid_s2_pixel_mask(fb_arr, inside_aoi)
            fill = missing & fb_ok
            if np.any(fill):
                clean[:, fill] = np.where(np.isfinite(fb_arr) & (fb_arr > -100.0), fb_arr, 0.0)[:, fill]
                missing = inside_aoi & (~_valid_s2_pixel_mask(clean, inside_aoi))
            if not np.any(missing):
                break
    return clean, orig_valid


def compute_physical_bands_from_arrays(
    d_arr: np.ndarray,
    f_arr: np.ndarray,
    s1_d: np.ndarray,
    s1_f: np.ndarray,
    flood_valid: np.ndarray,
    inside_aoi: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute standardized physical spectral, SAR, texture, and local-contrast 2D arrays."""
    b2_d, b3_d, b4_d, b8_d, b11_d = [
        np.clip(np.nan_to_num(d_arr[i], nan=0.0, posinf=0.0, neginf=0.0), 0.0, 15000.0).astype(np.float32)
        for i in range(5)
    ]
    b3_f, b4_f, b8_f, b11_f = [
        np.clip(np.nan_to_num(f_arr[i], nan=0.0, posinf=0.0, neginf=0.0), 0.0, 15000.0).astype(np.float32)
        for i in (1, 2, 3, 4)
    ]

    eps = np.float32(1e-6)
    ndvi_d = np.clip((b8_d - b4_d) / (b8_d + b4_d + eps), -1.0, 1.0).astype(np.float32)
    ndwi_d = np.clip((b3_d - b8_d) / (b3_d + b8_d + eps), -1.0, 1.0).astype(np.float32)
    mndwi_d = np.clip((b3_d - b11_d) / (b3_d + b11_d + eps), -1.0, 1.0).astype(np.float32)
    ndmi_d = np.clip((b8_d - b11_d) / (b8_d + b11_d + eps), -1.0, 1.0).astype(np.float32)
    bsi_d = np.clip(((b11_d + b4_d) - (b8_d + b2_d)) / (b11_d + b4_d + b8_d + b2_d + eps), -1.0, 1.0).astype(np.float32)

    ndvi_f_raw = np.clip((b8_f - b4_f) / (b8_f + b4_f + eps), -1.0, 1.0).astype(np.float32)
    mndwi_f_raw = np.clip((b3_f - b11_f) / (b3_f + b11_f + eps), -1.0, 1.0).astype(np.float32)
    # Keep dry values if flood+transition fallback were somehow invalid
    has_f_vals = (b8_f + b4_f) > 0.0
    ndvi_f = np.where(has_f_vals, ndvi_f_raw, ndvi_d).astype(np.float32)
    mndwi_f = np.where(has_f_vals, mndwi_f_raw, mndwi_d).astype(np.float32)

    def _clean_sar(arr: np.ndarray, ch: int, default_val: float) -> np.ndarray:
        v = arr[ch].astype(np.float32)
        ok = np.isfinite(v) & (v > -100.0)
        return np.clip(np.where(ok, v, default_val), -30.0, 5.0).astype(np.float32)

    vv_d = _clean_sar(s1_d, 0, -11.5)
    vh_d = _clean_sar(s1_d, 1, -17.0)
    vv_f = _clean_sar(s1_f, 0, -11.0)
    vh_f = _clean_sar(s1_f, 1, -17.0)

    # 3x3 canopy NIR texture & 9x9 local contrast (narrow canals & perimeter/canal dikes)
    b8_clean = np.where(inside_aoi, b8_d, 0.0).astype(np.float32)
    m1 = uniform_filter(b8_clean, size=3, mode="nearest")
    m2 = uniform_filter(b8_clean * b8_clean, size=3, mode="nearest")
    tex_b8 = np.sqrt(np.maximum(0.0, m2 - m1 * m1)).astype(np.float32)

    fill_b11 = float(np.median(b11_d[inside_aoi])) if np.any(inside_aoi) else 2200.0
    fill_mndwi = float(np.median(mndwi_d[inside_aoi])) if np.any(inside_aoi) else -0.5
    fill_b4 = float(np.median(b4_d[inside_aoi])) if np.any(inside_aoi) else 700.0
    b11_loc9 = uniform_filter(np.where(inside_aoi, b11_d, fill_b11).astype(np.float32), size=9, mode="nearest")
    mndwi_loc9 = uniform_filter(np.where(inside_aoi, mndwi_d, fill_mndwi).astype(np.float32), size=9, mode="nearest")
    b4_loc9 = uniform_filter(np.where(inside_aoi, b4_d, fill_b4).astype(np.float32), size=9, mode="nearest")

    return {
        "b2_d": b2_d,
        "b3_d": b3_d,
        "b4_d": b4_d,
        "b8_d": b8_d,
        "b11_d": b11_d,
        "ndvi_d": ndvi_d,
        "ndwi_d": ndwi_d,
        "mndwi_d": mndwi_d,
        "ndmi_d": ndmi_d,
        "bsi_d": bsi_d,
        "b8_f": b8_f,
        "b11_f": b11_f,
        "ndvi_f": ndvi_f,
        "mndwi_f": mndwi_f,
        "flood_valid": flood_valid.astype(bool),
        "vv_d": vv_d,
        "vh_d": vh_d,
        "vv_f": vv_f,
        "vh_f": vh_f,
        "tex_b8": tex_b8,
        "b11_loc9": b11_loc9.astype(np.float32),
        "mndwi_loc9": mndwi_loc9.astype(np.float32),
        "b4_loc9": b4_loc9.astype(np.float32),
    }


def load_clean_year_rasters(
    data_dir: Path,
    manifest: Dict[str, Any],
    year: int,
    inside_aoi: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Load physical multi-season Sentinel-2 & Sentinel-1 rasters for a cached year."""
    base_root = data_dir.parent

    def _resolve(rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else (base_root / p)

    y_files = (manifest.get("by_year") or {}).get(str(year), {}).get("files") or {}
    s2_d_p = _resolve(y_files["s2_dry"]["path"])
    s2_t_p = _resolve(y_files["s2_transition"]["path"])
    s2_f_p = _resolve(y_files["s2_flood"]["path"])
    s1_d_p = _resolve(y_files["s1_dry"]["path"])
    s1_f_p = _resolve(y_files["s1_flood"]["path"])

    d_arr, _ = _gap_fill_with_validity(s2_d_p, (s2_t_p,), inside_aoi)
    f_arr, flood_valid = _gap_fill_with_validity(s2_f_p, (s2_t_p, s2_d_p), inside_aoi)
    s1_d = _safe_band_read(s1_d_p)
    s1_f = _safe_band_read(s1_f_p)
    return compute_physical_bands_from_arrays(d_arr, f_arr, s1_d, s1_f, flood_valid, inside_aoi)


def build_physical_feature_stack(raw: Dict[str, np.ndarray]) -> np.ndarray:
    """Build 37 scale-invariant physical spectral/SAR + spatial context channels (37, H, W)."""
    base_channels = [
        np.clip(raw["b2_d"] / 10000.0, 0.0, 1.5),
        np.clip(raw["b3_d"] / 10000.0, 0.0, 1.5),
        np.clip(raw["b4_d"] / 10000.0, 0.0, 1.5),
        np.clip(raw["b8_d"] / 10000.0, 0.0, 1.5),
        np.clip(raw["b11_d"] / 10000.0, 0.0, 1.5),
        raw["ndvi_d"],
        raw["ndwi_d"],
        raw["mndwi_d"],
        raw["ndmi_d"],
        raw["bsi_d"],
        np.clip(raw["b8_f"] / 10000.0, 0.0, 1.5),
        np.clip(raw["b11_f"] / 10000.0, 0.0, 1.5),
        raw["ndvi_f"],
        raw["mndwi_f"],
        raw["ndvi_f"] - raw["ndvi_d"],
        raw["mndwi_f"] - raw["mndwi_d"],
        raw["vv_d"] / 25.0,
        raw["vh_d"] / 25.0,
        raw["vv_f"] / 25.0,
        raw["vh_f"] / 25.0,
        (raw["vh_d"] - raw["vv_d"]) / 15.0,
        raw["tex_b8"] / 1000.0,
        (raw["b11_d"] - raw["b11_loc9"]) / 2000.0,
        raw["mndwi_d"] - raw["mndwi_loc9"],
        (raw["b4_d"] - raw["b4_loc9"]) / 1000.0,
    ]
    ctx_sources = [
        raw["ndvi_d"],
        raw["mndwi_d"],
        raw["bsi_d"],
        raw["vh_d"] / 25.0,
        raw["ndvi_f"],
        raw["mndwi_f"],
    ]
    ctx_5 = [uniform_filter(c.astype(np.float32), size=5, mode="nearest") for c in ctx_sources]
    ctx_11 = [uniform_filter(c.astype(np.float32), size=11, mode="nearest") for c in ctx_sources]
    stack = np.stack(base_channels + ctx_5 + ctx_11, axis=0).astype(np.float32)
    return np.nan_to_num(stack, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def despeckle_4class(
    pred_mask: np.ndarray,
    inside_aoi: np.ndarray,
    protect_mask: Optional[np.ndarray] = None,
    min_blob_px: int = 4,
) -> Tuple[np.ndarray, int]:
    """Remove isolated salt-and-pepper specks (< min_blob_px) in classes 1, 2, 4 while protecting linear canals/dikes."""
    out = pred_mask.copy().astype(np.uint8)
    prot = np.zeros(out.shape, dtype=bool)
    if protect_mask is not None:
        prot |= np.asarray(protect_mask, dtype=bool)
    prot |= (out == 3) & inside_aoi

    maj3 = fast_majority_filter(out, size=3)
    structure = np.ones((3, 3), dtype=np.int8)
    removed = 0
    for cid in (1, 2, 4):
        cls_m = inside_aoi & (out == cid)
        if not np.any(cls_m):
            continue
        lbl, n_cc = cc_label(cls_m, structure=structure)
        if n_cc == 0:
            continue
        sizes = np.bincount(lbl.ravel())
        small_ids = np.where((np.arange(n_cc + 1) > 0) & (sizes < int(min_blob_px)))[0]
        if small_ids.size == 0:
            continue
        small_px = np.isin(lbl, small_ids) & (~prot)
        if np.any(small_px):
            # Prefer non-cid neighbor majority when valid inside AOI
            rep = np.where((maj3 >= 1) & (maj3 <= 4) & (maj3 != cid), maj3, np.uint8(2 if cid != 2 else 1))
            out[small_px] = rep[small_px]
            removed += int(small_px.sum())
    out[~inside_aoi] = 0
    return out, removed


def postprocess_physical_4class(
    pred_mask: np.ndarray,
    p_ens: Optional[np.ndarray],
    raw: Dict[str, np.ndarray],
    inside_aoi: np.ndarray,
    melaleuca_threshold: float = 0.65,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Apply physical 4-class ecological & hydrologic constraints on raw spectral/SAR values."""
    out = pred_mask.copy().astype(np.uint8)

    # Step A: Melaleuca probability threshold & woody SAR guard against tall flooded grass
    vh_d = raw["vh_d"]
    vh_f = raw["vh_f"]
    vv_d = raw["vv_d"]
    ndvi_d = raw["ndvi_d"]
    mndwi_d = raw["mndwi_d"]
    bsi_d = raw["bsi_d"]
    b4_d = raw["b4_d"]
    b8_d = raw["b8_d"]
    b11_d = raw["b11_d"]
    ndvi_f = raw["ndvi_f"]
    mndwi_f = raw["mndwi_f"]
    flood_valid = raw["flood_valid"]
    b11_loc9 = raw["b11_loc9"]
    mndwi_loc9 = raw["mndwi_loc9"]

    if p_ens is not None and p_ens.shape[0] >= 4:
        p_adj = p_ens[:4].copy()
        p_adj[0, p_adj[0] < float(melaleuca_threshold)] = -1.0
        out = (1 + np.argmax(p_adj, axis=0)).astype(np.uint8)
        weak_sar_grass = (out == 1) & (
            ((vh_d < -15.6) & (vh_f < -15.3) & (p_ens[0] < 0.86))
            | ((b8_d > 2700.0) & (vh_d < -14.8))
        )
        out[weak_sar_grass] = 2
    else:
        weak_sar_grass = (out == 1) & (
            ((vh_d < -15.8) & (vh_f < -15.5) & (ndvi_d < 0.58))
            | ((b8_d > 2700.0) & (vh_d < -14.8))
        )
        out[weak_sar_grass] = 2

    # Step B: Physical open water & narrow 10-20m canal recovery vs emergent double-bounce flooded grass (Class 3 vs 2)
    w_open = inside_aoi & (
        ((mndwi_d > 0.0) & (ndvi_d < 0.25))
        | ((mndwi_d > -0.10) & (ndvi_d < 0.20) & (vv_d < -14.2))
        | ((b11_d < 1020.0) & (b8_d < 1300.0) & (ndvi_d < 0.18) & (b11_d > 0.0))
    )
    w_canal = (
        inside_aoi
        & (~w_open)
        & ((b11_d - b11_loc9) < -260.0)
        & ((mndwi_d - mndwi_loc9) > 0.055)
        & (b11_d < 1900.0)
        & (ndvi_d < 0.42)
    )
    emergent_flooded_grass = (
        inside_aoi
        & (out == 3)
        & (~(w_open | w_canal))
        & ((ndvi_d >= 0.18) | (vv_d > -14.0))
        & (mndwi_d < 0.0)
    )
    out[emergent_flooded_grass] = 2
    water_recovered = int(((w_open | w_canal) & (out != 3)).sum())
    out[w_open | w_canal] = 3

    # Step C: Separate Class 4 (Bare/Dike) from seasonal dry sedge/mud inside interior lungs
    out, dike_to_water = refine_water_vs_dike(
        out, mndwi_d, vv_d, bsi_d, mndwi_thr=-0.08, vv_thr=-15.8, bsi_thr=0.06
    )

    aoi_edge = inside_aoi & (~(minimum_filter(inside_aoi.astype(np.uint8), size=7) > 0))
    near_water_or_edge = aoi_edge | (maximum_filter((out == 3).astype(np.uint8), size=7) > 0)

    interior_c4 = inside_aoi & (out == 4) & (~near_water_or_edge)
    truly_bare_yearround = (
        (ndvi_d < 0.20)
        & ((~flood_valid) | ((ndvi_f < 0.24) & (mndwi_f < -0.08)))
        & (bsi_d > 0.10)
        & (b4_d > 1050.0)
    )
    reclass_interior = interior_c4 & (~truly_bare_yearround)
    to_water = reclass_interior & ((mndwi_d > -0.06) | ((vv_d < -16.0) & (b11_d < 1400.0)))
    to_grass = reclass_interior & (~to_water)
    out[to_water] = 3
    out[to_grass] = 2

    # Step D: Despeckle tiny salt-and-pepper noise (< 4 px) while preserving linear canals & dikes
    protect = (out == 3) | ((out == 4) & near_water_or_edge)
    out, despeckled = despeckle_4class(out, inside_aoi, protect_mask=protect, min_blob_px=4)
    out[~inside_aoi] = 0

    return out, {
        "weak_sar_grass_demoted": int(weak_sar_grass.sum()),
        "water_recovered": water_recovered,
        "dike_to_water": int(dike_to_water) + int(to_water.sum()),
        "interior_purple_to_grass": int(to_grass.sum()),
        "despeckled": despeckled,
    }
