"""Auto-GEE 3-season tiled GeoTIFF downloader (S2 + S1 Refined Lee + Embedding + ESA WorldCover) with hash cache."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

import geopandas as gpd
import numpy as np
import rasterio
from PIL import Image, ImageDraw
from shapely.geometry import shape

from worker.gee_pipeline import (
    TARGET_CRS,
    download_composite_array,
    get_sentinel1_composite,
    get_sentinel2_composite,
    get_three_season_windows,
    init_gee,
    rasterize_aoi_mask,
    refined_lee_speckle_filter,
    aoi_utm_grid,
)

S2_FULL_BANDS = ["B2", "B3", "B4", "B8", "B11", "NDVI", "NDWI", "MNDWI", "NDMI"]
S2_RAW_REFLECTANCE_BANDS = ["B2", "B3", "B4", "B8", "B11"]


def fit_pif_linear_normalization(
    src_arr: np.ndarray,
    ref_arr: np.ndarray,
    pif_mask: np.ndarray,
    nodata: float = -9999.0,
) -> Dict[int, Tuple[float, float]]:
    """Fit per-band linear radiometric normalization (ref = a * src + b) on Pseudo-Invariant Features."""
    coeffs: Dict[int, Tuple[float, float]] = {}
    for b_idx in range(min(5, src_arr.shape[0], ref_arr.shape[0])):
        s = src_arr[b_idx]
        r = ref_arr[b_idx]
        valid = (
            pif_mask
            & np.isfinite(s)
            & np.isfinite(r)
            & (s != nodata)
            & (r != nodata)
            & (s > 0.0)
            & (r > 0.0)
        )
        if int(valid.sum()) < 20:
            coeffs[b_idx] = (1.0, 0.0)
            continue
        sv = s[valid].astype(np.float64)
        rv = r[valid].astype(np.float64)
        var_s = float(np.var(sv))
        if var_s < 1e-8:
            coeffs[b_idx] = (1.0, float(np.mean(rv) - np.mean(sv)))
        else:
            slope = float(np.cov(sv, rv, ddof=0)[0, 1] / var_s)
            slope = float(np.clip(slope, 0.4, 2.5))
            intercept = float(np.mean(rv) - slope * np.mean(sv))
            coeffs[b_idx] = (slope, intercept)
    return coeffs


def apply_pif_normalization(
    src_arr: np.ndarray,
    coeffs: Dict[int, Tuple[float, float]],
    nodata: float = -9999.0,
) -> np.ndarray:
    """Apply PIF linear normalization to reflectance bands [B2,B3,B4,B8,B11] and recompute indices."""
    out = src_arr.copy().astype(np.float32)
    for b_idx, (slope, intercept) in coeffs.items():
        if b_idx >= out.shape[0]:
            continue
        band = out[b_idx]
        valid = np.isfinite(band) & (band != nodata)
        out[b_idx] = np.where(valid, np.clip(slope * band + intercept, 0.0, 15000.0), nodata)

    if out.shape[0] >= 9:
        b3, b4, b8, b11 = out[1], out[2], out[3], out[4]
        valid_all = (
            (b3 != nodata) & (b4 != nodata) & (b8 != nodata) & (b11 != nodata)
            & np.isfinite(b3) & np.isfinite(b4) & np.isfinite(b8) & np.isfinite(b11)
        )
        eps = 1e-6
        out[5] = np.where(valid_all, (b8 - b4) / (b8 + b4 + eps), nodata)
        out[6] = np.where(valid_all, (b3 - b8) / (b3 + b8 + eps), nodata)
        out[7] = np.where(valid_all, (b3 - b11) / (b3 + b11 + eps), nodata)
        out[8] = np.where(valid_all, (b8 - b11) / (b8 + b11 + eps), nodata)
    return out


def compute_robust_zscore_and_relative_channels(
    s2_by_season: Dict[str, np.ndarray],
    s1_by_season: Dict[str, np.ndarray],
    train_mask: np.ndarray,
    nodata: float = -9999.0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Fit Robust Z-score (median/IQR) strictly on train_mask per (year, season) and add intra-year relative NDVI/VH."""
    ndvi_stack = np.stack([s2_by_season[s][5] for s in s2_by_season], axis=0)
    vh_stack = np.stack([s1_by_season[s][1] for s in s1_by_season], axis=0)
    ndvi_valid = np.where((ndvi_stack != nodata) & np.isfinite(ndvi_stack), ndvi_stack, np.nan)
    vh_valid = np.where((vh_stack != nodata) & np.isfinite(vh_stack), vh_stack, np.nan)
    ndvi_med_yr = np.nanmedian(ndvi_valid, axis=0)
    vh_med_yr = np.nanmedian(vh_valid, axis=0)

    normalized: Dict[str, np.ndarray] = {}
    stats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for s in s2_by_season:
        s2_s = s2_by_season[s]
        s1_s = s1_by_season[s]
        rel_ndvi = np.where(
            (s2_s[5] != nodata) & np.isfinite(s2_s[5]) & np.isfinite(ndvi_med_yr),
            s2_s[5] - ndvi_med_yr,
            0.0,
        ).astype(np.float32)
        rel_vh = np.where(
            (s1_s[1] != nodata) & np.isfinite(s1_s[1]) & np.isfinite(vh_med_yr),
            s1_s[1] - vh_med_yr,
            0.0,
        ).astype(np.float32)
        feat = np.concatenate([s2_s, s1_s, rel_ndvi[None, ...], rel_vh[None, ...]], axis=0).astype(np.float32)
        c_cnt = feat.shape[0]
        med = np.zeros(c_cnt, dtype=np.float32)
        iqr = np.ones(c_cnt, dtype=np.float32)
        for ch in range(c_cnt):
            vals = feat[ch][train_mask]
            vals = vals[np.isfinite(vals) & (vals != nodata)]
            if vals.size >= 16:
                q25, q50, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
                med[ch] = float(q50)
                iqr[ch] = float(max(1e-4, q75 - q25))
            feat[ch] = np.where(np.isfinite(feat[ch]) & (feat[ch] != nodata), (feat[ch] - med[ch]) / iqr[ch], 0.0)
        normalized[s] = np.clip(feat, -8.0, 8.0)
        stats[s] = (med, iqr)
    return normalized, stats


def _compute_pull_hash(aoi_text: str, year: int) -> str:
    return hashlib.sha256(f"{aoi_text}:{year}:s2_s1_emb_wc_geotiff_v2".encode("utf-8")).hexdigest()[:16]


def _write_multiband_tif(
    out_path: Path,
    arr: np.ndarray,
    transform,
    band_names: List[str],
    nodata: float = -9999.0,
) -> Dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=arr.shape[1],
        width=arr.shape[2],
        count=arr.shape[0],
        dtype="float32",
        crs=TARGET_CRS,
        transform=transform,
        nodata=nodata,
        compress="deflate",
        tiled=True,
        blockxsize=256,
        blockysize=256,
    ) as dst:
        dst.write(arr.astype(np.float32, copy=False))
        dst.descriptions = tuple(band_names)
    size_mb = round(out_path.stat().st_size / (1024.0 * 1024.0), 2)
    return {"path": str(out_path), "shape": list(arr.shape), "size_mb": size_mb}


def render_aoi_preview_png(
    s2_dry_tif: Path,
    aoi_geojson_text: str,
    out_png: Path = Path("data/outputs/aoi_preview.png"),
) -> str:
    """Render B8-B4-B3 false-color PNG from real Sentinel-2 GeoTIFF with Tram Chim AOI polygon border."""
    with rasterio.open(s2_dry_tif) as src:
        # B8=4, B4=3, B3=2 (1-based)
        rgb = np.stack([src.read(4), src.read(3), src.read(2)], axis=-1).astype(np.float32)
        transform = src.transform
        nodata = src.nodata

    img_u8 = np.zeros_like(rgb, dtype=np.uint8)
    for ch in range(3):
        band = rgb[..., ch]
        valid = np.isfinite(band) & (band != nodata) & (band > 0)
        if np.any(valid):
            lo, hi = np.percentile(band[valid], [2, 98])
            scaled = np.clip((band - lo) / max(1e-6, hi - lo), 0.0, 1.0) * 255.0
            img_u8[..., ch] = np.where(valid, scaled, 18).astype(np.uint8)

    pil_img = Image.fromarray(img_u8, mode="RGB")
    draw = ImageDraw.Draw(pil_img)

    aoi_obj = json.loads(aoi_geojson_text)
    geom_wgs = shape(
        aoi_obj["features"][0]["geometry"] if aoi_obj.get("type") == "FeatureCollection" else aoi_obj["geometry"]
    )
    geom_utm = gpd.GeoSeries([geom_wgs], crs="EPSG:4326").to_crs(TARGET_CRS).iloc[0]
    polys = list(geom_utm.geoms) if geom_utm.geom_type == "MultiPolygon" else [geom_utm]
    inv_tr = ~transform
    for poly in polys:
        pts = [inv_tr * (x, y) for x, y in poly.exterior.coords]
        draw.line(pts, fill=(0, 255, 255), width=4)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    pil_img.save(out_png, format="PNG")
    return str(out_png)


def get_l1c_cloudscore_composite(geom_geojson_str: str, start_d: str, end_d: str):
    """Build cloud-masked Sentinel-2 L1C (S2_HARMONIZED + Cloud Score+) composite for 2016-2018 fallback."""
    import ee

    geometry = ee.Geometry(json.loads(geom_geojson_str))
    s2_l1c = ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(geometry).filterDate(start_d, end_d)
    cs_plus = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").filterBounds(geometry).filterDate(start_d, end_d)
    cs_count = int(cs_plus.size().getInfo() or 0)

    def _mask_qa60(img):
        qa = img.select("QA60")
        mask = qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0))
        return img.updateMask(mask)

    if cs_count > 0:
        linked = s2_l1c.linkCollection(cs_plus, ["cs_cdf"]).map(
            lambda img: img.updateMask(img.select("cs_cdf").gte(0.60))
        )
        med = linked.select(S2_RAW_REFLECTANCE_BANDS).median().clip(geometry)
    else:
        med = s2_l1c.map(_mask_qa60).select(S2_RAW_REFLECTANCE_BANDS).median().clip(geometry)

    ndvi = med.normalizedDifference(["B8", "B4"]).rename("NDVI")
    ndwi = med.normalizedDifference(["B3", "B8"]).rename("NDWI")
    mndwi = med.normalizedDifference(["B3", "B11"]).rename("MNDWI")
    ndmi = med.normalizedDifference(["B8", "B11"]).rename("NDMI")
    return med.addBands([ndvi, ndwi, mndwi, ndmi]).select(S2_FULL_BANDS)


def pull_three_season_gee(
    aoi_path: str = "data/tram_chim_aoi.geojson",
    key_path: str = "secrets/gee-key.json",
    year: int = 2025,
    cache_dir: str = "data/raw/cache",
    pif_reference_by_season: Dict[str, str] | None = None,
) -> Dict[str, Any]:
    """Pull real 3-season tiled GeoTIFFs (S2 L2A or L1C+PIF + S1 Refined Lee + Embedding + WorldCover)."""
    key_p = Path(key_path)
    if not key_p.is_file():
        raise FileNotFoundError(
            f"Chưa tìm thấy khóa GEE Service Account tại '{key_path}'. "
            "Hãy đặt file JSON key của Google Earth Engine vào secrets/gee-key.json rồi chạy lại."
        )

    aoi_p = Path(aoi_path)
    if not aoi_p.is_file():
        raise FileNotFoundError(f"Chưa có file ranh giới AOI: {aoi_path}")

    aoi_text = aoi_p.read_text(encoding="utf-8")
    aoi_obj = json.loads(aoi_text)
    geom_dict = aoi_obj["features"][0]["geometry"] if aoi_obj.get("type") == "FeatureCollection" else aoi_obj["geometry"]
    geom_geojson_str = json.dumps(geom_dict)

    pull_hash = _compute_pull_hash(aoi_text, year)
    cache_root = Path(cache_dir) / pull_hash
    manifest_p = cache_root / "gee_manifest.json"
    if manifest_p.is_file():
        cached = json.loads(manifest_p.read_text(encoding="utf-8"))
        if all(Path(info["path"]).is_file() for info in cached.get("files", {}).values()):
            cached["cache_hit"] = True
            return cached

    os.environ["GEE_PRIVATE_KEY_PATH"] = str(key_p.resolve())
    init_gee()
    import ee

    ee_geom = ee.Geometry(geom_dict)
    minx, maxy, width, height, transform = aoi_utm_grid(geom_geojson_str)
    aoi_mask = rasterize_aoi_mask(geom_geojson_str, width, height, transform)
    inside_px = int(aoi_mask.sum())
    windows = get_three_season_windows(year)

    cache_root.mkdir(parents=True, exist_ok=True)
    gee_image_ids: Dict[str, list] = {}
    files_meta: Dict[str, Any] = {}
    nodata_val = -9999.0

    for season_name, (start_d, end_d) in windows.items():
        # 1. Sentinel-2 L2A + 4 spectral indices (auto-fallback to L1C + Cloud Score+ + PIF if < 5 L2A scenes)
        s2_col = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(ee_geom)
            .filterDate(start_d, end_d)
        )
        l2a_ids = s2_col.aggregate_array("system:index").getInfo() or []
        used_l1c_pif = False
        if len(l2a_ids) >= 5:
            gee_image_ids[f"s2_{season_name}"] = l2a_ids
            s2_img = get_sentinel2_composite(geom_geojson_str, start_d, end_d).clip(ee_geom)
            ndwi = s2_img.normalizedDifference(["B3", "B8"]).rename("NDWI")
            ndmi = s2_img.normalizedDifference(["B8", "B11"]).rename("NDMI")
            s2_full = s2_img.addBands([ndwi, ndmi], overwrite=True)
        else:
            used_l1c_pif = True
            l1c_col = (
                ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
                .filterBounds(ee_geom)
                .filterDate(start_d, end_d)
            )
            gee_image_ids[f"s2_{season_name}"] = l1c_col.aggregate_array("system:index").getInfo() or []
            s2_full = get_l1c_cloudscore_composite(geom_geojson_str, start_d, end_d)

        s2_arr = download_composite_array(
            s2_full, minx, maxy, width, height, bands=S2_FULL_BANDS, tile=512, nodata_fill=nodata_val
        )
        s2_arr[:, ~aoi_mask] = nodata_val

        # Apply PIF linear radiometric normalization when falling back to L1C (2016-2018)
        if used_l1c_pif and pif_reference_by_season and season_name in pif_reference_by_season:
            ref_path = Path(pif_reference_by_season[season_name])
            if ref_path.is_file():
                with rasterio.open(ref_path) as ref_src:
                    ref_arr = ref_src.read().astype(np.float32)
                # PIF mask: deep water or stable dense vegetation inside AOI
                pif_mask = aoi_mask & (
                    ((ref_arr[7] > 0.25) & (ref_arr[7] != nodata_val))
                    | ((ref_arr[5] > 0.58) & (ref_arr[5] != nodata_val))
                )
                coeffs = fit_pif_linear_normalization(s2_arr, ref_arr, pif_mask, nodata=nodata_val)
                s2_arr = apply_pif_normalization(s2_arr, coeffs, nodata=nodata_val)
                s2_arr[:, ~aoi_mask] = nodata_val

        valid_inside = float(((s2_arr[0] != nodata_val) & np.isfinite(s2_arr[0]) & aoi_mask).sum() / max(1, inside_px) * 100.0)
        f_info = _write_multiband_tif(cache_root / f"s2_{season_name}.tif", s2_arr, transform, S2_FULL_BANDS, nodata=nodata_val)
        f_info["valid_pct_inside_aoi"] = round(valid_inside, 2)
        f_info["source_level"] = "L1C_CloudScorePlus_PIF" if used_l1c_pif else "L2A_SR"
        files_meta[f"s2_{season_name}"] = f_info

        # 2. Sentinel-1 GRD (IW DESCENDING) -> auto-widen ±15d (±30d if <2) when <3 scenes -> linear Refined Lee -> dB + (VH - VV)
        from datetime import date as _dt, timedelta as _td

        s1_start, s1_end = start_d, end_d
        s1_widened = False
        for pad_days in (0, 15, 30):
            s1_s_cand = (_dt.fromisoformat(start_d) - _td(days=pad_days)).isoformat()
            s1_e_cand = (_dt.fromisoformat(end_d) + _td(days=pad_days)).isoformat()
            s1_col = (
                ee.ImageCollection("COPERNICUS/S1_GRD")
                .filterBounds(ee_geom)
                .filterDate(s1_s_cand, s1_e_cand)
                .filter(ee.Filter.eq("instrumentMode", "IW"))
                .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
            )
            s1_ids = s1_col.aggregate_array("system:index").getInfo() or []
            s1_start, s1_end = s1_s_cand, s1_e_cand
            s1_widened = pad_days > 0
            if len(s1_ids) >= 3:
                break
        gee_image_ids[f"s1_{season_name}"] = s1_ids
        s1_img = get_sentinel1_composite(geom_geojson_str, s1_start, s1_end, orbit_pass="DESCENDING").clip(ee_geom)
        s1_db = download_composite_array(
            s1_img, minx, maxy, width, height, bands=["VV", "VH"], tile=512, nodata_fill=nodata_val
        )
        s1_out = np.full((3, height, width), nodata_val, dtype=np.float32)
        for b_idx in range(2):
            valid_b = (s1_db[b_idx] != nodata_val) & np.isfinite(s1_db[b_idx]) & aoi_mask
            if np.any(valid_b):
                lin = np.where(valid_b, np.power(10.0, np.clip(s1_db[b_idx], -40.0, 10.0) / 10.0), 1e-4)
                filt_lin = refined_lee_speckle_filter(lin, window_size=5)
                filt_db = 10.0 * np.log10(np.maximum(filt_lin, 1e-6))
                s1_out[b_idx] = np.where(valid_b, filt_db, nodata_val)
        valid_both = (s1_out[0] != nodata_val) & (s1_out[1] != nodata_val) & aoi_mask
        s1_out[2] = np.where(valid_both, s1_out[1] - s1_out[0], nodata_val)
        f_s1 = _write_multiband_tif(cache_root / f"s1_{season_name}.tif", s1_out, transform, ["VV", "VH", "VH_VV"], nodata=nodata_val)
        f_s1["valid_pct_inside_aoi"] = round(float(valid_both.sum() / max(1, inside_px) * 100.0), 2)
        f_s1["s1_effective_window"] = [s1_start, s1_end]
        f_s1["s1_widened_window"] = s1_widened
        files_meta[f"s1_{season_name}"] = f_s1

    # 3. Satellite Embedding V1 Annual (available 2017-2025; gracefully skip if 0 scenes for 2016/2026)
    emb_col = (
        ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
        .filterBounds(ee_geom)
        .filterDate(f"{year}-01-01", f"{year}-12-31")
    )
    emb_ids = emb_col.aggregate_array("system:index").getInfo() or []
    gee_image_ids["embedding_annual"] = emb_ids
    emb_bands = [f"A{i:02d}" for i in range(16)]
    if emb_ids:
        emb_img = emb_col.mosaic().select(emb_bands).clip(ee_geom)
        emb_arr = download_composite_array(emb_img, minx, maxy, width, height, bands=emb_bands, tile=512, nodata_fill=nodata_val)
        emb_arr[:, ~aoi_mask] = nodata_val
    else:
        emb_arr = np.full((16, height, width), nodata_val, dtype=np.float32)
    files_meta["embedding_annual"] = _write_multiband_tif(
        cache_root / f"embedding_{year}.tif", emb_arr, transform, emb_bands, nodata=nodata_val
    )

    # 4. ESA WorldCover v200 (for real proxy_class on verify_points_200)
    wc_img = ee.ImageCollection("ESA/WorldCover/v200").first().select(["Map"]).clip(ee_geom)
    wc_arr = download_composite_array(wc_img, minx, maxy, width, height, bands=["Map"], tile=512, nodata_fill=0.0)
    wc_arr[:, ~aoi_mask] = 0.0
    files_meta["esa_worldcover"] = _write_multiband_tif(
        cache_root / "esa_worldcover.tif", wc_arr, transform, ["Map"], nodata=0.0
    )

    # Copy dry composite to canonical data/raw/tramchim_2025_dry.tif & render AOI preview PNG
    canonical_dry = Path("data/raw/tramchim_2025_dry.tif")
    canonical_dry.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cache_root / "s2_dry.tif", canonical_dry)
    preview_png = render_aoi_preview_png(canonical_dry, aoi_text, Path("data/outputs/aoi_preview.png"))

    result = {
        "cache_hit": False,
        "pull_hash": pull_hash,
        "year": year,
        "crs": TARGET_CRS,
        "scale_m": 10,
        "grid_shape": [height, width],
        "inside_aoi_pixels": inside_px,
        "windows": windows,
        "gee_image_ids": gee_image_ids,
        "files": files_meta,
        "aoi_preview_png": preview_png,
    }
    manifest_p.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def pull_multiyear_gee(
    years: Tuple[int, ...] = tuple(range(2016, 2027)),
    aoi_path: str = "data/tram_chim_aoi.geojson",
    key_path: str = "secrets/gee-key.json",
    cache_dir: str = "data/raw/cache",
) -> Dict[str, Any]:
    """Pull 3-season real GeoTIFFs for 11 years (2016-2026 = 33 slices), reusing per-year hash cache."""
    by_year: Dict[str, Any] = {}
    # Pull 2019+ L2A years first so 2025/2019 can serve as PIF reference for 2016-2018 L1C fallback
    ordered_years = sorted(years, key=lambda y: (0 if y >= 2019 else 1, -y))
    pif_ref: Dict[str, str] = {}
    for yr in ordered_years:
        res = pull_three_season_gee(
            aoi_path=aoi_path,
            key_path=key_path,
            year=int(yr),
            cache_dir=cache_dir,
            pif_reference_by_season=pif_ref or None,
        )
        by_year[str(yr)] = res
        if int(yr) == 2025 or (int(yr) >= 2019 and not pif_ref):
            for s_name in ("dry", "transition", "flood"):
                f_entry = res.get("files", {}).get(f"s2_{s_name}", {})
                if f_entry.get("path"):
                    pif_ref[s_name] = f_entry["path"]

    by_year_sorted = {str(y): by_year[str(y)] for y in sorted(years)}
    summary = {"years": [int(y) for y in sorted(years)], "by_year": by_year_sorted}
    out_p = Path(cache_dir) / "multiyear_manifest.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def pull_chirps_precipitation(
    years: Tuple[int, ...] = tuple(range(2016, 2027)),
    aoi_path: str = "data/tram_chim_aoi.geojson",
    key_path: str = "secrets/gee-key.json",
    cache_dir: str = "data/raw/cache",
) -> Dict[str, Any]:
    """Pull CHIRPS daily precipitation (UCSB-CHG/CHIRPS/DAILY) aggregated by year and season (mm) for Tram Chim."""
    cache_name = f"chirps_{min(years)}_{max(years)}.json" if years else "chirps_2016_2026.json"
    cache_p = Path(cache_dir) / cache_name
    if cache_p.is_file():
        return json.loads(cache_p.read_text(encoding="utf-8"))

    key_p = Path(key_path)
    if not key_p.is_file():
        raise FileNotFoundError(f"Missing GEE key at {key_path}")
    os.environ["GEE_PRIVATE_KEY_PATH"] = str(key_p.resolve())
    init_gee()
    import ee

    aoi_obj = json.loads(Path(aoi_path).read_text(encoding="utf-8"))
    geom_dict = aoi_obj["features"][0]["geometry"] if aoi_obj.get("type") == "FeatureCollection" else aoi_obj["geometry"]
    ee_geom = ee.Geometry(geom_dict)

    records = []
    for yr in years:
        windows = get_three_season_windows(yr)
        row: Dict[str, Any] = {"year": int(yr)}
        ann_img = (
            ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
            .filterBounds(ee_geom)
            .filterDate(f"{yr}-01-01", f"{yr}-12-31")
            .select("precipitation")
            .sum()
        )
        ann_val = ann_img.reduceRegion(reducer=ee.Reducer.mean(), geometry=ee_geom, scale=5000).get("precipitation").getInfo()
        row["annual_mm"] = round(float(ann_val or 0.0), 1)
        for s_name, (sd, ed) in windows.items():
            s_img = (
                ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
                .filterBounds(ee_geom)
                .filterDate(sd, ed)
                .select("precipitation")
                .sum()
            )
            s_val = s_img.reduceRegion(reducer=ee.Reducer.mean(), geometry=ee_geom, scale=5000).get("precipitation").getInfo()
            row[f"{s_name}_mm"] = round(float(s_val or 0.0), 1)
        records.append(row)

    out = {"dataset": "UCSB-CHG/CHIRPS/DAILY", "years": list(years), "records": records}
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
