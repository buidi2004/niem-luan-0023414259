"""Seasonal / yearly Sentinel imagery composites of Tram Chim for crisp A/B comparison.

Output is a pair of EPSG:4326 RGBA PNGs (true-color and false-color) upsampled 1.5x with
Lanczos resampling + subtle unsharp masking, plus a bounds/meta JSON.
A calibrated fixed radiometric stretch (with DOS1 haze removal for 2016-2018 L1C TOA) keeps
vegetation, water, and bare soil comparable across 2016-2026 and across dry/flood seasons.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, Tuple

import ee
import numpy as np
from PIL import Image, ImageFilter
from rasterio.transform import Affine, array_bounds
from rasterio.warp import Resampling, calculate_default_transform, reproject

from worker.gee_pipeline import (
    TARGET_CRS,
    aoi_utm_grid,
    download_composite_array,
    get_sentinel1_composite,
    init_gee,
    mask_s2_clouds_scl,
    retry_with_backoff,
)

TRAM_CHIM_AOI = {
    "type": "Polygon",
    "coordinates": [
        [[105.48, 10.66], [105.62, 10.66], [105.62, 10.76], [105.48, 10.76], [105.48, 10.66]]
    ],
}
S2_FIRST_DAY = date(2015, 6, 23)
MIN_VALID_RATIO = 0.25
S2_BANDS = ["B2", "B3", "B4", "B8"]
RENDER_VER = 2
SUPERSAMPLE = 1.5

# Empirically calibrated for Tram Chim reflectance (x10000): p5..p95 sits in ~250..1950 for visible bands.
RGB_RANGE = (150.0, 2150.0)
FALSE_RANGE = ((350.0, 4800.0), (200.0, 2100.0), (300.0, 1950.0))
GAMMA_RGB = 0.65
GAMMA_FALSE = 0.66

# Dark-object L2A anchor baselines & caps for Rayleigh TOA haze subtraction on L1C (2016-2018).
DOS1_TARGETS = (175.0, 340.0, 260.0, 500.0)
DOS1_CAPS = (950.0, 650.0, 450.0, 280.0)


def imagery_key(start_date: str, end_date: str, sensor_mode: str = "auto") -> str:
    mode = (sensor_mode or "auto").lower()
    base = f"{start_date}_{end_date}"
    return base if mode == "auto" else f"{base}_{mode}"


def _mask_l1c_qa60(image: ee.Image) -> ee.Image:
    qa = image.select("QA60")
    clear = qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0))
    return image.updateMask(clear)


def _select_collection_subset(
    col: ee.ImageCollection,
    count: int,
    cloud_thresh: float = 70.0,
) -> Tuple[ee.ImageCollection, int]:
    if count >= 6:
        sharp = col.filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40.0))
        sharp_n = int(retry_with_backoff(lambda: sharp.size().getInfo()))
        if sharp_n >= 4:
            return sharp, sharp_n
    clear = col.filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_thresh))
    clear_n = int(retry_with_backoff(lambda: clear.size().getInfo()))
    return (clear, clear_n) if clear_n >= 2 or (clear_n == 1 and count == 1) else (col, count)


def _apply_dos1_l1c(data: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Subtract atmospheric path radiance (Rayleigh scattering) on 2016-2018 L1C TOA scenes."""
    if not np.any(valid):
        return data
    calibrated = data.astype(np.float32, copy=True)
    for idx, (target, cap) in enumerate(zip(DOS1_TARGETS, DOS1_CAPS)):
        band_vals = calibrated[idx][valid]
        p1 = float(np.percentile(band_vals, 1))
        shift = float(np.clip(p1 - target, 0.0, cap))
        if shift > 0.0:
            calibrated[idx] = np.where(valid, np.maximum(0.0, calibrated[idx] - shift), 0.0)
    return calibrated


def _stretch_f32(band: np.ndarray, valid: np.ndarray, lo: float, hi: float, gamma: float) -> np.ndarray:
    scaled = np.clip((band - lo) / max(1e-6, hi - lo), 0.0, 1.0) ** gamma
    out = (scaled * 255.0).astype(np.float32)
    return np.where(valid, out, np.nan)


def _render_s2(data: np.ndarray, apply_dos1: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = np.isfinite(data[0]) & np.isfinite(data[1]) & np.isfinite(data[2]) & ((data[0] + data[1] + data[2]) > 0)
    work = _apply_dos1_l1c(data, valid) if apply_dos1 else data
    b2, b3, b4, b8 = work
    rgb = np.stack(
        [
            _stretch_f32(b4, valid, *RGB_RANGE, GAMMA_RGB),
            _stretch_f32(b3, valid, *RGB_RANGE, GAMMA_RGB),
            _stretch_f32(b2, valid, *RGB_RANGE, GAMMA_RGB),
        ],
        axis=-1,
    )
    false = np.stack(
        [
            _stretch_f32(b8, valid, *FALSE_RANGE[0], GAMMA_FALSE),
            _stretch_f32(b4, valid, *FALSE_RANGE[1], GAMMA_FALSE),
            _stretch_f32(b3, valid, *FALSE_RANGE[2], GAMMA_FALSE),
        ],
        axis=-1,
    )
    return rgb, false, valid


def _render_s1(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    vv, vh = data
    valid = np.isfinite(vv) & np.isfinite(vh) & (vv > -9000) & (vh > -9000)
    vv_c = np.where(valid, vv, -30.0)
    vh_c = np.where(valid, vh, -30.0)

    def lin_f32(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
        scaled = np.clip((x - lo) / max(1e-6, hi - lo), 0.0, 1.0) * 255.0
        return np.where(valid, scaled.astype(np.float32), np.nan)

    rgb = np.stack(
        [
            lin_f32(vv_c, -19.0, -1.0),
            lin_f32(vh_c, -26.0, -7.0),
            lin_f32(vv_c - vh_c, 2.0, 13.0),
        ],
        axis=-1,
    )
    return rgb, rgb.copy(), valid


def _to_wgs84_png(
    rgb_f32: np.ndarray,
    valid: np.ndarray,
    src_transform: Affine,
    out_png: Path,
    upsample: float = SUPERSAMPLE,
) -> Tuple[float, ...]:
    """Warp UTM float32 RGB to supersampled EPSG:4326 via Lanczos, sharpen cleanly, save PNG."""
    h, w = valid.shape
    base_transform, base_w, base_h = calculate_default_transform(
        TARGET_CRS, "EPSG:4326", w, h, *array_bounds(h, w, src_transform)
    )
    scale = max(1.0, float(upsample))
    dst_w = max(1, int(round(base_w * scale)))
    dst_h = max(1, int(round(base_h * scale)))
    dst_transform = Affine(
        base_transform.a * (base_w / dst_w),
        base_transform.b,
        base_transform.c,
        base_transform.d,
        base_transform.e * (base_h / dst_h),
        base_transform.f,
    )

    valid_dst = np.zeros((dst_h, dst_w), dtype=np.uint8)
    reproject(
        source=valid.astype(np.uint8),
        destination=valid_dst,
        src_transform=src_transform,
        src_crs=TARGET_CRS,
        dst_transform=dst_transform,
        dst_crs="EPSG:4326",
        resampling=Resampling.nearest,
    )

    rgba = np.zeros((dst_h, dst_w, 4), dtype=np.uint8)
    for ch in range(3):
        src_band = np.ascontiguousarray(rgb_f32[..., ch].astype(np.float32))
        dst_band = np.zeros((dst_h, dst_w), dtype=np.float32)
        reproject(
            source=src_band,
            destination=dst_band,
            src_transform=src_transform,
            src_crs=TARGET_CRS,
            dst_transform=dst_transform,
            dst_crs="EPSG:4326",
            src_nodata=np.nan,
            dst_nodata=0.0,
            resampling=Resampling.lanczos,
        )
        dst_band = np.where(np.isfinite(dst_band), dst_band, 0.0)
        rgba[..., ch] = np.clip(np.rint(dst_band), 0, 255).astype(np.uint8)

    rgba[..., 3] = np.where(valid_dst > 0, 255, 0).astype(np.uint8)

    rgb_img = Image.fromarray(rgba[..., :3], mode="RGB").filter(
        ImageFilter.UnsharpMask(radius=1.1, percent=75, threshold=2)
    )
    rgba[..., :3] = np.asarray(rgb_img)
    rgba[..., :3][valid_dst == 0] = 0
    Image.fromarray(rgba, mode="RGBA").save(out_png, format="PNG", optimize=True)
    west, south, east, north = array_bounds(dst_h, dst_w, dst_transform)
    return tuple(round(float(v), 6) for v in (west, south, east, north))


def _fetch_s2_pair(
    geometry: ee.Geometry,
    start_date: str,
    end_excl: str,
    minx: float,
    maxy: float,
    width: int,
    height: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, str]:
    """Try Sentinel-2 L2A when multi-scene coverage is solid; otherwise use L1C + DOS1."""
    sr = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(geometry).filterDate(start_date, end_excl)
    sr_n = int(retry_with_backoff(lambda: sr.size().getInfo()))
    l1c_col = None
    l1c_n = None
    if 0 < sr_n < 4:
        l1c_col = ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(geometry).filterDate(start_date, end_excl)
        l1c_n = int(retry_with_backoff(lambda: l1c_col.size().getInfo()))

    sr_candidate = None
    if sr_n >= 1 and (l1c_n is None or l1c_n < max(3, sr_n * 2)):
        use_sr, n_sr = _select_collection_subset(sr, sr_n)
        comp_sr = use_sr.map(mask_s2_clouds_scl).median().select(S2_BANDS)
        data_sr = download_composite_array(comp_sr, minx, maxy, width, height, bands=S2_BANDS, tile=800)
        rgb, false, valid = _render_s2(data_sr, apply_dos1=False)
        valid_ratio = float(valid.mean())
        if valid_ratio >= 0.85 or (sr_n >= 4 and valid_ratio >= MIN_VALID_RATIO):
            return rgb, false, valid, n_sr, "Sentinel-2 L2A"
        if valid_ratio >= MIN_VALID_RATIO:
            sr_candidate = (rgb, false, valid, n_sr, "Sentinel-2 L2A")

    if l1c_col is None:
        l1c_col = ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(geometry).filterDate(start_date, end_excl)
        l1c_n = int(retry_with_backoff(lambda: l1c_col.size().getInfo()))
    if l1c_n == 0:
        if sr_candidate is not None:
            return sr_candidate
        raise ValueError("Không có cảnh Sentinel-2 nào trong khoảng thời gian này.")
    use_l1c, n_l1c = _select_collection_subset(l1c_col, l1c_n)
    comp_l1c = use_l1c.map(_mask_l1c_qa60).median().select(S2_BANDS)
    data_l1c = download_composite_array(comp_l1c, minx, maxy, width, height, bands=S2_BANDS, tile=800)
    rgb, false, valid = _render_s2(data_l1c, apply_dos1=True)
    if float(valid.mean()) < MIN_VALID_RATIO:
        if sr_candidate is not None:
            return sr_candidate
        raise ValueError("Ảnh quang học bị mây che gần hết.")
    if sr_candidate is not None and float(valid.mean()) <= float(sr_candidate[2].mean()) and n_l1c <= sr_candidate[3]:
        return sr_candidate
    return rgb, false, valid, n_l1c, "Sentinel-2 L1C"


def _fetch_s1_pair(
    aoi_str: str,
    geometry: ee.Geometry,
    start_date: str,
    end_excl: str,
    minx: float,
    maxy: float,
    width: int,
    height: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, str]:
    last_err = None
    for orbit in ("DESCENDING", "ASCENDING"):
        try:
            s1_composite = get_sentinel1_composite(aoi_str, start_date, end_excl, orbit_pass=orbit)
            s1 = (
                ee.ImageCollection("COPERNICUS/S1_GRD")
                .filterBounds(geometry)
                .filterDate(start_date, end_excl)
                .filter(ee.Filter.eq("instrumentMode", "IW"))
                .filter(ee.Filter.eq("orbitProperties_pass", orbit))
                .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
                .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
            )
            scenes = int(retry_with_backoff(lambda: s1.size().getInfo()))
            data = download_composite_array(
                s1_composite,
                minx,
                maxy,
                width,
                height,
                bands=["VV", "VH"],
                tile=800,
                nodata_fill=-9999.0,
            )
            rgb, false, valid = _render_s1(data)
            return rgb, false, valid, scenes, "Sentinel-1 SAR"
        except ValueError as exc:
            last_err = exc
    raise last_err or ValueError("Không có cảnh Sentinel-1 GRD phù hợp trong khoảng thời gian này.")


def build_seasonal_imagery(
    start_date: str,
    end_date: str,
    out_dir: str,
    force: bool = False,
    sensor_mode: str = "auto",
) -> Dict[str, Any]:
    d0 = date.fromisoformat(start_date)
    d1 = date.fromisoformat(end_date)
    if d1 < d0:
        raise ValueError("Ngày kết thúc phải sau ngày bắt đầu.")
    if d1 < S2_FIRST_DAY:
        raise ValueError("Sentinel-2 chỉ có dữ liệu từ 23/06/2015.")

    mode = (sensor_mode or "auto").lower()
    if mode not in {"auto", "s1", "s2"}:
        raise ValueError("sensor_mode chỉ hỗ trợ auto, s1 hoặc s2.")

    key = imagery_key(start_date, end_date, mode)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    meta_path = root / f"{key}.json"
    rgb_path = root / f"{key}_rgb.png"
    false_path = root / f"{key}_false.png"
    if not force and meta_path.is_file() and rgb_path.is_file() and false_path.is_file():
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(cached.get("render_ver", 1)) >= RENDER_VER:
            return cached

    init_gee()
    aoi_str = json.dumps(TRAM_CHIM_AOI)
    geometry = ee.Geometry(TRAM_CHIM_AOI)
    minx, maxy, width, height, transform = aoi_utm_grid(aoi_str)
    end_excl = (d1 + timedelta(days=1)).isoformat()

    if mode == "s1":
        rgb, false, valid, scenes, sensor = _fetch_s1_pair(
            aoi_str, geometry, start_date, end_excl, minx, maxy, width, height
        )
    else:
        try:
            rgb, false, valid, scenes, sensor = _fetch_s2_pair(
                geometry, start_date, end_excl, minx, maxy, width, height
            )
        except ValueError:
            if mode == "s2":
                raise
            rgb, false, valid, scenes, sensor = _fetch_s1_pair(
                aoi_str, geometry, start_date, end_excl, minx, maxy, width, height
            )

    bounds = _to_wgs84_png(rgb, valid, transform, rgb_path)
    _to_wgs84_png(false, valid, transform, false_path)
    meta = {
        "key": key,
        "start_date": start_date,
        "end_date": end_date,
        "bounds": list(bounds),
        "sensor": sensor,
        "sensor_mode": mode,
        "scenes": scenes,
        "valid_pct": round(float(valid.mean()) * 100.0, 1),
        "pixel_size_m": 10,
        "render_ver": RENDER_VER,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta
