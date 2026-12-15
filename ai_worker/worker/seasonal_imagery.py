"""Seasonal / yearly Sentinel imagery composites of Tram Chim for crisp A/B comparison.

Output is a pair of EPSG:4326 RGBA PNGs (true-color and false-color) warped at native
resolution with bilinear resampling (no upsampling/sharpening: those made edges look melted).
A calibrated fixed radiometric stretch (with DOS1 haze removal for 2016-2018 L1C TOA) keeps
vegetation, water, and bare soil comparable across 2016-2026 and across dry/flood seasons.

Before 2019 there is no s2cloudless product, and QA60 only flags opaque/cirrus cloud at 60 m,
so a plain median leaves thin cloud and haze patches. L1C composites therefore use a per-pixel
"clearest observation" mosaic (qualityMosaic on negated blue, since cloud/haze is bright in B2)
which removes residual cloud without the hazy veil of a median.
"""

from __future__ import annotations

import json
import os
import warnings
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import ee
import numpy as np
from PIL import Image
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
RENDER_VER = 12
SUPERSAMPLE = 1.5
CLOUD_SCORE_CLEAR = 0.60
_SEN2SR_WEIGHTS_CACHE: Dict[str, Any] = {}

# Empirically calibrated for Tram Chim reflectance (x10000): p5..p95 sits in ~250..1950 for visible bands.
RGB_RANGE = (150.0, 2150.0)
FALSE_RANGE = ((350.0, 4800.0), (200.0, 2100.0), (300.0, 1950.0))
GAMMA_RGB = 0.65
GAMMA_FALSE = 0.66

# Dark-object L2A anchor baselines & caps for Rayleigh TOA haze subtraction on L1C (2016-2018).
DOS1_TARGETS = (175.0, 340.0, 260.0, 500.0)
DOS1_CAPS = (950.0, 650.0, 450.0, 280.0)


def imagery_key(start_date: str, end_date: str, sensor_mode: str = "auto", sr_mode: str = "off") -> str:
    mode = (sensor_mode or "auto").lower()
    sr = (sr_mode or "off").lower()
    base = f"{start_date}_{end_date}"
    if mode != "auto":
        base = f"{base}_{mode}"
    if sr == "sen2sr":
        base = f"{base}_sr"
    return base


def _mask_l1c_qa60(image: ee.Image) -> ee.Image:
    qa = image.select("QA60")
    clear = qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0))
    return image.updateMask(clear)


def _l1c_clear_composite(col: ee.ImageCollection) -> ee.Image:
    """Per-pixel clearest observation (2016-2018, no s2cloudless available).

    Clouds, cirrus and haze are bright in the blue band, so qualityMosaic on the negated
    B2 score picks the least-obscured scene for every pixel. Unlike a median this also
    removes cloud wherever more than half of the scenes are cloudy over that pixel.
    """
    def _score(image: ee.Image) -> ee.Image:
        return image.addBands(image.select("B2").multiply(-1).rename("clear_score"))

    return (
        col.map(_mask_l1c_qa60)
        # QA60 is 60 m: thin cloud and cirrus slip through. Anything clearly bright in the
        # blue band is cloud/haze at this latitude, so drop it before choosing a scene.
        .map(lambda image: image.updateMask(image.select("B2").lt(1700)))
        .map(_score)
        .qualityMosaic("clear_score")
    )


def _select_collection_subset(
    col: ee.ImageCollection,
    count: int,
    cloud_thresh: float = 70.0,
) -> Tuple[ee.ImageCollection, int]:
    if count >= 6:
        # A per-pixel clear mosaic needs many candidate scenes: keeping only the 4 least-cloudy
        # ones leaves whole quarters cloudy because each scene is cloudy somewhere else.
        usable = col.filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 90.0)).sort(
            "CLOUDY_PIXEL_PERCENTAGE"
        )
        usable = usable.limit(30)
        usable_n = int(retry_with_backoff(lambda: usable.size().getInfo()))
        if usable_n >= 4:
            return usable, usable_n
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
    if apply_dos1 or data.shape[1] < 64 or data.shape[2] < 64 or int(valid.sum()) < 256:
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

    from scipy.ndimage import distance_transform_edt, gaussian_filter

    # Subtle L2A haze-floor removal so flood/humid scenes stay as crisp and dark-balanced as dry season
    work = data.astype(np.float32, copy=True)
    for idx, (target, cap) in enumerate(zip((165.0, 290.0, 220.0), (240.0, 180.0, 130.0))):
        v_band = work[idx][valid]
        p1 = float(np.percentile(v_band, 1.0))
        shift = float(np.clip(p1 - target, 0.0, cap))
        if shift > 0.0:
            work[idx] = np.where(valid, np.maximum(0.0, work[idx] - shift), 0.0)

    b2, b3, b4, b8 = work

    def _blend_bounds(band: np.ndarray, fix_lo: float, fix_hi: float, lo_clamp: Tuple[float, float], hi_clamp: Tuple[float, float]) -> Tuple[float, float]:
        vals = band[valid]
        p_lo, p_hi = np.percentile(vals, [1.5, 98.8])
        lo = float(np.clip(0.45 * fix_lo + 0.55 * float(p_lo), lo_clamp[0], lo_clamp[1]))
        hi = float(np.clip(0.45 * fix_hi + 0.55 * float(p_hi), hi_clamp[0], hi_clamp[1]))
        if hi <= lo + 250.0:
            hi = lo + 250.0
        return lo, hi

    r_lo, r_hi = _blend_bounds(b4, RGB_RANGE[0], RGB_RANGE[1], (80.0, 300.0), (1350.0, 2400.0))
    g_lo, g_hi = _blend_bounds(b3, RGB_RANGE[0], RGB_RANGE[1], (80.0, 320.0), (1350.0, 2400.0))
    b_lo, b_hi = _blend_bounds(b2, RGB_RANGE[0], RGB_RANGE[1], (80.0, 280.0), (1250.0, 2300.0))
    b8_lo, b8_hi = _blend_bounds(b8, FALSE_RANGE[0][0], FALSE_RANGE[0][1], (150.0, 600.0), (3000.0, 5200.0))

    r_f = _stretch_f32(b4, valid, r_lo, r_hi, 0.66)
    g_f = _stretch_f32(b3, valid, g_lo, g_hi, 0.66)
    b_f = _stretch_f32(b2, valid, b_lo, b_hi, 0.66)
    b8_f = _stretch_f32(b8, valid, b8_lo, b8_hi, 0.66)

    # Pad outside valid mask via nearest valid before Gaussian filtering so AOI edges never ring
    def _fill_for_filter(arr_f32: np.ndarray, nearest_idx: Any) -> np.ndarray:
        norm = np.nan_to_num(arr_f32, nan=0.0) / 255.0
        if nearest_idx is not None:
            norm = norm[tuple(nearest_idx)]
        return norm.astype(np.float32, copy=False)

    nearest_idx = (
        distance_transform_edt(~valid, return_distances=False, return_indices=True)
        if valid.any() and not valid.all()
        else None
    )
    r_n = _fill_for_filter(r_f, nearest_idx)
    g_n = _fill_for_filter(g_f, nearest_idx)
    b_n = _fill_for_filter(b_f, nearest_idx)
    b8_n = _fill_for_filter(b8_f, nearest_idx)
    lum = (0.299 * r_n + 0.587 * g_n + 0.114 * b_n).astype(np.float32)
    hp_b8 = b8_n - gaussian_filter(b8_n, sigma=0.9)
    hp_lum = lum - gaussian_filter(lum, sigma=0.9)
    detail_rgb = np.clip((0.10 * 255.0) * (0.55 * hp_b8 + 0.45 * hp_lum), -12.0, 12.0)

    rgb = np.stack(
        [
            np.where(valid, np.clip(r_f + detail_rgb, 0.0, 255.0), np.nan),
            np.where(valid, np.clip(g_f + detail_rgb, 0.0, 255.0), np.nan),
            np.where(valid, np.clip(b_f + detail_rgb, 0.0, 255.0), np.nan),
        ],
        axis=-1,
    ).astype(np.float32)

    f_r = _stretch_f32(b8, valid, b8_lo, b8_hi, GAMMA_FALSE)
    f_g = _stretch_f32(b4, valid, r_lo, max(r_hi, 1900.0), GAMMA_FALSE)
    f_b = _stretch_f32(b3, valid, g_lo, max(g_hi, 1850.0), GAMMA_FALSE)
    detail_false = np.clip((0.08 * 255.0) * (b8_n - gaussian_filter(b8_n, sigma=0.9)), -10.0, 10.0)
    false = np.stack(
        [
            np.where(valid, np.clip(f_r + detail_false, 0.0, 255.0), np.nan),
            np.where(valid, np.clip(f_g + detail_false * 0.6, 0.0, 255.0), np.nan),
            np.where(valid, np.clip(f_b + detail_false * 0.6, 0.0, 255.0), np.nan),
        ],
        axis=-1,
    ).astype(np.float32)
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


def _fill_masked(
    rgb: np.ndarray, false: np.ndarray, valid: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fill cloud-masked / no-data pixels and remove isolated bright specks.

    Gaps are filled from the nearest clear pixel and lightly blurred: cv2.inpaint leaves
    radial "spider" streaks when a whole cloudy season is masked out. Isolated white specks
    (small clouds missed by the 60 m QA60 / 20 m SCL masks) are replaced by the local median,
    which keeps real bright roads/towns untouched because their neighbours are bright too.
    """
    from scipy import ndimage as ndi

    def _one(src: np.ndarray) -> np.ndarray:
        img = np.nan_to_num(src, nan=0.0).astype(np.float32, copy=False)
        out = img.copy()
        holes = ~valid
        if holes.any():
            idx = ndi.distance_transform_edt(holes, return_distances=False, return_indices=True)
            nearest = img[tuple(idx)]
            # Blend the fill at a coarse scale: a pixel-level nearest fill leaves flat Voronoi
            # patches, a wide blur turns them into smooth gradients that read as ground colour.
            smooth = ndi.gaussian_filter(nearest, sigma=(6.0, 6.0, 0))
            out = np.where(valid[..., None], img, smooth)

        # Despeckle: bright pixel whose 3x3 neighbourhood is dark = leftover cloud fleck.
        for _ in range(2):
            bright = (
                (out[..., 0] > 210) & (out[..., 1] > 210) & (out[..., 2] > 210) & valid
            )
            if not bright.any():
                break
            med = ndi.median_filter(out, size=(3, 3, 1))
            repl = bright & (med[..., 1] < 160)
            if not repl.any():
                break
            out = np.where(repl[..., None], med, out)
        return out

    return _one(rgb), _one(false), np.ones_like(valid, dtype=bool)


def _to_wgs84_png(
    rgb_f32: np.ndarray,
    valid: np.ndarray,
    src_transform: Affine,
    out_png: Path,
    upsample: float = SUPERSAMPLE,
) -> Tuple[float, ...]:
    """Warp UTM float32 RGB to EPSG:4326 at native resolution (bilinear), save PNG."""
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
    work_rgb = np.nan_to_num(rgb_f32, nan=0.0).astype(np.float32, copy=False)
    if valid.any() and not valid.all():
        from scipy.ndimage import distance_transform_edt

        idx = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        work_rgb = work_rgb[tuple(idx)]

    src_3 = np.ascontiguousarray(np.moveaxis(work_rgb, -1, 0), dtype=np.float32)
    dst_3 = np.zeros((3, dst_h, dst_w), dtype=np.float32)
    reproject(
        source=src_3,
        destination=dst_3,
        src_transform=src_transform,
        src_crs=TARGET_CRS,
        dst_transform=dst_transform,
        dst_crs="EPSG:4326",
        resampling=Resampling.cubic,
        num_threads=4,
    )
    dst_3 = np.where(np.isfinite(dst_3), dst_3, 0.0)
    rgba[..., :3] = np.clip(np.rint(np.moveaxis(dst_3, 0, -1)), 0, 255).astype(np.uint8)
    rgba[..., 3] = np.where(valid_dst > 0, 255, 0).astype(np.uint8)

    Image.fromarray(rgba, mode="RGBA").save(out_png, format="PNG", compress_level=1)
    west, south, east, north = array_bounds(dst_h, dst_w, dst_transform)
    return tuple(round(float(v), 6) for v in (west, south, east, north))


def _mask_with_cloud_score_plus(
    col: ee.ImageCollection,
    geometry: ee.Geometry,
    start_date: str,
    end_excl: str,
    is_l1c: bool = False,
) -> ee.ImageCollection:
    """Apply Google Cloud Score+ (cs_cdf >= 0.60) when available, else SCL/QA60 fallback."""
    cs = (
        ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
        .filterBounds(geometry)
        .filterDate(start_date, end_excl)
    )
    cs_n = int(retry_with_backoff(lambda: cs.size().getInfo()) or 0)
    if cs_n > 0:
        return col.linkCollection(cs, ["cs_cdf"]).map(
            lambda im: im.updateMask(im.select("cs_cdf").gte(CLOUD_SCORE_CLEAR))
        )
    if is_l1c:
        return col.map(_mask_l1c_qa60).map(lambda im: im.updateMask(im.select("B2").lt(1700)))
    return col.map(mask_s2_clouds_scl).map(lambda im: im.updateMask(im.select("B2").lt(2400)))


def _load_safetensors_dict(path: Path, device: str) -> Dict[str, Any]:
    import struct
    import torch

    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        body = f.read()
    dtypes = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "I64": torch.int64}
    out = {}
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        s, e = meta["data_offsets"]
        tensor = torch.frombuffer(bytearray(body[s:e]), dtype=dtypes[meta["dtype"]]).reshape(meta["shape"])
        out[k] = tensor.to(device=device, dtype=torch.float32)
    return out


def _apply_sen2sr_x4(data_b2b3b4b8: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Run ESA OpenSR SEN2SRLite (SPAN CNNSR + Fourier HardConstraint) in pure PyTorch -> 2.5 m RGBN."""
    if data_b2b3b4b8.ndim != 3 or data_b2b3b4b8.shape[0] < 4:
        return data_b2b3b4b8, False
    _, h, w = data_b2b3b4b8.shape
    if h < 64 or w < 64:
        return data_b2b3b4b8, False

    try:
        import torch
        import torch.nn.functional as F

        data_dir = Path(os.getenv("DATA_DIR", "/app/data"))
        model_dir = data_dir / "models" / "SEN2SRLite_RGBN"
        model_p = model_dir / "model.safetensor"
        hc_p = model_dir / "hard_constraint.safetensor"
        if not (model_p.is_file() and hc_p.is_file()):
            return data_b2b3b4b8, False

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        cache_entry = _SEN2SR_WEIGHTS_CACHE.get(dev)
        if cache_entry is None:
            weights = _load_safetensors_dict(model_p, dev)
            hc_mask = _load_safetensors_dict(hc_p, dev)["weights"]
            # Tukey window: crop outer 32 HR pixels (8 LR) per tile to eliminate FFT HardConstraint wrap ringing
            import math

            ramp = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, math.pi, 64, device=dev, dtype=torch.float32)))
            w1 = torch.zeros(512, device=dev, dtype=torch.float32)
            w1[32:96] = ramp
            w1[96:416] = 1.0
            w1[416:480] = ramp.flip(0)
            win2d = torch.outer(w1, w1).unsqueeze(0).unsqueeze(0)
            cache_entry = {"w": weights, "hc": hc_mask, "win2d": win2d}
            _SEN2SR_WEIGHTS_CACHE[dev] = cache_entry

        weights = cache_entry["w"]
        hc_mask = cache_entry["hc"]
        win2d = cache_entry["win2d"]

        def _conv3xc(x: torch.Tensor, prefix: str, act: bool) -> torch.Tensor:
            c0 = F.conv2d(x, weights[f"{prefix}.conv.0.weight"], weights[f"{prefix}.conv.0.bias"])
            c1 = F.conv2d(c0, weights[f"{prefix}.conv.1.weight"], weights[f"{prefix}.conv.1.bias"], padding=1)
            c2 = F.conv2d(c1, weights[f"{prefix}.conv.2.weight"], weights[f"{prefix}.conv.2.bias"])
            sk = F.conv2d(x, weights[f"{prefix}.sk.weight"], weights[f"{prefix}.sk.bias"])
            y = c2 + sk
            return F.silu(y) if act else y

        def _spab(x: torch.Tensor, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
            o1 = _conv3xc(x, f"blocks.{idx}.c1_r", act=True)
            o2 = _conv3xc(o1, f"blocks.{idx}.c2_r", act=True)
            o3 = _conv3xc(o2, f"blocks.{idx}.c3_r", act=False)
            att = torch.sigmoid(o3) - 0.5
            return (o3 + x) * att, o1

        def _forward_batch(x_b: torch.Tensor) -> torch.Tensor:
            out_feature = _conv3xc(x_b, "conv_1", act=False)
            out_b1 = None
            out_blast = None
            out_b = None
            for idx in range(6):
                out_b, o1 = _spab(out_feature, idx)
                if idx == 0:
                    out_b1 = out_b
                if idx == 5:
                    out_blast = o1
            out_bn = _conv3xc(out_b, "conv_2", act=False)
            cat = F.conv2d(
                torch.cat([out_feature, out_bn, out_b1, out_blast], dim=1),
                weights["conv_cat.weight"],
                weights["conv_cat.bias"],
            )
            sr = F.pixel_shuffle(
                F.conv2d(cat, weights["upsampler.0.weight"], weights["upsampler.0.bias"], padding=1),
                4,
            )
            sr = torch.clamp(sr, min=0.0)
            lr_up = F.interpolate(x_b, size=sr.shape[-2:], mode="bicubic", align_corners=False, antialias=True)
            fft_sr = torch.fft.fftshift(torch.fft.fft2(sr, dim=(-2, -1)), dim=(-2, -1))
            fft_lr = torch.fft.fftshift(torch.fft.fft2(lr_up, dim=(-2, -1)), dim=(-2, -1))
            hyb = torch.fft.ifft2(
                torch.fft.ifftshift(fft_lr * hc_mask + fft_sr * (1.0 - hc_mask), dim=(-2, -1)),
                dim=(-2, -1),
            ).real
            return torch.clamp(hyb, min=0.0)

        # Model expects [B4, B3, B2, B8] / 10000.0
        x_rgbn = np.stack(
            [data_b2b3b4b8[2], data_b2b3b4b8[1], data_b2b3b4b8[0], data_b2b3b4b8[3]],
            axis=0,
        ).astype(np.float32) / 10000.0
        valid_lr = np.isfinite(x_rgbn[:3]).all(axis=0) & (x_rgbn[:3].sum(axis=0) > 0.0)
        x_clean = np.nan_to_num(x_rgbn, nan=0.0, posinf=0.0, neginf=0.0)
        if valid_lr.any() and not valid_lr.all():
            from scipy.ndimage import distance_transform_edt

            idx_lr = distance_transform_edt(~valid_lr, return_distances=False, return_indices=True)
            x_clean = x_clean[:, idx_lr[0], idx_lr[1]]
        x_t = torch.from_numpy(x_clean)

        pad_rim = 16
        x_t = F.pad(x_t.unsqueeze(0), (pad_rim, pad_rim, pad_rim, pad_rim), mode="reflect").squeeze(0)
        tile_sz, stride = 128, 96
        _, hp0, wp0 = x_t.shape
        extra_h = max(0, tile_sz - hp0)
        extra_w = max(0, tile_sz - wp0)
        if extra_h > 0 or extra_w > 0:
            x_t = F.pad(x_t.unsqueeze(0), (0, extra_w, 0, extra_h), mode="reflect").squeeze(0)
        _, hp, wp = x_t.shape

        ys = list(range(0, max(1, hp - tile_sz + 1), stride))
        if ys[-1] != hp - tile_sz:
            ys.append(hp - tile_sz)
        xs = list(range(0, max(1, wp - tile_sz + 1), stride))
        if xs[-1] != wp - tile_sz:
            xs.append(wp - tile_sz)

        coords = [(y0, x0) for y0 in ys for x0 in xs]
        out_acc = torch.zeros((4, hp * 4, wp * 4), dtype=torch.float32, device="cpu")
        cnt_acc = torch.zeros((1, hp * 4, wp * 4), dtype=torch.float32, device="cpu")
        win2d_cpu = win2d[0].cpu()

        batch_sz = 16 if dev == "cuda" else 4
        with torch.inference_mode():
            idx_c = 0
            while idx_c < len(coords):
                cur_bs = min(batch_sz, len(coords) - idx_c)
                batch_coords = coords[idx_c : idx_c + cur_bs]
                patches = torch.stack(
                    [x_t[:, y0 : y0 + tile_sz, x0 : x0 + tile_sz] for y0, x0 in batch_coords],
                    dim=0,
                ).to(dev)
                try:
                    sr_b = _forward_batch(patches) * win2d
                except RuntimeError:
                    if cur_bs > 2 and dev == "cuda":
                        torch.cuda.empty_cache()
                        batch_sz = max(2, batch_sz // 2)
                        continue
                    raise
                sr_b_cpu = sr_b.cpu()
                for k, (y0, x0) in enumerate(batch_coords):
                    out_acc[:, y0 * 4 : (y0 + tile_sz) * 4, x0 * 4 : (x0 + tile_sz) * 4] += sr_b_cpu[k]
                    cnt_acc[:, y0 * 4 : (y0 + tile_sz) * 4, x0 * 4 : (x0 + tile_sz) * 4] += win2d_cpu
                idx_c += cur_bs

        off = pad_rim * 4
        sr_crop = out_acc[:, off : off + 4 * h, off : off + 4 * w]
        cnt_crop = cnt_acc[:, off : off + 4 * h, off : off + 4 * w]
        sr_np = (sr_crop / torch.clamp(cnt_crop, min=1e-6)).numpy() * 10000.0
        # Back to [B2, B3, B4, B8] and smoothly interpolate validity footprint if partially masked
        out = np.stack([sr_np[2], sr_np[1], sr_np[0], sr_np[3]], axis=0).astype(np.float32)
        if not valid_lr.all():
            valid_hr = (
                F.interpolate(
                    torch.from_numpy(valid_lr.astype(np.float32))[None, None],
                    scale_factor=4,
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].numpy()
                >= 0.5
            )
            out[:, ~valid_hr] = 0.0
        if dev == "cuda":
            torch.cuda.empty_cache()
        return out, True
    except Exception:
        return data_b2b3b4b8, False


def _sharp_cloudscore_mosaic(
    col: ee.ImageCollection,
    geometry: ee.Geometry,
    start_date: str,
    end_excl: str,
    is_l1c: bool = False,
    n_best: int = 8,
) -> Tuple[ee.Image, int]:
    """Single-orbit sharpest mosaic using Cloud Score+ cs_cdf >= 0.60 with median fallback unmask."""
    cs = (
        ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
        .filterBounds(geometry)
        .filterDate(start_date, end_excl)
    )
    cs_n = int(retry_with_backoff(lambda: cs.size().getInfo()) or 0)
    if cs_n > 0:
        linked = col.linkCollection(cs, ["cs_cdf"])

        def _score(im: ee.Image) -> ee.Image:
            m = im.select("cs_cdf").reduceRegion(ee.Reducer.mean(), geometry, 120, maxPixels=1e8).get("cs_cdf")
            return im.set("clear", m)

        scored = linked.map(_score).filter(ee.Filter.notNull(["clear"])).sort("clear", False)
        cnt = int(retry_with_backoff(lambda: scored.size().getInfo()) or 0)
        if cnt > 0:
            orbit = ee.Image(scored.first()).get("SENSING_ORBIT_NUMBER")
            best = (
                scored.filter(ee.Filter.eq("SENSING_ORBIT_NUMBER", orbit))
                .limit(n_best)
                .sort("clear")  # ascending so the clearest scene sits on top in mosaic()
                .map(lambda im: im.updateMask(im.select("cs_cdf").gte(CLOUD_SCORE_CLEAR)))
            )
            used_n = min(n_best, int(retry_with_backoff(lambda: best.size().getInfo()) or cnt))
            mos = best.select(S2_BANDS).mosaic()
            if hasattr(mos, "unmask"):
                fb = (
                    linked.map(lambda im: im.updateMask(im.select("cs_cdf").gte(0.48)))
                    .select(S2_BANDS)
                    .median()
                )
                mos = mos.unmask(fb)
            return mos, max(1, used_n)

    if is_l1c:
        return _l1c_clear_composite(col).select(S2_BANDS), 1
    return col.map(mask_s2_clouds_scl).map(lambda im: im.updateMask(im.select("B2").lt(2400))).median().select(S2_BANDS), 1


def _fetch_s2_pair(
    geometry: ee.Geometry,
    start_date: str,
    end_excl: str,
    minx: float,
    maxy: float,
    width: int,
    height: int,
    sr_mode: str = "off",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, str, bool]:
    """Use S2_SR_HARMONIZED >= 2017-03-28 (else L1C S2_HARMONIZED) + single-orbit Cloud Score+ mosaic."""
    use_l2a = start_date >= "2017-03-28"
    if use_l2a:
        sr = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(geometry).filterDate(start_date, end_excl)
        sr_n = int(retry_with_backoff(lambda: sr.size().getInfo()) or 0)
        if sr_n >= 1:
            comp_sr, n_sr = _sharp_cloudscore_mosaic(sr, geometry, start_date, end_excl, is_l1c=False, n_best=4)
            data_sr = download_composite_array(comp_sr, minx, maxy, width, height, bands=S2_BANDS, tile=800)
            sr_applied = False
            if sr_mode in ("off", "auto", "sen2sr") and data_sr.shape[1] >= 64 and data_sr.shape[2] >= 64:
                data_sr, sr_applied = _apply_sen2sr_x4(data_sr)
            rgb, false, valid = _render_s2(data_sr, apply_dos1=False)
            if float(valid.mean()) >= MIN_VALID_RATIO:
                return rgb, false, valid, n_sr, "Sentinel-2 L2A", sr_applied

    l1c_col = ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(geometry).filterDate(start_date, end_excl)
    l1c_n = int(retry_with_backoff(lambda: l1c_col.size().getInfo()) or 0)
    if l1c_n == 0:
        raise ValueError("Không có cảnh Sentinel-2 nào trong khoảng thời gian này.")
    comp_l1c, n_l1c = _sharp_cloudscore_mosaic(l1c_col, geometry, start_date, end_excl, is_l1c=True, n_best=4)
    data_l1c = download_composite_array(comp_l1c, minx, maxy, width, height, bands=S2_BANDS, tile=800)
    sr_applied = False
    if sr_mode in ("off", "auto", "sen2sr") and data_l1c.shape[1] >= 64 and data_l1c.shape[2] >= 64:
        data_l1c, sr_applied = _apply_sen2sr_x4(data_l1c)
    rgb, false, valid = _render_s2(data_l1c, apply_dos1=True)
    if float(valid.mean()) < MIN_VALID_RATIO:
        raise ValueError("Ảnh quang học bị mây che gần hết.")
    return rgb, false, valid, n_l1c, "Sentinel-2 L1C", sr_applied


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


def _try_local_multiyear_cache(
    start_date: str,
    end_date: str,
    width: int,
    height: int,
    transform: Affine,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int, str, bool]]:
    """Fast-path: load pre-built cloud-cleaned seasonal S2 composite from data/raw/cache/multiyear_manifest.json."""
    import rasterio

    try:
        if width < 64 or height < 64:
            return None
        d0 = date.fromisoformat(start_date)
        d1 = date.fromisoformat(end_date)
        if d0.year != d1.year:
            return None
        span_days = (d1 - d0).days

        data_dir = Path(os.getenv("DATA_DIR", "/app/data"))
        cs_dir = data_dir / "raw" / "cache" / "imagery_cs"
        arr = None
        scene_cnt = 1

        def _cs_path(s_name: str) -> Optional[Path]:
            p = cs_dir / f"{d0.year}_{s_name}.npz"
            return p if p.is_file() else None

        if span_days > 130:
            cs_arrays = []
            for s_name in ("dry", "transition", "flood"):
                cp = _cs_path(s_name)
                if cp is not None:
                    with np.load(cp) as zf:
                        a = zf["arr"].astype(np.float32)
                    if a.shape == (4, height, width):
                        ok = np.isfinite(a).all(axis=0) & (a[:3].sum(axis=0) > 0.0) & (a[:3] > -100.0).all(axis=0)
                        a[:, ~ok] = np.nan
                        cs_arrays.append(a)
            if len(cs_arrays) == 3:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med_stack = np.nanmedian(np.stack(cs_arrays, axis=0), axis=0)
                arr = np.nan_to_num(med_stack, nan=0.0).astype(np.float32)
                scene_cnt = 3
        else:
            m0 = d0.month
            season = "dry" if m0 <= 3 else ("transition" if m0 <= 7 else "flood")
            cp = _cs_path(season)
            if cp is not None:
                with np.load(cp) as zf:
                    a = zf["arr"].astype(np.float32)
                if a.shape == (4, height, width):
                    arr = np.where(np.isfinite(a) & (a > -100.0), a, 0.0).astype(np.float32)
                    scene_cnt = 1

        if arr is None:
            manifest_path = data_dir / "raw" / "cache" / "multiyear_manifest.json"
            if not manifest_path.is_file():
                return None
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            yr_files = manifest.get("by_year", {}).get(str(d0.year), {}).get("files", {})
            if not yr_files:
                return None

            def _read_4bands(p: Path) -> np.ndarray:
                with rasterio.open(p) as src:
                    if (
                        src.width == width
                        and src.height == height
                        and src.crs
                        and str(src.crs) == TARGET_CRS
                        and src.transform == transform
                    ):
                        return src.read([1, 2, 3, 4]).astype(np.float32)
                    dst = np.zeros((4, height, width), dtype=np.float32)
                    for i in range(4):
                        reproject(
                            source=rasterio.band(src, i + 1),
                            destination=dst[i],
                            src_transform=src.transform,
                            src_crs=src.crs,
                            dst_transform=transform,
                            dst_crs=TARGET_CRS,
                            resampling=Resampling.bilinear,
                        )
                    return dst

            def _season_path(s_name: str) -> Optional[Path]:
                rel = (yr_files.get(f"s2_{s_name}") or {}).get("path")
                if not rel:
                    return None
                base_root = data_dir.parent if (data_dir.parent / rel).is_file() else data_dir
                p = Path(rel) if Path(rel).is_absolute() else (base_root / rel)
                return p if p.is_file() else None

            if span_days > 130:
                season_arrays = []
                for s_name in ("dry", "transition", "flood"):
                    sp = _season_path(s_name)
                    if sp is not None:
                        a = _read_4bands(sp)
                        ok = np.isfinite(a).all(axis=0) & (a[:3].sum(axis=0) > 0.0) & (a[:3] > -100.0).all(axis=0)
                        a[:, ~ok] = np.nan
                        season_arrays.append(a)
                if not season_arrays:
                    return None
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med_stack = np.nanmedian(np.stack(season_arrays, axis=0), axis=0)
                arr = np.nan_to_num(med_stack, nan=0.0).astype(np.float32)
                scene_cnt = len(season_arrays)
            else:
                m0 = d0.month
                season = "dry" if m0 <= 3 else ("transition" if m0 <= 7 else "flood")
                tif_p = _season_path(season)
                if tif_p is None:
                    return None
                arr = _read_4bands(tif_p)
                arr = np.where(np.isfinite(arr) & (arr > -100.0), arr, 0.0).astype(np.float32)
                scene_cnt = 1

        arr_sr, sr_applied = _apply_sen2sr_x4(arr)
        rgb, false, valid = _render_s2(arr_sr, apply_dos1=False)
        if float(valid.mean()) < MIN_VALID_RATIO:
            return None
        sensor_lbl = "Sentinel-2 L1C (Cache)" if d0.year <= 2018 else "Sentinel-2 L2A (Cache)"
        return rgb, false, valid, scene_cnt, sensor_lbl, sr_applied
    except Exception:
        return None


def build_seasonal_imagery(
    start_date: str,
    end_date: str,
    out_dir: str,
    force: bool = False,
    sensor_mode: str = "auto",
    sr_mode: str = "off",
) -> Dict[str, Any]:
    d0 = date.fromisoformat(start_date)
    d1 = date.fromisoformat(end_date)
    if d1 < d0:
        raise ValueError("Ngày kết thúc phải sau ngày bắt đầu.")
    if d1 < S2_FIRST_DAY:
        raise ValueError("Sentinel-2 chỉ có dữ liệu từ 23/06/2015.")

    mode = (sensor_mode or "auto").lower()
    sr_m = (sr_mode or "off").lower()
    if mode not in {"auto", "s1", "s2"}:
        raise ValueError("sensor_mode chỉ hỗ trợ auto, s1 hoặc s2.")
    if sr_m not in {"off", "sen2sr"}:
        raise ValueError("sr_mode chỉ hỗ trợ off hoặc sen2sr.")

    key = imagery_key(start_date, end_date, mode, sr_m)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    meta_path = root / f"{key}.json"
    rgb_path = root / f"{key}_rgb.png"
    false_path = root / f"{key}_false.png"
    if not force and meta_path.is_file() and rgb_path.is_file() and false_path.is_file():
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(cached.get("render_ver", 1)) >= RENDER_VER:
            return cached

    aoi_str = json.dumps(TRAM_CHIM_AOI)
    minx, maxy, width, height, transform = aoi_utm_grid(aoi_str)
    end_excl = (d1 + timedelta(days=1)).isoformat()

    # Narrow 4-6 week core window for wide seasonal spans to prevent flood blurring; widen if <70% valid
    sr_applied = False
    is_local_cache = False
    if mode == "s1":
        init_gee()
        geometry = ee.Geometry(TRAM_CHIM_AOI)
        rgb, false, valid, scenes, sensor = _fetch_s1_pair(
            aoi_str, geometry, start_date, end_excl, minx, maxy, width, height
        )
    else:
        local_hit = _try_local_multiyear_cache(start_date, end_date, width, height, transform) if sr_m in ("off", "sen2sr") else None
        if local_hit is not None:
            rgb, false, valid, scenes, sensor, sr_applied = local_hit
            is_local_cache = True
        else:
            init_gee()
            geometry = ee.Geometry(TRAM_CHIM_AOI)
            try:
                span_days = (d1 - d0).days
                fetched = None
                if span_days > 45:
                    mid = d0 + timedelta(days=span_days // 2)
                    c0 = max(d0, mid - timedelta(days=21))
                    c1_excl = min(d1 + timedelta(days=1), mid + timedelta(days=22))
                    try:
                        cand = _fetch_s2_pair(
                            geometry, c0.isoformat(), c1_excl.isoformat(), minx, maxy, width, height, sr_mode=sr_m
                        )
                        if float(cand[2].mean()) >= 0.70 and cand[3] >= 2:
                            fetched = cand
                    except ValueError:
                        pass
                if fetched is None:
                    fetched = _fetch_s2_pair(
                        geometry, start_date, end_excl, minx, maxy, width, height, sr_mode=sr_m
                    )
                rgb, false, valid, scenes, sensor, sr_applied = fetched
            except ValueError:
                if mode == "s2":
                    raise
                rgb, false, valid, scenes, sensor = _fetch_s1_pair(
                    aoi_str, geometry, start_date, end_excl, minx, maxy, width, height
                )

    if is_local_cache and valid.all():
        rgb = np.nan_to_num(rgb, nan=0.0).astype(np.float32, copy=False)
        false = np.nan_to_num(false, nan=0.0).astype(np.float32, copy=False)
        coverage = valid
    else:
        rgb, false, coverage = _fill_masked(rgb, false, valid)
    # Adjust transform scale when SEN2SR x4 upsamples (H, W) -> (4*H, 4*W)
    eff_transform = transform
    if sr_applied and rgb.shape[0] > height:
        scale_f = float(height) / float(rgb.shape[0])
        eff_transform = transform * Affine.scale(scale_f, scale_f)
    bounds = _to_wgs84_png(rgb, coverage, eff_transform, rgb_path, upsample=1.0 if sr_applied else SUPERSAMPLE)
    _to_wgs84_png(false, coverage, eff_transform, false_path, upsample=1.0 if sr_applied else SUPERSAMPLE)
    px_size = 2.5 if sr_applied else 10
    meta = {
        "key": key,
        "start_date": start_date,
        "end_date": end_date,
        "bounds": list(bounds),
        "sensor": sensor,
        "sensor_mode": mode,
        "sr_mode": sr_m,
        "sr_applied": sr_applied,
        "sr_label": "AI-enhanced 2,5 m (chỉ để quan sát)" if sr_applied else None,
        "scenes": scenes,
        "valid_pct": round(float(valid.mean()) * 100.0, 1),
        "pixel_size_m": px_size,
        "render_ver": RENDER_VER,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta
