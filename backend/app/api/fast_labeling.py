"""Fast in-process 4-class Magic Wand, Active Learning suggestions, and Polygon Rasterization helpers."""

from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize, shapes as rasterio_shapes
from rasterio.transform import rowcol as raster_rowcol
from rasterio.windows import Window, transform as window_transform
from shapely.geometry import LineString, MultiPolygon, Polygon, box as shapely_box, mapping, shape
from shapely.ops import transform as shapely_transform
from skimage.segmentation import flood, slic

CLASS_NAMES_4 = {
    1: "Rừng tràm",
    2: "Cỏ ngập nước",
    3: "Mặt nước",
    4: "Đất trống / Đê kênh",
}

# 42-ch layout = 3 seasons (dry=0, transition=14, flood=28) x 14ch (5=NDVI, 7=MNDWI, 10=VH)
SEASON_INDEX_CHANNELS = (5, 7, 10, 19, 21, 24, 33, 35, 38)
CHANNEL_WEIGHTS = np.array([1.0, 1.0, 0.1, 1.0, 1.0, 0.1, 1.0, 1.0, 0.1], dtype=np.float32)

_CACHE_LOCK = threading.Lock()
_MAGIC_CACHE: Dict[str, Any] = {}
_DISAGREEMENT_BASE_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
_CLASS_HOTSPOT_BASE_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
_INSPECT_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}


def _get_ref_tiff_path(data_dir: Path) -> Path:
    p = data_dir / "raw" / "tramchim_2025_dry.tif"
    if p.is_file():
        return p
    raise FileNotFoundError(f"Missing reference Sentinel-2 2025 TIFF: {p}")


def _load_magic_wand_cache(data_dir: Path) -> Dict[str, Any]:
    """Lazily load 2025 3-season normalized stack, AOI valid mask, and raw dry NDVI into memory."""
    key = str(data_dir.resolve())
    with _CACHE_LOCK:
        cached = _MAGIC_CACHE.get(key)
        if cached is not None:
            return cached

        ref_tiff = _get_ref_tiff_path(data_dir)
        with rasterio.open(ref_tiff) as src:
            tr = src.transform
            crs_str = str(src.crs or "EPSG:32648")
            height, width = src.height, src.width
            bounds = tuple(src.bounds)
            b3 = src.read(2).astype(np.float32)
            b4 = src.read(3).astype(np.float32)
            b8 = src.read(4).astype(np.float32)
            b11 = src.read(5).astype(np.float32)

        valid_mask = np.isfinite(b4) & np.isfinite(b8) & (b4 > 0) & (b8 > 0)
        ndvi_dry = np.where(valid_mask, (b8 - b4) / (b8 + b4 + 1e-6), 0.0).astype(np.float16)

        mem_2025 = data_dir / "outputs" / "long_11yr" / "memmap_cache" / "yr_2025_42ch.npy"
        if mem_2025.is_file():
            arr_mmap = np.load(mem_2025, mmap_mode="r")
            stack = np.asarray(arr_mmap[list(SEASON_INDEX_CHANNELS), :, :], dtype=np.float16)
        else:
            ndvi = (b8 - b4) / (b8 + b4 + 1e-6)
            mndwi = (b3 - b11) / (b3 + b11 + 1e-6)
            zeros = np.zeros_like(ndvi, dtype=np.float32)
            stack = np.stack([ndvi, mndwi, zeros], axis=0).astype(np.float16)

        to_utm = Transformer.from_crs("EPSG:4326", crs_str, always_xy=True)
        to_wgs = Transformer.from_crs(crs_str, "EPSG:4326", always_xy=True)

        entry = {
            "stack": stack,
            "valid_mask": valid_mask,
            "ndvi_dry": ndvi_dry,
            "transform": tr,
            "crs": crs_str,
            "height": height,
            "width": width,
            "bounds": bounds,
            "to_utm": to_utm,
            "to_wgs": to_wgs,
        }
        _MAGIC_CACHE[key] = entry
        return entry


def run_fast_magic_wand(
    data_dir: Path,
    lng: float,
    lat: float,
    class_id: int = 1,
    tolerance: int = 16,
    min_area_m2: float = 300.0,
) -> Dict[str, Any]:
    """Run skimage.segmentation.flood within 150 m radius on Z-normalized 2025 3-season indices."""
    t0 = time.perf_counter()
    cache = _load_magic_wand_cache(data_dir)
    stack = cache["stack"]
    valid_mask = cache["valid_mask"]
    ndvi_dry = cache["ndvi_dry"]
    tr = cache["transform"]
    h, w = cache["height"], cache["width"]
    to_utm: Transformer = cache["to_utm"]
    to_wgs: Transformer = cache["to_wgs"]

    ux, uy = to_utm.transform(float(lng), float(lat))
    seed_r, seed_c = raster_rowcol(tr, ux, uy)
    if not (0 <= seed_r < h and 0 <= seed_c < w) or not bool(valid_mask[seed_r, seed_c]):
        raise ValueError("Điểm vừa chọn nằm ngoài ranh giới VQG Tràm Chim — vui lòng click bên trong đường viền xanh của Vườn.")

    radius_px = 15  # 150 m at 10 m/px
    r0 = max(0, seed_r - radius_px)
    r1 = min(h, seed_r + radius_px + 1)
    c0 = max(0, seed_c - radius_px)
    c1 = min(w, seed_c + radius_px + 1)

    patch = stack[:, r0:r1, c0:c1].astype(np.float32)
    valid_patch = valid_mask[r0:r1, c0:c1]
    ndvi_patch = ndvi_dry[r0:r1, c0:c1].astype(np.float32)
    lr = seed_r - r0
    lc = seed_c - c0

    seed_vec = patch[:, lr, lc][:, None, None]
    weights = CHANNEL_WEIGHTS[: patch.shape[0]][:, None, None]
    diff = (patch - seed_vec) * weights
    dist_map = np.sqrt(np.mean(diff * diff, axis=0))
    dist_map = np.nan_to_num(dist_map, nan=999.0, posinf=999.0, neginf=999.0)

    # Mask outside 150 m Euclidean circle and outside valid AOI boundary
    yy, xx = np.ogrid[: (r1 - r0), : (c1 - c0)]
    circle_mask = ((yy - lr) ** 2 + (xx - lc) ** 2) <= (radius_px ** 2)
    dist_map[~(circle_mask & valid_patch)] = 999.0

    # Calibrated for Z-score feature space (std ~0.8): tol=10 -> ~0.405, tol=20 -> ~0.630
    tol_val = max(0.16, min(1.05, 0.18 + (float(tolerance) / 32.0) * 0.72))
    region_mask = flood(dist_map, (lr, lc), tolerance=tol_val, connectivity=2)
    px_count = int(region_mask.sum())

    if px_count * 100.0 < max(400.0, float(min_area_m2)):
        for mult in (1.35, 1.75):
            relaxed = flood(dist_map, (lr, lc), tolerance=min(1.25, tol_val * mult), connectivity=2)
            if int(relaxed.sum()) > px_count:
                region_mask = relaxed
                px_count = int(region_mask.sum())
            if px_count * 100.0 >= max(400.0, float(min_area_m2)):
                break
    elif px_count * 100.0 > 120_000.0:
        tight = flood(dist_map, (lr, lc), tolerance=max(0.15, tol_val * 0.65), connectivity=2)
        if int(tight.sum()) * 100.0 >= max(400.0, float(min_area_m2)):
            region_mask = tight
            px_count = int(region_mask.sum())

    win_tr = window_transform(Window(c0, r0, c1 - c0, r1 - r0), tr)
    polys: List[Polygon] = []
    for geom_dict, val in rasterio_shapes(region_mask.astype(np.uint8), mask=region_mask, transform=win_tr):
        if int(val) == 1:
            g = shape(geom_dict)
            if not g.is_valid:
                g = g.buffer(0)
            if g.geom_type == "Polygon" and not g.is_empty:
                polys.append(g)
            elif g.geom_type == "MultiPolygon":
                polys.extend([p for p in g.geoms if not p.is_empty])

    if not polys:
        raise ValueError("Không tách được vùng đồng nhất quanh điểm click.")

    chosen = max(polys, key=lambda p: p.area)
    # Keep core inside clean boundary while guaranteeing >= 400 m2 so label hygiene keeps it
    min_target_m2 = max(400.0, float(min_area_m2))
    eroded = chosen.buffer(-10.0)
    if eroded is not None and not eroded.is_empty and eroded.area >= min_target_m2:
        chosen = max(eroded.geoms, key=lambda p: p.area) if eroded.geom_type == "MultiPolygon" else eroded
    elif chosen.area < min_target_m2:
        grown = chosen.buffer(6.0, join_style=2)
        if grown is not None and not grown.is_empty:
            chosen = max(grown.geoms, key=lambda p: p.area) if grown.geom_type == "MultiPolygon" else grown
    simplified = chosen.simplify(2.5, preserve_topology=True)
    if simplified.is_empty or not simplified.is_valid:
        simplified = chosen

    area_m2 = round(float(simplified.area), 1)
    mean_ndvi = round(float(np.nanmean(ndvi_patch[region_mask])), 3) if px_count > 0 else 0.0
    wgs_geom = shapely_transform(to_wgs.transform, simplified)
    geom_json = mapping(wgs_geom)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    feat_id = f"wand-{int(time.time() * 1000) % 100000000}"
    props = {
        "class_id": int(class_id),
        "class_name": CLASS_NAMES_4.get(int(class_id), f"Lớp {class_id}"),
        "area_m2": area_m2,
        "mean_ndvi": mean_ndvi,
        "pixels_10m": px_count,
        "source": "magic_wand",
        "elapsed_ms": elapsed_ms,
    }
    feat = {
        "id": feat_id,
        "type": "Feature",
        "properties": props,
        "geometry": geom_json,
    }
    return {
        **feat,
        "feature": feat,
        "area_m2": area_m2,
        "mean_ndvi": mean_ndvi,
    }


def compute_active_learning_suggestions(
    data_dir: Path,
    top_k: int = 25,
) -> Dict[str, Any]:
    """Return top-K 100x100 m cell centers with highest prediction entropy, evenly distributed across 1x1 km blocks."""
    ref_tiff = _get_ref_tiff_path(data_dir)
    with rasterio.open(ref_tiff) as src:
        tr = src.transform
        crs_str = str(src.crs or "EPSG:32648")
        h, w = src.height, src.width

    to_utm = Transformer.from_crs("EPSG:4326", crs_str, always_xy=True)
    to_wgs = Transformer.from_crs(crs_str, "EPSG:4326", always_xy=True)

    # AOI mask
    aoi_path = data_dir / "tram_chim_aoi.geojson"
    if aoi_path.is_file():
        aoi_fc = json.loads(aoi_path.read_text(encoding="utf-8"))
        aoi_raw = aoi_fc["features"][0]["geometry"] if aoi_fc.get("type") == "FeatureCollection" else aoi_fc
        aoi_utm = shapely_transform(to_utm.transform, shape(aoi_raw))
        aoi_mask = rasterize([(aoi_utm, 1)], out_shape=(h, w), transform=tr, fill=0, dtype="uint8") > 0
    else:
        aoi_mask = np.ones((h, w), dtype=bool)

    # Uncertainty map at 10 m
    cnf_path = data_dir / "outputs" / "long_11yr" / "memmap_cache" / "cnf_2025.npy"
    mem_2025 = data_dir / "outputs" / "long_11yr" / "memmap_cache" / "yr_2025_42ch.npy"
    source_tag = "model_entropy"
    if cnf_path.is_file():
        cnf = np.load(cnf_path).astype(np.float32)
        cnf = np.clip(cnf, 1e-4, 1.0 - 1e-4)
        # Binary-like entropy proxy from top-class confidence
        ent_10m = -(cnf * np.log(cnf) + (1.0 - cnf) * np.log(1.0 - cnf))
    elif mem_2025.is_file():
        source_tag = "spectral_transition_entropy"
        arr_m = np.load(mem_2025, mmap_mode="r")
        ndvi_stack = np.asarray(arr_m[[5, 19, 33]], dtype=np.float32)
        ent_10m = np.nanstd(ndvi_stack, axis=0) + 0.35 * np.exp(-((np.nanmean(ndvi_stack, axis=0) - 0.32) ** 2) / 0.04)
    else:
        source_tag = "dry_ndvi_boundary"
        with rasterio.open(ref_tiff) as src:
            b4 = src.read(3).astype(np.float32)
            b8 = src.read(4).astype(np.float32)
        ndvi = (b8 - b4) / (b8 + b4 + 1e-6)
        ent_10m = np.exp(-((ndvi - 0.32) ** 2) / 0.05)

    # Mask already-labeled polygons so we suggest genuinely unlabeled hotspots
    labeled_mask = np.zeros((h, w), dtype=bool)
    for lbl_p in (data_dir / "manual_polygons.geojson", data_dir / "processed" / "web_labels.geojson"):
        if lbl_p.is_file():
            try:
                fc = json.loads(lbl_p.read_text(encoding="utf-8"))
                geoms = []
                for feat in fc.get("features") or []:
                    if feat.get("geometry"):
                        g_utm = shapely_transform(to_utm.transform, shape(feat["geometry"]))
                        if g_utm.geom_type in {"LineString", "MultiLineString"}:
                            g_utm = g_utm.buffer(15.0)
                        geoms.append((g_utm, 1))
                if geoms:
                    labeled_mask |= rasterize(geoms, out_shape=(h, w), transform=tr, fill=0, dtype="uint8") > 0
            except Exception:
                pass

    # Aggregate into 100x100 m cells (10x10 pixels)
    step = 10
    rows_100 = h // step
    cols_100 = w // step
    ent_crop = ent_10m[: rows_100 * step, : cols_100 * step].reshape(rows_100, step, cols_100, step)
    aoi_crop = aoi_mask[: rows_100 * step, : cols_100 * step].reshape(rows_100, step, cols_100, step)
    lbl_crop = labeled_mask[: rows_100 * step, : cols_100 * step].reshape(rows_100, step, cols_100, step)

    cell_aoi = aoi_crop.mean(axis=(1, 3)) >= 0.7
    cell_unlabeled = lbl_crop.mean(axis=(1, 3)) < 0.15
    valid_cells = cell_aoi & cell_unlabeled
    cell_ent = np.nanmean(ent_crop, axis=(1, 3))

    ys, xs = np.where(valid_cells)
    if ys.size == 0:
        return {"count": 0, "source": source_tag, "suggestions": []}

    scores = cell_ent[ys, xs]
    order = np.argsort(scores)[::-1]

    # Spatial stratification: max 1 suggestion per 1x1 km block in pass 1, then fill if < top_k
    suggestions: List[Dict[str, Any]] = []
    used_blocks: Dict[str, int] = {}
    for max_per_block in (1, 2):
        for idx in order:
            if len(suggestions) >= top_k:
                break
            r100, c100 = int(ys[idx]), int(xs[idx])
            r_px = r100 * step + step // 2
            c_px = c100 * step + step // 2
            ux, uy = tr * (c_px + 0.5, r_px + 0.5)
            bx = int(math.floor(ux / 1000.0))
            by = int(math.floor(uy / 1000.0))
            block_id = f"{bx}_{by}"
            if used_blocks.get(block_id, 0) >= max_per_block:
                continue
            # Avoid duplicates across pass 1 and pass 2
            if any(s["r100"] == r100 and s["c100"] == c100 for s in suggestions):
                continue
            used_blocks[block_id] = used_blocks.get(block_id, 0) + 1
            lng, lat = to_wgs.transform(ux, uy)
            zone = "Tây (A1/A4)" if lng < 105.52 else ("Trung tâm (A2)" if lng < 105.56 else "Đông (A3/A5)")
            suggestions.append(
                {
                    "id": f"al_{r100}_{c100}",
                    "lng": round(float(lng), 6),
                    "lat": round(float(lat), 6),
                    "entropy": round(float(scores[idx]), 4),
                    "block_id": block_id,
                    "zone": zone,
                    "r100": r100,
                    "c100": c100,
                }
            )
    for s in suggestions:
        s.pop("r100", None)
        s.pop("c100", None)

    return {"count": len(suggestions), "source": source_tag, "suggestions": suggestions}


def find_class_hotspots(
    data_dir: Path,
    class_id: int = 4,
    top_k: int = 12,
) -> Dict[str, Any]:
    """Find top-K cleanest 100x100m candidate locations inside AOI for a target class (cached in RAM)."""
    ref_tiff = _get_ref_tiff_path(data_dir)
    manifest_p = data_dir / "raw" / "cache" / "multiyear_manifest.json"
    if manifest_p.is_file():
        try:
            m = json.loads(manifest_p.read_text(encoding="utf-8"))
            s2_rel = m.get("by_year", {}).get("2025", {}).get("files", {}).get("s2_dry", {}).get("path")
            if s2_rel:
                cand = Path(s2_rel) if Path(s2_rel).is_absolute() else (data_dir.parent / s2_rel)
                if cand.is_file():
                    ref_tiff = cand
        except Exception:
            pass

    aoi_path = data_dir / "tram_chim_aoi.geojson"
    cache_key = (
        str(ref_tiff),
        ref_tiff.stat().st_mtime if ref_tiff.is_file() else 0.0,
        aoi_path.stat().st_mtime if aoi_path.is_file() else 0.0,
    )
    with _CACHE_LOCK:
        cached_hs = _CLASS_HOTSPOT_BASE_CACHE.get(cache_key)

    if cached_hs is None:
        with rasterio.open(ref_tiff) as src:
            tr = src.transform
            crs_str = str(src.crs or "EPSG:32648")
            h, w = src.height, src.width
            b3 = src.read(2).astype(np.float32)
            b4 = src.read(3).astype(np.float32)
            b8 = src.read(4).astype(np.float32)
            b11 = src.read(5).astype(np.float32) if src.count >= 5 else b8

        to_utm = Transformer.from_crs("EPSG:4326", crs_str, always_xy=True)
        to_wgs = Transformer.from_crs(crs_str, "EPSG:4326", always_xy=True)

        if aoi_path.is_file():
            aoi_fc = json.loads(aoi_path.read_text(encoding="utf-8"))
            aoi_raw = aoi_fc["features"][0]["geometry"] if aoi_fc.get("type") == "FeatureCollection" else aoi_fc
            aoi_utm = shapely_transform(to_utm.transform, shape(aoi_raw))
            aoi_mask = rasterize([(aoi_utm, 1)], out_shape=(h, w), transform=tr, fill=0, dtype="uint8") > 0
        else:
            aoi_mask = np.ones((h, w), dtype=bool)

        valid_px = aoi_mask & np.isfinite(b4) & np.isfinite(b8) & np.isfinite(b11) & (b4 > 0) & (b8 > 0)
        ndvi = (b8 - b4) / (b8 + b4 + 1e-6)
        mndwi = (b3 - b11) / (b3 + b11 + 1e-6)
        ndmi = (b8 - b11) / (b8 + b11 + 1e-6)

        probs_path = data_dir / "outputs" / "anchor_2026" / "probs_2025_stabilized.npy"
        probs_4 = None
        if probs_path.is_file():
            try:
                loaded_p = np.load(probs_path).astype(np.float32)
                if loaded_p.shape == (4, h, w):
                    probs_4 = loaded_p
            except Exception:
                probs_4 = None

        step = 10
        rows_100 = h // step
        cols_100 = w // step
        aoi_crop = aoi_mask[: rows_100 * step, : cols_100 * step].reshape(rows_100, step, cols_100, step)
        cell_aoi_ok = aoi_crop.mean(axis=(1, 3)) >= 0.7

        water_prob_bonus = (probs_4[2] * 1.4) if probs_4 is not None else 0.0
        raw_scores = {
            4: np.where(
                valid_px & (ndvi < 0.32) & (mndwi < 0.0),
                (b4 / 600.0) + (b11 / 1200.0) - np.maximum(0.0, ndvi) * 1.5,
                0.0,
            ),
            3: np.where(
                valid_px & ((mndwi > -0.26) | (probs_4[2] > 0.35 if probs_4 is not None else False)) & (ndvi < 0.24) & (b8 < 1450.0),
                np.maximum(0.0, (mndwi + 0.30) + (0.24 - ndvi) * 1.2 + water_prob_bonus),
                0.0,
            ),
            1: np.where(valid_px & (ndvi >= 0.48) & (ndmi >= 0.0) & (b3 <= 700.0), ndvi + ndmi, 0.0),
            2: np.where(valid_px & (ndvi >= 0.35) & (b8 >= 2000.0), ndvi + (b8 / 4000.0), 0.0),
        }
        top_by_class: Dict[int, List[Dict[str, Any]]] = {}
        for cid, score_10m in raw_scores.items():
            s_crop = score_10m[: rows_100 * step, : cols_100 * step].reshape(rows_100, step, cols_100, step)
            cell_score = np.nanpercentile(s_crop, 90, axis=(1, 3)) if cid in (3, 4) else np.nanmean(s_crop, axis=(1, 3))
            ys, xs = np.where(cell_aoi_ok & (cell_score > 0.05))
            if ys.size == 0:
                top_by_class[cid] = []
                continue
            scores = cell_score[ys, xs]
            order = np.argsort(scores)[::-1]
            cands: List[Dict[str, Any]] = []
            used_blocks: Dict[str, int] = {}
            for idx in order:
                if len(cands) >= 40:
                    break
                r100, c100 = int(ys[idx]), int(xs[idx])
                sub_block = np.nan_to_num(s_crop[r100, :, c100, :], nan=-1.0)
                dr, dc = np.unravel_index(int(np.argmax(sub_block)), (step, step))
                r_px = r100 * step + int(dr)
                c_px = c100 * step + int(dc)
                ux, uy = tr * (c_px + 0.5, r_px + 0.5)
                block_id = f"{int(math.floor(ux / 1000.0))}_{int(math.floor(uy / 1000.0))}"
                if used_blocks.get(block_id, 0) >= 1:
                    continue
                used_blocks[block_id] = 1
                lng, lat = to_wgs.transform(ux, uy)
                cands.append(
                    {
                        "id": f"cls{cid}_{r100}_{c100}",
                        "class_id": cid,
                        "class_name": CLASS_NAMES_4.get(cid, f"Lớp {cid}"),
                        "lng": round(float(lng), 6),
                        "lat": round(float(lat), 6),
                        "score": round(float(scores[idx]), 3),
                        "block_id": block_id,
                    }
                )
            top_by_class[cid] = cands

        cached_hs = {"top_by_class": top_by_class}
        with _CACHE_LOCK:
            if len(_CLASS_HOTSPOT_BASE_CACHE) >= 2:
                _CLASS_HOTSPOT_BASE_CACHE.clear()
            _CLASS_HOTSPOT_BASE_CACHE[cache_key] = cached_hs

    suggestions = (cached_hs["top_by_class"].get(int(class_id)) or [])[:top_k]
    return {"class_id": class_id, "count": len(suggestions), "suggestions": suggestions}


def compute_1km_block_stats(
    features: List[Dict[str, Any]],
    crs_utm: str = "EPSG:32648",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute per-class polygon count, 1x1 km block coverage, and labeled block GeoJSON overlay."""
    to_utm = Transformer.from_crs("EPSG:4326", crs_utm, always_xy=True)
    to_wgs = Transformer.from_crs(crs_utm, "EPSG:4326", always_xy=True)

    poly_counts = {cid: 0 for cid in range(1, 5)}
    blocks_by_class: Dict[int, set] = {cid: set() for cid in range(1, 5)}
    block_meta: Dict[Tuple[int, int], Dict[str, Any]] = {}

    for feat in features:
        props = feat.get("properties") or {}
        cid = int(props.get("class_id") or 0)
        if cid not in poly_counts or not feat.get("geometry"):
            continue
        g_utm = shapely_transform(to_utm.transform, shape(feat["geometry"]))
        if g_utm.is_empty:
            continue
        cx, cy = g_utm.centroid.x, g_utm.centroid.y
        bx = int(math.floor(cx / 1000.0))
        by = int(math.floor(cy / 1000.0))
        block_id = f"{bx}_{by}"
        poly_counts[cid] += 1
        blocks_by_class[cid].add(block_id)
        entry = block_meta.setdefault((bx, by), {"block_id": block_id, "classes": set(), "count": 0})
        entry["classes"].add(cid)
        entry["count"] += 1

    per_class = {}
    for cid in range(1, 5):
        n_poly = poly_counts[cid]
        n_blk = len(blocks_by_class[cid])
        per_class[str(cid)] = {
            "class_id": cid,
            "name": CLASS_NAMES_4[cid],
            "polygons": n_poly,
            "blocks_1km": n_blk,
            "meets_target": bool(n_poly >= 8 and n_blk >= 6),
        }

    block_features = []
    for (bx, by), meta in block_meta.items():
        utm_box = shapely_box(bx * 1000.0, by * 1000.0, (bx + 1) * 1000.0, (by + 1) * 1000.0)
        wgs_box = shapely_transform(to_wgs.transform, utm_box)
        block_features.append(
            {
                "type": "Feature",
                "properties": {
                    "block_id": meta["block_id"],
                    "classes": sorted(meta["classes"]),
                    "polygon_count": meta["count"],
                },
                "geometry": mapping(wgs_box),
            }
        )

    return per_class, {"type": "FeatureCollection", "features": block_features}


def rasterize_manual_polygons_to_train(
    data_dir: Path,
    features: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Reproject manual 4-class polygons to EPSG:32648, erode 1px for wide polygons (>=40m), and write 256x256 tiles."""
    ref_tiff = _get_ref_tiff_path(data_dir)
    with rasterio.open(ref_tiff) as src:
        tr = src.transform
        crs_str = str(src.crs or "EPSG:32648")
        h, w = src.height, src.width
        img_meta = src.meta.copy()
        img_desc = src.descriptions
        ref_arr = src.read()

    to_utm = Transformer.from_crs("EPSG:4326", crs_str, always_xy=True)

    shapes_to_burn: List[Tuple[Any, int]] = []
    eroded_count = 0
    for feat in features:
        props = feat.get("properties") or {}
        cid = int(props.get("class_id") or 0)
        if not (1 <= cid <= 4) or not feat.get("geometry"):
            continue
        g_utm = shapely_transform(to_utm.transform, shape(feat["geometry"]))
        if g_utm.is_empty:
            continue
        if not g_utm.is_valid:
            g_utm = g_utm.buffer(0)
        if g_utm.geom_type in {"LineString", "MultiLineString"}:
            buf_m = max(2.5, min(50.0, float(props.get("buffer_m") or 10.0)))
            g_burn = g_utm.buffer(buf_m)
        else:
            # Auto-erode 1 px (10 m inward) when polygon is wide enough (>= 40 m -> eroded area >= 400 m2)
            eroded = g_utm.buffer(-10.0)
            if eroded is not None and not eroded.is_empty and eroded.area >= 400.0:
                g_burn = eroded
                eroded_count += 1
            else:
                g_burn = g_utm
        if g_burn is not None and not g_burn.is_empty:
            shapes_to_burn.append((g_burn, cid))

    mask_2025 = rasterize(
        shapes_to_burn,
        out_shape=(h, w),
        transform=tr,
        fill=0,
        dtype="uint8",
        all_touched=False,
    )

    train_img_dir = data_dir / "train" / "images"
    train_msk_dir = data_dir / "train" / "masks"
    train_img_dir.mkdir(parents=True, exist_ok=True)
    train_msk_dir.mkdir(parents=True, exist_ok=True)

    out_mask_path = train_msk_dir / "mask_2025.tif"
    msk_meta = img_meta.copy()
    msk_meta.update({"count": 1, "dtype": "uint8", "nodata": 255})
    with rasterio.open(out_mask_path, "w", **msk_meta) as mdst:
        mdst.write(mask_2025, 1)

    for old_f in list(train_img_dir.glob("web_2025_patch_*.tif")) + list(train_msk_dir.glob("web_2025_patch_*.tif")):
        old_f.unlink(missing_ok=True)

    patch_size = 256
    stride = 256
    y_starts = list(range(0, max(1, h - patch_size + 1), stride))
    if h >= patch_size and y_starts[-1] + patch_size < h:
        y_starts.append(h - patch_size)
    x_starts = list(range(0, max(1, w - patch_size + 1), stride))
    if w >= patch_size and x_starts[-1] + patch_size < w:
        x_starts.append(w - patch_size)

    tiles_written = 0
    for y in y_starts:
        for x in x_starts:
            win = Window(x, y, patch_size, patch_size)
            m_patch = mask_2025[y : y + patch_size, x : x + patch_size]
            if int(((m_patch >= 1) & (m_patch <= 4)).sum()) == 0:
                continue
            i_patch = ref_arr[:, y : y + patch_size, x : x + patch_size]
            w_tr = window_transform(win, tr)
            name = f"web_2025_patch_{y}_{x}.tif"

            im_m = img_meta.copy()
            im_m.update({"height": patch_size, "width": patch_size, "transform": w_tr})
            with rasterio.open(train_img_dir / name, "w", **im_m) as idst:
                idst.write(i_patch)
                if img_desc:
                    idst.descriptions = img_desc

            mm_m = msk_meta.copy()
            mm_m.update({"height": patch_size, "width": patch_size, "transform": w_tr})
            with rasterio.open(train_msk_dir / name, "w", **mm_m) as mdst:
                mdst.write(m_patch, 1)
            tiles_written += 1

    class_pixels = {str(cid): int((mask_2025 == cid).sum()) for cid in range(1, 5)}
    return {
        "mask_path": str(out_mask_path),
        "tiles_written": tiles_written,
        "eroded_polygons": eroded_count,
        "class_pixels": class_pixels,
    }


def compute_disagreement_superpixels(
    data_dir: Path,
    top_k: int = 30,
) -> Dict[str, Any]:
    """Compare LightGBM/RF vs U-Net on 2026 and return top-K highest disagreement/entropy SLIC superpixels with GeoJSON polygons."""
    manifest_p = data_dir / "raw" / "cache" / "multiyear_manifest.json"
    s2_dry_p = None
    s2_flood_p = None
    base_root = data_dir.parent
    if manifest_p.is_file():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        y26 = (manifest.get("by_year") or {}).get("2026", {}).get("files") or {}
        if y26.get("s2_dry", {}).get("path"):
            p_d = Path(y26["s2_dry"]["path"])
            s2_dry_p = p_d if p_d.is_absolute() else (base_root / p_d)
        if y26.get("s2_flood", {}).get("path"):
            p_f = Path(y26["s2_flood"]["path"])
            s2_flood_p = p_f if p_f.is_absolute() else (base_root / p_f)
    if s2_dry_p is None or not s2_dry_p.is_file():
        s2_dry_p = _get_ref_tiff_path(data_dir)

    p_gbdt_path = data_dir / "outputs" / "anchor_2026" / "p_gbdt_2026.npy"
    p_unet_path = data_dir / "outputs" / "anchor_2026" / "p_unet_2026.npy"
    dry_mt = s2_dry_p.stat().st_mtime if s2_dry_p.is_file() else 0.0
    flood_mt = s2_flood_p.stat().st_mtime if s2_flood_p is not None and s2_flood_p.is_file() else 0.0
    gbdt_mt = p_gbdt_path.stat().st_mtime if p_gbdt_path.is_file() else 0.0
    unet_mt = p_unet_path.stat().st_mtime if p_unet_path.is_file() else 0.0
    aoi_path = data_dir / "tram_chim_aoi.geojson"
    aoi_mt = aoi_path.stat().st_mtime if aoi_path.is_file() else 0.0
    base_key = (str(s2_dry_p), dry_mt, flood_mt, gbdt_mt, unet_mt, aoi_mt)

    with _CACHE_LOCK:
        base = _DISAGREEMENT_BASE_CACHE.get(base_key)

    if base is None:
        with rasterio.open(s2_dry_p) as src:
            tr = src.transform
            crs_str = str(src.crs or "EPSG:32648")
            h, w = src.height, src.width
            b3 = src.read(2).astype(np.float32)
            b4 = src.read(3).astype(np.float32)
            b8 = src.read(4).astype(np.float32)
            b11 = src.read(5).astype(np.float32) if src.count >= 5 else b8

        if s2_flood_p is not None and s2_flood_p.is_file():
            with rasterio.open(s2_flood_p) as fsrc:
                if fsrc.shape == (h, w):
                    f_b3 = fsrc.read(2).astype(np.float32)
                    f_b8 = fsrc.read(4).astype(np.float32)
                else:
                    f_b3, f_b8 = b3, b8
        else:
            f_b3, f_b8 = b3, b8

        to_utm_init = Transformer.from_crs("EPSG:4326", crs_str, always_xy=True)
        if aoi_path.is_file():
            aoi_fc = json.loads(aoi_path.read_text(encoding="utf-8"))
            aoi_raw = aoi_fc["features"][0]["geometry"] if aoi_fc.get("type") == "FeatureCollection" else aoi_fc
            aoi_utm = shapely_transform(to_utm_init.transform, shape(aoi_raw))
            aoi_mask = rasterize([(aoi_utm, 1)], out_shape=(h, w), transform=tr, fill=0, dtype="uint8") > 0
        else:
            aoi_mask = np.ones((h, w), dtype=bool)

        valid_px = aoi_mask & np.isfinite(b8) & (b8 > -100.0) & (b4 > -100.0)

        def _rnorm(band: np.ndarray) -> np.ndarray:
            vals = band[valid_px & np.isfinite(band)]
            if vals.size == 0:
                return np.zeros((h, w), dtype=np.float32)
            lo, hi = np.percentile(vals, [2.0, 98.0])
            return np.clip((band - lo) / max(1e-6, hi - lo), 0.0, 1.0).astype(np.float32)

        slic_stack = np.stack([_rnorm(b8), _rnorm(b4), _rnorm(b3), _rnorm(b11), _rnorm(f_b8), _rnorm(f_b3)], axis=-1)
        n_segments = max(1600, int((h * w) / 25))
        segments = slic(
            slic_stack,
            n_segments=n_segments,
            compactness=0.15,
            sigma=0.8,
            max_num_iter=6,
            channel_axis=-1,
            start_label=1,
        )
        segments = np.where(valid_px, segments, 0).astype(np.int32)

        source_tag = "lgbm_rf_vs_unet_2026"
        if p_gbdt_path.is_file() and p_unet_path.is_file():
            p_gbdt = np.load(p_gbdt_path).astype(np.float32)
            p_unet = np.load(p_unet_path).astype(np.float32)
        else:
            source_tag = "spectral_proxy_fallback"
            ndvi = np.clip((b8 - b4) / (b8 + b4 + 1e-6), -1.0, 1.0)
            p1 = np.clip((ndvi - 0.35) / 0.35, 0.05, 0.90)
            p2 = np.clip(1.0 - np.abs(ndvi - 0.42) * 2.2, 0.05, 0.90)
            p3 = np.clip((0.15 - ndvi) * 2.0, 0.02, 0.85)
            p4 = np.full_like(ndvi, 0.08)
            p_gbdt = np.stack([p1, p2, p3, p4], axis=0)
            p_gbdt /= np.maximum(p_gbdt.sum(axis=0, keepdims=True), 1e-6)
            p_unet = p_gbdt.copy()
            p_unet[0], p_unet[1] = p_gbdt[0] * 0.85 + 0.08, p_gbdt[1] * 0.85 + 0.08
            p_unet /= np.maximum(p_unet.sum(axis=0, keepdims=True), 1e-6)

        seg_flat = segments.ravel()
        max_sid = int(seg_flat.max())
        counts_all = np.bincount(seg_flat, minlength=max_sid + 1)
        denom = np.maximum(counts_all, 1)
        gbdt_all_means = np.zeros((4, max_sid + 1), dtype=np.float32)
        unet_all_means = np.zeros((4, max_sid + 1), dtype=np.float32)
        for c_idx in range(4):
            g_sums = np.bincount(seg_flat, weights=np.nan_to_num(p_gbdt[c_idx].ravel(), nan=0.0), minlength=max_sid + 1)
            u_sums = np.bincount(seg_flat, weights=np.nan_to_num(p_unet[c_idx].ravel(), nan=0.0), minlength=max_sid + 1)
            gbdt_all_means[c_idx] = g_sums / denom
            unet_all_means[c_idx] = u_sums / denom

        base = {
            "segments": segments,
            "seg_flat": seg_flat,
            "max_sid": max_sid,
            "counts_all": counts_all,
            "gbdt_all_means": gbdt_all_means,
            "unet_all_means": unet_all_means,
            "tr": tr,
            "crs_str": crs_str,
            "h": h,
            "w": w,
            "source_tag": source_tag,
        }
        with _CACHE_LOCK:
            if len(_DISAGREEMENT_BASE_CACHE) >= 2:
                _DISAGREEMENT_BASE_CACHE.clear()
            _DISAGREEMENT_BASE_CACHE[base_key] = base

    segments = base["segments"]
    seg_flat = base["seg_flat"]
    max_sid = base["max_sid"]
    counts_all = base["counts_all"]
    tr = base["tr"]
    crs_str = base["crs_str"]
    h = base["h"]
    w = base["w"]
    source_tag = base["source_tag"]

    to_utm = Transformer.from_crs("EPSG:4326", crs_str, always_xy=True)
    to_wgs = Transformer.from_crs(crs_str, "EPSG:4326", always_xy=True)

    # Mask already-labeled polygons fresh on each call so newly confirmed regions are excluded immediately
    labeled_mask = np.zeros((h, w), dtype=bool)
    for lbl_p in (data_dir / "manual_polygons.geojson", data_dir / "processed" / "web_labels.geojson"):
        if lbl_p.is_file():
            try:
                fc = json.loads(lbl_p.read_text(encoding="utf-8"))
                geoms = []
                for feat in fc.get("features") or []:
                    if feat.get("geometry"):
                        g_utm = shapely_transform(to_utm.transform, shape(feat["geometry"]))
                        if g_utm.geom_type in {"LineString", "MultiLineString"}:
                            g_utm = g_utm.buffer(15.0)
                        geoms.append((g_utm, 1))
                if geoms:
                    labeled_mask |= rasterize(geoms, out_shape=(h, w), transform=tr, fill=0, dtype="uint8") > 0
            except Exception:
                pass

    lbl_counts = np.bincount(seg_flat, weights=labeled_mask.ravel().astype(np.float32), minlength=max_sid + 1)
    kept_sids = np.where((np.arange(max_sid + 1) > 0) & (counts_all >= 4) & ((lbl_counts / np.maximum(counts_all, 1)) < 0.20))[0]

    if kept_sids.size == 0:
        return {"count": 0, "source": source_tag, "items": []}

    gbdt_means = base["gbdt_all_means"][:, kept_sids]
    unet_means = base["unet_all_means"][:, kept_sids]

    p_ens = 0.5 * (gbdt_means + unet_means)
    p_ens_clip = np.clip(p_ens, 1e-6, 1.0)
    entropy = -np.sum(p_ens_clip * np.log(p_ens_clip), axis=0)
    tv_disagree = 0.5 * np.sum(np.abs(gbdt_means - unet_means), axis=0)
    gbdt_cls = 1 + np.argmax(gbdt_means, axis=0)
    unet_cls = 1 + np.argmax(unet_means, axis=0)
    cls_diff = (gbdt_cls != unet_cls).astype(np.float32)

    is_mel_grass = ((gbdt_cls == 1) & (unet_cls == 2)) | ((gbdt_cls == 2) & (unet_cls == 1)) | ((p_ens[0] >= 0.20) & (p_ens[1] >= 0.20))
    scores = (tv_disagree + 0.35 * cls_diff + 0.55 * entropy) * np.where(is_mel_grass, 1.45, 1.0)

    order = np.argsort(scores)[::-1]
    top_indices = order[: max(top_k * 2, top_k)]
    selected_sids = {int(kept_sids[idx]): int(idx) for idx in top_indices}

    # Extract vector boundaries for top candidates in one pass
    cand_mask = np.isin(segments, list(selected_sids.keys()))
    geom_by_sid: Dict[int, Any] = {}
    for geom_dict, val in rasterio_shapes(segments.astype(np.int32), mask=cand_mask, transform=tr):
        sid = int(val)
        if sid not in selected_sids:
            continue
        poly = shape(geom_dict)
        if sid not in geom_by_sid or poly.area > geom_by_sid[sid].area:
            geom_by_sid[sid] = poly

    items: List[Dict[str, Any]] = []
    for idx in top_indices:
        if len(items) >= top_k:
            break
        sid = int(kept_sids[idx])
        poly_utm = geom_by_sid.get(sid)
        if poly_utm is None or poly_utm.is_empty:
            continue
        poly_simp = poly_utm.simplify(4.0, preserve_topology=True)
        if poly_simp.is_empty or poly_simp.geom_type not in {"Polygon", "MultiPolygon"}:
            poly_simp = poly_utm
        if poly_simp.geom_type == "MultiPolygon":
            poly_simp = max(poly_simp.geoms, key=lambda g: g.area)
        poly_wgs = shapely_transform(to_wgs.transform, poly_simp)
        cent = poly_wgs.centroid
        ux, uy = poly_utm.centroid.x, poly_utm.centroid.y
        block_id = f"{int(math.floor(ux / 1000.0))}_{int(math.floor(uy / 1000.0))}"
        lng, lat = float(cent.x), float(cent.y)
        zone = "Tây (A1/A4)" if lng < 105.52 else ("Trung tâm (A2)" if lng < 105.56 else "Đông (A3/A5)")
        g_cid = int(gbdt_cls[idx])
        u_cid = int(unet_cls[idx])
        items.append(
            {
                "id": f"disagree_{sid}",
                "sid": sid,
                "lng": round(lng, 6),
                "lat": round(lat, 6),
                "area_m2": round(float(poly_utm.area), 1),
                "disagreement_score": round(float(scores[idx]), 4),
                "entropy": round(float(entropy[idx]), 4),
                "gbdt_class": g_cid,
                "gbdt_class_name": CLASS_NAMES_4.get(g_cid, str(g_cid)),
                "unet_class": u_cid,
                "unet_class_name": CLASS_NAMES_4.get(u_cid, str(u_cid)),
                "is_melaleuca_grass_overlap": bool(is_mel_grass[idx]),
                "zone": zone,
                "block_id": block_id,
                "geometry": mapping(poly_wgs),
            }
        )

    return {"count": len(items), "source": source_tag, "items": items}


def _load_inspect_cache(data_dir: Path) -> Dict[str, Any]:
    """Load Sentinel-2 bands and cached 4-class ensemble probabilities into FastAPI RAM for <20ms inspect."""
    ref_tiff = _get_ref_tiff_path(data_dir)
    probs_path = data_dir / "outputs" / "anchor_2026" / "probs_2025_stabilized.npy"
    ref_mt = ref_tiff.stat().st_mtime if ref_tiff.is_file() else 0.0
    prb_mt = probs_path.stat().st_mtime if probs_path.is_file() else 0.0
    key = (str(data_dir.resolve()), ref_mt, prb_mt)
    with _CACHE_LOCK:
        cached = _INSPECT_CACHE.get(key)
        if cached is not None:
            return cached

        with rasterio.open(ref_tiff) as src:
            tr = src.transform
            crs_str = str(src.crs or "EPSG:32648")
            h, w = src.height, src.width
            bounds = tuple(src.bounds)
            b3 = src.read(2).astype(np.float32)
            b4 = src.read(3).astype(np.float32)
            b8 = src.read(4).astype(np.float32)
            b11 = src.read(5).astype(np.float32) if src.count >= 5 else b8

        probs = None
        if probs_path.is_file():
            try:
                loaded_p = np.load(probs_path).astype(np.float32)
                if loaded_p.shape == (4, h, w):
                    probs = loaded_p
            except Exception:
                probs = None

        entry = {
            "b3": b3,
            "b4": b4,
            "b8": b8,
            "b11": b11,
            "probs": probs,
            "transform": tr,
            "crs": crs_str,
            "height": h,
            "width": w,
            "bounds": bounds,
            "to_utm": Transformer.from_crs("EPSG:4326", crs_str, always_xy=True),
        }
        if len(_INSPECT_CACHE) >= 2:
            _INSPECT_CACHE.clear()
        _INSPECT_CACHE[key] = entry
        return entry


def _gauss_score(val: float, center: float, sigma: float) -> float:
    return math.exp(-((val - center) ** 2) / (2.0 * max(1e-6, sigma) ** 2))


def run_fast_inspect_label(
    data_dir: Path,
    geometry: Dict[str, Any],
    buffer_m: Optional[float] = None,
    selected_class_id: Optional[int] = None,
) -> Dict[str, Any]:
    """In-process spectral + ensemble inspection for Mini QGIS polygons/lines/points (< 25 ms)."""
    raw_geom = shape(geometry)
    if raw_geom is None or raw_geom.is_empty:
        raise ValueError("Hình học gửi kiểm tra bị rỗng.")

    cache = _load_inspect_cache(data_dir)
    tr = cache["transform"]
    h, w = cache["height"], cache["width"]
    left, bottom, right, top = cache["bounds"]
    utm_geom = shapely_transform(cache["to_utm"].transform, raw_geom)

    is_line = False
    if utm_geom.geom_type in {"LineString", "MultiLineString"}:
        is_line = True
        resolved_geom = utm_geom.buffer(max(5.0, float(buffer_m or 10.0)))
    elif utm_geom.geom_type in {"Point", "MultiPoint"}:
        resolved_geom = utm_geom.buffer(max(12.0, float(buffer_m or 15.0)))
    else:
        resolved_geom = utm_geom

    if resolved_geom is None or resolved_geom.is_empty:
        raise ValueError("Không thể tạo vùng đệm kiểm tra cho hình vừa vẽ.")

    minx, miny, maxx, maxy = resolved_geom.bounds
    ix0, iy0 = max(float(left), float(minx)), max(float(bottom), float(miny))
    ix1, iy1 = min(float(right), float(maxx)), min(float(top), float(maxy))
    if ix1 <= ix0 or iy1 <= iy0:
        raise ValueError("Vùng vừa vẽ nằm ngoài phạm vi ảnh Sentinel-2 VQG Tràm Chim.")

    r0, c0 = raster_rowcol(tr, ix0, iy1, op=math.floor)
    r1, c1 = raster_rowcol(tr, ix1, iy0, op=math.ceil)
    r0 = max(0, min(h - 1, int(r0)))
    r1 = max(r0 + 1, min(h, int(r1)))
    c0 = max(0, min(w - 1, int(c0)))
    c1 = max(c0 + 1, min(w, int(c1)))

    win = Window(c0, r0, c1 - c0, r1 - r0)
    win_tr = window_transform(win, tr)
    inside = (
        rasterize(
            [(resolved_geom, 1)],
            out_shape=(r1 - r0, c1 - c0),
            transform=win_tr,
            fill=0,
            dtype="uint8",
            all_touched=True,
        )
        > 0
    )

    b3_w = cache["b3"][r0:r1, c0:c1]
    b4_w = cache["b4"][r0:r1, c0:c1]
    b8_w = cache["b8"][r0:r1, c0:c1]
    b11_w = cache["b11"][r0:r1, c0:c1]
    valid_w = np.isfinite(b3_w) & np.isfinite(b4_w) & np.isfinite(b8_w) & np.isfinite(b11_w) & ((b3_w + b4_w + b8_w) > 0)
    sel = inside & valid_w
    px_count = int(sel.sum())
    if px_count == 0:
        raise ValueError("Vùng/điểm vừa chọn nằm ngoài ranh giới VQG Tràm Chim — vui lòng chấm hoặc khoanh bên trong ranh giới Vườn.")

    b3 = b3_w[sel]
    b4 = b4_w[sel]
    b8 = b8_w[sel]
    b11 = b11_w[sel]
    ndvi = (b8 - b4) / (b8 + b4 + 1e-6)
    mndwi = (b3 - b11) / (b3 + b11 + 1e-6)
    ndmi = (b8 - b11) / (b8 + b11 + 1e-6)

    mean_ndvi = float(np.nanmean(ndvi))
    std_ndvi = float(np.nanstd(ndvi)) if px_count >= 2 else 0.0
    mean_mndwi = float(np.nanmean(mndwi))
    mean_ndmi = float(np.nanmean(ndmi))
    mean_b3 = float(np.nanmean(b3))
    mean_b4 = float(np.nanmean(b4))
    mean_b8 = float(np.nanmean(b8))
    std_b8 = float(np.nanstd(b8)) if px_count >= 2 else 0.0
    mean_b11 = float(np.nanmean(b11))
    rel_tex = std_b8 / max(1.0, mean_b8)

    raw = {
        1: max(
            0.05,
            0.70
            + 2.4 * _gauss_score(mean_ndvi, 0.57, 0.14)
            + 1.6 * _gauss_score(mean_b8, 2250.0, 620.0)
            + 1.3 * _gauss_score(mean_b3, 520.0, 140.0)
            + (0.55 if rel_tex >= 0.055 else -0.10)
            - (2.5 if mean_ndvi < 0.34 or mean_mndwi > 0.05 else 0.0),
        ),
        2: max(
            0.05,
            0.55
            + 2.2 * _gauss_score(mean_ndvi, 0.45, 0.18)
            + 1.6 * _gauss_score(mean_b8, 2400.0, 850.0)
            + 1.0 * _gauss_score(mean_b3, 710.0, 200.0)
            + (0.45 if rel_tex < 0.09 else -0.10)
            - (2.0 if mean_ndvi < 0.18 or mean_mndwi > 0.05 else 0.0),
        ),
        3: max(
            0.05,
            0.45
            + 2.6 * _gauss_score(mean_mndwi, 0.22, 0.22)
            + 2.0 * _gauss_score(mean_ndvi, -0.05, 0.18)
            + 1.2 * _gauss_score(mean_b8, 450.0, 380.0)
            + (0.9 if is_line and mean_mndwi > -0.12 else 0.0)
            - (2.0 if mean_ndvi >= 0.35 and mean_mndwi < -0.15 else 0.0),
        ),
        4: max(
            0.05,
            0.45
            + 2.2 * _gauss_score(mean_ndvi, 0.14, 0.12)
            + 1.5 * _gauss_score(mean_mndwi, -0.22, 0.15)
            + 1.1 * _gauss_score(mean_b4, 980.0, 380.0)
            + (1.0 if is_line and mean_mndwi <= -0.12 else 0.0)
            - (1.8 if mean_ndvi >= 0.35 or mean_mndwi >= -0.02 else 0.0),
        ),
    }
    reasons = {
        1: f"NDVI={mean_ndvi:.2f}, NIR B8={mean_b8:.0f}, B3={mean_b3:.0f} (tán tràm sẫm, nhám)",
        2: f"NDVI={mean_ndvi:.2f}, NIR B8={mean_b8:.0f} (thảm cỏ ngập nước / thủy sinh)",
        3: f"MNDWI={mean_mndwi:.2f}, NDVI={mean_ndvi:.2f}, B8={mean_b8:.0f} (mặt nước)",
        4: (
            f"Dạng tuyến / phản xạ sáng B4={mean_b4:.0f}, NDVI={mean_ndvi:.2f} (đất trống / đê kênh)"
            if is_line or mean_b4 >= 1000.0
            else f"NDVI={mean_ndvi:.2f} thấp, khô MNDWI={mean_mndwi:.2f} (đất trống / đê kênh)"
        ),
    }
    exps = {k: math.exp(v * 1.45) for k, v in raw.items()}
    exps_sum = sum(exps.values()) or 1.0
    spectral_probs = {k: exps[k] / exps_sum for k in raw}

    ens_probs_map: Optional[Dict[int, float]] = None
    model_used = "spectral_rules_ram"
    if cache["probs"] is not None:
        p_win = cache["probs"][:, r0:r1, c0:c1]
        raw_u = {c: float(np.nanmean(p_win[c - 1][sel])) for c in range(1, 5)}
        u_sum = sum(raw_u.values())
        if u_sum > 1e-6:
            ens_probs_map = {c: raw_u[c] / u_sum for c in range(1, 5)}
            model_used = "ensemble_anchor2026_ram"

    combined = {
        c: (0.50 * spectral_probs[c] + 0.50 * ens_probs_map[c]) if ens_probs_map is not None else spectral_probs[c]
        for c in range(1, 5)
    }
    comb_sum = sum(combined.values()) or 1.0
    combined = {c: combined[c] / comb_sum for c in range(1, 5)}
    ranked = sorted(combined.items(), key=lambda kv: kv[1], reverse=True)

    suggestions = [
        {
            "class_id": cid,
            "class_name": CLASS_NAMES_4[cid],
            "confidence": round(prob * 100.0, 1),
            "spectral_pct": round(spectral_probs[cid] * 100.0, 1),
            "unet_pct": round(ens_probs_map[cid] * 100.0, 1) if ens_probs_map is not None else None,
            "reason": reasons[cid],
        }
        for cid, prob in ranked[:3]
    ]

    area_m2 = round(float(resolved_geom.area), 1)
    top1 = suggestions[0]
    top2 = suggestions[1] if len(suggestions) > 1 else None
    is_small = (not is_line and area_m2 < 400.0) or px_count < 4
    is_noisy = px_count >= 4 and std_ndvi > 0.17
    is_mixed_pixel = bool(is_small or is_noisy)

    if is_small:
        mixed_msg = (
            f"Cảnh báo Điểm ảnh lai: vùng chỉ {area_m2:.0f} m² ({px_count} pixel 10m < 400 m²). "
            "Hãy kéo rộng hơn hoặc dùng công cụ Đường nếu là kênh/đê hẹp."
        )
    elif is_noisy:
        mixed_msg = (
            f"Vùng khoanh chứa nhiều màu pha tạp (std NDVI={std_ndvi:.2f}). "
            "Nên thu gọn đa giác vào phần lõi đồng nhất nhất."
        )
    else:
        mixed_msg = None

    verdict = "uncertain"
    if selected_class_id is not None and 1 <= int(selected_class_id) <= 4:
        sel_id = int(selected_class_id)
        sel_conf = combined.get(sel_id, 0.0) * 100.0
        if sel_id == top1["class_id"] and (not top2 or (top1["confidence"] - top2["confidence"]) >= 12.0):
            verdict = "match"
        elif sel_id != top1["class_id"] and (top1["confidence"] - sel_conf) >= 18.0:
            verdict = "mismatch"
    elif top1["confidence"] >= 48.0 and (not top2 or (top1["confidence"] - top2["confidence"]) >= 12.0):
        verdict = "match"

    summary_vi = f"Giống nhất [{top1['class_id']}: {top1['class_name']}] ({top1['confidence']}%) — {top1['reason']}"
    if verdict == "uncertain" and top2:
        summary_vi += f" | Cũng gần giống [{top2['class_id']}: {top2['class_name']}] ({top2['confidence']}%)"

    return {
        "status": "Success",
        "area_m2": area_m2,
        "pixels_10m": px_count,
        "is_line": is_line,
        "is_mixed_pixel": is_mixed_pixel,
        "mixed_pixel_message": mixed_msg,
        "verdict": verdict,
        "suggested_class_id": int(top1["class_id"]),
        "suggestions": suggestions,
        "summary_vi": summary_vi,
        "model": model_used,
        "stats": {
            "mean_ndvi": round(mean_ndvi, 3),
            "std_ndvi": round(std_ndvi, 3),
            "mean_mndwi": round(mean_mndwi, 3),
            "mean_ndmi": round(mean_ndmi, 3),
            "mean_b3": round(mean_b3, 1),
            "mean_b4": round(mean_b4, 1),
            "mean_b8": round(mean_b8, 1),
            "mean_b11": round(mean_b11, 1),
            "std_b8": round(std_b8, 1),
        },
    }


def warm_fast_labeling_caches(data_dir: Path) -> None:
    """Warm heavy raster & superpixel caches in a background startup thread so first user clicks are instant."""
    for fn in (
        lambda: _load_magic_wand_cache(data_dir),
        lambda: _load_inspect_cache(data_dir),
        lambda: find_class_hotspots(data_dir, class_id=4, top_k=12),
        lambda: compute_disagreement_superpixels(data_dir, top_k=30),
    ):
        try:
            fn()
        except Exception:
            pass


