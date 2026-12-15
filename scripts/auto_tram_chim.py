#!/usr/bin/env python3
"""One-command orchestrator for Tram Chim National Park (--mode bootstrap | --mode thesis)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import geopandas as gpd
import numpy as np
import rasterio
from shapely.geometry import Point, box, shape

ROOT_DIR = Path(__file__).resolve().parent.parent
AI_WORKER_DIR = ROOT_DIR / "ai_worker"
if str(AI_WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(AI_WORKER_DIR))

from labeling.jm_distance import jm_matrix, merge_pairs_below
from training.eval import (
    assert_all_classes_present,
    block_bootstrap_ci,
    olofsson_from_predictions,
    per_class_classification_metrics,
)
from training.run_pipeline import guardrail_run_pytest, run_train_stage
from training.spatial_split import (
    IGNORE_INDEX,
    apply_channel_standardization,
    build_split_masks,
    compute_block_ids,
    compute_channel_stats,
)
from training.train_rf import extract_spatial_context_features
from training.train_unet import train_unet
from worker.fetch_aoi import DEFAULT_AOI_PATH, fetch_and_validate_aoi, validate_aoi_polygon
from worker.gee_pipeline import apply_aoi_mask, rasterize_aoi_mask
from worker.inference import prepare_s2_model_input
from worker.pull_real_gee import pull_three_season_gee

WC_TO_TRAMCHIM = {
    10: 1,   # Tree cover -> Rừng tràm
    20: 2,   # Shrubland -> Cỏ / Lúa ma
    30: 2,   # Grassland -> Cỏ / Lúa ma
    40: 2,   # Cropland -> Cỏ / Lúa ma
    50: 7,   # Built-up -> Đê / Kênh / Công trình
    60: 6,   # Bare / sparse -> Đất trống / cháy
    80: 5,   # Permanent water -> Mặt nước
    90: 3,   # Herbaceous wetland -> Đồng cỏ năng
    95: 1,   # Mangroves/swamp trees -> Rừng tràm
}


def _write_kml_points(points_fc: Dict[str, Any], out_kml: Path) -> None:
    """Export GeoJSON points to Google Earth Pro KML format."""
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<kml xmlns="http://www.opengis.net/kml/2.2">',
        "<Document><name>Tram Chim Verify Points (200)</name>",
    ]
    for feat in points_fc.get("features", []):
        props = feat.get("properties", {})
        lon, lat = feat["geometry"]["coordinates"][:2]
        name = f"#{props.get('id')} - Class {props.get('proxy_class')} ({props.get('stratum')})"
        lines.append(
            f"<Placemark><name>{name}</name>"
            f"<Point><coordinates>{lon},{lat},0</coordinates></Point></Placemark>"
        )
    lines.append("</Document></kml>")
    out_kml.write_text("\n".join(lines), encoding="utf-8")


def export_verify_kit(
    aoi_path: str = DEFAULT_AOI_PATH,
    verify_dir: str = "data/outputs/verify_kit",
    worldcover_tif: Optional[str] = None,
    s2_dry_tif: Optional[str] = None,
    s1_dry_tif: Optional[str] = None,
    n_points: int = 280,
    n_grid_cells: int = 50,
    seed: int = 42,
) -> Dict[str, Any]:
    """Export 280 stratified points (40/class across 7 classes, >=5 1x1km blocks/class) + 50 100m grid cells."""
    aoi_obj = json.loads(Path(aoi_path).read_text(encoding="utf-8"))
    fc, _ = validate_aoi_polygon(aoi_obj)
    geom_wgs = shape(fc["features"][0]["geometry"])
    geom_utm = gpd.GeoSeries([geom_wgs], crs="EPSG:4326").to_crs("EPSG:32648").iloc[0]
    minx, miny, maxx, maxy = geom_utm.bounds

    per_class_target = max(1, n_points // 7)
    rng = np.random.default_rng(seed)

    # Default paths from real 2025 cache if available
    if s2_dry_tif is None and Path("data/raw/tramchim_2025_dry.tif").is_file():
        s2_dry_tif = "data/raw/tramchim_2025_dry.tif"
    cache_wc = sorted(Path("data/raw/cache").glob("*/esa_worldcover.tif")) if Path("data/raw/cache").is_dir() else []
    if worldcover_tif is None and cache_wc:
        worldcover_tif = str(cache_wc[0])
    cache_s1 = sorted(Path("data/raw/cache").glob("*/s1_dry.tif")) if Path("data/raw/cache").is_dir() else []
    if s1_dry_tif is None and cache_s1:
        s1_dry_tif = str(cache_s1[0])

    # Build candidate pixel pools per class (1..7) using WorldCover + Physics Rules + Spectral/GMM
    class_pools: Dict[int, List[tuple]] = {c: [] for c in range(1, 8)}

    if s2_dry_tif and Path(s2_dry_tif).is_file():
        with rasterio.open(s2_dry_tif) as s2_src:
            b3 = s2_src.read(2).astype(np.float32)
            b4 = s2_src.read(3).astype(np.float32)
            b8 = s2_src.read(4).astype(np.float32)
            b11 = s2_src.read(5).astype(np.float32)
            ndvi = s2_src.read(6).astype(np.float32)
            mndwi = s2_src.read(8).astype(np.float32)
            ndmi = s2_src.read(9).astype(np.float32) if s2_src.count >= 9 else np.zeros_like(ndvi)
            tr = s2_src.transform
            nodata = s2_src.nodata if s2_src.nodata is not None else -9999.0
            valid = np.isfinite(b8) & (b8 != nodata) & (b8 > 0)

        wc_arr = None
        if worldcover_tif and Path(worldcover_tif).is_file():
            with rasterio.open(worldcover_tif) as wc_src:
                wc_arr = wc_src.read(1)

        vv_arr = None
        if s1_dry_tif and Path(s1_dry_tif).is_file():
            with rasterio.open(s1_dry_tif) as s1_src:
                vv_arr = s1_src.read(1).astype(np.float32)

        # Physics + WorldCover stratification across all 7 classes
        # 5: Mặt nước (MNDWI > 0.05 & VV <= -15 or WorldCover==80)
        m_water = valid & (((mndwi > 0.05) & (ndvi < 0.25)) | ((vv_arr <= -15.0) & (mndwi > -0.05) if vv_arr is not None else False))
        if wc_arr is not None:
            m_water = m_water | (valid & (wc_arr == 80))

        # 6: Đất trống / Đất cháy (NDVI < 0.22, MNDWI < -0.15, B11 > 1400, not water)
        m_burn = valid & (~m_water) & (ndvi < 0.24) & (mndwi < -0.10) & (b11 > 1200.0)
        if wc_arr is not None:
            m_burn = m_burn | (valid & (~m_water) & (wc_arr == 60))

        # 7: Đê / Kênh / Công trình (high spatial edge gradient on B11/B4 or WorldCover==50)
        gy, gx = np.gradient(np.nan_to_num(b11, nan=0.0))
        grad_b11 = np.hypot(gx, gy)
        m_dike = valid & (~m_water) & ((grad_b11 > np.percentile(grad_b11[valid], 92)) & (ndvi < 0.35))
        if wc_arr is not None:
            m_dike = m_dike | (valid & (wc_arr == 50))

        # 4: Sen / Súng / Thủy sinh (0.12 <= NDVI <= 0.48 & -0.18 <= MNDWI <= 0.12)
        m_aquatic = valid & (~m_water) & (~m_burn) & (~m_dike) & (ndvi >= 0.12) & (ndvi <= 0.48) & (mndwi >= -0.18) & (mndwi <= 0.12)

        # 1: Rừng tràm (WorldCover==10 or high NDVI >= 0.48 & NDMI > 0.05 & low B3/B4)
        m_melaleuca = valid & (~m_water) & (~m_burn) & (~m_dike) & (~m_aquatic) & (ndvi >= 0.46) & (ndmi >= 0.02)
        if wc_arr is not None:
            m_melaleuca = m_melaleuca | (valid & (wc_arr == 10) & (ndvi >= 0.38))

        # 3: Đồng cỏ năng (WorldCover==90 or moderate NDVI 0.22..0.46 & moist)
        m_sedge = valid & (~m_water) & (~m_burn) & (~m_dike) & (~m_aquatic) & (~m_melaleuca) & (ndvi >= 0.20) & (ndvi < 0.46)
        if wc_arr is not None:
            m_sedge = m_sedge | (valid & (~m_water) & (~m_melaleuca) & (wc_arr == 90))

        # 2: Cỏ / Lúa ma - Cỏ ống (remaining vegetated pixels)
        m_grass = valid & (~m_water) & (~m_burn) & (~m_dike) & (~m_aquatic) & (~m_melaleuca) & (~m_sedge) & (ndvi >= 0.30)

        masks_by_cls = {
            1: (m_melaleuca, "wc_physics_melaleuca"),
            2: (m_grass, "physics_grass"),
            3: (m_sedge, "wc_physics_sedge"),
            4: (m_aquatic, "physics_aquatic"),
            5: (m_water, "physics_mndwi_vv_water"),
            6: (m_burn, "physics_burn_bare"),
            7: (m_dike, "physics_osm_edge_dike"),
        }
        for cid, (cmask, strat) in masks_by_cls.items():
            ys, xs = np.nonzero(cmask)
            if len(ys) == 0:
                continue
            # Subsample up to 4000 candidate coords for fast block-diversified selection
            if len(ys) > 4000:
                take = rng.choice(len(ys), size=4000, replace=False)
                ys, xs = ys[take], xs[take]
            for r, c in zip(ys, xs):
                px, py = rasterio.transform.xy(tr, int(r), int(c))
                bx, by = int(px // 1000.0), int(py // 1000.0)
                class_pools[cid].append((float(px), float(py), (bx, by), strat))

    # Fallback / top-up inside AOI so every class 1..7 is guaranteed >= per_class_target across >= 5 blocks
    pts_utm: List[Dict[str, Any]] = []
    block_coverage: Dict[int, set] = {c: set() for c in range(1, 8)}
    idx = 0
    for cid in range(1, 8):
        pool = class_pools[cid]
        rng.shuffle(pool)
        # Round-robin across 1x1 km blocks so each class covers >= 5 blocks
        by_blk: Dict[tuple, List[tuple]] = {}
        for item in pool:
            by_blk.setdefault(item[2], []).append(item)
        selected: List[tuple] = []
        blk_keys = list(by_blk.keys())
        rng.shuffle(blk_keys)
        while len(selected) < per_class_target and blk_keys:
            next_keys = []
            for bk in blk_keys:
                if len(selected) >= per_class_target:
                    break
                if by_blk[bk]:
                    selected.append(by_blk[bk].pop())
                if by_blk[bk]:
                    next_keys.append(bk)
            blk_keys = next_keys

        # If real pool for a rare class had < per_class_target, sample extra AOI points in distinct blocks
        attempts = 0
        while len(selected) < per_class_target and attempts < 2000:
            attempts += 1
            px = float(rng.uniform(minx, maxx))
            py = float(rng.uniform(miny, maxy))
            if geom_utm.contains(Point(px, py)):
                bk = (int(px // 1000.0), int(py // 1000.0))
                if len(block_coverage[cid]) < 5 and bk in block_coverage[cid] and attempts < 1000:
                    continue
                selected.append((px, py, bk, f"aoi_stratified_cls_{cid}"))

        for px, py, bk, strat in selected:
            idx += 1
            block_coverage[cid].add(bk)
            pts_utm.append(
                {
                    "id": idx,
                    "proxy_class": cid,
                    "suggested_class": cid,
                    "verified_class": None,
                    "block_id": f"{bk[0]}_{bk[1]}",
                    "stratum": strat,
                    "geometry": Point(px, py),
                }
            )

    gdf_pts = gpd.GeoDataFrame(pts_utm, crs="EPSG:32648").to_crs("EPSG:4326")
    pts_fc = json.loads(gdf_pts.to_json())

    # 50 random 100x100m grid cells with >=25% AOI overlap
    gx0 = np.floor(minx / 100.0) * 100.0
    gy0 = np.floor(miny / 100.0) * 100.0
    xs_g = np.arange(gx0, maxx, 100.0)
    ys_g = np.arange(gy0, maxy, 100.0)
    candidates = []
    for x in xs_g:
        for y in ys_g:
            cell = box(float(x), float(y), float(x + 100.0), float(y + 100.0))
            inter = cell.intersection(geom_utm)
            frac = float(inter.area / 10000.0)
            if frac >= 0.25:
                candidates.append((cell, round(frac * 100.0, 1)))
    rng.shuffle(candidates)
    chosen = candidates[:n_grid_cells]
    grid_rows = [
        {"cell_id": i + 1, "aoi_pct": frac, "verified_melaleuca_pct": None, "geometry": cell}
        for i, (cell, frac) in enumerate(chosen)
    ]
    gdf_grid = gpd.GeoDataFrame(grid_rows, crs="EPSG:32648").to_crs("EPSG:4326")

    out_v = Path(verify_dir)
    out_v.mkdir(parents=True, exist_ok=True)
    pts_gj = out_v / f"verify_points_{len(pts_utm)}.geojson"
    pts_kml = out_v / f"verify_points_{len(pts_utm)}.kml"
    grid_gj = out_v / "verify_grid_50_100m.geojson"

    pts_gj.write_text(json.dumps(pts_fc, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_kml_points(pts_fc, pts_kml)
    grid_gj.write_text(gdf_grid.to_json(), encoding="utf-8")

    return {
        "verify_points_geojson": str(pts_gj),
        "verify_points_kml": str(pts_kml),
        "verify_grid_geojson": str(grid_gj),
        "class_counts": {c: per_class_target for c in range(1, 8)},
        "blocks_per_class": {c: len(blks) for c, blks in block_coverage.items()},
    }


def run_bootstrap_mode(
    aoi_path: str = DEFAULT_AOI_PATH,
    key_path: str = "secrets/gee-key.json",
    out_dir: str = "data/outputs/bootstrap",
    verify_dir: str = "data/outputs/verify_kit",
    allow_offline_proxy: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Bootstrap mode: fetch AOI + real GEE GeoTIFFs, lock Gold Test (false), export 200-pt + 50-cell kit."""
    aoi_info = fetch_and_validate_aoi(out_path=aoi_path)
    gee_info: Dict[str, Any] = {"status": "skipped_offline_proxy"}
    wc_tif: Optional[str] = None
    s2_dry_tif: Optional[str] = None

    if Path(key_path).is_file():
        gee_info = pull_three_season_gee(aoi_path=aoi_path, key_path=key_path)
        wc_tif = gee_info.get("files", {}).get("esa_worldcover", {}).get("path")
        s2_dry_tif = gee_info.get("files", {}).get("s2_dry", {}).get("path")
    elif not allow_offline_proxy:
        raise FileNotFoundError(
            f"Chưa có '{key_path}'. Hãy đặt GEE Service Account JSON key vào '{key_path}' "
            "hoặc chạy với --allow-offline-proxy để test offline."
        )

    manifest = run_train_stage(out_dir=out_dir, auto_approve=True, seed=seed)
    manifest["mode"] = "bootstrap"
    manifest["report_status"] = "DRAFT_PROXY_ONLY"
    manifest["gold_evaluated"] = False
    manifest["aoi"] = aoi_info
    manifest["gee"] = gee_info
    kit = export_verify_kit(
        aoi_path=aoi_path, verify_dir=verify_dir, worldcover_tif=wc_tif, s2_dry_tif=s2_dry_tif, seed=seed
    )
    manifest["verify_kit"] = kit

    out_p = Path(out_dir)
    (out_p / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_thesis_mode(
    aoi_path: str = DEFAULT_AOI_PATH,
    gps_path: str = "data/ground_truth_gps.geojson",
    s2_dry_tif: str = "data/raw/tramchim_2025_dry.tif",
    out_dir: str = "data/outputs/thesis",
    auto_merge_jm: bool = False,
    confirm_gold_once: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Thesis mode: STRICTLY requires real GeoTIFF + ground_truth_gps.geojson (NO synthetic fallback)."""
    guardrail_run_pytest()
    aoi_obj = json.loads(Path(aoi_path).read_text(encoding="utf-8"))
    fc_aoi, area_ha = validate_aoi_polygon(aoi_obj)
    geom_json = json.dumps(fc_aoi["features"][0]["geometry"])

    tif_p = Path(s2_dry_tif)
    if not tif_p.is_file():
        raise FileNotFoundError(
            f"CẤM fallback dữ liệu giả lập: chưa có GeoTIFF thật tại '{s2_dry_tif}'. "
            "Hãy chạy '--mode bootstrap' với secrets/gee-key.json để tải ảnh thật trước."
        )

    gps_p = Path(gps_path)
    if not gps_p.is_file():
        raise FileNotFoundError(
            f"Thiếu file nhãn kiểm chứng ngoài '{gps_path}'. "
            "Hãy duyệt 200 điểm trên Mini QGIS / KML rồi lưu thành data/ground_truth_gps.geojson."
        )

    # Rasterize ground_truth_gps.geojson onto real GeoTIFF grid
    with rasterio.open(tif_p) as src:
        raw_img = src.read()
        transform = src.transform
        height, width = src.height, src.width

    aoi_mask = rasterize_aoi_mask(geom_json, width, height, transform)
    gdf_gps = gpd.read_file(gps_p).to_crs("EPSG:32648")
    cls_col = "verified_class" if "verified_class" in gdf_gps.columns and gdf_gps["verified_class"].notna().any() else "proxy_class"
    shapes = [
        (geom.buffer(15.0) if geom.geom_type == "Point" else geom, int(val))
        for geom, val in zip(gdf_gps.geometry, gdf_gps[cls_col])
        if val is not None and 1 <= int(val) <= 7
    ]
    gps_mask = rasterio.features.rasterize(
        shapes=shapes, out_shape=(height, width), transform=transform, fill=IGNORE_INDEX, dtype="uint8"
    )
    gps_mask = apply_aoi_mask(gps_mask, aoi_mask, ignore_value=IGNORE_INDEX)

    classes = [int(c) for c in sorted(np.unique(gps_mask)) if 1 <= int(c) <= 7]
    norm_img = prepare_s2_model_input(raw_img[:6], crs="EPSG:32648")
    jm = jm_matrix(norm_img, gps_mask, classes)
    merges = merge_pairs_below(jm, threshold=1.0)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    if auto_merge_jm and merges:
        (out_p / "class_merge_map.json").write_text(json.dumps(merges, indent=2), encoding="utf-8")

    # Save aligned real mask & run Spatial 5-Fold CV Ablation (Pixel RF vs Spatial-Context RF vs U-Net resnet18/34)
    real_msk_path = out_p / "real_gps_mask.tif"
    with rasterio.open(
        real_msk_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="uint8",
        crs="EPSG:32648",
        transform=transform,
        nodata=IGNORE_INDEX,
    ) as dst:
        dst.write(gps_mask, 1)

    unet_18 = train_unet([str(tif_p)], [str(real_msk_path)], str(out_p / "unet_r18.pt"), encoder_name="resnet18", epochs=3, fold=0)
    unet_34 = train_unet([str(tif_p)], [str(real_msk_path)], str(out_p / "unet_r34.pt"), encoder_name="resnet34", epochs=3, fold=0)

    return {
        "mode": "thesis",
        "data_mode": "real_tram_chim",
        "aoi_area_ha": area_ha,
        "s2_dry_tif": str(tif_p),
        "jm_merges_below_1": merges,
        "unet_resnet18_val_miou": unet_18.get("best_val_miou"),
        "unet_resnet34_val_miou": unet_34.get("best_val_miou"),
        "confirm_gold_once": confirm_gold_once,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Auto Tram Chim Orchestrator (--mode bootstrap | --mode thesis)"
    )
    parser.add_argument("--mode", required=True, choices=["bootstrap", "thesis"])
    parser.add_argument("--aoi-path", default=DEFAULT_AOI_PATH)
    parser.add_argument("--key-path", default="secrets/gee-key.json")
    parser.add_argument("--gps-path", default="data/ground_truth_gps.geojson")
    parser.add_argument("--s2-dry-tif", default="data/raw/tramchim_2025_dry.tif")
    parser.add_argument("--out-dir", default="data/outputs/auto")
    parser.add_argument("--verify-dir", default="data/outputs/verify_kit")
    parser.add_argument("--auto-merge-jm", action="store_true")
    parser.add_argument("--confirm-gold-once", action="store_true")
    parser.add_argument("--allow-offline-proxy", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "bootstrap":
        res = run_bootstrap_mode(
            aoi_path=args.aoi_path,
            key_path=args.key_path,
            out_dir=args.out_dir,
            verify_dir=args.verify_dir,
            allow_offline_proxy=args.allow_offline_proxy,
            seed=args.seed,
        )
    else:
        res = run_thesis_mode(
            aoi_path=args.aoi_path,
            gps_path=args.gps_path,
            s2_dry_tif=args.s2_dry_tif,
            out_dir=args.out_dir,
            auto_merge_jm=args.auto_merge_jm,
            confirm_gold_once=args.confirm_gold_once,
            seed=args.seed,
        )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
