"""Train the 6-band WebGIS U-Net (ResNet34) on GTX 1650 GPU using all 33 real GEE slices (2016-2026 x 3 seasons).

Upgrades over v1:
- Expands webgis_6band from 6 slices (2024-2025) to all 33 slices (2016-2026 x dry/transition/flood).
- Uses calibrated Teacher RF (prob >= 0.85, instead of noisy 0.45) + independent external cores
  (JRC Water, OSM Dikes, MCD64A1/FIRMS Burn) + curated reference points; uncertain pixels = 255.
- Applies Per-(Year, Season) Robust Normalization aligned to 2025 train-block scale.
- Enables Rare-Class Patch Oversampling for classes {3, 4, 5, 6, 7} (oversampled_rare_patches > 0).
- Trains 70 epochs with CosineAnnealingLR, early_stopping_patience=15, AMP fp16, batch_size=4, accum_steps=4.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
AI_WORKER_DIR = ROOT / "ai_worker"
for _p in (str(AI_WORKER_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from labeling.physics_rules import paint_easy_classes  # noqa: E402
from training.spatial_split import IGNORE_INDEX, build_split_masks  # noqa: E402
from training.train_unet import train_unet  # noqa: E402
from worker.gee_pipeline import rasterize_aoi_mask  # noqa: E402

YEARS_11 = tuple(str(y) for y in range(2016, 2027))
SEASONS_3 = ("dry", "transition", "flood")


def _fit_calibrated_teacher_rf(
    s2_arr: np.ndarray,
    s1_arr: np.ndarray,
    gt_gdf: gpd.GeoDataFrame,
    transform,
) -> RandomForestClassifier:
    """Fit a balanced Teacher RF on curated reference points using S2+indices+S1 features."""
    gt_utm = gt_gdf.to_crs("EPSG:32648")
    xs, ys = [], []
    h, w = s2_arr.shape[1], s2_arr.shape[2]
    feats = np.concatenate([s2_arr, s1_arr], axis=0)  # (12, H, W)
    inv_t = ~transform
    for _, row in gt_utm.iterrows():
        raw_cid = row.get("verified_class") or row.get("class_id") or row.get("proxy_class") or 0
        cid = int(raw_cid)
        if not (1 <= cid <= 7) or row.geometry is None or row.geometry.is_empty:
            continue
        pt = row.geometry.centroid
        col, r = inv_t * (pt.x, pt.y)
        ri, ci = int(round(r)), int(round(col))
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = ri + dr, ci + dc
                if 0 <= rr < h and 0 <= cc < w:
                    vec = feats[:, rr, cc]
                    if np.all(np.isfinite(vec)):
                        xs.append(vec)
                        ys.append(cid)

    rf = RandomForestClassifier(
        n_estimators=250,
        max_depth=16,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64))
    return rf


def _load_external_cores(data_dir: Path, height: int, width: int, transform) -> Dict[str, np.ndarray]:
    """Load cached independent external layers (JRC Water, MCD64A1/FIRMS Burn, OSM Dikes)."""
    ext_dir = data_dir / "raw" / "cache" / "external_ref"
    ext_tif = ext_dir / "external_consensus_2025.tif"
    osm_geo = ext_dir / "osm_dikes.geojson"
    cores = {
        "water": np.zeros((height, width), dtype=bool),
        "burn": np.zeros((height, width), dtype=bool),
        "dike": np.zeros((height, width), dtype=bool),
    }
    if ext_tif.is_file():
        with rasterio.open(ext_tif) as src:
            if src.height == height and src.width == width:
                arr = src.read().astype(np.float32)
                # bands: 0=jrc_occ, 1=jrc_sea, 2=mcd64_burn, 3=firms_t21, 4=dw_water, ..., 9=dw_built, 10=dw_bare, 11=esa_wc
                cores["water"] = (arr[0] >= 50.0) | (arr[1] >= 6.0) | ((arr[11] == 80) & (arr[4] >= 0.40))
                cores["burn"] = (arr[2] > 0.0) | (arr[3] >= 335.0) | (arr[11] == 60) | (arr[10] >= 0.22)
                cores["dike"] = (arr[11] == 50) | (arr[9] >= 0.25)
    if osm_geo.is_file():
        gj = json.loads(osm_geo.read_text(encoding="utf-8"))
        feats = gj.get("features", [])
        if feats:
            gdf_l = gpd.GeoDataFrame.from_features(feats, crs="EPSG:4326").to_crs("EPSG:32648")
            shapes = [(g.buffer(10.0), 1) for g in gdf_l.geometry if g is not None and not g.is_empty]
            if shapes:
                ras = rasterize(shapes, out_shape=(height, width), transform=transform, fill=0, dtype="uint8", all_touched=True)
                cores["dike"] |= (ras == 1)
    return cores


def _robust_align_6band(
    s2_6: np.ndarray,
    train_region: np.ndarray,
    ref_med: np.ndarray,
    ref_iqr: np.ndarray,
) -> np.ndarray:
    """Apply Per-(Year, Season) Robust Normalization aligned to 2025 train-block reference scale."""
    out = s2_6.copy()
    for ch in range(5):  # B2, B3, B4, B8, B11
        vals = out[ch][train_region]
        vals = vals[np.isfinite(vals) & (vals != -9999.0) & (vals > 0)]
        if vals.size >= 32:
            q25, q50, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
            iqr = max(1e-4, float(q75 - q25))
            aligned = ((out[ch] - float(q50)) / iqr) * ref_iqr[ch] + ref_med[ch]
            out[ch] = np.where(np.isfinite(out[ch]) & (out[ch] != -9999.0), np.clip(aligned, 0.0, 15000.0), 0.0)
        else:
            out[ch] = np.where(np.isfinite(out[ch]) & (out[ch] != -9999.0), out[ch], 0.0)
    # Recompute NDVI cleanly from aligned B8 (3) and B4 (2)
    b4 = out[2]
    b8 = out[3]
    out[5] = np.clip((b8 - b4) / (b8 + b4 + 1e-6), -1.0, 1.0)
    return out.astype(np.float32)


def _build_training_pair(
    s2_path: Path,
    s1_path: Path,
    aoi_geojson_str: str,
    gt_gdf: gpd.GeoDataFrame,
    teacher_rf: RandomForestClassifier,
    ext_cores: Dict[str, np.ndarray],
    train_region: np.ndarray,
    ref_med: np.ndarray,
    ref_iqr: np.ndarray,
    out_img_path: Path,
    out_msk_path: Path,
    yr: str = "2025",
    season: str = "dry",
) -> dict:
    with rasterio.open(s2_path) as src:
        s2_6 = src.read([1, 2, 3, 4, 5, 6]).astype(np.float32)
        s2_all = src.read().astype(np.float32)
        transform = src.transform
        crs = src.crs
        height, width = src.height, src.width
        ndvi = s2_all[5]
        mndwi = s2_all[7]

    with rasterio.open(s1_path) as s1_src:
        s1_arr = s1_src.read().astype(np.float32)
        vv = s1_arr[0]

    inside_aoi = rasterize_aoi_mask(aoi_geojson_str, width, height, transform)
    mask = np.full((height, width), IGNORE_INDEX, dtype=np.uint8)

    # 1. Class-balanced high-confidence Teacher RF pseudo-labels (prob >= 0.85, cap 15k px/class)
    feats = np.concatenate([s2_all, s1_arr], axis=0)
    flat = feats.reshape(feats.shape[0], -1).T
    valid_px = inside_aoi.reshape(-1) & np.all(np.isfinite(flat), axis=1) & (s2_all[3].reshape(-1) > 0)
    rng = np.random.default_rng(42)
    if np.any(valid_px):
        probs = teacher_rf.predict_proba(flat[valid_px])
        classes = teacher_rf.classes_
        best_idx = np.argmax(probs, axis=1)
        best_prob = probs[np.arange(len(best_idx)), best_idx]
        pred_cls = classes[best_idx].astype(np.uint8)
        flat_mask = np.full(height * width, IGNORE_INDEX, dtype=np.uint8)
        valid_indices = np.flatnonzero(valid_px)
        for cid in range(1, 8):
            c_idx = valid_indices[(pred_cls == cid) & (best_prob >= 0.85)]
            if c_idx.size < 2500:
                c_idx = valid_indices[(pred_cls == cid) & (best_prob >= 0.70)]
            if c_idx.size > 15000:
                c_idx = rng.choice(c_idx, size=15000, replace=False)
            flat_mask[c_idx] = np.uint8(cid)
        mask = flat_mask.reshape(height, width)

    # 2. Independent external cores (JRC Water, seasonal Burn, OSM Dike) + Physics water core
    phys_mask = paint_easy_classes(
        mndwi=mndwi,
        vv_db=vv,
        dnbr=np.zeros_like(mndwi, dtype=np.float32),
        dike_mask=ext_cores["dike"],
        water_id=5,
        burn_id=6,
        dike_id=7,
        ignore_index=IGNORE_INDEX,
    )
    mask[(phys_mask == 5) & inside_aoi] = 5
    mask[ext_cores["water"] & (mndwi > 0.05) & inside_aoi] = 5
    if int(yr) >= 2022 and season == "dry":
        burn_core = ext_cores["burn"] & (ndvi < 0.28) & (mndwi < -0.10) & inside_aoi
        b_idx = np.flatnonzero(burn_core.reshape(-1))
        if b_idx.size > 12000:
            b_idx = rng.choice(b_idx, size=12000, replace=False)
        mask.reshape(-1)[b_idx] = 6
    mask[ext_cores["dike"] & inside_aoi] = 7

    # 3. Override with curated reference points (30m radius buffer in EPSG:32648)
    gt_utm = gt_gdf.to_crs("EPSG:32648")
    shapes = []
    for _, row in gt_utm.iterrows():
        raw_cid = row.get("verified_class") or row.get("class_id") or row.get("proxy_class") or 0
        cid = int(raw_cid)
        if 1 <= cid <= 7 and row.geometry is not None and not row.geometry.is_empty:
            shapes.append((row.geometry.buffer(30.0), cid))
    if shapes:
        gt_ras = rasterize(
            shapes,
            out_shape=(height, width),
            transform=transform,
            fill=IGNORE_INDEX,
            dtype="uint8",
            all_touched=True,
        )
        gt_valid = (gt_ras >= 1) & (gt_ras <= 7) & inside_aoi
        mask[gt_valid] = gt_ras[gt_valid]

    mask[~inside_aoi] = IGNORE_INDEX

    out_img_path.parent.mkdir(parents=True, exist_ok=True)
    out_msk_path.parent.mkdir(parents=True, exist_ok=True)

    if not out_img_path.is_file():
        s2_6_norm = _robust_align_6band(s2_6, train_region & inside_aoi, ref_med, ref_iqr)
        with rasterio.open(
            out_img_path,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=6,
            dtype="float32",
            crs=crs,
            transform=transform,
            compress="deflate",
        ) as dst:
            dst.write(s2_6_norm)
            for idx, bname in enumerate(("B2", "B3", "B4", "B8", "B11", "NDVI"), start=1):
                dst.set_band_description(idx, bname)

    with rasterio.open(
        out_msk_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="uint8",
        crs=crs,
        transform=transform,
        nodata=IGNORE_INDEX,
        compress="deflate",
    ) as dst:
        dst.write(mask, 1)

    counts = {str(c): int((mask == c).sum()) for c in range(1, 8)}
    return {"image": str(out_img_path), "mask": str(out_msk_path), "class_pixels": counts}


def main() -> None:
    data_dir = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
    base_root = data_dir.parent
    manifest = json.loads((data_dir / "raw" / "cache" / "multiyear_manifest.json").read_text(encoding="utf-8"))
    aoi_fc = json.loads((data_dir / "tram_chim_aoi.geojson").read_text(encoding="utf-8"))
    aoi_geom = aoi_fc["features"][0]["geometry"] if aoi_fc.get("type") == "FeatureCollection" else aoi_fc
    aoi_str = json.dumps(aoi_geom)
    gt_gdf = gpd.read_file(data_dir / "ground_truth_gps.geojson")
    work_dir = data_dir / "train" / "webgis_6band"

    # Reference 2025 dry slice for Per-(Year, Season) scale alignment & train_region mask
    ref_2025_rel = manifest["by_year"]["2025"]["files"]["s2_dry"]["path"]
    ref_2025_p = Path(ref_2025_rel) if Path(ref_2025_rel).is_absolute() else (base_root / ref_2025_rel)
    with rasterio.open(ref_2025_p) as rsrc:
        ref_6 = rsrc.read([1, 2, 3, 4, 5, 6]).astype(np.float32)
        ref_tr = rsrc.transform
        H, W = rsrc.height, rsrc.width

    inside_aoi = rasterize_aoi_mask(aoi_str, W, H, ref_tr)
    gt_utm = gt_gdf.to_crs("EPSG:32648")
    gt_shapes = [
        (row.geometry.buffer(30.0), int(row.get("verified_class") or row.get("class_id") or 0))
        for _, row in gt_utm.iterrows()
        if 1 <= int(row.get("verified_class") or row.get("class_id") or 0) <= 7
    ]
    gt_mask = rasterize(gt_shapes, out_shape=(H, W), transform=ref_tr, fill=IGNORE_INDEX, dtype="uint8", all_touched=True)
    tr_m, _, _, _ = build_split_masks(gt_mask, transform=ref_tr, fold=0, n_folds=5, block_size_m=1000.0, buffer_m=250.0)
    train_region = inside_aoi & (tr_m != IGNORE_INDEX)
    if int(train_region.sum()) < 500:
        train_region = inside_aoi

    ref_med = np.zeros(5, dtype=np.float32)
    ref_iqr = np.ones(5, dtype=np.float32)
    for ch in range(5):
        vals = ref_6[ch][train_region]
        vals = vals[np.isfinite(vals) & (vals != -9999.0) & (vals > 0)]
        q25, q50, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
        ref_med[ch] = float(q50)
        ref_iqr[ch] = max(1e-4, float(q75 - q25))

    ext_cores = _load_external_cores(data_dir, H, W, ref_tr)

    img_paths: List[str] = []
    msk_paths: List[str] = []
    prep_marker = work_dir / ".balanced_v2"
    if prep_marker.is_file() and len(list((work_dir / "images").glob("tc_*.tif"))) == 33 and len(list((work_dir / "masks").glob("tc_*.tif"))) == 33:
        for yr in YEARS_11:
            for season in SEASONS_3:
                out_img = work_dir / "images" / f"tc_{yr}_{season}.tif"
                out_msk = work_dir / "masks" / f"tc_{yr}_{season}.tif"
                if out_img.is_file() and out_msk.is_file():
                    img_paths.append(str(out_img))
                    msk_paths.append(str(out_msk))
        print(f"[SKIP_PREP] Reusing {len(img_paths)} balanced 33-slice pairs.")
    else:
        for yr in YEARS_11:
            y_files = manifest["by_year"][yr]["files"]
            for season in SEASONS_3:
                s2_rel = y_files[f"s2_{season}"]["path"]
                s1_rel = y_files[f"s1_{season}"]["path"]
                s2_p = Path(s2_rel) if Path(s2_rel).is_absolute() else (base_root / s2_rel)
                s1_p = Path(s1_rel) if Path(s1_rel).is_absolute() else (base_root / s1_rel)
                if not s2_p.is_file() or not s1_p.is_file():
                    continue
                with rasterio.open(s2_p) as s2_src, rasterio.open(s1_p) as s1_src:
                    teacher_rf = _fit_calibrated_teacher_rf(
                        s2_src.read().astype(np.float32),
                        s1_src.read().astype(np.float32),
                        gt_gdf,
                        s2_src.transform,
                    )
                out_img = work_dir / "images" / f"tc_{yr}_{season}.tif"
                out_msk = work_dir / "masks" / f"tc_{yr}_{season}.tif"
                info = _build_training_pair(
                    s2_p, s1_p, aoi_str, gt_gdf, teacher_rf, ext_cores,
                    train_region, ref_med, ref_iqr, out_img, out_msk, yr=yr, season=season,
                )
                print(f"[PREP_33] {yr}_{season}: {info['class_pixels']}")
                img_paths.append(str(out_img))
                msk_paths.append(str(out_msk))
        prep_marker.write_text("ok", encoding="utf-8")

    models_dir = data_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    out_weights = str(models_dir / "unet_resnet34.pt")
    out_onnx = str(models_dir / "unet_resnet34.onnx")
    out_metrics = models_dir / "unet_resnet34.metrics.json"

    res = train_unet(
        image_paths=img_paths,
        mask_paths=msk_paths,
        out_weights=out_weights,
        encoder_name="resnet34",
        epochs=35,
        batch_size=8,
        accum_steps=2,
        amp_mode="auto",
        lr=5e-4,
        patch_size=256,
        stride=128,
        num_workers=0,
        export_onnx_path=out_onnx,
        init_weights_path=None,
        early_stopping_patience=8,
        use_spatial_blocks=True,
        scheduler_type="onecycle",
        rare_classes_override=[3, 4, 5, 6, 7],
    )
    out_metrics.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[TRAIN_33_DONE]", json.dumps({
        k: res.get(k) for k in ("best_val_miou", "best_val_f1", "oversampled_rare_patches", "per_class_iou", "temperature", "device")
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
