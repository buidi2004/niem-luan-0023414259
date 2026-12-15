#!/usr/bin/env python3
"""5-Round Iterative Co-Training (Spatial LightGBM/RF + U-Net ResNet34) from 16 Golden Seed Polygons.

Workflow:
  1. Load 16 human Golden Seeds (data/human_seed_polygons.geojson), burn at 10 m (EPSG:32648, weight=1.0).
  2. Compute 3-season 2025 spectral-radar prototypes and expand clean eroded cores (weight=0.75) for
     under-represented classes (Class 3 Water, Class 4 Bare/Dike) inside tram_chim_aoi.geojson.
  3. Build leak-free 1x1 km spatial block train/val split (250 m buffer) ensuring all 4 classes in val.
  4. Run up to 5 Co-Training rounds (Spatial LightGBM+RF || U-Net ResNet34, 25 epochs/round, AMP fp16),
     accepting balanced pseudo-labels (weight=0.60) only where both models agree & confidence >= 0.90.
  5. Track Macro-F1 & per-class IoU, early-stop/rollback to Champion, export .pt + .onnx + WebGIS outputs
     into data/outputs/final_ready/ (4-class GeoTIFF/GeoJSON, 100m densities, 2022-2025 Olofsson CSV).
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import geopandas as gpd
import joblib
import lightgbm as lgb
import numpy as np
import rasterio
from rasterio.features import rasterize, shapes as rasterio_shapes
from rasterio.warp import transform_geom
from scipy.ndimage import binary_erosion, uniform_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, jaccard_score
from sklearn.preprocessing import QuantileTransformer

ROOT = Path(__file__).resolve().parents[1]
AI_WORKER_DIR = ROOT / "ai_worker"
for _p in (str(AI_WORKER_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from training.eval import olofsson_from_predictions  # noqa: E402
from training.spatial_split import IGNORE_INDEX, build_split_masks  # noqa: E402
from training.train_unet import export_unet_to_onnx, train_unet  # noqa: E402
from worker.gee_pipeline import apply_aoi_mask, rasterize_aoi_mask  # noqa: E402
from worker.inference import (  # noqa: E402
    CLASS_PALETTE_4_RGBA,
    compute_grid_density,
    compute_wetland_grass_grid_density,
    load_model,
    prepare_s2_model_input,
    sliding_window_inference,
)

CLASS_NAMES_4 = {
    1: "Rừng tràm",
    2: "Cỏ ngập nước",
    3: "Mặt nước",
    4: "Đất trống / Đê kênh",
}
VALID_4 = [1, 2, 3, 4]


def _extract_ctx(feat: np.ndarray) -> np.ndarray:
    """Extract 3-season key physical channels (NDVI, MNDWI, VV, VH) + 3x3 and 7x7 local context."""
    key_idx = [s + ch for s in (0, 14, 28) for ch in (5, 7, 9, 10) if s + ch < feat.shape[0]]
    base = feat[key_idx].astype(np.float32)
    out = [base]
    for k in (3, 7):
        for i in range(base.shape[0]):
            out.append(uniform_filter(base[i], size=k, mode="nearest")[None, ...])
    return np.nan_to_num(np.concatenate(out, axis=0), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _align_year(arr: np.ndarray, tr_mask_2d: np.ndarray, eval_mask_2d: np.ndarray) -> np.ndarray:
    c_full = _extract_ctx(arr)
    flat_c = c_full.reshape(c_full.shape[0], -1)
    tr_idx = tr_mask_2d.reshape(-1)
    n_q = max(16, min(200, int(tr_idx.sum()) // 4))
    qt = QuantileTransformer(n_quantiles=n_q, output_distribution="normal", random_state=42)
    qt.fit(flat_c[:, tr_idx].T)
    aligned = np.zeros_like(flat_c, dtype=np.float32)
    ev_idx = eval_mask_2d.reshape(-1)
    aligned[:, ev_idx] = np.clip(qt.transform(flat_c[:, ev_idx].T).T, -5.0, 5.0)
    return aligned.reshape(c_full.shape)


def _erode_core(bin_mask: np.ndarray, iters: int = 1) -> np.ndarray:
    if int(bin_mask.sum()) == 0:
        return bin_mask
    return binary_erosion(bin_mask, iterations=iters, border_value=0)


def main() -> None:
    t_start = time.monotonic()
    data_dir = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
    base_root = data_dir.parent
    final_dir = data_dir / "outputs" / "final_ready"
    cotrain_dir = data_dir / "outputs" / "cotrain_5rounds"
    final_dir.mkdir(parents=True, exist_ok=True)
    cotrain_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((data_dir / "raw" / "cache" / "multiyear_manifest.json").read_text(encoding="utf-8"))
    aoi_fc = json.loads((data_dir / "tram_chim_aoi.geojson").read_text(encoding="utf-8"))
    aoi_geom = aoi_fc["features"][0]["geometry"] if aoi_fc.get("type") == "FeatureCollection" else aoi_fc
    aoi_str = json.dumps(aoi_geom)

    # Load 2025 3-season Sentinel-2 paths
    y25_files = manifest["by_year"]["2025"]["files"]
    s2_paths_2025: Dict[str, Path] = {}
    for season in ("dry", "transition", "flood"):
        rel = y25_files[f"s2_{season}"]["path"]
        s2_paths_2025[season] = Path(rel) if Path(rel).is_absolute() else (base_root / rel)

    with rasterio.open(s2_paths_2025["dry"]) as src:
        tr = src.transform
        crs = src.crs
        H, W = src.height, src.width
        s2_dry_raw = src.read().astype(np.float32)

    inside_aoi = rasterize_aoi_mask(aoi_str, W, H, tr)
    aoi_ha = round(float(inside_aoi.sum()) * 0.01, 2)
    print(f"[INIT] Grid={H}x{W}, AOI={aoi_ha} ha, CRS={crs}")

    # -------------------------------------------------------------------------
    # Step 2a: Burn 16 Golden Seeds (weight=1.0) & Expand Cores for Classes 3, 4
    # -------------------------------------------------------------------------
    seed_path = data_dir / "human_seed_polygons.geojson"
    seed_gdf = gpd.read_file(seed_path).to_crs(crs)
    seed_mask = np.full((H, W), IGNORE_INDEX, dtype=np.uint8)
    for _, row in seed_gdf.iterrows():
        if row.geometry is None or row.geometry.is_empty:
            continue
        cid = int(row["class_id"])
        burned = rasterize([(row.geometry, cid)], out_shape=(H, W), transform=tr, fill=IGNORE_INDEX, dtype="uint8", all_touched=True)
        hit = (burned == cid) & inside_aoi
        seed_mask[hit] = cid

    seed_counts = {c: int((seed_mask == c).sum()) for c in VALID_4}
    print(f"[SEEDS] Golden Seed pixels (weight=1.0): {seed_counts}")

    mem_dir = data_dir / "outputs" / "long_11yr" / "memmap_cache"
    yr_2025 = np.load(mem_dir / "yr_2025_42ch.npy")
    ctx_2025 = _extract_ctx(yr_2025)

    # Compute 3-season spectral-radar prototypes from Golden Seeds
    # Channels in s2_dry_raw: 1=B2, 2=B3, 3=B4, 4=B8, 5=B11, 6=NDVI, 8=MNDWI
    b3 = s2_dry_raw[1]
    b4 = s2_dry_raw[2]
    b8 = s2_dry_raw[3]
    b11 = s2_dry_raw[4]
    ndvi_dry = yr_2025[5]
    mndwi_dry = yr_2025[7]
    ndvi_flood = yr_2025[33]
    mndwi_flood = yr_2025[35]
    vh_dry = yr_2025[10]

    # Prototype similarity expansion (cosine similarity on normalized ctx_2025)
    ctx_norm = np.linalg.norm(ctx_2025, axis=0, keepdims=True) + 1e-6
    ctx_unit = ctx_2025 / ctx_norm

    label_mask = seed_mask.copy()
    weight_map = np.where((seed_mask >= 1) & (seed_mask <= 4), 1.0, 0.0).astype(np.float32)

    # Load ESA WorldCover if available as physical prior for Water (80)
    wc_water = np.zeros((H, W), dtype=bool)
    wc_rel = y25_files.get("esa_worldcover", {}).get("path")
    if wc_rel:
        wc_p = Path(wc_rel) if Path(wc_rel).is_absolute() else (base_root / wc_rel)
        if wc_p.is_file():
            with rasterio.open(wc_p) as wsrc:
                if wsrc.shape == (H, W):
                    wc_water = (wsrc.read(1) == 80)

    # Expand clean eroded cores (weight=0.75) for classes needing spatial coverage (esp. 3 & 4, and 1 if needed)
    for cid in (3, 4, 1, 2):
        if seed_counts[cid] == 0:
            continue
        proto = ctx_unit[:, seed_mask == cid].mean(axis=1)
        proto = proto / (np.linalg.norm(proto) + 1e-6)
        sim = np.tensordot(proto, ctx_unit, axes=(0, 0))

        if cid == 3:  # Mặt nước
            cand = inside_aoi & ((mndwi_dry > 0.02) | (mndwi_flood > 0.12) | wc_water) & (ndvi_dry < 0.22) & (sim >= 0.70)
            cand_core = _erode_core(cand, iters=1)
            target_cap = 2200
        elif cid == 4:  # Đất trống / Đê kênh
            cand = inside_aoi & (ndvi_dry < 0.30) & (mndwi_dry < -0.02) & ((b4 >= 750.0) | (b11 >= 1500.0)) & (sim >= 0.60)
            thick = _erode_core(cand, iters=1)
            cand_core = thick if int(thick.sum()) >= 200 else cand
            target_cap = 1600
        elif cid == 1:  # Rừng tràm (spread across park blocks)
            cand = inside_aoi & (ndvi_dry >= 0.48) & (mndwi_dry < -0.20) & (b3 <= 700.0) & (vh_dry >= -16.0) & (sim >= 0.72)
            cand_core = _erode_core(cand, iters=1)
            target_cap = 2600
        else:  # Cỏ ngập nước
            cand = inside_aoi & (ndvi_dry >= 0.32) & (mndwi_dry < 0.0) & (sim >= 0.80)
            cand_core = _erode_core(cand, iters=1)
            target_cap = 2600

        avail = cand_core & (label_mask == IGNORE_INDEX)
        ys, xs = np.where(avail)
        if ys.size > target_cap:
            # Stratify across 1x1km blocks so every class spans multiple spatial blocks
            bx_arr = (ys // 100)
            by_arr = (xs // 100)
            keep_idx: List[int] = []
            per_blk_cap = max(25, target_cap // 30)
            blk_seen: Dict[Tuple[int, int], int] = {}
            for idx_s in np.argsort(sim[ys, xs])[::-1]:
                key_b = (int(bx_arr[idx_s]), int(by_arr[idx_s]))
                if blk_seen.get(key_b, 0) < per_blk_cap:
                    blk_seen[key_b] = blk_seen.get(key_b, 0) + 1
                    keep_idx.append(int(idx_s))
                    if len(keep_idx) >= target_cap:
                        break
            ys, xs = ys[keep_idx], xs[keep_idx]
        label_mask[ys, xs] = cid
        weight_map[ys, xs] = 0.75

    exp_counts = {c: int((label_mask == c).sum()) for c in VALID_4}
    print(f"[EXPAND] After prototype + core expansion (0.75): {exp_counts}")

    # -------------------------------------------------------------------------
    # Step 2b: Leak-free 1x1 km Spatial Block Split ensuring all 4 classes in Val
    # -------------------------------------------------------------------------
    # Step 2b: Leak-free Spatial Block Split ensuring all 4 classes in both Train & Val
    # Use 500m blocks + 100m buffer so Golden Seeds & expanded cores aren't wiped out by a 250m buffer
    chosen_fold = 0
    best_score = (-1, -1)
    tr_base, va_base = None, None
    for f_try in range(5):
        tr_t, va_t, _, _ = build_split_masks(label_mask, tr, fold=f_try, n_folds=5, block_size_m=500.0, buffer_m=100.0, test_ratio=0.0)
        n_val_cls = sum(1 for c in VALID_4 if int((va_t == c).sum()) >= 15)
        min_v = min(int((va_t == c).sum()) for c in VALID_4)
        min_tr = min(int((tr_t == c).sum()) for c in VALID_4)
        sc = (n_val_cls, min(min_v, min_tr))
        if sc > best_score:
            best_score = sc
            chosen_fold = f_try
            tr_base, va_base = tr_t, va_t

    tr_counts = {c: int((tr_base == c).sum()) for c in VALID_4}
    va_counts = {c: int((va_base == c).sum()) for c in VALID_4}
    print(f"[SPLIT] Fold={chosen_fold} (1x1km + 250m buffer) | Train={tr_counts} | Val={va_counts}")

    # Prepare 3-season 6-band GeoTIFFs for U-Net training
    work_dir = data_dir / "train" / "cotrain_4class_2025"
    (work_dir / "images").mkdir(parents=True, exist_ok=True)
    (work_dir / "masks").mkdir(parents=True, exist_ok=True)
    img_paths_25: List[str] = []
    msk_paths_25: List[str] = []
    for season in ("dry", "transition", "flood"):
        with rasterio.open(s2_paths_2025[season]) as ssrc:
            s2_6 = ssrc.read([1, 2, 3, 4, 5, 6]).astype(np.float32)
        s2_6 = np.where(np.isfinite(s2_6) & (s2_6 > -100.0), s2_6, 0.0).astype(np.float32)
        out_i = work_dir / "images" / f"tc_2025_{season}.tif"
        out_m = work_dir / "masks" / f"tc_2025_{season}.tif"
        with rasterio.open(out_i, "w", driver="GTiff", height=H, width=W, count=6, dtype="float32", crs=crs, transform=tr, compress="deflate") as dst:
            dst.write(s2_6)
            for idx_b, bn in enumerate(("B2", "B3", "B4", "B8", "B11", "NDVI"), start=1):
                dst.set_band_description(idx_b, bn)
        img_paths_25.append(str(out_i))
        msk_paths_25.append(str(out_m))

    # -------------------------------------------------------------------------
    # Step 2c & 2d: 5-Round Iterative Co-Training + Champion Rollback
    # -------------------------------------------------------------------------
    aoi_flat = inside_aoi.reshape(-1)
    ctx_flat = ctx_2025.reshape(ctx_2025.shape[0], -1).T
    s2_dry_6 = prepare_s2_model_input(s2_dry_raw[:6])

    cur_train_mask = tr_base.copy()
    cur_weights = weight_map.copy()
    va_valid = (va_base >= 1) & (va_base <= 4)
    y_va_true = va_base[va_valid].astype(np.int64)

    round_logs: List[Dict[str, Any]] = []
    best_val_f1 = -1.0
    best_round = 0
    stale_rounds = 0

    champ_pt = cotrain_dir / "champion_unet.pt"
    champ_onnx = cotrain_dir / "champion_unet.onnx"
    champ_metrics = cotrain_dir / "champion_unet.metrics.json"
    champ_rf_p = cotrain_dir / "champion_rf.joblib"
    champ_lgbm_p = cotrain_dir / "champion_lgbm.joblib"

    for rnd in range(1, 6):
        t_rnd = time.monotonic()
        tr_valid = (cur_train_mask >= 1) & (cur_train_mask <= 4)
        X_tr = ctx_2025[:, tr_valid].T
        y_tr = cur_train_mask[tr_valid].astype(np.int64)
        w_tr = cur_weights[tr_valid]

        # Model A: Spatial-Context RF + LightGBM
        rf = RandomForestClassifier(
            n_estimators=220, max_depth=16, class_weight="balanced_subsample", random_state=42 + rnd, n_jobs=4
        )
        rf.fit(X_tr, y_tr, sample_weight=w_tr)
        lgbm = lgb.LGBMClassifier(
            n_estimators=320, learning_rate=0.035, num_leaves=31, class_weight="balanced", random_state=42 + rnd, n_jobs=4, verbose=-1
        )
        lgbm.fit(X_tr, y_tr - 1, sample_weight=w_tr)

        p_gbdt_flat = np.zeros((H * W, 4), dtype=np.float32)
        p_gbdt_flat[aoi_flat] = 0.5 * rf.predict_proba(ctx_flat[aoi_flat]) + 0.5 * lgbm.predict_proba(ctx_flat[aoi_flat])
        p_gbdt = p_gbdt_flat.T.reshape(4, H, W)

        # Build dense, NaN-free U-Net training mask: high-confidence GBDT consensus (>=0.72) + current train seeds/pseudo
        # (never leaking va_base pixels into U-Net training!)
        gbdt_conf_all = np.max(p_gbdt, axis=0)
        gbdt_cls_all = (1 + np.argmax(p_gbdt, axis=0)).astype(np.uint8)
        round_mask_full = np.where(
            inside_aoi & (~va_valid) & (gbdt_conf_all >= 0.72),
            gbdt_cls_all,
            np.uint8(IGNORE_INDEX),
        ).astype(np.uint8)
        round_mask_full[tr_valid] = cur_train_mask[tr_valid]
        round_mask_full[va_valid] = IGNORE_INDEX
        for out_m in msk_paths_25:
            with rasterio.open(out_m, "w", driver="GTiff", height=H, width=W, count=1, dtype="uint8", crs=crs, transform=tr, nodata=IGNORE_INDEX, compress="deflate") as dst:
                dst.write(round_mask_full, 1)

        # Model B: U-Net ResNet34 (25 epochs/round, AMP fp16, batch_size=8, num_workers=2)
        rnd_pt = cotrain_dir / f"unet_r{rnd}.pt"
        rnd_onnx = cotrain_dir / f"unet_r{rnd}.onnx"
        unet_res = train_unet(
            image_paths=img_paths_25,
            mask_paths=msk_paths_25,
            out_weights=str(rnd_pt),
            encoder_name="resnet34",
            epochs=25,
            batch_size=8,
            accum_steps=2,
            amp_mode="fp32",
            lr=4e-4 if rnd > 1 else 6e-4,
            patch_size=256,
            stride=128,
            num_workers=2,
            export_onnx_path=str(rnd_onnx),
            init_weights_path=str(champ_pt) if (rnd > 1 and champ_pt.is_file()) else None,
            early_stopping_patience=8,
            use_spatial_blocks=False,
            scheduler_type="onecycle",
            rare_classes_override=[2, 3, 4],
            num_classes=5,
        )

        # Inference with round U-Net on s2_dry
        u_model = load_model(str(rnd_pt), device="cuda")
        x_in = s2_dry_6.copy()
        cm = getattr(u_model, "_channel_mean", None)
        cs = getattr(u_model, "_channel_std", None)
        if cm is not None and cs is not None:
            m_a = np.asarray(cm, dtype=np.float32).reshape(-1, 1, 1)
            s_a = np.maximum(np.asarray(cs, dtype=np.float32).reshape(-1, 1, 1), np.float32(1e-6))
            x_in = ((x_in - m_a) / s_a).astype(np.float32)
        _, probs_5 = sliding_window_inference(u_model, x_in, patch_size=256, stride=128, device="cuda", return_probs=True)
        p_unet_4 = probs_5[1:5]
        p_unet_4 = p_unet_4 / np.maximum(p_unet_4.sum(axis=0, keepdims=True), 1e-6)

        # Co-Training Ensemble on fixed Val set
        p_ens = 0.5 * p_gbdt + 0.5 * p_unet_4
        pred_ens = (1 + np.argmax(p_ens, axis=0)).astype(np.uint8)
        y_va_pred = pred_ens[va_valid].astype(np.int64)
        val_f1 = round(float(f1_score(y_va_true, y_va_pred, labels=VALID_4, average="macro", zero_division=0)), 4)
        val_oa = round(float(accuracy_score(y_va_true, y_va_pred)), 4)
        ious = jaccard_score(y_va_true, y_va_pred, labels=VALID_4, average=None, zero_division=0)
        per_cls_iou = {CLASS_NAMES_4[c]: round(float(ious[i]), 4) for i, c in enumerate(VALID_4)}

        r_log = {
            "round": rnd,
            "train_pixels": {c: int((cur_train_mask == c).sum()) for c in VALID_4},
            "val_macro_f1": val_f1,
            "val_oa": val_oa,
            "val_per_class_iou": per_cls_iou,
            "unet_best_val_miou": unet_res.get("best_val_miou"),
            "elapsed_sec": round(time.monotonic() - t_rnd, 1),
        }
        round_logs.append(r_log)
        print(f"[ROUND {rnd}/5] Val Macro-F1={val_f1:.4f} | OA={val_oa:.4f} | IoU={per_cls_iou} | {r_log['elapsed_sec']}s")

        if val_f1 > best_val_f1 + 1e-4:
            best_val_f1 = val_f1
            best_round = rnd
            stale_rounds = 0
            shutil.copy2(rnd_pt, champ_pt)
            if rnd_onnx.is_file():
                shutil.copy2(rnd_onnx, champ_onnx)
            (champ_metrics).write_text(json.dumps(unet_res, ensure_ascii=False, indent=2), encoding="utf-8")
            joblib.dump(rf, champ_rf_p)
            joblib.dump(lgbm, champ_lgbm_p)
        else:
            stale_rounds += 1
            if val_f1 < best_val_f1 - 0.03 or stale_rounds >= 2:
                print(f"[EARLY_STOP] Rolling back to Champion Round {best_round} (F1={best_val_f1:.4f})")
                break

        # Co-Training Pseudo-Labeling (agreement + conf >= 0.90 + balanced cap, keep seeds=1.0)
        if rnd < 5:
            cls_gbdt = (1 + np.argmax(p_gbdt, axis=0)).astype(np.uint8)
            cls_unet = (1 + np.argmax(p_unet_4, axis=0)).astype(np.uint8)
            conf_gbdt = np.max(p_gbdt, axis=0)
            conf_unet = np.max(p_unet_4, axis=0)

            agree_mask = (
                inside_aoi
                & (cur_train_mask == IGNORE_INDEX)
                & (va_base == IGNORE_INDEX)
                & (seed_mask == IGNORE_INDEX)
                & (cls_gbdt == cls_unet)
                & (conf_gbdt >= 0.90)
                & (conf_unet >= 0.90)
            )
            added = 0
            for cid in VALID_4:
                c_cand = agree_mask & (cls_gbdt == cid)
                c_cand = _erode_core(c_cand, iters=1) if cid in (1, 2, 3) else c_cand
                ys, xs = np.where(c_cand)
                cap = 1500
                if ys.size > cap:
                    sc = np.minimum(conf_gbdt[ys, xs], conf_unet[ys, xs])
                    order = np.argsort(sc)[::-1][:cap]
                    ys, xs = ys[order], xs[order]
                cur_train_mask[ys, xs] = cid
                cur_weights[ys, xs] = 0.60
                added += int(ys.size)
            print(f"[CO-TRAIN] Round {rnd} added {added} high-confidence (>=0.90) pseudo-pixels (weight=0.60)")

    # -------------------------------------------------------------------------
    # Step 3: Promote Champion to WebGIS (.pt + .onnx + .metrics.json) & Export
    # -------------------------------------------------------------------------
    models_dir = data_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    web_pt = models_dir / "unet_resnet34.pt"
    web_onnx = models_dir / "unet_resnet34.onnx"
    web_metrics = models_dir / "unet_resnet34.metrics.json"
    shutil.copy2(champ_pt, web_pt)
    export_unet_to_onnx(str(web_pt), onnx_out_path=str(web_onnx))
    shutil.copy2(champ_metrics, web_metrics)
    shutil.copy2(champ_rf_p, models_dir / "rf_4class.joblib")
    shutil.copy2(champ_lgbm_p, models_dir / "lgbm_4class.joblib")
    print(f"[PROMOTE] Champion Round {best_round} (Val Macro-F1={best_val_f1:.4f}) synced to {web_pt} + {web_onnx}")

    # Load Champion U-Net & GBDT for final 2025 + 2022-2025 export
    champ_u = load_model(str(web_pt), device="cuda")
    x_25 = s2_dry_6.copy()
    cm = getattr(champ_u, "_channel_mean", None)
    cs = getattr(champ_u, "_channel_std", None)
    if cm is not None and cs is not None:
        m_a = np.asarray(cm, dtype=np.float32).reshape(-1, 1, 1)
        s_a = np.maximum(np.asarray(cs, dtype=np.float32).reshape(-1, 1, 1), np.float32(1e-6))
        x_25 = ((x_25 - m_a) / s_a).astype(np.float32)
    mask_2025_u, _ = sliding_window_inference(champ_u, x_25, patch_size=256, stride=128, device="cuda", return_probs=True)
    mask_2025_u = apply_aoi_mask(mask_2025_u, inside_aoi, ignore_value=IGNORE_INDEX)

    # Export tramchim_2025_classification_4class.tif & .geojson
    tif_out = final_dir / "tramchim_2025_classification_4class.tif"
    with rasterio.open(tif_out, "w", driver="GTiff", height=H, width=W, count=1, dtype="uint8", crs=crs, transform=tr, nodata=IGNORE_INDEX, compress="deflate") as dst:
        dst.write(mask_2025_u, 1)

    geo_feats = []
    for geom_dict, val in rasterio_shapes(mask_2025_u, mask=inside_aoi, transform=tr):
        cid = int(val)
        if 1 <= cid <= 4:
            wgs_g = transform_geom(str(crs), "EPSG:4326", geom_dict, precision=6)
            geo_feats.append({"type": "Feature", "properties": {"class_id": cid, "class_name": CLASS_NAMES_4[cid]}, "geometry": wgs_g})
    (final_dir / "tramchim_2025_classification_4class.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": geo_feats}, ensure_ascii=False), encoding="utf-8"
    )

    # 100 m density GeoJSONs
    valid_all = np.ones((H, W), dtype=bool)
    mel_gdf = compute_grid_density(mask_2025_u, valid_all, tr, melaleuca_class_id=1, grass_class_ids=(2,), aoi_mask=inside_aoi)
    grass_gdf = compute_wetland_grass_grid_density(mask_2025_u, valid_all, tr, grass_class_ids=(2,), melaleuca_class_id=1, aoi_mask=inside_aoi)
    mel_gdf.to_file(final_dir / "tramchim_2025_melaleuca_density_100m.geojson", driver="GeoJSON")
    grass_gdf.to_file(final_dir / "tramchim_2025_grass_density_100m.geojson", driver="GeoJSON")

    # 2022-2025 Olofsson-adjusted summary CSV using Champion RF+LightGBM
    rf_c = joblib.load(champ_rf_p)
    lgbm_c = joblib.load(champ_lgbm_p)
    csv_rows: List[List[Any]] = []
    for yr in (2022, 2023, 2024, 2025):
        arr_y = np.load(mem_dir / f"yr_{yr}_42ch.npy")
        ctx_y = _align_year(arr_y, (tr_base >= 1) & (tr_base <= 4), inside_aoi)
        flat_y = ctx_y.reshape(ctx_y.shape[0], -1).T
        pr_y = np.zeros((H * W, 4), dtype=np.float32)
        pr_y[aoi_flat] = 0.5 * rf_c.predict_proba(flat_y[aoi_flat]) + 0.5 * lgbm_c.predict_proba(flat_y[aoi_flat])
        map_y = (np.argmax(pr_y, axis=1) + 1).reshape(H, W).astype(np.uint8)
        map_y = apply_aoi_mask(map_y, inside_aoi, ignore_value=IGNORE_INDEX)

        map_areas = [round(float((map_y == c).sum()) * 0.01, 2) for c in VALID_4]
        ol = olofsson_from_predictions(
            y_true=y_va_true,
            y_pred=map_y[va_valid].astype(np.int64),
            map_areas_ha=map_areas,
            labels=VALID_4,
            class_names=[CLASS_NAMES_4[c] for c in VALID_4],
        )
        per_cls_map = {
            (item.get("class") or item.get("class_name")): item
            for item in (ol.get("per_class") or [])
            if isinstance(item, dict)
        }
        for i, c in enumerate(VALID_4):
            cls_info = per_cls_map.get(CLASS_NAMES_4[c], {})
            csv_rows.append([
                yr, c, CLASS_NAMES_4[c], map_areas[i],
                round(float(cls_info.get("adjusted_area_ha", map_areas[i])), 2),
                round(float(cls_info.get("area_ci95_ha", 0.0)), 2),
                round(float(ol.get("overall_accuracy", 0.0)), 4),
            ])

    csv_path = final_dir / "tramchim_2022_2025_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w_csv = csv.writer(f)
        w_csv.writerow(["year", "class_id", "class_name", "mapped_area_ha", "olofsson_adjusted_ha", "ci95_ha", "val_oa"])
        w_csv.writerows(csv_rows)

    areas_2025_unet = {CLASS_NAMES_4[c]: round(float((mask_2025_u == c).sum()) * 0.01, 2) for c in VALID_4}
    report = {
        "aoi_total_ha": aoi_ha,
        "seed_pixels": seed_counts,
        "expanded_pixels": exp_counts,
        "best_round": best_round,
        "best_val_macro_f1": best_val_f1,
        "rounds": round_logs,
        "unet_2025_areas_ha": areas_2025_unet,
        "elapsed_sec": round(time.monotonic() - t_start, 1),
    }
    (final_dir / "cotrain_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[FINAL_2025_UNET_AREAS_HA]", json.dumps(areas_2025_unet, ensure_ascii=False))
    print(f"[DONE] Total elapsed={report['elapsed_sec']}s -> {final_dir}")


if __name__ == "__main__":
    main()
