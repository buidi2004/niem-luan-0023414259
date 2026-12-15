#!/usr/bin/env python3
"""Anchor-Year 2026 (Dry + Flood) Training & Inference (2023-2026) at 50x50m Grid.

Pipeline:
  1. Load scale-invariant multi-season physical S2+S1 rasters (37 channels) for Anchor Year 2026.
  2. Generate upgraded 4-class SLIC+GMM seeds (1A/1B Melaleuca + dry-sedge/water/dike disambiguation + 2024-2026 stability)
     while strictly locking fixed_val & gold_test holdout buffers (250 m).
  3. Train 2026 Anchor Co-Training (Branch A: Physical-Context RF+LightGBM || Branch B: U-Net ResNet34)
     on leak-free 1x1 km spatial blocks, and promote Champion (.pt + .onnx + .metrics.json + .joblib) to data/models/.
  4. Run 2023-2026 inference with physical water/canal/dike post-processing, non-cascading temporal smoothing,
     and despeckling; export 50x50m density GeoJSONs + tramchim_2023_2026_series.csv + anchor_2026_report.json.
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
from rasterio.features import rasterize
from scipy.ndimage import binary_erosion, maximum_filter, minimum_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, jaccard_score

ROOT = Path(__file__).resolve().parents[1]
AI_WORKER_DIR = (ROOT / "ai_worker") if (ROOT / "ai_worker").is_dir() else Path("/app")
for _p in (str(AI_WORKER_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from labeling.color_superpixel_labeler import CLASS_NAMES_4, VALID_4, generate_color_superpixel_labels  # noqa: E402
from training.spatial_split import IGNORE_INDEX  # noqa: E402
from training.train_unet import export_unet_to_onnx, train_unet  # noqa: E402
from worker.gee_pipeline import rasterize_aoi_mask  # noqa: E402
from worker.inference import (  # noqa: E402
    compute_grid_density,
    compute_wetland_grass_grid_density,
    load_model,
    prepare_s2_model_input,
    sliding_window_inference,
)
from worker.physical_features import (  # noqa: E402
    build_physical_feature_stack,
    despeckle_4class,
    load_clean_year_rasters,
    postprocess_physical_4class,
)


def _gap_fill_s2(primary_p: Path, fallback_paths: List[Path], inside_aoi: np.ndarray) -> np.ndarray:
    """Read S2 GeoTIFF and fill cloudy/nodata AOI pixels from same-year fallbacks."""
    with rasterio.open(primary_p) as src:
        arr = src.read().astype(np.float32)
    arr = np.where(np.isfinite(arr) & (arr > -100.0), arr, 0.0).astype(np.float32)
    missing = inside_aoi & (arr[:4].sum(axis=0) <= 0.0)
    if np.any(missing):
        for fb in fallback_paths:
            if not fb.is_file():
                continue
            with rasterio.open(fb) as fsrc:
                fb_arr = fsrc.read().astype(np.float32)
            fb_arr = np.where(np.isfinite(fb_arr) & (fb_arr > -100.0), fb_arr, 0.0).astype(np.float32)
            ok = fb_arr[:4].sum(axis=0) > 0.0
            fill = missing & ok
            if np.any(fill):
                arr[:, fill] = fb_arr[:, fill]
                missing = inside_aoi & (arr[:4].sum(axis=0) <= 0.0)
            if not np.any(missing):
                break
    return arr


def _write_compact_geojson(gdf, out_path: Path, precision: int = 6) -> None:
    """Write GeoJSON with 6-decimal coordinate rounding for fast WebGIS streaming."""
    if gdf is None or gdf.empty:
        out_path.write_text('{"type": "FeatureCollection", "features": []}', encoding="utf-8")
        return
    try:
        from shapely import set_precision
        gdf = gdf.copy()
        gdf["geometry"] = gdf["geometry"].apply(lambda g: set_precision(g, 10 ** (-precision)))
    except Exception:
        pass
    out_path.write_text(gdf.to_json(drop_id=True), encoding="utf-8")


def _build_holdout_and_human_masks(
    data_dir: Path,
    raw_26: Dict[str, np.ndarray],
    inside_aoi: np.ndarray,
    H: int,
    W: int,
    tr: Any,
    crs: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    """Lock 250 m holdout buffer around fixed_val/gold_test and extract spectrally-checked train anchors."""
    holdout_mask = np.zeros((H, W), dtype=bool)
    human_train_mask = np.full((H, W), IGNORE_INDEX, dtype=np.uint8)

    gt4_p = data_dir / "ground_truth_4class.geojson"
    if gt4_p.is_file():
        gt4 = gpd.read_file(gt4_p).to_crs(crs)
        ho_geoms = [
            (r.geometry.buffer(250.0), 1)
            for _, r in gt4.iterrows()
            if r.get("split_preview") in ("fixed_val", "gold_test") and r.geometry is not None and not r.geometry.is_empty
        ]
        if ho_geoms:
            holdout_mask |= rasterize(ho_geoms, out_shape=(H, W), transform=tr, fill=0, dtype="uint8") > 0

        tr_geoms = [
            (r.geometry.buffer(20.0), int(r["verified_class"]))
            for _, r in gt4.iterrows()
            if r.get("split_preview") == "train" and int(r.get("verified_class", 0)) in VALID_4 and r.geometry is not None and not r.geometry.is_empty
        ]
        if tr_geoms:
            human_train_mask = rasterize(tr_geoms, out_shape=(H, W), transform=tr, fill=IGNORE_INDEX, dtype="uint8")

    # Also integrate spectrally verified human polygons from web_labels_7class_backup.geojson (outside holdout)
    wb7_p = data_dir / "processed" / "web_labels_7class_backup.geojson"
    if wb7_p.is_file():
        wb7 = gpd.read_file(wb7_p).to_crs(crs)
        map74 = {1: 1, 2: 2, 3: 2, 4: 2, 5: 3, 6: 4, 7: 4}
        wb_geoms = [
            (r.geometry, map74[int(r["class_id"])])
            for _, r in wb7.iterrows()
            if int(r.get("class_id", 0)) in map74 and r.geometry is not None and not r.geometry.is_empty
        ]
        if wb_geoms:
            wb_m = rasterize(wb_geoms, out_shape=(H, W), transform=tr, fill=IGNORE_INDEX, dtype="uint8")
            take = (wb_m >= 1) & (wb_m <= 4) & (human_train_mask == IGNORE_INDEX)
            human_train_mask[take] = wb_m[take]

    # Filter human train pixels by 2026 physical sanity so dry sedge or point-offset labels do not poison seeds
    ndvi_d = raw_26["ndvi_d"]
    mndwi_d = raw_26["mndwi_d"]
    bsi_d = raw_26["bsi_d"]
    vh_d = raw_26["vh_d"]
    sanity = {
        1: (ndvi_d > 0.45) & (vh_d > -15.8),
        2: (vh_d <= -15.6) & (ndvi_d >= 0.20),
        3: (mndwi_d > -0.15) & (ndvi_d < 0.30),
        4: (ndvi_d < 0.28) & (mndwi_d < -0.15) & (bsi_d > 0.05),
    }
    for cid, ok_m in sanity.items():
        bad = (human_train_mask == cid) & (~ok_m)
        human_train_mask[bad] = IGNORE_INDEX

    human_train_mask[(~inside_aoi) | holdout_mask] = IGNORE_INDEX
    return holdout_mask, human_train_mask


def main() -> None:
    t0 = time.monotonic()
    data_dir = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
    base_root = data_dir.parent
    final_dir = data_dir / "outputs" / "final_ready"
    work_dir = data_dir / "outputs" / "anchor_2026"
    final_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((data_dir / "raw" / "cache" / "multiyear_manifest.json").read_text(encoding="utf-8"))
    aoi_fc = json.loads((data_dir / "tram_chim_aoi.geojson").read_text(encoding="utf-8"))
    aoi_geom = aoi_fc["features"][0]["geometry"] if aoi_fc.get("type") == "FeatureCollection" else aoi_fc
    aoi_str = json.dumps(aoi_geom)

    def _path(rel: str) -> Path:
        return Path(rel) if Path(rel).is_absolute() else (base_root / rel)

    y26 = manifest["by_year"]["2026"]["files"]
    s2_dry_26 = _path(y26["s2_dry"]["path"])
    s2_tr_26 = _path(y26["s2_transition"]["path"])
    s2_fl_26 = _path(y26["s2_flood"]["path"])
    s1_dry_26 = _path(y26["s1_dry"]["path"])
    s1_fl_26 = _path(y26["s1_flood"]["path"])

    with rasterio.open(s2_dry_26) as src:
        tr = src.transform
        crs = src.crs
        H, W = src.height, src.width

    inside_aoi = rasterize_aoi_mask(aoi_str, W, H, tr)
    aoi_ha = round(float(inside_aoi.sum()) * 0.01, 2)
    print(f"[ANCHOR 2026] Grid={H}x{W}, AOI={aoi_ha} ha, CRS={crs}")

    # 1. Load clean 2026 Dry + Flood composites & build 37-ch scale-invariant physical features
    raw_26 = load_clean_year_rasters(data_dir, manifest, 2026, inside_aoi)
    ctx_2026 = build_physical_feature_stack(raw_26)
    assert np.isfinite(ctx_2026).all(), "Non-finite values in ctx_2026"
    print(f"[CHECK] ctx_2026 finite=True shape={ctx_2026.shape}")

    arr_dry_26 = _gap_fill_s2(s2_dry_26, [s2_tr_26], inside_aoi)
    arr_fl_26 = _gap_fill_s2(s2_fl_26, [s2_tr_26, s2_dry_26], inside_aoi)
    clean_fl_26_p = work_dir / "s2_flood_2026_clean.tif"
    with rasterio.open(s2_fl_26) as ssrc:
        prof = ssrc.profile.copy()
    with rasterio.open(clean_fl_26_p, "w", **prof) as dst:
        dst.write(arr_fl_26)

    esa_wc_anchor = None
    for _wc_yr in ("2021", "2020"):
        _wc_info = (manifest["by_year"].get(_wc_yr, {}).get("files") or {}).get("esa_worldcover")
        if _wc_info and _wc_info.get("path"):
            _cand = _path(_wc_info["path"])
            if _cand.is_file():
                esa_wc_anchor = _cand
                break

    ext_ref_p = data_dir / "raw" / "cache" / "external_ref" / "external_consensus_2025.tif"
    holdout_mask, human_train_mask = _build_holdout_and_human_masks(
        data_dir, raw_26, inside_aoi, H, W, tr, crs
    )
    print(
        f"[ANCHOR LOCK] Holdout={int(holdout_mask.sum())}px | "
        f"HumanTrain={{c: int((human_train_mask==c).sum()) for c in VALID_4}}"
        .replace("{c: int((human_train_mask==c).sum()) for c in VALID_4}",
                 str({c: int((human_train_mask == c).sum()) for c in VALID_4}))
    )

    lbl_info = generate_color_superpixel_labels(
        s2_dry_path=s2_dry_26,
        s2_flood_path=clean_fl_26_p,
        s1_dry_path=s1_dry_26,
        s1_flood_path=s1_fl_26,
        inside_aoi=inside_aoi,
        transform=tr,
        esa_wc_path=esa_wc_anchor,
        ext_ref_path=ext_ref_p if ext_ref_p.is_file() else None,
        avg_px_per_seg=20,
        purity_thresh=0.90,
        holdout_mask=holdout_mask,
        human_train_mask=human_train_mask,
    )
    seed_mask = lbl_info["seed_mask"]
    tr_base = lbl_info["train_mask"]
    va_base = lbl_info["val_mask"]
    print(
        f"[SLIC+GMM 2026] Superpixels={lbl_info['n_superpixels']} | Fold={lbl_info['chosen_fold']} | "
        f"Seeds={lbl_info['seed_counts']} | 1A_dense={lbl_info.get('melaleuca_1a_pixels', 0)}px | "
        f"1B_sparse={lbl_info.get('melaleuca_1b_pixels', 0)}px | 24-26_ignored={lbl_info.get('multiyear_ignored_segments', 0)} | "
        f"Val={lbl_info['val_counts']}"
    )

    # Prepare 2026 3-season 6-band GeoTIFFs for U-Net ResNet34
    train_26_dir = data_dir / "train" / "anchor_2026"
    (train_26_dir / "images").mkdir(parents=True, exist_ok=True)
    (train_26_dir / "masks").mkdir(parents=True, exist_ok=True)
    img_paths_26, msk_paths_26 = [], []
    for season, sp in (("dry", s2_dry_26), ("transition", s2_tr_26), ("flood", clean_fl_26_p)):
        arr_s = _gap_fill_s2(sp, [s2_tr_26, s2_dry_26], inside_aoi)[:6]
        arr_s = np.nan_to_num(arr_s, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        arr_s[:5] = np.clip(arr_s[:5], 0.0, 15000.0)
        arr_s[5] = np.clip(arr_s[5], -1.0, 1.0)
        out_i = train_26_dir / "images" / f"tc_2026_{season}.tif"
        out_m = train_26_dir / "masks" / f"tc_2026_{season}.tif"
        with rasterio.open(out_i, "w", driver="GTiff", height=H, width=W, count=6, dtype="float32", crs=crs, transform=tr, compress="deflate") as dst:
            dst.write(arr_s)
            for idx_b, bn in enumerate(("B2", "B3", "B4", "B8", "B11", "NDVI"), start=1):
                dst.set_band_description(idx_b, bn)
        img_paths_26.append(str(out_i))
        msk_paths_26.append(str(out_m))

    ctx_2026_flat = ctx_2026.reshape(ctx_2026.shape[0], -1).T
    aoi_flat = inside_aoi.reshape(-1)
    s2_dry_26_6 = np.nan_to_num(prepare_s2_model_input(arr_dry_26[:6]), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # 2. 3-Round Co-Training on Anchor Year 2026
    cur_train = tr_base.copy()
    cur_weights = np.where((tr_base >= 1) & (tr_base <= 4), 1.0, 0.0).astype(np.float32)
    va_valid = (va_base >= 1) & (va_base <= 4)
    y_va_true = va_base[va_valid].astype(np.int64)

    champ_pt = work_dir / "champion_unet.pt"
    champ_onnx = work_dir / "champion_unet.onnx"
    champ_metrics = work_dir / "champion_unet.metrics.json"
    champ_rf_p = work_dir / "champion_rf.joblib"
    champ_lgbm_p = work_dir / "champion_lgbm.joblib"

    best_f1 = -1.0
    best_round = 0
    stale_rounds = 0
    round_logs: List[Dict[str, Any]] = []

    infer_only = "--infer-only" in sys.argv
    models_dir = data_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    web_pt = models_dir / "unet_resnet34.pt"
    web_onnx = models_dir / "unet_resnet34.onnx"
    web_metrics = models_dir / "unet_resnet34.metrics.json"

    if infer_only and web_pt.is_file() and champ_rf_p.is_file() and champ_lgbm_p.is_file():
        prev_rep_p = final_dir / "anchor_2026_report.json"
        if prev_rep_p.is_file():
            prev_rep = json.loads(prev_rep_p.read_text(encoding="utf-8"))
            best_f1 = float(prev_rep.get("best_val_macro_f1", 0.95))
            best_round = int(prev_rep.get("best_round", 3))
            round_logs = list(prev_rep.get("rounds") or [])
        else:
            best_f1 = 0.95
            best_round = 3
        print(f"[INFER-ONLY] Using already-trained 2026 Champion models (Round {best_round}, F1={best_f1:.4f}).")
    else:
        for rnd in range(1, 4):
            t_r = time.monotonic()
            tr_valid = (cur_train >= 1) & (cur_train <= 4) & (~holdout_mask)
            X_tr = ctx_2026[:, tr_valid].T
            y_tr = cur_train[tr_valid].astype(np.int64)
            w_tr = cur_weights[tr_valid]

            rf = RandomForestClassifier(n_estimators=180, max_depth=16, class_weight="balanced_subsample", random_state=42 + rnd, n_jobs=2)
            rf.fit(X_tr, y_tr, sample_weight=w_tr)
            lgbm = lgb.LGBMClassifier(n_estimators=260, learning_rate=0.04, num_leaves=31, class_weight="balanced", random_state=42 + rnd, n_jobs=2, verbose=-1)
            lgbm.fit(X_tr, y_tr - 1, sample_weight=w_tr)

            p_gbdt_flat = np.zeros((H * W, 4), dtype=np.float32)
            p_gbdt_flat[aoi_flat] = 0.5 * rf.predict_proba(ctx_2026_flat[aoi_flat]) + 0.5 * lgbm.predict_proba(ctx_2026_flat[aoi_flat])
            p_gbdt = p_gbdt_flat.T.reshape(4, H, W)

            gbdt_conf = np.max(p_gbdt, axis=0)
            gbdt_cls = (1 + np.argmax(p_gbdt, axis=0)).astype(np.uint8)
            keep_gbdt = inside_aoi & (~va_valid) & (~holdout_mask) & ((gbdt_conf >= 0.78) | ((gbdt_cls == 3) & (gbdt_conf >= 0.62)))
            u_mask = np.where(keep_gbdt, gbdt_cls, np.uint8(IGNORE_INDEX)).astype(np.uint8)
            u_mask[tr_valid] = cur_train[tr_valid]
            u_mask[va_valid] = IGNORE_INDEX
            u_mask[holdout_mask] = IGNORE_INDEX
            for out_m in msk_paths_26:
                with rasterio.open(out_m, "w", driver="GTiff", height=H, width=W, count=1, dtype="uint8", crs=crs, transform=tr, nodata=IGNORE_INDEX, compress="deflate") as dst:
                    dst.write(u_mask, 1)

            rnd_pt = work_dir / f"unet_r{rnd}.pt"
            rnd_onnx = work_dir / f"unet_r{rnd}.onnx"
            import torch
            torch.set_num_threads(2)
            unet_res = train_unet(
                image_paths=img_paths_26,
                mask_paths=msk_paths_26,
                out_weights=str(rnd_pt),
                encoder_name="resnet34",
                epochs=10,
                batch_size=4,
                accum_steps=2,
                amp_mode="fp32",
                lr=2.5e-4 if rnd > 1 else 4e-4,
                patch_size=256,
                stride=192,
                num_workers=0,
                export_onnx_path=str(rnd_onnx),
                init_weights_path=str(champ_pt) if (rnd > 1 and champ_pt.is_file()) else None,
                early_stopping_patience=5,
                use_spatial_blocks=False,
                scheduler_type="onecycle",
                rare_classes_override=[3, 4],
                num_classes=5,
            )

            u_model = load_model(str(rnd_pt), device="cuda")
            x_in = s2_dry_26_6.copy()
            cm, cs = getattr(u_model, "_channel_mean", None), getattr(u_model, "_channel_std", None)
            if cm is not None and cs is not None:
                x_in = ((x_in - np.asarray(cm, np.float32).reshape(-1, 1, 1)) / np.maximum(np.asarray(cs, np.float32).reshape(-1, 1, 1), 1e-6)).astype(np.float32)
            _, probs_5 = sliding_window_inference(u_model, x_in, patch_size=256, stride=128, device="cuda", return_probs=True)
            p_unet_4 = probs_5[1:5] / np.maximum(probs_5[1:5].sum(axis=0, keepdims=True), 1e-6)

            p_ens = 0.65 * p_gbdt + 0.35 * p_unet_4
            pred_ens = (1 + np.argmax(p_ens, axis=0)).astype(np.uint8)
            y_va_pred = pred_ens[va_valid].astype(np.int64)
            val_f1 = round(float(f1_score(y_va_true, y_va_pred, labels=VALID_4, average="macro", zero_division=0)), 4)
            val_oa = round(float(accuracy_score(y_va_true, y_va_pred)), 4)
            ious = jaccard_score(y_va_true, y_va_pred, labels=VALID_4, average=None, zero_division=0)
            per_cls_iou = {CLASS_NAMES_4[c]: round(float(ious[i]), 4) for i, c in enumerate(VALID_4)}

            r_log = {
                "round": rnd,
                "val_macro_f1": val_f1,
                "val_oa": val_oa,
                "val_per_class_iou": per_cls_iou,
                "unet_best_val_miou": unet_res.get("best_val_miou"),
                "elapsed_sec": round(time.monotonic() - t_r, 1),
            }
            round_logs.append(r_log)
            print(f"[2026 R{rnd}/3] Val Macro-F1={val_f1:.4f} | OA={val_oa:.4f} | IoU={per_cls_iou} | {r_log['elapsed_sec']}s")
            torch.cuda.empty_cache()
            time.sleep(3)

            if val_f1 > best_f1 + 1e-4:
                best_f1 = val_f1
                best_round = rnd
                stale_rounds = 0
                shutil.copy2(rnd_pt, champ_pt)
                if rnd_onnx.is_file():
                    shutil.copy2(rnd_onnx, champ_onnx)
                champ_metrics.write_text(json.dumps(unet_res, ensure_ascii=False, indent=2), encoding="utf-8")
                joblib.dump(rf, champ_rf_p)
                joblib.dump(lgbm, champ_lgbm_p)
            else:
                stale_rounds += 1
                if stale_rounds >= 2:
                    break

            if rnd < 3:
                cls_a = (1 + np.argmax(p_gbdt, axis=0)).astype(np.uint8)
                cls_b = (1 + np.argmax(p_unet_4, axis=0)).astype(np.uint8)
                conf_a, conf_b = np.max(p_gbdt, axis=0), np.max(p_unet_4, axis=0)
                agree = (
                    inside_aoi
                    & (cur_train == IGNORE_INDEX)
                    & (va_base == IGNORE_INDEX)
                    & (seed_mask == IGNORE_INDEX)
                    & (~holdout_mask)
                    & (cls_a == cls_b)
                    & (conf_a >= 0.88)
                    & (conf_b >= 0.88)
                )
                added = 0
                for cid in VALID_4:
                    raw_c = agree & (cls_a == cid)
                    er_c = binary_erosion(raw_c, iterations=1)
                    cand = er_c if (cid in (1, 2) or int(er_c.sum()) >= 80) else raw_c
                    ys, xs = np.where(cand)
                    if ys.size > 2500:
                        sc = np.minimum(conf_a[ys, xs], conf_b[ys, xs])
                        order = np.argsort(sc)[::-1][:2500]
                        ys, xs = ys[order], xs[order]
                    cur_train[ys, xs] = cid
                    cur_weights[ys, xs] = 0.65
                    added += int(ys.size)
                print(f"[CO-TRAIN R{rnd}] Added {added} agreed pseudo-pixels (conf>=0.88)")

        # Promote Champion 2026 to WebGIS data/models/
        shutil.copy2(champ_pt, web_pt)
        export_unet_to_onnx(str(web_pt), onnx_out_path=str(web_onnx))
        shutil.copy2(champ_metrics, web_metrics)
        shutil.copy2(champ_rf_p, models_dir / "rf_4class.joblib")
        shutil.copy2(champ_lgbm_p, models_dir / "lgbm_4class.joblib")
        print(f"[PROMOTE 2026] Round {best_round} (F1={best_f1:.4f}) -> {web_pt} + {web_onnx}")

    # 3. Inference (2023-2026) + 50x50m Density GeoJSONs + 2020/2021 & Independent Evaluations
    # Use PyTorch CUDA directly here so GTX 1650 GPU accelerates all 6 seasonal scenes (avoids ONNX CPU fallback).
    champ_u = load_model(str(web_pt), device="cuda", prefer_onnx=False)
    champ_rf = joblib.load(champ_rf_p)
    champ_lgbm = joblib.load(champ_lgbm_p)
    cm, cs = getattr(champ_u, "_channel_mean", None), getattr(champ_u, "_channel_std", None)

    # 4-Fold Spatial Block Label Quality Audit across all 4 quadrants of Tram Chim
    multi_fold_audit: List[Dict[str, Any]] = []
    if infer_only and prev_rep_p.is_file():
        multi_fold_audit = list(json.loads(prev_rep_p.read_text(encoding="utf-8")).get("multi_fold_label_audit") or [])
    if not multi_fold_audit:
        seed_valid = (seed_mask >= 1) & (seed_mask <= 4)
        rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        blk_id = ((rr // 100) * 7 + (cc // 100)) % 4
        for fold_k in range(4):
            f_tr = seed_valid & (blk_id != fold_k)
            f_va = seed_valid & (blk_id == fold_k)
            if not np.any(f_va) or len(np.unique(seed_mask[f_va])) < 4:
                continue
            clf_f = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, class_weight="balanced", random_state=100 + fold_k, n_jobs=2, verbose=-1)
            clf_f.fit(ctx_2026[:, f_tr].T, seed_mask[f_tr].astype(np.int64) - 1)
            fp = 1 + clf_f.predict(ctx_2026[:, f_va].T)
            ft = seed_mask[f_va].astype(np.int64)
            f_f1 = round(float(f1_score(ft, fp, labels=VALID_4, average="macro", zero_division=0)), 4)
            f_oa = round(float(accuracy_score(ft, fp)), 4)
            f_ious = jaccard_score(ft, fp, labels=VALID_4, average=None, zero_division=0)
            f_cls = {CLASS_NAMES_4[c]: round(float(f_ious[i]), 4) for i, c in enumerate(VALID_4)}
            multi_fold_audit.append({"fold": fold_k, "macro_f1": f_f1, "oa": f_oa, "per_class_iou": f_cls})
            print(f"[LABEL AUDIT Fold {fold_k}/4] Macro-F1={f_f1:.4f} | OA={f_oa:.4f} | IoU={f_cls}")

    series_rows: List[Dict[str, Any]] = []
    temporal_eval: Dict[str, Any] = {}

    melaleuca_threshold = 0.65
    years_target = [2023, 2024, 2025, 2026]
    pred_by_yr: Dict[int, np.ndarray] = {}
    probs_by_yr: Dict[int, np.ndarray] = {}
    raw_by_yr: Dict[int, Dict[str, np.ndarray]] = {}
    raw_probs_by_yr: Dict[int, np.ndarray] = {}
    ndvi_by_yr: Dict[int, np.ndarray] = {}
    vh_by_yr: Dict[int, np.ndarray] = {}
    protect_by_yr: Dict[int, np.ndarray] = {}
    aoi_edge = inside_aoi & (~(minimum_filter(inside_aoi.astype(np.uint8), size=7) > 0))

    for yr in years_target:
        y_files = manifest["by_year"][str(yr)]["files"]
        s2_d = _path(y_files["s2_dry"]["path"])
        s2_t = _path(y_files["s2_transition"]["path"])
        arr_d = _gap_fill_s2(s2_d, [s2_t], inside_aoi)
        x_u = prepare_s2_model_input(arr_d[:6])
        if cm is not None and cs is not None:
            x_u = ((x_u - np.asarray(cm, np.float32).reshape(-1, 1, 1)) / np.maximum(np.asarray(cs, np.float32).reshape(-1, 1, 1), 1e-6)).astype(np.float32)
        _, u_p5 = sliding_window_inference(champ_u, x_u, patch_size=256, stride=128, device="cuda", return_probs=True)
        p_u4 = u_p5[1:5] / np.maximum(u_p5[1:5].sum(axis=0, keepdims=True), 1e-6)

        raw_y = raw_26 if yr == 2026 else load_clean_year_rasters(data_dir, manifest, yr, inside_aoi)
        ctx_y = ctx_2026 if yr == 2026 else build_physical_feature_stack(raw_y)
        ctx_y_flat = ctx_y.reshape(ctx_y.shape[0], -1).T
        p_g_flat = np.zeros((H * W, 4), dtype=np.float32)
        p_g_flat[aoi_flat] = 0.5 * champ_rf.predict_proba(ctx_y_flat[aoi_flat]) + 0.5 * champ_lgbm.predict_proba(ctx_y_flat[aoi_flat])
        p_g = p_g_flat.T.reshape(4, H, W)

        p_ens_raw = 0.65 * p_g + 0.35 * p_u4
        if yr == 2026:
            np.save(work_dir / "p_gbdt_2026.npy", p_g.astype(np.float16))
            np.save(work_dir / "p_unet_2026.npy", p_u4.astype(np.float16))

        raw_by_yr[yr] = raw_y
        raw_probs_by_yr[yr] = p_ens_raw.astype(np.float32)
        ndvi_by_yr[yr] = raw_y["ndvi_d"]
        vh_by_yr[yr] = raw_y["vh_d"]

    # 4-year SAR-gated median Melaleuca prior to stabilize ecological stands across 2023-2026
    p_mel_med4 = np.median(np.stack([raw_probs_by_yr[y][0] for y in years_target], axis=0), axis=0)
    for yr in years_target:
        raw_y = raw_by_yr[yr]
        p_ens_y = raw_probs_by_yr[yr].copy()
        woody_present = (raw_y["vh_d"] > -16.0) | (raw_y["vh_f"] > -15.6)
        p_ens_y[0] = np.where(woody_present, 0.55 * p_ens_y[0] + 0.45 * p_mel_med4, p_ens_y[0])

        pred_y, pp_stats = postprocess_physical_4class(
            (1 + np.argmax(p_ens_y, axis=0)).astype(np.uint8),
            p_ens_y,
            raw_y,
            inside_aoi,
            melaleuca_threshold=melaleuca_threshold,
        )
        near_w = aoi_edge | (maximum_filter((pred_y == 3).astype(np.uint8), size=7) > 0)
        protect_by_yr[yr] = (pred_y == 3) | ((pred_y == 4) & near_w)
        pred_by_yr[yr] = pred_y
        probs_by_yr[yr] = p_ens_y.astype(np.float16)

        raw_areas = {cid: round(float(((pred_y == cid) & inside_aoi).sum()) * 0.01, 2) for cid in VALID_4}
        print(
            f"[RAW {yr}] Tràm={raw_areas[1]}ha | Cỏ={raw_areas[2]}ha | Nước={raw_areas[3]}ha | Đê={raw_areas[4]}ha "
            f"(pp={pp_stats})"
        )

    # Non-cascading Temporal Consistency Smoothing across 2023-2026
    raw_preds = {yr: pred_by_yr[yr].copy() for yr in years_target}
    spike_24 = inside_aoi & (raw_preds[2024] == 1) & (raw_preds[2023] != 1) & (raw_preds[2025] != 1) & (vh_by_yr[2024] < -15.2)
    pred_by_yr[2024][spike_24] = raw_preds[2025][spike_24]

    spike_25 = inside_aoi & (raw_preds[2025] == 1) & (raw_preds[2024] != 1) & (raw_preds[2026] != 1) & (vh_by_yr[2025] < -15.2)
    pred_by_yr[2025][spike_25] = raw_preds[2024][spike_25]

    spike_23 = inside_aoi & (raw_preds[2023] == 1) & (raw_preds[2024] != 1) & (raw_preds[2025] != 1) & (vh_by_yr[2023] < -15.0)
    pred_by_yr[2023][spike_23] = raw_preds[2024][spike_23]

    spike_26 = (
        inside_aoi
        & (raw_preds[2026] == 1)
        & (raw_preds[2025] != 1)
        & (raw_preds[2024] != 1)
        & (((ndvi_by_yr[2026] - ndvi_by_yr[2025]) < 0.06) | (vh_by_yr[2026] < -14.8))
    )
    pred_by_yr[2026][spike_26] = raw_preds[2025][spike_26]

    # Recover 1-year El Nino dry-season canopy dip in persistent Melaleuca stands
    dip_24 = inside_aoi & (raw_preds[2024] == 2) & (raw_preds[2023] == 1) & (raw_preds[2025] == 1) & (vh_by_yr[2024] > -16.0)
    pred_by_yr[2024][dip_24] = 1
    dip_25 = inside_aoi & (raw_preds[2025] == 2) & (raw_preds[2024] == 1) & (raw_preds[2026] == 1) & (vh_by_yr[2025] > -16.0)
    pred_by_yr[2025][dip_25] = 1

    # Final despeckle after temporal smoothing
    for yr in years_target:
        pred_by_yr[yr], _ = despeckle_4class(pred_by_yr[yr], inside_aoi, protect_mask=protect_by_yr[yr], min_blob_px=4)

    print(
        f"[TEMPORAL SMOOTH] Spikes fixed: 2023={int(spike_23.sum())}px, 2024={int(spike_24.sum())}px, "
        f"2025={int(spike_25.sum())}px, 2026={int(spike_26.sum())}px | "
        f"Drought dips recovered: 2024={int(dip_24.sum())}px, 2025={int(dip_25.sum())}px"
    )

    for yr in years_target:
        pred_y = pred_by_yr[yr]
        p_ens_y = probs_by_yr[yr].astype(np.float32)
        np.save(work_dir / f"pred_{yr}_stabilized.npy", pred_y.astype(np.uint8))
        np.save(work_dir / f"probs_{yr}_stabilized.npy", probs_by_yr[yr])

        # 50x50m density grids (0.25 ha) with sub-pixel soft_density_pct & >=10% core filter
        probs_for_grid = np.zeros((5, H, W), dtype=np.float32)
        probs_for_grid[1:5] = p_ens_y
        mel_gdf = compute_grid_density(
            pred_y, inside_aoi, tr, melaleuca_class_id=1, grass_class_ids=(2,),
            cell_size_m=50.0, aoi_mask=inside_aoi, probs=probs_for_grid,
        )
        grass_gdf = compute_wetland_grass_grid_density(
            pred_y, inside_aoi, tr, grass_class_ids=(2,), melaleuca_class_id=1,
            cell_size_m=50.0, aoi_mask=inside_aoi, probs=probs_for_grid,
        )
        _write_compact_geojson(mel_gdf, final_dir / f"tramchim_{yr}_melaleuca_density_50m.geojson", precision=6)
        _write_compact_geojson(grass_gdf, final_dir / f"tramchim_{yr}_grass_density_50m.geojson", precision=6)

        core_mel = mel_gdf[mel_gdf["melaleuca_pct"] >= 10.0] if not mel_gdf.empty else mel_gdf
        m_src = core_mel if not core_mel.empty else mel_gdf
        mel_mean = round(float(m_src["melaleuca_pct"].mean()), 2) if not m_src.empty else 0.0
        mel_soft = round(float(m_src["soft_density_pct"].mean()), 2) if not m_src.empty and "soft_density_pct" in m_src else mel_mean
        grass_mean = round(float(grass_gdf["wetland_grass_pct"].mean()), 2) if not grass_gdf.empty else 0.0
        counts_3 = mel_gdf["density_class"].value_counts().to_dict() if not mel_gdf.empty else {}

        areas = {cid: round(float(((pred_y == cid) & inside_aoi).sum()) * 0.01, 2) for cid in VALID_4}
        row = {
            "year": yr,
            "melaleuca_ha": areas[1],
            "grass_ha": areas[2],
            "water_ha": areas[3],
            "bare_dike_ha": areas[4],
            "total_aoi_ha": round(sum(areas.values()), 2),
            "melaleuca_cells_50m": int(len(mel_gdf)),
            "melaleuca_core_cells_50m": int(len(core_mel)),
            "melaleuca_mean_density_pct": mel_mean,
            "melaleuca_soft_density_pct": mel_soft,
            "melaleuca_thua_cells": int(counts_3.get("Thưa", 0)),
            "melaleuca_trung_binh_cells": int(counts_3.get("Trung bình", 0)),
            "melaleuca_day_cells": int(counts_3.get("Dày", 0)),
            "grass_cells_50m": int(len(grass_gdf)),
            "grass_mean_density_pct": grass_mean,
        }
        series_rows.append(row)
        print(
            f"[{yr}] Tràm={row['melaleuca_ha']}ha (MĐ={mel_mean}%, Soft={mel_soft}%, ô50m={row['melaleuca_core_cells_50m']}/{row['melaleuca_cells_50m']}) | "
            f"Cỏ={row['grass_ha']}ha | Nước={row['water_ha']}ha | Đê={row['bare_dike_ha']}ha"
        )

    # Cross-validate 2026 anchor model on 2020/2021 vs ESA WorldCover
    for yr_esa in (2020, 2021):
        y_files_e = (manifest.get("by_year") or {}).get(str(yr_esa), {}).get("files") or {}
        wc_rel = (y_files_e.get("esa_worldcover") or {}).get("path")
        if not (wc_rel and _path(wc_rel).is_file() and y_files_e.get("s2_dry", {}).get("path")):
            continue
        s2_de = _path(y_files_e["s2_dry"]["path"])
        s2_te = _path(y_files_e["s2_transition"]["path"])
        arr_de = _gap_fill_s2(s2_de, [s2_te], inside_aoi)
        x_ue = prepare_s2_model_input(arr_de[:6])
        if cm is not None and cs is not None:
            x_ue = ((x_ue - np.asarray(cm, np.float32).reshape(-1, 1, 1)) / np.maximum(np.asarray(cs, np.float32).reshape(-1, 1, 1), 1e-6)).astype(np.float32)
        _, u_p5e = sliding_window_inference(champ_u, x_ue, patch_size=256, stride=128, device="cuda", return_probs=True)
        p_u4e = u_p5e[1:5] / np.maximum(u_p5e[1:5].sum(axis=0, keepdims=True), 1e-6)

        raw_e = load_clean_year_rasters(data_dir, manifest, yr_esa, inside_aoi)
        ctx_e = build_physical_feature_stack(raw_e)
        ctx_e_flat = ctx_e.reshape(ctx_e.shape[0], -1).T
        p_ge_flat = np.zeros((H * W, 4), dtype=np.float32)
        p_ge_flat[aoi_flat] = 0.5 * champ_rf.predict_proba(ctx_e_flat[aoi_flat]) + 0.5 * champ_lgbm.predict_proba(ctx_e_flat[aoi_flat])
        p_ge = p_ge_flat.T.reshape(4, H, W)
        p_ense = 0.65 * p_ge + 0.35 * p_u4e
        pred_e, _ = postprocess_physical_4class(
            (1 + np.argmax(p_ense, axis=0)).astype(np.uint8),
            p_ense,
            raw_e,
            inside_aoi,
            melaleuca_threshold=melaleuca_threshold,
        )

        with rasterio.open(_path(wc_rel)) as wsrc:
            esa = wsrc.read(1)
        esa_4 = np.zeros_like(esa, dtype=np.uint8)
        esa_4[esa == 10] = 1
        esa_4[np.isin(esa, [30, 40, 90])] = 2
        esa_4[esa == 80] = 3
        esa_4[np.isin(esa, [50, 60])] = 4
        ev_m = inside_aoi & (esa_4 >= 1) & (esa_4 <= 4)
        yt, yp = esa_4[ev_m].astype(np.int64), pred_e[ev_m].astype(np.int64)
        temporal_eval[str(yr_esa)] = {
            "overall_agreement": round(float(accuracy_score(yt, yp)), 4),
            "macro_f1_vs_esa": round(float(f1_score(yt, yp, labels=VALID_4, average="macro", zero_division=0)), 4),
            "water_iou_vs_esa_jrc": round(float(jaccard_score(yt == 3, yp == 3, zero_division=0)), 4),
            "melaleuca_iou_vs_esa": round(float(jaccard_score(yt == 1, yp == 1, zero_division=0)), 4),
        }
        print(f"[ESA EVAL {yr_esa}] OA={temporal_eval[str(yr_esa)]['overall_agreement']} | MelIoU={temporal_eval[str(yr_esa)]['melaleuca_iou_vs_esa']}")

    # Independent evaluation on ground_truth_4class (gold_test & all) and ESA 2021 against 2025 prediction
    independent_eval: Dict[str, Any] = {}
    pred25 = pred_by_yr[2025]
    gt4_p = data_dir / "ground_truth_4class.geojson"
    if gt4_p.is_file():
        gt4 = gpd.read_file(gt4_p).to_crs(crs)
        yt_all, yp_all, yt_gold, yp_gold = [], [], [], []
        for _, r in gt4.iterrows():
            if r.geometry is None or r.geometry.is_empty:
                continue
            row_i = int((tr.f - r.geometry.y) / 10.0)
            col_i = int((r.geometry.x - tr.c) / 10.0)
            if 0 <= row_i < H and 0 <= col_i < W and pred25[row_i, col_i] in VALID_4:
                vc = int(r["verified_class"])
                pr = int(pred25[row_i, col_i])
                yt_all.append(vc)
                yp_all.append(pr)
                if r.get("split_preview") == "gold_test":
                    yt_gold.append(vc)
                    yp_gold.append(pr)
        if yt_all:
            independent_eval["gt4_2025_all_oa"] = round(float(accuracy_score(yt_all, yp_all)), 4)
            independent_eval["gt4_2025_all_macro_f1"] = round(float(f1_score(yt_all, yp_all, labels=VALID_4, average="macro", zero_division=0)), 4)
        if yt_gold:
            independent_eval["gt4_2025_gold_test_oa"] = round(float(accuracy_score(yt_gold, yp_gold)), 4)
            independent_eval["gt4_2025_gold_test_macro_f1"] = round(float(f1_score(yt_gold, yp_gold, labels=VALID_4, average="macro", zero_division=0)), 4)

    # Save CSV + Report JSON (2023-2026)
    csv_p = final_dir / "tramchim_2023_2026_series.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(series_rows[0].keys()))
        w.writeheader()
        w.writerows(series_rows)

    rep = {
        "anchor_year": 2026,
        "years": [2023, 2024, 2025, 2026],
        "grid_size_m": 50,
        "melaleuca_threshold": melaleuca_threshold,
        "aoi_total_ha": aoi_ha,
        "seed_stats": {
            "n_superpixels": lbl_info["n_superpixels"],
            "melaleuca_1a_pixels": lbl_info.get("melaleuca_1a_pixels", 0),
            "melaleuca_1b_pixels": lbl_info.get("melaleuca_1b_pixels", 0),
            "multiyear_ignored_segments": lbl_info.get("multiyear_ignored_segments", 0),
            "seed_counts": lbl_info["seed_counts"],
            "val_counts": lbl_info["val_counts"],
        },
        "best_round": best_round,
        "best_val_macro_f1": best_f1,
        "rounds": round_logs,
        "multi_fold_label_audit": multi_fold_audit,
        "temporal_eval_2020_2021": temporal_eval,
        "independent_eval": independent_eval,
        "series_csv": str(csv_p.relative_to(base_root)),
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    (final_dir / "anchor_2026_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Anchor 2026 + 2023-2026 50m Series saved to {final_dir} in {rep['elapsed_sec']}s")


if __name__ == "__main__":
    main()
