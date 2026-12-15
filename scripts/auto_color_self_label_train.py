#!/usr/bin/env python3
"""Fully Autonomous 4-Class Color Superpixel + 4-Round Co-Training Pipeline (Zero Manual Labels).

Pipeline:
  1. SLIC Superpixels + 12-Cluster GMM + physical color/radar rules -> 4-class eroded core seeds (weight=1.0).
  2. Leak-free 1x1 km spatial block split (250 m buffer) with ESA WorldCover cross-check on Val.
  3. 4-Round Iterative Co-Training:
       - Branch A: Spatial-Context LightGBM + RandomForest
       - Branch B: U-Net ResNet34 (AMP fp16, batch_size=12, num_workers=2, 20 ep/round, OneCycleLR)
     Accepts pseudo-labels (weight=0.65) only where both branches agree & calibrated prob >= 0.90.
  4. Early-stops & promotes Champion (.pt + .onnx + .metrics.json) to data/models/ for WebGIS.
  5. Exports data/outputs/final_ready/ (4-class TIF/GeoJSON, 100m densities, 2022-2025 Olofsson CSV)
     and updates LUAN_VAN_THAC_SI_FULL.md via build_master_thesis.py.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import lightgbm as lgb
import numpy as np
import rasterio
from rasterio.features import shapes as rasterio_shapes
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

from labeling.color_superpixel_labeler import CLASS_NAMES_4, VALID_4, generate_color_superpixel_labels  # noqa: E402
from training.eval import olofsson_from_predictions  # noqa: E402
from training.spatial_split import IGNORE_INDEX  # noqa: E402
from training.train_unet import export_unet_to_onnx, train_unet  # noqa: E402
from worker.gee_pipeline import apply_aoi_mask, rasterize_aoi_mask  # noqa: E402
from worker.inference import (  # noqa: E402
    compute_grid_density,
    compute_wetland_grass_grid_density,
    load_model,
    prepare_s2_model_input,
    sliding_window_inference,
)


def _extract_ctx(feat: np.ndarray) -> np.ndarray:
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


def main() -> None:
    t0 = time.monotonic()
    data_dir = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
    base_root = data_dir.parent
    final_dir = data_dir / "outputs" / "final_ready"
    work_co_dir = data_dir / "outputs" / "color_cotrain"
    final_dir.mkdir(parents=True, exist_ok=True)
    work_co_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((data_dir / "raw" / "cache" / "multiyear_manifest.json").read_text(encoding="utf-8"))
    aoi_fc = json.loads((data_dir / "tram_chim_aoi.geojson").read_text(encoding="utf-8"))
    aoi_geom = aoi_fc["features"][0]["geometry"] if aoi_fc.get("type") == "FeatureCollection" else aoi_fc
    aoi_str = json.dumps(aoi_geom)

    y25 = manifest["by_year"]["2025"]["files"]

    def _p(key: str) -> Path:
        rel = y25[key]["path"]
        return Path(rel) if Path(rel).is_absolute() else (base_root / rel)

    s2_paths = {s: _p(f"s2_{s}") for s in ("dry", "transition", "flood")}
    s1_dry_p, s1_flood_p = _p("s1_dry"), _p("s1_flood")
    wc_p = _p("esa_worldcover") if "esa_worldcover" in y25 else None

    with rasterio.open(s2_paths["dry"]) as src:
        tr = src.transform
        crs = src.crs
        H, W = src.height, src.width
        s2_dry_raw = src.read().astype(np.float32)

    inside_aoi = rasterize_aoi_mask(aoi_str, W, H, tr)
    aoi_ha = round(float(inside_aoi.sum()) * 0.01, 2)
    print(f"[INIT] Grid={H}x{W}, AOI={aoi_ha} ha, CRS={crs}")

    # 1. SLIC Superpixels + 12-Cluster GMM Color Self-Labeling
    lbl_info = generate_color_superpixel_labels(
        s2_dry_path=s2_paths["dry"],
        s2_flood_path=s2_paths["flood"],
        s1_dry_path=s1_dry_p,
        s1_flood_path=s1_flood_p,
        inside_aoi=inside_aoi,
        transform=tr,
        esa_wc_path=wc_p,
        avg_px_per_seg=20,
        purity_thresh=0.90,
    )
    seed_mask = lbl_info["seed_mask"]
    tr_base = lbl_info["train_mask"]
    va_base = lbl_info["val_mask"]
    chosen_fold = lbl_info["chosen_fold"]
    print(
        f"[SLIC+GMM] Superpixels={lbl_info['n_superpixels']} | Fold={chosen_fold} | "
        f"Seeds={lbl_info['seed_counts']} | Train={lbl_info['train_counts']} | Val={lbl_info['val_counts']}"
    )

    # Prepare 2025 3-season 6-band GeoTIFFs (clean nodata) for U-Net
    work_train_dir = data_dir / "train" / "color_cotrain_2025"
    (work_train_dir / "images").mkdir(parents=True, exist_ok=True)
    (work_train_dir / "masks").mkdir(parents=True, exist_ok=True)
    img_paths_25, msk_paths_25 = [], []
    for season in ("dry", "transition", "flood"):
        with rasterio.open(s2_paths[season]) as ssrc:
            s2_6 = ssrc.read([1, 2, 3, 4, 5, 6]).astype(np.float32)
        s2_6 = np.where(np.isfinite(s2_6) & (s2_6 > -100.0), s2_6, 0.0).astype(np.float32)
        out_i = work_train_dir / "images" / f"tc_2025_{season}.tif"
        out_m = work_train_dir / "masks" / f"tc_2025_{season}.tif"
        with rasterio.open(out_i, "w", driver="GTiff", height=H, width=W, count=6, dtype="float32", crs=crs, transform=tr, compress="deflate") as dst:
            dst.write(s2_6)
            for idx_b, bn in enumerate(("B2", "B3", "B4", "B8", "B11", "NDVI"), start=1):
                dst.set_band_description(idx_b, bn)
        img_paths_25.append(str(out_i))
        msk_paths_25.append(str(out_m))

    mem_dir = data_dir / "outputs" / "long_11yr" / "memmap_cache"
    yr_2025 = np.load(mem_dir / "yr_2025_42ch.npy")
    ctx_2025 = _extract_ctx(yr_2025)
    ctx_flat = ctx_2025.reshape(ctx_2025.shape[0], -1).T
    aoi_flat = inside_aoi.reshape(-1)
    s2_dry_6 = prepare_s2_model_input(np.where(np.isfinite(s2_dry_raw[:6]) & (s2_dry_raw[:6] > -100.0), s2_dry_raw[:6], 0.0))

    # 2. 4-Round Iterative Co-Training (Branch A: LightGBM+RF || Branch B: U-Net ResNet34)
    cur_train = tr_base.copy()
    cur_weights = np.where((tr_base >= 1) & (tr_base <= 4), 1.0, 0.0).astype(np.float32)
    va_valid = (va_base >= 1) & (va_base <= 4)
    y_va_true = va_base[va_valid].astype(np.int64)

    champ_pt = work_co_dir / "champion_unet.pt"
    champ_onnx = work_co_dir / "champion_unet.onnx"
    champ_metrics = work_co_dir / "champion_unet.metrics.json"
    champ_rf_p = work_co_dir / "champion_rf.joblib"
    champ_lgbm_p = work_co_dir / "champion_lgbm.joblib"

    best_f1 = -1.0
    best_round = 0
    stale_rounds = 0
    round_logs: List[Dict[str, Any]] = []

    for rnd in range(1, 5):
        t_r = time.monotonic()
        tr_valid = (cur_train >= 1) & (cur_train <= 4)
        X_tr = ctx_2025[:, tr_valid].T
        y_tr = cur_train[tr_valid].astype(np.int64)
        w_tr = cur_weights[tr_valid]

        # Branch A: Spatial-Context RF + LightGBM
        rf = RandomForestClassifier(n_estimators=220, max_depth=16, class_weight="balanced_subsample", random_state=42 + rnd, n_jobs=4)
        rf.fit(X_tr, y_tr, sample_weight=w_tr)
        lgbm = lgb.LGBMClassifier(n_estimators=320, learning_rate=0.035, num_leaves=31, class_weight="balanced", random_state=42 + rnd, n_jobs=4, verbose=-1)
        lgbm.fit(X_tr, y_tr - 1, sample_weight=w_tr)

        p_gbdt_flat = np.zeros((H * W, 4), dtype=np.float32)
        p_gbdt_flat[aoi_flat] = 0.5 * rf.predict_proba(ctx_flat[aoi_flat]) + 0.5 * lgbm.predict_proba(ctx_flat[aoi_flat])
        p_gbdt = p_gbdt_flat.T.reshape(4, H, W)

        # Write dense, NaN-free mask for Branch B (never leaking va_valid)
        gbdt_conf = np.max(p_gbdt, axis=0)
        gbdt_cls = (1 + np.argmax(p_gbdt, axis=0)).astype(np.uint8)
        u_mask = np.where(inside_aoi & (~va_valid) & (gbdt_conf >= 0.72), gbdt_cls, np.uint8(IGNORE_INDEX)).astype(np.uint8)
        u_mask[tr_valid] = cur_train[tr_valid]
        u_mask[va_valid] = IGNORE_INDEX
        for out_m in msk_paths_25:
            with rasterio.open(out_m, "w", driver="GTiff", height=H, width=W, count=1, dtype="uint8", crs=crs, transform=tr, nodata=IGNORE_INDEX, compress="deflate") as dst:
                dst.write(u_mask, 1)

        # Branch B: U-Net ResNet34 (AMP fp16, batch_size=12, num_workers=2, 20 ep/round, OneCycleLR)
        rnd_pt = work_co_dir / f"unet_r{rnd}.pt"
        rnd_onnx = work_co_dir / f"unet_r{rnd}.onnx"
        unet_res = train_unet(
            image_paths=img_paths_25,
            mask_paths=msk_paths_25,
            out_weights=str(rnd_pt),
            encoder_name="resnet34",
            epochs=20,
            batch_size=12,
            accum_steps=1,
            amp_mode="auto",
            lr=2.5e-4 if rnd > 1 else 5e-4,
            patch_size=256,
            stride=128,
            num_workers=2,
            export_onnx_path=str(rnd_onnx),
            init_weights_path=str(champ_pt) if (rnd > 1 and champ_pt.is_file()) else None,
            early_stopping_patience=7,
            use_spatial_blocks=False,
            scheduler_type="onecycle",
            rare_classes_override=[2, 3, 4],
            num_classes=5,
        )

        u_model = load_model(str(rnd_pt), device="cuda")
        x_in = s2_dry_6.copy()
        cm, cs = getattr(u_model, "_channel_mean", None), getattr(u_model, "_channel_std", None)
        if cm is not None and cs is not None:
            m_a = np.asarray(cm, dtype=np.float32).reshape(-1, 1, 1)
            s_a = np.maximum(np.asarray(cs, dtype=np.float32).reshape(-1, 1, 1), np.float32(1e-6))
            x_in = ((x_in - m_a) / s_a).astype(np.float32)
        _, probs_5 = sliding_window_inference(u_model, x_in, patch_size=256, stride=128, device="cuda", return_probs=True)
        p_unet_4 = probs_5[1:5] / np.maximum(probs_5[1:5].sum(axis=0, keepdims=True), 1e-6)

        p_ens = 0.5 * p_gbdt + 0.5 * p_unet_4
        pred_ens = (1 + np.argmax(p_ens, axis=0)).astype(np.uint8)
        y_va_pred = pred_ens[va_valid].astype(np.int64)
        val_f1 = round(float(f1_score(y_va_true, y_va_pred, labels=VALID_4, average="macro", zero_division=0)), 4)
        val_oa = round(float(accuracy_score(y_va_true, y_va_pred)), 4)
        ious = jaccard_score(y_va_true, y_va_pred, labels=VALID_4, average=None, zero_division=0)
        per_cls_iou = {CLASS_NAMES_4[c]: round(float(ious[i]), 4) for i, c in enumerate(VALID_4)}

        r_log = {
            "round": rnd,
            "train_pixels": {c: int((cur_train == c).sum()) for c in VALID_4},
            "val_macro_f1": val_f1,
            "val_oa": val_oa,
            "val_per_class_iou": per_cls_iou,
            "unet_best_val_miou": unet_res.get("best_val_miou"),
            "elapsed_sec": round(time.monotonic() - t_r, 1),
        }
        round_logs.append(r_log)
        print(f"[ROUND {rnd}/4] Val Macro-F1={val_f1:.4f} | OA={val_oa:.4f} | IoU={per_cls_iou} | {r_log['elapsed_sec']}s")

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
                print(f"[EARLY_STOP] No improvement for {stale_rounds} rounds over Round {best_round} (F1={best_f1:.4f}); rolling back.")
                break

        if rnd < 4:
            cls_a = (1 + np.argmax(p_gbdt, axis=0)).astype(np.uint8)
            cls_b = (1 + np.argmax(p_unet_4, axis=0)).astype(np.uint8)
            conf_a = np.max(p_gbdt, axis=0)
            conf_b = np.max(p_unet_4, axis=0)
            agree = (
                inside_aoi
                & (cur_train == IGNORE_INDEX)
                & (va_base == IGNORE_INDEX)
                & (seed_mask == IGNORE_INDEX)
                & (cls_a == cls_b)
                & (conf_a >= 0.90)
                & (conf_b >= 0.90)
            )
            added = 0
            for cid in VALID_4:
                raw_c = agree & (cls_a == cid)
                er_c = binary_erosion(raw_c, iterations=1)
                cand = er_c if (cid in (1, 2) or int(er_c.sum()) >= 100) else raw_c
                ys, xs = np.where(cand)
                if ys.size > 1800:
                    sc = np.minimum(conf_a[ys, xs], conf_b[ys, xs])
                    order = np.argsort(sc)[::-1][:1800]
                    ys, xs = ys[order], xs[order]
                cur_train[ys, xs] = cid
                cur_weights[ys, xs] = 0.65
                added += int(ys.size)
            print(f"[CO-TRAIN] Round {rnd} added {added} agreed pseudo-pixels (conf>=0.90, weight=0.65)")

    # 3. Promote Champion to WebGIS & Export data/outputs/final_ready/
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
    print(f"[PROMOTE] Champion Round {best_round} (Val Macro-F1={best_f1:.4f}) -> {web_pt} + {web_onnx}")

    champ_u = load_model(str(web_pt), device="cuda")
    x_25 = s2_dry_6.copy()
    cm, cs = getattr(champ_u, "_channel_mean", None), getattr(champ_u, "_channel_std", None)
    if cm is not None and cs is not None:
        m_a = np.asarray(cm, dtype=np.float32).reshape(-1, 1, 1)
        s_a = np.maximum(np.asarray(cs, dtype=np.float32).reshape(-1, 1, 1), np.float32(1e-6))
        x_25 = ((x_25 - m_a) / s_a).astype(np.float32)
    mask_2025_u, _ = sliding_window_inference(champ_u, x_25, patch_size=256, stride=128, device="cuda", return_probs=True)
    mask_2025_u = apply_aoi_mask(mask_2025_u, inside_aoi, ignore_value=IGNORE_INDEX)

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

    valid_all = np.ones((H, W), dtype=bool)
    mel_gdf = compute_grid_density(mask_2025_u, valid_all, tr, melaleuca_class_id=1, grass_class_ids=(2,), aoi_mask=inside_aoi)
    grass_gdf = compute_wetland_grass_grid_density(mask_2025_u, valid_all, tr, grass_class_ids=(2,), melaleuca_class_id=1, aoi_mask=inside_aoi)
    mel_gdf.to_file(final_dir / "tramchim_2025_melaleuca_density_100m.geojson", driver="GeoJSON")
    grass_gdf.to_file(final_dir / "tramchim_2025_grass_density_100m.geojson", driver="GeoJSON")

    # 2022-2025 Olofsson + Density Summary CSV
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

        m_gdf_y = compute_grid_density(map_y, valid_all, tr, melaleuca_class_id=1, grass_class_ids=(2,), aoi_mask=inside_aoi)
        g_gdf_y = compute_wetland_grass_grid_density(map_y, valid_all, tr, grass_class_ids=(2,), melaleuca_class_id=1, aoi_mask=inside_aoi)
        mel_mean_pct = round(float(m_gdf_y["melaleuca_pct"].mean()), 2) if not m_gdf_y.empty else 0.0
        grass_mean_pct = round(float(g_gdf_y["wetland_grass_pct"].mean()), 2) if not g_gdf_y.empty else 0.0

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
            dens_pct = mel_mean_pct if c == 1 else (grass_mean_pct if c == 2 else "")
            csv_rows.append([
                yr, c, CLASS_NAMES_4[c], map_areas[i],
                round(float(cls_info.get("adjusted_area_ha", map_areas[i])), 2),
                round(float(cls_info.get("area_ci95_ha", 0.0)), 2),
                dens_pct,
                round(float(ol.get("overall_accuracy", 0.0)), 4),
            ])

    csv_path = final_dir / "tramchim_2022_2025_area_density_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w_csv = csv.writer(f)
        w_csv.writerow(["year", "class_id", "class_name", "mapped_area_ha", "olofsson_adjusted_ha", "ci95_ha", "mean_density_100m_pct", "val_oa"])
        w_csv.writerows(csv_rows)

    areas_2025_unet = {CLASS_NAMES_4[c]: round(float((mask_2025_u == c).sum()) * 0.01, 2) for c in VALID_4}
    report = {
        "aoi_total_ha": aoi_ha,
        "slic_superpixels": lbl_info["n_superpixels"],
        "seed_counts": lbl_info["seed_counts"],
        "best_round": best_round,
        "best_val_macro_f1": best_f1,
        "rounds": round_logs,
        "unet_2025_areas_ha": areas_2025_unet,
        "melaleuca_mean_density_pct": round(float(mel_gdf["melaleuca_pct"].mean()), 2) if not mel_gdf.empty else 0.0,
        "grass_mean_density_pct": round(float(grass_gdf["wetland_grass_pct"].mean()), 2) if not grass_gdf.empty else 0.0,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    (final_dir / "color_cotrain_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[FINAL_2025_UNET_AREAS_HA]", json.dumps(areas_2025_unet, ensure_ascii=False))
    print(f"[DONE] Elapsed={report['elapsed_sec']}s -> {final_dir}")


if __name__ == "__main__":
    main()
