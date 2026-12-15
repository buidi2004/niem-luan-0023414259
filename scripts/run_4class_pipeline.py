#!/usr/bin/env python3
"""Fast, clean 4-Class Pipeline for Tram Chim (Melaleuca, Wetland Grass, Water, Bare/Dike).

Consolidates 7 sub-classes -> 4 core classes justified by Jeffries-Matusita (JM) separability:
  1: Rừng tràm (Melaleuca)
  2: Cỏ ngập nước (Wetland Grass: Cỏ ống, Lúa ma, Cỏ năng, Sen/Súng)
  3: Mặt nước (Water)
  4: Đất trống / Đê kênh (Bare / Burned / Dikes / Canals)

Trains strictly on 2025 (3 seasons) in < 4 minutes, evaluates 5-fold CV + Gold Test (Olofsson 2014),
trains WebGIS 6-band U-Net (num_classes=5) on GTX 1650 GPU, and scans 2022-2025 for 100m density trends.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import geopandas as gpd
import lightgbm as lgb
import numpy as np
import rasterio
from rasterio.features import rasterize
from scipy.ndimage import uniform_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import QuantileTransformer

ROOT = Path(__file__).resolve().parents[1]
AI_WORKER_DIR = ROOT / "ai_worker"
for _p in (str(AI_WORKER_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from labeling.jm_distance import jm_matrix, merge_pairs_below  # noqa: E402
from training.eval import fit_temperature_scaling, olofsson_from_predictions  # noqa: E402
from training.spatial_split import IGNORE_INDEX, build_split_masks  # noqa: E402
from training.thesis_stats import mcnemar_test  # noqa: E402
from training.train_unet import train_unet  # noqa: E402
from worker.gee_pipeline import apply_aoi_mask, rasterize_aoi_mask  # noqa: E402
from worker.inference import compute_grid_density, compute_wetland_grass_grid_density  # noqa: E402

REMAP_7_TO_4 = {1: 1, 2: 2, 3: 2, 4: 2, 5: 3, 6: 4, 7: 4}
CLASS_NAMES_4 = {
    1: "Rừng tràm",
    2: "Cỏ ngập nước",
    3: "Mặt nước",
    4: "Đất trống / Đê kênh",
}
VALID_4 = [1, 2, 3, 4]


def _extract_ctx(feat: np.ndarray) -> np.ndarray:
    key_idx = [s + ch for s in (0, 14, 28) for ch in (5, 7, 9, 10) if s + ch < feat.shape[0]]
    out = [feat]
    for k in (3, 7):
        for i in key_idx:
            out.append(uniform_filter(feat[i], size=k, mode="nearest")[None, ...])
    return np.concatenate(out, axis=0).astype(np.float32)


def _align_year_on_train(arr: np.ndarray, tr_mask_2d: np.ndarray, eval_mask_2d: np.ndarray) -> np.ndarray:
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


def build_4class_reference(src_geojson: Path, out_geojson: Path, per_class: int = 40, seed: int = 42) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(src_geojson)
    gdf["orig_class"] = gdf.get("verified_class", gdf.get("class_id", 0)).astype(int)
    gdf["verified_class"] = gdf["orig_class"].map(REMAP_7_TO_4)
    gdf = gdf[gdf["verified_class"].isin(VALID_4)].copy()

    # Balance to per_class per split_preview proportionally (6 fixed_val, 6 gold_test, 28 train)
    rng = np.random.default_rng(seed)
    parts = []
    for cid in VALID_4:
        sub = gdf[gdf["verified_class"] == cid]
        for sp, target in (("fixed_val", 6), ("gold_test", 6), ("train", per_class - 12)):
            sp_df = sub[sub["split_preview"] == sp]
            if len(sp_df) > target:
                idx = rng.choice(len(sp_df), size=target, replace=False)
                sp_df = sp_df.iloc[idx]
            parts.append(sp_df)
    out_gdf = gpd.GeoDataFrame(
        np.concatenate([p.values for p in parts], axis=0),
        columns=gdf.columns,
        crs=gdf.crs,
    )
    out_gdf["geometry"] = gpd.GeoSeries(out_gdf["geometry"], crs=gdf.crs)
    out_gdf = out_gdf.set_geometry("geometry")
    out_p = Path(out_geojson)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(out_gdf.to_json(), encoding="utf-8")
    return out_gdf


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Fast 4-Class Tram Chim Pipeline")
    parser.add_argument(
        "--labels",
        type=str,
        default="",
        help="Optional GeoJSON path (e.g. data/processed/web_labels.geojson with class_id 1..4). Auto-detected if present.",
    )
    args, _ = parser.parse_known_args()

    t0 = time.monotonic()
    data_dir = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
    base_root = data_dir.parent
    out_dir = data_dir / "outputs" / "four_class"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((data_dir / "raw" / "cache" / "multiyear_manifest.json").read_text(encoding="utf-8"))
    aoi_fc = json.loads((data_dir / "tram_chim_aoi.geojson").read_text(encoding="utf-8"))
    aoi_geom = aoi_fc["features"][0]["geometry"] if aoi_fc.get("type") == "FeatureCollection" else aoi_fc
    aoi_str = json.dumps(aoi_geom)

    ref_2025_p = Path(manifest["by_year"]["2025"]["files"]["s2_dry"]["path"])
    if not ref_2025_p.is_absolute():
        ref_2025_p = base_root / ref_2025_p
    with rasterio.open(ref_2025_p) as s:
        tr = s.transform
        crs = s.crs
        H, W = s.height, s.width
    inside_aoi = rasterize_aoi_mask(aoi_str, W, H, tr)

    # 1. Build 4-class reference (prefer clean Mini QGIS web_labels.geojson if present) & compute JM 7 vs 4
    gt_7_gdf = gpd.read_file(data_dir / "ground_truth_gps.geojson").to_crs("EPSG:32648")
    web_labels_p = Path(args.labels) if args.labels else (data_dir / "processed" / "web_labels.geojson")
    use_web_labels = False
    if web_labels_p.is_file():
        tmp_gdf = gpd.read_file(web_labels_p)
        cls_col = "class_id" if "class_id" in tmp_gdf.columns else ("verified_class" if "verified_class" in tmp_gdf.columns else None)
        if cls_col and len(tmp_gdf) >= 12 and tmp_gdf[cls_col].dropna().astype(int).between(1, 4).all():
            gt_4_gdf = tmp_gdf.to_crs("EPSG:32648").copy()
            gt_4_gdf["verified_class"] = gt_4_gdf[cls_col].astype(int)
            use_web_labels = True
            print(f"[LABELS] Using manual 4-class labels from {web_labels_p} ({len(gt_4_gdf)} features)")

    if not use_web_labels:
        gt_4_gdf = build_4class_reference(data_dir / "ground_truth_gps.geojson", data_dir / "ground_truth_4class.geojson").to_crs("EPSG:32648")
        print(f"[LABELS] Using consolidated 4-class reference ({len(gt_4_gdf)} features)")

    def _rasterize_gt(gdf_in):
        shapes = []
        for _, r in gdf_in.iterrows():
            if r.geometry is None or r.geometry.is_empty:
                continue
            cid = int(r["verified_class"])
            if r.geometry.geom_type in {"Point", "MultiPoint"}:
                g = r.geometry.buffer(30.0)
            elif r.geometry.geom_type in {"LineString", "MultiLineString"}:
                buf_m = float(r.get("buffer_m") or 10.0) if hasattr(r, "get") else 10.0
                g = r.geometry.buffer(max(5.0, min(50.0, buf_m)))
            else:
                g = r.geometry
            shapes.append((g, cid))
        m = rasterize(shapes, out_shape=(H, W), transform=tr, fill=IGNORE_INDEX, dtype="uint8", all_touched=True)
        m[~inside_aoi] = IGNORE_INDEX
        return m

    mask_7 = _rasterize_gt(gt_7_gdf)
    mask_4 = _rasterize_gt(gt_4_gdf)

    mem_dir = data_dir / "outputs" / "long_11yr" / "memmap_cache"
    yr_2025 = np.load(mem_dir / "yr_2025_42ch.npy")
    ctx_2025 = _extract_ctx(yr_2025)

    # JM comparison on key seasonal physical features
    jm_feat_idx = [s + ch for s in (0, 14, 28) for ch in (5, 7, 9, 10)]
    tr_7, _, _, _ = build_split_masks(mask_7, tr, fold=0, n_folds=5, buffer_m=250.0)
    v7 = (tr_7 >= 1) & (tr_7 <= 7)
    jm_7_dict = jm_matrix(yr_2025[jm_feat_idx][:, v7].T, tr_7[v7], class_ids=list(range(1, 8)))
    jm_7_weak = merge_pairs_below(jm_7_dict, threshold=1.0)
    jm_7 = {"min_jm": min(jm_7_dict.values()) if jm_7_dict else 0.0, "weak_pairs": jm_7_weak}

    tr_4_0, va_4_0, gold_4, _ = build_split_masks(mask_4, tr, fold=0, n_folds=5, buffer_m=250.0)
    v4 = (tr_4_0 >= 1) & (tr_4_0 <= 4)
    jm_4_dict = jm_matrix(yr_2025[jm_feat_idx][:, v4].T, tr_4_0[v4], class_ids=VALID_4)
    jm_4_weak = merge_pairs_below(jm_4_dict, threshold=1.0)
    jm_4 = {"min_jm": min(jm_4_dict.values()) if jm_4_dict else 0.0, "weak_pairs": jm_4_weak}
    print(f"[JM] 7-class min_JM={jm_7['min_jm']:.4f} (pairs<1.0={len(jm_7['weak_pairs'])}) | 4-class min_JM={jm_4['min_jm']:.4f} (pairs<1.0={len(jm_4['weak_pairs'])})")

    # 2. Spatial 5-fold CV on 2025 (RF, LightGBM, ExtraTrees)
    cv_scores: Dict[str, List[float]] = {"RandomForest": [], "LightGBM": [], "Ensemble(RF+LGBM)": []}
    cv_oa: Dict[str, List[float]] = {"RandomForest": [], "LightGBM": [], "Ensemble(RF+LGBM)": []}
    split_counts_4 = []
    for fold in range(5):
        tr_m, va_m, te_m, _ = build_split_masks(mask_4, tr, fold=fold, n_folds=5, buffer_m=250.0)
        tr_v, va_v = (tr_m >= 1) & (tr_m <= 4), (va_m >= 1) & (va_m <= 4)
        if fold == 0:
            for c in VALID_4:
                split_counts_4.append({
                    "class": c,
                    "name": CLASS_NAMES_4[c],
                    "train_px": int((tr_m == c).sum()),
                    "val_px": int((va_m == c).sum()),
                    "test_px": int((te_m == c).sum()),
                })
        X_tr, y_tr = ctx_2025[:, tr_v].T, tr_m[tr_v].astype(np.int64)
        X_va, y_va = ctx_2025[:, va_v].T, va_m[va_v].astype(np.int64)

        rf = RandomForestClassifier(n_estimators=250, max_depth=18, class_weight="balanced_subsample", random_state=42 + fold, n_jobs=4)
        rf.fit(X_tr, y_tr)
        p_rf = rf.predict_proba(X_va)

        lgbm = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, class_weight="balanced", random_state=42 + fold, n_jobs=4, verbose=-1)
        lgbm.fit(X_tr, y_tr - 1)
        p_lg = lgbm.predict_proba(X_va)

        p_ens = 0.5 * p_rf + 0.5 * p_lg
        for name, pr in (("RandomForest", p_rf), ("LightGBM", p_lg), ("Ensemble(RF+LGBM)", p_ens)):
            pred = np.argmax(pr, axis=1) + 1
            cv_scores[name].append(float(f1_score(y_va, pred, labels=VALID_4, average="macro", zero_division=0)))
            cv_oa[name].append(float(accuracy_score(y_va, pred)))

    cv_summary = {
        k: {
            "macro_f1_mean": round(float(np.mean(v)), 4),
            "macro_f1_sd": round(float(np.std(v, ddof=1)), 4),
            "oa_mean": round(float(np.mean(cv_oa[k])), 4),
        }
        for k, v in cv_scores.items()
    }
    print("[5-FOLD_CV_4CLASS]", json.dumps(cv_summary, ensure_ascii=False))

    # 3. Train final 2025 RF + LightGBM on train+val (excluding Gold Test!) & evaluate Gold Test once
    tv_mask = ((tr_4_0 >= 1) & (tr_4_0 <= 4)) | ((va_4_0 >= 1) & (va_4_0 <= 4))
    y_tv = np.where((tr_4_0 >= 1) & (tr_4_0 <= 4), tr_4_0, va_4_0)
    rf_2025 = RandomForestClassifier(n_estimators=300, max_depth=18, class_weight="balanced_subsample", random_state=42, n_jobs=4)
    rf_2025.fit(ctx_2025[:, tv_mask].T, y_tv[tv_mask])
    lgbm_2025 = lgb.LGBMClassifier(n_estimators=450, learning_rate=0.03, num_leaves=31, class_weight="balanced", random_state=42, n_jobs=4, verbose=-1)
    lgbm_2025.fit(ctx_2025[:, tv_mask].T, y_tv[tv_mask] - 1)

    # Temperature scaling on Fold 0 val
    va_v0 = (va_4_0 >= 1) & (va_4_0 <= 4)
    p_va_ens = 0.5 * rf_2025.predict_proba(ctx_2025[:, va_v0].T) + 0.5 * lgbm_2025.predict_proba(ctx_2025[:, va_v0].T)
    temp_info = fit_temperature_scaling(np.log(np.clip(p_va_ens, 1e-6, 1.0)), va_4_0[va_v0].astype(np.int64) - 1)

    # Full 2025 map prediction & Gold Test Olofsson
    flat_ctx = ctx_2025.reshape(ctx_2025.shape[0], -1).T
    aoi_flat = inside_aoi.reshape(-1)
    probs_2025 = np.zeros((H * W, 4), dtype=np.float32)
    probs_2025[aoi_flat] = 0.5 * rf_2025.predict_proba(flat_ctx[aoi_flat]) + 0.5 * lgbm_2025.predict_proba(flat_ctx[aoi_flat])
    pred_map_2025 = (np.argmax(probs_2025, axis=1) + 1).reshape(H, W).astype(np.uint8)
    pred_map_2025 = apply_aoi_mask(pred_map_2025, inside_aoi, ignore_value=IGNORE_INDEX)

    te_v = (gold_4 >= 1) & (gold_4 <= 4)
    gold_true = gold_4[te_v].astype(np.int64)
    gold_pred_ens = pred_map_2025[te_v].astype(np.int64)
    gold_pred_rf = rf_2025.predict(ctx_2025[:, te_v].T)
    gold_f1 = round(float(f1_score(gold_true, gold_pred_ens, labels=VALID_4, average="macro", zero_division=0)), 4)
    gold_oa = round(float(accuracy_score(gold_true, gold_pred_ens)), 4)
    mc = mcnemar_test(gold_true, gold_pred_ens, gold_pred_rf)
    map_areas_4 = [float((pred_map_2025 == c).sum()) * 0.01 for c in VALID_4]
    ol = olofsson_from_predictions(
        y_true=gold_true,
        y_pred=gold_pred_ens,
        map_areas_ha=map_areas_4,
        labels=VALID_4,
        class_names=[CLASS_NAMES_4[c] for c in VALID_4],
    )
    print(f"[GOLD_TEST_4CLASS] F1={gold_f1}, OA={gold_oa}, Olofsson OA={ol['overall_accuracy']} ± {ol['overall_accuracy_ci95']}")

    # 4. Train fast WebGIS 6-band U-Net (num_classes=5 -> 0..4) strictly on 2025 3 seasons (< 90s on GPU!)
    work_4_dir = data_dir / "train" / "webgis_4class_2025"
    (work_4_dir / "images").mkdir(parents=True, exist_ok=True)
    (work_4_dir / "masks").mkdir(parents=True, exist_ok=True)

    # Clean 2025 mask from Ensemble high-confidence (prob >= 0.70) + human points
    best_p_2025 = np.max(probs_2025, axis=1).reshape(H, W)
    clean_2025_mask = np.where(inside_aoi & (best_p_2025 >= 0.70), pred_map_2025, np.uint8(IGNORE_INDEX))
    clean_2025_mask[tv_mask] = y_tv[tv_mask]

    img_paths_4, msk_paths_4 = [], []
    y25_files = manifest["by_year"]["2025"]["files"]
    for season in ("dry", "transition", "flood"):
        s2_rel = y25_files[f"s2_{season}"]["path"]
        s2_p = Path(s2_rel) if Path(s2_rel).is_absolute() else (base_root / s2_rel)
        with rasterio.open(s2_p) as src:
            s2_6 = src.read([1, 2, 3, 4, 5, 6]).astype(np.float32)
        out_i = work_4_dir / "images" / f"tc_2025_{season}.tif"
        out_m = work_4_dir / "masks" / f"tc_2025_{season}.tif"
        with rasterio.open(out_i, "w", driver="GTiff", height=H, width=W, count=6, dtype="float32", crs=crs, transform=tr, compress="deflate") as dst:
            dst.write(s2_6)
            for idx, bn in enumerate(("B2", "B3", "B4", "B8", "B11", "NDVI"), start=1):
                dst.set_band_description(idx, bn)
        with rasterio.open(out_m, "w", driver="GTiff", height=H, width=W, count=1, dtype="uint8", crs=crs, transform=tr, nodata=IGNORE_INDEX, compress="deflate") as dst:
            dst.write(clean_2025_mask, 1)
        img_paths_4.append(str(out_i))
        msk_paths_4.append(str(out_m))

    models_dir = data_dir / "models"
    unet_res = train_unet(
        image_paths=img_paths_4,
        mask_paths=msk_paths_4,
        out_weights=str(models_dir / "unet_resnet34.pt"),
        encoder_name="resnet34",
        epochs=35,
        batch_size=8,
        accum_steps=2,
        amp_mode="auto",
        lr=5e-4,
        patch_size=256,
        stride=128,
        num_workers=0,
        export_onnx_path=str(models_dir / "unet_resnet34.onnx"),
        init_weights_path=None,
        early_stopping_patience=10,
        use_spatial_blocks=True,
        scheduler_type="onecycle",
        rare_classes_override=[2, 3, 4],
        num_classes=5,
    )
    (models_dir / "unet_resnet34.metrics.json").write_text(json.dumps(unet_res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[WEBGIS_UNET_4CLASS]", json.dumps({
        k: unet_res.get(k) for k in ("best_val_miou", "per_class_iou", "oversampled_rare_patches", "temperature", "device")
    }, ensure_ascii=False))

    # 5. Scan 2022-2025 using the 2025 model (with Per-Year Quantile alignment on train blocks)
    valid_all = np.ones((H, W), dtype=bool)
    trend_4yr = []
    loyo_rows = []
    for yr in (2022, 2023, 2024, 2025):
        arr_y = np.load(mem_dir / f"yr_{yr}_42ch.npy")
        ctx_y = _align_year_on_train(arr_y, (tr_4_0 >= 1) & (tr_4_0 <= 4), inside_aoi)
        flat_y = ctx_y.reshape(ctx_y.shape[0], -1).T
        pr_y = np.zeros((H * W, 4), dtype=np.float32)
        pr_y[aoi_flat] = 0.5 * rf_2025.predict_proba(flat_y[aoi_flat]) + 0.5 * lgbm_2025.predict_proba(flat_y[aoi_flat])
        map_y = (np.argmax(pr_y, axis=1) + 1).reshape(H, W).astype(np.uint8)
        map_y = apply_aoi_mask(map_y, inside_aoi, ignore_value=IGNORE_INDEX)

        # 100m grid density for Melaleuca (1) & Wetland Grass (2)
        mel_gdf = compute_grid_density(map_y, valid_all, tr, melaleuca_class_id=1, grass_class_ids=(2,), aoi_mask=inside_aoi)
        grass_gdf = compute_wetland_grass_grid_density(map_y, valid_all, tr, grass_class_ids=(2,), melaleuca_class_id=1, aoi_mask=inside_aoi)

        mel_ha = round(float((map_y == 1).sum()) * 0.01, 2)
        grass_ha = round(float((map_y == 2).sum()) * 0.01, 2)
        water_ha = round(float((map_y == 3).sum()) * 0.01, 2)
        bare_ha = round(float((map_y == 4).sum()) * 0.01, 2)
        trend_4yr.append({
            "year": yr,
            "melaleuca_ha": mel_ha,
            "grass_ha": grass_ha,
            "water_ha": water_ha,
            "bare_dike_ha": bare_ha,
            "melaleuca_mean_density_pct": round(float(mel_gdf["melaleuca_pct"].mean()), 2) if not mel_gdf.empty else 0.0,
            "grass_mean_density_pct": round(float(grass_gdf["wetland_grass_pct"].mean()), 2) if not grass_gdf.empty else 0.0,
            "melaleuca_cells_100m": int(len(mel_gdf)),
            "grass_cells_100m": int(len(grass_gdf)),
        })
        val_f1_y = round(float(f1_score(va_4_0[va_v0], map_y[va_v0], labels=VALID_4, average="macro", zero_division=0)), 4)
        loyo_rows.append({"year": yr, "macro_f1_on_2025_val": val_f1_y})

    res_4 = {
        "schema": "4_core_classes",
        "class_names": CLASS_NAMES_4,
        "jm_7class_min": round(float(jm_7["min_jm"]), 4),
        "jm_7class_weak_pairs_count": len(jm_7["weak_pairs"]),
        "jm_4class_min": round(float(jm_4["min_jm"]), 4),
        "jm_4class_weak_pairs_count": len(jm_4["weak_pairs"]),
        "split_counts_fold0": split_counts_4,
        "cv_5fold": cv_summary,
        "gold_test": {
            "macro_f1": gold_f1,
            "overall_accuracy": gold_oa,
            "mcnemar_vs_rf": mc,
            "temperature": temp_info["temperature"],
            "olofsson": ol,
        },
        "webgis_unet_4class": {
            "best_val_miou": unet_res.get("best_val_miou"),
            "per_class_iou": unet_res.get("per_class_iou"),
            "oversampled_rare_patches": unet_res.get("oversampled_rare_patches"),
            "temperature": unet_res.get("temperature"),
        },
        "trend_2022_2025": trend_4yr,
        "cross_year_scan": loyo_rows,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    (out_dir / "four_class_results.json").write_text(json.dumps(res_4, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save report in data/outputs/reports/index.json for WebGIS Thesis Tab
    reports_dir = data_dir / "outputs" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    idx_p = reports_dir / "index.json"
    idx_data = json.loads(idx_p.read_text(encoding="utf-8")) if idx_p.is_file() else {"reports": []}
    now_iso = datetime.now().isoformat(timespec="seconds")
    rep_entry = {
        "id": "exp_4class_core_2025",
        "title": "4 Lớp Cốt lõi (2025 Train + 2022–2025 Scan)",
        "category": "4-Class Core Pipeline",
        "created_at": now_iso,
        "reference_type": "independent_external_consensus",
        "macro_f1": gold_f1,
        "overall_accuracy": ol["overall_accuracy"],
        "summary": f"Gold F1={gold_f1}, Olofsson OA={ol['overall_accuracy']}, WebGIS U-Net mIoU={unet_res.get('best_val_miou')}",
        "json_path": "data/outputs/reports/exp_4class_core_2025.json",
        "md_path": "data/outputs/reports/exp_4class_core_2025.md",
    }
    (reports_dir / "exp_4class_core_2025.json").write_text(json.dumps(res_4, ensure_ascii=False, indent=2), encoding="utf-8")
    md_4 = "\n".join([
        "# Báo cáo 4 Lớp Cốt lõi (Rừng tràm, Cỏ ngập nước, Mặt nước, Đất trống / Đê kênh)",
        f"- **Chứng minh JM (7 → 4 lớp):** `min_JM` tăng từ `{jm_7['min_jm']:.4f}` (`{len(jm_7['weak_pairs'])}` cặp yếu) lên `{jm_4['min_jm']:.4f}` (`{len(jm_4['weak_pairs'])}` cặp yếu).",
        f"- **5-Fold CV (2025):** RF = `{cv_summary['RandomForest']['macro_f1_mean']}`, LightGBM = `{cv_summary['LightGBM']['macro_f1_mean']}`, Ensemble = `{cv_summary['Ensemble(RF+LGBM)']['macro_f1_mean']}`.",
        f"- **Gold Test:** Macro-F1 = `{gold_f1}`, Olofsson OA = `{ol['overall_accuracy']} ± {ol['overall_accuracy_ci95']}`.",
        f"- **WebGIS U-Net (6 băng, 4 lớp):** `best_val_miou = {unet_res.get('best_val_miou')}`, `per_class_iou = {unet_res.get('per_class_iou')}`.",
    ])
    (reports_dir / "exp_4class_core_2025.md").write_text(md_4, encoding="utf-8")
    reports_list = [r for r in idx_data.get("reports", []) if r.get("id") != "exp_4class_core_2025"]
    reports_list.insert(0, rep_entry)
    idx_p.write_text(json.dumps({"generated_at": now_iso, "reports": reports_list}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[4CLASS_DONE] elapsed={res_4['elapsed_sec']}s")


if __name__ == "__main__":
    main()
