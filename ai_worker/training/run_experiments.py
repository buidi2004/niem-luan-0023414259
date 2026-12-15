"""Automated Phase 5 experiment runner: JM matrix, Spatial 5-fold CV (RF vs U-Net ablation), Gold Test CI, 100m coverage."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import rasterio
import torch
from rasterio.transform import from_origin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, jaccard_score

from labeling.jm_distance import jm_matrix, merge_pairs_below
from labeling.physics_rules import paint_easy_classes
from training.eval import (
    apply_temperature_to_logits,
    block_bootstrap_ci,
    fit_temperature_scaling,
    olofsson_from_predictions,
)
from training.spatial_split import (
    IGNORE_INDEX,
    apply_channel_standardization,
    build_split_masks,
    compute_block_ids,
    compute_channel_stats,
)
from training.train_unet import train_unet
from worker.inference import compute_grid_density, prepare_s2_model_input, sliding_window_inference


def _build_synthetic_benchmark(out_dir: Path, seed: int = 42):
    """Create a deterministic 400x400 (4x4 km, 10m) EPSG:32648 benchmark scene when GEE GeoTIFFs are absent."""
    rng = np.random.default_rng(seed)
    h, w = 400, 400
    transform = from_origin(550000.0, 1190000.0, 10.0, 10.0)

    # 7 classes with distinct multispectral signatures (B2, B3, B4, B8, B11)
    class_means = {
        1: [420, 560, 460, 2200, 1100],   # Rừng tràm
        2: [520, 780, 620, 3100, 1650],   # Cỏ / Lúa ma
        3: [600, 740, 720, 2100, 1450],   # Đồng cỏ năng
        4: [480, 690, 540, 1750, 950],    # Sen / Súng
        5: [460, 610, 480, 320, 190],     # Mặt nước
        6: [950, 1150, 1280, 1650, 2300], # Đất trống / cháy
        7: [1100, 1300, 1400, 1950, 2100],# Đê / Kênh
    }

    mask = np.full((h, w), IGNORE_INDEX, dtype=np.uint8)
    img = np.zeros((6, h, w), dtype=np.float32)

    # Tile spatial class patches across all 16 1x1 km blocks so train/val/test all contain all classes
    for by in range(4):
        for bx in range(4):
            y0, x0 = by * 100, bx * 100
            for cid in range(1, 8):
                ry = y0 + ((cid - 1) // 3) * 30 + 5
                rx = x0 + ((cid - 1) % 3) * 30 + 5
                mask[ry : ry + 24, rx : rx + 24] = cid

    for cid, means in class_means.items():
        sel = mask == cid
        n_px = int(sel.sum())
        for ch in range(5):
            img[ch, sel] = rng.normal(means[ch], 65.0, size=n_px).clip(50.0, 5000.0)
    bg = mask == IGNORE_INDEX
    for ch in range(5):
        img[ch, bg] = rng.normal(700.0, 120.0, size=int(bg.sum())).clip(50.0, 5000.0)
    img[5] = (img[3] - img[2]) / (img[3] + img[2] + 1e-6)

    img_path = out_dir / "bench_s2.tif"
    msk_path = out_dir / "bench_mask.tif"
    for p, arr, nd in ((img_path, img, None), (msk_path, mask, IGNORE_INDEX)):
        with rasterio.open(
            p,
            "w",
            driver="GTiff",
            height=h,
            width=w,
            count=1 if arr.ndim == 2 else arr.shape[0],
            dtype=str(arr.dtype),
            crs="EPSG:32648",
            transform=transform,
            nodata=nd,
        ) as dst:
            if arr.ndim == 2:
                dst.write(arr, 1)
            else:
                dst.write(arr)
                dst.descriptions = ("B2", "B3", "B4", "B8", "B11", "NDVI")
    return str(img_path), str(msk_path), img, mask, transform


def run_all_experiments(out_dir: str = "data/outputs", seed: int = 42) -> Dict[str, object]:
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    raw_img = Path("data/raw/tramchim_2025_dry.tif")
    raw_msk = Path("data/processed/web_mask_2025.tif")
    if raw_img.is_file() and raw_msk.is_file():
        data_mode = "real_gee_data"
        img_path, msk_path = str(raw_img), str(raw_msk)
        with rasterio.open(img_path) as src:
            img = src.read()
            transform = src.transform
        with rasterio.open(msk_path) as msrc:
            mask = msrc.read(1).astype(np.uint8)
    else:
        data_mode = "synthetic_benchmark"
        img_path, msk_path, img, mask, transform = _build_synthetic_benchmark(out_p, seed=seed)

    norm_img = prepare_s2_model_input(img, crs="EPSG:32648")
    classes = [1, 2, 3, 4, 5, 6, 7]

    # 1. JM Separability Matrix
    jm = jm_matrix(norm_img, mask, classes)
    jm_merges = merge_pairs_below(jm, threshold=1.0)

    # 2. Physics rules coverage check
    mndwi = (img[1] - img[4]) / (img[1] + img[4] + 1e-6)
    vv_sim = np.where(mask == 5, -18.5, -11.0).astype(np.float32)
    dnbr_sim = np.where(mask == 6, 0.35, 0.0).astype(np.float32)
    dike_sim = mask == 7
    easy = paint_easy_classes(mndwi, vv_sim, dnbr_sim, dike_sim)

    # 3. Spatial 5-Fold CV Ablation (RF 5-band vs RF 6-band vs U-Net 6-band)
    rf5_f1, rf6_f1, unet_f1, unet_iou = [], [], [], []
    last_unet_path = str(out_p / "ablation_unet_f0.pt")
    last_split_meta = {}
    _, _, test_mask, _ = build_split_masks(mask, transform, fold=0, n_folds=5, seed=seed)

    for fold in range(5):
        tr_m, va_m, _, split_meta = build_split_masks(mask, transform, fold=fold, n_folds=5, seed=seed)
        last_split_meta = split_meta
        c_mean, c_std = compute_channel_stats([norm_img], [tr_m], ignore_index=IGNORE_INDEX)
        x_std = apply_channel_standardization(norm_img, c_mean, c_std)

        tr_idx = (tr_m >= 1) & (tr_m <= 7)
        va_idx = (va_m >= 1) & (va_m <= 7)
        feat_6 = np.transpose(x_std, (1, 2, 0)).reshape(-1, 6)
        tr_flat, va_flat = tr_idx.reshape(-1), va_idx.reshape(-1)
        y_tr = tr_m.reshape(-1)[tr_flat]
        y_va = va_m.reshape(-1)[va_flat]

        clf5 = RandomForestClassifier(n_estimators=30, random_state=seed + fold, n_jobs=-1)
        clf5.fit(feat_6[tr_flat, :5], y_tr)
        rf5_f1.append(float(f1_score(y_va, clf5.predict(feat_6[va_flat, :5]), average="macro", zero_division=0)))

        clf6 = RandomForestClassifier(n_estimators=30, random_state=seed + fold, n_jobs=-1)
        clf6.fit(feat_6[tr_flat], y_tr)
        rf6_f1.append(float(f1_score(y_va, clf6.predict(feat_6[va_flat]), average="macro", zero_division=0)))

        u_path = str(out_p / f"ablation_unet_f{fold}.pt")
        u_sum = train_unet(
            [img_path],
            [msk_path],
            u_path,
            encoder_name="resnet34",
            epochs=2,
            batch_size=2,
            accum_steps=1,
            stride=256,
            fold=fold,
            n_folds=5,
        )
        unet_f1.append(float(u_sum["history"][-1]["val_f1"]) if u_sum["history"] else 0.0)
        unet_iou.append(float(u_sum["best_val_miou"]))
        if fold == 0:
            last_unet_path = u_path

    # 4. Gold Test Set Evaluation (RF6 & U-Net fold 0) + Block Bootstrap CI + Olofsson (2014)
    tr0, _, te0, _ = build_split_masks(mask, transform, fold=0, n_folds=5, seed=seed)
    c_mean0, c_std0 = compute_channel_stats([norm_img], [tr0], ignore_index=IGNORE_INDEX)
    x_std0 = apply_channel_standardization(norm_img, c_mean0, c_std0)

    # RF6 on Gold Test
    tr_flat0 = ((tr0 >= 1) & (tr0 <= 7)).reshape(-1)
    te_flat0 = ((te0 >= 1) & (te0 <= 7)).reshape(-1)
    feat0 = np.transpose(x_std0, (1, 2, 0)).reshape(-1, 6)
    clf_best = RandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=-1).fit(
        feat0[tr_flat0], tr0.reshape(-1)[tr_flat0]
    )
    rf_test_pred_full = clf_best.predict(feat0).reshape(mask.shape).astype(np.uint8)
    bx, by, _ = compute_block_ids(mask.shape[0], mask.shape[1], transform, block_size_m=1000.0)
    block_groups = (bx * 10000 + by).astype(np.int64)
    rf_gold_ci = block_bootstrap_ci(te0, rf_test_pred_full, block_groups, classes=classes, n_boot=200, seed=seed)

    # U-Net on Gold Test
    ckpt = torch.load(last_unet_path, map_location="cpu", weights_only=False)
    from training.train_unet import build_model

    unet_model = build_model(encoder_name="resnet34", in_channels=6, classes=8)
    unet_model.load_state_dict(ckpt["model_state_dict"])
    unet_model.eval()
    unet_pred_mask, unet_probs = sliding_window_inference(
        unet_model, x_std0, patch_size=256, stride=128, device="cpu", use_tta=False, return_probs=True
    )
    unet_gold_ci = block_bootstrap_ci(te0, unet_pred_mask, block_groups, classes=classes, n_boot=200, seed=seed)

    # Olofsson (2014) on Gold Test (RF6): rows=y_pred (mapped), cols=y_true (reference)
    yt_gold = te0.reshape(-1)[te_flat0]
    yp_gold = rf_test_pred_full.reshape(-1)[te_flat0]
    mapped_ha = [float((rf_test_pred_full == c).sum()) * 0.01 for c in classes]
    olofsson = olofsson_from_predictions(yt_gold, yp_gold, mapped_ha, labels=classes, class_names=[f"Class_{c}" for c in classes])

    # 5. 100m Grid Melaleuca Coverage Error
    valid_all = np.ones_like(mask, dtype=bool)
    gdf_true = compute_grid_density(np.where(mask == 1, 1, 2), valid_all, transform, melaleuca_class_id=1)
    gdf_pred = compute_grid_density(np.where(rf_test_pred_full == 1, 1, 2), valid_all, transform, melaleuca_class_id=1)
    merged = gdf_true[["geometry", "melaleuca_pct"]].merge(
        gdf_pred[["geometry", "melaleuca_pct"]], on="geometry", suffixes=("_true", "_pred"), how="inner"
    )
    if len(merged) > 0:
        err = merged["melaleuca_pct_pred"].to_numpy() - merged["melaleuca_pct_true"].to_numpy()
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        bias = float(np.mean(err))
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((merged["melaleuca_pct_true"].to_numpy() - merged["melaleuca_pct_true"].mean()) ** 2))
        r2 = 1.0 - (ss_res / max(ss_tot, 1e-9))
    else:
        mae, rmse, bias, r2 = 0.0, 0.0, 0.0, 1.0

    # Data hash & manifest
    data_hash = hashlib.sha256(mask.tobytes()).hexdigest()[:16]
    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "data_mode": data_mode,
        "data_hash": data_hash,
        "seed": seed,
        "spatial_split_meta": last_split_meta,
        "jm_matrix": jm,
        "jm_merges_below_1": jm_merges,
        "physics_easy_counts": {str(int(c)): int((easy == c).sum()) for c in np.unique(easy)},
        "ablation_5fold_cv": {
            "rf_5band_macro_f1_mean": round(float(np.mean(rf5_f1)), 4),
            "rf_5band_macro_f1_std": round(float(np.std(rf5_f1)), 4),
            "rf_6band_macro_f1_mean": round(float(np.mean(rf6_f1)), 4),
            "rf_6band_macro_f1_std": round(float(np.std(rf6_f1)), 4),
            "unet_6band_val_f1_mean": round(float(np.mean(unet_f1)), 4),
            "unet_6band_val_miou_mean": round(float(np.mean(unet_iou)), 4),
        },
        "gold_test_eval": {
            "rf_6band_bootstrap_ci": rf_gold_ci,
            "unet_6band_bootstrap_ci": unet_gold_ci,
            "olofsson_2014_rf": olofsson,
        },
        "coverage_100m_metrics": {
            "n_cells": int(len(merged)),
            "mae_pct": round(mae, 3),
            "rmse_pct": round(rmse, 3),
            "bias_pct": round(bias, 3),
            "r2": round(r2, 4),
        },
    }

    (out_p / "experiment_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_p / "run_manifest.json").write_text(
        json.dumps(
            {
                "data_mode": data_mode,
                "data_hash": data_hash,
                "seed": seed,
                "ignore_index": IGNORE_INDEX,
                "n_folds": 5,
                "block_size_m": 1000.0,
                "buffer_m": 250.0,
                "label_sources": {"gps_or_manual": int(((mask >= 1) & (mask <= 7)).sum()), "ignore": int((mask == IGNORE_INDEX).sum())},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return results


if __name__ == "__main__":
    res = run_all_experiments()
    print(json.dumps(res, indent=2))
