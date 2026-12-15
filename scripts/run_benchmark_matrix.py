#!/usr/bin/env python3
"""4-Axis Benchmark Matrix & Multi-Year Audit (2022-2025 x 3 Seasons x Sensors x Models x Sample Sizes)."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
AI_WORKER_DIR = ROOT_DIR / "ai_worker"
if str(AI_WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(AI_WORKER_DIR))

from training.spatial_split import IGNORE_INDEX, assign_spatial_blocks, compute_block_ids
from worker.gee_pipeline import rasterize_aoi_mask
from worker.inference import compute_grid_density
from worker.pull_real_gee import pull_multiyear_gee

YEARS = (2022, 2023, 2024, 2025)
SEASONS = ("dry", "transition", "flood")


def _free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _psi_and_kl(ref: np.ndarray, cur: np.ndarray, bins: int = 20) -> Tuple[float, float]:
    """Compute Population Stability Index (PSI) and symmetric KL divergence between two 1D distributions."""
    lo = float(min(np.nanmin(ref), np.nanmin(cur)))
    hi = float(max(np.nanmax(ref), np.nanmax(cur)))
    if hi <= lo + 1e-8:
        return 0.0, 0.0
    edges = np.linspace(lo, hi, bins + 1)
    p = np.histogram(ref, bins=edges)[0].astype(np.float64) + 1e-6
    q = np.histogram(cur, bins=edges)[0].astype(np.float64) + 1e-6
    p /= p.sum()
    q /= q.sum()
    psi = float(np.sum((q - p) * np.log(q / p)))
    kl = float(0.5 * (np.sum(p * np.log(p / q)) + np.sum(q * np.log(q / p))))
    return round(psi, 4), round(kl, 4)


def run_multiyear_audit(
    aoi_path: str = "data/tram_chim_aoi.geojson",
    key_path: str = "secrets/gee-key.json",
    out_dir: str = "data/outputs/benchmark",
    cache_dir: str = "data/raw/cache",
) -> Dict[str, Any]:
    """Run 2022-2025 x 3-season spectral/radar drift & Melaleuca proxy trend audit (gold_evaluated=false)."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    multi = pull_multiyear_gee(years=YEARS, aoi_path=aoi_path, key_path=key_path, cache_dir=cache_dir)
    aoi_obj = json.loads(Path(aoi_path).read_text(encoding="utf-8"))
    geom_json = json.dumps(aoi_obj["features"][0]["geometry"])

    # Load 2025 per-season references (dry, transition, flood) for SAME-SEASON PSI/KL
    ref_files = multi["by_year"]["2025"]["files"]
    ref_by_season: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    aoi_mask = None
    tr = None
    for s in SEASONS:
        with rasterio.open(ref_files[f"s2_{s}"]["path"]) as r_src:
            if aoi_mask is None:
                aoi_mask = rasterize_aoi_mask(geom_json, r_src.width, r_src.height, r_src.transform)
                tr = r_src.transform
            r_ndvi = r_src.read(6)[aoi_mask]
            r_ndvi = r_ndvi[np.isfinite(r_ndvi) & (r_ndvi != -9999.0)]
            r_mndwi = r_src.read(8)[aoi_mask]
            r_mndwi = r_mndwi[np.isfinite(r_mndwi) & (r_mndwi != -9999.0)]
            ref_by_season[s] = (r_ndvi, r_mndwi)

    quality_rows: List[Dict[str, Any]] = []
    drift_rows: List[Dict[str, Any]] = []
    coverage_rows: List[Dict[str, Any]] = []

    for yr in YEARS:
        y_data = multi["by_year"][str(yr)]
        y_files = y_data["files"]
        y_ids = y_data["gee_image_ids"]

        for s in SEASONS:
            s2_info = y_files[f"s2_{s}"]
            s1_info = y_files[f"s1_{s}"]
            quality_rows.append(
                {
                    "year": yr,
                    "season": s,
                    "s2_scenes": len(y_ids.get(f"s2_{s}", [])),
                    "s2_valid_pct": s2_info.get("valid_pct_inside_aoi", 0.0),
                    "s2_size_mb": s2_info.get("size_mb", 0.0),
                    "s1_scenes": len(y_ids.get(f"s1_{s}", [])),
                    "s1_valid_pct": s1_info.get("valid_pct_inside_aoi", 0.0),
                    "s1_size_mb": s1_info.get("size_mb", 0.0),
                }
            )

            with rasterio.open(s2_info["path"]) as s2_src, rasterio.open(s1_info["path"]) as s1_src:
                ndvi = s2_src.read(6)[aoi_mask]
                mndwi = s2_src.read(8)[aoi_mask]
                vh = s1_src.read(2)[aoi_mask]

            ndvi_v = ndvi[np.isfinite(ndvi) & (ndvi != -9999.0)]
            mndwi_v = mndwi[np.isfinite(mndwi) & (mndwi != -9999.0)]
            vh_v = vh[np.isfinite(vh) & (vh != -9999.0)]
            ref_ndvi_s, ref_mndwi_s = ref_by_season[s]
            psi_ndvi, kl_ndvi = _psi_and_kl(ref_ndvi_s, ndvi_v)
            psi_mndwi, _ = _psi_and_kl(ref_mndwi_s, mndwi_v)

            drift_rows.append(
                {
                    "year": yr,
                    "season": s,
                    "ndvi_mean": round(float(np.mean(ndvi_v)), 4) if ndvi_v.size else 0.0,
                    "ndvi_std": round(float(np.std(ndvi_v)), 4) if ndvi_v.size else 0.0,
                    "mndwi_mean": round(float(np.mean(mndwi_v)), 4) if mndwi_v.size else 0.0,
                    "vh_db_mean": round(float(np.mean(vh_v)), 2) if vh_v.size else 0.0,
                    "psi_ndvi_same_season": psi_ndvi,
                    "kl_ndvi_same_season": kl_ndvi,
                    "psi_mndwi_same_season": psi_mndwi,
                }
            )

        # Exploratory Melaleuca proxy coverage on 100m grid (dry S2 + S1 VH threshold)
        with rasterio.open(y_files["s2_dry"]["path"]) as s2_d, rasterio.open(y_files["s1_dry"]["path"]) as s1_d:
            b3 = s2_d.read(2)
            b4 = s2_d.read(3)
            b8 = s2_d.read(4)
            ndvi_d = s2_d.read(6)
            mndwi_d = s2_d.read(8)
            ndmi_d = s2_d.read(9)
            vh_d = s1_d.read(2)
            valid_d = aoi_mask & np.isfinite(ndvi_d) & (ndvi_d != -9999.0)
            mel_proxy = (
                valid_d
                & (ndvi_d >= 0.44)
                & (mndwi_d < -0.20)
                & (ndmi_d >= 0.0)
                & (b3 <= 750.0)
                & (b4 <= 800.0)
                & (b8 >= 1000.0)
                & (vh_d >= -16.5)
            )
            proxy_mask = np.where(mel_proxy, 1, 2).astype(np.uint8)
            gdf_cov = compute_grid_density(
                proxy_mask, valid_d, tr, melaleuca_class_id=1, aoi_mask=aoi_mask, min_aoi_fraction=0.25
            )
            mel_ha = round(float(mel_proxy.sum()) * 0.01, 2)
            coverage_rows.append(
                {
                    "year": yr,
                    "melaleuca_proxy_ha": mel_ha,
                    "n_cells_100m": int(len(gdf_cov)),
                    "mean_cell_pct": round(float(gdf_cov["melaleuca_pct"].mean()), 2) if len(gdf_cov) else 0.0,
                }
            )
        _free_memory()

    # 300-dpi Charts
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    for s, col in (("dry", "#d97706"), ("transition", "#16a34a"), ("flood", "#0284c7")):
        sub = [r for r in drift_rows if r["season"] == s]
        ax.plot([r["year"] for r in sub], [r["ndvi_mean"] for r in sub], marker="o", label=f"NDVI ({s})", color=col)
    ax.set_title("Domain Drift: Mean NDVI by Year & Season (2022–2025)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Mean NDVI")
    ax.set_xticks(list(YEARS))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    chart_drift = out_p / "domain_drift_4yr.png"
    fig.savefig(chart_drift, dpi=300)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(7, 4), dpi=300)
    ax2.bar([str(r["year"]) for r in coverage_rows], [r["melaleuca_proxy_ha"] for r in coverage_rows], color="#1b5e20")
    ax2.set_title("Exploratory Melaleuca Proxy Area (2022–2025, 100m AOI Grid)")
    ax2.set_ylabel("Area (ha)")
    ax2.grid(True, axis="y", alpha=0.3)
    fig2.tight_layout()
    chart_trend = out_p / "melaleuca_trend_2022_2025.png"
    fig2.savefig(chart_trend, dpi=300)
    plt.close(fig2)

    audit_res = {
        "mode": "multiyear-audit",
        "report_status": "EXPLORATORY_AUDIT",
        "gold_evaluated": False,
        "quality_table": quality_rows,
        "drift_table": drift_rows,
        "coverage_trend": coverage_rows,
        "charts": [str(chart_drift), str(chart_trend)],
    }
    (out_p / "multiyear_audit.json").write_text(json.dumps(audit_res, indent=2), encoding="utf-8")

    # Write Markdown Report
    md_lines = [
        "# Báo cáo So sánh Đa chiều VQG Tràm Chim (EXPLORATORY_AUDIT 2022–2025)",
        "",
        "> **Trạng thái**: `EXPLORATORY_AUDIT` (`gold_evaluated = false`). Đợi `data/ground_truth_gps.geojson` để chạy `--mode full-matrix`.",
        "",
        "## 1. Chất lượng ảnh thật 4 năm × 3 mùa (EPSG:32648, scale=10m)",
        "| Năm | Mùa | S2 Scenes | S2 Valid (%) | S2 MB | S1 Scenes | S1 Valid (%) | S1 MB |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in quality_rows:
        md_lines.append(
            f"| {r['year']} | {r['season']} | {r['s2_scenes']} | {r['s2_valid_pct']}% | {r['s2_size_mb']} | "
            f"{r['s1_scenes']} | {r['s1_valid_pct']}% | {r['s1_size_mb']} |"
        )
    md_lines.extend([
        "",
        "## 2. Độ trôi phổ & Radar cùng mùa (Same-Season Domain Drift vs 2025)",
        "| Năm | Mùa | NDVI Mean ± Std | MNDWI Mean | S1 VH (dB) | PSI(NDVI) cùng mùa | KL(NDVI) cùng mùa | PSI(MNDWI) cùng mùa |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in drift_rows:
        md_lines.append(
            f"| {r['year']} | {r['season']} | {r['ndvi_mean']} ± {r['ndvi_std']} | {r['mndwi_mean']} | "
            f"{r['vh_db_mean']} | {r['psi_ndvi_same_season']} | {r['kl_ndvi_same_season']} | {r['psi_mndwi_same_season']} |"
        )
    md_lines.extend([
        "",
        "## 3. Biến động độ phủ rừng tràm ước tính (2022–2025)",
        "| Năm | Diện tích tràm proxy (ha) | Số ô lưới 100m (>=25% AOI) | Độ phủ TB/ô (%) |",
        "| :---: | :---: | :---: | :---: |",
    ])
    for r in coverage_rows:
        md_lines.append(f"| {r['year']} | {r['melaleuca_proxy_ha']} | {r['n_cells_100m']} | {r['mean_cell_pct']}% |")
    (out_p / "BAO_CAO_SO_SANH_DA_CHIEU.md").write_text("\n".join(md_lines), encoding="utf-8")
    return audit_res


def run_full_matrix(
    aoi_path: str = "data/tram_chim_aoi.geojson",
    key_path: str = "secrets/gee-key.json",
    gps_path: str = "data/ground_truth_gps.geojson",
    out_dir: str = "data/outputs/benchmark",
    cache_dir: str = "data/raw/cache",
    auto_merge_jm: bool = False,
    confirm_gold_once: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run all 4 comparison axes on real GeoTIFFs + ground_truth_gps.geojson."""
    import geopandas as gpd
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.metrics import f1_score
    from labeling.jm_distance import jm_matrix, merge_pairs_below
    from training.eval import block_bootstrap_ci, olofsson_from_predictions, per_class_classification_metrics
    from training.spatial_split import apply_channel_standardization, build_split_masks, compute_channel_stats
    from training.train_rf import extract_spatial_context_features
    from training.train_unet import train_unet
    from worker.gee_pipeline import apply_aoi_mask

    gps_p = Path(gps_path)
    if not gps_p.is_file():
        raise FileNotFoundError(f"Cần '{gps_path}' để chạy --mode full-matrix.")

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    multi = pull_multiyear_gee(years=YEARS, aoi_path=aoi_path, key_path=key_path, cache_dir=cache_dir)

    aoi_obj = json.loads(Path(aoi_path).read_text(encoding="utf-8"))
    geom_json = json.dumps(aoi_obj["features"][0]["geometry"])
    f25 = multi["by_year"]["2025"]["files"]

    with rasterio.open(f25["s2_dry"]["path"]) as s2d, rasterio.open(f25["s1_dry"]["path"]) as s1d, \
         rasterio.open(f25["s2_transition"]["path"]) as s2t, rasterio.open(f25["s1_transition"]["path"]) as s1t, \
         rasterio.open(f25["s2_flood"]["path"]) as s2f, rasterio.open(f25["s1_flood"]["path"]) as s1f, \
         rasterio.open(f25["embedding_annual"]["path"]) as embf:
        h, w = s2d.height, s2d.width
        tr = s2d.transform
        aoi_mask = rasterize_aoi_mask(geom_json, w, h, tr)
        s2_dry = np.nan_to_num(np.where(s2d.read() == -9999.0, 0.0, s2d.read()), nan=0.0).astype(np.float32)
        s1_dry = np.nan_to_num(np.where(s1d.read() == -9999.0, -20.0, s1d.read()), nan=-20.0).astype(np.float32)
        s2_trans = np.nan_to_num(np.where(s2t.read() == -9999.0, 0.0, s2t.read()), nan=0.0).astype(np.float32)
        s1_trans = np.nan_to_num(np.where(s1t.read() == -9999.0, -20.0, s1t.read()), nan=-20.0).astype(np.float32)
        s2_flood = np.nan_to_num(np.where(s2f.read() == -9999.0, 0.0, s2f.read()), nan=0.0).astype(np.float32)
        s1_flood = np.nan_to_num(np.where(s1f.read() == -9999.0, -20.0, s1f.read()), nan=-20.0).astype(np.float32)
        emb = np.nan_to_num(np.where(embf.read() == -9999.0, 0.0, embf.read()), nan=0.0).astype(np.float32)

    gdf_gps = gpd.read_file(gps_p).to_crs("EPSG:32648")
    cls_col = "verified_class" if "verified_class" in gdf_gps.columns and gdf_gps["verified_class"].notna().any() else "proxy_class"
    shapes = [
        (geom.buffer(15.0) if geom.geom_type == "Point" else geom, int(val))
        for geom, val in zip(gdf_gps.geometry, gdf_gps[cls_col])
        if val is not None and 1 <= int(val) <= 7 and not bool(getattr(gdf_gps, "skipped", False))
    ]
    gps_mask = rasterio.features.rasterize(shapes=shapes, out_shape=(h, w), transform=tr, fill=IGNORE_INDEX, dtype="uint8")
    gps_mask = apply_aoi_mask(gps_mask, aoi_mask, ignore_value=IGNORE_INDEX)

    classes = sorted([int(c) for c in np.unique(gps_mask) if 1 <= int(c) <= 7])
    jm = jm_matrix(s2_dry[:6], gps_mask, classes)
    raw_merges = merge_pairs_below(jm, threshold=1.0)
    # Protect target classes {1: Melaleuca, 5: Water, 7: Dyke/Canal}; only allow merging herbaceous {2, 3}
    protected_classes = {1, 5, 7}
    merges = [
        [a, b, val]
        for a, b, val in raw_merges
        if a not in protected_classes and b not in protected_classes and {a, b}.issubset({2, 3})
    ]
    if auto_merge_jm:
        (out_p / "class_merge_map.json").write_text(
            json.dumps({"protected_classes": [1, 5, 7], "raw_jm_below_1": raw_merges, "allowed_merges": merges}, indent=2),
            encoding="utf-8",
        )

    tr_m, va_m, te_m, _ = build_split_masks(gps_mask, transform=tr, fold=0, n_folds=5, seed=seed)
    tr_idx = ((tr_m >= 1) & (tr_m <= 7)).reshape(-1)
    va_idx = ((va_m >= 1) & (va_m <= 7)).reshape(-1)
    te_idx = ((te_m >= 1) & (te_m <= 7)).reshape(-1)
    y_tr = tr_m.reshape(-1)[tr_idx]
    y_va = va_m.reshape(-1)[va_idx]

    # Axis 1 & 2: Seasons & Sensors
    configs = {
        "dry_s2_only": s2_dry[:5],
        "transition_s2_only": s2_trans[:5],
        "flood_s2_only": s2_flood[:5],
        "flood_s1_only": s1_flood,
        "dry_flood_s2_s1": np.concatenate([s2_dry, s1_dry, s2_flood, s1_flood], axis=0),
        "3season_s2_s1_idx": np.concatenate([s2_dry, s1_dry, s2_trans, s1_trans, s2_flood, s1_flood], axis=0),
        "3season_plus_emb": np.concatenate([s2_dry, s1_dry, s2_trans, s1_trans, s2_flood, s1_flood, emb], axis=0),
    }
    ablation_scores: Dict[str, float] = {}
    best_name, best_f1, best_pred_full = "", -1.0, None
    for name, stack in configs.items():
        flat = np.transpose(stack, (1, 2, 0)).reshape(-1, stack.shape[0])
        clf = RandomForestClassifier(n_estimators=60, random_state=seed, n_jobs=-1).fit(flat[tr_idx], y_tr)
        f1 = float(f1_score(y_va, clf.predict(flat[va_idx]), average="macro", zero_division=0))
        ablation_scores[name] = round(f1, 4)
        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_pred_full = clf.predict(flat).reshape(h, w).astype(np.uint8)
        _free_memory()

    # Axis 4: Spatial-Context RF, ExtraTrees, and U-Net (resnet18 & resnet34)
    full_3s = configs["3season_s2_s1_idx"]
    ctx_3s = extract_spatial_context_features(full_3s[:6], windows=(3, 7))
    flat_ctx = np.transpose(ctx_3s, (1, 2, 0)).reshape(-1, ctx_3s.shape[0])
    rf_ctx = RandomForestClassifier(n_estimators=60, random_state=seed, n_jobs=-1).fit(flat_ctx[tr_idx], y_tr)
    ablation_scores["spatial_context_rf"] = round(float(f1_score(y_va, rf_ctx.predict(flat_ctx[va_idx]), average="macro", zero_division=0)), 4)
    et = ExtraTreesClassifier(n_estimators=60, random_state=seed, n_jobs=-1).fit(flat_ctx[tr_idx], y_tr)
    ablation_scores["extratrees_spatial_ctx"] = round(float(f1_score(y_va, et.predict(flat_ctx[va_idx]), average="macro", zero_division=0)), 4)
    _free_memory()

    # U-Net (resnet18 & resnet34) on real 2025 s2_dry + real_gps_mask
    real_msk_tif = out_p / "real_gps_mask.tif"
    with rasterio.open(
        real_msk_tif, "w", driver="GTiff", height=h, width=w, count=1, dtype="uint8",
        crs="EPSG:32648", transform=tr, nodata=IGNORE_INDEX
    ) as mdst:
        mdst.write(gps_mask, 1)

    from training.train_unet import build_model as _build_unet
    from worker.inference import prepare_s2_model_input, sliding_window_inference
    from training.thesis_stats import mcnemar_test

    norm_s2_dry = prepare_s2_model_input(s2_dry[:6], crs="EPSG:32648")
    unet_preds_full: Dict[str, np.ndarray] = {}
    for enc_name in ("resnet18", "resnet34"):
        u_w = str(out_p / f"ablation_unet_{enc_name}.pt")
        train_unet(
            [f25["s2_dry"]["path"]],
            [str(real_msk_tif)],
            u_w,
            encoder_name=enc_name,
            epochs=4,
            batch_size=8,
            accum_steps=1,
            num_workers=0,
            fold=0,
            n_folds=5,
        )
        ckpt_u = torch.load(u_w, map_location="cpu", weights_only=False)
        u_mod = _build_unet(encoder_name=enc_name, in_channels=6, classes=8, dropout_p=0.2)
        u_mod.load_state_dict(ckpt_u["model_state_dict"])
        u_mod.eval()
        x_u = apply_channel_standardization(norm_s2_dry, ckpt_u.get("channel_mean"), ckpt_u.get("channel_std"))
        u_mask = sliding_window_inference(u_mod, x_u, patch_size=256, stride=128, device="cpu", use_tta=False)
        u_mask = apply_aoi_mask(u_mask, aoi_mask, ignore_value=IGNORE_INDEX)
        unet_preds_full[enc_name] = u_mask
        ablation_scores[f"unet_{enc_name}"] = round(
            float(f1_score(y_va, u_mask.reshape(-1)[va_idx], average="macro", zero_division=0)), 4
        )
        del u_mod, ckpt_u
        _free_memory()

    # Axis 3: Learning Curve (10%..100% x 3 seeds)
    lc_scores: Dict[str, float] = {}
    flat_best = np.transpose(configs["3season_s2_s1_idx"], (1, 2, 0)).reshape(-1, configs["3season_s2_s1_idx"].shape[0])
    for frac in (0.10, 0.25, 0.50, 0.75, 1.00):
        f1s = []
        for s_i in (42, 43, 44):
            rng_s = np.random.default_rng(s_i)
            n_take = max(len(classes) * 2, int(len(y_tr) * frac))
            sub_idx = rng_s.choice(len(y_tr), size=min(len(y_tr), n_take), replace=False)
            c_sub = RandomForestClassifier(n_estimators=40, random_state=s_i, n_jobs=-1).fit(flat_best[tr_idx][sub_idx], y_tr[sub_idx])
            f1s.append(float(f1_score(y_va, c_sub.predict(flat_best[va_idx]), average="macro", zero_division=0)))
        lc_scores[f"{int(frac * 100)}pct"] = round(float(np.mean(f1s)), 4)

    gold_res = None
    if confirm_gold_once and best_pred_full is not None:
        best_pred_masked = apply_aoi_mask(best_pred_full, aoi_mask, ignore_value=IGNORE_INDEX)
        yt_g = te_m.reshape(-1)[te_idx]
        yp_g = best_pred_masked.reshape(-1)[te_idx]
        bx, by, _ = compute_block_ids(h, w, tr, block_size_m=1000.0)
        blk_g = (bx * 10000 + by).astype(np.int64)
        # Compute mapped_ha strictly inside AOI polygon (~7,120-7,156 ha, NEVER 17,380 ha!)
        mapped_ha = [float(((best_pred_masked == c) & aoi_mask).sum()) * 0.01 for c in classes]
        mcnemar_vs_r18 = mcnemar_test(yt_g, yp_g, unet_preds_full["resnet18"].reshape(-1)[te_idx]) if "resnet18" in unet_preds_full else {}
        mcnemar_vs_r34 = mcnemar_test(yt_g, yp_g, unet_preds_full["resnet34"].reshape(-1)[te_idx]) if "resnet34" in unet_preds_full else {}
        gold_res = {
            "winner_model": best_name,
            "aoi_masked_area_ha": round(sum(mapped_ha), 2),
            "per_class": per_class_classification_metrics(yt_g, yp_g, classes),
            "bootstrap_ci": block_bootstrap_ci(te_m, best_pred_masked, blk_g, classes=classes, n_boot=1000, seed=seed),
            "olofsson": olofsson_from_predictions(yt_g, yp_g, mapped_ha, labels=classes),
            "mcnemar_vs_unet_resnet18": mcnemar_vs_r18,
            "mcnemar_vs_unet_resnet34": mcnemar_vs_r34,
        }

    out_res = {
        "mode": "full-matrix",
        "jm_merges": merges,
        "ablation_val_macro_f1": ablation_scores,
        "learning_curve_val_macro_f1": lc_scores,
        "winner_on_val": best_name,
        "gold_evaluated": bool(confirm_gold_once),
        "gold_test": gold_res,
    }
    (out_p / "full_matrix_results.json").write_text(json.dumps(out_res, indent=2), encoding="utf-8")
    return out_res


def main() -> None:
    parser = argparse.ArgumentParser(description="4-Axis Benchmark Matrix Runner")
    parser.add_argument("--mode", required=True, choices=["multiyear-audit", "full-matrix"])
    parser.add_argument("--aoi-path", default="data/tram_chim_aoi.geojson")
    parser.add_argument("--key-path", default="secrets/gee-key.json")
    parser.add_argument("--gps-path", default="data/ground_truth_gps.geojson")
    parser.add_argument("--out-dir", default="data/outputs/benchmark")
    parser.add_argument("--cache-dir", default="data/raw/cache")
    parser.add_argument("--refresh-widened-s1", action="store_true")
    parser.add_argument("--auto-merge-jm", action="store_true")
    parser.add_argument("--confirm-gold-once", action="store_true")
    args = parser.parse_args()

    if args.refresh_widened_s1:
        # Invalidate 2023 cache manifest so pull_three_season_gee re-pulls with widened S1 window
        for m_p in Path(args.cache_dir).glob("*/gee_manifest.json"):
            try:
                data = json.loads(m_p.read_text(encoding="utf-8"))
                if int(data.get("year", 0)) == 2023:
                    m_p.unlink(missing_ok=True)
            except Exception:
                pass

    if args.mode == "multiyear-audit":
        res = run_multiyear_audit(
            aoi_path=args.aoi_path, key_path=args.key_path, out_dir=args.out_dir, cache_dir=args.cache_dir
        )
    else:
        res = run_full_matrix(
            aoi_path=args.aoi_path,
            key_path=args.key_path,
            gps_path=args.gps_path,
            out_dir=args.out_dir,
            cache_dir=args.cache_dir,
            auto_merge_jm=args.auto_merge_jm,
            confirm_gold_once=args.confirm_gold_once,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
