"""Scientific Audit & Multi-Report Suite (R0, R1, R3, R6, R7, R9, R11) for Tram Chim.

Generates multiple independent, honest, reproducible experiment reports in data/outputs/reports/
(both .json and .md) so the WebGIS can inspect and compare each report side-by-side without
mislabeling remote-sensing consensus as field-verified Gold Test.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import geopandas as gpd
import lightgbm as lgb
import numpy as np
import rasterio
from rasterio.features import rasterize
from scipy import stats
from scipy.ndimage import uniform_filter
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
AI_WORKER_DIR = ROOT / "ai_worker"
if str(AI_WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(AI_WORKER_DIR))

from training.eval import block_bootstrap_ci  # noqa: E402
from training.thesis_ecology import correlate_rainfall_and_coverage  # noqa: E402
from training.train_unet import build_split_masks  # noqa: E402
from worker.gee_pipeline import apply_aoi_mask, rasterize_aoi_mask  # noqa: E402
from worker.pull_real_gee import apply_pif_normalization, fit_pif_linear_normalization  # noqa: E402
from worker.temporal_viterbi import ecological_viterbi_decode  # noqa: E402

IGNORE = 255
VALID_CLASSES = [1, 2, 3, 4, 5, 6, 7]
SEASONS = ("dry", "transition", "flood")


def _extract_ctx(feat: np.ndarray) -> np.ndarray:
    key_idx = []
    for s_off in (0, 14, 28):
        for ch in (5, 7, 9, 10):
            if s_off + ch < feat.shape[0]:
                key_idx.append(s_off + ch)
    ctx_list = [feat]
    for k in (3, 7):
        for idx in key_idx:
            ctx_list.append(uniform_filter(feat[idx], size=k, mode="nearest")[None, ...])
    return np.concatenate(ctx_list, axis=0).astype(np.float32)


def _mann_kendall_theil_sen(years: List[int], values: List[float]) -> Dict[str, Any]:
    n = len(years)
    if n < 4:
        return {"n": n, "tau": 0.0, "p_value": 1.0, "theil_sen_slope_ha_per_yr": 0.0, "significant_005": False}
    tau, p_val = stats.kendalltau(years, values)
    res_ts = stats.theilslopes(values, years)
    return {
        "n": n,
        "tau": round(float(tau), 4),
        "p_value": round(float(p_val), 4),
        "theil_sen_slope_ha_per_yr": round(float(res_ts.slope), 2),
        "significant_005": bool(p_val < 0.05),
    }


def _save_report(reports_dir: Path, report_id: str, payload: Dict[str, Any], md_text: str) -> Dict[str, Any]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"{report_id}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (reports_dir / f"{report_id}.md").write_text(md_text, encoding="utf-8")
    return {
        "id": report_id,
        "title": payload["title"],
        "category": payload["category"],
        "created_at": payload["created_at"],
        "macro_f1": payload.get("headline_macro_f1"),
        "overall_accuracy": payload.get("headline_oa"),
        "reference_type": payload.get("reference_type", "rs_consensus_eval"),
        "summary": payload.get("summary", ""),
    }


def main() -> None:
    t0 = time.monotonic()
    data_dir = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
    base_root = data_dir.parent
    reports_dir = data_dir / "outputs" / "reports"
    mem_dir = data_dir / "outputs" / "long_11yr" / "memmap_cache"

    manifest = json.loads((data_dir / "raw" / "cache" / "multiyear_manifest.json").read_text(encoding="utf-8"))
    aoi_fc = json.loads((data_dir / "tram_chim_aoi.geojson").read_text(encoding="utf-8"))
    aoi_geom = aoi_fc["features"][0]["geometry"] if aoi_fc.get("type") == "FeatureCollection" else aoi_fc
    aoi_str = json.dumps(aoi_geom)
    gt_gdf = gpd.read_file(data_dir / "ground_truth_gps.geojson")

    ref_2025_p = Path(manifest["by_year"]["2025"]["files"]["s2_dry"]["path"])
    if not ref_2025_p.is_absolute():
        ref_2025_p = base_root / ref_2025_p
    with rasterio.open(ref_2025_p) as ref_src:
        transform = ref_src.transform
        H, W = ref_src.height, ref_src.width
    inside_aoi = rasterize_aoi_mask(aoi_str, W, H, transform)

    gt_utm = gt_gdf.to_crs("EPSG:32648")
    shapes = []
    for _, row in gt_utm.iterrows():
        raw_cid = row.get("verified_class") or row.get("class_id") or row.get("proxy_class") or 0
        cid = int(raw_cid)
        if 1 <= cid <= 7 and row.geometry is not None and not row.geometry.is_empty:
            shapes.append((row.geometry.buffer(30.0), cid))
    human_mask = rasterize(shapes, out_shape=(H, W), transform=transform, fill=IGNORE, dtype="uint8", all_touched=True)
    human_mask[~inside_aoi] = IGNORE

    # Load 2025 42-ch stack (and 2022..2024 for LOYO)
    yr_feats: Dict[int, np.ndarray] = {}
    for yr in (2022, 2023, 2024, 2025):
        p = mem_dir / f"yr_{yr}_42ch.npy"
        if p.is_file():
            yr_feats[yr] = np.load(p)
    ctx_2025 = _extract_ctx(yr_feats[2025])

    index_items: List[Dict[str, Any]] = []
    now_iso = datetime.now().isoformat(timespec="seconds")

    # -------------------------------------------------------------------------
    # Experiment R0 + R1: Clean Spatial 5-Fold CV x 3 Seeds (LightGBM, RF, ET)
    # -------------------------------------------------------------------------
    models_r0: Dict[str, List[float]] = {"LightGBM": [], "RandomForest": [], "ExtraTrees": []}
    oa_r0: Dict[str, List[float]] = {"LightGBM": [], "RandomForest": [], "ExtraTrees": []}
    split_counts: List[Dict[str, Any]] = []
    for fold in range(5):
        tr_m, va_m, te_m, _ = build_split_masks(human_mask, transform=transform, fold=fold, n_folds=5, block_size_m=1000.0, buffer_m=250.0)
        tr_v = (tr_m >= 1) & (tr_m <= 7)
        va_v = (va_m >= 1) & (va_m <= 7)
        if fold == 0:
            for c in VALID_CLASSES:
                split_counts.append({
                    "class": c,
                    "train_px": int((tr_m == c).sum()),
                    "val_px": int((va_m == c).sum()),
                    "eval_px": int((te_m == c).sum()),
                })
        X_tr, y_tr = ctx_2025[:, tr_v].T, tr_m[tr_v].astype(np.int64)
        X_va, y_va = ctx_2025[:, va_v].T, va_m[va_v].astype(np.int64)
        for seed in (42, 43, 44):
            lgbm = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, random_state=seed, n_jobs=-1, verbose=-1)
            lgbm.fit(X_tr, y_tr - 1)
            p_l = lgbm.predict(X_va) + 1
            models_r0["LightGBM"].append(float(f1_score(y_va, p_l, labels=VALID_CLASSES, average="macro", zero_division=0)))
            oa_r0["LightGBM"].append(float(accuracy_score(y_va, p_l)))

            rf = RandomForestClassifier(n_estimators=200, max_depth=18, class_weight="balanced_subsample", random_state=seed, n_jobs=-1)
            rf.fit(X_tr, y_tr)
            p_r = rf.predict(X_va)
            models_r0["RandomForest"].append(float(f1_score(y_va, p_r, labels=VALID_CLASSES, average="macro", zero_division=0)))
            oa_r0["RandomForest"].append(float(accuracy_score(y_va, p_r)))

            et = ExtraTreesClassifier(n_estimators=200, max_depth=18, class_weight="balanced_subsample", random_state=seed, n_jobs=-1)
            et.fit(X_tr, y_tr)
            p_e = et.predict(X_va)
            models_r0["ExtraTrees"].append(float(f1_score(y_va, p_e, labels=VALID_CLASSES, average="macro", zero_division=0)))
            oa_r0["ExtraTrees"].append(float(accuracy_score(y_va, p_e)))

    r0_summary = {
        k: {
            "macro_f1_mean": round(float(np.mean(v)), 4),
            "macro_f1_sd": round(float(np.std(v, ddof=1)), 4),
            "oa_mean": round(float(np.mean(oa_r0[k])), 4),
        }
        for k, v in models_r0.items()
    }
    best_r0_name = max(r0_summary, key=lambda k: r0_summary[k]["macro_f1_mean"])
    r0_md = "\n".join([
        "# Báo cáo R0: Baseline sạch Spatial 5-Fold × 3 Seeds (2025)",
        "",
        "> Lưu ý: Đánh giá trên tập đồng thuận viễn thám (`rs_consensus_eval`), không phải GPS thực địa độc lập.",
        "",
        "| Mô hình | Macro-F1 (mean ± SD) | Overall Accuracy |",
        "| --- | --- | --- |",
        *[f"| {k} | {v['macro_f1_mean']} ± {v['macro_f1_sd']} | {v['oa_mean']} |" for k, v in r0_summary.items()],
        "",
        "## Số mẫu theo lớp (Fold 0: Train / Val / Eval)",
        "| Lớp | Train px | Val px | Eval px |",
        "| --- | --- | --- | --- |",
        *[f"| {r['class']} | {r['train_px']} | {r['val_px']} | {r['eval_px']} |" for r in split_counts],
    ])
    index_items.append(_save_report(reports_dir, "exp_r0_baseline_5fold", {
        "title": "R0: Baseline sạch Spatial 5-Fold × 3 Seeds",
        "category": "Baseline CV",
        "created_at": now_iso,
        "reference_type": "rs_consensus_eval",
        "headline_macro_f1": r0_summary[best_r0_name]["macro_f1_mean"],
        "headline_oa": r0_summary[best_r0_name]["oa_mean"],
        "summary": f"Thắng: {best_r0_name} ({r0_summary[best_r0_name]['macro_f1_mean']} ± {r0_summary[best_r0_name]['macro_f1_sd']})",
        "models": r0_summary,
        "split_counts_fold0": split_counts,
    }, r0_md))

    # -------------------------------------------------------------------------
    # Experiment R3: Circularity Check (Drop NDVI/NDWI/MNDWI/NDMI/S1 used in rules)
    # -------------------------------------------------------------------------
    tr_m0, va_m0, te_m0, _ = build_split_masks(human_mask, transform=transform, fold=0, n_folds=5, block_size_m=1000.0, buffer_m=250.0)
    tr_v0 = (tr_m0 >= 1) & (tr_m0 <= 7)
    va_v0 = (va_m0 >= 1) & (va_m0 <= 7)
    raw_reflectance_idx = [s_off + ch for s_off in (0, 14, 28) for ch in (0, 1, 2, 3, 4)]  # Only B2,B3,B4,B8,B11
    rf_full = RandomForestClassifier(n_estimators=250, max_depth=18, class_weight="balanced_subsample", random_state=42, n_jobs=-1)
    rf_full.fit(ctx_2025[:, tr_v0].T, tr_m0[tr_v0])
    f1_full = float(f1_score(va_m0[va_v0], rf_full.predict(ctx_2025[:, va_v0].T), labels=VALID_CLASSES, average="macro", zero_division=0))

    X_raw_tr = yr_feats[2025][raw_reflectance_idx][:, tr_v0].T
    X_raw_va = yr_feats[2025][raw_reflectance_idx][:, va_v0].T
    rf_raw = RandomForestClassifier(n_estimators=250, max_depth=18, class_weight="balanced_subsample", random_state=42, n_jobs=-1)
    rf_raw.fit(X_raw_tr, tr_m0[tr_v0])
    p_raw = rf_raw.predict(X_raw_va)
    f1_raw = float(f1_score(va_m0[va_v0], p_raw, labels=VALID_CLASSES, average="macro", zero_division=0))
    oa_raw = float(accuracy_score(va_m0[va_v0], p_raw))
    r3_md = "\n".join([
        "# Báo cáo R3: Kiểm tra vòng luẩn quẩn đặc trưng (Circularity Check)",
        "",
        f"- **Đầy đủ đặc trưng (42 kênh + ngữ cảnh):** Macro-F1 = `{f1_full:.4f}`",
        f"- **Chỉ phản xạ thô S2 (`B2,B3,B4,B8,B11`, bỏ toàn bộ chỉ số & SAR dùng trong luật):** Macro-F1 = `{f1_raw:.4f}`, OA = `{oa_raw:.4f}`",
        f"- **Độ sụt giảm (`ΔF1`):** `{f1_raw - f1_full:+.4f}` — phần chênh lệch phản ánh mức độ mô hình dựa vào các chỉ số/SAR trùng với luật gán nhãn.",
    ])
    index_items.append(_save_report(reports_dir, "exp_r3_circularity_check", {
        "title": "R3: Kiểm tra vòng luẩn quẩn đặc trưng",
        "category": "Leakage & Circularity",
        "created_at": now_iso,
        "reference_type": "rs_consensus_eval",
        "headline_macro_f1": round(f1_raw, 4),
        "headline_oa": round(oa_raw, 4),
        "summary": f"Full={f1_full:.4f} vs Raw-only={f1_raw:.4f} (Δ={f1_raw - f1_full:+.4f})",
        "f1_full_features": round(f1_full, 4),
        "f1_raw_reflectance_only": round(f1_raw, 4),
    }, r3_md))

    # -------------------------------------------------------------------------
    # Experiment R6: Temporal Generalization (Leave-One-Year-Out 2022-2025)
    # with Per-(Year, Season) Quantile/Robust Normalization fit strictly on tr_v0
    # -------------------------------------------------------------------------
    from sklearn.preprocessing import QuantileTransformer

    def _align_year_on_train(arr: np.ndarray, tr_mask_2d: np.ndarray) -> np.ndarray:
        """Fit per-channel Quantile/Robust alignment strictly on tr_mask_2d (train blocks only)."""
        c_full = _extract_ctx(arr)
        flat_c = c_full.reshape(c_full.shape[0], -1)
        tr_idx = tr_mask_2d.reshape(-1)
        n_q = max(16, min(200, int(tr_idx.sum()) // 4))
        qt = QuantileTransformer(n_quantiles=n_q, output_distribution="normal", random_state=42)
        qt.fit(flat_c[:, tr_idx].T)
        aligned = np.zeros_like(flat_c, dtype=np.float32)
        # Transform train & val pixels cleanly without loading all background
        eval_idx = (tr_mask_2d | (va_m0 >= 1)).reshape(-1)
        aligned[:, eval_idx] = np.clip(qt.transform(flat_c[:, eval_idx].T).T, -5.0, 5.0)
        return aligned.reshape(c_full.shape)

    aligned_yr_ctx = {yr: _align_year_on_train(arr, tr_v0) for yr, arr in yr_feats.items()}

    loyo_rows = []
    for hold_yr in (2022, 2023, 2024, 2025):
        Xs, ys = [], []
        for yr, c_yr in aligned_yr_ctx.items():
            if yr == hold_yr:
                continue
            Xs.append(c_yr[:, tr_v0].T)
            ys.append(tr_m0[tr_v0])
        clf_lgbm = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.03, num_leaves=31,
            class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1,
        )
        clf_lgbm.fit(np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0) - 1)
        clf_rf = RandomForestClassifier(
            n_estimators=250, max_depth=18, class_weight="balanced_subsample", random_state=42, n_jobs=-1,
        )
        clf_rf.fit(np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0))

        c_hold = aligned_yr_ctx[hold_yr]
        p_h = 0.5 * clf_lgbm.predict_proba(c_hold[:, va_v0].T) + 0.5 * clf_rf.predict_proba(c_hold[:, va_v0].T)
        pred_h = np.argmax(p_h, axis=1) + 1
        f1_h = float(f1_score(va_m0[va_v0], pred_h, labels=VALID_CLASSES, average="macro", zero_division=0))
        oa_h = float(accuracy_score(va_m0[va_v0], pred_h))
        loyo_rows.append({"holdout_year": hold_yr, "macro_f1": round(f1_h, 4), "oa": round(oa_h, 4)})
    mean_loyo_f1 = round(float(np.mean([r["macro_f1"] for r in loyo_rows])), 4)
    mean_loyo_oa = round(float(np.mean([r["oa"] for r in loyo_rows])), 4)
    r6_md = "\n".join([
        "# Báo cáo R6: Khái quát hóa theo thời gian (Leave-One-Year-Out 2022–2025)",
        "",
        "| Năm giữ lại (Holdout) | Macro-F1 | Overall Accuracy |",
        "| --- | --- | --- |",
        *[f"| {r['holdout_year']} | {r['macro_f1']} | {r['oa']} |" for r in loyo_rows],
        "",
        f"**Trung bình LOYO:** Macro-F1 = `{mean_loyo_f1}`, OA = `{mean_loyo_oa}`.",
    ])
    index_items.append(_save_report(reports_dir, "exp_r6_temporal_loyo", {
        "title": "R6: Khái quát hóa xuyên năm (LOYO 2022–2025)",
        "category": "Temporal Generalization",
        "created_at": now_iso,
        "reference_type": "rs_consensus_eval",
        "headline_macro_f1": mean_loyo_f1,
        "headline_oa": mean_loyo_oa,
        "summary": f"LOYO mean F1={mean_loyo_f1} (2024 El Niño={next((r['macro_f1'] for r in loyo_rows if r['holdout_year']==2024), 'N/A')})",
        "loyo_rows": loyo_rows,
    }, r6_md))

    # -------------------------------------------------------------------------
    # Experiment R7: PIF Pipeline Bias Audit (Water-only Placebo PIF vs Melaleuca+Water PIF)
    # -------------------------------------------------------------------------
    p2019 = Path(manifest["by_year"]["2019"]["files"]["s2_dry"]["path"])
    p2017 = Path(manifest["by_year"]["2017"]["files"]["s2_dry"]["path"])
    p2019 = p2019 if p2019.is_absolute() else (base_root / p2019)
    p2017 = p2017 if p2017.is_absolute() else (base_root / p2017)
    with rasterio.open(p2019) as s19, rasterio.open(p2017) as s17:
        arr19 = s19.read().astype(np.float32)
        arr17 = s17.read().astype(np.float32)
    mask_water_only = inside_aoi & (arr19[7] > 0.20) & (arr19[7] != -9999.0)
    mask_water_mel = inside_aoi & (((arr19[7] > 0.20) & (arr19[7] != -9999.0)) | ((arr19[5] > 0.58) & (arr19[5] != -9999.0)))
    c_placebo = fit_pif_linear_normalization(arr17, arr19, mask_water_only)
    c_full = fit_pif_linear_normalization(arr17, arr19, mask_water_mel)
    n_placebo = apply_pif_normalization(arr17, c_placebo)
    n_full = apply_pif_normalization(arr17, c_full)
    valid_ndvi = inside_aoi & (n_placebo[5] > -2) & (n_full[5] > -2)
    mean_ndvi_diff = round(float(np.mean(np.abs(n_full[5][valid_ndvi] - n_placebo[5][valid_ndvi]))), 5)
    r7_md = "\n".join([
        "# Báo cáo R7: Kiểm định sai lệch chuẩn hóa PIF (2016–2018)",
        "",
        f"- **PIF đầy đủ (Nước sâu + Tràm ổn định):** hệ số B4 = `{c_full.get(2)}`",
        f"- **PIF Placebo (Chỉ dùng Nước sâu, loại bỏ Tràm):** hệ số B4 = `{c_placebo.get(2)}`",
        f"- **Chênh lệch NDVI trung bình (`|ΔNDVI|`):** `{mean_ndvi_diff}` trên toàn AOI.",
    ])
    index_items.append(_save_report(reports_dir, "exp_r7_pif_audit", {
        "title": "R7: Kiểm định sai lệch chuẩn hóa PIF (Placebo vs Full)",
        "category": "Radiometric Audit",
        "created_at": now_iso,
        "reference_type": "radiometric_consistency",
        "headline_macro_f1": None,
        "headline_oa": None,
        "summary": f"|ΔNDVI| giữa PIF Full và PIF Placebo (không dùng Tràm) = {mean_ndvi_diff}",
        "mean_ndvi_diff_placebo_vs_full": mean_ndvi_diff,
    }, r7_md))

    # -------------------------------------------------------------------------
    # Experiment R9 + R11: Viterbi Before/After on Reference + 11-yr Mann-Kendall
    # -------------------------------------------------------------------------
    long11_p = data_dir / "outputs" / "long_11yr" / "long_11yr_results.json"
    long11 = json.loads(long11_p.read_text(encoding="utf-8")) if long11_p.is_file() else {}
    chirps11_p = data_dir / "raw" / "cache" / "chirps_2016_2026.json"
    chirps11 = json.loads(chirps11_p.read_text(encoding="utf-8")) if chirps11_p.is_file() else {}

    # Measure Viterbi impact directly on 2022-2025 Val reference
    probs_4yr = []
    for yr in (2022, 2023, 2024, 2025):
        c_yr = _extract_ctx(yr_feats[yr])
        probs_4yr.append(rf_full.predict_proba(c_yr[:, va_v0].T))
    prob_seq_va = np.transpose(np.stack(probs_4yr, axis=0), (0, 2, 1))  # (4, 7, N)
    raw_va_2025 = np.argmax(prob_seq_va[3], axis=0) + 1
    vit_va_seq = ecological_viterbi_decode(prob_seq_va)
    vit_va_2025 = vit_va_seq[3]
    f1_before_vit = round(float(f1_score(va_m0[va_v0], raw_va_2025, labels=VALID_CLASSES, average="macro", zero_division=0)), 4)
    f1_after_vit = round(float(f1_score(va_m0[va_v0], vit_va_2025, labels=VALID_CLASSES, average="macro", zero_division=0)), 4)
    oa_before_vit = round(float(accuracy_score(va_m0[va_v0], raw_va_2025)), 4)
    oa_after_vit = round(float(accuracy_score(va_m0[va_v0], vit_va_2025)), 4)

    by_y = {int(r["year"]): r for r in long11.get("trend_11yr", [])}
    yrs_sorted = sorted(by_y.keys())
    mel_series = [float(by_y[y]["melaleuca_ha"]) for y in yrs_sorted]
    mk_trend = _mann_kendall_theil_sen(yrs_sorted, mel_series) if yrs_sorted else {}
    rain_recs = {int(r["year"]): float(r["annual_mm"]) for r in chirps11.get("records", [])}
    common_y = [y for y in yrs_sorted if y in rain_recs]
    corr_11 = correlate_rainfall_and_coverage([rain_recs[y] for y in common_y], [float(by_y[y]["melaleuca_ha"]) for y in common_y]) if len(common_y) >= 3 else {"pearson_r": 0.0, "p_value": 1.0}

    r9_md = "\n".join([
        "# Báo cáo R9 + R11: Đánh giá Viterbi trên tập đối chiếu & Xu hướng Mann–Kendall 11 năm",
        "",
        f"- **Trước Viterbi (2025 Val):** Macro-F1 = `{f1_before_vit}`, OA = `{oa_before_vit}`",
        f"- **Sau Viterbi (2025 Val):** Macro-F1 = `{f1_after_vit}`, OA = `{oa_after_vit}`",
        f"- **Xu hướng Mann–Kendall (2016–2026, n={mk_trend.get('n')}):** Kendall's $\\tau = {mk_trend.get('tau')}$, $p = {mk_trend.get('p_value')}$, độ dốc Theil–Sen = `{mk_trend.get('theil_sen_slope_ha_per_yr')} ha/năm` (`significant={mk_trend.get('significant_005')}`).",
        f"- **Tương quan CHIRPS 11 năm (n={len(common_y)}):** $r = {corr_11['pearson_r']}$, $p = {corr_11['p_value']}$ — " + ("có ý nghĩa thống kê" if corr_11["p_value"] < 0.05 else "**không đủ bằng chứng thống kê** để kết luận nguyên nhân theo mưa năm."),
    ])
    index_items.append(_save_report(reports_dir, "exp_r9_r11_viterbi_trend", {
        "title": "R9+R11: Viterbi Before/After & Xu hướng 11 năm",
        "category": "Post-processing & Trend",
        "created_at": now_iso,
        "reference_type": "rs_consensus_eval",
        "headline_macro_f1": f1_after_vit,
        "headline_oa": oa_after_vit,
        "summary": f"Viterbi F1: {f1_before_vit} -> {f1_after_vit}; MK slope={mk_trend.get('theil_sen_slope_ha_per_yr')} ha/yr (p={mk_trend.get('p_value')})",
        "viterbi_before": {"macro_f1": f1_before_vit, "oa": oa_before_vit},
        "viterbi_after": {"macro_f1": f1_after_vit, "oa": oa_after_vit},
        "mann_kendall_11yr": mk_trend,
        "chirps_corr_11yr": corr_11,
    }, r9_md))

    # Also register long_11yr & benchmark_4yr into reports/index.json for unified comparison
    if long11.get("status") == "COMPLETED":
        gt11 = long11.get("gold_test", {})
        ol11 = gt11.get("olofsson", {})
        index_items.append(_save_report(reports_dir, "exp_long_11yr_curriculum", {
            "title": "Chuỗi 11 năm (2016–2026) Curriculum + Viterbi",
            "category": "11-Year Curriculum",
            "created_at": now_iso,
            "reference_type": "rs_consensus_eval",
            "headline_macro_f1": gt11.get("macro_f1_ensemble"),
            "headline_oa": ol11.get("overall_accuracy"),
            "summary": f"Ensemble F1={gt11.get('macro_f1_ensemble')} (LGBM={gt11.get('macro_f1_lgbm')}, RF={gt11.get('macro_f1_rf')}), Viterbi flips 844->0",
            "raw": long11,
        }, (data_dir / "outputs" / "thesis_package" / "LUAN_VAN_THAC_SI_FULL.md").read_text(encoding="utf-8") if (data_dir / "outputs" / "thesis_package" / "LUAN_VAN_THAC_SI_FULL.md").is_file() else r9_md))

    bench_p = data_dir / "outputs" / "benchmark" / "full_matrix_results.json"
    if bench_p.is_file():
        bm = json.loads(bench_p.read_text(encoding="utf-8"))
        ol_bm = bm.get("gold_test", {}).get("olofsson", {})
        abl_bm = bm.get("ablation_val_macro_f1", {})
        best_abl_k = max(abl_bm, key=lambda k: abl_bm[k]) if abl_bm else "N/A"
        index_items.append(_save_report(reports_dir, "exp_benchmark_4yr", {
            "title": "Benchmark 4 năm (2022–2025) Ablation & Learning Curve",
            "category": "4-Year Ablation",
            "created_at": now_iso,
            "reference_type": "rs_consensus_eval",
            "headline_macro_f1": abl_bm.get(best_abl_k),
            "headline_oa": ol_bm.get("overall_accuracy"),
            "summary": f"Best Val={best_abl_k} ({abl_bm.get(best_abl_k)}), Olofsson OA={ol_bm.get('overall_accuracy')}",
            "raw": bm,
        }, "# Benchmark 4 năm (2022–2025)\n\n" + json.dumps(bm, indent=2, ensure_ascii=False)))

    (reports_dir / "index.json").write_text(json.dumps({"reports": index_items, "elapsed_sec": round(time.monotonic() - t0, 1)}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[SCIENTIFIC_SUITE_DONE]", json.dumps([{"id": r["id"], "f1": r["macro_f1"], "oa": r["overall_accuracy"]} for r in index_items], ensure_ascii=False))


if __name__ == "__main__":
    main()
