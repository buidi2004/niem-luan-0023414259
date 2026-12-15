"""Tier 2 Human-on-the-Loop Orchestrator: strict --stage train vs --stage final-gold-eval, Tiered Ablation Gate, Fixed Human Val."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import rasterio
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from labeling.active_points import suggest_margin_points
from labeling.gmm_cluster import weak_labels_from_gmm
from labeling.jm_distance import jm_matrix, merge_pairs_below
from labeling.losses import symmetric_ce_dice
from labeling.physics_rules import paint_easy_classes
from labeling.self_training import select_pseudo_pixels
from labeling.teacher_student import train_teacher, teacher_weak_labels
from training.eval import (
    assert_all_classes_present,
    block_bootstrap_ci,
    olofsson_from_predictions,
    per_class_classification_metrics,
)
from training.run_experiments import _build_synthetic_benchmark
from training.spatial_split import (
    IGNORE_INDEX,
    apply_channel_standardization,
    build_split_masks,
    compute_block_ids,
    compute_channel_stats,
)
from training.train_rf import extract_spatial_context_features
from training.train_unet import build_model
from worker.inference import prepare_s2_model_input

CLASSES = (1, 2, 3, 4, 5, 6, 7)


def guardrail_run_pytest() -> None:
    """Guardrail 2: Never train if anti-leakage / CRS / coverage pytest suite fails."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    test_file = Path(__file__).resolve().parent.parent / "tests" / "test_phase2_pipeline.py"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(test_file), "-q"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"GUARDRAIL ABORT: pytest failed before training!\n{proc.stdout}\n{proc.stderr}"
        )


def _load_scene_and_masks(out_p: Path, seed: int):
    raw_img = Path("data/raw/tramchim_2025_dry.tif")
    raw_msk = Path("data/processed/web_mask_2025.tif")
    if raw_img.is_file() and raw_msk.is_file():
        data_mode = "real_tram_chim"
        with rasterio.open(raw_img) as src:
            img = src.read()
            transform = src.transform
        with rasterio.open(raw_msk) as msrc:
            gps_mask = msrc.read(1).astype(np.uint8)
    else:
        data_mode = "synthetic_benchmark"
        _, _, img, gps_mask, transform = _build_synthetic_benchmark(out_p, seed=seed)
    return data_mode, img, gps_mask, transform


def _fit_eval_rf_with_weights(
    flat_feat: np.ndarray,
    label_mask: np.ndarray,
    conf_map: np.ndarray,
    val_mask: np.ndarray,
    seed: int = 42,
) -> Tuple[RandomForestClassifier, float, Dict[str, Dict[str, float]]]:
    """Train Spatial-Context RF with mandatory sample_weight=conf_map and evaluate on Fixed Human Val."""
    tr_idx = ((label_mask >= 1) & (label_mask <= 7) & (conf_map > 0.0)).reshape(-1)
    va_idx = ((val_mask >= 1) & (val_mask <= 7)).reshape(-1)
    y_tr = label_mask.reshape(-1)[tr_idx]
    w_tr = conf_map.reshape(-1)[tr_idx]
    clf = RandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=-1)
    clf.fit(flat_feat[tr_idx], y_tr, sample_weight=w_tr)
    va_true = val_mask.reshape(-1)[va_idx]
    va_pred = clf.predict(flat_feat[va_idx])
    macro_f1 = float(f1_score(va_true, va_pred, average="macro", zero_division=0))
    per_cls = per_class_classification_metrics(va_true, va_pred, CLASSES)
    return clf, macro_f1, per_cls


def gate_weak_tier(
    tier_name: str,
    tier_mask: np.ndarray,
    tier_conf_val: float,
    cur_label_mask: np.ndarray,
    cur_conf_map: np.ndarray,
    cur_f1: float,
    cur_per_cls: Dict[str, Dict[str, float]],
    flat_feat: np.ndarray,
    val_mask: np.ndarray,
    forbidden_mask: np.ndarray,
    seed: int = 42,
    max_class_drop: float = 0.02,
    min_gain: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, RandomForestClassifier, float, Dict[str, Dict[str, float]], Dict[str, object]]:
    """Tiered Ablation Gate: accept weak tier only if Fixed Human Val F1 gains >= min_gain and no class drops > max_class_drop."""
    fill = (
        (cur_label_mask == IGNORE_INDEX)
        & (tier_mask >= 1)
        & (tier_mask <= 7)
        & (~forbidden_mask)
    )
    n_added = int(fill.sum())
    if n_added == 0:
        clf, f1_now, cls_now = _fit_eval_rf_with_weights(flat_feat, cur_label_mask, cur_conf_map, val_mask, seed=seed)
        return cur_label_mask, cur_conf_map, clf, f1_now, cls_now, {
            "tier": tier_name,
            "status": "skipped_empty",
            "added_pixels": 0,
            "val_f1_before": round(cur_f1, 4),
            "val_f1_after": round(cur_f1, 4),
        }

    cand_mask = cur_label_mask.copy()
    cand_conf = cur_conf_map.copy()
    cand_mask[fill] = tier_mask[fill]
    cand_conf[fill] = float(tier_conf_val)

    cand_clf, cand_f1, cand_cls = _fit_eval_rf_with_weights(flat_feat, cand_mask, cand_conf, val_mask, seed=seed)

    reject_reason: Optional[str] = None
    if cand_f1 < cur_f1 + float(min_gain) - 1e-6:
        reject_reason = f"fixed_val_macro_f1 {cand_f1:.4f} < {cur_f1:.4f} + {min_gain:.4f}"
    else:
        for c_str, m_new in cand_cls.items():
            if c_str in cur_per_cls and m_new["f1"] < cur_per_cls[c_str]["f1"] - max_class_drop:
                reject_reason = (
                    f"class {c_str} F1 dropped > {max_class_drop} "
                    f"({cur_per_cls[c_str]['f1']:.4f} -> {m_new['f1']:.4f})"
                )
                break

    if reject_reason is not None:
        clf_keep, _, _ = _fit_eval_rf_with_weights(flat_feat, cur_label_mask, cur_conf_map, val_mask, seed=seed)
        return cur_label_mask, cur_conf_map, clf_keep, cur_f1, cur_per_cls, {
            "tier": tier_name,
            "status": "rejected",
            "reason": reject_reason,
            "candidate_pixels": n_added,
            "accepted_pixels": 0,
            "val_f1_before": round(cur_f1, 4),
            "val_f1_candidate": round(cand_f1, 4),
        }

    return cand_mask, cand_conf, cand_clf, cand_f1, cand_cls, {
        "tier": tier_name,
        "status": "accepted",
        "accepted_pixels": n_added,
        "val_f1_before": round(cur_f1, 4),
        "val_f1_after": round(cand_f1, 4),
    }


def run_train_stage(
    out_dir: str = "data/outputs/tier2",
    auto_approve: bool = False,
    seed: int = 42,
) -> Dict[str, object]:
    """Run Gates A -> B (with Tiered Ablation) -> C strictly on train + Fixed Human Val. NEVER touches Gold Test."""
    guardrail_run_pytest()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    data_mode, img, gps_mask, transform = _load_scene_and_masks(out_p, seed=seed)
    norm_img = prepare_s2_model_input(img, crs="EPSG:32648")

    train_m, fixed_val_m, gold_test_m, split_meta = build_split_masks(
        gps_mask, transform=transform, fold=0, n_folds=5, seed=seed
    )
    is_test_block = (gold_test_m >= 1) & (gold_test_m <= 7)
    is_val_block = (fixed_val_m >= 1) & (fixed_val_m <= 7)
    forbidden = is_test_block | is_val_block

    assert_all_classes_present(train_m, CLASSES, split_name="train")
    assert_all_classes_present(fixed_val_m, CLASSES, split_name="fixed_human_val")

    # Gate A: JM Separability
    jm = jm_matrix(norm_img, gps_mask, CLASSES)
    merges = merge_pairs_below(jm, threshold=1.0)
    (out_p / "gate_a_jm.json").write_text(
        json.dumps({"gate": "A_EXTERNAL_ANCHOR", "data_mode": data_mode, "jm_merges_below_1": merges}, indent=2),
        encoding="utf-8",
    )
    if merges and not auto_approve:
        return {
            "paused_at": "GATE_B_CLASS_APPROVAL",
            "jm_merges_below_1": merges,
            "message": "Phát hiện cặp lớp có JM < 1.0. Duyệt gộp lớp hoặc chạy với --auto-approve để tiếp tục.",
        }

    # Prepare Spatial-Context features standardized strictly on human train pixels
    h, w = gps_mask.shape
    gps_tr = (train_m >= 1) & (train_m <= 7)
    c_mean, c_std = compute_channel_stats([norm_img], [train_m], ignore_index=IGNORE_INDEX)
    x_std = apply_channel_standardization(norm_img, c_mean, c_std)
    ctx_feat = extract_spatial_context_features(x_std, windows=(3, 7))
    flat_ctx = np.transpose(ctx_feat, (1, 2, 0)).reshape(-1, ctx_feat.shape[0])

    # Tier 1 Baseline: gps_human only (conf = 1.0)
    label_mask = np.full((h, w), IGNORE_INDEX, dtype=np.uint8)
    conf_map = np.zeros((h, w), dtype=np.float32)
    label_mask[gps_tr] = train_m[gps_tr]
    conf_map[gps_tr] = 1.0

    clf, cur_f1, cur_cls = _fit_eval_rf_with_weights(flat_ctx, label_mask, conf_map, fixed_val_m, seed=seed)
    tier_gate_log: List[Dict[str, object]] = [
        {
            "tier": "gps_human",
            "status": "baseline",
            "accepted_pixels": int(gps_tr.sum()),
            "val_f1_after": round(cur_f1, 4),
        }
    ]

    # Tier 2: physics_rule (water=5, burn=6, dike=7, conf = 0.7)
    mndwi = (img[1] - img[4]) / (img[1] + img[4] + 1e-6)
    vv_sim = np.where(gps_mask == 5, -18.5, -11.0).astype(np.float32)
    dnbr_sim = np.where(gps_mask == 6, 0.35, 0.0).astype(np.float32)
    easy_mask = paint_easy_classes(mndwi, vv_sim, dnbr_sim, gps_mask == 7, dike_id=7)
    label_mask, conf_map, clf, cur_f1, cur_cls, log_t2 = gate_weak_tier(
        "physics_rule", easy_mask, 0.7, label_mask, conf_map, cur_f1, cur_cls, flat_ctx, fixed_val_m, forbidden, seed=seed
    )
    tier_gate_log.append(log_t2)

    # Tier 3: gmm_cluster (RobustScaler + GMM/BIC, posterior >= 0.90, max 400/class, conf = 0.45)
    gps_sites = np.zeros((h, w), dtype=np.int32)
    gps_sites[gps_tr] = (np.arange(h)[:, None] // 50 * 10 + np.arange(w)[None, :] // 50 + 1)[gps_tr]
    gmm_lbl, _, _ = weak_labels_from_gmm(
        norm_img,
        np.where((label_mask >= 1) & (label_mask <= 7), label_mask, 0),
        np.where(gps_tr, train_m, IGNORE_INDEX),
        gps_sites,
        min_gps=5,
        min_sites=2,
        min_purity=0.85,
        min_posterior=0.90,
        max_per_class=400,
    )
    label_mask, conf_map, clf, cur_f1, cur_cls, log_t3 = gate_weak_tier(
        "gmm_cluster", gmm_lbl, 0.45, label_mask, conf_map, cur_f1, cur_cls, flat_ctx, fixed_val_m, forbidden, seed=seed
    )
    tier_gate_log.append(log_t3)

    # Tier 4a: embedding_teacher (min_prob >= 0.90, max 400/class, conf = 0.35)
    rng = np.random.default_rng(seed)
    train_region = ~forbidden
    emb_sim = np.concatenate([norm_img, norm_img[:4] * 0.8 + rng.normal(0, 0.05, (4, h, w)).astype(np.float32)], axis=0)
    t_model = train_teacher(emb_sim, norm_img, np.where(gps_tr, train_m, IGNORE_INDEX), kind="rf", seed=seed)
    t_lbl, _ = teacher_weak_labels(
        t_model, emb_sim, norm_img, train_region, conf_value=0.35, min_prob=0.90, max_per_class=400, seed=seed
    )
    label_mask, conf_map, clf, cur_f1, cur_cls, log_t4a = gate_weak_tier(
        "embedding_teacher", t_lbl, 0.35, label_mask, conf_map, cur_f1, cur_cls, flat_ctx, fixed_val_m, forbidden, seed=seed
    )
    tier_gate_log.append(log_t4a)

    # Tier 4b: self_training (conf >= 0.90, class-balanced, spatially spaced, conf = 0.35)
    probs_all = clf.predict_proba(flat_ctx).reshape(h, w, -1)
    sorted_p = np.sort(probs_all, axis=2)
    max_p = sorted_p[:, :, -1]
    margin = max_p - sorted_p[:, :, -2]
    pred_full = clf.classes_[np.argmax(probs_all, axis=2)].astype(np.uint8)

    bx, by, _ = compute_block_ids(h, w, transform, block_size_m=1000.0)
    block_ids = (bx * 10000 + by).astype(np.int64)
    pseudo_sel = select_pseudo_pixels(
        max_p, pred_full, train_region & (label_mask == IGNORE_INDEX), block_ids, conf_threshold=0.90, min_spacing_px=6, max_per_class=200
    )
    pseudo_mask = np.where(pseudo_sel, pred_full, IGNORE_INDEX).astype(np.uint8)
    label_mask, conf_map, clf, cur_f1, cur_cls, log_t4b = gate_weak_tier(
        "self_training", pseudo_mask, 0.35, label_mask, conf_map, cur_f1, cur_cls, flat_ctx, fixed_val_m, forbidden, seed=seed
    )
    tier_gate_log.append(log_t4b)

    # Double-lock test & val blocks out of label_mask
    label_mask[forbidden] = IGNORE_INDEX
    conf_map[forbidden] = 0.0

    # NoiseRobustSegLoss (SCE+Dice) smoke check with conf_map
    u_model = build_model(encoder_name="resnet18", in_channels=6, classes=8, dropout_p=0.2)
    with torch.no_grad():
        logits_s = u_model(torch.from_numpy(x_std[:, :64, :64][None, ...]).float())
        sce_loss = float(
            symmetric_ce_dice(
                logits_s,
                torch.from_numpy(label_mask[:64, :64][None, ...]).long(),
                torch.from_numpy(conf_map[:64, :64][None, ...]).float(),
                ignore_index=IGNORE_INDEX,
            ).item()
        )

    # Gate C: Diverse Margin Active Learning strictly outside Gold Test
    hard_pts = suggest_margin_points(
        margin,
        (~is_test_block) & (gps_mask != IGNORE_INDEX),
        transform,
        pixel_size_m=10.0,
        min_core_px=4,
        min_spacing_m=175.0,
        max_points=30,
        top1_map=pred_full,
        top2_map=clf.classes_[np.argsort(probs_all, axis=2)[:, :, -2]].astype(np.uint8),
    )
    (out_p / "gate_c_hard_points.json").write_text(json.dumps(hard_pts, indent=2), encoding="utf-8")

    # Guardrail 3: Auto-Reject against Fixed Human Val
    manifest_p = out_p / "run_manifest.json"
    promoted = True
    reject_reason = None
    if manifest_p.is_file():
        prev = json.loads(manifest_p.read_text(encoding="utf-8"))
        prev_f1 = float(prev.get("fixed_val_macro_f1", -1.0))
        prev_cls = prev.get("fixed_val_per_class", {})
        if prev_f1 >= 0.0:
            if cur_f1 < prev_f1 + 0.003:
                promoted = False
                reject_reason = f"fixed_val_macro_f1 {cur_f1:.4f} < {prev_f1:.4f} + 0.003"
            for c_str, metrics_c in cur_cls.items():
                if c_str in prev_cls and metrics_c["f1"] < prev_cls[c_str]["f1"] - 0.02:
                    promoted = False
                    reject_reason = f"Class {c_str} F1 dropped > 0.02 ({prev_cls[c_str]['f1']} -> {metrics_c['f1']})"

    joblib.dump({"classifier": clf, "channel_mean": c_mean, "channel_std": c_std}, out_p / "candidate_rf.joblib")
    np.save(out_p / "conf_map.npy", conf_map)
    np.save(out_p / "label_mask.npy", label_mask)

    source_counts = {t["tier"]: t.get("accepted_pixels", 0) for t in tier_gate_log}
    source_counts["ignore_255"] = int((label_mask == IGNORE_INDEX).sum())

    manifest = {
        "stage": "train",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "data_mode": data_mode,
        "data_hash": hashlib.sha256(gps_mask.tobytes()).hexdigest()[:16],
        "seed": seed,
        "ignore_index": IGNORE_INDEX,
        "tier_gate_log": tier_gate_log,
        "label_sources": source_counts,
        "fixed_val_macro_f1": round(cur_f1, 4),
        "fixed_val_per_class": cur_cls,
        "sce_dice_smoke_loss": round(sce_loss, 4),
        "hard_points_count": len(hard_pts),
        "promoted": promoted,
        "reject_reason": reject_reason,
        "gold_evaluated": False,
        "split_meta": split_meta,
    }
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_final_gold_eval(
    out_dir: str = "data/outputs/tier2",
    confirm_once: bool = False,
    seed: int = 42,
) -> Dict[str, object]:
    """Gate D: Run ONE-TIME evaluation on locked Gold Test Set with proper Olofsson (2014) orientation."""
    if not confirm_once:
        raise RuntimeError("Refusing Gold Test evaluation without --confirm-once.")

    out_p = Path(out_dir)
    manifest_p = out_p / "run_manifest.json"
    if not manifest_p.is_file() or not (out_p / "candidate_rf.joblib").is_file():
        raise RuntimeError("Run --stage train first before --stage final-gold-eval.")

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    if manifest.get("gold_evaluated"):
        raise RuntimeError("Gold Test Set was already evaluated once for this manifest! Refusing repeat evaluation.")

    _, img, gps_mask, transform = _load_scene_and_masks(out_p, seed=seed)
    norm_img = prepare_s2_model_input(img, crs="EPSG:32648")
    _, _, gold_test_m, _ = build_split_masks(gps_mask, transform=transform, fold=0, n_folds=5, seed=seed)
    assert_all_classes_present(gold_test_m, CLASSES, split_name="gold_test")

    bundle = joblib.load(out_p / "candidate_rf.joblib")
    clf = bundle["classifier"]
    x_std = apply_channel_standardization(norm_img, bundle["channel_mean"], bundle["channel_std"])
    ctx_feat = extract_spatial_context_features(x_std, windows=(3, 7))
    flat_ctx = np.transpose(ctx_feat, (1, 2, 0)).reshape(-1, ctx_feat.shape[0])

    pred_full = clf.predict(flat_ctx).reshape(gps_mask.shape).astype(np.uint8)
    te_idx = ((gold_test_m >= 1) & (gold_test_m <= 7)).reshape(-1)
    yt = gold_test_m.reshape(-1)[te_idx]
    yp = pred_full.reshape(-1)[te_idx]

    per_class = per_class_classification_metrics(yt, yp, CLASSES)
    bx, by, _ = compute_block_ids(gps_mask.shape[0], gps_mask.shape[1], transform, block_size_m=1000.0)
    block_groups = (bx * 10000 + by).astype(np.int64)
    gold_ci = block_bootstrap_ci(gold_test_m, pred_full, block_groups, classes=CLASSES, n_boot=1000, seed=seed)

    mapped_ha = [float((pred_full == c).sum()) * 0.01 for c in CLASSES]
    olofsson = olofsson_from_predictions(yt, yp, mapped_ha, labels=CLASSES, class_names=[f"Class_{c}" for c in CLASSES])

    manifest["stage"] = "final-gold-eval"
    manifest["gold_evaluated"] = True
    manifest["gold_test_per_class"] = per_class
    manifest["gold_test_bootstrap_ci"] = gold_ci
    manifest["olofsson_2014"] = olofsson
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Tier 2 Human-on-the-Loop Pipeline")
    parser.add_argument("--stage", default="train", choices=["train", "final-gold-eval"])
    parser.add_argument("--out-dir", default="data/outputs/tier2")
    parser.add_argument("--auto-approve", action="store_true")
    parser.add_argument("--confirm-once", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.stage == "train":
        res = run_train_stage(out_dir=args.out_dir, auto_approve=args.auto_approve, seed=args.seed)
    else:
        res = run_final_gold_eval(out_dir=args.out_dir, confirm_once=args.confirm_once, seed=args.seed)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
