"""Scientific evaluation utilities: Temperature Scaling, Block Bootstrap CI, and Olofsson (2014) estimator."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from training.spatial_split import IGNORE_INDEX


def fit_temperature_scaling(
    logits: np.ndarray,
    targets: np.ndarray,
    ignore_index: int = IGNORE_INDEX,
    max_iter: int = 50,
    lr: float = 0.05,
) -> Dict[str, float]:
    """Fit scalar Temperature T > 0 on validation logits/targets by minimizing NLL (ignoring ignore_index)."""
    if logits.ndim == 4:
        # (N, C, H, W) -> (N*H*W, C)
        n_cls = logits.shape[1]
        flat_logits = np.transpose(logits, (0, 2, 3, 1)).reshape(-1, n_cls)
        flat_targets = targets.reshape(-1)
    elif logits.ndim == 2:
        flat_logits = logits
        flat_targets = targets.reshape(-1)
    else:
        raise ValueError(f"Expected logits of shape (N, C, H, W) or (M, C), got {logits.shape}")

    valid = (flat_targets != ignore_index) & (flat_targets >= 0) & (flat_targets < flat_logits.shape[1])
    if not np.any(valid):
        return {"temperature": 1.0, "nll_before": 0.0, "nll_after": 0.0}

    l_t = torch.from_numpy(flat_logits[valid].astype(np.float32))
    y_t = torch.from_numpy(flat_targets[valid].astype(np.int64))

    with torch.no_grad():
        nll_before = float(F.cross_entropy(l_t, y_t).item())

    log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    optimizer = torch.optim.LBFGS([log_temp], lr=lr, max_iter=max_iter)

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=20.0)
        loss = F.cross_entropy(l_t / temp, y_t)
        loss.backward()
        return loss

    optimizer.step(_closure)
    with torch.no_grad():
        temp_val = float(torch.exp(log_temp).clamp(min=0.05, max=20.0).item())
        nll_after = float(F.cross_entropy(l_t / temp_val, y_t).item())

    if nll_after > nll_before + 1e-6:
        return {"temperature": 1.0, "nll_before": round(nll_before, 6), "nll_after": round(nll_before, 6)}
    return {
        "temperature": round(temp_val, 4),
        "nll_before": round(nll_before, 6),
        "nll_after": round(nll_after, 6),
    }


def apply_temperature_to_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Scale logits by 1/T and return calibrated softmax probabilities."""
    t = max(0.05, float(temperature))
    scaled = logits.astype(np.float32, copy=False) / t
    axis = 1 if scaled.ndim == 4 else -1
    shifted = scaled - np.max(scaled, axis=axis, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.maximum(np.sum(exp_vals, axis=axis, keepdims=True), 1e-12)


def save_temperature_to_model(weights_path: str, temperature: float) -> None:
    """Persist calibrated temperature T into both .pt checkpoint and .metrics.json."""
    w_path = Path(weights_path)
    if w_path.is_file() and w_path.suffix == ".pt":
        ckpt = torch.load(str(w_path), map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict):
            ckpt["temperature"] = float(temperature)
            torch.save(ckpt, str(w_path))
    m_path = w_path.with_suffix(".metrics.json")
    if m_path.is_file():
        data = json.loads(m_path.read_text(encoding="utf-8"))
        data["temperature"] = float(temperature)
        m_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _macro_f1_from_arrays(y_true: np.ndarray, y_pred: np.ndarray, classes: Sequence[int]) -> float:
    f1s = []
    for c in classes:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1s.append((2.0 * tp) / float(denom))
    return float(np.mean(f1s)) if f1s else 0.0


def _macro_iou_from_arrays(y_true: np.ndarray, y_pred: np.ndarray, classes: Sequence[int]) -> float:
    ious = []
    for c in classes:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = tp + fp + fn
        if denom > 0:
            ious.append(tp / float(denom))
    return float(np.mean(ious)) if ious else 0.0


def per_class_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: Sequence[int] = (1, 2, 3, 4, 5, 6, 7),
) -> Dict[str, Dict[str, float]]:
    """Compute per-class Precision, Recall, F1, IoU, and Support."""
    yt = y_true.reshape(-1)
    yp = y_pred.reshape(-1)
    out: Dict[str, Dict[str, float]] = {}
    for c in classes:
        tp = int(np.sum((yt == c) & (yp == c)))
        fp = int(np.sum((yt != c) & (yp == c)))
        fn = int(np.sum((yt == c) & (yp != c)))
        support = tp + fn
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(support) if support > 0 else 0.0
        f1 = (2.0 * tp) / float(2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        iou = tp / float(tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        out[str(c)] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "iou": round(iou, 4),
            "support": support,
        }
    return out


def assert_all_classes_present(
    mask: np.ndarray,
    classes: Sequence[int] = (1, 2, 3, 4, 5, 6, 7),
    split_name: str = "split",
) -> None:
    """Fail fast if any required class has support == 0 in a split."""
    missing = [int(c) for c in classes if not np.any(mask == c)]
    if missing:
        raise ValueError(f"Split '{split_name}' is missing classes {missing} (support == 0).")


def block_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_ids: np.ndarray,
    classes: Sequence[int] = (1, 2, 3, 4, 5, 6, 7),
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    ignore_index: int = IGNORE_INDEX,
) -> Dict[str, object]:
    """Compute 95% confidence intervals via block bootstrap (resampling by block_id, never pixel)."""
    yt = y_true.reshape(-1)
    yp = y_pred.reshape(-1)
    g = group_ids.reshape(-1)

    valid = (yt != ignore_index) & np.isin(yt, list(classes))
    yt, yp, g = yt[valid], yp[valid], g[valid]
    if len(yt) == 0:
        return {"n_groups": 0, "macro_f1": {}, "macro_iou": {}, "per_class_f1_ci": {}}

    unique_groups = np.unique(g)
    group_slices: List[Tuple[np.ndarray, np.ndarray]] = [
        (yt[g == gid], yp[g == gid]) for gid in unique_groups
    ]
    n_groups = len(group_slices)

    present_classes = [c for c in classes if np.any(yt == c)]
    point_f1 = _macro_f1_from_arrays(yt, yp, present_classes)
    point_iou = _macro_iou_from_arrays(yt, yp, present_classes)

    rng = np.random.default_rng(seed)
    f1_boots = np.empty(n_boot, dtype=np.float64)
    iou_boots = np.empty(n_boot, dtype=np.float64)
    cls_boots: Dict[int, List[float]] = {c: [] for c in present_classes}

    for b in range(n_boot):
        picked = rng.integers(0, n_groups, size=n_groups)
        b_yt = np.concatenate([group_slices[i][0] for i in picked])
        b_yp = np.concatenate([group_slices[i][1] for i in picked])
        # Only average over classes present in this bootstrap sample to avoid fake 0.0 F1
        b_present = [c for c in present_classes if np.any(b_yt == c)]
        f1_boots[b] = _macro_f1_from_arrays(b_yt, b_yp, b_present)
        iou_boots[b] = _macro_iou_from_arrays(b_yt, b_yp, b_present)
        for c in b_present:
            tp = int(np.sum((b_yt == c) & (b_yp == c)))
            fp = int(np.sum((b_yt != c) & (b_yp == c)))
            fn = int(np.sum((b_yt == c) & (b_yp != c)))
            denom = 2 * tp + fp + fn
            if denom > 0:
                cls_boots[c].append((2.0 * tp) / float(denom))

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    per_class_ci = {
        str(c): {
            "ci_low": round(float(np.percentile(vals, lo_q)), 4),
            "ci_high": round(float(np.percentile(vals, hi_q)), 4),
        }
        for c, vals in cls_boots.items()
        if vals
    }
    return {
        "n_groups": int(n_groups),
        "n_boot": int(n_boot),
        "macro_f1": {
            "point": round(point_f1, 4),
            "ci_low": round(float(np.percentile(f1_boots, lo_q)), 4),
            "ci_high": round(float(np.percentile(f1_boots, hi_q)), 4),
        },
        "macro_iou": {
            "point": round(point_iou, 4),
            "ci_low": round(float(np.percentile(iou_boots, lo_q)), 4),
            "ci_high": round(float(np.percentile(iou_boots, hi_q)), 4),
        },
        "per_class_f1_ci": per_class_ci,
    }


def olofsson_area_and_accuracy(
    confusion_matrix: np.ndarray,
    map_areas_ha: Sequence[float],
    class_names: Optional[Sequence[str]] = None,
    z_score: float = 1.96,
) -> Dict[str, object]:
    """Stratified area and accuracy estimator per Olofsson et al. (2014).

    Args:
        confusion_matrix: (K, K) array where rows = mapped class (i), cols = reference class (j).
        map_areas_ha: Length-K sequence of total mapped area (ha) for each stratum i.
    """
    cm = np.asarray(confusion_matrix, dtype=np.float64)
    areas = np.asarray(map_areas_ha, dtype=np.float64)
    k = cm.shape[0]
    if cm.shape != (k, k) or areas.shape != (k,):
        raise ValueError("confusion_matrix must be (K, K) and map_areas_ha must have length K")

    total_area = float(np.sum(areas))
    if total_area <= 0:
        raise ValueError("Total mapped area must be > 0")

    w_i = areas / total_area
    n_i = np.sum(cm, axis=1)  # row totals (sample count per mapped stratum)

    # Estimated proportion matrix p_ij = W_i * (n_ij / n_i)
    p_ij = np.zeros_like(cm, dtype=np.float64)
    for i in range(k):
        if n_i[i] > 0:
            p_ij[i, :] = w_i[i] * (cm[i, :] / n_i[i])

    # Unbiased area proportions p_.j and areas (ha)
    p_col = np.sum(p_ij, axis=0)
    est_areas_ha = p_col * total_area

    # Standard error of area proportion per reference class j:
    # SE(p_.j) = sqrt( sum_i [ W_i^2 * (n_ij / n_i) * (1 - n_ij / n_i) / (n_i - 1) ] )
    se_p_col = np.zeros(k, dtype=np.float64)
    for j in range(k):
        var_j = 0.0
        for i in range(k):
            if n_i[i] > 1:
                p_hat = cm[i, j] / n_i[i]
                var_j += (w_i[i] ** 2) * (p_hat * (1.0 - p_hat)) / (n_i[i] - 1.0)
        se_p_col[j] = np.sqrt(max(0.0, var_j))
    se_areas_ha = se_p_col * total_area
    ci_areas_ha = z_score * se_areas_ha

    overall_acc = float(np.trace(p_ij))
    # Variance of Overall Accuracy
    var_oa = 0.0
    for i in range(k):
        if n_i[i] > 1:
            u_i = cm[i, i] / n_i[i]
            var_oa += (w_i[i] ** 2) * (u_i * (1.0 - u_i)) / (n_i[i] - 1.0)
    se_oa = float(np.sqrt(max(0.0, var_oa)))

    per_class = []
    for c in range(k):
        users_acc = float(p_ij[c, c] / w_i[c]) if w_i[c] > 0 and n_i[c] > 0 else 0.0
        producers_acc = float(p_ij[c, c] / p_col[c]) if p_col[c] > 0 else 0.0
        label = class_names[c] if class_names and c < len(class_names) else f"class_{c + 1}"
        per_class.append(
            {
                "class": label,
                "mapped_area_ha": round(float(areas[c]), 3),
                "adjusted_area_ha": round(float(est_areas_ha[c]), 3),
                "area_ci95_ha": round(float(ci_areas_ha[c]), 3),
                "users_accuracy": round(users_acc, 4),
                "producers_accuracy": round(producers_acc, 4),
            }
        )

    return {
        "total_area_ha": round(total_area, 3),
        "overall_accuracy": round(overall_acc, 4),
        "overall_accuracy_ci95": round(z_score * se_oa, 4),
        "per_class": per_class,
    }


def olofsson_from_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    map_areas_ha: Sequence[float],
    labels: Sequence[int] = (1, 2, 3, 4, 5, 6, 7),
    class_names: Optional[Sequence[str]] = None,
    z_score: float = 1.96,
) -> Dict[str, object]:
    """Build Olofsson (2014) matrix with rows=y_pred (mapped) and cols=y_true (reference)."""
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_pred.reshape(-1), y_true.reshape(-1), labels=list(labels))
    return olofsson_area_and_accuracy(cm, map_areas_ha, class_names=class_names, z_score=z_score)
