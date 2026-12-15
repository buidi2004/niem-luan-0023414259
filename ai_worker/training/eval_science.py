"""Scientific evaluation: temperature scaling, block bootstrap CI, Olofsson et al. 2014."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np


def softmax_with_temperature(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Softmax over class axis 0 (C, ...) or axis 1 (N, C, ...). Temperature T>0."""
    t = max(float(temperature), 1e-3)
    arr = np.asarray(logits, dtype=np.float64) / t
    axis = 1 if arr.ndim >= 3 and arr.shape[0] > 1 and arr.shape[1] <= 32 else 0
    # Prefer class axis: if first dim looks like classes (<=32) and is smaller than spatial, use 0.
    if arr.ndim >= 2 and arr.shape[0] <= 32:
        axis = 0
    elif arr.ndim >= 3:
        axis = 1
    shifted = arr - np.max(arr, axis=axis, keepdims=True)
    exp = np.exp(np.clip(shifted, -50.0, 50.0))
    return (exp / np.maximum(exp.sum(axis=axis, keepdims=True), 1e-12)).astype(np.float32)


def fit_temperature(
    logits: np.ndarray,
    targets: np.ndarray,
    ignore_index: int = 255,
    t_grid: Optional[Sequence[float]] = None,
) -> float:
    """Pick scalar T on a validation set by minimizing NLL. logits (C, N) or (N, C), targets (N,)."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64).reshape(-1)
    if z.ndim == 2 and z.shape[0] <= 32 and z.shape[1] == y.size:
        z = z.T  # (N, C)
    elif z.ndim != 2 or z.shape[0] != y.size:
        raise ValueError(f"logits/targets shape mismatch: {z.shape} vs {y.shape}")
    valid = (y != ignore_index) & (y >= 0) & (y < z.shape[1])
    if int(valid.sum()) < 8:
        return 1.0
    z = z[valid]
    y = y[valid]
    grid = list(t_grid) if t_grid is not None else [round(0.5 + 0.1 * i, 2) for i in range(36)]
    best_t, best_nll = 1.0, float("inf")
    for t in grid:
        t = max(float(t), 1e-3)
        shifted = z / t
        shifted = shifted - shifted.max(axis=1, keepdims=True)
        log_p = shifted - np.log(np.exp(np.clip(shifted, -50, 50)).sum(axis=1, keepdims=True))
        nll = float(-log_p[np.arange(y.size), y].mean())
        if nll < best_nll:
            best_nll = nll
            best_t = t
    return float(best_t)


def _safe_f1(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[int]) -> float:
    scores = []
    for c in labels:
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        scores.append(0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(scores)) if scores else 0.0


def bootstrap_block_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    block_ids: np.ndarray,
    labels: Sequence[int] = (1, 2, 3, 4, 5, 6, 7),
    n_boot: int = 400,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """95% CI of macro-F1 by resampling spatial blocks, never pixels."""
    yt = np.asarray(y_true).reshape(-1)
    yp = np.asarray(y_pred).reshape(-1)
    bid = np.asarray(block_ids).reshape(-1)
    if yt.shape != yp.shape or yt.shape != bid.shape:
        raise ValueError("y_true, y_pred and block_ids must share shape")
    uniq = np.unique(bid)
    if uniq.size == 0:
        return {"macro_f1": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_blocks": 0}
    rng = np.random.default_rng(seed)
    groups = {int(b): np.flatnonzero(bid == b) for b in uniq}
    keys = np.array(list(groups.keys()))
    stats = np.empty(int(n_boot), dtype=np.float64)
    for i in range(int(n_boot)):
        draw = rng.choice(keys, size=keys.size, replace=True)
        idx = np.concatenate([groups[int(k)] for k in draw])
        stats[i] = _safe_f1(yt[idx], yp[idx], labels)
    point = _safe_f1(yt, yp, labels)
    lo = float(np.quantile(stats, alpha / 2))
    hi = float(np.quantile(stats, 1 - alpha / 2))
    return {
        "macro_f1": round(point, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "n_blocks": int(keys.size),
        "n_boot": int(n_boot),
    }


def olofsson_area_accuracy(
    reference: np.ndarray,
    predicted_map: np.ndarray,
    sample_points: np.ndarray,
    class_ids: Sequence[int],
    pixel_area_ha: float = 0.01,
) -> Dict[str, object]:
    """Stratified random-point area and accuracy (Olofsson et al. 2014).

    sample_points is an integer array of class ids drawn inside the map (the reference
    label at each sample). Strata are the mapped classes in `predicted_map`.
    """
    ref_s = np.asarray(sample_points, dtype=np.int64).reshape(-1)
    # Caller passes paired mapped labels at the same sample locations.
    if isinstance(predicted_map, tuple):
        mapped_s = np.asarray(predicted_map[0], dtype=np.int64).reshape(-1)
        area_by_class = predicted_map[1]
    else:
        raise ValueError("predicted_map must be (mapped_sample_labels, {class: pixel_count})")
    if ref_s.shape != mapped_s.shape:
        raise ValueError("sample reference and mapped labels must match")
    classes = [int(c) for c in class_ids]
    counts = {c: int(area_by_class.get(c, 0)) for c in classes}
    total = float(sum(counts.values())) or 1.0
    w = {c: counts[c] / total for c in classes}
    # Error matrix p_ij: rows = map class i, cols = reference class j, estimated proportion.
    n_i = {c: int((mapped_s == c).sum()) for c in classes}
    p = np.zeros((len(classes), len(classes)), dtype=np.float64)
    for i, ci in enumerate(classes):
        if n_i[ci] == 0 or w[ci] == 0:
            continue
        for j, cj in enumerate(classes):
            n_ij = int(((mapped_s == ci) & (ref_s == cj)).sum())
            p[i, j] = w[ci] * (n_ij / n_i[ci])
    users = {}
    producers = {}
    area_ha = {}
    for i, ci in enumerate(classes):
        row = p[i].sum()
        col = p[:, i].sum()
        users[str(ci)] = round(float(p[i, i] / row), 4) if row > 0 else 0.0
        producers[str(ci)] = round(float(p[i, i] / col), 4) if col > 0 else 0.0
        area_ha[str(ci)] = round(float(col * total * pixel_area_ha), 4)
    oa = float(np.trace(p))
    return {
        "overall_accuracy": round(oa, 4),
        "users_accuracy": users,
        "producers_accuracy": producers,
        "estimated_area_ha": area_ha,
        "mapped_area_weight": {str(c): round(w[c], 4) for c in classes},
    }


def coverage_error_metrics(pred_frac: np.ndarray, ref_frac: np.ndarray) -> Dict[str, float]:
    """MAE, RMSE, bias and R^2 between predicted and reference cover fractions (e.g. 100 m cells)."""
    p = np.asarray(pred_frac, dtype=np.float64).reshape(-1)
    r = np.asarray(ref_frac, dtype=np.float64).reshape(-1)
    if p.shape != r.shape or p.size == 0:
        raise ValueError("pred_frac and ref_frac must be non-empty and equal length")
    err = p - r
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    var = float(np.var(r))
    r2 = 1.0 if var < 1e-12 and mae < 1e-12 else (0.0 if var < 1e-12 else 1.0 - float(np.mean(err ** 2)) / var)
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "bias": round(bias, 4), "r2": round(r2, 4), "n": int(p.size)}
