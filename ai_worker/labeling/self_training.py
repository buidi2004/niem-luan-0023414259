"""At most 3 rounds of class-balanced, spatially spaced self-training on train blocks."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[int]) -> float:
    scores = []
    for c in labels:
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        scores.append(0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(scores)) if scores else 0.0


def select_pseudo_pixels(
    proba: np.ndarray,
    pred: np.ndarray,
    train_region: np.ndarray,
    block_ids: np.ndarray,
    conf_threshold: float = 0.85,
    min_spacing_px: int = 8,
    max_per_class: int = 400,
    seed: int = 42,
) -> np.ndarray:
    """Return a boolean mask of accepted pseudo pixels, balanced per class and spaced apart."""
    p = np.asarray(proba, dtype=np.float32)
    y = np.asarray(pred, dtype=np.int64)
    region = np.asarray(train_region, dtype=bool)
    h, w = y.shape
    chosen = np.zeros((h, w), dtype=bool)
    rng = np.random.default_rng(seed)
    classes = [int(c) for c in np.unique(y) if 1 <= int(c) <= 7]
    for c in classes:
        cand = np.argwhere(region & (y == c) & (p >= conf_threshold))
        if len(cand) == 0:
            continue
        order = rng.permutation(len(cand))
        kept: List[Tuple[int, int]] = []
        for i in order:
            r, col = (int(cand[i, 0]), int(cand[i, 1]))
            if any((r - rr) ** 2 + (col - cc) ** 2 < min_spacing_px ** 2 for rr, cc in kept):
                continue
            kept.append((r, col))
            if len(kept) >= max_per_class:
                break
        if not kept:
            continue
        # Balance: cap every class at the smallest class count after a first pass is done later.
        for r, col in kept:
            chosen[r, col] = True
    # Re-balance to the minority accepted class.
    present = [c for c in classes if int(((y == c) & chosen).sum()) > 0]
    if len(present) >= 2:
        cap = min(int(((y == c) & chosen).sum()) for c in present)
        for c in present:
            idx = np.argwhere((y == c) & chosen)
            if len(idx) > cap:
                drop = rng.choice(len(idx), size=len(idx) - cap, replace=False)
                for i in drop:
                    chosen[int(idx[i, 0]), int(idx[i, 1])] = False
    return chosen


def self_train_rounds(
    predict_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
    features: np.ndarray,
    true_labels: np.ndarray,
    val_labels: np.ndarray,
    train_region: np.ndarray,
    block_ids: np.ndarray,
    max_rounds: int = 3,
    weak_conf: float = 0.4,
) -> Dict[str, object]:
    """Run self-training. predict_fn(features) -> (pred HxW, confidence HxW).

    Stops early when validation macro-F1 on true labels does not improve.
    """
    rounds = max(1, min(3, int(max_rounds)))
    labels = np.where((true_labels >= 1) & (true_labels <= 7), true_labels, 0).astype(np.uint8)
    conf = np.where((labels >= 1) & (labels <= 7), 1.0, 0.0).astype(np.float32)
    history = []
    best_f1 = -1.0
    best_labels = labels.copy()
    best_conf = conf.copy()
    class_ids = [c for c in range(1, 8) if int((val_labels == c).sum()) > 0]
    if not class_ids:
        class_ids = list(range(1, 8))
    for r in range(rounds):
        pred, score = predict_fn(features)
        pred = np.asarray(pred)
        score = np.asarray(score, dtype=np.float32)
        val_pred = pred[(val_labels >= 1) & (val_labels <= 7)]
        val_true = val_labels[(val_labels >= 1) & (val_labels <= 7)]
        f1 = _macro_f1(val_true, val_pred, class_ids) if val_true.size else 0.0
        history.append({"round": r + 1, "val_macro_f1": round(f1, 4)})
        if f1 + 1e-4 < best_f1 and r > 0:
            break
        if f1 >= best_f1:
            best_f1 = f1
            best_labels = labels.copy()
            best_conf = conf.copy()
        take = select_pseudo_pixels(score, pred, train_region & (labels == 0), block_ids)
        labels = labels.copy()
        conf = conf.copy()
        labels[take] = pred[take].astype(np.uint8)
        conf[take] = np.float32(weak_conf)
    return {
        "labels": best_labels,
        "conf_map": best_conf,
        "best_val_macro_f1": round(float(best_f1), 4),
        "history": history,
        "rounds_run": len(history),
    }
