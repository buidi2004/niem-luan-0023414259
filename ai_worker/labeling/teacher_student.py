"""Teacher on satellite embeddings + seasonal indices. Student stays on S2+S1 only."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


def train_teacher(
    embedding: np.ndarray,
    seasonal_indices: np.ndarray,
    labels: np.ndarray,
    kind: str = "rf",
    seed: int = 42,
    max_pixels: int = 20000,
):
    """Fit a teacher. embedding (E,H,W), seasonal_indices (S,H,W), labels (H,W) in 1..7."""
    emb = np.asarray(embedding, dtype=np.float32)
    sea = np.asarray(seasonal_indices, dtype=np.float32)
    lab = np.asarray(labels)
    feat = np.concatenate([emb, sea], axis=0)
    c, h, w = feat.shape
    flat = feat.reshape(c, -1).T
    y = lab.reshape(-1)
    valid = (y >= 1) & (y <= 7) & np.isfinite(flat).all(axis=1)
    x = flat[valid]
    yv = y[valid]
    if len(np.unique(yv)) < 2 or len(yv) < 10:
        raise ValueError("Teacher needs at least two classes and 10 labeled pixels")
    if len(yv) > max_pixels:
        rng = np.random.default_rng(seed)
        take = rng.choice(len(yv), size=max_pixels, replace=False)
        x, yv = x[take], yv[take]
    if kind == "logreg":
        model = LogisticRegression(max_iter=200, random_state=seed)
    else:
        model = RandomForestClassifier(n_estimators=40, random_state=seed, n_jobs=1)
    model.fit(x, yv)
    model._teacher_kind = kind
    return model


def teacher_weak_labels(
    model,
    embedding: np.ndarray,
    seasonal_indices: np.ndarray,
    train_region: np.ndarray,
    conf_value: float = 0.35,
    min_prob: float = 0.90,
    max_per_class: int = 400,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Emit class-balanced, high-confidence weak labels on train pixels only (never flood)."""
    emb = np.asarray(embedding, dtype=np.float32)
    sea = np.asarray(seasonal_indices, dtype=np.float32)
    feat = np.concatenate([emb, sea], axis=0)
    c, h, w = feat.shape
    flat = feat.reshape(c, -1).T
    region = np.asarray(train_region, dtype=bool).reshape(-1)
    labels = np.full((h, w), 255, dtype=np.uint8)
    conf = np.zeros((h, w), dtype=np.float32)
    idx = np.flatnonzero(region & np.isfinite(flat).all(axis=1))
    if idx.size == 0:
        return labels, conf
    pred = model.predict(flat[idx]).astype(np.int64)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(flat[idx]).max(axis=1)
    else:
        proba = np.full(idx.size, conf_value, dtype=np.float32)
    rng = np.random.default_rng(seed)
    for cls_id in np.unique(pred):
        if int(cls_id) < 1 or int(cls_id) > 7:
            continue
        cand = np.flatnonzero((pred == cls_id) & (proba >= float(min_prob)))
        if cand.size == 0:
            continue
        if cand.size > max_per_class:
            cand = rng.choice(cand, size=max_per_class, replace=False)
        for c_i in cand:
            yy, xx = divmod(int(idx[c_i]), w)
            labels[yy, xx] = np.uint8(cls_id)
            conf[yy, xx] = float(conf_value)
    return labels, conf


def student_feature_stack(s2: np.ndarray, s1: np.ndarray) -> np.ndarray:
    """Student inputs are S2+S1 only. Embeddings never enter this stack."""
    return np.concatenate([np.asarray(s2, dtype=np.float32), np.asarray(s1, dtype=np.float32)], axis=0)
