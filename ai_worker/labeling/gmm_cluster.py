"""Cluster-then-label on train blocks with RobustScaler + GMM, K chosen by BIC."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler


def select_gmm(
    x: np.ndarray,
    k_min: int = 2,
    k_max: int = 8,
    seed: int = 42,
) -> Tuple[GaussianMixture, RobustScaler, int]:
    """Fit RobustScaler on x (N, F) and keep the GMM with the lowest BIC."""
    if x.ndim != 2 or len(x) < k_min:
        raise ValueError("Need at least k_min rows to fit a GMM")
    scaler = RobustScaler()
    xs = scaler.fit_transform(x)
    best = None
    best_bic = float("inf")
    best_k = k_min
    upper = min(int(k_max), max(k_min, len(x) // 5))
    for k in range(k_min, upper + 1):
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            reg_covar=1e-5,
            random_state=seed,
            n_init=1,
            max_iter=80,
        )
        gmm.fit(xs)
        bic = float(gmm.bic(xs))
        if bic < best_bic:
            best, best_bic, best_k = gmm, bic, k
    return best, scaler, best_k


def weak_labels_from_gmm(
    features: np.ndarray,
    train_mask: np.ndarray,
    gps_labels: np.ndarray,
    gps_sites: np.ndarray,
    easy_classes: Sequence[int] = (4, 5, 6),
    min_gps: int = 5,
    min_sites: int = 2,
    min_purity: float = 0.85,
    min_posterior: float = 0.90,
    max_per_class: int = 400,
    ignore_index: int = 255,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Assign weak labels only to pure clusters. Returns (label_map, conf_map, meta).

    features: (C, H, W). train_mask/gps_labels/gps_sites: (H, W).
    gps_sites holds a positive site id on GPS pixels and 0 elsewhere.
    Pixels of easy classes and ignore stay out of the GMM fit.
    """
    feat = np.asarray(features, dtype=np.float32)
    c, h, w = feat.shape
    train = np.asarray(train_mask)
    gps = np.asarray(gps_labels)
    sites = np.asarray(gps_sites)
    labeled_easy = np.isin(train, list(easy_classes))
    eligible = (train >= 1) & (train <= 7) & (~labeled_easy) & (train != ignore_index)
    # Also allow unlabeled train pixels (0) that are not ignore, excluding easy cores already painted.
    unlabeled = (train == 0)
    fit_sel = (eligible | unlabeled) & np.isfinite(feat).all(axis=0)
    flat = feat.reshape(c, -1).T
    idx = np.flatnonzero(fit_sel.reshape(-1))
    labels = np.zeros((h, w), dtype=np.uint8)
    conf = np.zeros((h, w), dtype=np.float32)
    meta: Dict[str, object] = {"assigned_pixels": 0, "k": 0, "accepted_components": []}
    if idx.size < 20:
        return labels, conf, meta

    gmm, scaler, k = select_gmm(flat[idx])
    meta["k"] = int(k)
    xs = scaler.transform(flat[idx])
    comp = gmm.predict(xs)
    post = gmm.predict_proba(xs).max(axis=1)
    gps_flat = gps.reshape(-1)
    site_flat = sites.reshape(-1)

    accepted = {}
    for comp_id in range(k):
        members = idx[comp == comp_id]
        gps_m = members[(gps_flat[members] >= 1) & (gps_flat[members] <= 7)]
        if gps_m.size < min_gps:
            continue
        site_ids = site_flat[gps_m]
        site_ids = site_ids[site_ids > 0]
        if np.unique(site_ids).size < min_sites:
            continue
        votes = gps_flat[gps_m]
        classes, counts = np.unique(votes, return_counts=True)
        purity = float(counts.max() / counts.sum())
        if purity < min_purity:
            continue
        cls = int(classes[int(np.argmax(counts))])
        accepted[comp_id] = cls
        meta["accepted_components"].append({"component": int(comp_id), "class_id": cls, "purity": round(purity, 3), "n_gps": int(gps_m.size)})

    assigned = 0
    class_counts: Dict[int, int] = {}
    for local_i, pix in enumerate(idx):
        comp_id = int(comp[local_i])
        if comp_id not in accepted or float(post[local_i]) < min_posterior:
            continue
        cls_id = accepted[comp_id]
        if class_counts.get(cls_id, 0) >= max_per_class:
            continue
        yy, xx = divmod(int(pix), w)
        labels[yy, xx] = np.uint8(cls_id)
        conf[yy, xx] = 0.45
        class_counts[cls_id] = class_counts.get(cls_id, 0) + 1
        assigned += 1
    meta["assigned_pixels"] = int(assigned)
    return labels, conf, meta
