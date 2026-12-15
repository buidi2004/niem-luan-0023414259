"""Master's Thesis statistical significance, spatial autocorrelation, calibration (ECE/Brier), and interpretability."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, float]:
    """McNemar's test with Edwards continuity correction comparing two classifiers on identical test pixels."""
    yt = y_true.reshape(-1)
    ca = (pred_a.reshape(-1) == yt)
    cb = (pred_b.reshape(-1) == yt)
    b = int(np.sum(ca & (~cb)))   # A right, B wrong
    c = int(np.sum((~ca) & cb))   # A wrong, B right
    denom = b + c
    if denom == 0:
        return {"b_only_a": 0, "c_only_b": 0, "chi2": 0.0, "p_value": 1.0, "significant_005": False}
    chi2_val = ((abs(b - c) - 1.0) ** 2) / float(denom) if abs(b - c) >= 1 else 0.0
    p_val = float(stats.chi2.sf(chi2_val, df=1))
    return {
        "b_only_a": b,
        "c_only_b": c,
        "chi2": round(float(chi2_val), 4),
        "p_value": round(p_val, 6),
        "significant_005": bool(p_val < 0.05),
    }


def wilcoxon_cv_test(scores_a: Sequence[float], scores_b: Sequence[float]) -> Dict[str, object]:
    """Wilcoxon signed-rank test across paired Spatial 5-fold CV scores."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if np.allclose(a, b):
        return {"statistic": 0.0, "p_value": 1.0, "significant_005": False}
    res = stats.wilcoxon(a, b, zero_method="wilcox")
    return {
        "statistic": round(float(res.statistic), 4),
        "p_value": round(float(res.pvalue), 6),
        "significant_005": bool(res.pvalue < 0.05),
    }


def spatial_autocorrelation_variogram(
    values: np.ndarray,
    pixel_size_m: float = 10.0,
    max_lag_m: float = 1500.0,
    n_lags: int = 10,
    max_samples: int = 1200,
    seed: int = 42,
) -> Dict[str, object]:
    """Compute empirical semivariogram and Moran's I to justify 1x1 km block & 200-300 m buffer."""
    arr = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(arr)
    ys, xs = np.nonzero(valid)
    if len(ys) < 20:
        return {"morans_i": 0.0, "effective_range_m": 0.0, "lags_m": [], "semivariance": []}

    rng = np.random.default_rng(seed)
    if len(ys) > max_samples:
        take = rng.choice(len(ys), size=max_samples, replace=False)
        ys, xs = ys[take], xs[take]

    z = arr[ys, xs]
    z_dev = z - np.mean(z)
    coords = np.column_stack([ys * pixel_size_m, xs * pixel_size_m])
    dists = np.hypot(coords[:, None, 0] - coords[None, :, 0], coords[:, None, 1] - coords[None, :, 1])
    diff_sq = 0.5 * ((z[:, None] - z[None, :]) ** 2)

    edges = np.linspace(0.0, max_lag_m, n_lags + 1)
    lags_m, semivar = [], []
    for i in range(n_lags):
        mask = (dists > edges[i]) & (dists <= edges[i + 1])
        if np.any(mask):
            lags_m.append(round(float(0.5 * (edges[i] + edges[i + 1])), 1))
            semivar.append(round(float(np.mean(diff_sq[mask])), 6))

    # Moran's I using inverse-distance weights within 300m neighborhood
    w_mat = np.where((dists > 0) & (dists <= 300.0), 1.0 / np.maximum(dists, 1.0), 0.0)
    w_sum = float(np.sum(w_mat))
    denom = float(np.sum(z_dev ** 2))
    morans_i = (len(z) / w_sum) * (float(np.sum(w_mat * np.outer(z_dev, z_dev))) / denom) if w_sum > 0 and denom > 0 else 0.0

    # Estimate range where semivariance reaches 95% of sill
    sill = max(semivar) if semivar else 0.0
    eff_range = lags_m[-1] if lags_m else 0.0
    for lm, sv in zip(lags_m, semivar):
        if sv >= 0.95 * sill:
            eff_range = lm
            break

    return {
        "morans_i": round(float(morans_i), 4),
        "effective_range_m": float(eff_range),
        "lags_m": lags_m,
        "semivariance": semivar,
    }


def compute_calibration_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
    ignore_index: int = 255,
    n_bins: int = 10,
) -> Dict[str, object]:
    """Compute Expected Calibration Error (ECE) and multiclass Brier Score.

    probs: (N, C) or (C, H, W) calibrated probabilities.
    y_true: (N,) or (H, W) ground-truth integer labels.
    """
    p = np.asarray(probs, dtype=np.float64)
    yt = np.asarray(y_true).reshape(-1)
    if p.ndim == 3:
        p = np.transpose(p, (1, 2, 0)).reshape(-1, p.shape[0])
    elif p.ndim == 4:
        p = np.transpose(p, (0, 2, 3, 1)).reshape(-1, p.shape[1])

    valid = (yt != ignore_index) & (yt >= 0) & (yt < p.shape[1])
    if not np.any(valid):
        return {"ece": 0.0, "brier_score": 0.0, "bin_conf": [], "bin_acc": []}

    pv = p[valid]
    yv = yt[valid].astype(np.int64)
    conf = np.max(pv, axis=1)
    pred = np.argmax(pv, axis=1)
    correct = (pred == yv).astype(np.float64)

    # Multiclass Brier score
    one_hot = np.zeros_like(pv)
    one_hot[np.arange(len(yv)), yv] = 1.0
    brier = float(np.mean(np.sum((pv - one_hot) ** 2, axis=1)))

    # ECE across equal-width confidence bins
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_conf, bin_acc = [], []
    n_tot = float(len(yv))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if np.any(in_bin):
            mc = float(np.mean(conf[in_bin]))
            ma = float(np.mean(correct[in_bin]))
            ece += (np.sum(in_bin) / n_tot) * abs(ma - mc)
            bin_conf.append(round(mc, 4))
            bin_acc.append(round(ma, 4))

    return {
        "ece": round(float(ece), 5),
        "brier_score": round(brier, 5),
        "bin_conf": bin_conf,
        "bin_acc": bin_acc,
    }


def plot_reliability_diagram(
    cal_before: Dict[str, object],
    cal_after: Dict[str, object],
    out_png: Path,
) -> str:
    """Save 600-dpi Reliability Diagram comparing before/after Temperature Scaling."""
    fig, ax = plt.subplots(figsize=(5.5, 5), dpi=600)
    ax.plot([0, 1], [0, 1], "--", color="#64748b", label="Perfect Calibration")
    if cal_before.get("bin_conf"):
        ax.plot(
            cal_before["bin_conf"],
            cal_before["bin_acc"],
            "o-",
            color="#dc2626",
            label=f"Before (ECE={cal_before['ece']:.4f})",
        )
    if cal_after.get("bin_conf"):
        ax.plot(
            cal_after["bin_conf"],
            cal_after["bin_acc"],
            "s-",
            color="#16a34a",
            label=f"After T-Scaling (ECE={cal_after['ece']:.4f})",
        )
    ax.set_title("Reliability Diagram (Temperature Scaling)")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=600)
    plt.close(fig)
    return str(out_png)


def grouped_permutation_importance(
    model,
    x_val: np.ndarray,
    y_val: np.ndarray,
    feature_groups: Dict[str, Sequence[int]],
    seed: int = 42,
) -> Dict[str, float]:
    """Compute F1 drop when permuting each feature group (Season x Sensor)."""
    from sklearn.metrics import f1_score

    base_f1 = float(f1_score(y_val, model.predict(x_val), average="macro", zero_division=0))
    rng = np.random.default_rng(seed)
    drops: Dict[str, float] = {}
    for g_name, cols in feature_groups.items():
        x_perm = x_val.copy()
        perm_idx = rng.permutation(len(x_perm))
        for c in cols:
            if 0 <= c < x_perm.shape[1]:
                x_perm[:, c] = x_perm[perm_idx, c]
        f1_p = float(f1_score(y_val, model.predict(x_perm), average="macro", zero_division=0))
        drops[g_name] = round(max(0.0, base_f1 - f1_p), 4)
    return drops
