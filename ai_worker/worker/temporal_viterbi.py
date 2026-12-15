"""Ecological Viterbi post-processing over 33 temporal slices (2016_dry .. 2026_flood)."""

from __future__ import annotations

from typing import Optional

import numpy as np

from worker.gee_pipeline import apply_aoi_mask

IGNORE = 255


def default_ecological_transition_matrix(num_classes: int = 7) -> np.ndarray:
    """Build a 7x7 ecological transition probability matrix (1-based classes 1..7 -> indices 0..6).

    Classes:
      0: Rừng tràm (1) - semi-stable, cannot jump to deep water (4) or dike (6)
      1: Cỏ / Lúa ma (2) - seasonal transition allowed with water/grass/burn
      2: Đồng cỏ năng (3) - seasonal transition allowed with water/grass/burn
      3: Sen / Súng (4) - aquatic, transitions with water/grass
      4: Mặt nước (5) - transitions with aquatic/grass/burn, NOT directly to mature Melaleuca
      5: Đất trống / cháy (6) - can transition from grass/burn, slowly to pioneer grass
      6: Đê / Kênh (7) - very stable infrastructure
    """
    T = np.full((num_classes, num_classes), 0.01, dtype=np.float64)
    np.fill_diagonal(T, 0.80)

    # Melaleuca (0): strongly self-persistent; forbid instant jump to Water (4) or Dike (6)
    T[0, :] = [0.90, 0.04, 0.02, 0.002, 0.0001, 0.035, 0.0029]
    # Water (4) -> Melaleuca (0) is also near-impossible in a single season/year
    T[4, 0] = 0.0001
    T[4, 4] = 0.72
    T[4, 3] = 0.12  # Water <-> Lotus/Aquatic
    T[4, 2] = 0.08  # Water <-> Eleocharis
    T[4, 1] = 0.05  # Water <-> Grass

    # Dike/Canal (6): highly stable
    T[6, :] = [0.005, 0.01, 0.005, 0.001, 0.005, 0.014, 0.96]

    # Row-normalize
    T = np.maximum(T, 1e-6)
    T /= T.sum(axis=1, keepdims=True)
    return T


def ecological_viterbi_decode(
    prob_seq: np.ndarray,
    transition_matrix: Optional[np.ndarray] = None,
    aoi_mask: Optional[np.ndarray] = None,
    stay_bonus: float = 0.0,
) -> np.ndarray:
    """Decode a sequence of class probabilities using log-space Viterbi DP.

    Args:
        prob_seq: Array of shape (T, 7, H, W) or (T, 7, N) with probabilities for classes 1..7.
        transition_matrix: Optional (7, 7) transition probability matrix.
        aoi_mask: Optional boolean mask (H, W); outside pixels are forced to 255.
        stay_bonus: Optional extra log-probability for staying in the same class.

    Returns:
        Decoded integer label sequence of shape (T, H, W) or (T, N) with values in 1..7 (or 255 outside AOI).
    """
    probs = np.asarray(prob_seq, dtype=np.float64)
    is_spatial = probs.ndim == 4
    if is_spatial:
        T_len, C, H, W = probs.shape
        probs_flat = probs.reshape(T_len, C, H * W)
    elif probs.ndim == 3:
        T_len, C, N = probs.shape
        probs_flat = probs
    else:
        raise ValueError(f"Expected (T, C, H, W) or (T, C, N), got {probs.shape}")

    trans = transition_matrix if transition_matrix is not None else default_ecological_transition_matrix(C)
    log_trans = np.log(np.maximum(trans, 1e-8))
    if stay_bonus != 0.0:
        log_trans = log_trans.copy()
        log_trans[np.arange(C), np.arange(C)] += stay_bonus

    log_emit = np.log(np.clip(probs_flat, 1e-6, 1.0))  # (T, C, N)
    N_pts = probs_flat.shape[2]

    dp = log_emit[0].copy()  # (C, N)
    backptr = np.zeros((T_len, C, N_pts), dtype=np.int16)

    for t in range(1, T_len):
        # scores[prev_c, cur_c, n] = dp[prev_c, n] + log_trans[prev_c, cur_c]
        scores = dp[:, None, :] + log_trans[:, :, None]  # (C, C, N)
        best_prev = np.argmax(scores, axis=0)  # (C, N)
        best_val = np.take_along_axis(scores, best_prev[None, :, :], axis=0)[0]
        dp = best_val + log_emit[t]
        backptr[t] = best_prev

    decoded = np.zeros((T_len, N_pts), dtype=np.uint8)
    cur = np.argmax(dp, axis=0)  # (N,)
    decoded[T_len - 1] = (cur + 1).astype(np.uint8)
    for t in range(T_len - 1, 0, -1):
        cur = backptr[t, cur, np.arange(N_pts)]
        decoded[t - 1] = (cur + 1).astype(np.uint8)

    if is_spatial:
        out = decoded.reshape(T_len, H, W)
        if aoi_mask is not None:
            for t in range(T_len):
                out[t] = apply_aoi_mask(out[t], aoi_mask, ignore_value=IGNORE)
        return out
    return decoded
