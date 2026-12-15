"""Spatial block splitting (1x1 km), buffer masking (200-300m), 5-fold CV, and train-only normalization."""

import hashlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rasterio.transform import Affine

IGNORE_INDEX = 255
DEFAULT_BLOCK_SIZE_M = 1000.0
DEFAULT_BUFFER_M = 250.0


def compute_block_ids(
    height: int,
    width: int,
    transform: Affine,
    block_size_m: float = DEFAULT_BLOCK_SIZE_M,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (block_x, block_y, boundary_dist_m) arrays for a projected EPSG:32648 raster."""
    rows = np.arange(height, dtype=np.float64)[:, None] + 0.5
    cols = np.arange(width, dtype=np.float64)[None, :] + 0.5
    xs = transform.c + cols * transform.a + rows * transform.b
    ys = transform.f + cols * transform.d + rows * transform.e

    bx = np.floor(xs / block_size_m).astype(np.int64)
    by = np.floor(ys / block_size_m).astype(np.int64)

    rel_x = xs - bx * block_size_m
    rel_y = ys - by * block_size_m
    dist_x = np.minimum(rel_x, block_size_m - rel_x)
    dist_y = np.minimum(rel_y, block_size_m - rel_y)
    boundary_dist_m = np.minimum(dist_x, dist_y)
    return bx, by, boundary_dist_m


def _hash_block(bx: int, by: int, seed: int = 42) -> float:
    """Deterministic uniform [0, 1) hash for a 1x1 km block coordinate."""
    raw = f"{seed}:{bx}:{by}".encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    val = int.from_bytes(digest[:8], "big")
    return val / float(2**64)


def assign_spatial_blocks(
    bx_unique: Sequence[Tuple[int, int]],
    test_ratio: float = 0.35,
    n_folds: int = 5,
    seed: int = 42,
) -> Dict[Tuple[int, int], Tuple[str, int]]:
    """Deterministically assign each (bx, by) block to ('test', -1) or ('cv', fold_idx)."""
    if not 0.0 <= test_ratio < 1.0:
        raise ValueError("test_ratio must be in [0.0, 1.0)")
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")

    ordered = sorted(set(bx_unique), key=lambda b: (_hash_block(b[0], b[1], seed=seed), b[0], b[1]))
    n_total = len(ordered)
    n_test = int(round(n_total * test_ratio)) if test_ratio > 0 and n_total >= 3 else 0

    assignments: Dict[Tuple[int, int], Tuple[str, int]] = {}
    for idx, blk in enumerate(ordered):
        if idx < n_test:
            assignments[blk] = ("test", -1)
        else:
            cv_idx = idx - n_test
            assignments[blk] = ("cv", cv_idx % n_folds)
    return assignments


def assign_stratified_spatial_blocks(
    bx: np.ndarray,
    by: np.ndarray,
    mask: np.ndarray,
    outside_buffer: np.ndarray,
    test_ratio: float = 0.35,
    n_folds: int = 5,
    seed: int = 42,
) -> Dict[Tuple[int, int], Tuple[str, int]]:
    """StratifiedGroupKFold-style spatial block allocator ensuring all 5 folds cover present classes."""
    if not 0.0 <= test_ratio < 1.0:
        raise ValueError("test_ratio must be in [0.0, 1.0)")
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")

    labeled = (mask >= 1) & (mask <= 7) & outside_buffer
    if not np.any(labeled):
        labeled = (mask >= 1) & (mask <= 7)
    unique_pairs = (
        sorted({(int(x), int(y)) for x, y in zip(bx[labeled], by[labeled])})
        if np.any(labeled)
        else sorted({(int(x), int(y)) for x, y in zip(bx.ravel(), by.ravel())})
    )
    ordered = sorted(unique_pairs, key=lambda b: (_hash_block(b[0], b[1], seed=seed), b[0], b[1]))
    n_total = len(ordered)
    if n_total == 0:
        return {}

    block_counts: Dict[Tuple[int, int], Dict[int, int]] = {}
    for ux, uy in ordered:
        sel = labeled & (bx == ux) & (by == uy)
        m_vals = mask[sel]
        block_counts[(ux, uy)] = {c: int((m_vals == c).sum()) for c in range(1, 8)}

    n_test = int(round(n_total * test_ratio)) if test_ratio > 0 and n_total >= 3 else 0
    # Keep test blocks deterministic, while ensuring CV keeps enough blocks for rare classes
    test_blocks = set(ordered[:n_test])
    cv_blocks = [b for b in ordered if b not in test_blocks]

    # If a class has blocks only in test_blocks and none in cv_blocks, swap one block back to CV
    for cid in range(1, 8):
        cv_has = any(block_counts[b][cid] > 0 for b in cv_blocks)
        if not cv_has:
            donor = next((b for b in ordered[:n_test] if block_counts[b][cid] > 0), None)
            if donor is not None and len(cv_blocks) > 0:
                test_blocks.remove(donor)
                cv_blocks.append(donor)

    assignments: Dict[Tuple[int, int], Tuple[str, int]] = {b: ("test", -1) for b in test_blocks}

    # Greedy StratifiedGroupKFold allocation on cv_blocks: rarest classes first
    fold_class_px = [{c: 0 for c in range(1, 8)} for _ in range(n_folds)]
    fold_total_px = [0 for _ in range(n_folds)]
    unassigned = list(cv_blocks)

    class_block_freq = {
        cid: sum(1 for b in cv_blocks if block_counts[b][cid] > 0)
        for cid in range(1, 8)
    }
    rare_order = sorted(range(1, 8), key=lambda c: (class_block_freq[c], c))

    for cid in rare_order:
        # Sort candidate blocks by descending count of this class so biggest blocks distribute first
        cands = [b for b in unassigned if block_counts[b][cid] > 0]
        cands.sort(key=lambda b: (-block_counts[b][cid], _hash_block(b[0], b[1], seed=seed)))
        for b in cands:
            best_f = min(
                range(n_folds),
                key=lambda f: (fold_class_px[f][cid], fold_total_px[f], f),
            )
            assignments[b] = ("cv", best_f)
            for k_c in range(1, 8):
                fold_class_px[best_f][k_c] += block_counts[b][k_c]
                fold_total_px[best_f] += block_counts[b][k_c]
            unassigned.remove(b)

    for b in unassigned:
        best_f = min(range(n_folds), key=lambda f: (fold_total_px[f], f))
        assignments[b] = ("cv", best_f)
        for k_c in range(1, 8):
            fold_class_px[best_f][k_c] += block_counts[b][k_c]
            fold_total_px[best_f] += block_counts[b][k_c]

    return assignments


def build_split_masks(
    mask: np.ndarray,
    transform: Affine,
    fold: int = 0,
    n_folds: int = 5,
    test_ratio: float = 0.35,
    block_size_m: float = DEFAULT_BLOCK_SIZE_M,
    buffer_m: float = DEFAULT_BUFFER_M,
    seed: int = 42,
    ignore_index: int = IGNORE_INDEX,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    """Create disjoint (train_mask, val_mask, test_mask) with 200-300m buffer zones set to 255."""
    if not (0 <= fold < n_folds):
        raise ValueError(f"fold must be in [0, {n_folds - 1}], got {fold}")

    h, w = mask.shape
    bx, by, boundary_dist_m = compute_block_ids(h, w, transform, block_size_m=block_size_m)

    labeled = (mask >= 1) & (mask <= 7)
    in_buffer = np.zeros((h, w), dtype=bool)
    if buffer_m > 0:
        near_edge = boundary_dist_m < float(buffer_m)
        if np.any(near_edge):
            in_buffer = near_edge

    assignments = assign_stratified_spatial_blocks(
        bx=bx,
        by=by,
        mask=mask,
        outside_buffer=(~in_buffer),
        test_ratio=test_ratio,
        n_folds=n_folds,
        seed=seed,
    )

    split_code = np.full((h, w), -1, dtype=np.int8)  # 0=train, 1=val, 2=test
    for (ux, uy), (kind, f_idx) in assignments.items():
        sel = (bx == ux) & (by == uy)
        if kind == "test":
            split_code[sel] = 2
        elif f_idx == fold:
            split_code[sel] = 1
        else:
            split_code[sel] = 0

    train_mask = np.full((h, w), ignore_index, dtype=np.uint8)
    val_mask = np.full((h, w), ignore_index, dtype=np.uint8)
    test_mask = np.full((h, w), ignore_index, dtype=np.uint8)

    keep_train = labeled & (split_code == 0) & (~in_buffer)
    keep_val = labeled & (split_code == 1) & (~in_buffer)
    keep_test = labeled & (split_code == 2) & (~in_buffer)

    train_mask[keep_train] = mask[keep_train]
    val_mask[keep_val] = mask[keep_val]
    test_mask[keep_test] = mask[keep_test]

    meta = {
        "block_size_m": float(block_size_m),
        "buffer_m": float(buffer_m),
        "n_folds": int(n_folds),
        "fold": int(fold),
        "test_ratio": float(test_ratio),
        "seed": int(seed),
        "n_blocks_total": len(assignments),
        "n_blocks_test": sum(1 for k, _ in assignments.values() if k == "test"),
        "n_blocks_val": sum(1 for k, f in assignments.values() if k == "cv" and f == fold),
        "n_blocks_train": sum(1 for k, f in assignments.values() if k == "cv" and f != fold),
        "train_pixels": int(keep_train.sum()),
        "val_pixels": int(keep_val.sum()),
        "test_pixels": int(keep_test.sum()),
        "buffered_pixels_ignored": int((labeled & in_buffer).sum()),
    }
    return train_mask, val_mask, test_mask, meta


def compute_channel_stats(
    images: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    ignore_index: int = IGNORE_INDEX,
    eps: float = 1e-6,
) -> Tuple[List[float], List[float]]:
    """Compute per-channel (mean, std) strictly on valid labeled training pixels (1..7)."""
    if not images or len(images) != len(masks):
        raise ValueError("images and masks must be non-empty and equal length")

    n_channels = images[0].shape[0]
    total_count = 0
    sum_c = np.zeros(n_channels, dtype=np.float64)
    sum_sq_c = np.zeros(n_channels, dtype=np.float64)

    for img, msk in zip(images, masks):
        valid = (msk != ignore_index) & (msk >= 1) & (msk <= 7) & np.isfinite(img).all(axis=0)
        if not np.any(valid):
            continue
        vals = img[:, valid].astype(np.float64)
        total_count += vals.shape[1]
        sum_c += vals.sum(axis=1)
        sum_sq_c += (vals ** 2).sum(axis=1)

    if total_count == 0:
        return [0.0] * n_channels, [1.0] * n_channels

    mean = sum_c / float(total_count)
    var = np.maximum(0.0, (sum_sq_c / float(total_count)) - (mean ** 2))
    std = np.maximum(np.sqrt(var), eps)
    return [round(float(m), 6) for m in mean], [round(float(s), 6) for s in std]


def apply_channel_standardization(
    image: np.ndarray,
    mean: Optional[Sequence[float]],
    std: Optional[Sequence[float]],
) -> np.ndarray:
    """Standardize a (C, H, W) tensor using train-computed channel mean and std."""
    if mean is None or std is None:
        return image
    m = np.asarray(mean, dtype=np.float32).reshape(-1, 1, 1)
    s = np.maximum(np.asarray(std, dtype=np.float32).reshape(-1, 1, 1), np.float32(1e-6))
    return ((image.astype(np.float32, copy=False) - m) / s).astype(np.float32, copy=False)


def export_spatial_split_map(
    mask: np.ndarray,
    transform: Affine,
    out_png_path: str,
    fold: int = 0,
    n_folds: int = 5,
    test_ratio: float = 0.35,
    block_size_m: float = DEFAULT_BLOCK_SIZE_M,
    buffer_m: float = DEFAULT_BUFFER_M,
    seed: int = 42,
) -> Dict[str, object]:
    """Render a PNG map of 1x1 km spatial blocks (train/val/test + 200-300m buffer) for human review."""
    from pathlib import Path
    from PIL import Image

    h, w = mask.shape
    bx, by, boundary_dist_m = compute_block_ids(h, w, transform, block_size_m=block_size_m)
    labeled = (mask >= 1) & (mask <= 7)
    unique_pairs = (
        sorted({(int(x), int(y)) for x, y in zip(bx[labeled], by[labeled])})
        if np.any(labeled)
        else sorted({(int(x), int(y)) for x, y in zip(bx.ravel(), by.ravel())})
    )
    assignments = assign_spatial_blocks(unique_pairs, test_ratio=test_ratio, n_folds=n_folds, seed=seed)

    # RGB: train=green (46,125,50), val=blue (25,118,210), test=red (211,47,47), buffer=amber (255,193,7)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    for (ux, uy), (kind, f_idx) in assignments.items():
        sel = (bx == ux) & (by == uy)
        if kind == "test":
            canvas[sel] = [211, 47, 47]
        elif f_idx == fold:
            canvas[sel] = [25, 118, 210]
        else:
            canvas[sel] = [46, 125, 50]

    if buffer_m > 0:
        in_buffer = boundary_dist_m < float(buffer_m)
        canvas[in_buffer] = [255, 193, 7]

    canvas[~labeled] = (canvas[~labeled].astype(np.float32) * 0.55).astype(np.uint8)

    out_p = Path(out_png_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas, mode="RGB").save(out_p, format="PNG")
    return {
        "png_path": str(out_p),
        "n_blocks_total": len(assignments),
        "n_blocks_test": sum(1 for k, _ in assignments.values() if k == "test"),
        "n_blocks_val": sum(1 for k, f in assignments.values() if k == "cv" and f == fold),
        "n_blocks_train": sum(1 for k, f in assignments.values() if k == "cv" and f != fold),
    }
