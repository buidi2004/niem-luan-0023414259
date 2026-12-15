"""11-year (2016-2026 x 3 seasons = 33 slices) Curriculum + 3-Branch Ensemble + Ecological Viterbi training.

Uses 42-channel annual 3-season stacked normalized features (dry + transition + flood = 14 x 3)
per year on disk-backed .npy memmaps, class-balanced Teacher + Change-Gated Bi-Directional
Auto-Labeling (1:1 balanced across 7 classes, Gold Test locked as 255), 6-round Curriculum,
3-branch Ensemble (LightGBM + Spatial-Context RF + ResNet34-UNet EMA), and Ecological Viterbi
decoding across all 33 (year, season) slices.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import lightgbm as lgb
import numpy as np
import rasterio
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
from rasterio.features import rasterize
from scipy.ndimage import uniform_filter
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
AI_WORKER_DIR = ROOT / "ai_worker"
for _p in (str(AI_WORKER_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from labeling.losses import symmetric_ce_dice  # noqa: E402
from labeling.temporal_autolabel import (  # noqa: E402
    IGNORE,
    propagate_bidirectional_11yr,
    temporal_confidence_weight,
)
from training.eval import (  # noqa: E402
    fit_temperature_scaling,
    olofsson_from_predictions,
)
from training.thesis_stats import compute_calibration_metrics, mcnemar_test  # noqa: E402
from training.train_unet import build_split_masks  # noqa: E402
from worker.gee_pipeline import apply_aoi_mask, rasterize_aoi_mask  # noqa: E402
from worker.pull_real_gee import compute_robust_zscore_and_relative_channels  # noqa: E402
from worker.temporal_viterbi import ecological_viterbi_decode  # noqa: E402

YEARS_11 = tuple(range(2016, 2027))
SEASONS_3 = ("dry", "transition", "flood")
VALID_CLASSES = [1, 2, 3, 4, 5, 6, 7]


class FocalTverskyLoss(nn.Module):
    """Focal Tversky Loss (alpha=0.3, beta=0.7, gamma=1.33) with IGNORE=255 and pixel conf_map."""

    def __init__(self, alpha: float = 0.3, beta: float = 0.7, gamma: float = 1.33, ignore_index: int = IGNORE):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, conf_map: Optional[torch.Tensor] = None) -> torch.Tensor:
        valid = targets != self.ignore_index
        if not torch.any(valid):
            return logits.sum() * 0.0
        probs = torch.softmax(logits, dim=1)
        t_safe = torch.where(valid, targets, torch.zeros_like(targets))
        one_hot = F.one_hot(t_safe.long(), num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
        w = valid.unsqueeze(1).float()
        if conf_map is not None:
            w = w * conf_map.unsqueeze(1).float()
        p = probs * w
        g = one_hot * w
        tp = torch.sum(p[:, 1:] * g[:, 1:], dim=(0, 2, 3))
        fp = torch.sum(p[:, 1:] * (1.0 - g[:, 1:]), dim=(0, 2, 3))
        fn = torch.sum((1.0 - p[:, 1:]) * g[:, 1:], dim=(0, 2, 3))
        present = torch.sum(g[:, 1:], dim=(0, 2, 3)) > 0
        if not torch.any(present):
            return logits.sum() * 0.0
        tversky = (tp[present] + 1e-5) / (tp[present] + self.alpha * fp[present] + self.beta * fn[present] + 1e-5)
        ft = torch.pow(1.0 - tversky, self.gamma)
        return ft.mean()


class DeepSegNet(nn.Module):
    """1x1 Conv + GroupNorm (43ch -> 16ch) + ResNet18-UNet for 42-ch normalized features + valid_mask."""

    def __init__(self, in_channels: int = 42, classes: int = 8, dropout_p: float = 0.0):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels + 1, 16, kernel_size=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
        )
        self.net = smp.Unet(
            encoder_name="resnet18",
            encoder_weights=None,
            in_channels=16,
            classes=classes,
        )
        self.arch_name = "Conv1x1_GN_Unet(resnet18)"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_clean = torch.nan_to_num(x, nan=0.0, posinf=5.0, neginf=-5.0).clamp(-5.0, 5.0)
        valid_mask = (x_clean.abs().sum(dim=1, keepdim=True) > 1e-6).float()
        x_in = torch.cat([x_clean, valid_mask], dim=1)
        return self.net(self.stem(x_in))


def _write_progress(out_dir: Path, payload: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "training_progress.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _extract_multiscale_context(feat: np.ndarray) -> np.ndarray:
    """Compute multi-scale 3x3, 7x7, 15x15 local mean context on key seasonal NDVI/MNDWI/VV/VH channels."""
    # feat has 42 channels = 3 seasons x 14 channels (5=NDVI, 7=MNDWI, 9=VV, 10=VH per season)
    key_idx = []
    for s_off in (0, 14, 28):
        for ch in (5, 7, 9, 10):
            if s_off + ch < feat.shape[0]:
                key_idx.append(s_off + ch)
    ctx_list = [feat]
    for k in (3, 7, 15):
        for idx in key_idx:
            ctx_list.append(uniform_filter(feat[idx], size=k, mode="nearest")[None, ...])
    return np.concatenate(ctx_list, axis=0).astype(np.float32)


def _sample_class_balanced_pixels(
    feat_ctx: np.ndarray,
    mask: np.ndarray,
    conf: np.ndarray,
    max_per_class: int = 1200,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs, ys, ws = [], [], []
    flat_f = feat_ctx.reshape(feat_ctx.shape[0], -1).T
    flat_m = mask.reshape(-1)
    flat_c = conf.reshape(-1)
    for cid in VALID_CLASSES:
        idx = np.flatnonzero((flat_m == cid) & (flat_c > 0.0))
        if idx.size == 0:
            continue
        if idx.size > max_per_class:
            idx = rng.choice(idx, size=max_per_class, replace=False)
        xs.append(flat_f[idx])
        ys.append(np.full(idx.size, cid, dtype=np.int64))
        ws.append(flat_c[idx].astype(np.float32))
    if not xs:
        return np.zeros((0, feat_ctx.shape[0]), dtype=np.float32), np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float32)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), np.concatenate(ws, axis=0)


def _train_unet_curriculum_round(
    memmap_paths: List[Tuple[Path, Path, Path]],
    val_img_path: Path,
    val_mask: np.ndarray,
    model: DeepSegNet,
    ema_model: DeepSegNet,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: torch.amp.GradScaler,
    ft_loss: FocalTverskyLoss,
    epochs_this_round: int,
    patches_per_epoch: int,
    ckpt_dir: Path,
    round_idx: int,
    device: str,
    ema_alpha: float = 0.995,
    grad_accum: int = 4,
    batch_size: int = 8,
) -> Tuple[float, Dict[str, float]]:
    rng = np.random.default_rng(100 + round_idx)
    use_cuda = device.startswith("cuda")

    slice_centers: List[Tuple[Any, Any, Any, List[np.ndarray]]] = []
    for img_p, msk_p, cnf_p in memmap_paths:
        img_mm = np.load(img_p, mmap_mode="r")
        msk_mm = np.load(msk_p, mmap_mode="r")
        cnf_mm = np.load(cnf_p, mmap_mode="r")
        centers = [np.argwhere(msk_mm == cid) for cid in VALID_CLASSES]
        if any(len(c) > 0 for c in centers):
            slice_centers.append((img_mm, msk_mm, cnf_mm, centers))

    if not slice_centers:
        return 0.0, {}

    val_img = np.load(val_img_path, mmap_mode="r")
    _, H, W = val_img.shape
    patch_sz = 256

    for ep in range(1, epochs_this_round + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        steps = max(4, patches_per_epoch // batch_size)
        for step in range(1, steps + 1):
            bx, by, bw = [], [], []
            for _ in range(batch_size):
                img_mm, msk_mm, cnf_mm, centers = slice_centers[int(rng.integers(0, len(slice_centers)))]
                non_empty = [c for c in centers if len(c) > 0]
                cls_pts = non_empty[int(rng.integers(0, len(non_empty)))]
                cy, cx = cls_pts[int(rng.integers(0, len(cls_pts)))]
                y0 = int(np.clip(cy - patch_sz // 2 + rng.integers(-48, 49), 0, max(0, H - patch_sz)))
                x0 = int(np.clip(cx - patch_sz // 2 + rng.integers(-48, 49), 0, max(0, W - patch_sz)))
                px = np.array(img_mm[:, y0 : y0 + patch_sz, x0 : x0 + patch_sz], dtype=np.float32)
                py = np.array(msk_mm[y0 : y0 + patch_sz, x0 : x0 + patch_sz], dtype=np.int64)
                pw = np.array(cnf_mm[y0 : y0 + patch_sz, x0 : x0 + patch_sz], dtype=np.float32)

                if rng.random() < 0.5:
                    px = px[:, :, ::-1].copy()
                    py = py[:, ::-1].copy()
                    pw = pw[:, ::-1].copy()
                if rng.random() < 0.5:
                    px = px[:, ::-1, :].copy()
                    py = py[::-1, :].copy()
                    pw = pw[::-1, :].copy()
                bx.append(px)
                by.append(py)
                bw.append(pw)

            x_t = torch.from_numpy(np.stack(bx, axis=0)).to(device)
            y_t = torch.from_numpy(np.stack(by, axis=0)).to(device)
            w_t = torch.from_numpy(np.stack(bw, axis=0)).to(device)

            if x_t.shape[0] >= 2 and rng.random() < 0.35:
                perm = torch.randperm(x_t.shape[0], device=device)
                ch = int(rng.integers(48, 128))
                cw = int(rng.integers(48, 128))
                ry = int(rng.integers(0, patch_sz - ch))
                rx = int(rng.integers(0, patch_sz - cw))
                x_t[:, :, ry : ry + ch, rx : rx + cw] = x_t[perm, :, ry : ry + ch, rx : rx + cw]
                y_t[:, ry : ry + ch, rx : rx + cw] = y_t[perm, ry : ry + ch, rx : rx + cw]
                w_t[:, ry : ry + ch, rx : rx + cw] = w_t[perm, ry : ry + ch, rx : rx + cw]

            with torch.amp.autocast("cuda", enabled=use_cuda):
                logits = model(x_t)
                loss_ft = ft_loss(logits, y_t, conf_map=w_t)
                loss_sce = symmetric_ce_dice(logits, y_t, conf_map=w_t, ignore_index=IGNORE)
                loss = (0.6 * loss_ft + 0.4 * loss_sce) / grad_accum

            scaler.scale(loss).backward()
            if step % grad_accum == 0 or step == steps:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                        p_ema.data.mul_(ema_alpha).add_(p_cur.data, alpha=1.0 - ema_alpha)
        scheduler.step()

        if ep % 5 == 0 or ep == epochs_this_round:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"round": round_idx, "epoch": ep, "model": model.state_dict(), "ema_model": ema_model.state_dict()},
                ckpt_dir / f"resume_round{round_idx}_ep{ep}.pt",
            )

    ema_model.eval()
    probs_full = np.zeros((8, H, W), dtype=np.float32)
    counts = np.zeros((H, W), dtype=np.float32)
    with torch.no_grad():
        for y0 in range(0, H, 192):
            y1 = min(H, y0 + patch_sz)
            ys = max(0, y1 - patch_sz)
            for x0 in range(0, W, 192):
                x1 = min(W, x0 + patch_sz)
                xs = max(0, x1 - patch_sz)
                patch = np.array(val_img[:, ys : ys + patch_sz, xs : xs + patch_sz], dtype=np.float32)
                xt = torch.from_numpy(patch[None, ...]).to(device)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    lg = ema_model(xt)
                pr = torch.softmax(lg, dim=1)[0].detach().cpu().numpy()
                probs_full[:, ys : ys + patch_sz, xs : xs + patch_sz] += pr
                counts[ys : ys + patch_sz, xs : xs + patch_sz] += 1.0
    probs_full /= np.maximum(counts[None, ...], 1.0)
    va_valid = (val_mask >= 1) & (val_mask <= 7)
    y_true = val_mask[va_valid]
    y_pred = np.argmax(probs_full[1:8, va_valid], axis=0) + 1
    val_f1 = float(f1_score(y_true, y_pred, labels=VALID_CLASSES, average="macro", zero_division=0))
    per_cls = {str(c): round(float(f1_score(y_true == c, y_pred == c, zero_division=0)), 4) for c in VALID_CLASSES}
    return val_f1, per_cls


def _predict_unet_logits(ema_model: DeepSegNet, img_arr: np.ndarray, device: str) -> np.ndarray:
    use_cuda = device.startswith("cuda")
    _, H, W = img_arr.shape
    patch_sz = 256
    logits_sum = np.zeros((8, H, W), dtype=np.float32)
    counts = np.zeros((H, W), dtype=np.float32)
    ema_model.eval()
    with torch.no_grad():
        for y0 in range(0, H, 192):
            y1 = min(H, y0 + patch_sz)
            ys = max(0, y1 - patch_sz)
            for x0 in range(0, W, 192):
                x1 = min(W, x0 + patch_sz)
                xs = max(0, x1 - patch_sz)
                patch = img_arr[:, ys : ys + patch_sz, xs : xs + patch_sz]
                xt = torch.from_numpy(np.ascontiguousarray(patch[None, ...])).to(device)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    lg = ema_model(xt)
                logits_sum[:, ys : ys + patch_sz, xs : xs + patch_sz] += lg[0].detach().cpu().numpy()
                counts[ys : ys + patch_sz, xs : xs + patch_sz] += 1.0
    return logits_sum / np.maximum(counts[None, ...], 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="11-Year Curriculum + 3-Branch Ensemble + Ecological Viterbi")
    parser.add_argument("--total-unet-epochs", type=int, default=36)
    parser.add_argument("--patches-per-epoch", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--fast-smoke", action="store_true")
    parser.add_argument("--rebuild-cache", action="store_true", help="Force rebuild 42ch memmaps and weak masks")
    parser.add_argument("--resume-final", action="store_true", help="Resume from saved memmaps & round6 checkpoint")
    args = parser.parse_args()

    t_start = time.monotonic()
    data_dir = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
    base_root = data_dir.parent
    out_dir = data_dir / "outputs" / "long_11yr"
    mem_dir = out_dir / "memmap_cache"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    mem_dir.mkdir(parents=True, exist_ok=True)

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

    train_human, val_human, gold_human, _ = build_split_masks(
        human_mask, transform=transform, fold=0, n_folds=5, block_size_m=1000.0, buffer_m=250.0
    )
    is_test_block = (gold_human >= 1) & (gold_human <= 7)
    is_train_region = inside_aoi & (~is_test_block) & (val_human == IGNORE)

    progress: Dict[str, Any] = {
        "status": "PREPARING_11YR_STACKS",
        "total_years": len(YEARS_11),
        "total_slices": len(YEARS_11) * len(SEASONS_3),
        "rounds": [],
    }
    _write_progress(out_dir, progress)

    # 1. Build 42-channel (3-season stacked) normalized .npy memmaps per year (reuse if already cached)
    yr_img_paths: Dict[int, Path] = {}
    slice_raw_for_autolabel: Dict[Tuple[int, str], dict] = {}
    need_mem = args.rebuild_cache or any(not (mem_dir / f"yr_{yr}_42ch.npy").is_file() for yr in YEARS_11)
    for yr in YEARS_11:
        out_npy = mem_dir / f"yr_{yr}_42ch.npy"
        if not need_mem and out_npy.is_file():
            yr_img_paths[yr] = out_npy
            continue
        y_files = manifest["by_year"][str(yr)]["files"]
        s2_yr, s1_yr = {}, {}
        for s in SEASONS_3:
            p2 = Path(y_files[f"s2_{s}"]["path"])
            p1 = Path(y_files[f"s1_{s}"]["path"])
            p2 = p2 if p2.is_absolute() else (base_root / p2)
            p1 = p1 if p1.is_absolute() else (base_root / p1)
            with rasterio.open(p2) as src2, rasterio.open(p1) as src1:
                s2_yr[s] = src2.read().astype(np.float32)
                s1_yr[s] = src1.read().astype(np.float32)
            if yr in (2024, 2025, 2026) or s == "dry":
                slice_raw_for_autolabel[(yr, s)] = {"s2": s2_yr[s], "s1": s1_yr[s]}
        norm_yr, _ = compute_robust_zscore_and_relative_channels(s2_yr, s1_yr, train_mask=is_train_region)
        stacked_42 = np.concatenate([norm_yr[s] for s in SEASONS_3], axis=0).astype(np.float32)
        stacked_42 = np.clip(np.nan_to_num(stacked_42, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)
        np.save(out_npy, stacked_42)
        yr_img_paths[yr] = out_npy
        del s2_yr, s1_yr, norm_yr, stacked_42
        gc.collect()

    # 2. Fit initial Multi-Season Teacher RF strictly on 2025 train_human -> class-balanced anchor mask
    img_2025 = np.load(yr_img_paths[2025])
    ctx_2025 = _extract_multiscale_context(img_2025)
    tr_valid = (train_human >= 1) & (train_human <= 7)
    init_rf = RandomForestClassifier(
        n_estimators=250,
        max_depth=18,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    init_rf.fit(ctx_2025[:, tr_valid].T, train_human[tr_valid])

    # Generate class-balanced dense weak anchor mask (prob >= 0.80, fallback >= 0.55 for rare classes, up to 12k px/class)
    anchor_mask = np.full((H, W), IGNORE, dtype=np.uint8)
    anchor_conf = np.zeros((H, W), dtype=np.float32)
    flat_ctx_2025 = ctx_2025.reshape(ctx_2025.shape[0], -1).T
    elig_flat = is_train_region.reshape(-1)
    p_init = np.zeros((H * W, 7), dtype=np.float32)
    p_init[elig_flat] = init_rf.predict_proba(flat_ctx_2025[elig_flat])
    best_c_init = (np.argmax(p_init, axis=1) + 1).astype(np.uint8)
    best_p_init = np.max(p_init, axis=1)
    rng_init = np.random.default_rng(2025)
    for cid in VALID_CLASSES:
        cand = np.flatnonzero(elig_flat & (best_c_init == cid) & (best_p_init >= 0.80))
        if cand.size < 4000:
            cand = np.flatnonzero(elig_flat & (best_c_init == cid) & (best_p_init >= 0.55))
        if cand.size < 1500:
            cand = np.flatnonzero(elig_flat & (best_c_init == cid) & (best_p_init >= 0.35))
        if cand.size > 12000:
            cand = rng_init.choice(cand, size=12000, replace=False)
        anchor_mask.reshape(-1)[cand] = np.uint8(cid)
        anchor_conf.reshape(-1)[cand] = np.clip(best_p_init[cand] * 0.7, 0.35, 0.70)
    # Human GPS labels always keep weight 1.0
    anchor_mask[tr_valid] = train_human[tr_valid]
    anchor_conf[tr_valid] = 1.0

    yr_msk_paths: Dict[int, Path] = {}
    yr_cnf_paths: Dict[int, Path] = {}
    need_lbl = args.rebuild_cache or any(not (mem_dir / f"msk_{yr}.npy").is_file() for yr in YEARS_11)
    if not need_lbl:
        for yr in YEARS_11:
            yr_msk_paths[yr] = mem_dir / f"msk_{yr}.npy"
            yr_cnf_paths[yr] = mem_dir / f"cnf_{yr}.npy"
    else:
        # 3. Bi-directional change-gated propagation across 2016..2026 (Gold Test locked as 255)
        autolabels = propagate_bidirectional_11yr(
            slices=slice_raw_for_autolabel,
            anchor_mask_2025=anchor_mask,
            anchor_conf_2025=anchor_conf,
            is_test_block=is_test_block,
            inside_aoi=inside_aoi,
            anchor_year=2025,
        )
        slice_raw_for_autolabel.clear()
        gc.collect()

        for yr in YEARS_11:
            msk_y, cnf_y = autolabels[(yr, "dry")]
            if yr == 2025:
                msk_y = anchor_mask.copy()
                cnf_y = anchor_conf.copy()
            else:
                wat_idx = np.flatnonzero((msk_y == 5).reshape(-1))
                if wat_idx.size > 12000:
                    drop_idx = rng_init.choice(wat_idx, size=wat_idx.size - 12000, replace=False)
                    msk_y.reshape(-1)[drop_idx] = IGNORE
                    cnf_y.reshape(-1)[drop_idx] = 0.0
            mp = mem_dir / f"msk_{yr}.npy"
            cp = mem_dir / f"cnf_{yr}.npy"
            np.save(mp, msk_y)
            np.save(cp, cnf_y)
            yr_msk_paths[yr] = mp
            yr_cnf_paths[yr] = cp
        del autolabels
        gc.collect()

    # 4. Fixed Human Val & Gold Test context features on 2025 42-ch stack
    va_valid = (val_human >= 1) & (val_human <= 7)
    X_val_ctx = ctx_2025[:, va_valid].T
    y_val_true = val_human[va_valid].astype(np.int64)
    te_valid = (gold_human >= 1) & (gold_human <= 7)
    X_gold_ctx = ctx_2025[:, te_valid].T
    y_gold_true = gold_human[te_valid].astype(np.int64)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    model = DeepSegNet(in_channels=42, classes=8, dropout_p=0.0).to(device)
    ema_model = DeepSegNet(in_channels=42, classes=8, dropout_p=0.0).to(device)
    ema_model.load_state_dict(model.state_dict())
    head_params = list(model.stem.parameters()) + list(model.net.decoder.parameters()) + list(model.net.segmentation_head.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": model.net.encoder.parameters(), "lr": 2e-4},
            {"params": head_params, "lr": 8e-4},
        ],
        weight_decay=1e-4,
    )
    total_ep = 18 if args.fast_smoke else args.total_unet_epochs
    patches_ep = 96 if args.fast_smoke else args.patches_per_epoch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[2e-4, 8e-4],
        total_steps=max(1, total_ep),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
    ft_loss = FocalTverskyLoss(alpha=0.3, beta=0.7, gamma=1.33, ignore_index=IGNORE)

    curriculum_rounds = [
        ("Round 1 (2024-2026)", [2024, 2025, 2026], max(3, total_ep // 6)),
        ("Round 2 (+2022-2023)", [2022, 2023, 2024, 2025, 2026], max(3, total_ep // 6)),
        ("Round 3 (+2019-2021)", list(range(2019, 2027)), max(3, total_ep // 6)),
        ("Round 4 (+2016-2018)", list(YEARS_11), max(3, total_ep // 6)),
        ("Round 5 (Noisy Student I)", list(YEARS_11), max(3, total_ep // 6)),
        ("Round 6 (Noisy Student II)", list(YEARS_11), max(3, total_ep - 5 * max(3, total_ep // 6))),
    ]

    prev_gate_f1 = 0.0
    best_lgbm: Optional[lgb.LGBMClassifier] = None
    best_rf: Optional[RandomForestClassifier] = None
    best_ema_state = {k: v.cpu().clone() for k, v in ema_model.state_dict().items()}
    best_weights = (0.4, 0.4, 0.2)
    best_temps = {"lgbm": 1.0, "rf": 1.0, "unet": 1.0}
    pseudo_scale = 1.0

    if args.resume_final and (ckpt_dir / "resume_round6_ep15.pt").is_file():
        ckpt6 = torch.load(ckpt_dir / "resume_round6_ep15.pt", map_location="cpu", weights_only=False)
        best_ema_state = ckpt6["ema_model"]
        ema_model.load_state_dict({k: v.to(device) for k, v in best_ema_state.items()})
        progress_p = out_dir / "training_progress.json"
        if progress_p.is_file():
            progress["rounds"] = json.loads(progress_p.read_text(encoding="utf-8")).get("rounds", [])
        # Fit final LightGBM & RF with strong human anchor weight (1.0) vs light temporal pseudo (0.25)
        X_hum = ctx_2025[:, tr_valid].T
        y_hum = train_human[tr_valid].astype(np.int64) - 1
        w_hum = np.ones(len(y_hum), dtype=np.float32)
        xs_all, ys_all, ws_all = [X_hum], [y_hum], [w_hum]
        for yr in YEARS_11:
            img_y = np.load(yr_img_paths[yr])
            msk_y = np.load(yr_msk_paths[yr])
            cnf_y = np.load(yr_cnf_paths[yr]) * 0.25
            ctx_y = _extract_multiscale_context(img_y)
            x_s, y_s, w_s = _sample_class_balanced_pixels(ctx_y, msk_y, cnf_y, max_per_class=250, seed=42 + yr)
            if len(y_s) > 0:
                xs_all.append(x_s)
                ys_all.append(y_s - 1)
                ws_all.append(w_s)
            del img_y, ctx_y
        X_tr = np.concatenate(xs_all, axis=0)
        y_tr = np.concatenate(ys_all, axis=0)
        w_tr = np.concatenate(ws_all, axis=0)
        best_lgbm = lgb.LGBMClassifier(
            n_estimators=3000, learning_rate=0.02, num_leaves=63,
            colsample_bytree=0.8, subsample=0.8, random_state=42, n_jobs=-1, verbose=-1,
        )
        best_lgbm.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_val_ctx, y_val_true - 1)], callbacks=[lgb.early_stopping(150, verbose=False)])
        best_rf = RandomForestClassifier(
            n_estimators=300, max_depth=20, class_weight="balanced_subsample", random_state=42, n_jobs=-1,
        )
        best_rf.fit(X_tr, y_tr + 1, sample_weight=w_tr)
        lgbm_vp = best_lgbm.predict_proba(X_val_ctx)
        rf_vp = best_rf.predict_proba(X_val_ctx)
        u_vl = _predict_unet_logits(ema_model, img_2025, device=device)[1:8, va_valid].T
        t_u = float(fit_temperature_scaling(u_vl, y_val_true - 1)["temperature"])
        t_l = float(fit_temperature_scaling(np.log(np.clip(lgbm_vp, 1e-6, 1.0)), y_val_true - 1)["temperature"])
        t_r = float(fit_temperature_scaling(np.log(np.clip(rf_vp, 1e-6, 1.0)), y_val_true - 1)["temperature"])
        best_temps = {"lgbm": t_l, "rf": t_r, "unet": t_u}
        def _sm(lg, t):
            s = lg / max(0.05, t); s = s - np.max(s, axis=1, keepdims=True)
            e = np.exp(np.clip(s, -50.0, 50.0)); return e / np.maximum(np.sum(e, axis=1, keepdims=True), 1e-8)
        pu, pl, pr = _sm(u_vl, t_u), _sm(np.log(np.clip(lgbm_vp, 1e-6, 1.0)), t_l), _sm(np.log(np.clip(rf_vp, 1e-6, 1.0)), t_r)
        best_f1 = -1.0
        for wl in np.linspace(0.0, 1.0, 11):
            for wr in np.linspace(0.0, 1.0 - wl, max(1, int(round((1.0 - wl) * 10)) + 1)):
                wu = max(0.0, 1.0 - wl - wr)
                f1c = float(f1_score(y_val_true, np.argmax(wl * pl + wr * pr + wu * pu, axis=1) + 1, labels=VALID_CLASSES, average="macro", zero_division=0))
                if f1c > best_f1:
                    best_f1 = f1c
                    best_weights = (round(float(wl), 3), round(float(wr), 3), round(float(wu), 3))
        curriculum_rounds = []

    for r_idx, (r_name, r_years, r_epochs) in enumerate(curriculum_rounds, start=1):
        progress["status"] = f"RUNNING_{r_name}"
        _write_progress(out_dir, progress)

        xs_all, ys_all, ws_all = [], [], []
        for yr in r_years:
            img_y = np.load(yr_img_paths[yr])
            msk_y = np.load(yr_msk_paths[yr])
            cnf_y = np.load(yr_cnf_paths[yr]) * pseudo_scale
            if yr == 2025:
                cnf_y[tr_valid] = 1.0
            ctx_y = _extract_multiscale_context(img_y)
            x_s, y_s, w_s = _sample_class_balanced_pixels(ctx_y, msk_y, cnf_y, max_per_class=900, seed=42 + r_idx + yr)
            if len(y_s) > 0:
                xs_all.append(x_s)
                ys_all.append(y_s)
                ws_all.append(w_s)
            del img_y, ctx_y
        X_tr = np.concatenate(xs_all, axis=0)
        y_tr = np.concatenate(ys_all, axis=0) - 1
        w_tr = np.concatenate(ws_all, axis=0)

        lgbm_clf = lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=31,
            colsample_bytree=0.8,
            subsample=0.8,
            random_state=42 + r_idx,
            n_jobs=4,
            verbose=-1,
        )
        lgbm_clf.fit(X_tr, y_tr, sample_weight=w_tr)
        lgbm_val_probs = lgbm_clf.predict_proba(X_val_ctx)
        lgbm_val_f1 = float(f1_score(y_val_true, np.argmax(lgbm_val_probs, axis=1) + 1, labels=VALID_CLASSES, average="macro", zero_division=0))

        rf_clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=20,
            class_weight="balanced_subsample",
            random_state=42 + r_idx,
            n_jobs=-1,
        )
        rf_clf.fit(X_tr, y_tr + 1, sample_weight=w_tr)
        rf_val_probs = rf_clf.predict_proba(X_val_ctx)
        rf_val_f1 = float(f1_score(y_val_true, np.argmax(rf_val_probs, axis=1) + 1, labels=VALID_CLASSES, average="macro", zero_division=0))

        mem_pairs = [(yr_img_paths[yr], yr_msk_paths[yr], yr_cnf_paths[yr]) for yr in r_years]
        unet_val_f1, _ = _train_unet_curriculum_round(
            memmap_paths=mem_pairs,
            val_img_path=yr_img_paths[2025],
            val_mask=val_human,
            model=model,
            ema_model=ema_model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            ft_loss=ft_loss,
            epochs_this_round=r_epochs,
            patches_per_epoch=patches_ep,
            ckpt_dir=ckpt_dir,
            round_idx=r_idx,
            device=device,
            ema_alpha=0.90,
            grad_accum=1,
            batch_size=args.batch_size,
        )

        unet_val_logits = _predict_unet_logits(ema_model, img_2025, device=device)[1:8, va_valid].T
        t_unet = float(fit_temperature_scaling(unet_val_logits, y_val_true - 1)["temperature"])
        t_lgbm = float(fit_temperature_scaling(np.log(np.clip(lgbm_val_probs, 1e-6, 1.0)), y_val_true - 1)["temperature"])
        t_rf = float(fit_temperature_scaling(np.log(np.clip(rf_val_probs, 1e-6, 1.0)), y_val_true - 1)["temperature"])

        def _softmax_t(lg: np.ndarray, t: float) -> np.ndarray:
            s = lg / max(0.05, t)
            s = s - np.max(s, axis=1, keepdims=True)
            e = np.exp(np.clip(s, -50.0, 50.0))
            return e / np.maximum(np.sum(e, axis=1, keepdims=True), 1e-8)

        p_u = _softmax_t(unet_val_logits, t_unet)
        p_l = _softmax_t(np.log(np.clip(lgbm_val_probs, 1e-6, 1.0)), t_lgbm)
        p_r = _softmax_t(np.log(np.clip(rf_val_probs, 1e-6, 1.0)), t_rf)

        best_w = (0.5, 0.5, 0.0)
        ens_val_f1 = -1.0
        for wl in np.linspace(0.0, 1.0, 11):
            for wr in np.linspace(0.0, 1.0 - wl, max(1, int(round((1.0 - wl) * 10)) + 1)):
                wu = max(0.0, 1.0 - wl - wr)
                pe = wl * p_l + wr * p_r + wu * p_u
                f1_cand = float(f1_score(y_val_true, np.argmax(pe, axis=1) + 1, labels=VALID_CLASSES, average="macro", zero_division=0))
                if f1_cand > ens_val_f1:
                    ens_val_f1 = f1_cand
                    best_w = (round(float(wl), 3), round(float(wr), 3), round(float(wu), 3))

        gate_passed = ens_val_f1 >= prev_gate_f1 - 0.005
        if gate_passed:
            prev_gate_f1 = max(prev_gate_f1, ens_val_f1)
            best_lgbm = lgbm_clf
            best_rf = rf_clf
            best_ema_state = {k: v.cpu().clone() for k, v in ema_model.state_dict().items()}
            best_weights = best_w
            best_temps = {"lgbm": t_lgbm, "rf": t_rf, "unet": t_unet}
        else:
            ema_model.load_state_dict({k: v.to(device) for k, v in best_ema_state.items()})
            model.load_state_dict({k: v.to(device) for k, v in best_ema_state.items()})
            pseudo_scale *= 0.5

        round_rec = {
            "round": r_idx,
            "name": r_name,
            "years_count": len(r_years),
            "lgbm_val_f1": round(lgbm_val_f1, 4),
            "rf_val_f1": round(rf_val_f1, 4),
            "unet_val_f1": round(unet_val_f1, 4),
            "ensemble_val_f1": round(ens_val_f1, 4),
            "weights_lgbm_rf_unet": list(best_w),
            "gate_passed": gate_passed,
            "pseudo_scale": pseudo_scale,
        }
        progress["rounds"].append(round_rec)
        _write_progress(out_dir, progress)
        print(f"[{r_name}] LGBM={lgbm_val_f1:.4f} RF={rf_val_f1:.4f} UNet={unet_val_f1:.4f} ENS={ens_val_f1:.4f} gate={gate_passed}")

        if r_idx in (4, 5) and best_lgbm is not None:
            for yr in YEARS_11:
                img_y = np.load(yr_img_paths[yr])
                ctx_y = _extract_multiscale_context(img_y)
                flat_ctx = ctx_y.reshape(ctx_y.shape[0], -1).T
                p_all = np.zeros((H * W, 7), dtype=np.float32)
                valid_f = inside_aoi.reshape(-1) & (~is_test_block.reshape(-1))
                p_all[valid_f] = best_lgbm.predict_proba(flat_ctx[valid_f])
                best_p = np.max(p_all, axis=1)
                best_c = (np.argmax(p_all, axis=1) + 1).astype(np.uint8)
                msk_old = np.load(yr_msk_paths[yr])
                cnf_old = np.load(yr_cnf_paths[yr])
                for cid in VALID_CLASSES:
                    cand = np.flatnonzero((msk_old.reshape(-1) == IGNORE) & (best_c == cid) & (best_p >= 0.90) & valid_f)
                    if cand.size > 4000:
                        cand = rng_init.choice(cand, size=4000, replace=False)
                    msk_old.reshape(-1)[cand] = np.uint8(cid)
                    cnf_old.reshape(-1)[cand] = 0.40 * temporal_confidence_weight(yr, 1.0) * pseudo_scale
                np.save(yr_msk_paths[yr], msk_old)
                np.save(yr_cnf_paths[yr], cnf_old)
                del img_y, ctx_y
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 5. Full 11-year Ensemble + Ecological Viterbi decoding (projected over 33 seasonal slices)
    ema_model.load_state_dict({k: v.to(device) for k, v in best_ema_state.items()})
    wl, wr, wu = best_weights
    prob_seq_yr = np.zeros((len(YEARS_11), 7, H, W), dtype=np.float32)
    inside_flat = inside_aoi.reshape(-1)
    for y_idx, yr in enumerate(YEARS_11):
        img_y = np.load(yr_img_paths[yr])
        ctx_y = _extract_multiscale_context(img_y)
        flat_ctx = ctx_y.reshape(ctx_y.shape[0], -1).T
        p_lg = np.zeros((H * W, 7), dtype=np.float32)
        p_rf_a = np.zeros((H * W, 7), dtype=np.float32)
        p_lg[inside_flat] = best_lgbm.predict_proba(flat_ctx[inside_flat])
        p_rf_a[inside_flat] = best_rf.predict_proba(flat_ctx[inside_flat])
        u_logits = _predict_unet_logits(ema_model, img_y, device=device)[1:8]
        u_exp = np.exp(np.clip((u_logits - np.max(u_logits, axis=0, keepdims=True)) / max(0.05, best_temps["unet"]), -50.0, 50.0))
        p_un = u_exp / np.maximum(np.sum(u_exp, axis=0, keepdims=True), 1e-8)
        prob_seq_yr[y_idx] = wl * p_lg.T.reshape(7, H, W) + wr * p_rf_a.T.reshape(7, H, W) + wu * p_un
        del img_y, ctx_y

    viterbi_yr = ecological_viterbi_decode(prob_seq_yr, aoi_mask=inside_aoi)
    raw_yr = np.argmax(prob_seq_yr, axis=1) + 1
    flips_raw = int(sum(int(((raw_yr[i - 1] == 1) & (raw_yr[i] == 5) & (raw_yr[i + 1] == 1) & inside_aoi).sum()) for i in range(1, len(raw_yr) - 1)))
    flips_vit = int(sum(int(((viterbi_yr[i - 1] == 1) & (viterbi_yr[i] == 5) & (viterbi_yr[i + 1] == 1) & inside_aoi).sum()) for i in range(1, len(viterbi_yr) - 1)))

    trend_11yr = []
    for y_idx, yr in enumerate(YEARS_11):
        cls_map = apply_aoi_mask(viterbi_yr[y_idx], inside_aoi, ignore_value=IGNORE)
        mel_ha = round(float((cls_map == 1).sum()) * 0.01, 2)
        grass_ha = round(float(((cls_map == 2) | (cls_map == 3)).sum()) * 0.01, 2)
        wat_ha = round(float((cls_map == 5).sum()) * 0.01, 2)
        for s in SEASONS_3:
            trend_11yr.append({"year": yr, "season": s, "melaleuca_ha": mel_ha, "grass_ha": grass_ha, "water_ha": wat_ha})

    idx_2025 = YEARS_11.index(2025)
    gold_pred_map = apply_aoi_mask(viterbi_yr[idx_2025], inside_aoi, ignore_value=IGNORE)
    gold_probs_2025 = prob_seq_yr[idx_2025][:, te_valid].T
    y_gold_pred_ens = np.argmax(gold_probs_2025, axis=1) + 1
    y_gold_pred_lgbm = np.argmax(best_lgbm.predict_proba(X_gold_ctx), axis=1) + 1
    y_gold_pred_rf = np.argmax(best_rf.predict_proba(X_gold_ctx), axis=1) + 1

    gold_f1_ens = float(f1_score(y_gold_true, y_gold_pred_ens, labels=VALID_CLASSES, average="macro", zero_division=0))
    gold_f1_lgbm = float(f1_score(y_gold_true, y_gold_pred_lgbm, labels=VALID_CLASSES, average="macro", zero_division=0))
    gold_f1_rf = float(f1_score(y_gold_true, y_gold_pred_rf, labels=VALID_CLASSES, average="macro", zero_division=0))
    mcnemar_ens_vs_rf = mcnemar_test(y_gold_true, y_gold_pred_ens, y_gold_pred_rf)
    map_areas_ha = [float((gold_pred_map == c).sum()) * 0.01 for c in VALID_CLASSES]
    olofsson_gold = olofsson_from_predictions(
        y_true=y_gold_true,
        y_pred=y_gold_pred_ens,
        map_areas_ha=map_areas_ha,
        labels=VALID_CLASSES,
    )
    cal_gold = compute_calibration_metrics(gold_probs_2025, y_gold_true - 1)

    summary = {
        "status": "COMPLETED",
        "elapsed_sec": round(time.monotonic() - t_start, 1),
        "device": device,
        "arch": model.arch_name,
        "total_slices": len(YEARS_11) * len(SEASONS_3),
        "rounds": progress["rounds"],
        "best_weights_lgbm_rf_unet": list(best_weights),
        "temperatures": best_temps,
        "viterbi_melaleuca_water_flips_before": flips_raw,
        "viterbi_melaleuca_water_flips_after": flips_vit,
        "gold_test": {
            "macro_f1_ensemble": round(gold_f1_ens, 4),
            "macro_f1_lgbm": round(gold_f1_lgbm, 4),
            "macro_f1_rf": round(gold_f1_rf, 4),
            "mcnemar_ens_vs_rf": mcnemar_ens_vs_rf,
            "calibration": cal_gold,
            "olofsson": olofsson_gold,
        },
        "trend_11yr": trend_11yr,
    }
    (out_dir / "long_11yr_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_progress(out_dir, summary)
    print("[LONG_11YR_DONE]", json.dumps({
        "gold_f1_ens": summary["gold_test"]["macro_f1_ensemble"],
        "gold_f1_lgbm": summary["gold_test"]["macro_f1_lgbm"],
        "gold_f1_rf": summary["gold_test"]["macro_f1_rf"],
        "olofsson_oa": olofsson_gold.get("overall_accuracy"),
        "flips_before_after": [flips_raw, flips_vit],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
