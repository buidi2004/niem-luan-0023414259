import argparse
import json
import math
import time
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import rasterio
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler, random_split
from torchmetrics.classification import MulticlassF1Score, MulticlassJaccardIndex
from tqdm import tqdm

from training.dataset import SentinelDataset, collect_paired_tiffs
from training.spatial_split import (
    IGNORE_INDEX,
    build_split_masks,
    compute_channel_stats,
)

# Enable cuDNN autotuner for fixed 256x256 spatial inputs on CUDA GPUs.
torch.backends.cudnn.benchmark = True


class _NoAugmentSubset(Dataset):
    """Wrap a Subset of SentinelDataset with augmentations disabled for validation."""

    def __init__(self, subset: Subset) -> None:
        self.subset = subset

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        base_ds: SentinelDataset = self.subset.dataset  # type: ignore[assignment]
        return base_ds.get_item(self.subset.indices[index], augment=False)


def build_model(
    encoder_name: str = "resnet34",
    in_channels: int = 6,
    classes: int = 8,
    dropout_p: float = 0.2,
) -> nn.Module:
    """Build SMP U-Net (resnet34/resnet18/mobilenet_v2/efficientnet-b0) with optional Dropout2d regularization."""
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=None,
        in_channels=in_channels,
        classes=classes,
    )
    if dropout_p > 0.0 and hasattr(model, "segmentation_head"):
        model.segmentation_head = nn.Sequential(nn.Dropout2d(p=float(dropout_p)), model.segmentation_head)
    return model


TRAIN_CLASS_NAMES = {
    1: "Rừng tràm",
    2: "Cỏ / Lúa ma - Cỏ ống",
    3: "Đồng cỏ năng",
    4: "Sen / Súng / Thủy sinh",
    5: "Mặt nước",
    6: "Đất trống / Đất cháy",
    7: "Đê / Kênh / Công trình",
}

TRAIN_CLASS_NAMES_4 = {
    1: "Rừng tràm",
    2: "Cỏ ngập nước",
    3: "Mặt nước",
    4: "Đất trống / Đê kênh",
}


def analyze_mask_class_balance(
    masks: List,
    num_classes: int = 8,
    min_pixels_warn: int = 400,
) -> dict:
    """Count labeled pixels across classes, detect rare/missing classes, and generate Vietnamese imbalance warnings."""
    names_map = TRAIN_CLASS_NAMES_4 if num_classes == 5 else TRAIN_CLASS_NAMES
    hist = np.zeros(num_classes, dtype=np.int64)
    for msk in masks:
        arr = np.asarray(msk)
        if arr.size == 0:
            continue
        hist += np.bincount(arr.ravel(), minlength=num_classes)[:num_classes]
    counts = {cid: int(hist[cid]) for cid in range(1, num_classes)}

    total_labeled = sum(counts.values())
    shares = {
        cid: round((counts[cid] / total_labeled) * 100.0, 2) if total_labeled > 0 else 0.0
        for cid in range(1, num_classes)
    }
    rare_classes = [
        cid for cid in range(1, num_classes)
        if counts[cid] == 0 or counts[cid] < min_pixels_warn or (total_labeled > 0 and shares[cid] < 2.0)
    ]
    missing_names = [f"{cid}:{names_map.get(cid, cid)}" for cid in range(1, num_classes) if counts[cid] == 0]
    low_names = [
        f"{cid}:{names_map.get(cid, cid)} ({counts[cid]} px, {shares[cid]}%)"
        for cid in range(1, num_classes)
        if 0 < counts[cid] and cid in rare_classes
    ]
    warnings_list: List[str] = []
    if missing_names:
        warnings_list.append(f"Chưa có mẫu nào cho lớp: {', '.join(missing_names)}.")
    if low_names:
        warnings_list.append(
            f"Lệch mẫu lớp hiếm ({', '.join(low_names)}) — tự bật Class Weights + Oversampling patch hiếm."
        )
    return {
        "class_pixels": {f"{cid}:{names_map.get(cid, cid)}": counts[cid] for cid in range(1, num_classes)},
        "class_pixels_by_id": counts,
        "class_shares": {str(cid): shares[cid] for cid in range(1, num_classes)},
        "total_labeled_pixels": total_labeled,
        "rare_classes": rare_classes,
        "imbalanced": bool(rare_classes),
        "warnings": warnings_list,
    }


def _compute_class_weights(
    dataset: SentinelDataset,
    num_classes: int = 8,
    class_counts: Optional[dict] = None,
) -> torch.Tensor:
    """Compute bounded inverse-sqrt class weights from labeled pixels (1..7) to protect rare classes."""
    counts = torch.zeros(num_classes, dtype=torch.float64)
    if class_counts:
        for cid in range(1, num_classes):
            counts[cid] = float(class_counts.get(cid, class_counts.get(str(cid), 0)))
    else:
        hist = np.zeros(num_classes, dtype=np.int64)
        for msk in dataset.masks:
            arr = np.asarray(msk)
            if arr.size > 0:
                hist += np.bincount(arr.ravel(), minlength=num_classes)[:num_classes]
        counts[:] = torch.from_numpy(hist.astype(np.float64))

    weights = torch.ones(num_classes, dtype=torch.float32)
    present = counts[1:] > 0
    if present.any():
        inv_sqrt = torch.zeros_like(counts[1:])
        inv_sqrt[present] = 1.0 / torch.sqrt(counts[1:][present])
        mean_w = inv_sqrt[present].mean().clamp(min=1e-6)
        weights[1:][present] = torch.clamp((inv_sqrt[present] / mean_w).float(), 0.5, 5.0)
    return weights


def _build_combo_loss(class_weights: Optional[torch.Tensor] = None) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Build Weighted CrossEntropy + Dice combo loss with IGNORE_INDEX=255."""
    ce_loss = nn.CrossEntropyLoss(weight=class_weights, ignore_index=IGNORE_INDEX)
    dice_loss = smp.losses.DiceLoss(mode="multiclass", ignore_index=IGNORE_INDEX)

    def combo_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_fp32 = logits.float()
        return ce_loss(logits_fp32, targets) + dice_loss(logits_fp32, targets)

    return combo_loss


def export_unet_to_onnx(
    pt_weights_path: str,
    onnx_out_path: Optional[str] = None,
    patch_size: int = 256,
    device: str = "cpu",
) -> str:
    """Export a saved PyTorch U-Net checkpoint into a self-contained single-file ONNX graph."""
    pt_path = Path(pt_weights_path)
    out_path = Path(onnx_out_path) if onnx_out_path else pt_path.with_suffix(".onnx")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(pt_path, map_location=device, weights_only=True)
    if isinstance(ckpt, dict):
        encoder_name = str(ckpt.get("encoder_name", "resnet34"))
        in_channels = int(ckpt.get("in_channels", 6))
        classes = int(ckpt.get("classes", 8))
        state_dict = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
    else:
        encoder_name, in_channels, classes, state_dict = "resnet34", 6, 8, ckpt

    has_dropout = any(str(k).startswith("segmentation_head.1.") for k in state_dict)
    model = build_model(
        encoder_name=encoder_name,
        in_channels=in_channels,
        classes=classes,
        dropout_p=0.2 if has_dropout else 0.0,
    ).to("cpu")
    model.load_state_dict(state_dict)
    model.eval()
    dummy = torch.randn(1, in_channels, patch_size, patch_size, device="cpu")
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )
    return str(out_path)


def _select_amp_dtype(encoder_name: str, device: str, amp_mode: str) -> Optional[torch.dtype]:
    """Pick safe AMP dtype on a throwaway probe so BatchNorm stats on the training model stay untouched."""
    if device != "cuda" or amp_mode == "fp32":
        return None
    if amp_mode == "bf16":
        return torch.bfloat16
    if amp_mode == "fp16":
        return torch.float16

    probe_model = build_model(encoder_name=encoder_name, in_channels=6, classes=8).to(device)
    probe_model.train()
    try:
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            probe = torch.rand((2, 6, 256, 256), device=device)
            out = probe_model(probe)
            if torch.isfinite(out).all():
                return torch.float16
    except Exception:
        pass
    finally:
        del probe_model
        torch.cuda.empty_cache()
    return None


def _step_optimizer_and_scheduler(
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    scheduler: torch.optim.lr_scheduler.OneCycleLR,
    use_scaler: bool,
) -> None:
    """Apply optimizer step via GradScaler when needed and advance OneCycleLR safely."""
    if use_scaler:
        prev_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        step_succeeded = scaler.get_scale() >= prev_scale
    else:
        optimizer.step()
        step_succeeded = True

    optimizer.zero_grad(set_to_none=True)
    # Guard against stepping past total_steps - 1 (cosine overshoot / ValueError) or skipped overflow steps.
    if step_succeeded and scheduler is not None and scheduler.last_epoch < getattr(scheduler, "total_steps", 10**9) - 1:
        scheduler.step()


def _train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    combo_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    scheduler: torch.optim.lr_scheduler.OneCycleLR,
    device: str,
    use_amp: bool,
    use_scaler: bool,
    amp_dtype: Optional[torch.dtype],
    accum_steps: int,
    epoch: int,
    epochs: int,
    should_stop: Optional[Callable[[], bool]] = None,
) -> Tuple[float, bool]:
    """Run one training epoch with async H2D copy, AMP, gradient accumulation, OneCycleLR, and kill-switch polling."""
    use_cuda = device == "cuda"
    model.train()
    optimizer.zero_grad(set_to_none=True)

    train_loss = 0.0
    seen_samples = 0
    has_pending_grads = False
    stopped = False
    total_batches = len(train_loader)
    train_bar = tqdm(
        enumerate(train_loader, start=1),
        total=total_batches,
        desc=f"Epoch {epoch}/{epochs} [train]",
        leave=False,
    )

    for step_idx, (x_batch, y_batch) in train_bar:
        if should_stop is not None and should_stop():
            stopped = True
            break
        if (y_batch != IGNORE_INDEX).sum().item() >= 32:
            x_batch = x_batch.to(device, non_blocking=use_cuda)
            y_batch = y_batch.to(device, non_blocking=use_cuda)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype or torch.float32):
                logits = model(x_batch)
            raw_loss = combo_loss(logits.float(), y_batch)
            if not torch.isfinite(raw_loss):
                raise RuntimeError(f"Non-finite loss detected at epoch {epoch} step {step_idx}: {raw_loss.item()}")
            loss = raw_loss / accum_steps

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            has_pending_grads = True
            batch_len = len(x_batch)
            train_loss += float(raw_loss.item()) * batch_len
            seen_samples += batch_len
            train_bar.set_postfix(
                loss=f"{raw_loss.item():.4f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}",
            )

        if (step_idx % accum_steps == 0 or step_idx == total_batches) and has_pending_grads:
            if use_scaler:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            _step_optimizer_and_scheduler(optimizer, scaler, scheduler, use_scaler)
            has_pending_grads = False

    if has_pending_grads and not stopped:
        if use_scaler:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        _step_optimizer_and_scheduler(optimizer, scaler, scheduler, use_scaler)

    return train_loss / max(1, seen_samples), stopped


def _validate_one_epoch(
    model: nn.Module,
    val_loader: DataLoader,
    combo_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    f1_metric: MulticlassF1Score,
    iou_metric: MulticlassJaccardIndex,
    device: str,
    use_amp: bool,
    amp_dtype: Optional[torch.dtype],
    epoch: int,
    epochs: int,
    per_class_metric: Optional[MulticlassJaccardIndex] = None,
) -> Tuple[float, float, float]:
    """Run validation under torch.inference_mode() and return (val_loss, macro_f1, miou)."""
    use_cuda = device == "cuda"
    model.eval()
    val_loss = 0.0
    seen_samples = 0
    present_classes = set()
    f1_metric.reset()
    iou_metric.reset()
    if per_class_metric is not None:
        per_class_metric.reset()
        per_class_metric._last_scores = None
    val_bar = tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} [val]", leave=False)

    with torch.inference_mode():
        for x_batch, y_batch in val_bar:
            if ((y_batch >= 1) & (y_batch <= 7)).sum().item() == 0:
                continue
            for v in torch.unique(y_batch).tolist():
                if 1 <= int(v) <= 7:
                    present_classes.add(int(v))
            x_batch = x_batch.to(device, non_blocking=use_cuda)
            y_batch = y_batch.to(device, non_blocking=use_cuda)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype or torch.float32):
                logits = model(x_batch)
                loss = combo_loss(logits, y_batch)
            batch_len = len(x_batch)
            val_loss += float(loss.item()) * batch_len
            seen_samples += batch_len
            preds = torch.argmax(logits, dim=1)
            f1_metric.update(preds, y_batch)
            iou_metric.update(preds, y_batch)
            if per_class_metric is not None:
                per_class_metric.update(preds, y_batch)

    if seen_samples == 0:
        return 0.0, 0.0, 0.0

    val_f1 = float(f1_metric.compute().item())
    val_iou = float(iou_metric.compute().item())
    if per_class_metric is not None:
        try:
            raw_cls = per_class_metric.compute().detach().cpu().tolist()
            scores = {}
            for cid in range(1, min(8, len(raw_cls))):
                v = float(raw_cls[cid])
                if cid in present_classes and math.isfinite(v):
                    scores[str(cid)] = round(v, 4)
            per_class_metric._last_scores = scores
        except Exception:
            per_class_metric._last_scores = None
    return val_loss / seen_samples, val_f1, val_iou


def _spatial_group_key(path_str: str) -> str:
    """Group multi-season patches by spatial tile coordinates so train and val stay geographically disjoint."""
    stem = Path(path_str).stem
    marker = "_patch_"
    if marker in stem:
        return stem.split(marker, 1)[1]
    return stem


def _split_train_val_indices(image_paths: List[str], dataset: SentinelDataset) -> Tuple[Dataset, Dataset]:
    """Split dataset cleanly into train and val, keeping web-labeled user patches exclusively in train."""
    web_img_ids = {i for i, p in enumerate(image_paths) if Path(p).name.startswith("web_")}
    non_web_ids = [i for i in range(len(image_paths)) if i not in web_img_ids]

    if len(non_web_ids) >= 5 and len(dataset) >= 5:
        group_keys = sorted({_spatial_group_key(image_paths[i]) for i in non_web_ids})
        if len(group_keys) >= 5:
            rng = torch.Generator().manual_seed(42)
            perm = torch.randperm(len(group_keys), generator=rng).tolist()
            val_group_count = max(1, int(round(0.2 * len(group_keys))))
            val_groups = {group_keys[idx] for idx in perm[:val_group_count]}
            train_indices = [
                i for i, (img_idx, _, _) in enumerate(dataset.coords)
                if img_idx in web_img_ids or _spatial_group_key(image_paths[img_idx]) not in val_groups
            ]
            val_indices = [
                i for i, (img_idx, _, _) in enumerate(dataset.coords)
                if img_idx not in web_img_ids and _spatial_group_key(image_paths[img_idx]) in val_groups
            ]
        else:
            rng = torch.Generator().manual_seed(42)
            perm = torch.randperm(len(non_web_ids), generator=rng).tolist()
            val_img_count = max(1, int(round(0.2 * len(non_web_ids))))
            val_img_set = {non_web_ids[idx] for idx in perm[:val_img_count]}
            train_indices = [i for i, (img_idx, _, _) in enumerate(dataset.coords) if img_idx not in val_img_set]
            val_indices = [i for i, (img_idx, _, _) in enumerate(dataset.coords) if img_idx in val_img_set]

        if train_indices and val_indices:
            return Subset(dataset, train_indices), _NoAugmentSubset(Subset(dataset, val_indices))

    if len(dataset) >= 2:
        val_len = max(1, int(0.2 * len(dataset)))
        train_len = len(dataset) - val_len
        train_ds, val_subset = random_split(
            dataset, [train_len, val_len], generator=torch.Generator().manual_seed(42)
        )
        return train_ds, _NoAugmentSubset(val_subset)

    return dataset, _NoAugmentSubset(Subset(dataset, [0]))


def train_unet(
    image_paths: List[str],
    mask_paths: List[str],
    out_weights: str,
    encoder_name: str = "resnet34",
    epochs: int = 20,
    batch_size: int = 4,
    accum_steps: int = 4,
    amp_mode: str = "auto",
    lr: float = 1e-3,
    patch_size: int = 256,
    stride: int = 128,
    num_workers: int = 0,
    export_onnx_path: Optional[str] = None,
    init_weights_path: Optional[str] = None,
    early_stopping_patience: int = 5,
    on_epoch_end: Optional[Callable[[int, int, dict], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    fold: int = 0,
    n_folds: int = 5,
    block_size_m: float = 1000.0,
    buffer_m: float = 250.0,
    use_spatial_blocks: bool = True,
    scheduler_type: str = "onecycle",
    rare_classes_override: Optional[Sequence[int]] = None,
    num_classes: int = 8,
) -> dict:
    """Train U-Net with spatial block splitting, train-only normalization, Weighted CE + Dice (IGNORE=255)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_cuda = device == "cuda"
    if use_cuda:
        torch.backends.cudnn.benchmark = True
    accum_steps = max(1, int(accum_steps))

    spatial_split_meta: Optional[dict] = None
    used_spatial_block_masks = False
    train_masks_override: List[np.ndarray] = []
    val_masks_override: List[np.ndarray] = []

    if use_spatial_blocks:
        for img_p, msk_p in zip(image_paths, mask_paths):
            with rasterio.open(img_p) as src, rasterio.open(msk_p) as msrc:
                if src.height <= patch_size and src.width <= patch_size:
                    continue
                raw_m = msrc.read(1).astype(np.uint8)
                raw_m = np.where((raw_m >= 1) & (raw_m < num_classes), raw_m, np.uint8(IGNORE_INDEX))
                tr_m, va_m, _, meta_i = build_split_masks(
                    raw_m,
                    transform=src.transform,
                    fold=fold,
                    n_folds=n_folds,
                    block_size_m=block_size_m,
                    buffer_m=buffer_m,
                )
                train_masks_override.append(tr_m)
                val_masks_override.append(va_m)
                spatial_split_meta = meta_i

        total_tr_px = sum(int(((m >= 1) & (m < num_classes)).sum()) for m in train_masks_override)
        total_va_px = sum(int(((m >= 1) & (m < num_classes)).sum()) for m in val_masks_override)
        used_spatial_block_masks = total_tr_px > 0 and total_va_px > 0

    if used_spatial_block_masks:
        train_base = SentinelDataset(
            image_paths=image_paths,
            mask_paths=mask_paths,
            patch_size=patch_size,
            stride=stride,
            augment=True,
            mask_overrides=train_masks_override,
        )
        val_base = SentinelDataset(
            image_paths=image_paths,
            mask_paths=mask_paths,
            patch_size=patch_size,
            stride=stride,
            augment=False,
            mask_overrides=val_masks_override,
        )
        channel_mean, channel_std = compute_channel_stats(train_base.images, train_base.masks, ignore_index=IGNORE_INDEX)
        train_base.channel_mean = channel_mean
        train_base.channel_std = channel_std
        val_base.channel_mean = channel_mean
        val_base.channel_std = channel_std
        dataset = train_base
        train_ds = Subset(train_base, list(range(len(train_base))))
        val_ds = _NoAugmentSubset(Subset(val_base, list(range(len(val_base)))))
    else:
        dataset = SentinelDataset(
            image_paths=image_paths,
            mask_paths=mask_paths,
            patch_size=patch_size,
            stride=stride,
            augment=True,
        )
        if len(dataset) == 0:
            raise ValueError("No training patches generated from provided images/masks.")
        train_ds, val_ds = _split_train_val_indices(image_paths, dataset)
        train_img_ids = sorted({dataset.coords[i][0] for i in getattr(train_ds, "indices", range(len(dataset)))})
        if not train_img_ids:
            train_img_ids = list(range(len(dataset.images)))
        channel_mean, channel_std = compute_channel_stats(
            [dataset.images[i] for i in train_img_ids],
            [dataset.masks[i] for i in train_img_ids],
            ignore_index=IGNORE_INDEX,
        )
        dataset.channel_mean = channel_mean
        dataset.channel_std = channel_std

    if len(dataset) == 0:
        raise ValueError("No training patches generated from provided images/masks.")

    balance_info = analyze_mask_class_balance(dataset.masks, num_classes=num_classes)
    rare_set = {c for c in balance_info["rare_classes"] if balance_info["class_pixels_by_id"].get(c, 0) > 0}
    if rare_classes_override:
        rare_set |= {int(c) for c in rare_classes_override if balance_info["class_pixels_by_id"].get(int(c), 0) > 0}

    sampler = None
    oversampled_patches = 0
    if isinstance(train_ds, Subset):
        sample_weights: List[float] = []
        for idx in train_ds.indices:
            img_idx, y, x = dataset.coords[idx]
            w = 4.0 if Path(image_paths[img_idx]).name.startswith("web_") else 1.0
            if rare_set:
                patch_m = dataset.masks[img_idx][y : y + patch_size, x : x + patch_size]
                if any((patch_m == rc).any() for rc in rare_set):
                    w = max(w, 3.0) if not Path(image_paths[img_idx]).name.startswith("web_") else 5.0
                    oversampled_patches += 1
            sample_weights.append(w)
        if any(w > 1.0 for w in sample_weights):
            sampler = WeightedRandomSampler(
                weights=torch.tensor(sample_weights, dtype=torch.double),
                num_samples=len(train_ds),
                replacement=True,
            )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=(num_workers > 0),
    )

    amp_dtype = _select_amp_dtype(encoder_name, device, amp_mode)
    model = build_model(encoder_name=encoder_name, in_channels=6, classes=num_classes).to(device)
    warm_started = False
    if init_weights_path and Path(init_weights_path).is_file():
        try:
            ckpt = torch.load(init_weights_path, map_location=device, weights_only=True)
            ckpt_enc = ckpt.get("encoder_name", encoder_name) if isinstance(ckpt, dict) else encoder_name
            if ckpt_enc == encoder_name:
                state_dict = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt if isinstance(ckpt, dict) else ckpt
                model.load_state_dict(state_dict)
                warm_started = True
        except Exception:
            warm_started = False
    use_amp = amp_dtype is not None
    use_scaler = amp_dtype == torch.float16
    class_weights = _compute_class_weights(
        dataset,
        num_classes=num_classes,
        class_counts=balance_info["class_pixels_by_id"],
    ).to(device)
    combo_loss = _build_combo_loss(class_weights=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4,
        fused=use_cuda,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    steps_per_epoch = max(1, math.ceil(len(train_loader) / accum_steps))
    if scheduler_type == "cosine":
        batch_scheduler = None
        epoch_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, epochs),
            eta_min=lr * 0.01,
        )
    else:
        batch_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=lr,
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
        )
        epoch_scheduler = None

    f1_metric = MulticlassF1Score(num_classes=num_classes, average="macro", ignore_index=IGNORE_INDEX).to(device)
    iou_metric = MulticlassJaccardIndex(num_classes=num_classes, average="macro", ignore_index=IGNORE_INDEX).to(device)
    per_class_iou_metric = MulticlassJaccardIndex(num_classes=num_classes, average=None, ignore_index=IGNORE_INDEX).to(device)

    out_path = Path(out_weights)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_iou = -1.0
    best_epoch = 0
    best_per_class_iou: dict = {}
    no_improve_epochs = 0
    early_stopped_patience = False
    history = []
    stopped_early = False

    for epoch in range(1, epochs + 1):
        if should_stop is not None and should_stop():
            stopped_early = True
            break

        train_loss, step_stopped = _train_one_epoch(
            model=model,
            train_loader=train_loader,
            combo_loss=combo_loss,
            optimizer=optimizer,
            scaler=scaler,
            scheduler=batch_scheduler,
            device=device,
            use_amp=use_amp,
            use_scaler=use_scaler,
            amp_dtype=amp_dtype,
            accum_steps=accum_steps,
            epoch=epoch,
            epochs=epochs,
            should_stop=should_stop,
        )
        if use_cuda:
            torch.cuda.empty_cache()
            time.sleep(0.5)

        if step_stopped:
            stopped_early = True
            break
        if epoch_scheduler is not None:
            epoch_scheduler.step()

        val_loss, val_f1, val_iou = _validate_one_epoch(
            model=model,
            val_loader=val_loader,
            combo_loss=combo_loss,
            f1_metric=f1_metric,
            iou_metric=iou_metric,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            epoch=epoch,
            epochs=epochs,
            per_class_metric=per_class_iou_metric,
        )
        cur_per_class = getattr(per_class_iou_metric, "_last_scores", None) or {}
        improved = best_iou < 0 or val_iou > best_iou + 1e-4 or val_iou >= best_iou and best_epoch == 0
        if improved:
            best_iou = val_iou
            best_epoch = epoch
            best_per_class_iou = dict(cur_per_class)
            no_improve_epochs = 0
            if export_onnx_path:
                Path(export_onnx_path).unlink(missing_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "encoder_name": encoder_name,
                    "in_channels": 6,
                    "classes": num_classes,
                    "ignore_index": IGNORE_INDEX,
                    "channel_mean": channel_mean,
                    "channel_std": channel_std,
                    "fold": fold,
                    "n_folds": n_folds,
                    "spatial_split_meta": spatial_split_meta,
                    "best_val_miou": round(best_iou, 4),
                    "best_epoch": best_epoch,
                    "per_class_iou": best_per_class_iou,
                },
                out_path,
            )
        else:
            no_improve_epochs += 1

        epoch_stats = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_f1": round(val_f1, 4),
            "val_miou": round(val_iou, 4),
            "best_val_miou": round(max(0.0, best_iou), 4),
            "per_class_iou": cur_per_class,
            "lr": float(f"{optimizer.param_groups[0]['lr']:.6g}"),
            "history": list(history),
        }
        history.append(
            {
                "epoch": epoch,
                "train_loss": epoch_stats["train_loss"],
                "val_loss": epoch_stats["val_loss"],
                "val_f1": epoch_stats["val_f1"],
                "val_miou": epoch_stats["val_miou"],
                "lr": epoch_stats["lr"],
            }
        )
        epoch_stats["history"] = list(history)
        tqdm.write(
            f"Epoch {epoch}/{epochs} - train_loss={epoch_stats['train_loss']} "
            f"val_loss={epoch_stats['val_loss']} val_f1={epoch_stats['val_f1']} "
            f"val_miou={epoch_stats['val_miou']} lr={epoch_stats['lr']:.2e}"
        )

        if on_epoch_end is not None:
            on_epoch_end(epoch, epochs, epoch_stats)

        if use_cuda:
            torch.cuda.empty_cache()
            time.sleep(0.5)

        if should_stop is not None and should_stop():
            stopped_early = True
            break

        if early_stopping_patience > 0 and epochs > early_stopping_patience and no_improve_epochs >= early_stopping_patience:
            early_stopped_patience = True
            tqdm.write(
                f"Early Stopping: val_mIoU không cải thiện {no_improve_epochs} epoch liên tiếp (Best {best_iou:.4f} tại epoch {best_epoch})."
            )
            break

    exported_onnx: Optional[str] = None
    if export_onnx_path and out_path.is_file():
        exported_onnx = export_unet_to_onnx(str(out_path), onnx_out_path=export_onnx_path, patch_size=patch_size)

    temperature_info = {"temperature": 1.0, "nll_before": 0.0, "nll_after": 0.0}
    if out_path.is_file() and len(val_loader) > 0:
        try:
            from training.eval import fit_temperature_scaling, save_temperature_to_model

            ckpt_best = torch.load(str(out_path), map_location=device, weights_only=False)
            if isinstance(ckpt_best, dict) and "model_state_dict" in ckpt_best:
                model.load_state_dict(ckpt_best["model_state_dict"])
            model.eval()
            val_logits_list, val_targets_list = [], []
            with torch.inference_mode():
                for xb, yb in val_loader:
                    if ((yb >= 1) & (yb <= 7)).sum().item() == 0:
                        continue
                    xb = xb.to(device, non_blocking=use_cuda)
                    val_logits_list.append(model(xb).detach().cpu().numpy())
                    val_targets_list.append(yb.numpy())
            if val_logits_list:
                temperature_info = fit_temperature_scaling(
                    np.concatenate(val_logits_list, axis=0),
                    np.concatenate(val_targets_list, axis=0),
                    ignore_index=IGNORE_INDEX,
                )
                save_temperature_to_model(str(out_path), temperature_info["temperature"])
        except Exception:
            pass

    summary = {
        "encoder": encoder_name,
        "loss": "WeightedCE+Dice(ignore=255)",
        "ignore_index": IGNORE_INDEX,
        "fold": fold,
        "n_folds": n_folds,
        "used_spatial_block_masks": used_spatial_block_masks,
        "spatial_split_meta": spatial_split_meta,
        "channel_mean": channel_mean,
        "channel_std": channel_std,
        "warm_started": warm_started,
        "stopped_early": stopped_early,
        "early_stopped_patience": early_stopped_patience,
        "best_epoch": best_epoch,
        "per_class_iou": best_per_class_iou,
        "oversampled_rare_patches": oversampled_patches,
        "class_pixel_counts": balance_info["class_pixels"],
        "class_imbalance_warnings": balance_info["warnings"],
        "device": device,
        "precision": str(amp_dtype).replace("torch.", "") if amp_dtype else "float32",
        "fused_optimizer": use_cuda,
        "pin_memory": use_cuda,
        "scheduler": "CosineAnnealingLR" if scheduler_type == "cosine" else "OneCycleLR",
        "batch_size": batch_size,
        "accum_steps": accum_steps,
        "epochs": epochs,
        "completed_epochs": len(history),
        "patches": len(dataset),
        "best_val_miou": round(max(0.0, best_iou), 4),
        "temperature": temperature_info["temperature"],
        "temperature_nll": temperature_info,
        "weights_path": str(out_path),
        "onnx_path": exported_onnx,
        "history": history,
    }
    if history or not out_path.with_suffix(".metrics.json").is_file():
        out_path.with_suffix(".metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Train SMP U-Net on Sentinel-2 GeoTIFF patches")
    parser.add_argument("--image", help="Single training GeoTIFF path")
    parser.add_argument("--mask", help="Single training mask GeoTIFF path")
    parser.add_argument("--images-dir", help="Directory of training GeoTIFFs")
    parser.add_argument("--masks-dir", help="Directory of mask GeoTIFFs")
    parser.add_argument("--encoder", default="resnet34", choices=["resnet34", "resnet18", "mobilenet_v2", "efficientnet-b0"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accum-steps", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--amp", default="auto", choices=["auto", "fp32", "bf16", "fp16"])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--out-weights",
        "--save-path",
        dest="out_weights",
        default="/app/data/models/unet_resnet34.pt",
    )
    parser.add_argument("--export-onnx", default=None)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--block-size-m", type=float, default=1000.0)
    parser.add_argument("--buffer-m", type=float, default=250.0)
    args = parser.parse_args()

    if args.image and args.mask:
        imgs, msks = [args.image], [args.mask]
    elif args.images_dir and args.masks_dir:
        imgs, msks = collect_paired_tiffs(args.images_dir, args.masks_dir)
    else:
        raise ValueError("Provide either (--image, --mask) or (--images-dir, --masks-dir)")

    summary = train_unet(
        image_paths=imgs,
        mask_paths=msks,
        out_weights=args.out_weights,
        encoder_name=args.encoder,
        epochs=args.epochs,
        batch_size=args.batch_size,
        accum_steps=args.accum_steps,
        amp_mode=args.amp,
        lr=args.lr,
        num_workers=args.num_workers,
        export_onnx_path=args.export_onnx,
        fold=args.fold,
        n_folds=args.n_folds,
        block_size_m=args.block_size_m,
        buffer_m=args.buffer_m,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()