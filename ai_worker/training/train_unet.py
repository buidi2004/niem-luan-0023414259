import argparse
import json
import math
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler, random_split
from torchmetrics.classification import MulticlassF1Score, MulticlassJaccardIndex
from tqdm import tqdm

from training.dataset import SentinelDataset, collect_paired_tiffs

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


def build_model(encoder_name: str = "resnet34", in_channels: int = 6, classes: int = 8) -> nn.Module:
    """Build SMP U-Net for multispectral Sentinel-2 segmentation."""
    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=None,
        in_channels=in_channels,
        classes=classes,
    )


TRAIN_CLASS_NAMES = {
    1: "Rừng tràm",
    2: "Cỏ / Lúa ma - Cỏ ống",
    3: "Đồng cỏ năng",
    4: "Sen / Súng / Thủy sinh",
    5: "Mặt nước",
    6: "Đất trống / Đất cháy",
    7: "Đê / Kênh / Công trình",
}


def analyze_mask_class_balance(
    masks: List,
    num_classes: int = 8,
    min_pixels_warn: int = 400,
) -> dict:
    """Count labeled pixels across classes 1..7, detect rare/missing classes, and generate Vietnamese imbalance warnings."""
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
    missing_names = [f"{cid}:{TRAIN_CLASS_NAMES.get(cid, cid)}" for cid in range(1, num_classes) if counts[cid] == 0]
    low_names = [
        f"{cid}:{TRAIN_CLASS_NAMES.get(cid, cid)} ({counts[cid]} px, {shares[cid]}%)"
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
        "class_pixels": {f"{cid}:{TRAIN_CLASS_NAMES.get(cid, cid)}": counts[cid] for cid in range(1, num_classes)},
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
    """Build Focal + Tversky combo loss (gamma=2.0; alpha=0.3, beta=0.7) to defeat class imbalance."""
    cw_list = [float(w) for w in class_weights.detach().cpu().tolist()] if class_weights is not None else None
    try:
        focal_loss = smp.losses.FocalLoss(
            mode="multiclass",
            gamma=2.0,
            ignore_index=0,
            class_weights=cw_list,
        )
    except TypeError:
        focal_loss = smp.losses.FocalLoss(mode="multiclass", gamma=2.0, ignore_index=0)
    tversky_loss = smp.losses.TverskyLoss(
        mode="multiclass",
        alpha=0.3,
        beta=0.7,
        ignore_index=0,
    )

    def combo_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_fp32 = logits.float()
        return focal_loss(logits_fp32, targets) + tversky_loss(logits_fp32, targets)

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

    model = build_model(encoder_name=encoder_name, in_channels=in_channels, classes=classes).to("cpu")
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
    if step_succeeded and scheduler.last_epoch < scheduler.total_steps - 1:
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
        if (y_batch != 0).sum().item() > 0:
            x_batch = x_batch.to(device, non_blocking=use_cuda)
            y_batch = y_batch.to(device, non_blocking=use_cuda)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype or torch.float32):
                logits = model(x_batch)
                raw_loss = combo_loss(logits, y_batch)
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
            _step_optimizer_and_scheduler(optimizer, scaler, scheduler, use_scaler)
            has_pending_grads = False

    if has_pending_grads and not stopped:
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
            if (y_batch != 0).sum().item() == 0:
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
) -> dict:
    """Train U-Net with fused AdamW, OneCycleLR, AMP, rare-class oversampling, Best Checkpoint, and Early Stopping."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_cuda = device == "cuda"
    accum_steps = max(1, int(accum_steps))
    dataset = SentinelDataset(
        image_paths=image_paths,
        mask_paths=mask_paths,
        patch_size=patch_size,
        stride=stride,
        augment=True,
    )
    if len(dataset) == 0:
        raise ValueError("No training patches generated from provided images/masks.")

    balance_info = analyze_mask_class_balance(dataset.masks, num_classes=8)
    rare_set = {c for c in balance_info["rare_classes"] if balance_info["class_pixels_by_id"].get(c, 0) > 0}
    train_ds, val_ds = _split_train_val_indices(image_paths, dataset)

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
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_cuda,
    )

    amp_dtype = _select_amp_dtype(encoder_name, device, amp_mode)
    model = build_model(encoder_name=encoder_name, in_channels=6, classes=8).to(device)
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
        num_classes=8,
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
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        steps_per_epoch=steps_per_epoch,
        epochs=epochs,
    )

    f1_metric = MulticlassF1Score(num_classes=8, average="macro", ignore_index=0).to(device)
    iou_metric = MulticlassJaccardIndex(num_classes=8, average="macro", ignore_index=0).to(device)
    per_class_iou_metric = MulticlassJaccardIndex(num_classes=8, average=None, ignore_index=0).to(device)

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
            scheduler=scheduler,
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

        if step_stopped:
            stopped_early = True
            break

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
                    "classes": 8,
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

    summary = {
        "encoder": encoder_name,
        "loss": "Focal(gamma=2.0)+Tversky(alpha=0.3,beta=0.7)",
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
        "scheduler": "OneCycleLR",
        "batch_size": batch_size,
        "accum_steps": accum_steps,
        "epochs": epochs,
        "completed_epochs": len(history),
        "patches": len(dataset),
        "best_val_miou": round(max(0.0, best_iou), 4),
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
    parser.add_argument("--encoder", default="resnet34", choices=["resnet34", "efficientnet-b0"])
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
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()