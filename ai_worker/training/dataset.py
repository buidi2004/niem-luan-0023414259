from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import albumentations as A
import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from worker.inference import normalize_s2_channels, prepare_s2_model_input


def get_train_transforms() -> A.Compose:
    """Spatial augmentations invariant for multispectral Sentinel-2 patches."""
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.GridDistortion(p=0.2),
        ]
    )


def get_atmospheric_transforms() -> A.Compose:
    """Mild radiometric jitter on optical bands to simulate cloud shadow and haze."""
    return A.Compose(
        [
            A.RandomBrightnessContrast(
                brightness_limit=0.1,
                contrast_limit=0.1,
                brightness_by_max=False,
                p=0.2,
            )
        ]
    )


# Re-exported from worker.inference for single-source normalization across train and inference.
__all__ = [
    "SentinelDataset",
    "collect_paired_tiffs",
    "get_atmospheric_transforms",
    "get_train_transforms",
    "normalize_s2_channels",
    "prepare_s2_model_input",
]


class SentinelDataset(Dataset):
    """PyTorch Dataset yielding 256x256 multispectral patches and label masks."""

    def __init__(
        self,
        image_paths: Sequence[str],
        mask_paths: Sequence[str],
        patch_size: int = 256,
        stride: int = 128,
        augment: bool = True,
        min_labeled_ratio: float = 0.05,
        min_valid_image_ratio: float = 0.25,
    ) -> None:
        if len(image_paths) != len(mask_paths) or not image_paths:
            raise ValueError("image_paths and mask_paths must be non-empty and equal length")

        self.patch_size = patch_size
        self.augment = augment
        self.transforms = get_train_transforms() if augment else None
        self.atmospheric_transforms = get_atmospheric_transforms() if augment else None
        self.images: List[np.ndarray] = []
        self.masks: List[np.ndarray] = []
        self.coords: List[Tuple[int, int, int]] = []
        self.filtered_nodata_patches: int = 0

        for idx, (img_p, msk_p) in enumerate(zip(image_paths, mask_paths)):
            with rasterio.open(img_p) as src:
                img = prepare_s2_model_input(
                    src.read(),
                    crs=src.crs,
                    band_descriptions=src.descriptions,
                )
            with rasterio.open(msk_p) as msrc:
                msk = msrc.read(1).astype(np.uint8)

            _, h, w = img.shape
            if h < patch_size or w < patch_size:
                pad_h = max(0, patch_size - h)
                pad_w = max(0, patch_size - w)
                img = np.pad(img, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant")
                msk = np.pad(msk, ((0, pad_h), (0, pad_w)), mode="constant")
                _, h, w = img.shape

            self.images.append(img)
            self.masks.append(msk)

            y_starts = list(range(0, max(1, h - patch_size + 1), stride))
            if y_starts[-1] + patch_size < h:
                y_starts.append(h - patch_size)
            x_starts = list(range(0, max(1, w - patch_size + 1), stride))
            if x_starts[-1] + patch_size < w:
                x_starts.append(w - patch_size)

            added = 0
            for y in y_starts:
                for x in x_starts:
                    patch_m = msk[y : y + patch_size, x : x + patch_size]
                    if float((patch_m > 0).mean()) >= min_labeled_ratio:
                        patch_opt = img[:4, y : y + patch_size, x : x + patch_size]
                        valid_ratio = float((patch_opt.sum(axis=0) > 1e-4).mean())
                        if valid_ratio >= min_valid_image_ratio:
                            self.coords.append((idx, y, x))
                            added += 1
                        else:
                            self.filtered_nodata_patches += 1

            if added == 0:
                self.coords.append((idx, 0, 0))

    def __len__(self) -> int:
        return len(self.coords)

    def get_item(self, index: int, augment: Optional[bool] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return a normalized patch tensor pair, allowing per-call augmentation override."""
        img_idx, y, x = self.coords[index]
        ps = self.patch_size
        patch_img = self.images[img_idx][:, y : y + ps, x : x + ps]
        patch_msk = self.masks[img_idx][y : y + ps, x : x + ps]

        use_aug = self.augment if augment is None else augment
        if use_aug and self.transforms is not None:
            hwc = np.transpose(patch_img, (1, 2, 0))
            aug = self.transforms(image=hwc, mask=patch_msk)
            hwc_aug = aug["image"]
            patch_msk = aug["mask"]
            if self.atmospheric_transforms is not None:
                # Rescale [0, 1.5] optical bands to [0, 1] so albucore's [0, 1] clip
                # never truncates negative NDVI values in channel 5 or reflectance > 1.0.
                opt = np.clip(hwc_aug[..., :5] / np.float32(1.5), 0.0, 1.0)
                opt = self.atmospheric_transforms(image=opt)["image"] * np.float32(1.5)
                hwc_aug = hwc_aug.copy()
                hwc_aug[..., :5] = np.clip(opt, 0.0, 1.5)
            patch_img = np.transpose(hwc_aug, (2, 0, 1))

        return (
            torch.from_numpy(np.ascontiguousarray(patch_img)).float(),
            torch.from_numpy(np.ascontiguousarray(patch_msk)).long(),
        )

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.get_item(index)


def collect_paired_tiffs(images_dir: str, masks_dir: str) -> Tuple[List[str], List[str]]:
    """Find matching GeoTIFF pairs by filename stem."""
    img_root = Path(images_dir)
    msk_root = Path(masks_dir)
    images, masks = [], []
    for img_file in sorted(img_root.glob("*.tif*")):
        for ext in (".tif", ".tiff"):
            candidate = msk_root / f"{img_file.stem}{ext}"
            if candidate.exists():
                images.append(str(img_file))
                masks.append(str(candidate))
                break
    return images, masks
