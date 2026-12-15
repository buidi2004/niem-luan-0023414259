import json
import os
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import albumentations as A
import numpy as np
import rasterio
import torch
from rasterio.features import rasterize
from shapely.geometry import shape
from torch.utils.data import Dataset

from training.spatial_split import IGNORE_INDEX, apply_channel_standardization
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
    "IGNORE_INDEX",
    "SentinelDataset",
    "collect_paired_tiffs",
    "get_atmospheric_transforms",
    "get_train_transforms",
    "normalize_s2_channels",
    "prepare_s2_model_input",
]


def _default_aoi_path() -> Optional[Path]:
    """Resolve the canonical Tram Chim boundary: $TRAM_CHIM_AOI_GEOJSON, else $DATA_DIR/tram_chim_aoi.geojson."""
    env_path = os.getenv("TRAM_CHIM_AOI_GEOJSON")
    if env_path:
        return Path(env_path)
    candidate = Path(os.getenv("DATA_DIR", "/app/data")) / "tram_chim_aoi.geojson"
    return candidate if candidate.is_file() else None


def _load_aoi_geometry(path: Path):
    with open(path, "r", encoding="utf-8") as fh:
        fc = json.load(fh)
    if fc.get("type") == "FeatureCollection":
        features = fc.get("features") or []
        geom = features[0]["geometry"] if features else fc
    elif fc.get("type") == "Feature":
        geom = fc["geometry"]
    else:
        geom = fc
    return shape(geom)


class SentinelDataset(Dataset):
    """PyTorch Dataset yielding 256x256 multispectral patches and label masks (IGNORE_INDEX=255)."""

    def __init__(
        self,
        image_paths: Sequence[str],
        mask_paths: Sequence[str],
        patch_size: int = 256,
        stride: int = 128,
        augment: bool = True,
        min_labeled_ratio: float = 0.05,
        min_valid_image_ratio: float = 0.25,
        channel_mean: Optional[Sequence[float]] = None,
        channel_std: Optional[Sequence[float]] = None,
        mask_overrides: Optional[Sequence[np.ndarray]] = None,
        aoi_geojson_path: Optional[str] = None,
    ) -> None:
        if len(image_paths) != len(mask_paths) or not image_paths:
            raise ValueError("image_paths and mask_paths must be non-empty and equal length")
        if mask_overrides is not None and len(mask_overrides) != len(mask_paths):
            raise ValueError("mask_overrides length must match mask_paths")

        self.patch_size = patch_size
        self.augment = augment
        self.transforms = get_train_transforms() if augment else None
        self.atmospheric_transforms = get_atmospheric_transforms() if augment else None
        self.channel_mean = list(channel_mean) if channel_mean is not None else None
        self.channel_std = list(channel_std) if channel_std is not None else None
        _aoi_path = Path(aoi_geojson_path) if aoi_geojson_path else _default_aoi_path()
        aoi_geom = _load_aoi_geometry(_aoi_path) if _aoi_path is not None and _aoi_path.is_file() else None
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
            msk_transform = None
            msk_crs = None
            if mask_overrides is not None:
                msk = np.asarray(mask_overrides[idx], dtype=np.uint8).copy()
            else:
                with rasterio.open(msk_p) as msrc:
                    msk = msrc.read(1).astype(np.uint8)
                    msk_transform, msk_crs = msrc.transform, msrc.crs
            # Migrate legacy 0-background pixels to IGNORE_INDEX=255.
            msk = np.where((msk >= 1) & (msk <= 7), msk, np.uint8(IGNORE_INDEX))
            # Enforce the real park boundary: labels outside the polygon are never trained on.
            if aoi_geom is not None and msk_transform is not None and msk_crs is not None:
                from rasterio.warp import transform_geom

                inside = rasterize(
                    [(transform_geom("EPSG:4326", msk_crs, aoi_geom.__geo_interface__), 1)],
                    out_shape=msk.shape,
                    transform=msk_transform,
                    fill=0,
                    dtype="uint8",
                )
                msk = np.where(inside > 0, msk, np.uint8(IGNORE_INDEX))

            _, h, w = img.shape
            if h < patch_size or w < patch_size:
                pad_h = max(0, patch_size - h)
                pad_w = max(0, patch_size - w)
                img = np.pad(img, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant")
                msk = np.pad(msk, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=IGNORE_INDEX)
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
                    if float(((patch_m >= 1) & (patch_m <= 7)).mean()) >= min_labeled_ratio:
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
                b4_j = hwc_aug[..., 2]
                b8_j = hwc_aug[..., 3]
                if np.any(np.abs(b8_j - b4_j) > 1e-4):
                    hwc_aug[..., 5] = np.clip((b8_j - b4_j) / (b8_j + b4_j + np.float32(1e-6)), -1.0, 1.0)
                else:
                    hwc_aug[..., 5] = np.clip(hwc_aug[..., 5], -1.0, 1.0)
            patch_img = np.transpose(hwc_aug, (2, 0, 1))

        if self.channel_mean is not None and self.channel_std is not None:
            patch_img = apply_channel_standardization(patch_img, self.channel_mean, self.channel_std)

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
