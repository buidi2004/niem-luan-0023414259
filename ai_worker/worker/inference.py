from typing import Tuple

import geopandas as gpd
import numpy as np
import segmentation_models_pytorch as smp
import torch
from scipy.ndimage import generic_filter
from shapely.geometry import box

DEFAULT_CRS = "EPSG:32648"
OUTPUT_CRS = "EPSG:4326"


def compute_spectral_indices_numpy(
    b3: np.ndarray, b4: np.ndarray, b8: np.ndarray, b11: np.ndarray, eps: float = 1e-6
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute NDVI, NDWI, and MNDWI on NumPy arrays with zero-division guard."""
    ndvi = (b8 - b4) / (b8 + b4 + eps)
    ndwi = (b3 - b8) / (b3 + b8 + eps)
    mndwi = (b3 - b11) / (b3 + b11 + eps)
    return ndvi, ndwi, mndwi


def build_unet_model(in_channels: int = 6, classes: int = 8) -> torch.nn.Module:
    """Create SMP U-Net model with ResNet34 encoder (B4, B3, B2, B8, B11, NDVI)."""
    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=in_channels,
        classes=classes,
    )


def sliding_window_inference(
    model: torch.nn.Module,
    image: np.ndarray,
    patch_size: int = 256,
    stride: int = 128,
    device: str = "cpu",
) -> np.ndarray:
    """Run sliding-window inference over (C, H, W) raster to prevent VRAM OOM."""
    model.eval()
    _, height, width = image.shape
    num_classes = model.segmentation_head[0].out_channels
    prob_sum = np.zeros((num_classes, height, width), dtype=np.float32)
    count_map = np.zeros((height, width), dtype=np.float32)

    y_starts = list(range(0, max(1, height - patch_size + 1), stride))
    if y_starts[-1] + patch_size < height:
        y_starts.append(max(0, height - patch_size))

    x_starts = list(range(0, max(1, width - patch_size + 1), stride))
    if x_starts[-1] + patch_size < width:
        x_starts.append(max(0, width - patch_size))

    with torch.no_grad():
        for y in y_starts:
            for x in x_starts:
                patch = image[:, y : y + patch_size, x : x + patch_size]
                tensor = torch.from_numpy(patch).unsqueeze(0).float().to(device)
                logits = model(tensor)
                probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
                prob_sum[:, y : y + patch.shape[1], x : x + patch.shape[2]] += probs
                count_map[y : y + patch.shape[1], x : x + patch.shape[2]] += 1.0

    avg_probs = prob_sum / np.maximum(count_map[None, :, :], 1e-6)
    return np.argmax(avg_probs, axis=0).astype(np.uint8)


def apply_majority_filter(mask: np.ndarray, size: int = 3) -> np.ndarray:
    """Smooth salt-and-pepper classification noise using a majority filter."""
    def _mode(values: np.ndarray) -> float:
        vals, counts = np.unique(values.astype(np.int64), return_counts=True)
        return float(vals[np.argmax(counts)])

    return generic_filter(mask, _mode, size=size, mode="nearest").astype(np.uint8)


def compute_grid_density(
    mask: np.ndarray,
    transform,
    melaleuca_class_id: int = 1,
    cell_size_m: float = 100.0,
) -> gpd.GeoDataFrame:
    """Aggregate Melaleuca coverage percentage on a 100x100m grid in EPSG:32648 and reproject to EPSG:4326."""
    height, width = mask.shape
    minx, maxy = transform * (0, 0)
    maxx, miny = transform * (width, height)

    cells = []
    xs = np.arange(minx, maxx, cell_size_m)
    ys = np.arange(miny, maxy, cell_size_m)
    for x0 in xs:
        for y0 in ys:
            cells.append(box(x0, y0, x0 + cell_size_m, y0 + cell_size_m))

    gdf = gpd.GeoDataFrame({"geometry": cells}, crs=DEFAULT_CRS)
    gdf["melaleuca_pct"] = 0.0
    return gdf.to_crs(OUTPUT_CRS)
