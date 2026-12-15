from __future__ import annotations

import ctypes
import glob
import logging
import os
from datetime import date
from pathlib import Path
from typing import List, Optional, Tuple

import geopandas as gpd
import numpy as np
try:
    import segmentation_models_pytorch as smp
except ImportError:  # light worker image: U-Net (PyTorch) unavailable, spectral fallback still runs
    smp = None
try:
    import torch
except ImportError:
    torch = None
from PIL import Image
from rasterio.transform import array_bounds
from rasterio.warp import Resampling, calculate_default_transform, reproject
from scipy.ndimage import uniform_filter
import shapely
from shapely.geometry import box

DEFAULT_CRS = "EPSG:32648"
OUTPUT_CRS = "EPSG:4326"
logger = logging.getLogger(__name__)

CLASS_PALETTE_RGBA = np.array(
    [
        [0, 0, 0, 0],        # 0: Background (transparent)
        [22, 163, 74, 225],  # 1: Rừng tràm (#16a34a)
        [250, 204, 21, 215], # 2: Cỏ / Lúa ma (#facc15)
        [205, 220, 57, 200], # 3: Đồng cỏ năng
        [233, 30, 99, 200],  # 4: Sen / Súng
        [2, 132, 199, 220],  # 5: Mặt nước (#0284c7)
        [141, 110, 99, 200], # 6: Đất trống / cháy
        [147, 51, 234, 225], # 7: Đê / Kênh / Công trình (#9333ea)
    ],
    dtype=np.uint8,
)

CLASS_PALETTE_4_RGBA = np.array(
    [
        [0, 0, 0, 0],        # 0: Background
        [22, 163, 74, 225],  # 1: Rừng tràm (#16a34a)
        [250, 204, 21, 215], # 2: Cỏ ngập nước (#facc15)
        [2, 132, 199, 220],  # 3: Mặt nước (#0284c7)
        [147, 51, 234, 225], # 4: Đất trống / Đê kênh (#9333ea)
    ],
    dtype=np.uint8,
)


CANONICAL_S2_BANDS = ("B2", "B3", "B4", "B8", "B11", "NDVI")
OPTICAL_SCALE = 10000.0


def compute_spectral_indices_numpy(
    b3: np.ndarray, b4: np.ndarray, b8: np.ndarray, b11: np.ndarray, eps: float = 1e-6
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute NDVI, NDWI, and MNDWI on NumPy arrays with zero-division guard."""
    ndvi = (b8 - b4) / (b8 + b4 + eps)
    ndwi = (b3 - b8) / (b3 + b8 + eps)
    mndwi = (b3 - b11) / (b3 + b11 + eps)
    return ndvi, ndwi, mndwi


def prepare_s2_model_input(
    image: np.ndarray,
    crs: Optional[object] = None,
    band_descriptions: Optional[Tuple[Optional[str], ...]] = None,
    expected_crs: str = DEFAULT_CRS,
) -> np.ndarray:
    """Single shared preprocessing pipeline for both train and inference:
    verifies CRS (EPSG:32648), band count/order [B2,B3,B4,B8,B11,NDVI], computes missing NDVI,
    and scales reflectance identically to [0, 1.5] + NDVI [-1, 1].
    """
    if crs is not None:
        from rasterio.crs import CRS

        if CRS.from_user_input(crs) != CRS.from_user_input(expected_crs):
            raise ValueError(f"Sai hệ tọa độ ảnh Sentinel-2: yêu cầu {expected_crs}, nhận {crs}.")

    if image.ndim != 3 or image.shape[0] < 5:
        raise ValueError(f"Cần ít nhất 5 kênh Sentinel-2 [B2, B3, B4, B8, B11], nhận shape {image.shape}.")

    src_arr = image
    if band_descriptions:
        norm_names = [str(d).strip().upper() if d else "" for d in band_descriptions]
        required = ("B2", "B3", "B4", "B8", "B11")
        if all(req in norm_names for req in required):
            idx_list = [norm_names.index(req) for req in required]
            if "NDVI" in norm_names:
                idx_list.append(norm_names.index("NDVI"))
            src_arr = image[idx_list]

    if src_arr.shape[0] == 5:
        b3 = src_arr[1].astype(np.float32, copy=False)
        b4 = src_arr[2].astype(np.float32, copy=False)
        b8 = src_arr[3].astype(np.float32, copy=False)
        b11 = src_arr[4].astype(np.float32, copy=False)
        ndvi, _, _ = compute_spectral_indices_numpy(b3, b4, b8, b11)
        out = np.concatenate(
            [src_arr[:5].astype(np.float32, copy=True), ndvi[None, ...].astype(np.float32)],
            axis=0,
        )
    else:
        out = src_arr[:6].astype(np.float32, copy=True)

    out[:5] = np.clip(out[:5] / OPTICAL_SCALE, 0.0, 1.5)
    out[5] = np.clip(out[5], -1.0, 1.0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def normalize_s2_channels(image: np.ndarray) -> np.ndarray:
    """Backward-compatible wrapper around canonical prepare_s2_model_input()."""
    return prepare_s2_model_input(image)


def build_unet_model(
    in_channels: int = 6,
    classes: int = 8,
    encoder_name: str = "resnet34",
) -> torch.nn.Module:
    """Create SMP U-Net model (default ResNet34 on B2, B3, B4, B8, B11, NDVI)."""
    if smp is None or torch is None:
        raise RuntimeError("PyTorch/segmentation-models chưa được cài trong image worker này (bản light).")
    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=None,
        in_channels=in_channels,
        classes=classes,
    )


_CUDA_DLLS_PRELOADED = False


def _preload_cuda_dlls() -> None:
    """Best-effort preload of pip-bundled CUDA 13 / cuDNN 9 / cuRAND libs for ONNX Runtime GPU."""
    global _CUDA_DLLS_PRELOADED
    if _CUDA_DLLS_PRELOADED:
        return
    _CUDA_DLLS_PRELOADED = True
    try:
        sp = os.path.dirname(os.path.dirname(torch.__file__))
        lib_dirs = glob.glob(os.path.join(sp, "nvidia", "*", "lib"))
        for d in lib_dirs:
            for pattern in ("libcudart.so*", "libcublasLt.so*", "libcublas.so*", "libcurand.so*", "libcudnn*.so*"):
                for so_path in sorted(glob.glob(os.path.join(d, pattern))):
                    try:
                        ctypes.CDLL(so_path, mode=getattr(ctypes, "RTLD_GLOBAL", 0))
                    except OSError:
                        pass
    except Exception:
        pass


class OnnxUnetWrapper:
    """Lightweight ONNX Runtime U-Net session wrapper (lower VRAM and faster GTX 1650 inference)."""

    is_onnx = True

    def __init__(self, session, provider_name: str, num_classes: int = 8) -> None:
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.output_name = session.get_outputs()[0].name
        self.provider_name = provider_name
        self.num_classes = num_classes

    def eval(self):
        return self

    def predict_batch(self, x_np: np.ndarray) -> np.ndarray:
        out = self.session.run([self.output_name], {self.input_name: np.ascontiguousarray(x_np, dtype=np.float32)})
        return out[0]


def load_onnx_model(onnx_path: str, device: str = "cpu") -> Optional[OnnxUnetWrapper]:
    """Load an ONNX U-Net model with CUDAExecutionProvider on GTX 1650 (or CPU fallback)."""
    if not os.path.isfile(onnx_path):
        return None
    try:
        import onnxruntime as ort
    except ImportError:
        return None

    use_cuda = str(device).startswith("cuda")
    if use_cuda:
        _preload_cuda_dlls()
        providers = [
            (
                "CUDAExecutionProvider",
                {
                    "device_id": 0,
                    "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": "HEURISTIC",
                },
            ),
            "CPUExecutionProvider",
        ]
    else:
        providers = ["CPUExecutionProvider"]

    sess_opts = ort.SessionOptions()
    sess_opts.enable_mem_pattern = True
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=providers)
    active = session.get_providers()
    active_provider = active[0] if active else "CPUExecutionProvider"
    out_shape = session.get_outputs()[0].shape
    num_classes = int(out_shape[1]) if len(out_shape) >= 2 and isinstance(out_shape[1], int) else 8
    logger.info("ĐÃ LOAD U-NET ONNX (%s) TỪ %s TRÊN %s", active_provider, onnx_path, device)
    wrapper = OnnxUnetWrapper(session=session, provider_name=active_provider, num_classes=num_classes)
    metrics_file = Path(onnx_path).with_suffix(".metrics.json")
    if metrics_file.is_file():
        try:
            import json

            meta = json.loads(metrics_file.read_text(encoding="utf-8"))
            wrapper._channel_mean = meta.get("channel_mean")
            wrapper._channel_std = meta.get("channel_std")
            wrapper._temperature = meta.get("temperature")
        except Exception:
            pass
    return wrapper


def get_model_runtime_label(model) -> str:
    if model is None:
        return "spectral_fallback"
    if getattr(model, "is_onnx", False):
        return "onnx_cuda" if "CUDA" in str(getattr(model, "provider_name", "")) else "onnx_cpu"
    return "pytorch_cuda" if any(p.is_cuda for p in model.parameters()) else "pytorch_cpu"


def load_model(
    weights_path: Optional[str],
    device: str = "cpu",
    prefer_onnx: bool = True,
):
    """Load ONNX Runtime U-Net if available/up-to-date, otherwise fall back cleanly to PyTorch .pt."""
    if not weights_path:
        return None

    w_path = Path(weights_path)
    if w_path.suffix.lower() == ".onnx":
        return load_onnx_model(str(w_path), device=device)

    if not w_path.is_file():
        return None

    if prefer_onnx and os.getenv("ENABLE_ONNX_INFERENCE", "1") != "0":
        onnx_companion = w_path.with_suffix(".onnx")
        if onnx_companion.is_file() and onnx_companion.stat().st_mtime >= w_path.stat().st_mtime:
            try:
                ort_model = load_onnx_model(str(onnx_companion), device=device)
                if ort_model is not None:
                    return ort_model
            except Exception as exc:
                logger.warning("Không thể load ONNX (%s), chuyển về PyTorch: %s", onnx_companion, exc)

    if torch is None:
        logger.warning("Bỏ qua trọng số PyTorch %s: torch không có trong image worker này, dùng ONNX/fallback.", w_path)
        return None
    obj = torch.load(str(w_path), map_location=device, weights_only=False)
    if isinstance(obj, dict):
        state_dict = obj.get("state_dict") or obj.get("model_state_dict") or obj
        encoder_name = str(obj.get("encoder_name") or os.getenv("MODEL_ENCODER", "resnet34"))
        in_channels = int(obj.get("in_channels", 6))
        classes = int(obj.get("classes", 8))
        model = build_unet_model(
            in_channels=in_channels,
            classes=classes,
            encoder_name=encoder_name,
        )
        if any(k.startswith("segmentation_head.1.") for k in state_dict):
            model.segmentation_head = torch.nn.Sequential(
                torch.nn.Dropout2d(p=0.0), model.segmentation_head
            )
        model.load_state_dict(state_dict)
        model._channel_mean = obj.get("channel_mean")
        model._channel_std = obj.get("channel_std")
        model._temperature = obj.get("temperature")
    else:
        encoder_name = "custom"
        model = obj

    logger.info("ĐÃ LOAD THÀNH CÔNG TRỌNG SỐ U-NET (%s) TỪ %s TRÊN %s", encoder_name, weights_path, device)
    return model.to(device).eval()


def _build_gaussian_weight_map(patch_size: int = 256, sigma_ratio: float = 0.4) -> np.ndarray:
    """Create smooth 2D Gaussian importance map centered at 1.0 to eliminate tile seam lines."""
    coords = np.linspace(-1.0, 1.0, patch_size, dtype=np.float32)
    g1d = np.exp(-0.5 * (coords / sigma_ratio) ** 2).astype(np.float32)
    g2d = np.outer(g1d, g1d).astype(np.float32)
    g2d /= max(1e-6, float(g2d.max()))
    return np.maximum(g2d, 0.02)


def _softmax_probs_from_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = max(0.05, float(temperature))
    if logits.shape[1] > 1:
        logits = logits.copy()
        logits[:, 0, :, :] = -9999.0
    logits_scaled = logits / t
    logits_shift = logits_scaled - np.max(logits_scaled, axis=1, keepdims=True)
    exp_arr = np.exp(np.clip(logits_shift, -50.0, 50.0))
    return (exp_arr / np.maximum(np.sum(exp_arr, axis=1, keepdims=True), 1e-8)).astype(np.float32)


def _forward_logits_batch(model, batch_np: np.ndarray, device: str) -> np.ndarray:
    if getattr(model, "is_onnx", False):
        return model.predict_batch(batch_np)
    tensor = torch.from_numpy(np.ascontiguousarray(batch_np)).float().to(device)
    with torch.no_grad():
        return model(tensor).detach().cpu().numpy()


def sliding_window_inference(
    model,
    image: np.ndarray,
    patch_size: int = 256,
    stride: int = 128,
    device: str = "cpu",
    use_tta: bool = True,
    use_gaussian: bool = True,
    return_probs: bool = False,
):
    """Run overlapping sliding-window inference with 4-view TTA and 2D Gaussian blending (ONNX/PyTorch)."""
    if hasattr(model, "eval"):
        model.eval()
    channels, height, width = image.shape
    if getattr(model, "is_onnx", False):
        num_classes = int(model.num_classes)
    else:
        conv_layers = [m for m in model.segmentation_head.modules() if isinstance(m, torch.nn.Conv2d)]
        num_classes = int(conv_layers[-1].out_channels) if conv_layers else 8
    prob_sum = np.zeros((num_classes, height, width), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)
    weight_window = (
        _build_gaussian_weight_map(patch_size)
        if use_gaussian
        else np.ones((patch_size, patch_size), dtype=np.float32)
    )

    y_starts = list(range(0, max(1, height - patch_size + 1), stride))
    if y_starts[-1] + patch_size < height:
        y_starts.append(max(0, height - patch_size))

    x_starts = list(range(0, max(1, width - patch_size + 1), stride))
    if x_starts[-1] + patch_size < width:
        x_starts.append(max(0, width - patch_size))

    is_cuda = str(device).startswith("cuda")
    chunk_size = 8 if is_cuda else 2
    temperature = float(getattr(model, "_temperature", None) or 1.0)
    windows = []
    for y in y_starts:
        for x in x_starts:
            patch = image[:, y : y + patch_size, x : x + patch_size]
            ph, pw = patch.shape[1], patch.shape[2]
            if ph < patch_size or pw < patch_size:
                patch_in = np.pad(
                    patch,
                    ((0, 0), (0, patch_size - ph), (0, patch_size - pw)),
                    mode="edge",
                )
            else:
                patch_in = patch
            windows.append((y, x, ph, pw, patch_in))

    def _accumulate_chunk(chunk):
        if use_tta:
            views = []
            for _, _, _, _, p_in in chunk:
                views.extend(
                    [
                        p_in,
                        p_in[:, :, ::-1],
                        p_in[:, ::-1, :],
                        np.rot90(p_in, k=1, axes=(1, 2)),
                    ]
                )
            batch_in = np.stack(views, axis=0)
            logits_b = _forward_logits_batch(model, batch_in, device)
            probs_b = _softmax_probs_from_logits(logits_b, temperature=temperature)
            probs_b = probs_b.reshape(len(chunk), 4, num_classes, patch_size, patch_size)
            for idx_w, (y, x, ph, pw, _) in enumerate(chunk):
                p4 = probs_b[idx_w]
                probs_avg = 0.25 * (
                    p4[0]
                    + p4[1, :, :, ::-1]
                    + p4[2, :, ::-1, :]
                    + np.rot90(p4[3], k=-1, axes=(1, 2))
                )
                probs = probs_avg[:, :ph, :pw]
                w_sub = weight_window[:ph, :pw]
                prob_sum[:, y : y + ph, x : x + pw] += probs * w_sub[None, :, :]
                weight_sum[y : y + ph, x : x + pw] += w_sub
        else:
            batch_in = np.stack([item[4] for item in chunk], axis=0)
            logits_b = _forward_logits_batch(model, batch_in, device)
            probs_b = _softmax_probs_from_logits(logits_b, temperature=temperature)
            for idx_w, (y, x, ph, pw, _) in enumerate(chunk):
                probs = probs_b[idx_w, :, :ph, :pw]
                w_sub = weight_window[:ph, :pw]
                prob_sum[:, y : y + ph, x : x + pw] += probs * w_sub[None, :, :]
                weight_sum[y : y + ph, x : x + pw] += w_sub

    for start_idx in range(0, len(windows), chunk_size):
        chunk = windows[start_idx : start_idx + chunk_size]
        try:
            _accumulate_chunk(chunk)
        except Exception as exc:
            if len(chunk) > 1 and is_cuda:
                logger.warning("Chunk CUDA batch (%d) fallback sang từng patch: %s", len(chunk), exc)
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                for single in chunk:
                    _accumulate_chunk([single])
            else:
                raise

    if is_cuda and not getattr(model, "is_onnx", False):
        torch.cuda.empty_cache()

    avg_probs = prob_sum / np.maximum(weight_sum[None, :, :], 1e-6)
    if num_classes == 4:
        # 0-based 4-class model: 0->1 (Rừng tràm), 1->2 (Cỏ ngập nước), 2->3 (Mặt nước), 3->4 (Đất trống / Đê kênh)
        mask = (1 + np.argmax(avg_probs, axis=0)).astype(np.uint8)
    else:
        # 1-based model (classes 5 or 8): channel 0 is untrained background; suppress it so valid pixels stay in 1..4 / 1..7
        cls_probs = avg_probs.copy()
        cls_probs[0] = -1.0
        mask = np.argmax(cls_probs, axis=0).astype(np.uint8)
    if return_probs:
        return mask, avg_probs
    return mask


def fast_majority_filter(mask: np.ndarray, size: int = 3) -> np.ndarray:
    """Smooth salt-and-pepper classification noise via per-class uniform filtering."""
    classes = np.unique(mask)
    if len(classes) <= 1:
        return mask.astype(np.uint8)

    scores = np.stack(
        [uniform_filter((mask == c).astype(np.float32), size=size, mode="nearest") for c in classes],
        axis=0,
    )
    return classes[np.argmax(scores, axis=0)].astype(np.uint8)


def apply_majority_filter(mask: np.ndarray, size: int = 3) -> np.ndarray:
    """Backward-compatible wrapper for fast_majority_filter."""
    return fast_majority_filter(mask, size=size)


def is_flood_season(start_date: str, end_date: str) -> bool:
    """Return True if the date window overlaps Tram Chim flood season (Aug-Nov)."""
    d0 = date.fromisoformat(start_date)
    d1 = date.fromisoformat(end_date)
    if d1 < d0:
        return False

    cur_year, cur_month = d0.year, d0.month
    while (cur_year, cur_month) <= (d1.year, d1.month):
        if 8 <= cur_month <= 11:
            return True
        if cur_month == 12:
            cur_year += 1
            cur_month = 1
        else:
            cur_month += 1
    return False


def apply_phenology_postprocessing(
    mask: np.ndarray,
    ndvi: np.ndarray,
    mndwi: np.ndarray,
    flood_season: bool = False,
    melaleuca_class_id: int = 1,
    water_class_id: int = 5,
) -> Tuple[np.ndarray, int]:
    """During flood season (Aug-Nov), reclassify mixed flooded canopies as flooded Melaleuca."""
    if not flood_season:
        return mask.copy(), 0

    updated = mask.copy()
    water_with_canopy = (updated == water_class_id) & (ndvi > 0.3)
    flooded_fallback = (updated == 0) & (mndwi > 0.0) & (ndvi > 0.3)
    recovered = water_with_canopy | flooded_fallback
    updated[recovered] = melaleuca_class_id
    return updated, int(recovered.sum())


def classify(
    data: np.ndarray,
    model: Optional[torch.nn.Module],
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Classify (7, H, W) [B2, B3, B4, B8, B11, NDVI, MNDWI] stack using U-Net or 7-class spectral rules."""
    if data.shape[0] < 5:
        raise ValueError(f"Expected >= 5 Sentinel-2 channels [B2,B3,B4,B8,B11,...], got shape {data.shape}")
    if data.shape[0] == 5:
        ndvi_c, _, mndwi_c = compute_spectral_indices_numpy(data[1], data[2], data[3], data[4])
        data = np.concatenate([data, ndvi_c[None, ...], mndwi_c[None, ...]], axis=0)
    elif data.shape[0] == 6:
        _, _, mndwi_c = compute_spectral_indices_numpy(data[1], data[2], data[3], data[4])
        data = np.concatenate([data, mndwi_c[None, ...]], axis=0)

    valid = np.isfinite(data).all(axis=0) & (data[:5].sum(axis=0) > 0)
    if model is not None:
        x = prepare_s2_model_input(data[:6])
        c_mean = getattr(model, "_channel_mean", None)
        c_std = getattr(model, "_channel_std", None)
        if c_mean is not None and c_std is not None:
            m_arr = np.asarray(c_mean, dtype=np.float32).reshape(-1, 1, 1)
            s_arr = np.maximum(np.asarray(c_std, dtype=np.float32).reshape(-1, 1, 1), np.float32(1e-6))
            x = ((x - m_arr) / s_arr).astype(np.float32, copy=False)
        mask = sliding_window_inference(model, x, patch_size=256, stride=128, device=device)
        method = "unet"
    else:
        b2 = np.where(valid, data[0], 0.0)
        b3 = np.where(valid, data[1], 0.0)
        b4 = np.where(valid, data[2], 0.0)
        b8 = np.where(valid, data[3], 0.0)
        b11 = np.where(valid, data[4], 0.0)
        ndvi = np.where(valid, data[5], 0.0)
        mndwi = np.where(valid, data[6], 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            ndwi = np.where(valid, (b3 - b8) / (b3 + b8 + 1e-6), 0.0)
            ndmi = np.where(valid, (b8 - b11) / (b8 + b11 + 1e-6), 0.0)

        mask = np.zeros(ndvi.shape, dtype=np.uint8)
        # 5: Mặt nước / kênh rạch
        water = ((mndwi > -0.10) & (ndvi < 0.30)) | ((ndwi > -0.05) & (ndvi < 0.25))
        # 4: Sen / súng / thủy sinh ngập nông
        aquatic = (~water) & (ndvi >= 0.22) & (ndvi < 0.58) & (mndwi >= -0.25) & (mndwi <= 0.05)
        # 1: Rừng tràm (tán cây sẫm B3/B4 thấp, NIR trung bình B8 1100..2850, NDVI>=0.44, NDMI>-0.05)
        melaleuca = (
            (~water)
            & (~aquatic)
            & (ndvi >= 0.44)
            & (mndwi < -0.25)
            & (b3 <= 680.0)
            & (b4 <= 720.0)
            & (b8 >= 1100.0)
            & (b8 <= 2850.0)
            & (ndmi > -0.05)
        )
        # 2: Cỏ / lúa ma / lúa xanh tươi (NIR cao hoặc tán sáng)
        lush_grass = (~water) & (~aquatic) & (~melaleuca) & (ndvi >= 0.50) & (mndwi < -0.10)
        # 3: Đồng cỏ năng
        sedge = (~water) & (~aquatic) & (~melaleuca) & (~lush_grass) & (ndvi >= 0.24)
        # 7: Đê / lộ giao thông / công trình phản xạ sáng
        dyke = (~water) & (~aquatic) & (~melaleuca) & (~lush_grass) & (~sedge) & (
            (b2 >= 750.0) | (b4 >= 1100.0)
        )
        # 6: Đất trống / đất cháy
        bare = (~water) & (~aquatic) & (~melaleuca) & (~lush_grass) & (~sedge) & (~dyke)

        mask[bare] = 6
        mask[dyke] = 7
        mask[sedge] = 3
        mask[lush_grass] = 2
        mask[melaleuca] = 1
        mask[aquatic] = 4
        mask[water] = 5
        method = "ndvi_threshold_fallback"

    mask[~valid] = 0
    return mask, valid, method


def classify_with_probs(
    data: np.ndarray,
    model: Optional[torch.nn.Module],
    device: str = "cpu",
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, str]:
    """Classify raster stack and also return U-Net class probabilities (C, H, W) when a model is active."""
    if model is not None:
        valid = np.isfinite(data[:5]).all(axis=0) & (data[:5].sum(axis=0) > 0)
        x = prepare_s2_model_input(data[:6])
        c_mean = getattr(model, "_channel_mean", None)
        c_std = getattr(model, "_channel_std", None)
        if c_mean is not None and c_std is not None:
            m_arr = np.asarray(c_mean, dtype=np.float32).reshape(-1, 1, 1)
            s_arr = np.maximum(np.asarray(c_std, dtype=np.float32).reshape(-1, 1, 1), np.float32(1e-6))
            x = ((x - m_arr) / s_arr).astype(np.float32, copy=False)
        mask, probs = sliding_window_inference(
            model, x, patch_size=256, stride=128, device=device, return_probs=True
        )
        mask[~valid] = 0
        return mask, probs, valid, "unet"
    mask, valid, method = classify(data, None, device=device)
    return mask, None, valid, method


def classify_s1(s1_data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, str]:
    """Classify (2, H, W) Sentinel-1 GRD [VV, VH] dB stack during cloudy flood season."""
    valid = np.isfinite(s1_data).all(axis=0) & (s1_data[0] > -999.0) & (s1_data[1] > -999.0)
    mask = ((s1_data[1] >= -17.5) & (s1_data[0] >= -13.0)).astype(np.uint8)
    mask[~valid] = 0
    return mask, valid, "s1_sar_flood_fallback"


def classify_density_4level(pct: float) -> str:
    """Classify 100m coverage % into 4 standard levels (<25%, 25-50%, 50-75%, >=75%)."""
    if pct < 25.0:
        return "Rất thấp"
    if pct < 50.0:
        return "Trung bình"
    if pct < 75.0:
        return "Cao"
    return "Rất cao"


def _extract_class_probs(
    probs: np.ndarray,
    melaleuca_class_id: int = 1,
    grass_class_ids: Tuple[int, ...] = (2, 3),
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (P(Melaleuca), P(Wetland Grass)) 2D arrays from (C, H, W) softmax probabilities."""
    c_count = int(probs.shape[0])
    if c_count == 4:
        # 4-class U-Net outputs 0-based channels: 0->1 (Melaleuca), 1->2 (Grass), 2->3 (Water), 3->4 (Bare/Dike)
        mel_p = np.asarray(probs[0], dtype=np.float32)
        grass_p = np.asarray(probs[1], dtype=np.float32)
    else:
        mel_idx = min(max(0, int(melaleuca_class_id)), c_count - 1)
        mel_p = np.asarray(probs[mel_idx], dtype=np.float32)
        valid_g = [int(i) for i in grass_class_ids if 0 <= int(i) < c_count]
        grass_p = np.asarray(probs[valid_g].sum(axis=0), dtype=np.float32) if valid_g else np.zeros_like(mel_p)
    return mel_p, grass_p


def refine_water_vs_dike(
    pred_mask: np.ndarray,
    mndwi: np.ndarray,
    vv: np.ndarray,
    bsi: np.ndarray,
    mndwi_thr: float = -0.10,
    vv_thr: float = -15.5,
    bsi_thr: float = 0.08,
) -> Tuple[np.ndarray, int]:
    """Refine Water (3) vs Bare/Dike (4) pixels without touching Melaleuca (1) or Grass (2).

    Promotes mixed 10 m canal/dike pixels to Water (3) when MNDWI > -0.10 or (VV < -15.5 dB and BSI < 0.08).
    """
    out = pred_mask.copy()
    water_or_dike = (out == 3) | (out == 4)
    promote_water = water_or_dike & (out == 4) & (
        (mndwi > mndwi_thr) | ((vv < vv_thr) & (bsi < bsi_thr))
    )
    out[promote_water] = 3
    return out, int(promote_water.sum())


def compute_grid_density(
    mask: np.ndarray,
    valid: np.ndarray,
    transform,
    melaleuca_class_id: int = 1,
    grass_class_ids: Tuple[int, ...] = (2, 3),
    cell_size_m: float = 100.0,
    pixel_size_m: float = 10.0,
    aoi_mask: Optional[np.ndarray] = None,
    min_aoi_fraction: float = 0.25,
    probs: Optional[np.ndarray] = None,
) -> gpd.GeoDataFrame:
    """Aggregate hard & sub-pixel soft Melaleuca/grass coverage % on a grid in EPSG:32648, handling AOI boundary cells >=25%."""
    k = int(round(cell_size_m / pixel_size_m))
    height, width = mask.shape
    rows, cols = height // k, width // k
    empty_cols = [
        "melaleuca_pct",
        "soft_density_pct",
        "density_class",
        "melaleuca_level4",
        "wetland_grass_pct",
        "soft_grass_density_pct",
        "grass_density_class",
        "grid_size_m",
        "geometry",
    ]
    if rows == 0 or cols == 0:
        return gpd.GeoDataFrame(columns=empty_cols, geometry="geometry", crs=OUTPUT_CRS)

    h_crop, w_crop = rows * k, cols * k
    eff_valid = np.asarray(valid[:h_crop, :w_crop], dtype=bool)
    if aoi_mask is not None:
        eff_valid = eff_valid & np.asarray(aoi_mask[:h_crop, :w_crop], dtype=bool)
    m_crop = mask[:h_crop, :w_crop]
    mel = ((m_crop == melaleuca_class_id) & eff_valid).reshape(rows, k, cols, k).sum(axis=(1, 3))
    grass_mask = np.isin(m_crop, grass_class_ids) & eff_valid
    grass = grass_mask.reshape(rows, k, cols, k).sum(axis=(1, 3))
    tot = eff_valid.astype(np.int64).reshape(rows, k, cols, k).sum(axis=(1, 3))

    if probs is not None and probs.shape[1:] == mask.shape:
        mel_p, grass_p = _extract_class_probs(probs, melaleuca_class_id=melaleuca_class_id, grass_class_ids=grass_class_ids)
        mel_p_sum = np.where(eff_valid, mel_p[:h_crop, :w_crop], 0.0).reshape(rows, k, cols, k).sum(axis=(1, 3))
        grass_p_sum = np.where(eff_valid, grass_p[:h_crop, :w_crop], 0.0).reshape(rows, k, cols, k).sum(axis=(1, 3))
        # Filter ghost noise cells: require >=8% hard Melaleuca pixels or >=20% sub-pixel probability
        has_mel = (mel >= np.maximum(1, np.round(0.08 * tot))) | (mel_p_sum >= 0.20 * tot)
    else:
        mel_p_sum = None
        grass_p_sum = None
        has_mel = mel > 0

    min_aoi_px = int(round((k * k) * float(min_aoi_fraction))) if aoi_mask is not None else 1
    keep_i, keep_j = np.where((tot >= max(1, min_aoi_px)) & has_mel)
    if len(keep_i) == 0:
        return gpd.GeoDataFrame(columns=empty_cols, geometry="geometry", crs=OUTPUT_CRS)

    pcts = np.round((mel[keep_i, keep_j] / tot[keep_i, keep_j]) * 100.0, 2)
    grass_pcts = np.round((grass[keep_i, keep_j] / tot[keep_i, keep_j]) * 100.0, 2)
    if mel_p_sum is not None:
        soft_pcts = np.round((mel_p_sum[keep_i, keep_j] / tot[keep_i, keep_j]) * 100.0, 2)
        soft_grass_pcts = np.round((grass_p_sum[keep_i, keep_j] / tot[keep_i, keep_j]) * 100.0, 2)
        # Blended hard + sub-pixel density removes bimodal 0/100 jumping
        eff_pcts = np.round(0.5 * pcts + 0.5 * soft_pcts, 2)
    else:
        soft_pcts = pcts
        soft_grass_pcts = grass_pcts
        eff_pcts = pcts
    density_classes = [
        "Thưa" if pct < 30.0 else ("Trung bình" if pct < 60.0 else "Dày")
        for pct in eff_pcts
    ]
    mel_level4 = [classify_density_4level(float(pct)) for pct in eff_pcts]
    grass_level4 = [classify_density_4level(float(gp)) for gp in grass_pcts]

    x0 = transform.c + keep_j.astype(np.float64) * cell_size_m
    y1 = transform.f - keep_i.astype(np.float64) * cell_size_m
    geoms = shapely.box(x0, y1 - cell_size_m, x0 + cell_size_m, y1)

    gdf = gpd.GeoDataFrame(
        {
            "melaleuca_pct": pcts.astype(float),
            "soft_density_pct": soft_pcts.astype(float),
            "density_class": density_classes,
            "melaleuca_level4": mel_level4,
            "wetland_grass_pct": grass_pcts.astype(float),
            "soft_grass_density_pct": soft_grass_pcts.astype(float),
            "grass_density_class": grass_level4,
            "grid_size_m": int(round(cell_size_m)),
            "geometry": geoms,
        },
        crs=DEFAULT_CRS,
    )
    return gdf.to_crs(OUTPUT_CRS)


def compute_wetland_grass_grid_density(
    mask: np.ndarray,
    valid: np.ndarray,
    transform,
    grass_class_ids: Tuple[int, ...] = (2, 3),
    melaleuca_class_id: int = 1,
    cell_size_m: float = 100.0,
    pixel_size_m: float = 10.0,
    aoi_mask: Optional[np.ndarray] = None,
    min_aoi_fraction: float = 0.25,
    probs: Optional[np.ndarray] = None,
) -> gpd.GeoDataFrame:
    """Aggregate hard & sub-pixel soft wetland grass coverage % on a grid in EPSG:32648."""
    k = int(round(cell_size_m / pixel_size_m))
    height, width = mask.shape
    rows, cols = height // k, width // k
    empty_cols = [
        "wetland_grass_pct",
        "soft_density_pct",
        "grass_density_class",
        "melaleuca_pct",
        "soft_melaleuca_pct",
        "grid_size_m",
        "geometry",
    ]
    if rows == 0 or cols == 0:
        return gpd.GeoDataFrame(columns=empty_cols, geometry="geometry", crs=OUTPUT_CRS)

    h_crop, w_crop = rows * k, cols * k
    eff_valid = np.asarray(valid[:h_crop, :w_crop], dtype=bool)
    if aoi_mask is not None:
        eff_valid = eff_valid & np.asarray(aoi_mask[:h_crop, :w_crop], dtype=bool)
    m_crop = mask[:h_crop, :w_crop]
    grass = (np.isin(m_crop, grass_class_ids) & eff_valid).reshape(rows, k, cols, k).sum(axis=(1, 3))
    mel = ((m_crop == melaleuca_class_id) & eff_valid).reshape(rows, k, cols, k).sum(axis=(1, 3))
    tot = eff_valid.astype(np.int64).reshape(rows, k, cols, k).sum(axis=(1, 3))

    if probs is not None and probs.shape[1:] == mask.shape:
        mel_p, grass_p = _extract_class_probs(probs, melaleuca_class_id=melaleuca_class_id, grass_class_ids=grass_class_ids)
        grass_p_sum = np.where(eff_valid, grass_p[:h_crop, :w_crop], 0.0).reshape(rows, k, cols, k).sum(axis=(1, 3))
        mel_p_sum = np.where(eff_valid, mel_p[:h_crop, :w_crop], 0.0).reshape(rows, k, cols, k).sum(axis=(1, 3))
        has_grass = (grass > 0) | (grass_p_sum >= 0.05 * tot)
    else:
        grass_p_sum = None
        mel_p_sum = None
        has_grass = grass > 0

    min_aoi_px = int(round((k * k) * float(min_aoi_fraction))) if aoi_mask is not None else 1
    keep_i, keep_j = np.where((tot >= max(1, min_aoi_px)) & has_grass)
    if len(keep_i) == 0:
        return gpd.GeoDataFrame(columns=empty_cols, geometry="geometry", crs=OUTPUT_CRS)

    grass_pcts = np.round((grass[keep_i, keep_j] / tot[keep_i, keep_j]) * 100.0, 2)
    mel_pcts = np.round((mel[keep_i, keep_j] / tot[keep_i, keep_j]) * 100.0, 2)
    if grass_p_sum is not None:
        soft_grass_pcts = np.round((grass_p_sum[keep_i, keep_j] / tot[keep_i, keep_j]) * 100.0, 2)
        soft_mel_pcts = np.round((mel_p_sum[keep_i, keep_j] / tot[keep_i, keep_j]) * 100.0, 2)
    else:
        soft_grass_pcts = grass_pcts
        soft_mel_pcts = mel_pcts
    grass_classes = [classify_density_4level(float(gp)) for gp in grass_pcts]

    x0 = transform.c + keep_j.astype(np.float64) * cell_size_m
    y1 = transform.f - keep_i.astype(np.float64) * cell_size_m
    geoms = shapely.box(x0, y1 - cell_size_m, x0 + cell_size_m, y1)

    gdf = gpd.GeoDataFrame(
        {
            "wetland_grass_pct": grass_pcts.astype(float),
            "soft_density_pct": soft_grass_pcts.astype(float),
            "grass_density_class": grass_classes,
            "melaleuca_pct": mel_pcts.astype(float),
            "soft_melaleuca_pct": soft_mel_pcts.astype(float),
            "grid_size_m": int(round(cell_size_m)),
            "geometry": geoms,
        },
        crs=DEFAULT_CRS,
    )
    return gdf.to_crs(OUTPUT_CRS)


def write_geojson_fast(gdf: gpd.GeoDataFrame, out_path: str | Path) -> None:
    """Write GeoDataFrame to GeoJSON using pyogrio C++ engine when available."""
    try:
        gdf.to_file(out_path, driver="GeoJSON", engine="pyogrio")
    except Exception:
        gdf.to_file(out_path, driver="GeoJSON")


def export_smoothed_landcover_geojson(
    mask: np.ndarray,
    valid: np.ndarray,
    transform,
    class_mapping: Dict[int, str],
    out_path: str,
    smooth_contours: bool = True,
) -> None:
    """Export 10m classification mask as GeoJSON polygons using vectorized topology-preserving simplification."""
    from rasterio.features import shapes as _raster_shapes
    from shapely.geometry import shape as _to_shape

    mask_u8 = np.where(valid & (mask > 0) & (mask != 255), mask, 0).astype(np.uint8)
    geoms = []
    cids = []
    for geom_dict, val in _raster_shapes(mask_u8, mask=mask_u8 > 0, transform=transform):
        cid = int(val)
        if cid not in class_mapping:
            continue
        geoms.append(_to_shape(geom_dict))
        cids.append(cid)

    if not geoms:
        Path(out_path).write_text('{"type": "FeatureCollection", "features": []}', encoding="utf-8")
        return

    arr_g = np.array(geoms, dtype=object)
    areas = shapely.area(arr_g)
    keep = (~shapely.is_empty(arr_g)) & (areas > 0)
    if not np.any(keep):
        Path(out_path).write_text('{"type": "FeatureCollection", "features": []}', encoding="utf-8")
        return

    arr_g = arr_g[keep]
    areas = areas[keep]
    cids_arr = np.asarray(cids, dtype=np.int32)[keep]

    if smooth_contours:
        big = areas >= 300.0
        if np.any(big):
            simp = shapely.simplify(arr_g[big], 4.5, preserve_topology=True)
            ok_simp = (~shapely.is_empty(simp)) & (shapely.area(simp) > 0)
            arr_g[big] = np.where(ok_simp, simp, arr_g[big])

    gdf = gpd.GeoDataFrame(
        {
            "class_id": cids_arr.tolist(),
            "class_name": [class_mapping[int(c)] for c in cids_arr],
            "area_ha": np.round(areas / 10000.0, 4).tolist(),
            "smoothed": bool(smooth_contours),
            "geometry": arr_g,
        },
        crs=DEFAULT_CRS,
    ).to_crs(OUTPUT_CRS)
    write_geojson_fast(gdf, out_path)


def save_rgba_overlay_png(
    rgba: np.ndarray,
    transform,
    out_png_path: str,
) -> List[float]:
    """Reproject a (H, W, 4) uint8 RGBA raster from EPSG:32648 to EPSG:4326 cleanly using nearest-neighbor."""
    height, width = rgba.shape[:2]
    minx, miny, maxx, maxy = array_bounds(height, width, transform)
    dst_transform, dst_width, dst_height = calculate_default_transform(
        DEFAULT_CRS, OUTPUT_CRS, width, height, minx, miny, maxx, maxy
    )
    src_bands = np.ascontiguousarray(np.transpose(rgba, (2, 0, 1)), dtype=np.uint8)
    dst_bands = np.zeros((4, dst_height, dst_width), dtype=np.uint8)
    reproject(
        source=src_bands,
        destination=dst_bands,
        src_transform=transform,
        src_crs=DEFAULT_CRS,
        dst_transform=dst_transform,
        dst_crs=OUTPUT_CRS,
        resampling=Resampling.nearest,
    )
    dst_rgba = np.ascontiguousarray(np.transpose(dst_bands, (1, 2, 0)), dtype=np.uint8)
    Image.fromarray(dst_rgba, mode="RGBA").save(out_png_path, format="PNG")
    west, south, east, north = array_bounds(dst_height, dst_width, dst_transform)
    return [round(float(west), 6), round(float(south), 6), round(float(east), 6), round(float(north), 6)]


def save_classification_preview(
    mask: np.ndarray,
    transform,
    out_png_path: str,
) -> List[float]:
    """Reproject uint8 mask to EPSG:4326 and write transparent RGBA preview PNG."""
    valid_vals = mask[mask != 255]
    use_4 = valid_vals.size > 0 and int(valid_vals.max()) <= 4
    palette = CLASS_PALETTE_4_RGBA if use_4 else CLASS_PALETTE_RGBA
    rgba = palette[np.clip(mask, 0, len(palette) - 1)]
    return save_rgba_overlay_png(rgba, transform, out_png_path)
