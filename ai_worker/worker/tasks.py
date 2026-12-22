import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path

_APP_ROOT = str(Path(__file__).resolve().parents[1])
if _APP_ROOT not in sys.path:
    sys.path.insert(0, _APP_ROOT)

import numpy as np
import rasterio
import redis

try:
    import torch
except ImportError:  # light worker image: spectral/ONNX fallback paths must still run
    torch = None


WORKER_GPU_REDIS_KEY = "tramchim:worker_gpu_info"
_GPU_NAME_CACHE = None


def _is_cuda_available() -> bool:
    return bool(torch is not None and torch.cuda.is_available())


def _get_gpu_name():
    """Return cached CUDA GPU device name when available."""
    global _GPU_NAME_CACHE
    if not _is_cuda_available():
        return None
    if _GPU_NAME_CACHE is None:
        try:
            _GPU_NAME_CACHE = str(torch.cuda.get_device_name(0))
        except Exception:
            _GPU_NAME_CACHE = "CUDA GPU"
    return _GPU_NAME_CACHE

from worker.celery_app import celery_app
from worker.db import update_task
from worker.gee_pipeline import (
    apply_aoi_mask,
    aoi_utm_grid,
    check_gee_scene_counts,
    download_composite_array,
    expand_context_grid,
    get_sentinel1_composite,
    get_sentinel2_composite,
    init_gee,
    rasterize_aoi_mask,
)
from worker.geo_utils import (
    CLASS_MAPPING,
    auto_cluster_region_from_raster,
    compute_pair_transition_hotspots,
    compute_train_dataset_stats,
    diagnose_label_spectral_consistency,
    export_active_learning_overlays,
    inspect_label_geometry,
    magic_wand_region_grow,
    prelabel_region_from_raster,
    repair_and_filter_label_vector,
    validate_label_vector,
    vector_to_mask,
)
from worker.inference import (
    DEFAULT_CRS,
    apply_phenology_postprocessing,
    classify,
    classify_s1,
    classify_with_probs,
    compute_grid_density,
    compute_wetland_grass_grid_density,
    export_smoothed_landcover_geojson,
    fast_majority_filter,
    get_model_runtime_label,
    is_flood_season,
    load_model,
    refine_water_vs_dike,
    save_classification_preview,
    write_geojson_fast,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL_WEIGHTS_PATH = "/app/data/models/unet_resnet34.pt"
_MODEL_CACHE = {"key": None, "model": None}
_REDIS_CLIENT = None
TRAIN_WS_CHANNEL_PREFIX = "tramchim:train_ws:"
TRAIN_STATE_KEY_PREFIX = "tramchim:train_state:"
TRAIN_STOP_KEY_PREFIX = "tramchim:train_stop:"
TASK_WS_CHANNEL_PREFIX = "tramchim:task_ws:"
TASK_STATE_KEY_PREFIX = "tramchim:task_state:"
SYSTEM_WS_CHANNEL = "tramchim:system_ws"


def _get_redis():
    global _REDIS_CLIENT
    if _REDIS_CLIENT is None:
        _REDIS_CLIENT = redis.from_url(os.getenv("REDIS_URL", "redis://redis:6379/0"), decode_responses=True)
    return _REDIS_CLIENT


def _publish_worker_gpu_info():
    """Publish worker CUDA/GPU availability to Redis for /api/system/status."""
    cuda_ok = _is_cuda_available()
    gpu_name = _get_gpu_name() if cuda_ok else None
    payload = {
        "cuda_available": bool(cuda_ok),
        "gpu_name": gpu_name,
        "torch_cuda": getattr(getattr(torch, "version", None), "cuda", None) if torch is not None else None,
    }
    try:
        _get_redis().setex(WORKER_GPU_REDIS_KEY, 86400, json.dumps(payload, ensure_ascii=False))
    except Exception:
        pass
    return payload


try:
    from celery.signals import worker_process_init as _worker_process_init

    @_worker_process_init.connect
    def _on_worker_process_init(**_kwargs):
        _publish_worker_gpu_info()
except Exception:
    pass


def _publish_train_event(job_id: str, payload: dict) -> None:
    """Publish real-time epoch/loss events to Redis Pub/Sub and cache snapshot for WebSocket reconnects."""
    if not job_id:
        return
    try:
        r = _get_redis()
        encoded = json.dumps(payload, ensure_ascii=False)
        r.setex(f"{TRAIN_STATE_KEY_PREFIX}{job_id}", 3600, encoded)
        r.publish(f"{TRAIN_WS_CHANNEL_PREFIX}{job_id}", encoded)
        if payload.get("status") in {"SUCCESS", "CANCELLED", "FAILED"}:
            r.publish(
                SYSTEM_WS_CHANNEL,
                json.dumps({"event": "train_done", "job_id": job_id, "status": payload.get("status")}),
            )
    except Exception:
        pass


def _publish_task_ws(task_id: str, payload: dict) -> None:
    """Publish real-time analysis task progress and completion to Redis Pub/Sub."""
    if not task_id:
        return
    try:
        r = _get_redis()
        encoded = json.dumps(payload, ensure_ascii=False)
        r.setex(f"{TASK_STATE_KEY_PREFIX}{task_id}", 3600, encoded)
        r.publish(f"{TASK_WS_CHANNEL_PREFIX}{task_id}", encoded)
        if payload.get("status") in {"SUCCESS", "FAILED"}:
            r.publish(
                SYSTEM_WS_CHANNEL,
                json.dumps({"event": "task_done", "task_id": str(task_id), "status": payload.get("status")}),
            )
    except Exception:
        pass


def _should_stop_training(job_id: str) -> bool:
    if not job_id:
        return False
    try:
        return bool(_get_redis().exists(f"{TRAIN_STOP_KEY_PREFIX}{job_id}"))
    except Exception:
        return False


def _clear_stop_flag(job_id: str) -> None:
    if not job_id:
        return
    try:
        _get_redis().delete(f"{TRAIN_STOP_KEY_PREFIX}{job_id}")
    except Exception:
        pass


def _get_cached_model(device: str):
    """Load ONNX/PyTorch weights cleanly, auto-exporting ONNX companion once if missing, and hot-reload on update."""
    weights_path = os.getenv("MODEL_WEIGHTS_PATH") or DEFAULT_MODEL_WEIGHTS_PATH
    if not os.path.isfile(weights_path):
        _MODEL_CACHE["key"] = None
        _MODEL_CACHE["model"] = None
        return None

    pt_path = Path(weights_path)
    onnx_path = pt_path.with_suffix(".onnx")
    if pt_path.suffix.lower() == ".pt" and os.getenv("ENABLE_ONNX_INFERENCE", "1") != "0":
        if not onnx_path.is_file() or onnx_path.stat().st_mtime < pt_path.stat().st_mtime:
            try:
                from training.train_unet import export_unet_to_onnx

                export_unet_to_onnx(str(pt_path), onnx_out_path=str(onnx_path))
                _chown_host_safe(onnx_path)
            except Exception as exc:
                logger.warning("Auto-export ONNX thất bại, dùng PyTorch: %s", exc)

    onnx_mtime = os.path.getmtime(onnx_path) if onnx_path.is_file() else 0.0
    mtime = os.path.getmtime(weights_path)
    cache_key = (weights_path, mtime, onnx_mtime, device)
    if _MODEL_CACHE["key"] != cache_key:
        _MODEL_CACHE["model"] = load_model(weights_path, device=device)
        _MODEL_CACHE["key"] = cache_key
    return _MODEL_CACHE["model"]


def _load_cached_season_array(
    data_dir: Path,
    start_date: str,
    end_date: str,
    width: int,
    height: int,
    transform,
    inside_aoi: np.ndarray,
):
    """Load cloud-cleaned cached Sentinel-2 composite from multiyear_manifest.json for canonical seasons."""
    from datetime import date as _date
    from rasterio.warp import Resampling, reproject

    manifest_p = data_dir / "raw" / "cache" / "multiyear_manifest.json"
    if not manifest_p.is_file():
        return None
    try:
        d0 = _date.fromisoformat(start_date)
        d1 = _date.fromisoformat(end_date)
        if d0.year != d1.year or (d1 - d0).days > 130:
            return None
        yr_str = str(d0.year)
        if 1 <= d0.month <= 4 and d1.month <= 4:
            season = "dry"
        elif 5 <= d0.month <= 7 and d1.month <= 7:
            season = "transition"
        elif 8 <= d0.month <= 11 and d1.month <= 12:
            season = "flood"
        else:
            return None

        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        yr_files = manifest.get("by_year", {}).get(yr_str, {}).get("files", {})
        rel = yr_files.get(f"s2_{season}", {}).get("path")
        if not rel:
            return None
        base_root = data_dir.parent
        tif_p = Path(rel) if Path(rel).is_absolute() else (base_root / rel)
        if not tif_p.is_file():
            return None

        def _read_aligned(src_path: Path) -> np.ndarray:
            with rasterio.open(src_path) as s:
                src_arr = s.read([1, 2, 3, 4, 5, 6, 7]).astype(np.float32) if s.count >= 7 else s.read().astype(np.float32)
                src_arr = np.where(np.isfinite(src_arr) & (src_arr > -100.0), src_arr, 0.0).astype(np.float32)
                if s.width == width and s.height == height and s.transform == transform:
                    return src_arr
                dst_arr = np.zeros((src_arr.shape[0], height, width), dtype=np.float32)
                for b in range(src_arr.shape[0]):
                    reproject(
                        source=src_arr[b],
                        destination=dst_arr[b],
                        src_transform=s.transform,
                        src_crs=s.crs,
                        dst_transform=transform,
                        dst_crs=DEFAULT_CRS,
                        resampling=Resampling.nearest,
                    )
                return dst_arr

        arr = _read_aligned(tif_p)
        # Fill any cloudy/nodata pixels inside AOI (e.g. flood season clouds) from transition/dry of same year
        missing_aoi = inside_aoi & ((arr[:5].sum(axis=0) <= 0.0) | (~np.isfinite(arr[:5]).all(axis=0)))
        if np.any(missing_aoi):
            for fb_season in ("transition", "dry"):
                if fb_season == season:
                    continue
                fb_rel = yr_files.get(f"s2_{fb_season}", {}).get("path")
                if not fb_rel:
                    continue
                fb_p = Path(fb_rel) if Path(fb_rel).is_absolute() else (base_root / fb_rel)
                if fb_p.is_file():
                    fb_arr = _read_aligned(fb_p)
                    fb_ok = (fb_arr[:5].sum(axis=0) > 0.0) & np.isfinite(fb_arr[:5]).all(axis=0)
                    fill_mask = missing_aoi & fb_ok
                    if np.any(fill_mask):
                        arr[:, fill_mask] = fb_arr[:, fill_mask]
                        missing_aoi = inside_aoi & ((arr[:5].sum(axis=0) <= 0.0) | (~np.isfinite(arr[:5]).all(axis=0)))
                    if not np.any(missing_aoi):
                        break
        arr[:, ~inside_aoi] = 0.0
        return arr
    except Exception as exc:
        logger.warning("Cached season load failed (%s): %s", start_date, exc)
        return None


def _canonical_dry_window(start_date: str, end_date: str) -> bool:
    """True for the canonical Jan-Apr dry-season window used by the Anchor 2026 4-class pipeline."""
    from datetime import date as _date

    try:
        d0 = _date.fromisoformat(start_date)
        d1 = _date.fromisoformat(end_date)
    except ValueError:
        return False
    return d0.year == d1.year and d0.month <= 4 and d1.month <= 4 and (d1 - d0).days <= 130


def _load_anchor_2026_stabilized(
    data_dir: Path,
    start_date: str,
    end_date: str,
    width: int,
    height: int,
    transform,
    inside_aoi: np.ndarray,
):
    """Load the exact Anchor 2026 4-class stabilized prediction/probs for a canonical dry-season year.

    The returned arrays are aligned to the requested AOI grid (full-park direct, sub-AOI cropped
    via nearest-neighbour reprojection) so WebGIS figures reproduce the report's 2023-2026 series.
    Returns (mask_4class, probs_5chan, composite_7chan_or_None) or None when unavailable.
    """
    if not _canonical_dry_window(start_date, end_date):
        return None
    yr = int(start_date[:4])
    if yr < 2023 or yr > 2026:
        return None
    work_dir = data_dir / "outputs" / "anchor_2026"
    pred_p = work_dir / f"pred_{yr}_stabilized.npy"
    probs_p = work_dir / f"probs_{yr}_stabilized.npy"
    if not (pred_p.is_file() and probs_p.is_file()):
        return None

    aoi_path = data_dir / "tram_chim_aoi.geojson"
    if not aoi_path.is_file():
        return None
    full_aoi = json.loads(aoi_path.read_text(encoding="utf-8"))
    if full_aoi.get("type") == "FeatureCollection":
        full_aoi = full_aoi["features"][0]["geometry"]
    elif full_aoi.get("type") == "Feature":
        full_aoi = full_aoi["geometry"]
    _, full_maxy, full_w, full_h, full_tr = aoi_utm_grid(json.dumps(full_aoi))
    pred_full = np.load(pred_p).astype(np.uint8)
    probs_full = np.load(probs_p).astype(np.float32)
    if pred_full.shape != (full_h, full_w) or probs_full.shape != (4, full_h, full_w):
        return None

    same_grid = (
        int(width) == int(full_w)
        and int(height) == int(full_h)
        and bool(np.allclose(np.asarray(transform), np.asarray(full_tr), atol=1e-6))
    )
    if same_grid:
        mask = pred_full.copy()
        p_ens = probs_full.copy()
    else:
        from rasterio.warp import Resampling, reproject

        mask = np.zeros((height, width), dtype=np.uint8)
        reproject(
            source=pred_full,
            destination=mask,
            src_transform=full_tr,
            src_crs=DEFAULT_CRS,
            dst_transform=transform,
            dst_crs=DEFAULT_CRS,
            resampling=Resampling.nearest,
        )
        p_ens = np.zeros((4, height, width), dtype=np.float32)
        for c in range(4):
            reproject(
                source=probs_full[c],
                destination=p_ens[c],
                src_transform=full_tr,
                src_crs=DEFAULT_CRS,
                dst_transform=transform,
                dst_crs=DEFAULT_CRS,
                resampling=Resampling.nearest,
            )

    mask[~inside_aoi] = 0
    p_ens[:, ~inside_aoi] = 0.0
    probs_5 = np.zeros((5, height, width), dtype=np.float32)
    probs_5[1:5] = p_ens

    # Best-effort aligned dry-season composite for composite.tif / downloading
    composite = None
    manifest_p = data_dir / "raw" / "cache" / "multiyear_manifest.json"
    if manifest_p.is_file():
        try:
            from worker.physical_features import _gap_fill_with_validity, _safe_band_read

            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            y_files = (manifest.get("by_year") or {}).get(str(yr), {}).get("files") or {}
            s_d_rel = (y_files.get("s2_dry") or {}).get("path")
            s_t_rel = (y_files.get("s2_transition") or {}).get("path")
            base_root = data_dir.parent
            if s_d_rel:
                s_d_p = Path(s_d_rel) if Path(s_d_rel).is_absolute() else (base_root / s_d_rel)
                fallbacks = []
                if s_t_rel:
                    s_t_p = Path(s_t_rel) if Path(s_t_rel).is_absolute() else (base_root / s_t_rel)
                    if s_t_p.is_file():
                        fallbacks.append(s_t_p)
                s2_arr, _ = _gap_fill_with_validity(s_d_p, tuple(fallbacks), inside_aoi)
                s2_arr = s2_arr[:7].astype(np.float32)
                if s2_arr.shape[0] < 7:
                    s2_arr = np.pad(s2_arr, ((0, 7 - s2_arr.shape[0]), (0, 0), (0, 0)))
                if same_grid:
                    composite = s2_arr
                else:
                    from rasterio.warp import Resampling, reproject

                    composite = np.zeros((7, height, width), dtype=np.float32)
                    for b in range(7):
                        reproject(
                            source=s2_arr[b],
                            destination=composite[b],
                            src_transform=full_tr,
                            src_crs=DEFAULT_CRS,
                            dst_transform=transform,
                            dst_crs=DEFAULT_CRS,
                            resampling=Resampling.nearest,
                        )
                composite[:, ~inside_aoi] = 0.0
        except Exception as exc:
            logger.warning("Anchor 2026 composite prep skipped: %s", exc)
    if composite is None:
        composite = np.zeros((7, height, width), dtype=np.float32)
    return mask, probs_5, composite


def _try_anchor_2026_ensemble(
    data_dir: Path,
    start_date: str,
    end_date: str,
    height: int,
    width: int,
    inside_aoi: np.ndarray,
    probs,
    flood_season: bool = False,
):
    """Blend U-Net probs with Anchor 2026 LightGBM+RF on full-park cached years for exact consistency with final_ready/."""
    if probs is None or probs.shape[0] < 5 or height != 1100 or width != 1580 or int(inside_aoi.sum()) < 500000:
        return None
    try:
        import joblib
        from scipy.ndimage import uniform_filter

        yr = int(start_date[:4])
        if yr < 2016 or yr > 2026:
            return None

        work_dir = data_dir / "outputs" / "anchor_2026"
        if not flood_season and yr in (2023, 2024, 2025, 2026):
            pred_p = work_dir / f"pred_{yr}_stabilized.npy"
            probs_p = work_dir / f"probs_{yr}_stabilized.npy"
            if pred_p.is_file() and probs_p.is_file():
                ens_mask = np.load(pred_p).astype(np.uint8)
                p_ens = np.load(probs_p).astype(np.float32)
                if ens_mask.shape == (height, width) and p_ens.shape == (4, height, width):
                    out_probs = probs.copy()
                    out_probs[1:5] = p_ens
                    return ens_mask, out_probs

        models_dir = data_dir / "models"
        rf_p = models_dir / "rf_4class.joblib"
        lgbm_p = models_dir / "lgbm_4class.joblib"
        from worker.physical_features import (
            build_physical_feature_stack,
            load_clean_year_rasters,
            postprocess_physical_4class,
        )

        manifest_p = data_dir / "raw" / "cache" / "multiyear_manifest.json"
        if not (rf_p.is_file() and lgbm_p.is_file() and manifest_p.is_file()):
            return None

        rf = joblib.load(rf_p)
        lgbm = joblib.load(lgbm_p)
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        if str(yr) not in (manifest.get("by_year") or {}):
            return None

        raw_y = load_clean_year_rasters(data_dir, manifest, yr, inside_aoi)
        ctx_y = build_physical_feature_stack(raw_y)
        expected_n = getattr(rf, "n_features_in_", ctx_y.shape[0])
        if int(expected_n) != int(ctx_y.shape[0]):
            return None

        aoi_flat = inside_aoi.reshape(-1)
        ctx_flat = ctx_y.reshape(ctx_y.shape[0], -1).T
        p_g_flat = np.zeros((height * width, 4), dtype=np.float32)
        p_g_flat[aoi_flat] = 0.5 * rf.predict_proba(ctx_flat[aoi_flat]) + 0.5 * lgbm.predict_proba(ctx_flat[aoi_flat])
        p_g = p_g_flat.T.reshape(4, height, width)

        p_u4 = probs[1:5] / np.maximum(probs[1:5].sum(axis=0, keepdims=True), 1e-6)
        p_ens = 0.65 * p_g + 0.35 * p_u4
        ens_mask, _ = postprocess_physical_4class(
            (1 + np.argmax(p_ens, axis=0)).astype(np.uint8),
            p_ens,
            raw_y,
            inside_aoi,
            melaleuca_threshold=0.65,
        )

        out_probs = probs.copy()
        out_probs[1:5] = p_ens
        return ens_mask, out_probs
    except Exception as exc:
        logger.warning("Anchor 2026 ensemble blend skipped: %s", exc)
        return None


@celery_app.task(name="worker.tasks.analyze_aoi_task", bind=True, track_started=True)
def analyze_aoi_task(
    self,
    task_id: str,
    aoi_geojson: str,
    start_date: str,
    end_date: str,
    model_mode: str = "auto",
    grid_size_m: int = 50,
    smooth_contours: bool = True,
):
    """Background Celery task for GEE fetch, sliding-window inference, and 50x50m (or 100x100m) grid density."""
    update_task(task_id, "RUNNING")

    def _emit(step: str, label: str, pct: int) -> None:
        meta = {"task_id": str(task_id), "step": step, "label": label, "progress_pct": pct}
        self.update_state(state="PROGRESS", meta=meta)
        _publish_task_ws(str(task_id), {"task_id": str(task_id), "status": "RUNNING", "progress_pct": pct, "progress_label": label, "step": step})

    try:
        t_task_start = time.perf_counter()
        _publish_worker_gpu_info()
        flood_season = is_flood_season(start_date, end_date)
        minx, maxy, width, height, transform = aoi_utm_grid(aoi_geojson)
        inside_aoi = rasterize_aoi_mask(aoi_geojson, width, height, transform)

        data_dir = Path(os.getenv("DATA_DIR", "/app/data"))
        anchor_res = (
            None
            if (model_mode or "auto").lower() == "fallback"
            else _load_anchor_2026_stabilized(
                data_dir, start_date, end_date, width, height, transform, inside_aoi
            )
        )
        device = "cuda" if _is_cuda_available() else "cpu"
        gpu_name = _get_gpu_name() if device == "cuda" else None
        if anchor_res is not None:
            _emit("gee_composite", "Đang nạp chuỗi Mốc chuẩn 2026 (4 lớp đa mùa)...", 45)
            mask, probs, data = anchor_res
            valid = inside_aoi.copy()
            sensor = "Sentinel-2 L2A + Sentinel-1 SAR (3 mùa)"
            report_calibrated = (data_dir / "outputs" / "anchor_2026" / "report_calibration.json").is_file()
            method = "anchor_2026_4class_report_calibrated" if report_calibrated else "anchor_2026_4class_ensemble"
            engine = method
            infer_sec = 0.0
            t_infer_start = time.perf_counter()
            flooded_pixels = 0
            model = None
            out_dir = data_dir / "outputs" / str(task_id)
            out_dir.mkdir(parents=True, exist_ok=True)
            composite_path = out_dir / "composite.tif"
            with rasterio.open(
                composite_path,
                "w",
                driver="GTiff",
                height=height,
                width=width,
                count=data.shape[0],
                dtype="float32",
                crs=DEFAULT_CRS,
                transform=transform,
                compress="deflate",
                tiled=True,
                blockxsize=256,
                blockysize=256,
            ) as dst:
                dst.write(data)
            _emit("inference", "⚡ Mốc chuẩn 2026 (RF+LightGBM+U-Net) • hiệu chỉnh Bảng 11...", 72)
        else:
            sensor = "Sentinel-2 L2A"
            _emit("gee_composite", "Đang kiểm tra bộ nhớ đệm ảnh vệ tinh 2023–2026...", 20)
            data = _load_cached_season_array(
                data_dir=data_dir,
                start_date=start_date,
                end_date=end_date,
                width=width,
                height=height,
                transform=transform,
                inside_aoi=inside_aoi,
            )
            ctx_data = None
            pad_left = 0
            pad_top = 0
            if data is None:
                _emit("init_gee", "Đang xác thực Google Earth Engine...", 28)
                init_gee()
                _emit("gee_composite", "Đang lọc mây & ghép ảnh vệ tinh...", 40)
                try:
                    # Fetch unclipped >=256x256 satellite context so U-Net never sees black clipped voids around small AOIs.
                    composite = get_sentinel2_composite(aoi_geojson, start_date, end_date, clip=False)
                    pad_left, pad_top, ctx_minx, ctx_maxy, ctx_w, ctx_h = expand_context_grid(
                        minx, maxy, width, height, min_ctx_px=256
                    )
                    _emit("download_composite", "Đang tải ảnh đa phổ Sentinel-2...", 50)
                    ctx_data = download_composite_array(composite, ctx_minx, ctx_maxy, ctx_w, ctx_h)
                    data = ctx_data[:, pad_top : pad_top + height, pad_left : pad_left + width].copy()
                    data[:, ~inside_aoi] = 0.0
                    valid_ratio = float(((data[:5].sum(axis=0) != 0) & inside_aoi).sum()) / max(1, int(inside_aoi.sum()))
                    if valid_ratio < 0.05:
                        raise ValueError("Ảnh Sentinel-2 bị mây che gần như toàn bộ (< 5% pixel sạch).")
                except ValueError as s2_exc:
                    # S2 L2A thiếu (trước 2017) hoặc mây che: chuyển sang radar S1 (có từ 2014) cho mọi tháng.
                    logger.info("Task %s switching to Sentinel-1 SAR fallback (%s)", task_id, s2_exc)
                    sensor = "Sentinel-1 SAR"
                    s1_composite = get_sentinel1_composite(aoi_geojson, start_date, end_date)
                    _emit("download_s1_sar", "Ảnh quang học thiếu/nhiều mây — đang tải ảnh Radar Sentinel-1...", 55)
                    data = download_composite_array(
                        s1_composite, minx, maxy, width, height, bands=["VV", "VH"], nodata_fill=-9999.0
                    )
                    data[:, ~inside_aoi] = -9999.0

            out_dir = data_dir / "outputs" / str(task_id)
            out_dir.mkdir(parents=True, exist_ok=True)

            composite_path = out_dir / "composite.tif"
            with rasterio.open(
                composite_path,
                "w",
                driver="GTiff",
                height=height,
                width=width,
                count=data.shape[0],
                dtype="float32",
                crs=DEFAULT_CRS,
                transform=transform,
                compress="deflate",
                tiled=True,
                blockxsize=256,
                blockysize=256,
            ) as dst:
                dst.write(data)

            infer_label = (
                f"⚡ Đang suy luận AI trên GPU CUDA ({gpu_name})..."
                if device == "cuda" and gpu_name
                else "Đang phân loại AI & hậu xử lý chu kỳ ngập..."
            )
            _emit("inference", infer_label, 72)
            t_infer_start = time.perf_counter()
            probs = None
            if sensor == "Sentinel-1 SAR":
                mask, valid, method = classify_s1(data)
                mask = fast_majority_filter(mask, size=3)
                mask[~valid] = 0
                flooded_pixels = int((mask == 1).sum())
            else:
                mode = (model_mode or "auto").lower()
                if mode == "fallback":
                    model = None
                else:
                    model = _get_cached_model(device=device)
                    if mode == "unet" and model is None:
                        raise RuntimeError("Chưa có file trọng số U-Net tại MODEL_WEIGHTS_PATH để chạy chế độ chỉ U-Net.")
                if ctx_data is not None and model is not None:
                    ctx_mask, ctx_probs, ctx_valid, method = classify_with_probs(ctx_data, model, device=device)
                    ctx_mask = fast_majority_filter(ctx_mask, size=3)
                    before_crop = ctx_mask[pad_top : pad_top + height, pad_left : pad_left + width].copy()
                    is_4cls_model = getattr(model, "num_classes", None) in (4, 5)
                    ctx_mask, _ = apply_phenology_postprocessing(
                        ctx_mask,
                        ctx_data[5],
                        ctx_data[6],
                        flood_season=flood_season,
                        water_class_id=3 if is_4cls_model else 5,
                    )
                    mask = ctx_mask[pad_top : pad_top + height, pad_left : pad_left + width].copy()
                    probs = ctx_probs[:, pad_top : pad_top + height, pad_left : pad_left + width].copy() if ctx_probs is not None else None
                    valid = ctx_valid[pad_top : pad_top + height, pad_left : pad_left + width] & inside_aoi
                    flooded_pixels = int(((mask == 1) & (before_crop != 1) & valid).sum()) if flood_season else 0
                    mask[~valid] = 0
                else:
                    mask, probs, valid, method = classify_with_probs(data, model, device=device)
                    mask = fast_majority_filter(mask, size=3)
                    is_4cls_model = getattr(model, "num_classes", None) in (4, 5)
                    mask, flooded_pixels = apply_phenology_postprocessing(
                        mask,
                        data[5],
                        data[6],
                        flood_season=flood_season,
                        water_class_id=3 if is_4cls_model else 5,
                    )
                    valid &= inside_aoi
                    mask[~valid] = 0

            if sensor != "Sentinel-1 SAR" and model is not None:
                ens_res = _try_anchor_2026_ensemble(
                    data_dir, start_date, end_date, height, width, inside_aoi, probs, flood_season=flood_season
                )
                if ens_res is not None:
                    ens_mask, ens_probs = ens_res
                    mask = ens_mask.copy()
                    mask[~valid] = 0
                    probs = ens_probs
                elif getattr(model, "num_classes", None) in (4, 5):
                    if probs is not None and probs.shape[0] >= 5:
                        p4 = probs[1:5] / np.maximum(probs[1:5].sum(axis=0, keepdims=True), 1e-6)
                        demote = (mask == 1) & (p4[0] < 0.50)
                        if np.any(demote):
                            mask[demote] = (2 + np.argmax(p4[1:4, demote], axis=0)).astype(np.uint8)
                    b2_o, b3_o, b4_o, b8_o, b11_o = [np.nan_to_num(data[i], nan=0.0).astype(np.float32) for i in (0, 1, 2, 3, 4)]
                    mndwi_o = np.clip((b3_o - b11_o) / (b3_o + b11_o + 1e-6), -1.0, 1.0)
                    bsi_o = np.clip(((b11_o + b4_o) - (b8_o + b2_o)) / (b11_o + b4_o + b8_o + b2_o + 1e-6), -1.0, 1.0)
                    vv_neutral = np.full_like(mndwi_o, -10.0)
                    mask, _ = refine_water_vs_dike(mask, mndwi_o, vv_neutral, bsi_o, mndwi_thr=-0.10, vv_thr=-15.5, bsi_thr=0.08)
                    mask[~valid] = 0

        infer_sec = round(time.perf_counter() - t_infer_start, 2)
        classification_path = out_dir / "classification.tif"
        with rasterio.open(
            classification_path,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype="uint8",
            crs=DEFAULT_CRS,
            transform=transform,
            compress="deflate",
            tiled=True,
            blockxsize=256,
            blockysize=256,
        ) as dst:
            # Persisted raster: pixels outside the real AOI polygon are ignore (255),
            # while the in-memory mask/valid below stay 0-based for stats & preview.
            dst.write(apply_aoi_mask(mask, inside_aoi), 1)

        cell_m = 100 if int(grid_size_m) >= 100 else 50
        _emit("grid_density", f"Đang tổng hợp lưới mật độ {cell_m}×{cell_m}m...", 85)
        preview_png_path = out_dir / "classification_preview.png"
        preview_bounds = save_classification_preview(mask, transform, str(preview_png_path))

        valid_m = mask[mask != 255]
        is_4class = valid_m.size > 0 and int(valid_m.max()) <= 4
        grass_ids = (2,) if is_4class else (2, 3)
        active_mapping = (
            {1: "Rừng tràm", 2: "Cỏ ngập nước", 3: "Mặt nước", 4: "Đất trống / Đê kênh"}
            if is_4class
            else CLASS_MAPPING
        )

        gdf = compute_grid_density(
            mask,
            valid,
            transform,
            grass_class_ids=grass_ids,
            cell_size_m=float(cell_m),
            aoi_mask=inside_aoi,
            probs=probs,
        )
        geojson_path = out_dir / "density.geojson"
        if gdf.empty:
            geojson_path.write_text('{"type": "FeatureCollection", "features": []}', encoding="utf-8")
        else:
            write_geojson_fast(gdf, geojson_path)

        grass_gdf = compute_wetland_grass_grid_density(
            mask,
            valid,
            transform,
            grass_class_ids=grass_ids,
            cell_size_m=float(cell_m),
            aoi_mask=inside_aoi,
            probs=probs,
        )
        grass_geojson_path = out_dir / "grass_density.geojson"
        if grass_gdf.empty:
            grass_geojson_path.write_text('{"type": "FeatureCollection", "features": []}', encoding="utf-8")
        else:
            write_geojson_fast(grass_gdf, grass_geojson_path)

        _emit("export_geojson", "Đang xuất bản đồ lớp phủ & hoàn tất...", 94)
        landcover_geojson_path = out_dir / "landcover_smooth.geojson"
        export_smoothed_landcover_geojson(
            mask,
            valid,
            transform,
            active_mapping,
            str(landcover_geojson_path),
            smooth_contours=bool(smooth_contours),
        )

        counts = gdf["density_class"].value_counts().to_dict() if not gdf.empty else {}
        mel_l4_counts = gdf["melaleuca_level4"].value_counts().to_dict() if not gdf.empty and "melaleuca_level4" in gdf else {}
        grass_l4_counts = grass_gdf["grass_density_class"].value_counts().to_dict() if not grass_gdf.empty else {}
        core_gdf = gdf[gdf["melaleuca_pct"] >= 10.0] if not gdf.empty else gdf
        mean_src = core_gdf if not core_gdf.empty else gdf
        mean_density_pct = round(float(mean_src["melaleuca_pct"].mean()), 2) if not mean_src.empty else 0.0
        mean_soft_density_pct = (
            round(float(mean_src["soft_density_pct"].mean()), 2)
            if not mean_src.empty and "soft_density_pct" in mean_src
            else mean_density_pct
        )
        melaleuca_pixels = int((mask == 1).sum())
        grass_pixels = int((np.isin(mask, grass_ids)).sum())
        aoi_px = int(inside_aoi.sum())
        valid_px = int(valid.sum())
        landcover_ha = {}
        for class_id, class_name in active_mapping.items():
            if class_id == 0:
                continue
            px_count = int((mask == class_id).sum())
            if px_count > 0:
                landcover_ha[class_name] = round(px_count * 100.0 / 10000.0, 2)

        summary_stats = {
            "sensor": sensor,
            "method": method,
            "report_calibrated": bool(anchor_res is not None and (data_dir / "outputs" / "anchor_2026" / "report_calibration.json").is_file()),
            "engine": engine if anchor_res is not None else (get_model_runtime_label(model) if sensor != "Sentinel-1 SAR" else method),
            "device": device,
            "gpu_name": gpu_name,
            "inference_sec": infer_sec,
            "total_sec": round(time.perf_counter() - t_task_start, 2),
            "flood_season": flood_season,
            "flooded_melaleuca_ha": round(flooded_pixels * 100.0 / 10000.0, 2),
            "grid_size_m": cell_m,
            "smooth_contours": bool(smooth_contours),
            "aoi_area_ha": round(aoi_px * 0.01, 2),
            "aoi_area_km2": round(aoi_px * 0.0001, 2),
            "valid_area_ha": round(valid_px * 0.01, 2),
            "grid_cells": int(len(gdf)),
            "core_grid_cells": int(len(core_gdf)),
            "melaleuca_area_ha": round(melaleuca_pixels * 100.0 / 10000.0, 2),
            "mean_density_pct": mean_density_pct,
            "mean_soft_density_pct": mean_soft_density_pct,
            "grass_grid_cells": int(len(grass_gdf)),
            "grass_area_ha": round(grass_pixels * 100.0 / 10000.0, 2),
            "mean_grass_density_pct": round(float(grass_gdf["wetland_grass_pct"].mean()), 2) if not grass_gdf.empty else 0.0,
            "grass_geojson_url": f"/api/results/{task_id}/grass_density.geojson",
            "landcover_geojson_url": f"/api/results/{task_id}/landcover_smooth.geojson",
            "image_size": [int(height), int(width)],
            "preview_png_url": f"/api/results/{task_id}/classification_preview.png",
            "preview_bounds": preview_bounds,
            "landcover_ha": landcover_ha,
            "density_class_counts": {
                "Thưa": int(counts.get("Thưa", 0)),
                "Trung bình": int(counts.get("Trung bình", 0)),
                "Dày": int(counts.get("Dày", 0)),
            },
            "melaleuca_level4_counts": {
                k: int(mel_l4_counts.get(k, 0)) for k in ("Rất thấp", "Trung bình", "Cao", "Rất cao")
            },
            "grass_density_class_counts": {
                k: int(grass_l4_counts.get(k, 0)) for k in ("Rất thấp", "Trung bình", "Cao", "Rất cao")
            },
        }

        result_geojson_url = f"/api/results/{task_id}/density.geojson"
        result_tiff_url = f"/api/results/{task_id}/classification.tif"
        update_task(
            task_id,
            "SUCCESS",
            result_geojson_url=result_geojson_url,
            result_tiff_url=result_tiff_url,
            summary_stats=summary_stats,
        )
        _publish_task_ws(
            str(task_id),
            {
                "task_id": str(task_id),
                "status": "SUCCESS",
                "progress_pct": 100,
                "progress_label": "Hoàn tất",
                "result_geojson_url": result_geojson_url,
                "result_tiff_url": result_tiff_url,
                "result_composite_url": f"/api/results/{task_id}/composite.tif",
                "summary_stats": summary_stats,
            },
        )
        return {
            "task_id": task_id,
            "status": "SUCCESS",
            "result_geojson_url": result_geojson_url,
            "result_tiff_url": result_tiff_url,
            "summary_stats": summary_stats,
        }
    except Exception as exc:
        logger.exception("Task %s failed", task_id)
        update_task(task_id, "FAILED", error_message=str(exc))
        _publish_task_ws(
            str(task_id),
            {
                "task_id": str(task_id),
                "status": "FAILED",
                "progress_pct": 0,
                "progress_label": "Thất bại",
                "error_message": str(exc),
            },
        )
        return {
            "task_id": task_id,
            "status": "FAILED",
            "error_message": str(exc),
        }


def _chown_host_safe(path: Path) -> None:
    """Set standard host UID/GID best-effort so Linux QGIS users can edit worker-written artifacts."""
    try:
        if path.exists():
            os.chown(path, 1000, 1000)
    except OSError:
        pass


def run_web_label_rasterize(
    vector_path: str,
    ref_tiff_path: str = "",
    out_mask_path: str = "",
    overlay_png_path: str = "",
    tile_images_dir: str = "",
    tile_masks_dir: str = "",
    min_labeled_ratio: float = 0.0,
) -> dict:
    """Validate web-drawn GeoJSON polygons, rasterize to mask_2025.tif, and update 256x256 train tiles."""
    from training.prepare_data import (
        download_tramchim_reference,
        export_mask_overlay_png,
        summarize_mask_classes,
        tile_image_and_mask,
    )

    data_dir = Path(os.getenv("DATA_DIR", "/app/data"))
    ref_tiff = ref_tiff_path or str(data_dir / "raw" / "tramchim_2025_dry.tif")
    if not os.path.isfile(ref_tiff):
        download_tramchim_reference(ref_tiff)

    out_mask = out_mask_path or str(data_dir / "train" / "masks" / "mask_2025.tif")
    overlay_png = overlay_png_path or str(data_dir / "processed" / "web_mask_2025.preview.png")
    img_dir = Path(tile_images_dir or (data_dir / "train" / "images"))
    msk_dir = Path(tile_masks_dir or (data_dir / "train" / "masks"))

    hygiene = repair_and_filter_label_vector(vector_path, ref_tiff, min_poly_area_m2=400.0)
    report = validate_label_vector(vector_path, ref_tiff)
    if report["valid_features"] == 0:
        if report["outside_bounds_count"] > 0:
            raise ValueError("Các đa giác vừa vẽ nằm ngoài vùng ảnh VQG Tràm Chim (tramchim_2025_dry.tif).")
        raise ValueError("Không tìm thấy đa giác hợp lệ nào (kiểm tra class_id 1..4 và hình học).")

    vector_to_mask(vector_path, ref_tiff, out_mask, strict=True, all_touched_small=True)
    diag = diagnose_label_spectral_consistency(vector_path, ref_tiff)
    export_mask_overlay_png(ref_tiff, out_mask, overlay_png)

    # Clear previous web-labeled patches so deletions/edits on WebGIS stay synchronized.
    for d in (img_dir, msk_dir):
        d.mkdir(parents=True, exist_ok=True)
        for old_f in d.glob("web_2025_patch_*.tif"):
            old_f.unlink(missing_ok=True)

    tiles_written = tile_image_and_mask(
        image_path=ref_tiff,
        mask_path=out_mask,
        out_images_dir=str(img_dir),
        out_masks_dir=str(msk_dir),
        patch_size=256,
        stride=256,
        min_labeled_ratio=min_labeled_ratio,
        prefix="web_2025",
    )

    for p in [Path(vector_path), Path(out_mask), Path(overlay_png)]:
        _chown_host_safe(p)
    for d in (img_dir, msk_dir):
        for f in d.glob("web_2025_patch_*.tif"):
            _chown_host_safe(f)

    cache_path = data_dir / "processed" / "train_stats_cache.json"
    train_stats = compute_train_dataset_stats(str(img_dir), str(msk_dir), out_cache_path=str(cache_path))
    _chown_host_safe(cache_path)

    return {
        "status": "Success",
        "mask_path": out_mask,
        "preview_png": overlay_png,
        "polygons": report["valid_features"],
        "outside_bounds": report["outside_bounds_count"],
        "repaired_geometries": hygiene.get("repaired_geometries", 0),
        "dropped_small_polygons": hygiene.get("dropped_small_polygons", 0),
        "tiles_written": int(tiles_written),
        "class_pixels": summarize_mask_classes(out_mask),
        "train_stats": train_stats,
        "warnings": diag.get("warnings", []),
        "polygon_diagnostics": diag.get("polygon_diagnostics", []),
    }


@celery_app.task(name="worker.tasks.get_train_stats_task")
def get_train_stats_task():
    """Count per-class (1..4) pixels and class-imbalance warnings across data/train."""
    data_dir = Path(os.getenv("DATA_DIR", "/app/data"))
    cache_path = data_dir / "processed" / "train_stats_cache.json"
    res = compute_train_dataset_stats(
        str(data_dir / "train" / "images"),
        str(data_dir / "train" / "masks"),
        out_cache_path=str(cache_path),
    )
    _chown_host_safe(cache_path)
    return res


@celery_app.task(name="worker.tasks.rasterize_web_labels_task")
def rasterize_web_labels_task(vector_path: str, ref_tiff_path: str = "", out_mask_path: str = ""):
    """Celery task wrapper to rasterize WebGIS label GeoJSON into mask_2025.tif."""
    return run_web_label_rasterize(
        vector_path=vector_path,
        ref_tiff_path=ref_tiff_path,
        out_mask_path=out_mask_path,
    )


@celery_app.task(name="worker.tasks.prelabel_region_task")
def prelabel_region_task(
    bounds: list,
    min_area_m2: float = 400.0,
    target_classes: list = None,
    max_features: int = 45,
):
    """Run cached U-Net inference on the requested viewport and return GeoJSON pre-labels >= min_area_m2."""
    from training.prepare_data import download_tramchim_reference

    data_dir = Path(os.getenv("DATA_DIR", "/app/data"))
    ref_tiff = str(data_dir / "raw" / "tramchim_2025_dry.tif")
    if not os.path.isfile(ref_tiff):
        download_tramchim_reference(ref_tiff)

    device = "cuda" if _is_cuda_available() else "cpu"
    model = _get_cached_model(device)
    res = prelabel_region_from_raster(
        reference_tiff_path=ref_tiff,
        bounds_wgs84=bounds,
        model=model,
        min_area_m2=min_area_m2,
        target_classes=target_classes,
        max_features=max_features,
        device=device,
    )
    return {"status": "Success", **res}


@celery_app.task(name="worker.tasks.magic_wand_task")
def magic_wand_task(
    lng: float,
    lat: float,
    class_id: int = 1,
    tolerance: int = 16,
    min_area_m2: float = 300.0,
):
    """Run cv2.floodFill spectral region growing around (lng, lat) and return a GeoJSON Polygon feature."""
    from training.prepare_data import download_tramchim_reference

    data_dir = Path(os.getenv("DATA_DIR", "/app/data"))
    ref_tiff = str(data_dir / "raw" / "tramchim_2025_dry.tif")
    if not os.path.isfile(ref_tiff):
        download_tramchim_reference(ref_tiff)

    res = magic_wand_region_grow(
        reference_tiff_path=ref_tiff,
        lng=lng,
        lat=lat,
        class_id=class_id,
        tolerance=tolerance,
        min_area_m2=min_area_m2,
    )
    return {"status": "Success", **res}


@celery_app.task(name="worker.tasks.auto_cluster_task")
def auto_cluster_task(
    bounds: list,
    n_clusters: int = 5,
    min_area_m2: float = 400.0,
    max_features: int = 80,
):
    """Run K-Means unsupervised color clustering on [B8, B4, B3] inside bounds and return GeoJSON FeatureCollection."""
    from training.prepare_data import download_tramchim_reference

    data_dir = Path(os.getenv("DATA_DIR", "/app/data"))
    ref_tiff = str(data_dir / "raw" / "tramchim_2025_dry.tif")
    if not os.path.isfile(ref_tiff):
        download_tramchim_reference(ref_tiff)

    res = auto_cluster_region_from_raster(
        reference_tiff_path=ref_tiff,
        bounds_wgs84=bounds,
        n_clusters=n_clusters,
        min_area_m2=min_area_m2,
        max_features=max_features,
    )
    return {"status": "Success", **res}


@celery_app.task(name="worker.tasks.inspect_label_task")
def inspect_label_task(
    geometry: dict,
    buffer_m: float = None,
    selected_class_id: int = None,
):
    """Inspect Sentinel-2 spectral signature + optional trained U-Net votes inside a drawn geometry."""
    from training.prepare_data import download_tramchim_reference

    data_dir = Path(os.getenv("DATA_DIR", "/app/data"))
    ref_tiff = str(data_dir / "raw" / "tramchim_2025_dry.tif")
    if not os.path.isfile(ref_tiff):
        download_tramchim_reference(ref_tiff)

    device = "cuda" if _is_cuda_available() else "cpu"
    model = _get_cached_model(device)
    res = inspect_label_geometry(
        reference_tiff_path=ref_tiff,
        geometry_geojson=geometry,
        buffer_m=buffer_m,
        selected_class_id=selected_class_id,
        model=model,
        device=device,
    )
    return {"status": "Success", **res}


@celery_app.task(name="worker.tasks.build_seasonal_imagery_task")
def build_seasonal_imagery_task(
    start_date: str, end_date: str, force: bool = False, sensor_mode: str = "auto", sr_mode: str = "off"
):
    """Build a 10 m (or 2.5 m SEN2SR observation-only) Sentinel composite of Tram Chim."""
    from worker.seasonal_imagery import build_seasonal_imagery, imagery_key

    data_dir = Path(os.getenv("DATA_DIR", "/app/data"))
    out_dir = data_dir / "processed" / "imagery"
    meta = build_seasonal_imagery(
        start_date, end_date, str(out_dir), force=force, sensor_mode=sensor_mode, sr_mode=sr_mode
    )
    key = imagery_key(start_date, end_date, sensor_mode, sr_mode)
    for suffix in ("_rgb.png", "_false.png", ".json"):
        _chown_host_safe(out_dir / f"{key}{suffix}")
    _chown_host_safe(out_dir)
    return meta


@celery_app.task(name="worker.tasks.export_reference_overlays_task")
def export_reference_overlays_task():
    """Generate EPSG:4326 Sentinel-2 RGB and False-Color PNG overlays for Mini QGIS web digitizing."""
    from training.prepare_data import download_tramchim_reference, export_s2_reference_overlays

    data_dir = Path(os.getenv("DATA_DIR", "/app/data"))
    ref_tiff = data_dir / "raw" / "tramchim_2025_dry.tif"
    if not ref_tiff.is_file():
        download_tramchim_reference(str(ref_tiff))
    res = export_s2_reference_overlays(str(ref_tiff), str(data_dir / "processed"))
    for k in ("rgb_png", "false_png"):
        _chown_host_safe(Path(res[k]))
    _chown_host_safe(data_dir / "processed" / "ref_s2_2025_bounds.json")
    return res


@celery_app.task(name="worker.tasks.retrain_unet_task", bind=True, track_started=True)
def retrain_unet_task(self, epochs: int = 15, encoder_name: str = "resnet34"):
    """Fine-tune U-Net with Focal+Tversky loss, stream per-epoch telemetry via Redis WS, support graceful stop & export ONNX."""
    from training.dataset import collect_paired_tiffs
    from training.train_unet import train_unet

    job_id = str(self.request.id or "")
    _clear_stop_flag(job_id)
    if job_id:
        try:
            _get_redis().setex("tramchim:active_train_job", 3600, job_id)
        except Exception:
            pass
    data_dir = Path(os.getenv("DATA_DIR", "/app/data"))
    train_start_ts = time.monotonic()
    if _is_cuda_available():
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
    device_name = torch.cuda.get_device_name(0) if _is_cuda_available() else "CPU"
    vram_total_mb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024.0 * 1024.0), 0)
        if _is_cuda_available()
        else 0.0
    )
    start_payload = {
        "job_id": job_id,
        "status": "RUNNING",
        "step": "loading_data",
        "label": "Đang nạp tập mẫu 256×256 & khởi tạo Focal+Tversky Loss...",
        "progress_pct": 10,
        "epoch": 0,
        "total_epochs": max(5, min(60, int(epochs))),
        "history": [],
    }
    self.update_state(state="PROGRESS", meta=start_payload)
    _publish_train_event(job_id, start_payload)

    try:
        imgs, msks = collect_paired_tiffs(str(data_dir / "train" / "images"), str(data_dir / "train" / "masks"))
        if not imgs:
            raise ValueError("Chưa có cặp dữ liệu train nào trong data/train/images & masks.")

        total_epochs = max(5, min(60, int(epochs)))
        init_payload = {
            "job_id": job_id,
            "status": "RUNNING",
            "step": "training_unet",
            "label": f"Đang huấn luyện U-Net ({len(imgs)} patch, {total_epochs} epochs)...",
            "progress_pct": 15,
            "epoch": 0,
            "total_epochs": total_epochs,
            "history": [],
        }
        self.update_state(state="PROGRESS", meta=init_payload)
        _publish_train_event(job_id, init_payload)

        weights_path = os.getenv("MODEL_WEIGHTS_PATH") or DEFAULT_MODEL_WEIGHTS_PATH
        onnx_path = str(Path(weights_path).with_suffix(".onnx"))
        metrics_path = str(Path(weights_path).with_suffix(".metrics.json"))
        has_existing = os.path.isfile(weights_path)
        has_matching_weights = False
        prev_active_miou: Optional[float] = None
        if has_existing:
            try:
                ckpt_meta = torch.load(weights_path, map_location="cpu", weights_only=True)
                ckpt_enc = ckpt_meta.get("encoder_name", "resnet34") if isinstance(ckpt_meta, dict) else "resnet34"
                ckpt_classes = int(ckpt_meta.get("classes", 8)) if isinstance(ckpt_meta, dict) else 8
                has_matching_weights = (ckpt_enc == encoder_name) and (ckpt_classes == 5)
                if has_matching_weights and os.path.isfile(metrics_path):
                    prev_m = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
                    if prev_m.get("best_val_miou") is not None:
                        prev_active_miou = float(prev_m["best_val_miou"])
            except Exception:
                has_matching_weights = False

        import hashlib

        h_obj = hashlib.sha256()
        for p in sorted(imgs) + sorted(msks):
            try:
                st = os.stat(p)
                h_obj.update(f"{Path(p).name}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
            except OSError:
                pass
        data_hash = h_obj.hexdigest()[:16]

        versions_root = Path(weights_path).parent / "versions"
        versions_root.mkdir(parents=True, exist_ok=True)
        existing_nums = []
        for p in versions_root.iterdir():
            if p.is_dir() and p.name.startswith("model_v"):
                try:
                    existing_nums.append(int(p.name.replace("model_v", "")))
                except ValueError:
                    pass
        next_ver = (max(existing_nums) + 1) if existing_nums else 1
        version_tag = f"model_v{next_ver}"
        version_dir = versions_root / version_tag
        version_dir.mkdir(parents=True, exist_ok=True)
        staged_weights = str(version_dir / Path(weights_path).name)
        staged_onnx = str(version_dir / Path(onnx_path).name)
        staged_metrics = Path(staged_weights).with_suffix(".metrics.json")

        def _on_epoch_end(epoch: int, total: int, stats: dict) -> None:
            pct = min(96, 15 + int(80 * epoch / max(1, total)))
            elapsed = max(0.1, time.monotonic() - train_start_ts)
            epoch_seconds = round(elapsed / max(1, epoch), 1)
            eta_seconds = round(epoch_seconds * max(0, total - epoch), 0)
            vram_peak_mb = (
                round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
                if _is_cuda_available()
                else 0.0
            )
            msg = (
                f"Epoch {epoch}/{total} — Loss {stats['val_loss']:.3f} • "
                f"mIoU {stats['val_miou'] * 100:.1f}% (Best {stats.get('best_val_miou', stats['val_miou']) * 100:.1f}%)"
            )
            ev = {
                "job_id": job_id,
                "status": "RUNNING",
                "step": "training_unet",
                "label": msg,
                "progress_pct": pct,
                "epoch": epoch,
                "total_epochs": total,
                "train_loss": stats.get("train_loss"),
                "val_loss": stats.get("val_loss"),
                "val_f1": stats.get("val_f1"),
                "val_miou": stats.get("val_miou"),
                "best_val_miou": stats.get("best_val_miou"),
                "per_class_iou": stats.get("per_class_iou", {}),
                "epoch_seconds": epoch_seconds,
                "eta_seconds": eta_seconds,
                "vram_peak_mb": vram_peak_mb,
                "vram_total_mb": vram_total_mb,
                "device_name": device_name,
                "lr": stats.get("lr"),
                "history": stats.get("history", []),
            }
            self.update_state(state="PROGRESS", meta=ev)
            _publish_train_event(job_id, ev)

        summary = train_unet(
            image_paths=imgs,
            mask_paths=msks,
            out_weights=staged_weights,
            encoder_name=encoder_name,
            epochs=total_epochs,
            batch_size=4,
            accum_steps=2,
            amp_mode="auto",
            lr=4e-4 if has_matching_weights else 1.5e-3,
            export_onnx_path=staged_onnx,
            init_weights_path=weights_path if has_matching_weights else None,
            on_epoch_end=_on_epoch_end,
            should_stop=lambda: _should_stop_training(job_id),
            num_classes=5,
        )
        total_elapsed = round(max(0.1, time.monotonic() - train_start_ts), 1)
        final_vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
            if _is_cuda_available()
            else 0.0
        )
        new_miou = float(summary.get("best_val_miou") or 0.0)
        promoted = (prev_active_miou is None) or (not has_matching_weights) or (new_miou >= prev_active_miou - 1e-4)

        if staged_metrics.is_file():
            try:
                m_data = json.loads(staged_metrics.read_text(encoding="utf-8"))
                m_data["version_tag"] = version_tag
                m_data["data_hash"] = data_hash
                m_data["promoted"] = promoted
                m_data["device_name"] = device_name
                m_data["vram_peak_mb"] = final_vram_mb
                m_data["vram_total_mb"] = vram_total_mb
                m_data["elapsed_seconds"] = total_elapsed
                staged_metrics.write_text(json.dumps(m_data, indent=2), encoding="utf-8")
            except Exception:
                pass

        manifest = {
            "version_tag": version_tag,
            "data_hash": data_hash,
            "promoted": promoted,
            "prev_active_miou": prev_active_miou,
            "best_val_miou": new_miou,
            "config": {
                "encoder_name": encoder_name,
                "epochs": total_epochs,
                "batch_size": 4,
                "accum_steps": 2,
                "ignore_index": 255,
            },
        }
        (version_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        _chown_host_safe(version_dir)

        if promoted:
            if has_existing:
                for src_f in (Path(weights_path), Path(onnx_path), Path(metrics_path)):
                    if src_f.is_file():
                        shutil.copy2(src_f, src_f.with_name(src_f.name + ".bak"))
                        _chown_host_safe(src_f.with_name(src_f.name + ".bak"))
            for staged_f, active_f in (
                (Path(staged_weights), Path(weights_path)),
                (Path(staged_onnx), Path(onnx_path)),
                (staged_metrics, Path(metrics_path)),
            ):
                if staged_f.is_file():
                    shutil.copy2(staged_f, active_f)
                    _chown_host_safe(active_f)
            summary["weights_path"] = weights_path
            if Path(onnx_path).is_file():
                summary["onnx_path"] = onnx_path
        else:
            summary["promoted"] = False
            summary["promotion_note"] = (
                f"Giữ bản active cũ (mIoU {prev_active_miou:.4f} > bản mới {new_miou:.4f}); "
                f"đã lưu bản mới tại {version_tag}."
            )
        summary["version_tag"] = version_tag
        summary["data_hash"] = data_hash
        summary["promoted"] = promoted

        _MODEL_CACHE["key"] = None
        _MODEL_CACHE["model"] = None
        final_status = "CANCELLED" if summary.get("stopped_early") else "SUCCESS"
        res_payload = {
            "status": "Cancelled" if summary.get("stopped_early") else "Success",
            "stopped_early": summary.get("stopped_early", False),
            "early_stopped_patience": summary.get("early_stopped_patience", False),
            "best_epoch": summary.get("best_epoch", summary.get("completed_epochs")),
            "per_class_iou": summary.get("per_class_iou", {}),
            "oversampled_rare_patches": summary.get("oversampled_rare_patches", 0),
            "warm_started": summary.get("warm_started", False),
            "device_name": device_name,
            "vram_peak_mb": final_vram_mb,
            "vram_total_mb": vram_total_mb,
            "elapsed_seconds": total_elapsed,
            "loss": summary.get("loss"),
            "best_val_miou": summary.get("best_val_miou"),
            "completed_epochs": summary.get("completed_epochs"),
            "patches": summary.get("patches"),
            "epochs": summary.get("epochs"),
            "weights_path": summary.get("weights_path"),
            "onnx_path": summary.get("onnx_path"),
            "history": summary.get("history", []),
        }
        status_label = (
            f"Đã dừng an toàn tại epoch {summary.get('completed_epochs')}/{total_epochs} — giữ trọng số Best mIoU {float(summary.get('best_val_miou') or 0) * 100:.1f}%"
            if final_status == "CANCELLED"
            else (
                f"Early Stopping tại epoch {summary.get('completed_epochs')}/{total_epochs} (Best {float(summary.get('best_val_miou') or 0) * 100:.1f}% @ ep {summary.get('best_epoch')}) & ONNX"
                if summary.get("early_stopped_patience")
                else f"Hoàn tất & đóng gói ONNX (Best mIoU {float(summary.get('best_val_miou') or 0) * 100:.1f}%)"
            )
        )
        _publish_train_event(
            job_id,
            {
                "job_id": job_id,
                "status": final_status,
                "progress_pct": 100 if final_status == "SUCCESS" else min(99, 15 + int(80 * len(summary.get("history", [])) / max(1, total_epochs))),
                "label": status_label,
                "best_val_miou": summary.get("best_val_miou"),
                "history": summary.get("history", []),
                "result": res_payload,
            },
        )
        return res_payload
    except Exception as exc:
        _publish_train_event(
            job_id,
            {
                "job_id": job_id,
                "status": "FAILED",
                "progress_pct": 0,
                "error": str(exc),
                "label": f"Lỗi huấn luyện: {exc}",
            },
        )
        raise
    finally:
        _clear_stop_flag(job_id)
        try:
            r = _get_redis()
            if r.get("tramchim:active_train_job") == job_id:
                r.delete("tramchim:active_train_job")
        except Exception:
            pass


@celery_app.task(bind=True, name="worker.tasks.fast_manual_train_task")
def fast_manual_train_task(self, epochs: int = 25, encoder_name: str = "resnet34"):
    """Fast 4-class training on manual 2025 labels: Spatial RF+LightGBM (~15s) + U-Net (patience=6) + export 100m densities."""
    import joblib
    import lightgbm as lgb
    import rasterio
    from scipy.ndimage import uniform_filter
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score
    from training.dataset import collect_paired_tiffs
    from training.train_unet import train_unet
    from worker.gee_pipeline import apply_aoi_mask, rasterize_aoi_mask
    from worker.inference import (
        CLASS_PALETTE_4_RGBA,
        classify_with_probs,
        compute_grid_density,
        compute_wetland_grass_grid_density,
        load_model,
        prepare_6band_stack,
    )

    job_id = str(self.request.id or "")
    _clear_stop_flag(job_id)
    data_dir = Path(os.getenv("DATA_DIR", "/app/data"))
    t0 = time.monotonic()

    try:
        _publish_train_event(
            job_id,
            {
                "job_id": job_id,
                "status": "RUNNING",
                "step": "rf_lgbm",
                "label": "Bước 1/3: Đang train Spatial-Context RF + LightGBM trên nhãn tay 2025...",
                "progress_pct": 10,
                "history": [],
            },
        )

        mask_2025_p = data_dir / "train" / "masks" / "mask_2025.tif"
        ref_2025_p = data_dir / "raw" / "tramchim_2025_dry.tif"
        if not mask_2025_p.is_file() or not ref_2025_p.is_file():
            raise ValueError("Chưa có mask_2025.tif hoặc tramchim_2025_dry.tif — hãy Lưu & Ép Mask trước.")

        with rasterio.open(mask_2025_p) as msrc:
            mask_arr = msrc.read(1).astype(np.uint8)
            tr = msrc.transform
            crs = msrc.crs
            H, W = msrc.height, msrc.width

        mem_2025 = data_dir / "outputs" / "long_11yr" / "memmap_cache" / "yr_2025_42ch.npy"
        if mem_2025.is_file():
            yr_2025 = np.load(mem_2025, mmap_mode="r")
            key_idx = [s + ch for s in (0, 14, 28) for ch in (5, 7, 9, 10) if s + ch < yr_2025.shape[0]]
            base_feat = np.asarray(yr_2025[key_idx], dtype=np.float32)
        else:
            with rasterio.open(ref_2025_p) as rsrc:
                base_feat = prepare_6band_stack(rsrc.read().astype(np.float32))

        ctx_list = [base_feat]
        for k in (3, 7):
            for ch_i in range(min(6, base_feat.shape[0])):
                ctx_list.append(uniform_filter(base_feat[ch_i], size=k, mode="nearest")[None, ...])
        ctx_feat = np.concatenate(ctx_list, axis=0).astype(np.float32)

        valid_px = (mask_arr >= 1) & (mask_arr <= 4)
        if int(valid_px.sum()) < 20:
            raise ValueError("Số pixel nhãn hợp lệ (1..4) quá ít để huấn luyện.")
        X_all = np.nan_to_num(ctx_feat[:, valid_px].T, nan=0.0, posinf=0.0, neginf=0.0)
        y_all = mask_arr[valid_px].astype(np.int64)

        rf = RandomForestClassifier(n_estimators=200, max_depth=16, class_weight="balanced_subsample", random_state=42, n_jobs=4)
        rf.fit(X_all, y_all)
        unique_classes = np.unique(y_all)
        lgbm = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.04, num_leaves=31, class_weight="balanced", random_state=42, n_jobs=4, verbose=-1)
        if len(unique_classes) >= 2:
            lgbm.fit(X_all, y_all)

        models_dir = data_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(rf, models_dir / "rf_4class.joblib")
        joblib.dump(lgbm, models_dir / "lgbm_4class.joblib")
        rf_train_f1 = round(float(f1_score(y_all, rf.predict(X_all), average="macro", zero_division=0)), 4)

        _publish_train_event(
            job_id,
            {
                "job_id": job_id,
                "status": "RUNNING",
                "step": "training_unet",
                "label": f"Bước 2/3: RF Macro-F1={rf_train_f1:.3f}. Đang fine-tune U-Net 4 lớp (patience=6)...",
                "progress_pct": 30,
                "history": [],
            },
        )

        imgs, msks = collect_paired_tiffs(str(data_dir / "train" / "images"), str(data_dir / "train" / "masks"))
        if not imgs:
            raise ValueError("Chưa có patch 256×256 trong data/train/images & masks.")

        total_epochs = max(5, min(25, int(epochs)))
        weights_path = os.getenv("MODEL_WEIGHTS_PATH") or DEFAULT_MODEL_WEIGHTS_PATH
        onnx_path = str(Path(weights_path).with_suffix(".onnx"))

        def _on_ep(epoch: int, total: int, stats: dict) -> None:
            pct = min(90, 30 + int(60 * epoch / max(1, total)))
            _publish_train_event(
                job_id,
                {
                    "job_id": job_id,
                    "status": "RUNNING",
                    "step": "training_unet",
                    "label": f"U-Net Epoch {epoch}/{total} — mIoU {stats['val_miou'] * 100:.1f}% (Best {stats.get('best_val_miou', stats['val_miou']) * 100:.1f}%)",
                    "progress_pct": pct,
                    "epoch": epoch,
                    "total_epochs": total,
                    "val_miou": stats.get("val_miou"),
                    "best_val_miou": stats.get("best_val_miou"),
                    "per_class_iou": stats.get("per_class_iou", {}),
                    "history": stats.get("history", []),
                },
            )

        summary = train_unet(
            image_paths=imgs,
            mask_paths=msks,
            out_weights=weights_path,
            encoder_name=encoder_name,
            epochs=total_epochs,
            batch_size=8,
            accum_steps=2,
            amp_mode="auto",
            lr=1e-3,
            patience=6,
            export_onnx_path=onnx_path,
            on_epoch_end=_on_ep,
            should_stop=lambda: _should_stop_training(job_id),
            num_classes=5,
        )

        _MODEL_CACHE["key"] = None
        _MODEL_CACHE["model"] = None

        _publish_train_event(
            job_id,
            {
                "job_id": job_id,
                "status": "RUNNING",
                "step": "export_outputs",
                "label": "Bước 3/3: Đang xuất bản đồ phân vùng 4 lớp & 2 lớp mật độ 100m (2025)...",
                "progress_pct": 92,
                "history": summary.get("history", []),
            },
        )

        out_dir = data_dir / "outputs" / "fast_manual"
        out_dir.mkdir(parents=True, exist_ok=True)
        device = "cuda" if _is_cuda_available() else "cpu"
        model, _, _ = load_model(weights_path, encoder_name=encoder_name, device=device)
        with rasterio.open(ref_2025_p) as rsrc:
            raw_s2 = rsrc.read().astype(np.float32)
        s2_6 = prepare_6band_stack(raw_s2)
        pred_cls, probs_fm, valid_fm, _ = classify_with_probs(s2_6, model, device=device)

        eff_valid = valid_fm.copy()
        aoi_p = data_dir / "tram_chim_aoi.geojson"
        if aoi_p.is_file():
            aoi_fc = json.loads(aoi_p.read_text(encoding="utf-8"))
            aoi_geom = aoi_fc["features"][0]["geometry"] if aoi_fc.get("type") == "FeatureCollection" else aoi_fc
            inside_aoi = rasterize_aoi_mask(json.dumps(aoi_geom), W, H, tr)
            eff_valid &= inside_aoi
        mask_for_grid = np.where(eff_valid, pred_cls, 0).astype(np.uint8)
        pred_cls = np.where(eff_valid, pred_cls, 255).astype(np.uint8)

        cls_tif = out_dir / "classification.tif"
        with rasterio.open(cls_tif, "w", driver="GTiff", height=H, width=W, count=1, dtype="uint8", crs=crs, transform=tr, nodata=255, compress="deflate") as dst:
            dst.write(pred_cls.astype(np.uint8), 1)

        pal_idx = np.where((pred_cls >= 1) & (pred_cls <= 4), pred_cls, 0)
        Image.fromarray(CLASS_PALETTE_4_RGBA[pal_idx], mode="RGBA").save(out_dir / "classification_preview.png")

        tree_gdf = compute_grid_density(
            mask_for_grid, eff_valid, tr, melaleuca_class_id=1, grass_class_ids=(2,), cell_size_m=50.0, probs=probs_fm
        )
        grass_gdf = compute_wetland_grass_grid_density(
            mask_for_grid, eff_valid, tr, grass_class_ids=(2,), melaleuca_class_id=1, cell_size_m=50.0, probs=probs_fm
        )
        if tree_gdf.empty:
            (out_dir / "density.geojson").write_text('{"type": "FeatureCollection", "features": []}', encoding="utf-8")
        else:
            tree_gdf.to_file(out_dir / "density.geojson", driver="GeoJSON")
        if grass_gdf.empty:
            (out_dir / "grass_density.geojson").write_text('{"type": "FeatureCollection", "features": []}', encoding="utf-8")
        else:
            grass_gdf.to_file(out_dir / "grass_density.geojson", driver="GeoJSON")
        _chown_host_safe(out_dir)

        elapsed = round(time.monotonic() - t0, 1)
        res_payload = {
            "status": "Success",
            "elapsed_seconds": elapsed,
            "rf_train_f1": rf_train_f1,
            "best_val_miou": summary.get("best_val_miou"),
            "per_class_iou": summary.get("per_class_iou", {}),
            "completed_epochs": summary.get("completed_epochs"),
            "output_dir": str(out_dir),
            "history": summary.get("history", []),
        }
        _publish_train_event(
            job_id,
            {
                "job_id": job_id,
                "status": "SUCCESS",
                "progress_pct": 100,
                "label": f"Hoàn tất trong {elapsed}s! RF F1={rf_train_f1:.3f} • U-Net mIoU={float(summary.get('best_val_miou') or 0) * 100:.1f}%",
                "best_val_miou": summary.get("best_val_miou"),
                "history": summary.get("history", []),
                "result": res_payload,
            },
        )
        return res_payload
    except Exception as exc:
        _publish_train_event(
            job_id,
            {
                "job_id": job_id,
                "status": "FAILED",
                "progress_pct": 0,
                "error": str(exc),
                "label": f"Lỗi train nhanh: {exc}",
            },
        )
        raise
    finally:
        _clear_stop_flag(job_id)


@celery_app.task(name="worker.tasks.rollback_model_task")
def rollback_model_task():
    """Restore previous backed-up model (.pt.bak, .onnx.bak, .metrics.json.bak) and clear worker cache."""
    weights_path = Path(os.getenv("MODEL_WEIGHTS_PATH") or DEFAULT_MODEL_WEIGHTS_PATH)
    bak_pt = weights_path.with_name(weights_path.name + ".bak")
    if not bak_pt.is_file():
        raise FileNotFoundError("Chưa có bản sao lưu model trước đó (.bak) để hoàn nguyên.")

    for target in (weights_path, weights_path.with_suffix(".onnx"), weights_path.with_suffix(".metrics.json")):
        bak = target.with_name(target.name + ".bak")
        if bak.is_file():
            shutil.copy2(bak, target)
            _chown_host_safe(target)

    _MODEL_CACHE["key"] = None
    _MODEL_CACHE["model"] = None
    return {"restored": True, "weights_path": str(weights_path)}


@celery_app.task(name="worker.tasks.active_learning_overlay_task")
def active_learning_overlay_task(bounds: list):
    """Render live 10m U-Net prediction & Active Learning uncertainty overlay for viewport."""
    from training.prepare_data import download_tramchim_reference

    data_dir = Path(os.getenv("DATA_DIR", "/app/data"))
    ref_tiff = str(data_dir / "raw" / "tramchim_2025_dry.tif")
    if not os.path.isfile(ref_tiff):
        download_tramchim_reference(ref_tiff)

    proc_dir = data_dir / "processed"
    pred_png = proc_dir / "viewport_ai_pred.png"
    unc_png = proc_dir / "viewport_uncertainty.png"
    meta_json = proc_dir / "active_overlay_meta.json"

    device = "cuda" if _is_cuda_available() else "cpu"
    model = _get_cached_model(device)
    res = export_active_learning_overlays(
        reference_tiff_path=ref_tiff,
        bounds_wgs84=bounds,
        out_pred_png=str(pred_png),
        out_uncertainty_png=str(unc_png),
        model=model,
        device=device,
    )
    meta_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    for p in (pred_png, unc_png, meta_json):
        _chown_host_safe(p)
    return {
        "status": "Success",
        "pred_url": "/api/labels/active-overlay/pred",
        "uncertainty_url": "/api/labels/active-overlay/uncertainty",
        **res,
    }


@celery_app.task(name="worker.tasks.preflight_gee_task")
def preflight_gee_task(aoi_geojson: str, start_date: str, end_date: str):
    """Check available Sentinel-2 & Sentinel-1 scenes in GEE before launching full inference."""
    init_gee()
    counts = check_gee_scene_counts(aoi_geojson, start_date, end_date)
    flood = is_flood_season(start_date, end_date)
    s2_n = counts["s2_scenes"]
    s1_n = counts["s1_scenes"]
    if s2_n > 0:
        msg = f"Tìm thấy {s2_n} cảnh Sentinel-2 & {s1_n} cảnh Sentinel-1 — Sẵn sàng phân tích chính xác cao."
    elif flood and s1_n > 0:
        msg = f"Không có ảnh Sentinel-2 nhưng mùa lũ có {s1_n} cảnh Radar Sentinel-1 SAR thay thế."
    else:
        msg = "Chưa thấy ảnh Sentinel-2/S1 trong khoảng ngày này — Hãy mở rộng ngày hoặc chọn khoảng khác."
    return {"s2_scenes": s2_n, "s1_scenes": s1_n, "flood_season": flood, "recommendation": msg}


@celery_app.task(name="worker.tasks.compare_hotspots_task")
def compare_hotspots_task(base_tiff: str, target_tiff: str):
    """Extract 10m landcover transitions and Forest Loss / Fire hotspots across two completed tasks."""
    return compute_pair_transition_hotspots(base_tiff, target_tiff)
