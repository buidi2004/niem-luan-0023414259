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

import rasterio
import redis
import torch

from worker.celery_app import celery_app
from worker.db import update_task
from worker.gee_pipeline import (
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
    compute_grid_density,
    fast_majority_filter,
    get_model_runtime_label,
    is_flood_season,
    load_model,
    save_classification_preview,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL_WEIGHTS_PATH = "/app/data/models/unet_resnet34.pt"
_MODEL_CACHE = {"key": None, "model": None}
_REDIS_CLIENT = None
TRAIN_WS_CHANNEL_PREFIX = "tramchim:train_ws:"
TRAIN_STATE_KEY_PREFIX = "tramchim:train_state:"
TRAIN_STOP_KEY_PREFIX = "tramchim:train_stop:"


def _get_redis():
    global _REDIS_CLIENT
    if _REDIS_CLIENT is None:
        _REDIS_CLIENT = redis.from_url(os.getenv("REDIS_URL", "redis://redis:6379/0"), decode_responses=True)
    return _REDIS_CLIENT


def _publish_train_event(job_id: str, payload: dict) -> None:
    """Publish real-time epoch/loss events to Redis Pub/Sub and cache snapshot for WebSocket reconnects."""
    if not job_id:
        return
    try:
        r = _get_redis()
        encoded = json.dumps(payload, ensure_ascii=False)
        r.setex(f"{TRAIN_STATE_KEY_PREFIX}{job_id}", 3600, encoded)
        r.publish(f"{TRAIN_WS_CHANNEL_PREFIX}{job_id}", encoded)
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
        if not onnx_path.is_file() or onnx_path.stat().st_mtime < pt_path.stat().st_mtime - 0.05:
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


@celery_app.task(name="worker.tasks.analyze_aoi_task", bind=True, track_started=True)
def analyze_aoi_task(
    self,
    task_id: str,
    aoi_geojson: str,
    start_date: str,
    end_date: str,
    model_mode: str = "auto",
):
    """Background Celery task for GEE fetch, sliding-window inference, and 100x100m grid density."""
    update_task(task_id, "RUNNING")

    try:
        self.update_state(
            state="PROGRESS",
            meta={
                "task_id": task_id,
                "step": "init_gee",
                "label": "Đang xác thực Google Earth Engine...",
                "progress_pct": 10,
            },
        )
        init_gee()

        self.update_state(
            state="PROGRESS",
            meta={
                "task_id": task_id,
                "step": "gee_composite",
                "label": "Đang lọc mây & ghép ảnh vệ tinh...",
                "progress_pct": 25,
            },
        )
        flood_season = is_flood_season(start_date, end_date)
        minx, maxy, width, height, transform = aoi_utm_grid(aoi_geojson)
        inside_aoi = rasterize_aoi_mask(aoi_geojson, width, height, transform)

        sensor = "Sentinel-2 L2A"
        data = None
        ctx_data = None
        pad_left = 0
        pad_top = 0
        try:
            # Fetch unclipped >=256x256 satellite context so U-Net never sees black clipped voids around small AOIs.
            composite = get_sentinel2_composite(aoi_geojson, start_date, end_date, clip=False)
            pad_left, pad_top, ctx_minx, ctx_maxy, ctx_w, ctx_h = expand_context_grid(
                minx, maxy, width, height, min_ctx_px=256
            )
            self.update_state(
                state="PROGRESS",
                meta={
                    "task_id": task_id,
                    "step": "download_composite",
                    "label": "Đang tải ảnh đa phổ Sentinel-2...",
                    "progress_pct": 50,
                },
            )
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
            self.update_state(
                state="PROGRESS",
                meta={
                    "task_id": task_id,
                    "step": "download_s1_sar",
                    "label": "Ảnh quang học thiếu/nhiều mây — đang tải ảnh Radar Sentinel-1...",
                    "progress_pct": 55,
                },
            )
            data = download_composite_array(
                s1_composite, minx, maxy, width, height, bands=["VV", "VH"], nodata_fill=-9999.0
            )
            data[:, ~inside_aoi] = -9999.0

        data_dir = Path(os.getenv("DATA_DIR", "/app/data"))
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

        self.update_state(
            state="PROGRESS",
            meta={
                "task_id": task_id,
                "step": "inference",
                "label": "Đang phân loại AI & hậu xử lý chu kỳ ngập...",
                "progress_pct": 75,
            },
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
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
                ctx_mask, ctx_valid, method = classify(ctx_data, model, device=device)
                ctx_mask = fast_majority_filter(ctx_mask, size=3)
                before_crop = ctx_mask[pad_top : pad_top + height, pad_left : pad_left + width].copy()
                ctx_mask, _ = apply_phenology_postprocessing(
                    ctx_mask, ctx_data[5], ctx_data[6], flood_season=flood_season
                )
                mask = ctx_mask[pad_top : pad_top + height, pad_left : pad_left + width].copy()
                valid = ctx_valid[pad_top : pad_top + height, pad_left : pad_left + width] & inside_aoi
                flooded_pixels = int(((mask == 1) & (before_crop != 1) & valid).sum()) if flood_season else 0
                mask[~valid] = 0
            else:
                mask, valid, method = classify(data, model, device=device)
                mask = fast_majority_filter(mask, size=3)
                mask, flooded_pixels = apply_phenology_postprocessing(
                    mask, data[5], data[6], flood_season=flood_season
                )
                valid &= inside_aoi
                mask[~valid] = 0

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
            dst.write(mask, 1)

        self.update_state(
            state="PROGRESS",
            meta={
                "task_id": task_id,
                "step": "grid_density",
                "label": "Đang tính lưới mật độ 100×100m & xuất kết quả...",
                "progress_pct": 90,
            },
        )
        preview_png_path = out_dir / "classification_preview.png"
        preview_bounds = save_classification_preview(mask, transform, str(preview_png_path))

        gdf = compute_grid_density(mask, valid, transform)
        geojson_path = out_dir / "density.geojson"
        if gdf.empty:
            geojson_path.write_text('{"type": "FeatureCollection", "features": []}', encoding="utf-8")
        else:
            gdf.to_file(geojson_path, driver="GeoJSON")

        counts = gdf["density_class"].value_counts().to_dict() if not gdf.empty else {}
        melaleuca_pixels = int((mask == 1).sum())
        landcover_ha = {}
        for class_id, class_name in CLASS_MAPPING.items():
            if class_id == 0:
                continue
            px_count = int((mask == class_id).sum())
            if px_count > 0:
                landcover_ha[class_name] = round(px_count * 100.0 / 10000.0, 2)

        summary_stats = {
            "sensor": sensor,
            "method": method,
            "engine": get_model_runtime_label(model) if sensor != "Sentinel-1 SAR" else method,
            "device": device,
            "flood_season": flood_season,
            "flooded_melaleuca_ha": round(flooded_pixels * 100.0 / 10000.0, 2),
            "grid_cells": int(len(gdf)),
            "melaleuca_area_ha": round(melaleuca_pixels * 100.0 / 10000.0, 2),
            "mean_density_pct": round(float(gdf["melaleuca_pct"].mean()), 2) if not gdf.empty else 0.0,
            "image_size": [int(height), int(width)],
            "preview_png_url": f"/api/results/{task_id}/classification_preview.png",
            "preview_bounds": preview_bounds,
            "landcover_ha": landcover_ha,
            "density_class_counts": {
                "Thưa": int(counts.get("Thưa", 0)),
                "Trung bình": int(counts.get("Trung bình", 0)),
                "Dày": int(counts.get("Dày", 0)),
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
        raise ValueError("Không tìm thấy đa giác hợp lệ nào (kiểm tra class_id 1..7 và hình học).")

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
    """Count per-class (1..7) pixels and class-imbalance warnings across data/train."""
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

    device = "cuda" if torch.cuda.is_available() else "cpu"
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

    device = "cuda" if torch.cuda.is_available() else "cpu"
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
    start_date: str, end_date: str, force: bool = False, sensor_mode: str = "auto"
):
    """Build a 10 m Sentinel composite (RGB + false-color PNG) of Tram Chim for one year/season period."""
    from worker.seasonal_imagery import build_seasonal_imagery, imagery_key

    data_dir = Path(os.getenv("DATA_DIR", "/app/data"))
    out_dir = data_dir / "processed" / "imagery"
    meta = build_seasonal_imagery(start_date, end_date, str(out_dir), force=force, sensor_mode=sensor_mode)
    key = imagery_key(start_date, end_date, sensor_mode)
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
    if torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_total_mb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024.0 * 1024.0), 0)
        if torch.cuda.is_available()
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
        if has_existing:
            for src_f in (Path(weights_path), Path(onnx_path), Path(metrics_path)):
                if src_f.is_file():
                    shutil.copy2(src_f, src_f.with_name(src_f.name + ".bak"))
                    _chown_host_safe(src_f.with_name(src_f.name + ".bak"))
            try:
                ckpt_meta = torch.load(weights_path, map_location="cpu", weights_only=True)
                ckpt_enc = ckpt_meta.get("encoder_name", "resnet34") if isinstance(ckpt_meta, dict) else "resnet34"
                has_matching_weights = ckpt_enc == encoder_name
            except Exception:
                has_matching_weights = False

        def _on_epoch_end(epoch: int, total: int, stats: dict) -> None:
            pct = min(96, 15 + int(80 * epoch / max(1, total)))
            elapsed = max(0.1, time.monotonic() - train_start_ts)
            epoch_seconds = round(elapsed / max(1, epoch), 1)
            eta_seconds = round(epoch_seconds * max(0, total - epoch), 0)
            vram_peak_mb = (
                round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
                if torch.cuda.is_available()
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
            out_weights=weights_path,
            encoder_name=encoder_name,
            epochs=total_epochs,
            batch_size=4,
            accum_steps=2,
            amp_mode="auto",
            lr=4e-4 if has_matching_weights else 1.5e-3,
            export_onnx_path=onnx_path,
            init_weights_path=weights_path if has_matching_weights else None,
            on_epoch_end=_on_epoch_end,
            should_stop=lambda: _should_stop_training(job_id),
        )
        total_elapsed = round(max(0.1, time.monotonic() - train_start_ts), 1)
        final_vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
            if torch.cuda.is_available()
            else 0.0
        )
        metrics_file = Path(weights_path).with_suffix(".metrics.json")
        if metrics_file.is_file():
            try:
                m_data = json.loads(metrics_file.read_text(encoding="utf-8"))
                m_data["device_name"] = device_name
                m_data["vram_peak_mb"] = final_vram_mb
                m_data["vram_total_mb"] = vram_total_mb
                m_data["elapsed_seconds"] = total_elapsed
                metrics_file.write_text(json.dumps(m_data, indent=2), encoding="utf-8")
            except Exception:
                pass
        _chown_host_safe(Path(weights_path))
        _chown_host_safe(metrics_file)
        if summary.get("onnx_path"):
            _chown_host_safe(Path(summary["onnx_path"]))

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

    device = "cuda" if torch.cuda.is_available() else "cpu"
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
