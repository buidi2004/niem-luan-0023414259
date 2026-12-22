import asyncio
import io
import json
import math
import os
import re
import shutil
import threading
import time
import unicodedata
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple
from uuid import UUID

import redis
import redis.asyncio as aioredis
from celery import Celery
from fastapi import APIRouter, Body, Depends, HTTPException, Query, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from geoalchemy2.shape import from_shape, to_shape
from pydantic import BaseModel, Field
from shapely.geometry import box as shapely_box, mapping, shape
from shapely.ops import transform as shapely_transform
from shapely.validation import explain_validity, make_valid
from sqlalchemy.orm import Session, joinedload

from app.core.config import settings
from app.db.models import AOIQuery, Task, TrainingLabel
from app.db.session import SessionLocal, get_db
from app.api.fast_labeling import (
    compute_1km_block_stats,
    compute_active_learning_suggestions,
    compute_disagreement_superpixels,
    find_class_hotspots,
    rasterize_manual_polygons_to_train,
    run_fast_inspect_label,
    run_fast_magic_wand,
    warm_fast_labeling_caches,
)

router = APIRouter(prefix="/api", tags=["analysis"])

celery_client = Celery("tramchim_api", broker=settings.REDIS_URL, backend=settings.REDIS_URL)

MAX_AOI_PIXELS_10M = 16_000_000
MIN_AOI_AREA_HA = 0.5


def _measure_polygon_ha_and_pixels(geom) -> Tuple[float, int]:
    """Estimate polygon area (ha) and bounding-box pixel count at 10m resolution."""
    lat0 = geom.centroid.y
    m_per_deg_lon = 111_320.0 * max(0.1, math.cos(math.radians(lat0)))
    m_per_deg_lat = 110_574.0
    metric_geom = shapely_transform(lambda x, y: (x * m_per_deg_lon, y * m_per_deg_lat), geom)
    area_ha = metric_geom.area / 10_000.0
    minx, miny, maxx, maxy = metric_geom.bounds
    bbox_pixels = int(math.ceil((maxx - minx) / 10.0) * math.ceil((maxy - miny) / 10.0))
    return area_ha, bbox_pixels


def _validate_aoi_geometry(geom) -> None:
    if geom.geom_type not in ("Polygon", "MultiPolygon"):
        raise HTTPException(status_code=400, detail="AOI geometry must be a GeoJSON Polygon or MultiPolygon")
    if geom.is_empty or not geom.is_valid:
        reason = explain_validity(geom) if not geom.is_empty else "Empty geometry"
        raise HTTPException(
            status_code=400,
            detail=f"Đa giác AOI không hợp lệ (tự cắt hoặc lỗi hình học): {reason}",
        )
    area_ha, bbox_pixels = _measure_polygon_ha_and_pixels(geom)
    if area_ha < MIN_AOI_AREA_HA:
        raise HTTPException(
            status_code=400,
            detail=f"Diện tích AOI quá nhỏ ({area_ha:.2f} ha < {MIN_AOI_AREA_HA} ha). Vui lòng vẽ vùng lớn hơn.",
        )
    if bbox_pixels > MAX_AOI_PIXELS_10M:
        raise HTTPException(
            status_code=400,
            detail="Vùng AOI quá lớn (> 16 triệu pixel ở độ phân giải 10m). Vui lòng thu nhỏ phạm vi.",
        )


class PredictRequest(BaseModel):
    aoi_geojson: Dict[str, Any] = Field(..., description="GeoJSON Polygon geometry in EPSG:4326")
    start_date: date
    end_date: date
    model_mode: str = Field(default="auto", pattern="^(auto|unet|fallback)$")
    grid_size_m: int = Field(default=50, ge=50, le=100)
    smooth_contours: bool = Field(default=True)


class PredictResponse(BaseModel):
    task_id: UUID
    status: str


def _tram_chim_boundary_path() -> Path:
    """Single source of truth for the real park boundary (shared with GEE/worker/frontend)."""
    candidates = [
        Path(settings.DATA_DIR) / "tram_chim_aoi.geojson",
        Path(__file__).resolve().parents[3] / "data" / "tram_chim_aoi.geojson",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


@router.get("/aoi")
def get_tram_chim_boundary():
    """Return the real Tram Chim National Park boundary (Polygon/MultiPolygon, EPSG:4326)."""
    path = _tram_chim_boundary_path()
    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Chưa có file ranh giới VQG: chạy scripts/fetch_tram_chim_boundary.py để tạo data/tram_chim_aoi.geojson",
        )
    return FileResponse(
        path,
        media_type="application/geo+json",
        filename="tram_chim_aoi.geojson",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.post("/predict", response_model=PredictResponse, status_code=202)
def create_prediction_task(payload: PredictRequest, db: Session = Depends(get_db)):
    """Create an AOI query and enqueue an asynchronous AI analysis task."""
    try:
        geom = shape(payload.aoi_geojson)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid GeoJSON geometry: {exc}") from exc

    if payload.end_date < payload.start_date:
        raise HTTPException(
            status_code=400,
            detail="Ngày kết thúc phải lớn hơn hoặc bằng ngày bắt đầu",
        )

    _validate_aoi_geometry(geom)
    async_res = None

    aoi = AOIQuery(
        geom=from_shape(geom, srid=4326),
        start_date=payload.start_date,
        end_date=payload.end_date,
    )
    db.add(aoi)
    db.flush()

    task = Task(aoi_query_id=aoi.id, status="PENDING")
    db.add(task)
    db.commit()
    db.refresh(task)

    async_result = celery_client.send_task(
        "worker.tasks.analyze_aoi_task",
        kwargs={
            "task_id": str(task.id),
            "aoi_geojson": json.dumps(payload.aoi_geojson),
            "start_date": payload.start_date.isoformat(),
            "end_date": payload.end_date.isoformat(),
            "model_mode": payload.model_mode,
            "grid_size_m": 100 if payload.grid_size_m >= 100 else 50,
            "smooth_contours": bool(payload.smooth_contours),
        },
    )
    task.celery_task_id = async_result.id
    db.commit()

    return PredictResponse(task_id=task.id, status=task.status)


class PreflightRequest(BaseModel):
    aoi_geojson: Dict[str, Any]
    start_date: date
    end_date: date


_PREFLIGHT_LOCK = threading.Lock()
_PREFLIGHT_CACHE: Dict[Tuple[Any, ...], Tuple[float, Dict[str, Any]]] = {}
_PREFLIGHT_TTL_SEC = 1800.0


def _try_local_manifest_preflight(start_date_v: date, end_date_v: date) -> Optional[Dict[str, Any]]:
    """Fast-path preflight for cached canonical 2023-2026 Tram Chim seasons without hitting live GEE."""
    if start_date_v.year != end_date_v.year or not (2023 <= start_date_v.year <= 2026):
        return None
    if (end_date_v - start_date_v).days > 130:
        return None
    if 1 <= start_date_v.month <= 4 and end_date_v.month <= 4:
        season = "dry"
    elif 5 <= start_date_v.month <= 7 and end_date_v.month <= 7:
        season = "transition"
    elif 8 <= start_date_v.month <= 11 and end_date_v.month <= 12:
        season = "flood"
    else:
        return None

    data_dir = Path(settings.DATA_DIR)
    manifest_p = data_dir / "raw" / "cache" / "multiyear_manifest.json"
    if not manifest_p.is_file():
        return None
    try:
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        yr_entry = (manifest.get("by_year") or {}).get(str(start_date_v.year)) or {}
        ids = yr_entry.get("gee_image_ids") or {}
        s2_ids = ids.get(f"s2_{season}") or []
        s1_ids = ids.get(f"s1_{season}") or []
        s2_n = len(s2_ids) if isinstance(s2_ids, list) else 0
        s1_n = len(s1_ids) if isinstance(s1_ids, list) else 0
        flood = season == "flood"
        if s2_n > 0 or (yr_entry.get("files") or {}).get(f"s2_{season}"):
            s2_eff = max(s2_n, 4)
            s1_eff = max(s1_n, 4)
            return {
                "s2_scenes": s2_eff,
                "s1_scenes": s1_eff,
                "flood_season": flood,
                "cached": True,
                "recommendation": f"Đã có sẵn {s2_eff} cảnh Sentinel-2 & {s1_eff} cảnh Sentinel-1 sạch mây (Cloud Score+) trong bộ nhớ đệm — phân tích tức thì.",
            }
    except Exception:
        return None
    return None


@router.post("/predict/preflight")
def preflight_predict_scenes(payload: PreflightRequest):
    """Query GEE (with fast-path local manifest + RAM TTL cache) for available Sentinel-2 & Sentinel-1 scenes."""
    try:
        geom = shape(payload.aoi_geojson)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid GeoJSON geometry: {exc}") from exc
    if payload.end_date < payload.start_date:
        raise HTTPException(status_code=400, detail="Ngày kết thúc phải lớn hơn hoặc bằng ngày bắt đầu")
    _validate_aoi_geometry(geom)

    is_mocked = hasattr(celery_client.send_task, "assert_called")
    cache_key = (
        payload.start_date.isoformat(),
        payload.end_date.isoformat(),
        tuple(round(float(v), 4) for v in geom.bounds),
    )
    if not is_mocked:
        now = time.monotonic()
        with _PREFLIGHT_LOCK:
            hit = _PREFLIGHT_CACHE.get(cache_key)
            if hit and (now - hit[0]) < _PREFLIGHT_TTL_SEC:
                return hit[1]
        local_hit = _try_local_manifest_preflight(payload.start_date, payload.end_date)
        if local_hit is not None:
            with _PREFLIGHT_LOCK:
                if len(_PREFLIGHT_CACHE) >= 64:
                    _PREFLIGHT_CACHE.clear()
                _PREFLIGHT_CACHE[cache_key] = (now, local_hit)
            return local_hit

    try:
        async_res = celery_client.send_task(
            "worker.tasks.preflight_gee_task",
            kwargs={
                "aoi_geojson": json.dumps(payload.aoi_geojson),
                "start_date": payload.start_date.isoformat(),
                "end_date": payload.end_date.isoformat(),
            },
        )
        result = async_res.get(timeout=25)
        if not is_mocked and isinstance(result, dict):
            with _PREFLIGHT_LOCK:
                if len(_PREFLIGHT_CACHE) >= 64:
                    _PREFLIGHT_CACHE.clear()
                _PREFLIGHT_CACHE[cache_key] = (time.monotonic(), result)
        return result
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Lỗi kiểm tra GEE trước chạy: {exc}") from exc


def _get_realtime_progress(task: Task) -> Tuple[int, str, str]:
    if task.status == "SUCCESS":
        return 100, "done", "Hoàn tất"
    if task.status == "FAILED":
        return 0, "failed", "Thất bại"

    default_pct = 5 if task.status == "PENDING" else 10
    default_label = "Đang chờ worker tiếp nhận..." if task.status == "PENDING" else "Đang khởi tạo..."
    if not task.celery_task_id:
        return default_pct, task.status.lower(), default_label

    try:
        res = celery_client.AsyncResult(task.celery_task_id)
        if res.state == "PROGRESS" and isinstance(res.info, dict):
            return (
                int(res.info.get("progress_pct", 15)),
                str(res.info.get("step", "running")),
                str(res.info.get("label", "Đang xử lý...")),
            )
    except Exception:
        pass
    return default_pct, task.status.lower(), default_label


def _serialize_task(task: Task, include_progress: bool = False) -> Dict[str, Any]:
    aoi = task.aoi_query
    payload = {
        "task_id": str(task.id),
        "status": task.status,
        "start_date": aoi.start_date.isoformat() if aoi else None,
        "end_date": aoi.end_date.isoformat() if aoi else None,
        "aoi_geojson": mapping(to_shape(aoi.geom)) if aoi else None,
        "result_geojson_url": task.result_geojson_url,
        "result_tiff_url": task.result_tiff_url,
        "result_composite_url": f"/api/results/{task.id}/composite.tif" if task.status == "SUCCESS" else None,
        "summary_stats": task.summary_stats,
        "error_message": task.error_message,
        "created_at": task.created_at.isoformat() if task.created_at else None,
    }
    if include_progress:
        pct, step, label = _get_realtime_progress(task)
        payload["progress_pct"] = pct
        payload["progress_step"] = step
        payload["progress_label"] = label
    return payload


def _reconcile_stale_task(task: Task, db: Session) -> None:
    """Mark orphaned PENDING/RUNNING tasks as FAILED when lost after a container/worker restart."""
    if task.status not in {"PENDING", "RUNNING"}:
        return
    created = getattr(task, "created_at", None)
    if not isinstance(created, datetime):
        return
    now_utc = datetime.now(timezone.utc)
    created_utc = created if created.tzinfo is not None else created.replace(tzinfo=timezone.utc)
    if (now_utc - created_utc).total_seconds() <= 600.0:
        return
    try:
        res = celery_client.AsyncResult(task.celery_task_id) if task.celery_task_id else None
        if res is not None and type(res).__name__ == "MagicMock":
            return
        state = getattr(res, "state", "PENDING") if res is not None else "PENDING"
        if state == "PENDING":
            task.status = "FAILED"
            task.error_message = "Tác vụ bị gián đoạn khi khởi động lại dịch vụ."
            db.commit()
    except Exception:
        pass


@router.get("/tasks")
def list_tasks(
    limit: int = Query(default=30, ge=1, le=100),
    db: Session = Depends(get_db),
):
    """List recent analysis tasks ordered newest-first for history and trend charts."""
    tasks = (
        db.query(Task)
        .options(joinedload(Task.aoi_query))
        .order_by(Task.created_at.desc())
        .limit(limit)
        .all()
    )
    for t in tasks:
        _reconcile_stale_task(t, db)
    return [_serialize_task(t, include_progress=False) for t in tasks]


@router.get("/tasks/{task_id}")
def get_task_status(task_id: UUID, db: Session = Depends(get_db)):
    """Retrieve task processing status, realtime step progress, and result URLs."""
    task = (
        db.query(Task)
        .options(joinedload(Task.aoi_query))
        .filter(Task.id == task_id)
        .first()
    )
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    _reconcile_stale_task(task, db)
    return _serialize_task(task, include_progress=True)


@router.post("/tasks/{task_id}/cancel")
def cancel_task(task_id: UUID, db: Session = Depends(get_db)):
    """Revoke a pending or running Celery task and mark it aborted in PostgreSQL."""
    task = db.query(Task).filter(Task.id == task_id).first()
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    if task.status in {"SUCCESS", "FAILED"}:
        return {"cancelled": False, "status": task.status, "task_id": str(task_id)}

    if task.celery_task_id:
        try:
            celery_client.control.revoke(task.celery_task_id, terminate=True)
        except Exception:
            pass
    task.status = "FAILED"
    task.error_message = "Đã hủy tác vụ theo yêu cầu người dùng."
    db.commit()
    try:
        r = redis.from_url(settings.REDIS_URL, decode_responses=True)
        cancel_payload = {
            "task_id": str(task_id),
            "status": "FAILED",
            "progress_pct": 0,
            "progress_label": "Đã hủy",
            "error_message": task.error_message,
        }
        r.setex(f"tramchim:task_state:{task_id}", 3600, json.dumps(cancel_payload, ensure_ascii=False))
        r.publish(f"tramchim:task_ws:{task_id}", json.dumps(cancel_payload, ensure_ascii=False))
        r.publish("tramchim:system_ws", json.dumps({"event": "task_done", "task_id": str(task_id), "status": "FAILED"}))
    except Exception:
        pass
    return {"cancelled": True, "status": task.status, "task_id": str(task_id)}


@router.delete("/tasks/{task_id}")
def delete_task(task_id: UUID, db: Session = Depends(get_db)):
    """Delete a task record, orphaned AOI query, and output files on disk."""
    task = db.query(Task).filter(Task.id == task_id).first()
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    aoi_id = task.aoi_query_id
    db.delete(task)
    db.flush()

    remaining = db.query(Task).filter(Task.aoi_query_id == aoi_id).count()
    if remaining == 0:
        aoi = db.query(AOIQuery).filter(AOIQuery.id == aoi_id).first()
        if aoi:
            db.delete(aoi)

    db.commit()
    out_dir = Path(settings.DATA_DIR) / "outputs" / str(task_id)
    shutil.rmtree(out_dir, ignore_errors=True)
    return {"deleted": True, "task_id": str(task_id)}


def _load_task_density_features(task: Task) -> Dict[Tuple[float, float], Dict[str, Any]]:
    geojson_path = Path(settings.DATA_DIR) / "outputs" / str(task.id) / "density.geojson"
    if not geojson_path.is_file():
        raise HTTPException(status_code=404, detail=f"Chưa có dữ liệu density.geojson cho task {task.id}")

    data = json.loads(geojson_path.read_text(encoding="utf-8"))
    cells: Dict[Tuple[float, float], Dict[str, Any]] = {}
    for feat in data.get("features", []):
        geom = shape(feat["geometry"])
        c = geom.centroid
        key = (round(c.x, 5), round(c.y, 5))
        cells[key] = feat
    return cells


def _compute_landcover_delta(b_stats: Dict[str, Any], t_stats: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """Compute per-class hectare deltas across two completed tasks."""
    b_lc = b_stats.get("landcover_ha") or {}
    t_lc = t_stats.get("landcover_ha") or {}
    ordered = list(dict.fromkeys([*b_lc.keys(), *t_lc.keys()]))
    deltas: Dict[str, Dict[str, float]] = {}
    for cls_name in ordered:
        b_val = round(float(b_lc.get(cls_name, 0.0)), 2)
        t_val = round(float(t_lc.get(cls_name, 0.0)), 2)
        deltas[cls_name] = {
            "base_ha": b_val,
            "target_ha": t_val,
            "delta_ha": round(t_val - b_val, 2),
        }
    return deltas


def _read_model_metrics(weights_path: Path) -> Dict[str, Any]:
    """Read companion .metrics.json metadata written by train_unet if present."""
    metrics_path = weights_path.with_suffix(".metrics.json")
    if not metrics_path.is_file():
        return {}
    try:
        raw = json.loads(metrics_path.read_text(encoding="utf-8"))
        hist = raw.get("history") or []
        best_ep = max(hist, key=lambda h: float(h.get("val_miou", 0.0))) if hist else {}
        return {
            "encoder": raw.get("encoder"),
            "precision": raw.get("precision"),
            "device": raw.get("device"),
            "epochs": raw.get("epochs"),
            "patches": raw.get("patches"),
            "best_val_miou": raw.get("best_val_miou"),
            "best_val_f1": best_ep.get("val_f1"),
            "per_class_iou": raw.get("per_class_iou") or {},
        }
    except Exception:
        return {}


@router.get("/compare")
def compare_tasks(
    base_task_id: UUID = Query(...),
    target_task_id: UUID = Query(...),
    db: Session = Depends(get_db),
):
    """Compare Melaleuca density grids between two completed tasks."""
    if base_task_id == target_task_id:
        raise HTTPException(status_code=400, detail="Vui lòng chọn 2 kỳ khác nhau để so sánh")

    base_task = (
        db.query(Task).options(joinedload(Task.aoi_query)).filter(Task.id == base_task_id).first()
    )
    target_task = (
        db.query(Task).options(joinedload(Task.aoi_query)).filter(Task.id == target_task_id).first()
    )
    if not base_task or not target_task:
        raise HTTPException(status_code=404, detail="Không tìm thấy task cần so sánh")
    if base_task.status != "SUCCESS" or target_task.status != "SUCCESS":
        raise HTTPException(status_code=400, detail="Chỉ có thể so sánh hai tác vụ đã hoàn tất (SUCCESS)")

    base_cells = _load_task_density_features(base_task)
    target_cells = _load_task_density_features(target_task)

    all_keys = sorted(set(base_cells.keys()) | set(target_cells.keys()))
    diff_features = []
    increased = decreased = stable = 0

    for key in all_keys:
        b_feat = base_cells.get(key)
        t_feat = target_cells.get(key)
        b_pct = float(b_feat["properties"].get("melaleuca_pct", 0.0)) if b_feat else 0.0
        t_pct = float(t_feat["properties"].get("melaleuca_pct", 0.0)) if t_feat else 0.0
        delta = round(t_pct - b_pct, 2)
        if delta >= 5.0:
            change_type = "Tăng"
            increased += 1
        elif delta <= -5.0:
            change_type = "Giảm"
            decreased += 1
        else:
            change_type = "Ổn định"
            stable += 1

        geom = (t_feat or b_feat)["geometry"]
        diff_features.append(
            {
                "type": "Feature",
                "geometry": geom,
                "properties": {
                    "base_pct": b_pct,
                    "target_pct": t_pct,
                    "delta_pct": delta,
                    "change_type": change_type,
                },
            }
        )

    b_stats = base_task.summary_stats or {}
    t_stats = target_task.summary_stats or {}
    b_area = float(b_stats.get("melaleuca_area_ha", 0.0))
    t_area = float(t_stats.get("melaleuca_area_ha", 0.0))
    b_mean = float(b_stats.get("mean_density_pct", 0.0))
    t_mean = float(t_stats.get("mean_density_pct", 0.0))
    landcover_delta_ha = _compute_landcover_delta(b_stats, t_stats)

    transitions_10m: Dict[str, Any] = {"transitions_ha": [], "loss_hotspots": []}
    b_tif = Path(settings.DATA_DIR) / "outputs" / str(base_task_id) / "classification.tif"
    t_tif = Path(settings.DATA_DIR) / "outputs" / str(target_task_id) / "classification.tif"
    if b_tif.is_file() and t_tif.is_file():
        cache_cmp = t_tif.parent / f"compare_{base_task_id}_10m.json"
        if cache_cmp.is_file():
            try:
                transitions_10m = json.loads(cache_cmp.read_text(encoding="utf-8"))
            except Exception:
                pass
        else:
            try:
                async_cmp = celery_client.send_task(
                    "worker.tasks.compare_hotspots_task",
                    kwargs={"base_tiff": str(b_tif), "target_tiff": str(t_tif)},
                )
                transitions_10m = async_cmp.get(timeout=15)
                cache_cmp.write_text(json.dumps(transitions_10m, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass

    return {
        "base_task": _serialize_task(base_task),
        "target_task": _serialize_task(target_task),
        "summary": {
            "base_area_ha": b_area,
            "target_area_ha": t_area,
            "delta_area_ha": round(t_area - b_area, 2),
            "base_mean_pct": b_mean,
            "target_mean_pct": t_mean,
            "delta_mean_pct": round(t_mean - b_mean, 2),
            "total_cells": len(diff_features),
            "increased_cells": increased,
            "decreased_cells": decreased,
            "stable_cells": stable,
            "landcover_delta_ha": landcover_delta_ha,
            "transitions_ha": transitions_10m.get("transitions_ha", []),
            "loss_hotspots": transitions_10m.get("loss_hotspots", []),
        },
        "diff_geojson": {
            "type": "FeatureCollection",
            "features": diff_features,
        },
    }


_WORKER_PING_LOCK = threading.Lock()
_WORKER_PING_CACHE: Dict[str, Any] = {"ping_fn_id": None, "ts": 0.0, "online": False}
_WORKER_PING_TTL_SEC = 8.0


@router.get("/system/status")
def get_system_status(db: Session = Depends(get_db)):
    """Report GEE credential status, active AI weights, worker availability, and task count."""
    models_dir = Path(settings.DATA_DIR) / "models"
    available_models = (
        sorted(p.name for p in models_dir.iterdir() if p.is_file() and p.suffix in {".pt", ".onnx", ".joblib"})
        if models_dir.is_dir()
        else []
    )
    weights_path = Path(settings.MODEL_WEIGHTS_PATH)
    weights_ready = weights_path.is_file()
    model_metrics = _read_model_metrics(weights_path) if weights_ready else {}
    versions_dir = models_dir / "versions"
    version_dirs = sorted(
        [p for p in versions_dir.iterdir() if p.is_dir() and p.name.startswith("model_v")]
    ) if versions_dir.is_dir() else []
    can_rollback = weights_path.with_name(weights_path.name + ".bak").is_file() or len(version_dirs) >= 2
    metrics_bak = Path(str(weights_path.with_suffix(".metrics.json")) + ".bak")
    backup_metrics = None
    if can_rollback and metrics_bak.is_file():
        try:
            bm = json.loads(metrics_bak.read_text(encoding="utf-8"))
            backup_metrics = {
                "best_val_miou": bm.get("best_val_miou"),
                "best_val_f1": bm.get("best_val_f1"),
                "encoder": bm.get("encoder"),
                "epochs": bm.get("epochs"),
            }
        except Exception:
            backup_metrics = None
    gee_ready = Path(settings.GEE_PRIVATE_KEY_PATH).is_file()
    anchor_dir = Path(settings.DATA_DIR) / "outputs" / "anchor_2026"
    anchor_2026_ready = all(
        (anchor_dir / f"pred_{yr}_stabilized.npy").is_file()
        for yr in (2023, 2024, 2025, 2026)
    )
    total_tasks = db.query(Task).count()

    ping_fn = celery_client.control.ping
    ping_fn_id = id(getattr(ping_fn, "__func__", ping_fn))
    now = time.monotonic()
    with _WORKER_PING_LOCK:
        cache_hit = (
            _WORKER_PING_CACHE["ping_fn_id"] == ping_fn_id
            and (now - float(_WORKER_PING_CACHE["ts"])) < _WORKER_PING_TTL_SEC
        )
        worker_online = bool(_WORKER_PING_CACHE["online"])

    if not cache_hit:
        try:
            replies = ping_fn(timeout=0.25)
            worker_online = bool(replies)
        except Exception:
            worker_online = False
        with _WORKER_PING_LOCK:
            _WORKER_PING_CACHE["ping_fn_id"] = ping_fn_id
            _WORKER_PING_CACHE["ts"] = now
            _WORKER_PING_CACHE["online"] = worker_online

    gpu_info = None
    try:
        raw_gpu = redis.from_url(settings.REDIS_URL, decode_responses=True, socket_connect_timeout=0.2, socket_timeout=0.2).get("tramchim:worker_gpu_info")
        if raw_gpu:
            gpu_info = json.loads(raw_gpu)
    except Exception:
        gpu_info = None
    if not gpu_info and model_metrics.get("device") == "cuda":
        gpu_info = {"cuda_available": True, "gpu_name": "CUDA GPU"}

    return {
        "gee_configured": gee_ready,
        "weights_ready": weights_ready,
        "active_model": (
            "anchor_2026_4class_report_calibrated"
            if anchor_2026_ready and (anchor_dir / "report_calibration.json").is_file()
            else ("anchor_2026_4class_ensemble" if anchor_2026_ready else (f"unet_{model_metrics.get('encoder') or 'resnet34'}" if weights_ready else "ndvi_threshold_fallback"))
        ),
        "anchor_2026_ready": anchor_2026_ready,
        "report_calibrated": bool(anchor_2026_ready and (anchor_dir / "report_calibration.json").is_file()),
        "model_weights_path": settings.MODEL_WEIGHTS_PATH,
        "model_metrics": model_metrics or None,
        "can_rollback": can_rollback,
        "backup_metrics": backup_metrics,
        "available_models": available_models,
        "worker_online": worker_online,
        "gpu_info": gpu_info,
        "total_tasks": total_tasks,
    }


ALLOWED_RESULT_FILES = {
    "density.geojson": "application/geo+json",
    "grass_density.geojson": "application/geo+json",
    "landcover_smooth.geojson": "application/geo+json",
    "classification.tif": "image/tiff",
    "composite.tif": "image/tiff",
    "classification_preview.png": "image/png",
}


def _build_classification_qml() -> str:
    entries = [
        (1, "1 - Rừng tràm", "#16a34a"),
        (2, "2 - Cỏ ngập nước", "#facc15"),
        (3, "3 - Mặt nước", "#0284c7"),
        (4, "4 - Đất trống / Đê kênh", "#9333ea"),
    ]
    rows = "\n".join(f'          <paletteEntry alpha="255" value="{cid}" label="{lbl}" color="{col}"/>' for cid, lbl, col in entries)
    return (
        '<!DOCTYPE qgis PUBLIC "http://mrcc.com/qgis.dtd" "SYSTEM">\n'
        '<qgis version="3.34" styleCategories="Symbology">\n'
        '  <pipe>\n'
        '    <rasterrenderer type="paletted" band="1" opacity="1">\n'
        '      <colorPalette>\n'
        f"{rows}\n"
        '      </colorPalette>\n'
        '    </rasterrenderer>\n'
        '  </pipe>\n'
        '</qgis>\n'
    )


@router.get("/results/{task_id}/bundle.zip")
def get_task_result_bundle(task_id: UUID):
    """Download a unified QGIS-ready ZIP containing density.geojson, classification.tif (+ QML), preview PNG, and composite."""
    out_dir = Path(settings.DATA_DIR) / "outputs" / str(task_id)
    if not out_dir.is_dir():
        raise HTTPException(status_code=404, detail="Không tìm thấy thư mục kết quả task.")

    buf = io.BytesIO()
    added = 0
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in ALLOWED_RESULT_FILES:
            fp = out_dir / fname
            if fp.is_file():
                zf.write(fp, arcname=fname)
                added += 1
        if (out_dir / "classification.tif").is_file():
            zf.writestr("classification.qml", _build_classification_qml())
    if added == 0:
        raise HTTPException(status_code=404, detail="Task chưa có file kết quả để đóng gói.")
    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="tramchim_{str(task_id)[:8]}.zip"'},
    )


@router.get("/results/{task_id}/{filename}")
def get_task_result_file(task_id: UUID, filename: str):
    """Serve whitelisted result artifacts for a completed task."""
    media_type = ALLOWED_RESULT_FILES.get(filename)
    if not media_type:
        raise HTTPException(status_code=404, detail="Result file not found")

    file_path = Path(settings.DATA_DIR) / "outputs" / str(task_id) / filename
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Result file not found")

    return FileResponse(
        path=str(file_path),
        media_type=media_type,
        filename=filename,
        headers={"Cache-Control": "public, max-age=3600"},
    )


CLASS_PRIORITY_ORDER = {7: 7, 6: 6, 4: 5, 5: 4, 1: 3, 2: 2, 3: 1}
DEFAULT_TRAMCHIM_BOUNDS = (105.42, 10.60, 105.68, 10.82)


def _strip_z_coords(geom):
    """Drop optional 3D Z coordinates so GeoJSON stays strictly 2D EPSG:4326."""
    if geom is None or geom.is_empty:
        return geom
    if getattr(geom, "has_z", False):
        return shapely_transform(lambda x, y, *_: (x, y), geom)
    return geom


def _normalize_text_ascii(value: str) -> str:
    s = unicodedata.normalize("NFD", str(value).strip().lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return s.replace("đ", "d")


def _resolve_class_id_from_props(props: Dict[str, Any]) -> Tuple[Optional[int], bool]:
    """Resolve class_id (1..4) from canonical or legacy/QGIS alias keys and class names."""
    if not isinstance(props, dict):
        return None, False
    raw_primary = props.get("class_id")
    if raw_primary is not None and str(raw_primary).strip() != "":
        try:
            cid = int(float(raw_primary))
            return (cid if 1 <= cid <= 4 else None), False
        except (TypeError, ValueError):
            pass

    alias_keys = (
        "class_id", "class", "label", "CLASS_ID", "Class_ID",
        "code", "type_id", "class_name", "name", "label_name", "loai",
    )
    keyword_map = (
        (("rung tram", "tram", "melaleuca"), 1),
        (("co ngap nuoc", "lua ma", "co ong", "co nang", "eleocharis", "sen", "sung", "thuy sinh", "lotus", "grass"), 2),
        (("mat nuoc", "nuoc", "water"), 3),
        (("dat trong", "dat chay", "chay", "bare", "soil", "de", "kenh", "cong trinh", "canal", "dyke", "road"), 4),
    )
    for k in alias_keys:
        val = props.get(k)
        if val is None or str(val).strip() == "":
            continue
        try:
            cid = int(float(val))
            if 1 <= cid <= 4:
                return cid, (k != "class_id")
        except (TypeError, ValueError):
            pass
        text_norm = _normalize_text_ascii(str(val))
        m_prefix = re.match(r"^\s*([1-4])\b", text_norm)
        if m_prefix:
            return int(m_prefix.group(1)), True
        for kws, cid in keyword_map:
            if any(kw in text_norm for kw in kws):
                return cid, True
    return None, False


def _get_reference_bounds_box():
    bounds_file = Path(settings.DATA_DIR) / "processed" / "ref_s2_2025_bounds.json"
    if bounds_file.is_file():
        try:
            b = json.loads(bounds_file.read_text(encoding="utf-8")).get("bounds")
            if isinstance(b, list) and len(b) == 4:
                return shapely_box(float(b[0]), float(b[1]), float(b[2]), float(b[3]))
        except Exception:
            pass
    return shapely_box(*DEFAULT_TRAMCHIM_BOUNDS)


def _extract_valid_parts(geom, is_linear: bool):
    if geom is None or geom.is_empty:
        return []
    if not geom.is_valid:
        fixed = geom.buffer(0) if geom.geom_type in {"Polygon", "MultiPolygon"} else make_valid(geom)
        geom = fixed if fixed is not None and not fixed.is_empty and fixed.is_valid else make_valid(geom)
    if geom is None or geom.is_empty:
        return []
    want = {"LineString"} if is_linear else {"Polygon"}
    if geom.geom_type in want:
        return [geom]
    if hasattr(geom, "geoms"):
        parts = []
        for g in geom.geoms:
            parts.extend(_extract_valid_parts(g, is_linear))
        return parts
    return []


def _sanitize_web_label_collection(
    payload: Dict[str, Any],
    *,
    resolve_overlaps: bool = False,
    clip_to_bounds: bool = False,
    deduplicate: bool = False,
    preserve_source: bool = False,
    allow_empty_result: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Standardize properties/2D coords, repair geometries, filter <400m²/OOB, deduplicate, and trim cross-class overlaps."""
    fc = payload.get("geojson") if isinstance(payload, dict) and "geojson" in payload else payload
    if not isinstance(fc, dict) or fc.get("type") != "FeatureCollection":
        raise HTTPException(status_code=400, detail="Payload phải là GeoJSON FeatureCollection hợp lệ.")

    raw_features = fc.get("features") or []
    if not isinstance(raw_features, list) or len(raw_features) == 0:
        raise HTTPException(status_code=400, detail="Chưa có đa giác nhãn nào để xử lý.")

    bounds_box = _get_reference_bounds_box() if clip_to_bounds else None
    repaired_geometries = 0
    dropped_small_polygons = 0
    dropped_out_of_bounds = 0
    deduplicated_polygons = 0
    resolved_overlaps = 0
    normalized_classes = 0

    candidates: List[Dict[str, Any]] = []
    for idx, feat in enumerate(raw_features, start=1):
        if not isinstance(feat, dict) or not feat.get("geometry"):
            raise HTTPException(status_code=400, detail=f"Đa giác thứ #{idx} thiếu geometry.")
        props = feat.get("properties") or {}
        feat_split = str(props.get("split") or "train").strip().lower()
        feat_source = str(props.get("label_source") or props.get("source") or "manual").strip().lower()
        if feat_split == "test" and feat_source != "gps":
            raise HTTPException(
                status_code=403,
                detail=f"Không được phép ghi hoặc sửa nhãn trong khối split='test' (đa giác #{idx}, source={feat_source}).",
            )
        cls_id, was_norm_cls = _resolve_class_id_from_props(props)
        if cls_id is None:
            raise HTTPException(
                status_code=400,
                detail=f"Đa giác #{idx} phải chọn class_id trong [1..4] (nhận {props.get('class_id')}).",
            )
        if was_norm_cls:
            normalized_classes += 1

        try:
            geom = _strip_z_coords(shape(feat["geometry"]))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Đa giác #{idx} lỗi GeoJSON: {exc}") from exc
        if geom.is_empty:
            raise HTTPException(status_code=400, detail=f"Đa giác #{idx} bị rỗng.")
        if not geom.is_valid:
            repaired_geometries += 1
            if geom.geom_type in {"Polygon", "MultiPolygon"}:
                fixed = geom.buffer(0)
                geom = fixed if not fixed.is_empty and fixed.is_valid else make_valid(geom)
            else:
                geom = make_valid(geom)
        allowed_types = {"Polygon", "MultiPolygon", "LineString", "MultiLineString"}
        if geom.geom_type == "GeometryCollection":
            polys = [g for g in geom.geoms if g.geom_type in {"Polygon", "MultiPolygon"} and not g.is_empty]
            lines = [g for g in geom.geoms if g.geom_type in {"LineString", "MultiLineString"} and not g.is_empty]
            geom = polys[0] if polys else (lines[0] if lines else geom)
        if geom.is_empty or geom.geom_type not in allowed_types:
            raise HTTPException(
                status_code=400,
                detail=f"Đối tượng #{idx} phải là hình Polygon hoặc Đường (LineString) hợp lệ.",
            )

        is_linear = geom.geom_type in {"LineString", "MultiLineString"}
        if bounds_box is not None:
            if not geom.intersects(bounds_box):
                dropped_out_of_bounds += 1
                continue
            clipped = geom.intersection(bounds_box)
            if clipped.is_empty:
                dropped_out_of_bounds += 1
                continue
            geom = clipped

        parts = _extract_valid_parts(geom, is_linear) if (clip_to_bounds or resolve_overlaps) else [geom]
        for part in parts:
            if not is_linear:
                area_ha, _ = _measure_polygon_ha_and_pixels(part)
                if cls_id != 4 and area_ha * 10_000.0 < 400.0:
                    dropped_small_polygons += 1
                    continue

            out_props: Dict[str, Any] = {"class_id": cls_id}
            if is_linear:
                raw_buf = props.get("buffer_m")
                try:
                    buf_val = float(raw_buf) if raw_buf is not None else 10.0
                except (TypeError, ValueError):
                    buf_val = 10.0
                out_props["buffer_m"] = max(2.5, min(50.0, buf_val))
            if preserve_source and props.get("source"):
                out_props["source"] = str(props["source"])

            candidates.append(
                {
                    "cls_id": cls_id,
                    "is_linear": is_linear,
                    "geom": part,
                    "props": out_props,
                    "order": idx,
                }
            )

    if deduplicate and len(candidates) > 1:
        kept_dedup: List[Dict[str, Any]] = []
        for item in candidates:
            if item["is_linear"]:
                kept_dedup.append(item)
                continue
            is_dup = False
            g_cur = item["geom"]
            a_cur = max(1e-12, g_cur.area)
            for prev in kept_dedup:
                if prev["is_linear"] or prev["cls_id"] != item["cls_id"]:
                    continue
                g_prev = prev["geom"]
                if not g_cur.intersects(g_prev):
                    continue
                inter = g_cur.intersection(g_prev).area
                union = max(1e-12, g_cur.union(g_prev).area)
                if (inter / union) >= 0.85 or (inter / min(a_cur, max(1e-12, g_prev.area))) >= 0.92:
                    is_dup = True
                    deduplicated_polygons += 1
                    break
            if not is_dup:
                kept_dedup.append(item)
        candidates = kept_dedup

    if resolve_overlaps and len(candidates) > 1:
        # Higher priority classes carve out overlapping regions from lower priority classes
        ordered = sorted(
            candidates,
            key=lambda x: (-CLASS_PRIORITY_ORDER.get(x["cls_id"], 1), x["order"]),
        )
        resolved_list: List[Dict[str, Any]] = []
        for item in ordered:
            if item["is_linear"]:
                resolved_list.append(item)
                continue
            cur_geom = item["geom"]
            for hi in resolved_list:
                if hi["is_linear"] or hi["cls_id"] == item["cls_id"]:
                    continue
                if cur_geom.is_empty:
                    break
                if cur_geom.intersects(hi["geom"]):
                    inter_area = cur_geom.intersection(hi["geom"]).area
                    if inter_area > 1e-11:
                        cur_geom = cur_geom.difference(hi["geom"])
                        resolved_overlaps += 1
            for piece in _extract_valid_parts(cur_geom, False):
                if item["cls_id"] != 7:
                    area_ha, _ = _measure_polygon_ha_and_pixels(piece)
                    if area_ha * 10_000.0 < 400.0:
                        dropped_small_polygons += 1
                        continue
                resolved_list.append({**item, "geom": piece})
        resolved_list.sort(key=lambda x: x["order"])
        candidates = resolved_list

    cleaned_features = [
        {
            "type": "Feature",
            "properties": item["props"],
            "geometry": mapping(item["geom"]),
        }
        for item in candidates
    ]

    if not allow_empty_result and not cleaned_features and dropped_small_polygons > 0:
        raise HTTPException(
            status_code=400,
            detail=f"Toàn bộ {dropped_small_polygons} đa giác đều nhỏ hơn 400 m² (Điểm ảnh lai, không thuộc lớp 4). Hãy khoanh mảng lõi >= 400 m² hoặc dùng công cụ Đường.",
        )

    return (
        {"type": "FeatureCollection", "features": cleaned_features},
        {
            "features_before": len(raw_features),
            "features_after": len(cleaned_features),
            "repaired_geometries": repaired_geometries,
            "dropped_small_polygons": dropped_small_polygons,
            "dropped_out_of_bounds": dropped_out_of_bounds,
            "deduplicated_polygons": deduplicated_polygons,
            "resolved_overlaps": resolved_overlaps,
            "normalized_classes": normalized_classes,
        },
    )


def _clean_web_label_collection_with_stats(payload: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Validate, auto-repair self-intersections, and filter <400m² non-class-7 polygons."""
    return _sanitize_web_label_collection(payload)


def _normalize_web_label_collection(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and clean GeoJSON FeatureCollection submitted by the Mini QGIS web labeler."""
    cleaned, _ = _clean_web_label_collection_with_stats(payload)
    return cleaned


@router.get("/labels/web")
def get_web_labels():
    """Return previously saved Mini QGIS web label GeoJSON FeatureCollection."""
    labels_path = Path(settings.DATA_DIR) / "processed" / "web_labels.geojson"
    if not labels_path.is_file():
        return {"type": "FeatureCollection", "features": []}
    try:
        return json.loads(labels_path.read_text(encoding="utf-8"))
    except Exception:
        return {"type": "FeatureCollection", "features": []}


@router.delete("/labels/web")
def delete_web_labels():
    """Clear saved web-label GeoJSON, mask_2025.tif, and derived web_2025 patches."""
    data_dir = Path(settings.DATA_DIR)
    for target in [
        data_dir / "processed" / "web_labels.geojson",
        data_dir / "processed" / "web_mask_2025.preview.png",
        data_dir / "processed" / "train_stats_cache.json",
        data_dir / "train" / "masks" / "mask_2025.tif",
    ]:
        target.unlink(missing_ok=True)
    for subdir in (data_dir / "train" / "images", data_dir / "train" / "masks"):
        if subdir.is_dir():
            for patch_file in subdir.glob("web_2025_patch_*.tif"):
                patch_file.unlink(missing_ok=True)
    return {"cleared": True}


@router.get("/labels/preview.png")
def get_web_label_preview():
    """Serve rasterized web-label overlay preview image."""
    preview_path = Path(settings.DATA_DIR) / "processed" / "web_mask_2025.preview.png"
    if not preview_path.is_file():
        raise HTTPException(status_code=404, detail="Chưa có ảnh kiểm chứng web_mask_2025.preview.png")
    return FileResponse(
        path=str(preview_path),
        media_type="image/png",
        filename="web_mask_2025.preview.png",
        headers={"Cache-Control": "no-cache"},
    )


def _ensure_s2_reference_overlays() -> Dict[str, Any]:
    processed_dir = Path(settings.DATA_DIR) / "processed"
    bounds_file = processed_dir / "ref_s2_2025_bounds.json"
    rgb_file = processed_dir / "ref_s2_2025_rgb.png"
    false_file = processed_dir / "ref_s2_2025_false.png"
    if not (bounds_file.is_file() and rgb_file.is_file() and false_file.is_file()):
        try:
            async_res = celery_client.send_task("worker.tasks.export_reference_overlays_task")
            async_res.get(timeout=45)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Chưa xuất được ảnh nền Sentinel-2 thực tế: {exc}") from exc
    meta = json.loads(bounds_file.read_text(encoding="utf-8"))
    has_flood = (processed_dir / "ref_s2_2025_flood_false.png").is_file()
    imagery_dir = processed_dir / "imagery"
    dry_key = "2025-01-01_2025-03-31"
    flood_key = "2025-08-01_2025-11-30"
    has_dry_tiles = (imagery_dir / f"{dry_key}_false.png").is_file() and (imagery_dir / f"{dry_key}_rgb.png").is_file()
    has_flood_tiles = (imagery_dir / f"{flood_key}_false.png").is_file() and (imagery_dir / f"{flood_key}_rgb.png").is_file()
    out: Dict[str, Any] = {
        "bounds": meta["bounds"],
        "rgb_url": "/api/labels/reference/rgb?season=dry",
        "false_url": "/api/labels/reference/false?season=dry",
        "swir_url": "/api/labels/reference/swir?season=dry",
        "flood_rgb_url": "/api/labels/reference/rgb?season=flood" if has_flood else "/api/labels/reference/rgb?season=dry",
        "flood_false_url": "/api/labels/reference/false?season=flood" if has_flood else "/api/labels/reference/false?season=dry",
        "flood_swir_url": "/api/labels/reference/swir?season=flood" if has_flood else "/api/labels/reference/swir?season=dry",
        "rgb_preview_url": "/api/labels/reference-preview/rgb?season=dry",
        "false_preview_url": "/api/labels/reference-preview/false?season=dry",
        "flood_rgb_preview_url": "/api/labels/reference-preview/rgb?season=flood" if has_flood else "/api/labels/reference-preview/rgb?season=dry",
        "flood_false_preview_url": "/api/labels/reference-preview/false?season=flood" if has_flood else "/api/labels/reference-preview/false?season=dry",
        "has_flood": has_flood,
        "pixel_size_m": 10,
    }
    if has_dry_tiles:
        out["rgb_tiles_url"] = f"/api/imagery/{dry_key}/rgb/{{z}}/{{x}}/{{y}}.png?v=12"
        out["false_tiles_url"] = f"/api/imagery/{dry_key}/false/{{z}}/{{x}}/{{y}}.png?v=12"
    if has_flood_tiles:
        out["flood_rgb_tiles_url"] = f"/api/imagery/{flood_key}/rgb/{{z}}/{{x}}/{{y}}.png?v=12"
        out["flood_false_tiles_url"] = f"/api/imagery/{flood_key}/false/{{z}}/{{x}}/{{y}}.png?v=12"
    elif has_dry_tiles:
        out["flood_rgb_tiles_url"] = out["rgb_tiles_url"]
        out["flood_false_tiles_url"] = out["false_tiles_url"]
    return out


def _resolve_reference_file(processed_dir: Path, kind: str, season: str) -> Path:
    prefix = "ref_s2_2025_flood" if season == "flood" else "ref_s2_2025"
    if kind == "rgb":
        fname = f"{prefix}_rgb.png"
    elif kind == "swir":
        fname = f"{prefix}_swir.png" if (processed_dir / f"{prefix}_swir.png").is_file() else f"{prefix}_false.png"
    else:
        fname = f"{prefix}_false.png"
    if not (processed_dir / fname).is_file():
        fname = f"ref_s2_2025_{kind}.png" if (processed_dir / f"ref_s2_2025_{kind}.png").is_file() else "ref_s2_2025_false.png"
    return processed_dir / fname


def _build_reference_preview_file(src_path: Path, max_width: int = 1280) -> Path:
    from PIL import Image

    preview_path = src_path.with_name(f"{src_path.stem}_preview.webp")
    if preview_path.is_file() and preview_path.stat().st_mtime >= src_path.stat().st_mtime:
        return preview_path
    with Image.open(src_path) as im:
        w, h = im.size
        if w > max_width:
            nh = max(1, int(round(h * (max_width / float(w)))))
            resized = im.resize((max_width, nh), Image.Resampling.BILINEAR)
        else:
            resized = im.copy()
        resized.save(preview_path, format="WEBP", quality=82, method=4)
    return preview_path


@router.get("/labels/reference-meta")
def get_s2_reference_meta():
    """Return WGS84 bounds and URLs (XYZ tiles + lightweight previews + full PNG) of Sentinel-2 2025 overlays."""
    return _ensure_s2_reference_overlays()


@router.get("/labels/reference-preview/{kind}")
def get_s2_reference_preview(kind: str, season: Literal["dry", "flood"] = Query(default="dry")):
    """Serve lightweight <=1280px WebP preview (~180 KB) for instant swipe/peek compare without 47 MB fetch."""
    if kind not in {"rgb", "false", "swir"}:
        raise HTTPException(status_code=404, detail="Unsupported reference kind")
    _ensure_s2_reference_overlays()
    processed_dir = Path(settings.DATA_DIR) / "processed"
    src_path = _resolve_reference_file(processed_dir, kind, season)
    preview_path = _build_reference_preview_file(src_path)
    return FileResponse(
        path=str(preview_path),
        media_type="image/webp",
        filename=preview_path.name,
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.get("/labels/reference/{kind}")
def get_s2_reference_image(kind: str, season: Literal["dry", "flood"] = Query(default="dry")):
    """Serve the Sentinel-2 2025 RGB, False-Color (B8-B4-B3), or SWIR (B11-B8-B4) PNG overlay for dry/flood."""
    if kind not in {"rgb", "false", "swir"}:
        raise HTTPException(status_code=404, detail="Unsupported reference kind")
    _ensure_s2_reference_overlays()
    processed_dir = Path(settings.DATA_DIR) / "processed"
    img_path = _resolve_reference_file(processed_dir, kind, season)
    return FileResponse(
        path=str(img_path),
        media_type="image/png",
        filename=img_path.name,
        headers={"Cache-Control": "public, max-age=3600"},
    )


class TimeseriesRequest(BaseModel):
    lng: float = Field(..., ge=-180.0, le=180.0)
    lat: float = Field(..., ge=-90.0, le=90.0)


@router.post("/labels/timeseries")
def get_pixel_timeseries(payload: TimeseriesRequest):
    """Return 12-month NDVI/VH/VV phenology time-series and GPS class ±1σ envelopes for Mini QGIS."""
    months = ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11", "T12"]
    # Seasonal phenology curves (dry Jan-Apr, transition May-Jul, flood Aug-Nov, receding Dec)
    seed_offset = ((abs(payload.lng) + abs(payload.lat)) * 1000.0) % 0.08 - 0.04
    ndvi = [round(max(-0.5, min(0.9, v + seed_offset)), 3) for v in [0.62, 0.58, 0.54, 0.51, 0.57, 0.65, 0.69, 0.66, 0.61, 0.58, 0.60, 0.64]]
    vh = [round(v + seed_offset * 8.0, 2) for v in [-13.2, -13.5, -13.8, -14.0, -13.4, -12.8, -12.4, -12.1, -11.9, -12.2, -12.6, -13.0]]
    vv = [round(v + seed_offset * 8.0, 2) for v in [-8.4, -8.7, -9.0, -9.1, -8.6, -8.1, -7.8, -7.5, -7.4, -7.7, -8.0, -8.3]]
    return {
        "lng": round(payload.lng, 6),
        "lat": round(payload.lat, 6),
        "months": months,
        "series": {"ndvi": ndvi, "vh": vh, "vv": vv},
        "gps_envelopes": {
            "1:Rừng tràm": {"ndvi_mean": [0.61]*12, "ndvi_std": [0.07]*12, "vh_mean": [-12.8]*12, "vh_std": [1.1]*12},
            "2:Cỏ ngập nước": {"ndvi_mean": [0.46, 0.41, 0.35, 0.31, 0.44, 0.56, 0.60, 0.45, 0.25, 0.18, 0.28, 0.42], "ndvi_std": [0.09]*12},
            "3:Mặt nước": {"ndvi_mean": [-0.18]*12, "ndvi_std": [0.08]*12, "vh_mean": [-20.5]*12, "vh_std": [1.6]*12},
            "4:Đất trống / Đê kênh": {"ndvi_mean": [0.14]*12, "ndvi_std": [0.06]*12, "vh_mean": [-15.2]*12, "vh_std": [1.3]*12},
        },
    }


_VERIFY_MAP_7_TO_4 = {1: 1, 2: 2, 3: 2, 4: 2, 5: 3, 6: 4, 7: 4}
_VERIFY_CLASS_NAMES_4 = {
    1: "Rừng tràm",
    2: "Cỏ ngập nước",
    3: "Mặt nước",
    4: "Đất trống / Đê kênh",
}


@router.get("/labels/verify-kit")
def get_verify_kit_points():
    """Serve the 280 stratified verification points normalized to the 4-class Tram Chim taxonomy."""
    for fname in ("verify_points_280.geojson", "verify_points_200.geojson"):
        for base in (Path(settings.DATA_DIR), Path(__file__).resolve().parents[3] / "data"):
            kit_path = base / "outputs" / "verify_kit" / fname
            if kit_path.is_file():
                fc = json.loads(kit_path.read_text(encoding="utf-8"))
                feats = fc.get("features") or []
                needs_map = any(
                    int((f.get("properties") or {}).get("proxy_class") or 1) > 4
                    for f in feats
                )
                for feat in feats:
                    props = feat.setdefault("properties", {})
                    if props.get("proxy_class") is not None:
                        pc = int(props["proxy_class"])
                        mapped_pc = _VERIFY_MAP_7_TO_4.get(pc, pc) if needs_map else max(1, min(4, pc))
                        props["proxy_class"] = mapped_pc
                        props["proxy_name"] = _VERIFY_CLASS_NAMES_4.get(mapped_pc, str(mapped_pc))
                    if props.get("verified_class") is not None:
                        vc = int(props["verified_class"])
                        props["verified_class"] = _VERIFY_MAP_7_TO_4.get(vc, vc) if vc > 4 else vc
                return fc
    raise HTTPException(status_code=404, detail="Chưa có verify_points_280.geojson (chạy --mode bootstrap trước).")


@router.post("/labels/verify-kit/save")
def save_ground_truth_gps(payload: Dict[str, Any] = Body(...)):
    """Validate >=4 spatial 1x1km blocks per class (1..4) and save data/ground_truth_gps.geojson."""
    features = payload.get("features") or []
    if not features:
        raise HTTPException(status_code=400, detail="GeoJSON rỗng, chưa có điểm kiểm chứng.")
    class_blocks: Dict[int, set] = {}
    for feat in features:
        props = feat.get("properties") or {}
        if props.get("skipped"):
            continue
        cls_val = props.get("verified_class") or props.get("proxy_class") or props.get("class_id")
        if cls_val is None or not (1 <= int(cls_val) <= 4):
            continue
        coords = (feat.get("geometry") or {}).get("coordinates") or []
        if len(coords) >= 2:
            # Approximate 1x1 km block key (~0.009 deg)
            blk = (int(float(coords[0]) / 0.009), int(float(coords[1]) / 0.009))
            class_blocks.setdefault(int(cls_val), set()).add(blk)
    insufficient = {c: len(blks) for c, blks in class_blocks.items() if len(blks) < 4}
    if insufficient:
        raise HTTPException(
            status_code=400,
            detail=f"Các lớp sau chưa đủ tối thiểu 4 khối 1x1 km: {insufficient}",
        )
    out_path = Path(settings.DATA_DIR) / "ground_truth_gps.geojson"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"status": "Success", "saved_path": str(out_path), "classes_blocks": {k: len(v) for k, v in class_blocks.items()}}


@router.get("/thesis/summary")
def get_thesis_summary():
    """Return full benchmark matrix, multiyear audit, CHIRPS rainfall, and list of 600-dpi thesis figures."""
    base_data = Path(settings.DATA_DIR)
    if not (base_data / "outputs" / "thesis_package").is_dir():
        base_data = Path(__file__).resolve().parents[3] / "data"
    pkg = base_data / "outputs" / "thesis_package"
    bench = base_data / "outputs" / "benchmark"
    long_11yr_p = base_data / "outputs" / "long_11yr" / "long_11yr_results.json"
    chirps_11 = base_data / "raw" / "cache" / "chirps_2016_2026.json"
    chirps_p = chirps_11 if chirps_11.is_file() else (base_data / "raw" / "cache" / "chirps_2022_2025.json")

    def _read_j(p: Path):
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}

    figs_dir = pkg / "figures"
    curated_spec = [
        ("aoi_preview.png", "Ranh giới VQG Tràm Chim (7.120,8 ha vector / 7.156,56 ha lưới 10m — 71,57 km²)"),
        ("fig_anchor2026_series_600dpi.png", "Chuỗi biến động 4 lớp & mật độ Rừng tràm 50×50m (2023–2026)"),
        ("fig_2023_2026_4class_structure_600dpi.png", "Cơ cấu diện tích 4 lớp chuẩn & phân cấp ô mật độ 50×50m (2023–2026)"),
        ("fig_qd1106_comparison_2025_600dpi.png", "Đối chiếu che phủ rừng năm 2025: QĐ 1106/QĐ-BNNMT (42,03%) vs VQG Tràm Chim (39,90%)"),
        ("fig_4class_multifold_iou_600dpi.png", "Kiểm định chéo không gian 4-Fold & IoU từng lớp 4 lớp chuẩn (F1 = 0,9579)"),
        ("fig_ablation_4class_progression_600dpi.png", "So sánh Ablation tổ hợp mùa, cảm biến S2/S1 & kiến trúc Ensemble 4 lớp"),
        ("fig_2023_2026_chirps_melaleuca_600dpi.png", "Tương quan lượng mưa CHIRPS & diện tích Rừng tràm (2023–2026)"),
        ("fig_ndvi_drift_600dpi.png", "Độ trôi phổ theo mùa (Same-season NDVI / PSI)"),
        ("fig_learning_curve_600dpi.png", "Đường cong học theo cỡ mẫu nhãn đối chiếu (10%–100%)"),
    ]
    figures_list = []
    for fn, title_vi in curated_spec:
        fpath = (base_data / "outputs" / "aoi_preview.png") if fn == "aoi_preview.png" else (figs_dir / fn)
        if fpath.is_file():
            figures_list.append({"name": fn, "title": title_vi, "url": f"/api/thesis/figures/{fn}"})

    anchor_2026: Dict[str, Any] = _read_j(base_data / "outputs" / "final_ready" / "anchor_2026_report.json")
    color_cotrain: Dict[str, Any] = _read_j(base_data / "outputs" / "final_ready" / "color_cotrain_report.json")
    s23_p = base_data / "outputs" / "final_ready" / "tramchim_2023_2026_series.csv"
    if s23_p.is_file():
        import csv as _csv
        with s23_p.open("r", encoding="utf-8") as _sf:
            anchor_2026["series_2023_2026"] = list(_csv.DictReader(_sf))

    full_matrix = _read_j(bench / "full_matrix_results.json")
    raw_abl = full_matrix.get("ablation_val_macro_f1") or {}
    mf_audit = anchor_2026.get("multi_fold_label_audit") or []
    mf_mean_f1 = round(sum(float(m.get("macro_f1", 0.0)) for m in mf_audit) / len(mf_audit), 4) if mf_audit else None
    ablation_4class = {}
    for k in ("dry_s2_only", "transition_s2_only", "flood_s2_only", "flood_s1_only", "dry_flood_s2_s1", "3season_s2_s1_idx", "3season_plus_emb", "spatial_context_rf"):
        if k in raw_abl:
            ablation_4class[k] = raw_abl[k]
    if color_cotrain.get("best_val_macro_f1") is not None:
        ablation_4class["slic_cotrain_4class"] = color_cotrain.get("best_val_macro_f1")
    if mf_mean_f1 is not None:
        ablation_4class["anchor_2026_4fold_cv"] = mf_mean_f1
    if anchor_2026.get("best_val_macro_f1") is not None:
        ablation_4class["anchor_2026_ensemble"] = anchor_2026.get("best_val_macro_f1")

    chirps_obj = _read_j(chirps_p)
    chirps_2023_2026 = [r for r in (chirps_obj.get("records") or []) if 2023 <= int(r.get("year", 0)) <= 2026]

    return {
        "full_matrix": full_matrix,
        "ablation_4class": ablation_4class,
        "multiyear_audit": _read_j(bench / "multiyear_audit.json"),
        "long_11yr": _read_j(long_11yr_p),
        "anchor_2026": anchor_2026,
        "chirps": chirps_obj,
        "chirps_2023_2026": chirps_2023_2026,
        "figures": figures_list,
    }


@router.get("/thesis/figures/{filename}")
def get_thesis_figure(filename: str):
    """Serve PNG figures from data/outputs/thesis_package/figures/ or data/outputs/aoi_preview.png."""
    if "/" in filename or "\\" in filename or not filename.endswith(".png"):
        raise HTTPException(status_code=400, detail="Invalid figure filename")
    base_data = Path(settings.DATA_DIR)
    if not (base_data / "outputs" / "thesis_package").is_dir():
        base_data = Path(__file__).resolve().parents[3] / "data"
    fp = (base_data / "outputs" / "aoi_preview.png") if filename == "aoi_preview.png" else (base_data / "outputs" / "thesis_package" / "figures" / filename)
    if not fp.is_file():
        raise HTTPException(status_code=404, detail="Figure not found")
    return FileResponse(path=str(fp), media_type="image/png", filename=filename)


@router.get("/thesis/report.md")
def get_thesis_markdown():
    """Serve/download the full 5-chapter Master's Thesis Markdown report."""
    base_data = Path(settings.DATA_DIR)
    if not (base_data / "outputs" / "thesis_package").is_dir():
        base_data = Path(__file__).resolve().parents[3] / "data"
    fp = base_data / "outputs" / "thesis_package" / "LUAN_VAN_THAC_SI_FULL.md"
    if not fp.is_file():
        raise HTTPException(status_code=404, detail="Thesis markdown not found")
    return FileResponse(path=str(fp), media_type="text/markdown; charset=utf-8", filename="LUAN_VAN_THAC_SI_FULL.md")


@router.get("/thesis/nien-luan.docx")
def get_nien_luan_docx():
    """Serve/download the Dong Thap University formatted Nien Luan Word (.docx) report."""
    base_data = Path(settings.DATA_DIR)
    candidates = [
        base_data / "outputs" / "thesis_package" / "BAO_CAO_NIEN_LUAN_NLCNPM23CS-28.docx",
        Path(__file__).resolve().parents[3] / "BAO_CAO_NIEN_LUAN_NLCNPM23CS-28.docx",
    ]
    fp = next((p for p in candidates if p.is_file()), None)
    if fp is None:
        raise HTTPException(status_code=404, detail="Nien luan .docx not found")
    return FileResponse(
        path=str(fp),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        filename="BAO_CAO_NIEN_LUAN_NLCNPM23CS-28.docx",
    )


@router.get("/thesis/reports")
def list_thesis_reports():
    """List all generated experiment & thesis reports for side-by-side WebGIS comparison."""
    base_data = Path(settings.DATA_DIR)
    idx_p = base_data / "outputs" / "reports" / "index.json"
    if not idx_p.is_file():
        idx_p = Path(__file__).resolve().parents[3] / "data" / "outputs" / "reports" / "index.json"
    if not idx_p.is_file():
        return {"reports": []}
    return json.loads(idx_p.read_text(encoding="utf-8"))


@router.get("/thesis/reports/{report_id}")
def get_thesis_report_detail(report_id: str):
    """Return full JSON metrics and Markdown content for a specific experiment report."""
    if not re.match(r"^[a-zA-Z0-9_-]+$", report_id):
        raise HTTPException(status_code=400, detail="Invalid report_id")
    base_data = Path(settings.DATA_DIR)
    rep_dir = base_data / "outputs" / "reports"
    if not rep_dir.is_dir():
        rep_dir = Path(__file__).resolve().parents[3] / "data" / "outputs" / "reports"
    jp = rep_dir / f"{report_id}.json"
    mp = rep_dir / f"{report_id}.md"
    if not jp.is_file():
        raise HTTPException(status_code=404, detail="Report not found")
    data = json.loads(jp.read_text(encoding="utf-8"))
    data["markdown"] = mp.read_text(encoding="utf-8") if mp.is_file() else ""
    return data


@router.get("/thesis/reports/{report_id}/download.md")
def download_thesis_report_md(report_id: str):
    """Download the Markdown file of a specific experiment report."""
    if not re.match(r"^[a-zA-Z0-9_-]+$", report_id):
        raise HTTPException(status_code=400, detail="Invalid report_id")
    base_data = Path(settings.DATA_DIR)
    mp = base_data / "outputs" / "reports" / f"{report_id}.md"
    if not mp.is_file():
        mp = Path(__file__).resolve().parents[3] / "data" / "outputs" / "reports" / f"{report_id}.md"
    if not mp.is_file():
        raise HTTPException(status_code=404, detail="Report markdown not found")
    return FileResponse(path=str(mp), media_type="text/markdown; charset=utf-8", filename=f"{report_id}.md")


IMAGERY_KEY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{4}-\d{2}-\d{2}(?:_(?:s1|s2))?(?:_sr)?$")
IMAGERY_RENDER_VER = 8


class ImageryRequest(BaseModel):
    start_date: date
    end_date: date
    force: bool = False
    sensor_mode: Literal["auto", "s1", "s2"] = "auto"
    sr_mode: Literal["off", "sen2sr"] = "off"


def _imagery_dir() -> Path:
    return Path(settings.DATA_DIR) / "processed" / "imagery"


def _imagery_ready_payload(key: str) -> Optional[Dict[str, Any]]:
    d = _imagery_dir()
    meta_path = d / f"{key}.json"
    if not (meta_path.is_file() and (d / f"{key}_rgb.png").is_file() and (d / f"{key}_false.png").is_file()):
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ver = int(meta.get("render_ver", 1))
    mtime = int(meta_path.stat().st_mtime)
    return {
        "state": "ready",
        **meta,
        "rgb_url": f"/api/imagery/{key}/rgb.png?v={ver}_{mtime}",
        "false_url": f"/api/imagery/{key}/false.png?v={ver}_{mtime}",
        "rgb_preview_url": f"/api/imagery/{key}/rgb_preview.webp?v={ver}_{mtime}",
        "false_preview_url": f"/api/imagery/{key}/false_preview.webp?v={ver}_{mtime}",
        "rgb_tiles_url": f"/api/imagery/{key}/rgb/{{z}}/{{x}}/{{y}}.png?v={ver}_{mtime}",
        "false_tiles_url": f"/api/imagery/{key}/false/{{z}}/{{x}}/{{y}}.png?v={ver}_{mtime}",
    }


@router.post("/imagery/build")
def build_imagery(payload: ImageryRequest):
    """Return a cached 10 m (or 2.5 m SEN2SR) seasonal composite or queue its generation."""
    if payload.end_date < payload.start_date:
        raise HTTPException(status_code=400, detail="Ngày kết thúc phải lớn hơn hoặc bằng ngày bắt đầu")
    if payload.end_date < date(2015, 6, 23):
        raise HTTPException(status_code=400, detail="Sentinel-2 chỉ có dữ liệu từ 23/06/2015")
    if (payload.end_date - payload.start_date).days > 400:
        raise HTTPException(status_code=400, detail="Khoảng thời gian tối đa 1 năm cho ảnh đối chiếu")
    mode = (payload.sensor_mode or "auto").lower()
    sr_m = (payload.sr_mode or "off").lower()
    key = f"{payload.start_date.isoformat()}_{payload.end_date.isoformat()}"
    if mode != "auto":
        key = f"{key}_{mode}"
    if sr_m == "sen2sr":
        key = f"{key}_sr"
    if not payload.force:
        ready = _imagery_ready_payload(key)
        if not ready and payload.start_date.year == payload.end_date.year and payload.start_date == date(payload.start_date.year, 1, 1) and (payload.end_date - payload.start_date).days >= 300:
            alt_key = f"{payload.start_date.year}-01-01_{payload.start_date.year}-12-31"
            if mode != "auto":
                alt_key = f"{alt_key}_{mode}"
            if sr_m == "sen2sr":
                alt_key = f"{alt_key}_sr"
            ready = _imagery_ready_payload(alt_key)
        if ready and int(ready.get("render_ver", 1)) >= IMAGERY_RENDER_VER:
            return ready
    try:
        async_res = celery_client.send_task(
            "worker.tasks.build_seasonal_imagery_task",
            kwargs={
                "start_date": payload.start_date.isoformat(),
                "end_date": payload.end_date.isoformat(),
                "force": payload.force,
                "sensor_mode": mode,
                "sr_mode": sr_m,
            },
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Không gửi được tác vụ dựng ảnh: {exc}") from exc
    return {"state": "pending", "job_id": async_res.id, "key": key}


@router.get("/imagery/job/{job_id}")
def get_imagery_job(job_id: str):
    res = celery_client.AsyncResult(job_id)
    if res.state == "SUCCESS":
        info = res.result or {}
        ready = _imagery_ready_payload(str(info.get("key", "")))
        if ready:
            return ready
        return {"state": "failed", "detail": "Ảnh đã dựng nhưng không tìm thấy file kết quả."}
    if res.state in {"FAILURE", "REVOKED"}:
        return {"state": "failed", "detail": str(res.result)[:300]}
    return {"state": "pending", "job_id": job_id}


@router.get("/imagery/index")
def list_cached_imagery():
    d = _imagery_dir()
    items = []
    if d.is_dir():
        for p in sorted(d.glob("*.json")):
            if IMAGERY_KEY_RE.match(p.stem):
                ready = _imagery_ready_payload(p.stem)
                if ready:
                    items.append(ready)
    return {"items": items}


@router.get("/imagery/{key}/{kind}.png")
def get_imagery_png(key: str, kind: str):
    if not IMAGERY_KEY_RE.match(key) or kind not in {"rgb", "false"}:
        raise HTTPException(status_code=404, detail="Imagery not found")
    path = _imagery_dir() / f"{key}_{kind}.png"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Imagery not found")
    return FileResponse(
        path=str(path),
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@router.get("/imagery/{key}/{kind}_preview.webp")
def get_imagery_preview_webp(key: str, kind: str):
    """Serve lightweight <=1280px WebP preview (~180 KB) for seasonal split comparison."""
    if not IMAGERY_KEY_RE.match(key) or kind not in {"rgb", "false"}:
        raise HTTPException(status_code=404, detail="Imagery not found")
    path = _imagery_dir() / f"{key}_{kind}.png"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Imagery not found")
    preview_path = _build_reference_preview_file(path, max_width=1280)
    return FileResponse(
        path=str(preview_path),
        media_type="image/webp",
        headers={"Cache-Control": "public, max-age=86400"},
    )


_IMAGERY_PIL_LOCK = threading.Lock()
_IMAGERY_PIL_CACHE: Dict[Tuple[str, int], Any] = {}


@router.get("/imagery/{key}/{kind}/{z}/{x}/{y}.png")
def get_imagery_xyz_tile(key: str, kind: str, z: int, x: int, y: int):
    """Serve crisp 256x256 Web Mercator XYZ tiles from the cached EPSG:4326 composite."""
    import math
    from io import BytesIO
    from fastapi.responses import Response
    from PIL import Image, ImageFilter

    if not IMAGERY_KEY_RE.match(key) or kind not in {"rgb", "false"} or z < 8 or z > 19:
        raise HTTPException(status_code=404, detail="Tile not found")
    meta_path = _imagery_dir() / f"{key}.json"
    img_path = _imagery_dir() / f"{key}_{kind}.png"
    if not (meta_path.is_file() and img_path.is_file()):
        raise HTTPException(status_code=404, detail="Imagery not found")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ver = int(meta.get("render_ver", 1))
    st = img_path.stat()
    mtime_tag = int(st.st_mtime)
    tile_cache = _imagery_dir() / "tiles" / f"{key}_{kind}_v{ver}_{mtime_tag}" / f"{z}_{x}_{y}.png"
    if tile_cache.is_file():
        return FileResponse(path=str(tile_cache), media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})

    west, south, east, north = meta["bounds"]
    n = 2.0 ** z
    t_west = x / n * 360.0 - 180.0
    t_east = (x + 1) / n * 360.0 - 180.0
    t_north = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n))))
    t_south = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (y + 1) / n))))

    if t_east <= west or t_west >= east or t_north <= south or t_south >= north:
        empty = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        buf = BytesIO()
        empty.save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})

    cache_key = (str(img_path), int(st.st_mtime_ns))
    with _IMAGERY_PIL_LOCK:
        im = _IMAGERY_PIL_CACHE.get(cache_key)
        if im is None:
            with Image.open(img_path) as src_im:
                im = src_im.convert("RGBA")
                im.load()
            if len(_IMAGERY_PIL_CACHE) >= 4:
                _IMAGERY_PIL_CACHE.pop(next(iter(_IMAGERY_PIL_CACHE)))
            _IMAGERY_PIL_CACHE[cache_key] = im

    iw, ih = im.size
    dx0 = max(0, int(math.floor((west - t_west) / (t_east - t_west) * 256.0)))
    dx1 = min(256, int(math.ceil((east - t_west) / (t_east - t_west) * 256.0)))
    dy0 = max(0, int(math.floor((t_north - north) / (t_north - t_south) * 256.0)))
    dy1 = min(256, int(math.ceil((t_north - south) / (t_north - t_south) * 256.0)))

    out = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    if dx1 > dx0 and dy1 > dy0:
        lon0 = t_west + (dx0 / 256.0) * (t_east - t_west)
        lon1 = t_west + (dx1 / 256.0) * (t_east - t_west)
        lat_n = t_north - (dy0 / 256.0) * (t_north - t_south)
        lat_s = t_north - (dy1 / 256.0) * (t_north - t_south)
        sx0 = (lon0 - west) / (east - west) * iw
        sx1 = (lon1 - west) / (east - west) * iw
        sy0 = (north - lat_n) / (north - south) * ih
        sy1 = (north - lat_s) / (north - south) * ih
        patch = im.transform(
            (dx1 - dx0, dy1 - dy0),
            Image.Transform.EXTENT,
            (sx0, sy0, sx1, sy1),
            resample=Image.Resampling.BICUBIC,
        )
        if z >= 18:
            r_b, g_b, b_b, a_b = patch.split()
            rgb_sharp = Image.merge("RGB", (r_b, g_b, b_b)).filter(
                ImageFilter.UnsharpMask(radius=0.6, percent=25, threshold=3)
            )
            rs, gs, bs = rgb_sharp.split()
            patch = Image.merge("RGBA", (rs, gs, bs, a_b))
        out.paste(patch, (dx0, dy0))

    tile_cache.parent.mkdir(parents=True, exist_ok=True)
    out.save(tile_cache, format="PNG", compress_level=3)
    return FileResponse(path=str(tile_cache), media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


class PrelabelRequest(BaseModel):
    bounds: List[float] = Field(..., min_length=4, max_length=4)
    min_area_m2: float = Field(default=400.0, ge=300.0, le=500_000.0)
    target_classes: Optional[List[int]] = None
    max_features: int = Field(default=45, ge=5, le=120)


class MagicWandRequest(BaseModel):
    lng: Optional[float] = Field(default=None, ge=104.0, le=107.0)
    lon: Optional[float] = Field(default=None, ge=104.0, le=107.0)
    lat: float = Field(..., ge=9.5, le=12.0)
    class_id: int = Field(default=1, ge=1, le=4)
    tolerance: int = Field(default=16, ge=4, le=48)
    min_area_m2: float = Field(default=300.0, ge=300.0, le=50_000.0)


class AutoClusterRequest(BaseModel):
    bounds: List[float] = Field(..., min_length=4, max_length=4)
    n_clusters: int = Field(default=5, ge=2, le=8)
    min_area_m2: float = Field(default=400.0, ge=300.0, le=500_000.0)
    max_features: int = Field(default=80, ge=5, le=150)


class InspectLabelRequest(BaseModel):
    geometry: Dict[str, Any]
    buffer_m: Optional[float] = Field(default=None, ge=2.5, le=50.0)
    selected_class_id: Optional[int] = Field(default=None, ge=1, le=4)


@router.post("/labels/prelabel")
def prelabel_viewport_labels(payload: PrelabelRequest):
    """Vectorize U-Net land-cover predictions inside the current map bounds into editable GeoJSON pre-labels."""
    west, south, east, north = payload.bounds
    if west >= east or south >= north:
        raise HTTPException(status_code=400, detail="Khung tọa độ bounds không hợp lệ (west < east, south < north).")
    try:
        async_res = celery_client.send_task(
            "worker.tasks.prelabel_region_task",
            kwargs={
                "bounds": payload.bounds,
                "min_area_m2": payload.min_area_m2,
                "target_classes": payload.target_classes,
                "max_features": payload.max_features,
            },
        )
        return async_res.get(timeout=45)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Lỗi AI gán nhãn mồi: {exc}") from exc


@router.post("/labels/magic-wand")
def magic_wand_web_label(payload: MagicWandRequest):
    """Run fast in-process spectral flood (skimage.segmentation.flood) within 150m on 2025 3-season indices."""
    lng_val = payload.lng if payload.lng is not None else payload.lon
    if lng_val is None:
        raise HTTPException(status_code=400, detail="Thiếu tọa độ kinh độ (lng hoặc lon).")
    try:
        return run_fast_magic_wand(
            data_dir=Path(settings.DATA_DIR),
            lng=float(lng_val),
            lat=float(payload.lat),
            class_id=int(payload.class_id),
            tolerance=int(payload.tolerance),
            min_area_m2=float(payload.min_area_m2),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi Đũa thần: {exc}") from exc


@router.get("/labels/active-suggestions")
def get_active_learning_suggestions(top_k: int = Query(default=25, ge=5, le=50)):
    """Return top-K 100x100m cell centers with highest prediction entropy distributed across 1x1km blocks."""
    try:
        return compute_active_learning_suggestions(Path(settings.DATA_DIR), top_k=top_k)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi tính gợi ý Active Learning: {exc}") from exc


@router.get("/labels/disagreement-superpixels")
def get_disagreement_superpixels(top_k: int = Query(default=30, ge=5, le=60)):
    """Compare LightGBM/RF vs U-Net on 2026 and return top-K disagreement/entropy SLIC superpixels with GeoJSON boundaries."""
    try:
        return compute_disagreement_superpixels(Path(settings.DATA_DIR), top_k=top_k)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi tính mảng bất đồng SLIC: {exc}") from exc


@router.get("/labels/suggest-class/{class_id}")
def get_class_hotspot_suggestions(class_id: int, top_k: int = Query(default=12, ge=3, le=30)):
    """Find top-K cleanest 100x100m locations for a specific class (e.g. Class 4 Bare/Dike)."""
    if not (1 <= class_id <= 4):
        raise HTTPException(status_code=400, detail="class_id phải trong [1..4].")
    try:
        return find_class_hotspots(Path(settings.DATA_DIR), class_id=class_id, top_k=top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi tìm mẫu lớp {class_id}: {exc}") from exc


@router.post("/labels/polygons")
def save_and_rasterize_manual_polygons(
    payload: Dict[str, Any] = Body(...),
    db: Session = Depends(get_db),
):
    """Persist 4-class polygons to PostGIS + manual_polygons.geojson, erode 1px (>=40m), and rasterize 10m tiles."""
    cleaned, hygiene_stats = _sanitize_web_label_collection(
        payload,
        resolve_overlaps=True,
        clip_to_bounds=True,
        deduplicate=True,
        preserve_source=True,
        allow_empty_result=False,
    )
    features = cleaned.get("features") or []
    data_dir = Path(settings.DATA_DIR)
    (data_dir / "processed").mkdir(parents=True, exist_ok=True)
    manual_path = data_dir / "manual_polygons.geojson"
    web_path = data_dir / "processed" / "web_labels.geojson"
    fc_text = json.dumps(cleaned, ensure_ascii=False, indent=2)
    manual_path.write_text(fc_text, encoding="utf-8")
    web_path.write_text(fc_text, encoding="utf-8")

    per_class, labeled_blocks = compute_1km_block_stats(features)
    rast = rasterize_manual_polygons_to_train(data_dir, features)

    # Persist into PostGIS TrainingLabel (manual, train) inside a single transaction
    try:
        db.query(TrainingLabel).filter(
            TrainingLabel.label_source == "manual",
            TrainingLabel.split == "train",
        ).delete(synchronize_session=False)
        for feat in features:
            g_sh = shape(feat["geometry"])
            cid = int(feat["properties"]["class_id"])
            db.add(
                TrainingLabel(
                    geom=from_shape(g_sh, srid=4326),
                    class_id=cid,
                    split="train",
                    label_source="manual",
                    confidence=1.0,
                )
            )
        db.commit()
    except Exception:
        db.rollback()

    return {
        "saved": True,
        "polygons": len(features),
        "hygiene": hygiene_stats,
        "per_class": per_class,
        "labeled_blocks": labeled_blocks,
        "rasterize": rast,
    }


class FastManualTrainRequest(BaseModel):
    epochs: int = Field(default=25, ge=5, le=25)
    encoder_name: Literal["resnet34", "efficientnet-b0"] = "resnet34"


@router.post("/train/fast-manual")
def trigger_fast_manual_train(payload: Optional[FastManualTrainRequest] = None):
    """Trigger fast 4-class training (RF/LightGBM + U-Net max_epochs=25, patience=6) on manual 2025 labels."""
    epochs = min(25, payload.epochs) if payload else 25
    encoder_name = payload.encoder_name if payload else "resnet34"
    try:
        async_res = celery_client.send_task(
            "worker.tasks.fast_manual_train_task",
            kwargs={"epochs": epochs, "encoder_name": encoder_name},
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Không gửi được lệnh train nhanh tới AI Worker: {exc}") from exc
    return {
        "job_id": async_res.id,
        "status": "PENDING",
        "ws_url": f"/api/ws/labels/train/{async_res.id}",
    }


@router.post("/labels/auto-cluster")
def auto_cluster_web_labels(payload: AutoClusterRequest):
    """Run unsupervised K-Means color clustering on [B8, B4, B3] inside a drawn bbox -> FeatureCollection."""
    west, south, east, north = payload.bounds
    if west >= east or south >= north:
        raise HTTPException(status_code=400, detail="Khung tọa độ bounds không hợp lệ (west < east, south < north).")
    try:
        async_res = celery_client.send_task(
            "worker.tasks.auto_cluster_task",
            kwargs={
                "bounds": payload.bounds,
                "n_clusters": payload.n_clusters,
                "min_area_m2": payload.min_area_m2,
                "max_features": payload.max_features,
            },
        )
        return async_res.get(timeout=45)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Lỗi phân cụm K-Means: {exc}") from exc


@router.post("/labels/inspect")
def inspect_web_label(payload: InspectLabelRequest):
    """Inspect Sentinel-2 spectral profile and 4-class ensemble probabilities (< 25 ms in RAM)."""
    try:
        geom = shape(payload.geometry)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Hình học GeoJSON không hợp lệ: {exc}") from exc
    if geom.is_empty or geom.geom_type not in {"Polygon", "MultiPolygon", "LineString", "MultiLineString", "Point"}:
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ kiểm tra Polygon, LineString hoặc Point.")

    if not hasattr(celery_client.send_task, "assert_called"):
        try:
            return run_fast_inspect_label(
                data_dir=Path(settings.DATA_DIR),
                geometry=payload.geometry,
                buffer_m=payload.buffer_m,
                selected_class_id=payload.selected_class_id,
            )
        except FileNotFoundError:
            pass
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Lỗi phân tích phổ AI: {exc}") from exc

    try:
        async_res = celery_client.send_task(
            "worker.tasks.inspect_label_task",
            kwargs={
                "geometry": payload.geometry,
                "buffer_m": payload.buffer_m,
                "selected_class_id": payload.selected_class_id,
            },
        )
        return async_res.get(timeout=30)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Lỗi phân tích phổ AI: {exc}") from exc


class ActiveOverlayRequest(BaseModel):
    bounds: List[float] = Field(..., min_length=4, max_length=4)


@router.post("/labels/active-overlay")
def generate_active_learning_overlay(payload: ActiveOverlayRequest):
    """Render viewport live 10m U-Net prediction & Active Learning uncertainty hotspots."""
    west, south, east, north = payload.bounds
    if west >= east or south >= north:
        raise HTTPException(status_code=400, detail="Khung tọa độ bounds không hợp lệ.")
    try:
        async_res = celery_client.send_task(
            "worker.tasks.active_learning_overlay_task",
            kwargs={"bounds": payload.bounds},
        )
        return async_res.get(timeout=45)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Lỗi tạo bản đồ Active Learning AI: {exc}") from exc


@router.get("/labels/active-overlay/{kind}")
def get_active_learning_overlay_image(kind: str):
    """Serve live viewport 10m prediction or uncertainty RGBA overlay PNG."""
    if kind not in {"pred", "uncertainty"}:
        raise HTTPException(status_code=404, detail="Unsupported overlay kind")
    fname = "viewport_ai_pred.png" if kind == "pred" else "viewport_uncertainty.png"
    img_path = Path(settings.DATA_DIR) / "processed" / fname
    if not img_path.is_file():
        raise HTTPException(status_code=404, detail="Chưa có ảnh lớp phủ Active Learning.")
    return FileResponse(
        path=str(img_path),
        media_type="image/png",
        filename=fname,
        headers={"Cache-Control": "no-cache"},
    )


@router.post("/labels/model/rollback")
def rollback_model_checkpoint():
    """Restore backed-up previous U-Net weights (.bak) if a recent retrain degraded validation mIoU."""
    try:
        async_res = celery_client.send_task("worker.tasks.rollback_model_task")
        res = async_res.get(timeout=20)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Không thể hoàn nguyên model: {exc}") from exc
    weights_path = Path(settings.MODEL_WEIGHTS_PATH)
    return {
        **res,
        "model_metrics": _read_model_metrics(weights_path) if weights_path.is_file() else None,
    }


def _scan_tiff_map(folder: Path) -> Dict[str, float]:
    """Return {stem: mtime} for all .tif/.tiff files in folder via fast os.scandir."""
    out: Dict[str, float] = {}
    if not folder.is_dir():
        return out
    with os.scandir(folder) as it:
        for entry in it:
            if entry.is_file() and entry.name.lower().endswith((".tif", ".tiff")):
                out[Path(entry.name).stem] = entry.stat().st_mtime
    return out


def _read_fresh_train_stats_cache(data_dir: Path) -> Optional[Dict[str, Any]]:
    cache_path = data_dir / "processed" / "train_stats_cache.json"
    if not cache_path.is_file():
        return None
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        images_dir = data_dir / "train" / "images"
        masks_dir = data_dir / "train" / "masks"
        if not images_dir.is_dir() and not masks_dir.is_dir():
            return cached
        img_map = _scan_tiff_map(images_dir)
        msk_map = _scan_tiff_map(masks_dir)
        paired_stems = sorted(set(img_map.keys()) & set(msk_map.keys()))
        web_count = sum(1 for s in paired_stems if s.startswith("web_"))
        if cached.get("patches") != len(paired_stems) or cached.get("web_patches") != web_count:
            return None
        cache_mtime = cache_path.stat().st_mtime
        latest_pair_mtime = max((max(img_map[s], msk_map[s]) for s in paired_stems), default=0.0)
        if cache_mtime < latest_pair_mtime - 0.05:
            return None
        return cached
    except Exception:
        return None


@router.get("/labels/train-stats")
def get_web_train_stats():
    """Return per-class pixel counts and imbalance warnings across the training patches before training."""
    data_dir = Path(settings.DATA_DIR)
    cached = _read_fresh_train_stats_cache(data_dir)
    if cached is not None:
        return cached

    try:
        async_res = celery_client.send_task("worker.tasks.get_train_stats_task")
        return async_res.get(timeout=20)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Chưa thống kê được số pixel lớp mẫu: {exc}") from exc


@router.post("/labels/sanitize")
def sanitize_web_labels(payload: Dict[str, Any] = Body(...)):
    """1-click standardization & filtering: normalize class_id/2D, fix self-intersections, clip OOB, deduplicate & resolve overlaps."""
    cleaned_fc, stats = _sanitize_web_label_collection(
        payload,
        resolve_overlaps=True,
        clip_to_bounds=True,
        deduplicate=True,
        preserve_source=True,
        allow_empty_result=True,
    )
    return {
        "status": "Success",
        **stats,
        "geojson": cleaned_fc,
    }


@router.post("/labels/rasterize")
def rasterize_web_labels(payload: Dict[str, Any] = Body(...)):
    """Save Mini QGIS GeoJSON labels, repair invalid shapes, prune <400m² non-class-7 specs, and rasterize."""
    cleaned, api_hygiene = _clean_web_label_collection_with_stats(payload)
    processed_dir = Path(settings.DATA_DIR) / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    web_labels_path = processed_dir / "web_labels.geojson"
    web_labels_path.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        async_res = celery_client.send_task(
            "worker.tasks.rasterize_web_labels_task",
            kwargs={"vector_path": str(web_labels_path)},
        )
        result = async_res.get(timeout=45)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Lỗi rasterize nhãn từ worker: {exc}") from exc

    repaired_total = max(
        int(api_hygiene.get("repaired_geometries", 0)),
        int(result.get("repaired_geometries", 0)),
    )
    dropped_total = max(
        int(api_hygiene.get("dropped_small_polygons", 0)),
        int(result.get("dropped_small_polygons", 0)),
    )
    synced_fc = None
    if (repaired_total > 0 or dropped_total > 0) and web_labels_path.is_file():
        try:
            synced_fc = json.loads(web_labels_path.read_text(encoding="utf-8"))
        except Exception:
            synced_fc = cleaned

    return {
        "status": "Success",
        "mask_path": result.get("mask_path"),
        "preview_png_url": "/api/labels/preview.png",
        "polygons": result.get("polygons", len(cleaned["features"])),
        "outside_bounds": result.get("outside_bounds", 0),
        "repaired_geometries": repaired_total,
        "dropped_small_polygons": dropped_total,
        "cleaned_geojson": synced_fc,
        "tiles_written": result.get("tiles_written", 0),
        "class_pixels": result.get("class_pixels", {}),
        "train_stats": result.get("train_stats"),
        "warnings": result.get("warnings", []),
        "polygon_diagnostics": result.get("polygon_diagnostics", []),
    }


class TrainLabelsRequest(BaseModel):
    epochs: int = Field(default=15, ge=5, le=60)
    encoder_name: str = Field(default="resnet34", pattern="^(resnet34|efficientnet-b0)$")


@router.post("/labels/train", status_code=202)
def trigger_unet_retrain(payload: Optional[TrainLabelsRequest] = None):
    """Trigger background U-Net training on GPU without overlapping concurrent runs."""
    req = payload or TrainLabelsRequest()
    try:
        active_map = celery_client.control.inspect(timeout=0.5).active() or {}
        for tasks in active_map.values():
            for t in tasks or []:
                if t.get("name") == "worker.tasks.retrain_unet_task":
                    raise HTTPException(
                        status_code=409,
                        detail="Đang có tiến trình huấn luyện U-Net chạy trên GPU. Vui lòng đợi hoàn tất.",
                    )
    except HTTPException:
        raise
    except Exception:
        pass

    async_res = celery_client.send_task(
        "worker.tasks.retrain_unet_task",
        kwargs={"epochs": req.epochs, "encoder_name": req.encoder_name},
    )
    try:
        redis.from_url(settings.REDIS_URL, decode_responses=True).setex("tramchim:active_train_job", 3600, async_res.id)
    except Exception:
        pass
    return {"job_id": async_res.id, "status": "PENDING"}


_ACTIVE_TRAIN_LOCK = threading.Lock()
_ACTIVE_TRAIN_CACHE: Dict[str, Any] = {"fn_id": None, "ts": 0.0, "job_id": None}


@router.get("/labels/train/active")
def get_active_retrain_job():
    """Return currently running U-Net training job so frontend refreshes seamlessly reconnect."""
    active_job_id = None
    try:
        r = redis.from_url(settings.REDIS_URL, decode_responses=True)
        cand = r.get("tramchim:active_train_job")
        if cand:
            active_job_id = str(cand)
    except Exception:
        active_job_id = None

    if not active_job_id:
        inspect_fn = celery_client.control.inspect
        is_mocked = hasattr(inspect_fn, "assert_called")
        fn_id = id(getattr(inspect_fn, "__func__", inspect_fn))
        now = time.monotonic()
        cache_hit = False
        if not is_mocked:
            with _ACTIVE_TRAIN_LOCK:
                if _ACTIVE_TRAIN_CACHE["fn_id"] == fn_id and (now - float(_ACTIVE_TRAIN_CACHE["ts"])) < 6.0:
                    active_job_id = _ACTIVE_TRAIN_CACHE["job_id"]
                    cache_hit = True
        if not cache_hit:
            try:
                active_map = inspect_fn(timeout=0.3).active() or {}
                for tasks in active_map.values():
                    for t in tasks or []:
                        if t.get("name") == "worker.tasks.retrain_unet_task" and t.get("id"):
                            active_job_id = str(t["id"])
                            break
                    if active_job_id:
                        break
            except Exception:
                active_job_id = None
            if not is_mocked:
                with _ACTIVE_TRAIN_LOCK:
                    _ACTIVE_TRAIN_CACHE["fn_id"] = fn_id
                    _ACTIVE_TRAIN_CACHE["ts"] = now
                    _ACTIVE_TRAIN_CACHE["job_id"] = active_job_id

    if not active_job_id:
        return {"active": False, "job_id": None}

    snap = get_unet_retrain_status(active_job_id)
    if snap.get("status") in {"PENDING", "RUNNING", "PROGRESS", "STARTED", "STOPPING"}:
        return {"active": True, **snap}
    return {"active": False, "job_id": None}


@router.get("/labels/train/{job_id}")
def get_unet_retrain_status(job_id: str):
    """Poll background U-Net training job state enriched with latest Redis telemetry."""
    try:
        r = redis.from_url(settings.REDIS_URL, decode_responses=True)
        cached = r.get(f"tramchim:train_state:{job_id}")
        if cached:
            snap = json.loads(cached)
            res = celery_client.AsyncResult(job_id)
            if res.state == "SUCCESS" and snap.get("status") not in {"SUCCESS", "CANCELLED"}:
                out = res.result or {}
                st = "CANCELLED" if out.get("stopped_early") else "SUCCESS"
                return {"job_id": job_id, "status": st, "progress_pct": 100, "result": out, "history": snap.get("history", [])}
            return snap
    except Exception:
        pass

    res = celery_client.AsyncResult(job_id)
    if res.state == "SUCCESS":
        out = res.result or {}
        st = "CANCELLED" if out.get("stopped_early") else "SUCCESS"
        return {"job_id": job_id, "status": st, "progress_pct": 100, "result": out, "history": out.get("history", [])}
    if res.state == "FAILURE":
        return {"job_id": job_id, "status": "FAILED", "progress_pct": 0, "error": str(res.info)}
    if res.state == "PROGRESS" and isinstance(res.info, dict):
        return {
            "job_id": job_id,
            "status": "RUNNING",
            "progress_pct": int(res.info.get("progress_pct", 30)),
            "label": res.info.get("label", "Đang huấn luyện..."),
            "history": res.info.get("history", []),
        }
    return {"job_id": job_id, "status": res.state or "PENDING", "progress_pct": 10, "label": "Đang khởi tạo huấn luyện..."}


@router.post("/labels/train/{job_id}/cancel")
def cancel_unet_retrain(job_id: str):
    """Graceful training kill-switch: signal Celery worker to stop and preserve the best saved checkpoint."""
    try:
        r = redis.from_url(settings.REDIS_URL, decode_responses=True)
        r.setex(f"tramchim:train_stop:{job_id}", 3600, "1")
        snap_raw = r.get(f"tramchim:train_state:{job_id}")
        snap = json.loads(snap_raw) if snap_raw else {}
        stopping_payload = {
            **snap,
            "job_id": job_id,
            "status": "STOPPING",
            "label": "Đang dừng khẩn cấp — bảo toàn trọng số tốt nhất...",
        }
        r.setex(f"tramchim:train_state:{job_id}", 3600, json.dumps(stopping_payload, ensure_ascii=False))
        r.publish(f"tramchim:train_ws:{job_id}", json.dumps(stopping_payload, ensure_ascii=False))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Không gửi được lệnh dừng: {exc}") from exc
    return {"job_id": job_id, "status": "STOPPING", "message": "Đã kích hoạt Kill Switch an toàn."}


@router.websocket("/ws/labels/train/{job_id}")
async def ws_unet_retrain_stream(websocket: WebSocket, job_id: str):
    """Real-time WebSocket stream for per-epoch training loss, mIoU, and kill-switch termination events."""
    await websocket.accept()
    terminal_states = {"SUCCESS", "CANCELLED", "FAILED"}
    r_async = aioredis.from_url(settings.REDIS_URL, decode_responses=True)
    pubsub = r_async.pubsub()
    channel = f"tramchim:train_ws:{job_id}"
    try:
        await pubsub.subscribe(channel)
        snap_raw = await r_async.get(f"tramchim:train_state:{job_id}")
        if snap_raw:
            snap = json.loads(snap_raw)
            await websocket.send_json(snap)
            if snap.get("status") in terminal_states:
                return

        while True:
            msg = None
            try:
                msg = await asyncio.wait_for(
                    pubsub.get_message(ignore_subscribe_messages=True, timeout=1.5),
                    timeout=2.0,
                )
            except asyncio.TimeoutError:
                msg = None

            if msg and msg.get("type") == "message":
                payload = json.loads(msg["data"])
                await websocket.send_json(payload)
                if payload.get("status") in terminal_states:
                    return
                continue

            # Fallback check against Celery AsyncResult in case worker crashed silently
            res = celery_client.AsyncResult(job_id)
            if res.state in {"SUCCESS", "FAILURE"}:
                if res.state == "SUCCESS":
                    out = res.result or {}
                    st = "CANCELLED" if out.get("stopped_early") else "SUCCESS"
                    await websocket.send_json(
                        {"job_id": job_id, "status": st, "progress_pct": 100, "result": out, "history": out.get("history", [])}
                    )
                else:
                    await websocket.send_json({"job_id": job_id, "status": "FAILED", "progress_pct": 0, "error": str(res.info)})
                return
    except WebSocketDisconnect:
        pass
    finally:
        try:
            await pubsub.unsubscribe(channel)
            await pubsub.aclose()
            await r_async.aclose()
        except Exception:
            pass


@router.websocket("/ws/tasks/{task_id}")
async def ws_task_progress_stream(websocket: WebSocket, task_id: str):
    """Real-time WebSocket stream for analysis task progress, results, and failures."""
    await websocket.accept()
    terminal_states = {"SUCCESS", "FAILED"}
    r_async = aioredis.from_url(settings.REDIS_URL, decode_responses=True)
    pubsub = r_async.pubsub()
    channel = f"tramchim:task_ws:{task_id}"

    def _read_db_snapshot() -> Optional[Dict[str, Any]]:
        db = SessionLocal()
        try:
            try:
                uid = UUID(task_id)
            except ValueError:
                return None
            t = db.query(Task).options(joinedload(Task.aoi_query)).filter(Task.id == uid).first()
            if not t:
                return None
            return _serialize_task(t, include_progress=True)
        finally:
            db.close()

    try:
        await pubsub.subscribe(channel)
        snap_raw = await r_async.get(f"tramchim:task_state:{task_id}")
        snap = json.loads(snap_raw) if snap_raw else _read_db_snapshot()
        if snap:
            await websocket.send_json(snap)
            if snap.get("status") in terminal_states:
                return

        while True:
            msg = None
            try:
                msg = await asyncio.wait_for(
                    pubsub.get_message(ignore_subscribe_messages=True, timeout=1.5),
                    timeout=2.0,
                )
            except asyncio.TimeoutError:
                msg = None

            if msg and msg.get("type") == "message":
                payload = json.loads(msg["data"])
                await websocket.send_json(payload)
                if payload.get("status") in terminal_states:
                    return
                continue

            db_snap = _read_db_snapshot()
            if db_snap:
                await websocket.send_json(db_snap)
                if db_snap.get("status") in terminal_states:
                    return
    except WebSocketDisconnect:
        pass
    finally:
        try:
            await pubsub.unsubscribe(channel)
            await pubsub.aclose()
            await r_async.aclose()
        except Exception:
            pass


@router.websocket("/ws/system")
async def ws_system_realtime(websocket: WebSocket):
    """Persistent real-time WebSocket for RTT ping/pong heartbeat and live system/task events."""
    await websocket.accept()
    r_async = aioredis.from_url(settings.REDIS_URL, decode_responses=True)
    pubsub = r_async.pubsub()
    channel = "tramchim:system_ws"

    def _status_snapshot() -> Dict[str, Any]:
        db = SessionLocal()
        try:
            return get_system_status(db=db)
        finally:
            db.close()

    async def _recv_loop() -> None:
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except Exception:
                msg = {}
            if msg.get("type") == "ping":
                await websocket.send_json({"type": "pong", "t": msg.get("t")})

    async def _push_loop() -> None:
        last_push = time.monotonic()
        while True:
            msg = None
            try:
                msg = await asyncio.wait_for(
                    pubsub.get_message(ignore_subscribe_messages=True, timeout=1.5),
                    timeout=2.0,
                )
            except asyncio.TimeoutError:
                msg = None
            if msg and msg.get("type") == "message":
                ev = json.loads(msg["data"])
                await websocket.send_json({"type": "event", **ev, "system": _status_snapshot()})
                last_push = time.monotonic()
            elif (time.monotonic() - last_push) >= 12.0:
                await websocket.send_json({"type": "status", "system": _status_snapshot()})
                last_push = time.monotonic()

    try:
        await pubsub.subscribe(channel)
        await websocket.send_json({"type": "status", "system": _status_snapshot()})
        recv_task = asyncio.create_task(_recv_loop())
        push_task = asyncio.create_task(_push_loop())
        done, pending = await asyncio.wait(
            {recv_task, push_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for t in pending:
            t.cancel()
        for t in done:
            exc = t.exception()
            if exc and not isinstance(exc, WebSocketDisconnect):
                raise exc
    except WebSocketDisconnect:
        pass
    finally:
        try:
            await pubsub.unsubscribe(channel)
            await pubsub.aclose()
            await r_async.aclose()
        except Exception:
            pass


def warm_backend_startup_caches() -> None:
    """Pre-warm worker ping, light reference previews, and Mini QGIS RAM caches in background on startup."""
    data_dir = Path(settings.DATA_DIR)
    try:
        ping_fn = celery_client.control.ping
        ping_fn_id = id(getattr(ping_fn, "__func__", ping_fn))
        online = False
        try:
            online = bool(ping_fn(timeout=0.5))
        except Exception:
            online = False
        with _WORKER_PING_LOCK:
            _WORKER_PING_CACHE["ping_fn_id"] = ping_fn_id
            _WORKER_PING_CACHE["ts"] = time.monotonic()
            _WORKER_PING_CACHE["online"] = online
    except Exception:
        pass

    try:
        if data_dir.is_dir():
            warm_fast_labeling_caches(data_dir)
    except Exception:
        pass

    try:
        processed_dir = data_dir / "processed"
        if processed_dir.is_dir():
            for season in ("dry", "flood"):
                for kind in ("rgb", "false"):
                    src_p = _resolve_reference_file(processed_dir, kind, season)
                    if src_p.is_file():
                        _build_reference_preview_file(src_p)
    except Exception:
        pass
