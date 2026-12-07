import asyncio
import io
import json
import math
import os
import re
import shutil
import unicodedata
import zipfile
from datetime import date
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
from app.db.models import AOIQuery, Task
from app.db.session import get_db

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
    if geom.geom_type != "Polygon":
        raise HTTPException(status_code=400, detail="AOI geometry must be a GeoJSON Polygon")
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


class PredictResponse(BaseModel):
    task_id: UUID
    status: str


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
        },
    )
    task.celery_task_id = async_result.id
    db.commit()

    return PredictResponse(task_id=task.id, status=task.status)


class PreflightRequest(BaseModel):
    aoi_geojson: Dict[str, Any]
    start_date: date
    end_date: date


@router.post("/predict/preflight")
def preflight_predict_scenes(payload: PreflightRequest):
    """Query GEE quickly for available Sentinel-2 & Sentinel-1 scenes inside AOI/dates before launching inference."""
    try:
        geom = shape(payload.aoi_geojson)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid GeoJSON geometry: {exc}") from exc
    if payload.end_date < payload.start_date:
        raise HTTPException(status_code=400, detail="Ngày kết thúc phải lớn hơn hoặc bằng ngày bắt đầu")
    _validate_aoi_geometry(geom)
    try:
        async_res = celery_client.send_task(
            "worker.tasks.preflight_gee_task",
            kwargs={
                "aoi_geojson": json.dumps(payload.aoi_geojson),
                "start_date": payload.start_date.isoformat(),
                "end_date": payload.end_date.isoformat(),
            },
        )
        return async_res.get(timeout=25)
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
    can_rollback = weights_path.with_name(weights_path.name + ".bak").is_file()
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
    total_tasks = db.query(Task).count()

    worker_online = False
    try:
        replies = celery_client.control.ping(timeout=0.5)
        worker_online = bool(replies)
    except Exception:
        worker_online = False

    return {
        "gee_configured": gee_ready,
        "weights_ready": weights_ready,
        "active_model": f"unet_{model_metrics.get('encoder') or 'resnet34'}" if weights_ready else "ndvi_threshold_fallback",
        "model_weights_path": settings.MODEL_WEIGHTS_PATH,
        "model_metrics": model_metrics or None,
        "can_rollback": can_rollback,
        "backup_metrics": backup_metrics,
        "available_models": available_models,
        "worker_online": worker_online,
        "total_tasks": total_tasks,
    }


ALLOWED_RESULT_FILES = {
    "density.geojson": "application/geo+json",
    "classification.tif": "image/tiff",
    "composite.tif": "image/tiff",
    "classification_preview.png": "image/png",
}


def _build_classification_qml() -> str:
    entries = [
        (1, "1 - Rừng tràm", "#1b5e20"),
        (2, "2 - Cỏ / Lúa ma", "#8bc34a"),
        (3, "3 - Đồng cỏ năng", "#cddc39"),
        (4, "4 - Sen / Súng", "#e91e63"),
        (5, "5 - Mặt nước", "#03a9f4"),
        (6, "6 - Đất trống / cháy", "#8d6e63"),
        (7, "7 - Đê / Kênh / Công trình", "#ff9800"),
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

    return FileResponse(path=str(file_path), media_type=media_type, filename=filename)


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
    """Resolve class_id (1..7) from canonical or legacy/QGIS alias keys and class names."""
    if not isinstance(props, dict):
        return None, False
    raw_primary = props.get("class_id")
    if raw_primary is not None and str(raw_primary).strip() != "":
        try:
            cid = int(float(raw_primary))
            return (cid if 1 <= cid <= 7 else None), False
        except (TypeError, ValueError):
            pass

    alias_keys = (
        "class_id", "class", "label", "CLASS_ID", "Class_ID",
        "code", "type_id", "class_name", "name", "label_name", "loai",
    )
    keyword_map = (
        (("rung tram", "tram", "melaleuca"), 1),
        (("lua ma", "co ong", "co /", "grass"), 2),
        (("co nang", "eleocharis"), 3),
        (("sen", "sung", "thuy sinh", "lotus"), 4),
        (("mat nuoc", "nuoc", "water"), 5),
        (("dat trong", "dat chay", "chay", "bare", "soil"), 6),
        (("de", "kenh", "cong trinh", "canal", "dyke", "road"), 7),
    )
    for k in alias_keys:
        val = props.get(k)
        if val is None or str(val).strip() == "":
            continue
        try:
            cid = int(float(val))
            if 1 <= cid <= 7:
                return cid, (k != "class_id")
        except (TypeError, ValueError):
            pass
        text_norm = _normalize_text_ascii(str(val))
        m_prefix = re.match(r"^\s*([1-7])\b", text_norm)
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
        cls_id, was_norm_cls = _resolve_class_id_from_props(props)
        if cls_id is None:
            raise HTTPException(
                status_code=400,
                detail=f"Đa giác #{idx} phải chọn class_id trong [1..7] (nhận {props.get('class_id')}).",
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
            if not is_linear and cls_id != 7:
                area_ha, _ = _measure_polygon_ha_and_pixels(part)
                if area_ha * 10_000.0 < 400.0:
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
            detail=f"Toàn bộ {dropped_small_polygons} đa giác đều nhỏ hơn 400 m² (Điểm ảnh lai, không thuộc lớp 7). Hãy khoanh mảng lõi >= 400 m² hoặc dùng công cụ Đường.",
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
    return {
        "bounds": meta["bounds"],
        "rgb_url": "/api/labels/reference/rgb",
        "false_url": "/api/labels/reference/false",
        "pixel_size_m": 10,
    }


@router.get("/labels/reference-meta")
def get_s2_reference_meta():
    """Return WGS84 bounds and URLs of the actual Sentinel-2 2025 RGB and False-Color reference overlays."""
    return _ensure_s2_reference_overlays()


@router.get("/labels/reference/{kind}")
def get_s2_reference_image(kind: str):
    """Serve the Sentinel-2 2025 RGB or False-Color PNG overlay for Mini QGIS."""
    if kind not in {"rgb", "false"}:
        raise HTTPException(status_code=404, detail="Unsupported reference kind")
    _ensure_s2_reference_overlays()
    fname = "ref_s2_2025_rgb.png" if kind == "rgb" else "ref_s2_2025_false.png"
    img_path = Path(settings.DATA_DIR) / "processed" / fname
    return FileResponse(
        path=str(img_path),
        media_type="image/png",
        filename=fname,
        headers={"Cache-Control": "no-cache"},
    )


IMAGERY_KEY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{4}-\d{2}-\d{2}(?:_(?:s1|s2))?$")
IMAGERY_RENDER_VER = 2


class ImageryRequest(BaseModel):
    start_date: date
    end_date: date
    force: bool = False
    sensor_mode: Literal["auto", "s1", "s2"] = "auto"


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
    }


@router.post("/imagery/build")
def build_imagery(payload: ImageryRequest):
    """Return a cached 10 m seasonal composite or queue its generation (poll /imagery/job/{id})."""
    if payload.end_date < payload.start_date:
        raise HTTPException(status_code=400, detail="Ngày kết thúc phải lớn hơn hoặc bằng ngày bắt đầu")
    if payload.end_date < date(2015, 6, 23):
        raise HTTPException(status_code=400, detail="Sentinel-2 chỉ có dữ liệu từ 23/06/2015")
    if (payload.end_date - payload.start_date).days > 400:
        raise HTTPException(status_code=400, detail="Khoảng thời gian tối đa 1 năm cho ảnh đối chiếu")
    mode = (payload.sensor_mode or "auto").lower()
    key = f"{payload.start_date.isoformat()}_{payload.end_date.isoformat()}"
    if mode != "auto":
        key = f"{key}_{mode}"
    if not payload.force:
        ready = _imagery_ready_payload(key)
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


class PrelabelRequest(BaseModel):
    bounds: List[float] = Field(..., min_length=4, max_length=4)
    min_area_m2: float = Field(default=400.0, ge=300.0, le=500_000.0)
    target_classes: Optional[List[int]] = None
    max_features: int = Field(default=45, ge=5, le=120)


class MagicWandRequest(BaseModel):
    lng: float = Field(..., ge=104.0, le=107.0)
    lat: float = Field(..., ge=9.5, le=12.0)
    class_id: int = Field(default=1, ge=1, le=7)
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
    selected_class_id: Optional[int] = Field(default=None, ge=1, le=7)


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
    """Run spectral region growing (cv2.floodFill) around a clicked point and return one GeoJSON Polygon >= 300 m²."""
    try:
        async_res = celery_client.send_task(
            "worker.tasks.magic_wand_task",
            kwargs={
                "lng": payload.lng,
                "lat": payload.lat,
                "class_id": payload.class_id,
                "tolerance": payload.tolerance,
                "min_area_m2": payload.min_area_m2,
            },
        )
        return async_res.get(timeout=30)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Lỗi Đũa thần: {exc}") from exc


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
    """Inspect Sentinel-2 spectral profile and U-Net class probabilities inside a drawn shape or point."""
    try:
        geom = shape(payload.geometry)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Hình học GeoJSON không hợp lệ: {exc}") from exc
    if geom.is_empty or geom.geom_type not in {"Polygon", "MultiPolygon", "LineString", "MultiLineString", "Point"}:
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ kiểm tra Polygon, LineString hoặc Point.")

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
        try:
            active_map = celery_client.control.inspect(timeout=0.4).active() or {}
            for tasks in active_map.values():
                for t in tasks or []:
                    if t.get("name") == "worker.tasks.retrain_unet_task" and t.get("id"):
                        active_job_id = str(t["id"])
                        break
                if active_job_id:
                    break
        except Exception:
            active_job_id = None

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
