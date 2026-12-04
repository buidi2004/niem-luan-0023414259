import json
from datetime import date
from typing import Any, Dict
from uuid import UUID

from celery import Celery
from fastapi import APIRouter, Depends, HTTPException
from geoalchemy2.shape import from_shape
from pydantic import BaseModel, Field
from shapely.geometry import shape
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import AOIQuery, Task
from app.db.session import get_db

router = APIRouter(prefix="/api", tags=["analysis"])

celery_client = Celery("tramchim_api", broker=settings.REDIS_URL, backend=settings.REDIS_URL)


class PredictRequest(BaseModel):
    aoi_geojson: Dict[str, Any] = Field(..., description="GeoJSON Polygon geometry in EPSG:4326")
    start_date: date
    end_date: date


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

    if geom.geom_type != "Polygon":
        raise HTTPException(status_code=400, detail="AOI geometry must be a GeoJSON Polygon")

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
        },
    )
    task.celery_task_id = async_result.id
    db.commit()

    return PredictResponse(task_id=task.id, status=task.status)


@router.get("/tasks/{task_id}")
def get_task_status(task_id: UUID, db: Session = Depends(get_db)):
    """Retrieve task processing status and result URLs."""
    task = db.query(Task).filter(Task.id == task_id).first()
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    return {
        "task_id": str(task.id),
        "status": task.status,
        "result_geojson_url": task.result_geojson_url,
        "result_tiff_url": task.result_tiff_url,
        "summary_stats": task.summary_stats,
        "error_message": task.error_message,
    }
