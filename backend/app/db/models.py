import uuid
from datetime import datetime

from geoalchemy2 import Geometry
from sqlalchemy import Column, Date, DateTime, ForeignKey, String, Text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import relationship

from app.db.session import Base


class AOIQuery(Base):
    """Stores user-submitted Area of Interest polygons and date ranges."""

    __tablename__ = "aoi_queries"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    geom = Column(Geometry(geometry_type="POLYGON", srid=4326), nullable=False)
    start_date = Column(Date, nullable=False)
    end_date = Column(Date, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    tasks = relationship("Task", back_populates="aoi_query", cascade="all, delete-orphan")


class Task(Base):
    """Tracks asynchronous Celery inference tasks and output artifact URLs."""

    __tablename__ = "tasks"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    aoi_query_id = Column(UUID(as_uuid=True), ForeignKey("aoi_queries.id"), nullable=False)
    celery_task_id = Column(String(255), nullable=True, index=True)
    status = Column(String(50), default="PENDING", nullable=False)
    result_geojson_url = Column(Text, nullable=True)
    result_tiff_url = Column(Text, nullable=True)
    summary_stats = Column(JSONB, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    aoi_query = relationship("AOIQuery", back_populates="tasks")
