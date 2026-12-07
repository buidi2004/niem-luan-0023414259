import json
import os
from typing import Any, Dict, Optional

from sqlalchemy import create_engine, text

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://tramchim:tramchim_secret@postgres_postgis:5432/tramchim_db",
)

engine = create_engine(DATABASE_URL, pool_pre_ping=True)


def update_task(
    task_id: str,
    status: str,
    result_geojson_url: Optional[str] = None,
    result_tiff_url: Optional[str] = None,
    summary_stats: Optional[Dict[str, Any]] = None,
    error_message: Optional[str] = None,
) -> None:
    """Persist task execution status, result artifact URLs, and summary stats to PostgreSQL."""
    stats_json = json.dumps(summary_stats) if summary_stats is not None else None
    stmt = text(
        """
        UPDATE tasks
        SET status = :status,
            result_geojson_url = COALESCE(:g, result_geojson_url),
            result_tiff_url = COALESCE(:t, result_tiff_url),
            summary_stats = COALESCE(CAST(:s AS JSONB), summary_stats),
            error_message = :e,
            updated_at = now()
        WHERE id = CAST(:id AS UUID)
        """
    )
    with engine.begin() as conn:
        conn.execute(
            stmt,
            {
                "id": task_id,
                "status": status,
                "g": result_geojson_url,
                "t": result_tiff_url,
                "s": stats_json,
                "e": error_message,
            },
        )
