import threading
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from sqlalchemy import text

from app.api.routes import router, warm_backend_startup_caches
from app.core.config import settings
from app.db.session import Base, engine

app = FastAPI(title=settings.PROJECT_NAME)


@app.on_event("startup")
def init_database():
    """Ensure PostGIS extension, core database tables exist, and warm caches in background."""
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))
    import app.db.models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    if Path(settings.DATA_DIR).is_dir():
        threading.Thread(target=warm_backend_startup_caches, daemon=True, name="startup-prewarm").start()

app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=5)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/health")
def health_check():
    """Service liveness endpoint."""
    return {"status": "ok", "service": "fastapi_app"}
