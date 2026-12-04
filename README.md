# NLCNPM23CS-28 — Phân tích lớp phủ và mật độ rừng tràm tại VQG Tràm Chim

Hệ thống WebGIS + AI (Decoupled Architecture) sử dụng Google Earth Engine (Sentinel-2 L2A), PyTorch / `segmentation_models_pytorch`, FastAPI, Celery + Redis, và PostgreSQL + PostGIS.

## Kiến trúc Monorepo

```text
.
├── .agents/skills/tram-chim-execution-plan/SKILL.md  # AI Agent Execution Plan skill
├── backend/       # FastAPI API Gateway + SQLAlchemy/GeoAlchemy2 models
├── ai_worker/     # Celery Worker + GEE pipeline + PyTorch inference + Grid density
├── frontend/      # React (Vite) + MapLibre GL JS (react-map-gl) + deck.gl
├── docker-compose.yml
└── .env.example
```

## Khởi chạy nhanh (Docker)

1. Tạo file `.env` từ `.env.example` và cấu hình thông tin GEE Service Account.
2. Chạy các service:

```bash
docker compose up --build
```

- **FastAPI Docs**: http://localhost:8000/docs
- **PostgreSQL/PostGIS**: `localhost:5432`
- **Redis**: `localhost:6379`
