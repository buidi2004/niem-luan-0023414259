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

> 📖 **Dành cho người mới / thao tác trên WebGIS**: Xem hướng dẫn từng bước (không cần biết AI hay GIS) tại [HUONG_DAN_HUAN_LUYEN.md](HUONG_DAN_HUAN_LUYEN.md).

1. Tạo file `.env` từ `.env.example` và cấu hình thông tin GEE Service Account. Đặt file JSON key Service Account tại `secrets/gee-key.json` và (tùy chọn) file weights model tại `data/models/unet_resnet34.pt` (nếu chưa có weights, hệ thống tự động dùng fallback theo ngưỡng NDVI/MNDWI).
2. Chạy nhanh bằng trợ lý CLI/Menu `./run.sh`:

```bash
chmod +x run.sh
./run.sh        # Mở menu tương tác 1..10 cho người mới
./run.sh up     # Khởi động 5 container & chờ sẵn sàng
./run.sh status # Kiểm tra GPU VRAM, GEE, Worker & Model
```

Hoặc chạy thủ công bằng Docker Compose:

```bash
docker compose up --build
```

- **WebGIS Frontend**: http://localhost:5173
- **FastAPI Docs**: http://localhost:8001/docs
- **PostgreSQL/PostGIS**: `localhost:5432`
- **Redis**: `localhost:6380`

## Huấn luyện mô hình AI (QGIS Labels → RF & U-Net)

```bash
# 1. Tải ảnh Sentinel-2 chuẩn của VQG Tràm Chim + template GeoJSON cho QGIS
docker compose exec celery_worker python3 -m training.prepare_data download

# 2. Sau khi vẽ nhãn (class_id 1..7) trong QGIS, chuyển thành mask.tif khớp pixel
docker compose exec celery_worker python3 -m training.prepare_data rasterize \
  --vector /app/data/processed/labels.geojson \
  --ref-tiff /app/data/raw/tramchim_2025_dry.tif \
  --out-mask /app/data/processed/tramchim_mask.tif

# 3. Chạy baseline Random Forest và huấn luyện U-Net trên GPU
docker compose exec celery_worker python3 -m training.train_rf \
  --image /app/data/raw/tramchim_2025_dry.tif \
  --mask /app/data/processed/tramchim_mask.tif

docker compose exec celery_worker python3 -m training.train_unet \
  --image /app/data/raw/tramchim_2025_dry.tif \
  --mask /app/data/processed/tramchim_mask.tif \
  --out-weights /app/data/models/unet_resnet34.pt
```
