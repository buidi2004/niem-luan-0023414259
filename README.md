# NLCNPM23CS-28 — Xây dựng công cụ phân vùng và đánh giá mật độ cây rừng và cỏ ngập nước của rừng Tràm Chim qua ảnh vệ tinh dựa trên máy học

Hệ thống WebGIS + AI (Decoupled Architecture) sử dụng Google Earth Engine (`Sentinel-2 L2A` + `Sentinel-1 SAR`), Ensemble (`Random Forest` + `LightGBM`) & `ResNet34-UNet` (`ONNX CUDA`), FastAPI + WebSocket, Celery + Redis, và PostgreSQL + PostGIS (lưới mật độ chuẩn `50×50 m` giai đoạn `2023–2026`).

- **Báo cáo Niên luận Word (.docx — Mẫu ĐH Đồng Tháp):** [BAO_CAO_NIEN_LUAN_NLCNPM23CS-28.docx](BAO_CAO_NIEN_LUAN_NLCNPM23CS-28.docx)
- **Báo cáo Thực nghiệm hệ thống:** [BAO_CAO_THUC_NGHIEM.md](BAO_CAO_THUC_NGHIEM.md)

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

## Huấn luyện & Suy luận mô hình 4 lớp (2023–2026)

```bash
# Huấn luyện Mốc chuẩn 2026 (4 lớp: Tràm 1A/1B, Cỏ ngập nước, Mặt nước, Đất trống / Đê kênh) & xuất chuỗi 2023–2026
docker compose exec celery_worker python3 -m scripts.train_anchor_2026

# Xuất Báo cáo Niên luận Word (.docx) theo chuẩn ĐH Đồng Tháp
python3 scripts/build_nien_luan_docx.py
```
