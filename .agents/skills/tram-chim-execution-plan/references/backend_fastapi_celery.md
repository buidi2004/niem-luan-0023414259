# HƯỚNG DẪN XÂY DỰNG API & BACKGROUND TASKS (CHO AI AGENT)

**Dự án:** NLCNPM23CS-28  
**Thành phần:** Backend (FastAPI) + Message Broker (Redis) + Worker (Celery).

## 1. QUY TRÌNH KIẾN TRÚC ASYNC

Vì Inference AI mất nhiều thời gian (chạy U-Net trên ảnh GeoTIFF), Agent **KHÔNG ĐƯỢC** xử lý model trong cùng thread của API:
* **Bước 1 (Client gọi API):** Gửi tọa độ đa giác AOI qua `POST /api/predict`.
* **Bước 2 (FastAPI):** Ghi DB trạng thái `PENDING`. Đẩy Job vào Celery Queue qua Redis. Trả về `task_id` ngay lập tức (HTTP `202 Accepted`).
* **Bước 3 (Celery Worker):** Nhận task → Gọi GEE lấy ảnh → Chạy Model PyTorch → Sinh GeoJSON/TIFF → Lưu ổ cứng/S3 → Cập nhật DB `SUCCESS`.
* **Bước 4 (Client Polling):** Gọi `GET /api/tasks/{task_id}` để check % tiến độ và nhận URL tải file khi hoàn thành.

## 2. QUY CHUẨN CODE CELERY

Agent cần cấu hình Celery sử dụng Redis làm broker và backend:

```python
from celery import Celery

celery_app = Celery(
    "ai_worker",
    broker="redis://redis:6379/0",
    backend="redis://redis:6379/0",
)

# Task phải track_started=True, bind=True để update tiến độ (update_state)
```
