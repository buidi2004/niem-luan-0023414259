# HƯỚNG DẪN CẤU HÌNH DOCKER GPU TRÊN WSL2 (CHO AI AGENT)

**Dự án:** NLCNPM23CS-28  
**Phần cứng đích:** NVIDIA GTX 1650 (4GB VRAM) trên môi trường WSL2/Linux.

## 1. CẤU HÌNH DOCKER COMPOSE CHO GPU

Khi viết file `docker-compose.yml` cho service `celery_worker` hoặc `ai_training`, Agent **BẮT BUỘC** phải khai báo tài nguyên GPU để PyTorch nhận diện được CUDA trong container:

```yaml
services:
  celery_worker:
    build:
      context: ./ai_worker
      dockerfile: Dockerfile
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    environment:
      - NVIDIA_VISIBLE_DEVICES=all
```

## 2. QUẢN LÝ VRAM (4GB LIMIT) - CHỐNG OOM (OUT OF MEMORY)

Vì VRAM chỉ có 4GB, Agent phải tuân thủ các rule sau trong script `inference.py` và `train.py`:

- **Batch Size:** Cố định `batch_size = 2` hoặc `4` khi train U-Net. Không đặt lớn hơn.
- **Mixed Precision:** Bắt buộc dùng `torch.cuda.amp.autocast()` (hoặc `torch.amp.autocast("cuda")` trên PyTorch 2.x) để giảm một nửa lượng VRAM tiêu thụ khi huấn luyện.
- **Dọn rác VRAM:** Chèn lệnh `torch.cuda.empty_cache()` sau mỗi lần inference từng patch ảnh lớn.
