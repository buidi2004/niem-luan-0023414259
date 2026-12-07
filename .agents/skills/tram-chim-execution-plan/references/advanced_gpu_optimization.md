# HƯỚNG DẪN TỐI ƯU HÓA GPU VÀ ĐỘ CHÍNH XÁC TỐI ĐA (CHO AI AGENT)

**Dự án:** NLCNPM23CS-28
**Mục tiêu:** Tăng tốc độ train (Speed), giảm chạm trần 4GB VRAM (Memory), và tăng độ chính xác mIoU (Accuracy) cho GTX 1650.

## 1. TỐI ƯU HÓA BĂNG THÔNG VÀ BỘ NHỚ (SPEED & MEMORY)
Agent bắt buộc áp dụng các cờ (flags) tối ưu sau vào file `train_unet.py`:

1. **cuDNN Autotuner:** Kích hoạt `torch.backends.cudnn.benchmark = True` ở đầu file. Vì đầu vào luôn cố định ở kích thước (256x256), cuDNN sẽ tự động tìm thuật toán nhân ma trận tích chập (Convolution) nhanh nhất cho GTX 1650.
2. **Ép kiểu bộ nhớ (Set to None):** Thay vì dùng `optimizer.zero_grad()`, bắt buộc dùng `optimizer.zero_grad(set_to_none=True)`. Việc này không ghi đè số 0 mà xóa hẳn tensor gradient, giúp giảm áp lực bộ nhớ và tăng tốc độ dọn dẹp.
3. **Truyền dữ liệu bất đồng bộ (Non-blocking):** Khi đẩy tensor lên GPU, dùng `images.to('cuda', non_blocking=True)`. Kết hợp với `pin_memory=True` trong DataLoader, CPU và GPU sẽ truyền dữ liệu song song mà không phải chờ nhau.
4. **Tối ưu Optimizer (Fused Kernels):** Khởi tạo AdamW với tham số `fused=True` (`torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)`). Kỹ thuật này gộp nhiều phép toán của optimizer thành 1 nhân CUDA duy nhất, giảm cực mạnh chi phí điều phối (overhead) của CPU.

## 2. TỐI ƯU HÓA ĐỘ CHÍNH XÁC (HIGH ACCURACY)
Để mô hình hội tụ tốt nhất và không bị kẹt ở điểm cực tiểu cục bộ (local minima), áp dụng:

1. **One-Cycle Learning Rate Scheduler:** Không dùng Learning Rate cố định. Sử dụng `torch.optim.lr_scheduler.OneCycleLR`. Kỹ thuật này khởi đầu với LR thấp, tăng vọt lên cao ở giữa chu kỳ để vượt rào, và giảm dần về 0 ở cuối chu kỳ để tối ưu mIoU.
2. **Inference Mode cho Validation:** Trong hàm Validation/Đánh giá, tuyệt đối KHÔNG dùng `torch.no_grad()`. Hãy dùng `torch.inference_mode()` (nhanh và vô hiệu hóa tracking sâu hơn `no_grad`).
3. **Biến đổi dữ liệu thông minh (Albumentations):** Trong class Dataset, thêm `A.RandomBrightnessContrast` và `A.GridDistortion` với xác suất 0.2. Vì ảnh vệ tinh bị nhiễu do bóng mây và khí quyển, việc giả lập nhiễu này giúp model không bị học vẹt (overfitting).

## 3. MÃ NGUỒN CHUẨN (TEMPLATE CHO TRAINING LOOP)
Agent hãy sử dụng bộ khung vòng lặp này để thay thế toàn bộ logic training cũ:

```python
import torch
import torch.nn as nn

# 1. Tối ưu hóa hệ thống cốt lõi
torch.backends.cudnn.benchmark = True

# Khởi tạo mô hình và Optimizer Fused
# Lưu ý: Agent phải lấy kiến trúc smp.Unet như cũ
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)

# 2. Khởi tạo Scaler (Mixed Precision) và Scheduler
scaler = torch.amp.GradScaler('cuda')
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=1e-3, steps_per_epoch=len(train_loader), epochs=num_epochs
)

accum_steps = 4 # Gradient Accumulation

for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad(set_to_none=True) # Tối ưu 1
    
    for i, (images, masks) in enumerate(train_loader):
        # Tối ưu 2: non_blocking
        images = images.to('cuda', non_blocking=True)
        masks = masks.to('cuda', non_blocking=True)
        
        with torch.amp.autocast('cuda'):
            outputs = model(images)
            loss = combo_loss(outputs, masks)
            loss = loss / accum_steps
            
        scaler.scale(loss).backward()
        
        # Cập nhật trọng số theo Accumulation
        if (i + 1) % accum_steps == 0 or (i + 1) == len(train_loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True) # Tối ưu 1
            scheduler.step() # Cập nhật Learning Rate mỗi bước
            
    # Tối ưu 3: Dọn rác VRAM tuyệt đối
    torch.cuda.empty_cache()
    
    # 4. Validation siêu tốc
    model.eval()
    val_loss = 0
    with torch.inference_mode(): # Tốt hơn no_grad()
        for images, masks in val_loader:
            images = images.to('cuda', non_blocking=True)
            masks = masks.to('cuda', non_blocking=True)
            with torch.amp.autocast('cuda'):
                outputs = model(images)
                # Tính val_loss và mIoU tại đây
```
