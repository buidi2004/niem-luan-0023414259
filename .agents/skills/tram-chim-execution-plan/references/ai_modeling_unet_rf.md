# HƯỚNG DẪN HUẤN LUYỆN MÔ HÌNH VÀ BASELINE (CHO AI AGENT)

**Dự án:** NLCNPM23CS-28  
**Nhiệm vụ:** Xây dựng Baseline (Random Forest) và Deep Learning (U-Net).  
**Thư viện cốt lõi:** `segmentation_models_pytorch` (SMP), `albumentations`, `scikit-learn`, `torchmetrics`.

## 1. THIẾT KẾ PYTORCH DATASET (PATCHING)

Vì ảnh vệ tinh rất lớn, không thể đưa toàn bộ vào GPU. Agent phải viết class `SentinelDataset(Dataset)`:
* **Input:** File ảnh TIFF (6 kênh: `B2, B3, B4, B8, B11, NDVI`) và Mask TIFF (1 kênh).
* **Cơ chế:** Cắt ngẫu nhiên (Random Crop) hoặc cắt dạng lưới (Grid Patching) với kích thước `256x256` pixel.
* **Data Augmentation:** Dùng thư viện `albumentations` (`A.HorizontalFlip`, `A.VerticalFlip`, `A.RandomRotate90`). **Tránh** dùng các phép biến đổi màu sắc (`ColorJitter`) vì phổ vệ tinh mang tính vật lý chặt chẽ.

## 2. BASELINE MACHINE LEARNING (RANDOM FOREST)

Trước khi train U-Net, viết script `train_rf.py`:
* Làm phẳng (Flatten) ảnh đa phổ và mask từ 2D thành bảng 1D (`N_pixels × 6` đặc trưng).
* Bỏ qua các pixel có nhãn `0` (Background).
* Dùng `RandomForestClassifier(n_estimators=100)` từ `sklearn` để kiểm tra khả năng tách lớp phổ trước khi tốn GPU train Deep Learning.

## 3. KIẾN TRÚC DEEP LEARNING (U-NET)

Sử dụng thư viện `segmentation_models_pytorch`:
* **Model:** `Unet`
* **Encoder:** `resnet34` hoặc `efficientnet-b0`.
* **in_channels:** `6` (hoặc số lượng băng tần từ GEE). Vì `in_channels > 3`, khởi tạo `encoder_weights=None` (hoặc sao chép trọng số RGB cho 3 kênh đầu, các kênh sau init random).
* **classes:** `8` (7 lớp phủ `1..7` + 1 lớp nền `0`).

## 4. HÀM MẤT MÁT (LOSS FUNCTION) CHO DỮ LIỆU MẤT CÂN BẰNG

Rừng tràm và cỏ chiếm đa số, trong khi sen súng/đất cháy rất nhỏ. **BẮT BUỘC** dùng Combo Loss:
* **Dice Loss:** Trị vấn đề mất cân bằng không gian.
* **CrossEntropyLoss(ignore_index=0) / Focal Loss (với Class Weights):** Phạt nặng mô hình nếu đoán sai các lớp thiểu số.

```python
import segmentation_models_pytorch as smp
import torch.nn as nn

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights=None,  # Không dùng pretrained ImageNet vì có 6 channels
    in_channels=6,
    classes=8,
)

dice_loss = smp.losses.DiceLoss(mode="multiclass", ignore_index=0)
ce_loss = nn.CrossEntropyLoss(ignore_index=0)

def combo_loss(y_pred, y_true):
    return dice_loss(y_pred, y_true) + ce_loss(y_pred, y_true)
```

## 5. THƯỚC ĐO (METRICS) ĐÁNH GIÁ

Sử dụng thư viện `torchmetrics`:
* `MulticlassF1Score(num_classes=8, average="macro", ignore_index=0)`
* `MulticlassJaccardIndex(num_classes=8, average="macro", ignore_index=0)` (mIoU)
