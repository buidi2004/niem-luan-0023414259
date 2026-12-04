# HƯỚNG DẪN XỬ LÝ CHU KỲ NƯỚC VÀ SINH THÁI (CHO AI AGENT)

**Dự án:** NLCNPM23CS-28  
**Đặc thù:** Tràm Chim có mùa lũ (T8–T11) và mùa khô (T12–T4).

## 1. QUY TẮC HIỆU CHỈNH KẾT QUẢ AI (POST-PROCESSING) MÙA LŨ

Khi dự đoán ảnh vào mùa lũ (ví dụ tháng 9), nếu pixel có `MNDWI > 0` (được nhận diện là Nước), nhưng trước đó ở mùa khô (tháng 3) pixel đó được nhận diện là "Rừng tràm" (dựa trên chuỗi thời gian), thì đây là **Rừng tràm ngập nước**, không phải là lớp "Mặt nước" thuần túy.

## 2. CHỈ ĐẠO CHO AGENT (LOGIC HẬU XỬ LÝ)

Agent cần thêm một bước filter trong Celery worker sau khi inference:

1. Đọc kết quả Semantic Segmentation.
2. Quét mảng NumPy.
3. Áp dụng Rule (mã giả):

```python
# If (Predicted == MẶT_NƯỚC) AND (NDVI > 0.3):
#     Class = TRÀM_NGẬP_NƯỚC (hoặc CỎ_NGẬP)
```

*(Lưu ý: Mức ngưỡng `NDVI > 0.3` áp dụng cho pixel trộn - mixed pixel, vì tán tràm vượt lên trên mặt nước vẫn có phổ xanh).*
