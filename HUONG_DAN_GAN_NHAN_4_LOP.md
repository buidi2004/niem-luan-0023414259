# Báo cáo Tối ưu Hóa 4 Lớp & Hướng dẫn Tự Gán Nhãn Chuẩn (Mini QGIS)

## 1. Tóm tắt Chuyển đổi Hệ thống sang Chuẩn 4 Lớp Cốt lõi

Toàn bộ hệ thống (Backend API, AI Worker, Pipeline 2025, và Mini QGIS WebGIS) đã được tối ưu đồng bộ từ **7 lớp chi tiết** về **4 lớp phủ cốt lõi** phù hợp với độ phân giải **10 m/pixel của Sentinel-2** và mục tiêu đề tài (phân vùng & đánh giá mật độ **rừng tràm** và **cỏ ngập nước**):

| `class_id` | Tên lớp chuẩn (4 lớp) | Gộp từ các lớp cũ (7 lớp) | Màu hiển thị |
| :---: | :--- | :--- | :---: |
| **1** | **Rừng tràm** | `1: Rừng tràm` | `#1b5e20` (Xanh rừng đậm) |
| **2** | **Cỏ ngập nước** | `2: Cỏ / Lúa ma - Cỏ ống`, `3: Đồng cỏ năng`, `4: Sen / Súng / Thủy sinh` | `#8bc34a` (Xanh lá non) |
| **3** | **Mặt nước** | `5: Mặt nước` | `#03a9f4` (Xanh dương) |
| **4** | **Đất trống / Đê kênh** | `6: Đất trống / Đất cháy`, `7: Đê / Kênh / Công trình` | `#ff9800` (Cam) |

### Cơ sở Toán học từ Ma trận Tách lớp Jeffries–Matusita (JM)
Kết quả kiểm tra trước đó (`data/outputs/benchmark/class_merge_map.json`) trên ảnh Sentinel-2 10 m đã chỉ ra **4 cặp lớp dưới ngưỡng tách biệt $JM < 1.0$**:
- Cặp `(3: Đồng cỏ năng, 5: Mặt nước)`: **$JM = 0.5874$** (trùng phổ nặng do cỏ năng mọc thưa trên nền ngập nước).
- Cặp `(5: Mặt nước, 7: Đê / Kênh)`: **$JM = 0.8707$** (kênh/đê hẹp `< 10 m` gây hiệu ứng điểm ảnh lai - *Mixed Pixel*).
- Cặp `(6: Đất trống, 7: Đê / Kênh)`: **$JM = 0.8846$** (cùng phản xạ nền đất khô/sáng).
- Cặp `(3: Đồng cỏ năng, 7: Đê / Kênh)`: **$JM = 0.9220$**.

Do các lớp phụ bị lẫn nhãn đầu vào nên mô hình U-Net 7 lớp trước đó (`data/models/unet_resnet34.metrics.json`) chỉ đạt `best_val_miou = 0.1979` (`IoU` lớp 1, 3, 4 = `0.00`, Mặt nước = `0.1071`). Việc gom về 4 lớp giúp loại bỏ nhiễu phổ giữa các loài cỏ/thủy sinh và giữa đất trống/đê bờ ở cấp pixel 10 m.

---

## 2. Những gì đã được Tối ưu trong Mã nguồn

1. **Backend (`backend/app/api/routes.py`)**:
   - Chuẩn hóa `_resolve_class_id_from_props` và `_sanitize_web_label_collection` về `class_id` trong `[1..4]` (tự động map nếu lỡ nhập file cũ có tên lớp cỏ năng/sen súng/đê kênh).
   - Cập nhật `_build_classification_qml()` và `get_pixel_timeseries()` (`gps_envelopes`) sang đúng 4 lớp.
2. **AI Worker (`ai_worker/worker/geo_utils.py`, `tasks.py`, `prepare_data.py`, `train_unet.py`)**:
   - Cập nhật `CLASS_MAPPING`, `_score_spectral_classes`, `_guess_cluster_class_id`, `diagnose_label_spectral_consistency`, và `compute_train_dataset_stats(..., num_classes=5)` về 4 lớp.
   - `retrain_unet_task` ép `num_classes=5` (nền `0` + 4 lớp `1..4`) và kiểm tra `ckpt_classes == 5` để **không nạp nhầm trọng số 8 lớp cũ** khi huấn luyện lại.
3. **Frontend Mini QGIS (`frontend/src/components/labelClasses.js`, `DensityMap.jsx`, `ControlPanel.jsx`, `App.jsx`)**:
   - Đặt mục tiêu khuyến nghị `RECOMMENDED_SAMPLES_PER_CLASS = 10` (**tổng 40 vùng lõi**).
   - Cập nhật chú giải bản đồ `Lớp phủ 10m (4 lớp)`, bộ lọc lớp `1..4`, bảng IoU từng lớp `1..4`.
   - Đã sao lưu bộ nhãn 7 lớp cũ sang `data/processed/web_labels_7class_backup.geojson` và dọn sạch mask/patch cũ để bạn bắt đầu vẽ bộ nhãn 4 lớp sạch hoàn toàn.
4. **Pipeline 4 lớp 2025 → 2022–2025 (`scripts/run_4class_pipeline.py`)**:
   - Hỗ trợ đọc trực tiếp `data/processed/web_labels.geojson` (tự nhận diện Polygon/LineString/Point) để train RF/LightGBM + U-Net 6 băng trên năm 2025 và quét sang 2022–2025.

---

## 3. Hướng dẫn Tự Gán Nhãn Chuẩn 40 Vùng (Mất ~10 phút)

Mở giao diện WebGIS tại `http://localhost:5173`, bật chế độ **Mini QGIS / Gán nhãn** và chọn ảnh nền **Sentinel-2 2025 False-Color (`B8-B4-B3`)** (khuyến nghị dùng ảnh giả màu hồng ngoại để nhìn cực rõ thảm thực vật và nước):

### Quy tắc Vàng khi Khoanh Vùng (Tránh Mixed Pixel)
- **Chỉ khoanh vùng lõi đồng nhất** (diện tích **$\ge 400\text{ m}^2$**, tức tối thiểu $2 \times 2$ ô pixel $10\text{ m}$).
- **Tránh sát mép ranh giới** giữa 2 lớp (ví dụ: lùi vào trong tán rừng tràm $1\text{–}2$ pixel, không chạm mép kênh hay bờ cỏ).
- **Rải đều 4 góc Vườn Quốc gia** (A1, A2, A3, A4, A5) — mỗi lớp **10 vùng** để đảm bảo khi chia khối không gian (`Spatial Block CV`), cả tập Train, Val và Gold Test đều có đủ đại diện.
- **Không dùng công cụ AI tự gán nhãn hàng loạt** — chỉ dùng công cụ **Vẽ Đa Giác** (hoặc **Vẽ Đường** cho kênh/đê hẹp) và **Soi phổ** nếu cần kiểm tra nhanh chỉ số NDVI/MNDWI.

### Bảng Nhận Diện Nhanh 4 Lớp trên Ảnh Sentinel-2 (`B8-B4-B3` & `RGB`)

| Lớp | Tên lớp | Số lượng | Màu trên `B8-B4-B3` (Giả màu) | Màu trên `RGB` (Thật) | Mẹo khoanh chuẩn |
| :---: | :--- | :---: | :--- | :--- | :--- |
| **1** | **Rừng tràm** | **10 vùng** | **Đỏ thẫm / Nâu sậm**, bề mặt **nhám/sần** | Xanh rêu rất đậm | Khoanh giữa các lô rừng tràm dày, tránh các khoảng trống cháy/ngập bên trong |
| **2** | **Cỏ ngập nước** | **10 vùng** | **Đỏ tươi / Hồng sáng / Hồng xám**, bề mặt **mịn đều** | Xanh lá tươi đến xanh úa | Rải đều cả vùng cỏ rậm (hồng tươi) lẫn vùng cỏ năng/sen súng ngập (hồng xám) |
| **3** | **Mặt nước** | **10 vùng** | **Đen thui / Xanh đen đặc kịt** | Xanh đen / Nâu đục | Khoanh giữa các lung nước sâu, hồ lớn hoặc tuyến kênh chính (cách bờ $\ge 10\text{ m}$) |
| **4** | **Đất trống / Đê kênh** | **10 vùng** | **Trắng xám / Nâu tím sáng**, hoặc **dải tuyến thẳng** | Nâu sáng / Xám trắng | Khoanh bãi đất trống, vết cháy khô, hoặc dùng **Vẽ Đường** (`buffer 10 m`) dọc tuyến đê bao |

---

## 4. Quy trình Huấn luyện & Quét Đa năm (Sau khi đủ 40 vùng)

1. **Bước 1 — Lưu & Ép Mask AI trên WebGIS**:
   - Kiểm tra bảng đếm góc Mini QGIS đạt đủ `10 / 10 / 10 / 10` (tổng 40 vùng, không còn cảnh báo màu đỏ về diện tích `< 400 m²` hay lệch phổ).
   - Bấm **Lưu & Ép Mask AI** để hệ thống rasterize ra `mask_2025.tif` và cắt patch `256×256` vào `data/train/`.
2. **Bước 2 — Huấn luyện U-Net 4 lớp trên WebGIS hoặc chạy Pipeline 4 lớp đầy đủ**:
   - **Cách A (Nhanh trên WebGIS)**: Bấm **Huấn luyện U-Net** (20–30 epochs, mất ~1–2 phút trên GPU GTX 1650).
   - **Cách B (Chạy trọn bộ RF + LightGBM + U-Net + Quét 2022–2025 + Xuất báo cáo Olofsson)**:
     ```bash
     docker exec -it tramchim_worker python3 /app/scripts/run_4class_pipeline.py --labels /app/data/processed/web_labels.geojson
     ```
     *(Hoặc chạy trực tiếp trên host nếu môi trường host có đủ thư viện: `python3 scripts/run_4class_pipeline.py`)*.
     Kết quả sẽ xuất vào `data/outputs/four_class/` gồm: `four_class_results.json`, bản đồ phân loại và mật độ lưới `100 m × 100 m` cho 2022–2025.
