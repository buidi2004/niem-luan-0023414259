# Báo cáo Kiểm tra & Thực nghiệm Hệ thống AI/WebGIS VQG Tràm Chim (NLCNPM23CS-28)

- **Đề tài Niên luận CNPM:** Xây dựng công cụ phân vùng và đánh giá mật độ cây rừng và cỏ ngập nước của rừng Tràm Chim qua ảnh vệ tinh dựa trên máy học (`NLCNPM23CS-28`)
- **Sinh viên thực hiện:** `23414259` — **Bùi Văn Dĩ** | **Lớp:** `ĐHCNTT23A-CS` | **Ngành:** `Khoa học máy tính`
- **Giảng viên hướng dẫn:** **ThS. Nguyễn Quốc Anh** | **Báo cáo Word chính thức:** [BAO_CAO_NIEN_LUAN_NLCNPM23CS-28.docx](BAO_CAO_NIEN_LUAN_NLCNPM23CS-28.docx)

---

## 1. Dữ liệu thực nghiệm & Không gian chuẩn hóa (`EPSG:32648`)

- **Nguồn dữ liệu Google Earth Engine (thực tế 2023–2026):** `COPERNICUS/S2_SR_HARMONIZED` (3 mùa: Khô T1–T3, Chuyển mùa T4–T6, Lũ T8–T11, lọc mây Cloud Score+ & SCL), `COPERNICUS/S1_GRD` (`IW DESCENDING`, lọc đốm Refined Lee 3×3) và lượng mưa ngày `UCSB-CHG/CHIRPS/DAILY`.
- **Không gian lưới chuẩn:** Kích thước raster `1580 × 1100 px` (`10 m/pixel`, `EPSG:32648`), diện tích biên vector chuẩn `7.120,8 ha`, diện tích cắt vector WebGIS `7.150,69 ha`, tổng `715.656 px` hợp lệ trong AOI (`7.156,56 ha`).
- **Phân hoạch chống rò rỉ:** Lưới khối `1×1 km` kèm vùng đệm `250 m` (`IGNORE_INDEX = 255`), chuẩn hóa thống kê phổ riêng trên tập huấn luyện, khóa ghi tập kiểm thử `split='test'` (HTTP `403`).
- **Tự sinh hạt giống SLIC đa năm (`anchor_2026_report.json`):** `30.484` superpixel, loại trừ `7.278` mảng biến động bất thường (`255`), tách 2 nhóm Rừng tràm (`1A` tán kín: `6.735 px`; `1B` tràm thưa/non: `880 px`), tổng hạt giống tự động: Tràm = `8.000 px`, Cỏ ngập nước = `8.000 px`, Mặt nước = `5.294 px`, Đất trống / Đê kênh = `4.413 px`.

---

## 2. Kết quả Ablation & Kiểm định Không gian (`data/outputs/final_ready/anchor_2026_report.json`)

| Cấu hình mô hình | Số lớp | Validation Macro-F1 | Overall Accuracy (OA) | Ghi chú |
| :--- | :---: | :---: | :---: | :--- |
| Chỉ mùa lũ S2 (Quang học) | 7 lớp | `0,2126` | — | Che mây và ngập sâu |
| Chỉ mùa lũ S1 (Radar SAR) | 7 lớp | `0,2387` | — | Xuyên mây, thiếu màu phổ |
| Chỉ mùa khô S2 (L2A) | 7 lớp | `0,3622` | — | Lẫn cỏ khô và tràm thưa |
| Khô + Lũ (S2 + Radar S1) | 7 lớp | `0,4885` | — | Bổ trợ tán xạ thân gỗ `VH` |
| 3 mùa + Chỉ số phổ + Satellite Embedding | 7 lớp | `0,5315` | — | Tận dụng trọn chu kỳ thủy văn |
| Random Forest ngữ cảnh không gian | 7 lớp | `0,5773` | — | Cao nhất trước khi gộp 4 lớp |
| Đồng huấn luyện SLIC tự giám sát (`color_cotrain_report.json`) | 4 lớp | `0,8056` | — | Hợp nhất chuẩn 4 lớp phủ |
| **Kiểm định chéo không gian 4-Fold (Mốc chuẩn 2026)** | **4 lớp** | **`0,9579`** | **`0,9611`** | Trung bình 4 fold độc lập |
| **Mô hình Mốc chuẩn 2026 — Vòng tối ưu 2** | **4 lớp** | **`0,9600`** | **`0,9644`** | IoU Tràm `0,9591`, Cỏ `0,9315`, Nước `0,9128`, Đất/Đê `0,8902` |

- **Mạng ResNet34-UNet 6 băng trên WebGIS GPU:** `best_val_miou = 0,5350` (IoU Rừng tràm `0,7910`, IoU Cỏ ngập nước `0,7645`).

---

## 3. Chuỗi ổn định sinh thái 4 lớp & Mật độ `50×50 m` (2023–2026)

Nguồn dữ liệu: `data/outputs/final_ready/tramchim_2023_2026_series.csv` (mật độ lai Sub-pixel `eff_pct = 0,5 × hard_pct + 0,5 × soft_pct`).

| Năm | Rừng tràm (ha) | Cỏ ngập nước (ha) | Mặt nước (ha) | Đất / Đê (ha) | Ô Tràm 50 m | Mật độ Tràm TB (%) | Ô Cỏ 50 m | Mật độ Cỏ TB (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2023** | `2.624,30` | `3.883,38` | `589,20` | `59,68` | `18.192` | `78,33%` | `23.066` | `67,84%` |
| **2024** | `2.638,89` | `4.301,80` | `92,20` | `123,67` | `15.497` | `79,19%` | `24.014` | `71,99%` |
| **2025** | `2.855,21` | `4.147,56` | `79,63` | `74,16` | `16.648` | `81,22%` | `23.151` | `72,16%` |
| **2026** | `2.921,75` | `4.044,22` | `107,64` | `82,95` | `18.482` | `80,22%` | `21.258` | `76,62%` |

- **Ổn định sinh thái rừng tràm (2023–2026):** Trung bình `2.760,04 ha`, hệ số biến thiên `CV = 5,47%`.
- **Đối chiếu Quyết định `1106/QĐ-BNNMT` (hiện trạng rừng 2025):** Toàn quốc `14.971.553 ha` (che phủ `42,03%`), ĐBSCL `~221.000 ha`; VQG Tràm Chim đạt `2.855,21 ha` (`39,90%` trên lưới `10 m` `7.156,56 ha` / `39,93%` cắt vector WebGIS `7.150,69 ha`, chiếm `1,29%` diện tích rừng toàn vùng ĐBSCL).

---

## 4. Hiệu năng thực thi GPU & Kiểm thử Toàn hệ thống

- **Suy luận GPU GTX 1650 (`onnx_cuda`, `chunk_size=8` + `pyogrio`):** Xử lý trọn vẹn VQG Tràm Chim lưới `50×50 m` trong `8,60 – 9,12 giây/năm` (tối ưu ~7× từ `61,18 giây`).
- **Đũa thần phổ Z-score (`fast_labeling.py`):** Phản hồi trung bình `26 ms`, kèm API duyệt 1-Click 30 mảng AI bất đồng (`/api/labels/disagreement-superpixels`).
- **Backend API Unit Tests (`unittest tests/test_api.py tests/test_aoi_boundary.py -v`):** **`17/17 OK`**.
- **AI Worker Anti-Leakage & CRS Pytest (`pytest /app/tests -q`):** **`56/56 PASSED`**.
- **WebGIS Playwright E2E (`1440×900` / Retina `2880×1800`):** `0` lỗi console, `0` lỗi HTTP `4xx/5xx`, tải trực tiếp báo cáo Word tại `GET /api/thesis/nien-luan.docx` (`200 OK`).
