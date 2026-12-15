# NLCNPM23CS-28 — Xây dựng công cụ phân vùng và đánh giá mật độ cây rừng và cỏ ngập nước của rừng Tràm Chim qua ảnh vệ tinh dựa trên máy học

- **Sinh viên thực hiện:** `0023414259` — **Bùi Văn Dĩ** | **Lớp:** `ĐHCNTT23A-CS` | **Ngành:** `Khoa học máy tính`
- **Giảng viên hướng dẫn:** **ThS. Nguyễn Quốc Anh** | **Trường Đại học Đồng Tháp**
- **Báo cáo Niên luận Word (chuẩn ĐH Đồng Tháp):** [BAO_CAO_NIEN_LUAN_NLCNPM23CS-28.docx](BAO_CAO_NIEN_LUAN_NLCNPM23CS-28.docx)

## 1. Kiến trúc & Hệ phân loại 4 lớp (2023–2026)

Hệ thống WebGIS + AI (5 container Docker Compose) sử dụng dữ liệu Google Earth Engine (`Sentinel-2 L2A` đa mùa + `Sentinel-1 SAR`), Ensemble (`Random Forest` + `LightGBM`) & `ResNet34-UNet` (`ONNX CUDA` trên GTX 1650), FastAPI + WebSocket, Celery + Redis và PostgreSQL/PostGIS (`EPSG:32648`, lưới mật độ chuẩn `50×50 m` và `100×100 m`).

| Mã lớp | Tên lớp phủ | Màu WebGIS / Bản đồ | Mô tả trọng tâm |
| :---: | :--- | :---: | :--- |
| **1** | **Rừng tràm** | `#16a34a` (Xanh lá đậm) | Gồm tràm tán kín (`1A`) và tràm non/tràm thưa (`1B`) |
| **2** | **Cỏ ngập nước** | `#facc15` (Vàng) | Cỏ ống, lúa ma, cỏ năng, thủy sinh ngập nước |
| **3** | **Mặt nước** | `#0284c7` (Xanh dương) | Lung sâu, hồ trữ nước và mạng kênh nội đồng |
| **4** | **Đất trống / Đê kênh** | `#9333ea` (Tím) | Bờ đê bao, nền đất khô lộ thiên, vết cháy khô |

## 2. Kết quả thực nghiệm & kiểm định chính (2023–2026)

- **Kiểm định nội bộ trên bộ nhãn đối chiếu SLIC đa năm (Spatial 4-Fold CV):** `Macro-F1 = 0,9600` (trung bình 4-Fold `0,9579`, `OA = 0,9611`); mạng `U-Net` 6 băng WebGIS đạt `best_val_miou = 0,5350`.
- **Kiểm định độc lập bên ngoài:** đồng thuận không gian `74,03%` (2020) và `78,54%` (2021) với ESA WorldCover + JRC Water; đạt `OA = 0,6250`, `Macro-F1 = 0,6222` trên tập điểm kiểm chứng `gold_test`.
- **Chuỗi sinh thái Rừng tràm `2023–2026` (`7.156,56 ha` trên lưới `10 m`):** `2.624,30 ha` (2023) → `2.638,89 ha` (2024) → `2.855,21 ha` (2025, tiệm cận gần đúng bối cảnh QĐ `1106/QĐ-BNNMT`) → `2.921,75 ha` (2026), hệ số biến thiên `CV = 5,47%`.
- **Hiệu năng GPU GTX 1650:** `8,60–9,12 giây/năm` toàn Vườn (`~7×` nhanh hơn bản đầu `61,18 giây`).
- **Kiểm thử phần mềm:** Backend API `17/17 OK`, AI Worker `56/56 Passed`, Playwright E2E Retina `0` lỗi.

## 3. Cấu trúc thư mục gọn gàng

```text
.
├── BAO_CAO_NIEN_LUAN_NLCNPM23CS-28.docx  # Báo cáo Word ĐH Đồng Tháp (đã nén ảnh 220 ppi)
├── ai_worker/                            # Celery Worker, GEE pipeline, ONNX CUDA, SLIC labeling
├── backend/                              # FastAPI Gateway, PostGIS models, WebSocket, fast_labeling
├── frontend/                             # React + MapLibre GL + deck.gl + Mini QGIS + Hướng dẫn E2E
├── scripts/                              # Huấn luyện 2026, ảnh mùa 2023–2026, sinh báo cáo .md/.docx
├── data/tram_chim_aoi.geojson            # Ranh giới chuẩn VQG Tràm Chim (Khối Tây + Khối Đông)
├── docker-compose.yml
├── .env.example
└── run.sh
```

## 4. Khởi chạy nhanh (Docker) & Hướng dẫn WebGIS

1. Sao chép `.env.example` thành `.env`, đặt Service Account GEE tại `secrets/gee-key.json`.
2. Khởi chạy toàn bộ 5 container:
   ```bash
   chmod +x run.sh
   ./run.sh up      # Hoặc ./run.sh mở menu tương tác 1..10
   ./run.sh status  # Kiểm tra GPU VRAM, Worker, GEE & API
   ```
3. Mở trình duyệt:
   - **WebGIS & Mini QGIS:** http://localhost:5173 (bấm nút **`🧭 Hướng dẫn E2E`** ở bảng điều khiển để xem hướng dẫn trực quan từng bước, dùng phím `1..4` duyệt 1-Click 30 mảng bất đồng hoặc nhấn `R` soi RGB thật).
   - **FastAPI Swagger:** http://localhost:8001/docs
   - **Tái tạo báo cáo Word:** `python3 scripts/build_nien_luan_docx.py`
