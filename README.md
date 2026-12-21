# NLCNPM23CS-28 — Xây dựng công cụ phân vùng và đánh giá mật độ cây rừng và cỏ ngập nước của rừng Tràm Chim qua ảnh vệ tinh dựa trên máy học

<p align="center">
  <img src="docs/images/ui_01_analyze_50m.jpg" alt="Giao diện WebGIS VQG Tràm Chim — Phân tích AI & Lưới mật độ 50×50m" width="96%"/>
</p>

<p align="center">
  <strong>Trường Đại học Đồng Tháp — Khoa Công nghệ và Kỹ thuật</strong><br/>
  Sinh viên thực hiện: <strong>0023414259 – Bùi Văn Dĩ</strong> &nbsp;|&nbsp; Lớp: <strong>ĐHCNTT23A-CS</strong> &nbsp;|&nbsp; Ngành: <strong>Khoa học máy tính</strong><br/>
  Giảng viên hướng dẫn: <strong>ThS. Nguyễn Quốc Anh</strong> &nbsp;|&nbsp; Hoàn thành: <strong>Tháng 12/2026</strong>
</p>

<p align="center">
  <a href="BAO_CAO_NIEN_LUAN_NLCNPM23CS-28.docx"><strong>📄 Báo cáo Word (.docx)</strong></a> &nbsp;•&nbsp;
  <a href="Slide-BuiVanDi.pptx"><strong>📊 Slide thuyết trình (.pptx)</strong></a> &nbsp;•&nbsp;
  <a href="demo_tramchim_e2e_full.mp4"><strong>🎬 Video Demo E2E 1080p (.mp4)</strong></a> &nbsp;•&nbsp;
  <a href="demo_tramchim_e2e_full.srt"><strong>💬 Phụ đề (.srt)</strong></a>
</p>

---

## 1. Bộ sản phẩm bàn giao đầy đủ

| Hạng mục | Tệp tin | Dung lượng | Mô tả |
| :--- | :--- | :---: | :--- |
| **Báo cáo Niên luận** | [`BAO_CAO_NIEN_LUAN_NLCNPM23CS-28.docx`](BAO_CAO_NIEN_LUAN_NLCNPM23CS-28.docx) | `11,49 MiB` | Chuẩn ĐH Đồng Tháp, 35 hình nén `220 ppi`, 17 bảng, 26 tài liệu tham khảo |
| **Slide bảo vệ** | [`Slide-BuiVanDi.pptx`](Slide-BuiVanDi.pptx) | `2,78 MiB` | 15 slide `16:9` với sơ đồ vector sắc nét, đồng bộ 100% số liệu báo cáo |
| **Video Demo E2E** | [`demo_tramchim_e2e_full.mp4`](demo_tramchim_e2e_full.mp4) | `77,66 MiB` | Full HD `1080p`, Auto-Zoom mượt kiểu Screen Studio, bìa trắng ĐH Đồng Tháp, phụ đề tiếng Việt |
| **Phụ đề rời** | [`demo_tramchim_e2e_full.srt`](demo_tramchim_e2e_full.srt) | `5 KB` | 34 câu hướng dẫn sử dụng E2E đồng bộ theo video |

---

## 2. Giao diện WebGIS thực tế (3 phân hệ thời gian thực)

| Phân tích AI & Lưới 50×50 m | Ảnh GEE 2.5m & So sánh 2 kỳ |
| :---: | :---: |
| <img src="docs/images/ui_01_analyze_50m.jpg" alt="Phân tích AI 50x50m" width="100%"/> | <img src="docs/images/ui_02_gee25m_compare.jpg" alt="Ảnh GEE 2.5m và so sánh 2 kỳ" width="100%"/> |
| **Mini QGIS (Màu giả B8-B4-B3 & Duyệt 1-Click)** | **Luận văn & Sơ đồ Live Sync + Tải Word** |
| <img src="docs/images/ui_03_mini_qgis.jpg" alt="Mini QGIS" width="100%"/> | <img src="docs/images/ui_04_thesis_live_sync.jpg" alt="Luận văn và Sơ đồ" width="100%"/> |

<p align="center">
  <img src="docs/images/ui_05_guided_tour_e2e.jpg" alt="Hướng dẫn tương tác E2E từng bước" width="88%"/><br/>
  <em>Chế độ <strong>Hướng dẫn tương tác E2E</strong> chỉ dẫn từng bước trực tiếp trên giao diện cho người mới.</em>
</p>

---

## 3. Kiến trúc hệ thống & Quy trình AI 4 lớp (2023–2026)

Hệ thống WebGIS + AI gồm **5 dịch vụ Docker Compose** (React/Vite + MapLibre GL, FastAPI + WebSocket, Celery AI Worker `ONNX Runtime CUDA` trên GTX 1650, PostgreSQL 16 + PostGIS 3.4, Redis 7), chuẩn hóa tọa độ phẳng **`EPSG:32648`** trên toàn VQG Tràm Chim (công nhận Ramsar **02/02/2012**, lễ đón nhận chứng chỉ **22/5/2012**; diện tích `7.120,8 ha` vector / **`7.156,56 ha`** lưới raster `10 m`).

| Kiến trúc 5 dịch vụ Docker & PostGIS | Quy trình AI Mốc chuẩn 2026 (SLIC 1A/1B) |
| :---: | :---: |
| <img src="docs/images/system_architecture.png" alt="Kiến trúc hệ thống" width="100%"/> | <img src="docs/images/ai_pipeline_2026.png" alt="Quy trình AI 2026" width="100%"/> |

### Hệ phân loại chuẩn 4 lớp phủ (`10 m/pixel`)

| Mã lớp | Tên lớp phủ | Màu hiển thị | Hạt giống chuẩn Mốc 2026 |
| :---: | :--- | :---: | :--- |
| **1** | **Rừng tràm** | `#16a34a` (Xanh lá đậm) | `8.000 px` (`6.735` SLIC 1A + `880` SLIC 1B + `385` mẫu xác thực phổ–radar) |
| **2** | **Cỏ ngập nước** | `#facc15` (Vàng) | `8.000 px` (cỏ ống, lúa ma, cỏ năng, thủy sinh ngập nước) |
| **3** | **Mặt nước** | `#0284c7` (Xanh dương) | `5.294 px` (JRC Water + `MNDWI > 0,08` / `VV < −16,0 dB`) |
| **4** | **Đất trống / Đê kênh** | `#9333ea` (Tím) | `4.413 px` (bờ đê bao, nền đất khô, vết cháy `BSI > 0,08`) |

---

## 4. Kết quả bản đồ, mật độ `50×50 m` & kiểm định khoa học

<p align="center">
  <img src="docs/images/map_4class_2023_2026.jpg" alt="Bản đồ phân loại 4 lớp VQG Tràm Chim 2023–2026" width="90%"/><br/>
  <em>Chuỗi bản đồ phân bố không gian 4 lớp phủ VQG Tràm Chim giai đoạn 2023–2026 (7.156,56 ha).</em>
</p>

| Mật độ Rừng tràm `50×50 m` (2023 → 2026) | Mật độ Cỏ ngập nước `50×50 m` (2023 → 2026) |
| :---: | :---: |
| <img src="docs/images/map_density_melaleuca_50m.jpg" alt="Mật độ rừng tràm 50m" width="100%"/> | <img src="docs/images/map_density_grass_50m.jpg" alt="Mật độ cỏ ngập nước 50m" width="100%"/> |

| Tiến trình Ablation (7 lớp → 4 lớp) | Đối chiếu QĐ `1106/QĐ-BNNMT` (2025) |
| :---: | :---: |
| <img src="docs/images/ablation_4class.png" alt="Biểu đồ Ablation" width="100%"/> | <img src="docs/images/qd1106_comparison_2025.png" alt="Đối chiếu QĐ 1106" width="100%"/> |

<p align="center">
  <img src="docs/images/season_card_2025_flood.jpg" alt="Ảnh vệ tinh Sentinel-2 và bản đồ 4 lớp cắt chuẩn Mùa lũ 2025" width="60%"/><br/>
  <em>Thẻ ảnh cắt chuẩn ranh giới thật — Năm 2025, Mùa lũ (T8–T11): Sentinel-2 sạch mây (trên) và bản đồ 4 lớp 10 m (dưới).</em>
</p>

### Tóm tắt chỉ số thực nghiệm & kiểm định minh bạch
- **Kiểm định nội bộ trên bộ nhãn đối chiếu SLIC đa năm (Spatial 4-Fold CV):** `Macro-F1 = 0,9600` (trung bình 4-Fold `0,9579`, `OA = 0,9611`); nhánh `U-Net` 6 băng WebGIS đạt `best_val_miou = 0,5350`.
- **Kiểm định độc lập bên ngoài:** đồng thuận không gian `74,03%` (2020) và `78,54%` (2021) với ESA WorldCover + JRC Water; tập điểm `gold_test` đạt `OA = 0,6250`, `Macro-F1 = 0,6222`.
- **Chuỗi sinh thái Rừng tràm `2023–2026`:** `2.624,30 ha` (2023) → `2.638,89 ha` (2024) → `2.855,21 ha` (2025, `39,90%` lưới `10 m`) → `2.921,75 ha` (2026), `CV = 5,47%`. *(Lưu ý: tỷ lệ `42,03%` trong QĐ `1106/QĐ-BNNMT` chỉ tính rừng đủ tiêu chí thành rừng, trong khi Lớp 1 của đề tài gộp cả tràm non/thưa `1B` nên `39,90%` là đối chiếu gần đúng về độ phủ sinh thái.)*
- **Phân khu `50×50 m`:** Khối Đông (`A2`, `1.899,11 ha`): rừng tràm phủ `75,55%–78,09%`; Khối Tây (`A1, A3–A5`, `5.257,45 ha`): mật độ cỏ ngập nước TB đạt `71,07%–81,03%` (`81,03%` năm 2026, cao hơn TB toàn Vườn `76,62%`).
- **Hiệu năng & kiểm thử phần mềm:** GPU GTX 1650 `8,60–9,12 giây/năm` (**`~7×`** nhanh hơn bản đầu `61,18 giây`); Backend API **`17/17 OK`**, AI Worker **`56/56 Passed`**, Playwright E2E **`0` lỗi**.

---

## 5. Cấu trúc thư mục

```text
.
├── BAO_CAO_NIEN_LUAN_NLCNPM23CS-28.docx  # Báo cáo Word ĐH Đồng Tháp (11,49 MiB)
├── Slide-BuiVanDi.pptx                   # Slide bảo vệ 15 trang sơ đồ vector (2,78 MiB)
├── demo_tramchim_e2e_full.mp4            # Video demo E2E 1080p Auto-Zoom (77,66 MiB)
├── demo_tramchim_e2e_full.srt            # Phụ đề tiếng Việt (34 câu hướng dẫn)
├── docs/images/                          # Hình ảnh giao diện, bản đồ, sơ đồ hiển thị README
├── ai_worker/                            # Celery Worker, GEE pipeline, ONNX CUDA, SLIC labeling
├── backend/                              # FastAPI Gateway, PostGIS models, WebSocket, fast_labeling
├── frontend/                             # React + MapLibre GL + deck.gl + Mini QGIS + Tour E2E
├── scripts/                              # Huấn luyện 2026, ảnh mùa 2023–2026, xuất Word/.md
├── data/tram_chim_aoi.geojson            # Ranh giới chuẩn VQG Tràm Chim (Khối Tây + Khối Đông)
├── docker-compose.yml
├── .env.example
└── run.sh
```

---

## 6. Khởi chạy nhanh (Docker)

1. Sao chép `.env.example` thành `.env`, đặt Service Account Google Earth Engine tại `secrets/gee-key.json`.
2. Khởi chạy 5 container:
   ```bash
   chmod +x run.sh
   ./run.sh up      # Khởi động hệ thống (hoặc ./run.sh mở menu tương tác)
   ./run.sh status  # Kiểm tra GPU VRAM, Worker, GEE & API
   ```
3. Mở trình duyệt:
   - **WebGIS & Mini QGIS:** http://localhost:5173 (bấm **`🧭 Hướng dẫn E2E`** ở bảng điều khiển để xem hướng dẫn trực quan từng bước).
   - **FastAPI Swagger Docs:** http://localhost:8001/docs
   - **Tái tạo báo cáo Word:** `python3 scripts/build_nien_luan_docx.py`
