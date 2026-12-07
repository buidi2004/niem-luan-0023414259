# HƯỚNG DẪN XÂY DỰNG CHỨC NĂNG GÁN NHÃN TRÊN WEB (MINI QGIS CHO AI AGENT)

**Dự án:** NLCNPM23CS-28  
**Mục tiêu:** Tích hợp công cụ gán nhãn đa giác (Polygon) trực tiếp trên Frontend React/MapLibre lẫn chế độ **2D (Không WebGL)** dự phòng, kết hợp ảnh nền Sentinel-2 thật, AI gán nhãn mồi tự động, Đũa thần quang phổ và tối ưu thao tác vẽ nhanh không ngắt chuột.

## 1. NGUYÊN TẮC VẬT LÝ & ĐỘ PHÂN GIẢI SENTINEL-2 (10m × 10m)

- **Kích thước tối thiểu:** 1 pixel Sentinel-2 = `10m × 10m = 100 m²`. Tuyệt đối không thu nhỏ vùng vẽ xuống 5m² hay 10m². Mỗi đa giác nhãn **bắt buộc >= 300 m²** (khuyến nghị `>= 400 m²`, tức tối thiểu `4` pixel `20×20m`) để rasterize không bị mất pixel hoặc sai nội suy.
- **Đa dạng sắc thái Rừng tràm:** Tràm già (xanh thẫm), tràm non (xanh đọt chuối), tràm ngập nước (xanh đen) đều được khoanh riêng từng mảng đồng nhất và gán chung `class_id = 1` để U-Net học trọn đặc trưng kết cấu tán cây.

## 2. CẤU TRÚC GIAO DIỆN GÁN NHÃN NÂNG CAO (FRONTEND)

**Lưu ý tương thích bắt buộc:**
- Mini QGIS **phải hoạt động đồng bộ trên cả MapLibre WebGL ([DensityMap.jsx](../../../frontend/src/components/DensityMap.jsx)) lẫn 2D Canvas ([Fallback2DMap.jsx](../../../frontend/src/components/Fallback2DMap.jsx))** với chuẩn `FeatureCollection` `properties: { class_id }`.
- Giữ lớp ảnh tham chiếu thực tế Sentinel-2 kỳ 2025 (**`S2 Thật 2025`** RGB B4-B3-B2 và **`S2 B8-B4-B3`** màu giả) bên dưới lớp vẽ để tránh lệch thời điểm so với nền Esri/vệ tinh khác.

**5 công cụ vẽ & chỉnh sửa liên tục (không ngắt chuột):**
1. **`Kéo khung` (`rect`):** Nhấn giữ chuột trái kéo thả thành hình chữ nhật rồi nhả chuột để chốt nhanh 1 vùng. Bật sẵn **"Tự canh lưới 10m & >= 300 m²"**: bám đỉnh vào bước lưới `10m`, tự canh tối thiểu `20×20m (400 m²)` hoặc `30×10m (300 m²)` nếu kéo trượt nhẹ, hiển thị kích thước + số pixel ngay tại con trỏ và giữ nguyên trạng thái vẽ liên tục sang hình tiếp theo.
2. **`Kéo tự do` (`lasso`):** Nhấn giữ chuột trái lia theo biên tự nhiên, nhả chuột tự làm mượt đỉnh (Douglas-Peucker), tự canh & kiểm tra `>= 300 m²`.
3. **`Chấm đỉnh` (`poly`):** Click thả từng đỉnh kèm dây nối live tới con trỏ và HUD diện tích; bấm `Space` / `Enter` hoặc double-click để chốt và tiếp tục vẽ mới không ngắt chuột.
4. **`Đũa thần` (`wand`):** Click 1 điểm vào hồ nước hoặc mảng tràm/cỏ đồng nhất -> gọi `POST /api/labels/magic-wand` tự tách vùng bám sát ranh giới quang phổ.
5. **`Sửa đỉnh` (`edit`):** Click chọn đa giác (đặc biệt sau khi AI gán nhãn mồi), kéo thả trực tiếp từng điểm neo (vertex), bấm điểm trung điểm cạnh để thêm đỉnh, nhấp đúp đỉnh để xóa bớt, hoặc `Delete`/`Backspace` để xóa cả đa giác.

**Phím tắt & Hoàn tác:**
- `1`..`7`: Đổi nhanh `class_id` đang chọn (nếu đang chọn một đa giác ở chế độ `edit`, đổi luôn lớp của đa giác đó).
- `Space` / `Enter`: Chốt đa giác đang chấm dở (`>= 3` đỉnh).
- `Ctrl + Z`: Hoàn tác đỉnh đang chấm hoặc hoàn tác toàn bộ lịch sử thao tác nhãn (vẽ mới, kéo đỉnh, xóa, AI gán nhãn mồi, Đũa thần).
- `Shift + kéo` (hoặc chuột giữa/phải): Trượt bản đồ mà không ngắt công cụ vẽ; lăn chuột zoom bình thường.
- Sử dụng global `window` pointer listeners trong lúc kéo để không bao giờ bị ngắt nét khi con trỏ chạm mép panel/tooltip.

## 3. API BACKEND & AI WORKER CHO MINI QGIS

1. **AI Pre-labeling (`POST /api/labels/prelabel`)**
   - Input: `{ bounds: [west, south, east, north], min_area_m2: 400, target_classes?: number[] }`.
   - Worker: chạy mô hình U-Net (`classification`, `fast_majority_filter`) trên cửa sổ có đệm ngữ cảnh `>= 256×256`, dùng `rasterio.features.shapes()` vector hóa kết quả, lọc đa giác `>= min_area_m2` (`>= 300 m²`), đơn giản hóa đỉnh và chuyển sang `EPSG:4326` trả về Frontend làm **nhãn mồi**.
2. **Đũa thần (`POST /api/labels/magic-wand`)**
   - Input: `{ lng, lat, class_id, tolerance: 16, min_area_m2: 300 }`.
   - Worker: quy đổi tọa độ sang `EPSG:32648`, đọc cửa sổ `128×128` pixel quanh điểm click trên Sentinel-2 `[B8, B11, NDVI, MNDWI]`, chạy `cv2.floodFill(..., flags=cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE)` kèm lọc `MNDWI`, lấp lỗ rỗng nhỏ và xuất Polygon via `rasterio.features.shapes()` (`>= 300 m²`).
3. **Tự động bóc tách mảng màu không giám sát (`POST /api/labels/auto-cluster`)**
   - Input: `{ bounds: [west, south, east, north], n_clusters: 5, min_area_m2: 400 }`.
   - Worker: crop Sentinel-2 kỳ 2025 theo Bounding Box, reshape 3 kênh `[B8, B4, B3]` về `(N, 3)`, chạy `sklearn.cluster.KMeans(n_clusters=5)` rồi vectorize qua `rasterio.features.shapes()` thành GeoJSON `FeatureCollection` (`>= 400 m²`).
4. **Rasterize & Kiểm tra phổ (`POST /api/labels/rasterize`)**
   - Ép `mask_2025.tif` (giữ nét mảnh bằng `all_touched_small=True`), đối chiếu chỉ số NDVI thực tế của Sentinel-2 để cảnh báo đa giác lệch nền/quá nhỏ, cắt patch `web_2025_patch_*.tif` đưa vào `train_unet.py` (ghim chặt trong tập train với trọng số `WeightedRandomSampler = 4.0`).
5. **Ảnh tham chiếu Sentinel-2 (`GET /api/labels/reference-meta`, `GET /api/labels/reference/{kind}`)**
   - Trả WGS84 bounds + ảnh PNG `rgb` / `false` của kỳ khô 2025.

## 4. QUY ƯỚC MÃ LỚP (DROPDOWN & MÀU HIỂN THỊ)

- `1`: Rừng tràm (`#1b5e20`)
- `2`: Cỏ / Lúa ma - Cỏ ống (`#8bc34a`)
- `3`: Đồng cỏ năng (`#cddc39`)
- `4`: Sen / Súng / Thủy sinh (`#e91e63`)
- `5`: Mặt nước (`#03a9f4`)
- `6`: Đất trống / Đất cháy (`#8d6e63`)
- `7`: Đê / Kênh / Công trình (`#ff9800`)
