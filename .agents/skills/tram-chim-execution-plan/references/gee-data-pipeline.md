# HƯỚNG DẪN KHỞI TẠO VÀ TRUY XUẤT DỮ LIỆU VỆ TINH (CHO AI AGENT)

**Dự án:** NLCNPM23CS-28 - Phân tích lớp phủ VQG Tràm Chim  
**Nguồn dữ liệu chỉ định:** Sentinel-2 L2A (Optical) và Sentinel-1 GRD (Radar).  
**Nền tảng thực thi:** Google Earth Engine (GEE) Python API (`earthengine-api`).

## 1. THÔNG SỐ KHÔNG GIAN (SPATIAL PARAMETERS)

* **Vùng nghiên cứu (AOI):** Vườn Quốc gia Tràm Chim, Đồng Tháp.
* **Hệ tọa độ gốc (CRS):** `EPSG:32648` (UTM Zone 48N). Mọi dữ liệu xuất ra phải được reproject về hệ tọa độ này để tính toán diện tích (mật độ) chính xác ở bước sau.
* **Độ phân giải không gian (Scale):** `10` (mét/pixel). Các băng 20m (như Red-edge, SWIR) GEE sẽ tự động lấy mẫu lại (resample) khi export với `scale=10`.

## 2. QUY TRÌNH TRUY XUẤT SENTINEL-2 L2A (QUANG HỌC)

Nguồn dữ liệu chuẩn: `COPERNICUS/S2_SR_HARMONIZED` (Sản phẩm Level-2A đã hiệu chỉnh khí quyển bề mặt).

### Bước 2.1. Lọc mây bằng SCL (Scene Classification Layer)
Bắt buộc dùng băng `SCL` để loại bỏ mây và bóng mây ở ĐBSCL:
* Giữ lại các pixel có giá trị SCL:
  * `4` (Vegetation)
  * `5` (Not vegetated)
  * `6` (Water)
  * `11` (Snow/Ice - gộp chung trong mask hợp lệ)
* Loại bỏ: Mây xác suất cao (`9`), mây rải rác (`8`), bóng mây (`3`), pixel lỗi (`0`, `1`).

### Bước 2.2. Tính toán Chỉ số Phổ (Spectral Indices)
Thêm các băng (bands) phái sinh vào ảnh trực tiếp trên GEE trước khi tải về:
* **NDVI** = `(B8 - B4) / (B8 + B4)`: Phân tách thực vật (tràm, cỏ).
* **MNDWI** = `(B3 - B11) / (B3 + B11)`: Tách nước ngập khỏi đất và thực vật, xử lý ngập theo mùa.
* **NDMI** = `(B8 - B11) / (B8 + B11)`: Độ ẩm thực vật (hỗ trợ tách cỏ khô/cỏ ướt).

### Bước 2.3. Tạo Composite theo thời gian
Gom tất cả các ảnh trong khoảng thời gian yêu cầu, áp dụng hàm lọc mây (Bước 2.1), sau đó dùng phép tính **`median()`** để tạo ra ảnh duy nhất không có mây.

### Bước 2.4. Các băng tần cần Export (Features)
Chỉ tải về các băng thực sự cần thiết để tiết kiệm I/O:
`['B2', 'B3', 'B4', 'B8', 'B11', 'NDVI', 'MNDWI']` (hoặc kèm `NDMI` khi cần tách cỏ khô/ướt).

## 3. QUY TRÌNH TRUY XUẤT SENTINEL-1 (RADAR - DÙNG CHO MÙA LŨ)

Khi người dùng chọn thời gian vào mùa lũ (Tháng 8 - Tháng 11), mây che khuất Sentinel-2 → kích hoạt nhánh Sentinel-1:
* **Nguồn dữ liệu:** `COPERNICUS/S1_GRD`
* **Cấu hình:**
  * Instrument Mode: `IW`
  * Orbit Properties Pass: `DESCENDING` (hoặc `ASCENDING`, nhưng phải nhất quán)
  * Polarization: `['VV', 'VH']`
* **Tiền xử lý:**
  * Lọc nhiễu đốm (Speckle filtering) bằng Refined Lee hoặc Focal Median 3x3.
  * Đảm bảo giá trị ở hệ số phản xạ Radar (đơn vị dB).

## 4. XỬ LÝ LỖI VÀ ĐẦU RA (OUTPUT HANDLING)

* **Thiếu ảnh:** Nếu khoảng thời gian quá ngắn (VD `< 5` ngày), GEE có thể trả về collection rỗng hoặc bị mây che toàn bộ → catch lỗi và yêu cầu mở rộng `start_date` / `end_date`.
* **Định dạng xuất:** GeoTIFF (Cloud Optimized GeoTIFF - COG nếu có thể) với `crs='EPSG:32648'`, `scale=10` để backend đọc bằng `rasterio` theo từng block mà không tràn RAM.
