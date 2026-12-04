# HƯỚNG DẪN XỬ LÝ DỮ LIỆU TÀI NGUYÊN VN-2000 (CHO AI AGENT)

**Dự án:** NLCNPM23CS-28 (Tài nguyên VQG Tràm Chim)  
**Nhiệm vụ:** Chuyển đổi dữ liệu Shapefile từ VN-2000 Đồng Tháp sang WGS84 / UTM 48N.

## 1. THÔNG SỐ VN-2000 ĐỒNG THÁP

Khi đọc các file vector tài nguyên (ranh giới, phân khu rừng) do Việt Nam cung cấp, Agent **BẮT BUỘC** phải khai báo chuỗi PROJ4 của Đồng Tháp (Kinh tuyến trục 105.5, múi chiếu 3 độ) trước khi chuyển đổi sang `EPSG:32648`.

## 2. CODE SNIPPET CHUẨN ĐỂ CONVERT BẰNG GEOPANDAS

```python
import geopandas as gpd

# Chuỗi PROJ4 chuẩn cho VN-2000 Tỉnh Đồng Tháp (KTT 105.5)
VN2000_DONGTHAP_PROJ4 = (
    "+proj=tmerc +lat_0=0 +lon_0=105.5 +k=0.9999 +x_0=500000 +y_0=0 "
    "+ellps=WGS84 +towgs84=-191.90441429,-39.30318279,-111.45032835,"
    "-0.00928836,0.01975479,-0.00427372,0.252906278 +units=m +no_defs"
)

def standardize_tramchim_boundary(shapefile_path: str) -> gpd.GeoDataFrame:
    # Đọc file gốc
    gdf = gpd.read_file(shapefile_path)

    # Ép kiểu về VN-2000 Đồng Tháp nếu file thiếu file .prj
    if gdf.crs is None:
        gdf = gdf.set_crs(VN2000_DONGTHAP_PROJ4)

    # Chuyển đổi về EPSG:32648 (UTM Zone 48N) để AI Model sử dụng
    gdf_utm = gdf.to_crs("EPSG:32648")

    return gdf_utm
```
