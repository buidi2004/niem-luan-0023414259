# HƯỚNG DẪN KHAI THÁC TÀI NGUYÊN ĐÊ/KÊNH TỪ OSM (CHO AI AGENT)

**Dự án:** NLCNPM23CS-28  
**Nhiệm vụ:** Tự động lấy dữ liệu kênh rạch, lộ giao thông quanh VQG Tràm Chim bằng Overpass API.

## 1. SỬ DỤNG OVERPASS API BẰNG THƯ VIỆN OSMNX

Agent cần dùng thư viện `osmnx` tải tự động hạ tầng đê/kênh thay vì vẽ tay. Khu vực truy vấn: `"Tràm Chim, Tam Nông, Đồng Tháp, Vietnam"`.

> **Lưu ý phiên bản:** Từ `osmnx >= 2.0`, dùng `ox.features_from_polygon(...)` thay cho `ox.geometries_from_polygon(...)` (đã deprecated/removed).

```python
import osmnx as ox
import geopandas as gpd

def get_tramchim_waterways(aoi_polygon):
    # aoi_polygon là Polygon ở hệ tọa độ EPSG:4326
    # 1. Tải dữ liệu kênh rạch (waterway)
    waterways = ox.features_from_polygon(
        aoi_polygon,
        tags={"waterway": True, "natural": "water"},
    )

    # 2. Tải dữ liệu đê bao / đường bộ (highway)
    dykes = ox.features_from_polygon(
        aoi_polygon,
        tags={"highway": True},
    )

    # Kết xuất ra GeoJSON hoặc gộp vào làm Mask cho lớp "Kênh đê"
    return waterways, dykes
```
