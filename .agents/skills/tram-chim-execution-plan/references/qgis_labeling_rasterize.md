# HƯỚNG DẪN ĐỒNG BỘ NHÃN QGIS VÀ TẠO RASTER MASK (CHO AI AGENT)

**Dự án:** NLCNPM23CS-28  
**Nhiệm vụ:** Chuyển đổi dữ liệu Vector (Shapefile/GeoJSON) thành ảnh Raster Mask để đưa vào mô hình Deep Learning.  
**Thư viện bắt buộc:** `geopandas`, `rasterio` (`rasterio.features.rasterize`).

## 1. QUY ƯỚC MÃ LỚP (CLASS MAPPING)

AI Agent phải thiết lập bảng mã lớp (dictionary) cố định trong code xử lý nhãn:
* `0`: Background / Unclassified (Lớp nền)
* `1`: Rừng tràm
* `2`: Cỏ / Lúa ma - Cỏ ống
* `3`: Đồng cỏ năng
* `4`: Sen / Súng / Thủy sinh
* `5`: Mặt nước
* `6`: Đất trống / Đất cháy
* `7`: Đê / Kênh / Công trình

## 2. QUY TẮC ĐỒNG BỘ KHÔNG GIAN (SPATIAL ALIGNMENT STRICT RULES)

Để tránh lỗi lệch pixel khi train mô hình, Mask sinh ra **BẮT BUỘC** phải lấy thuộc tính không gian từ ảnh vệ tinh gốc (Reference TIFF sinh ra từ GEE):
1. **Đọc Reference TIFF:** Dùng `rasterio.open('sentinel_image.tif')` để trích xuất `meta`, `transform`, `width`, `height`, và `crs` (`EPSG:32648`).
2. **Đọc Vector Nhãn:** Dùng `geopandas.read_file('labels.shp')`. Kiểm tra `crs`. Nếu không phải `EPSG:32648`, **phải `.to_crs("EPSG:32648")`**.
3. **Rasterize:** Dùng `rasterio.features.rasterize(shapes, out_shape=(height, width), transform=transform, fill=0, dtype=rasterio.uint8)`.
4. **Lưu Mask:** Ghi ra file `mask.tif` với metadata y hệt ảnh gốc (chỉ đổi `count=1`, `dtype='uint8'`, `nodata=0`).

## 3. MÃ GIẢ (PSEUDOCODE) CHO SCRIPT TẠO MASK

```python
import geopandas as gpd
import rasterio
from rasterio.features import rasterize

CLASS_MAPPING = {
    0: "Background / Unclassified",
    1: "Rừng tràm",
    2: "Cỏ / Lúa ma - Cỏ ống",
    3: "Đồng cỏ năng",
    4: "Sen / Súng / Thủy sinh",
    5: "Mặt nước",
    6: "Đất trống / Đất cháy",
    7: "Đê / Kênh / Công trình",
}

def vector_to_mask(vector_path: str, reference_tiff_path: str, output_mask_path: str) -> None:
    # 1. Đọc ảnh gốc lấy metadata
    with rasterio.open(reference_tiff_path) as ref_src:
        meta = ref_src.meta.copy()
        transform = ref_src.transform
        shape = (ref_src.height, ref_src.width)

    # 2. Đọc vector và chuẩn hóa CRS
    gdf = gpd.read_file(vector_path)
    if gdf.crs != meta["crs"]:
        gdf = gdf.to_crs(meta["crs"])

    # 3. Tạo list (geometry, class_id)
    shapes = ((geom, value) for geom, value in zip(gdf.geometry, gdf["class_id"]))

    # 4. Rasterize
    mask = rasterize(
        shapes=shapes,
        out_shape=shape,
        transform=transform,
        fill=0,
        dtype="uint8",
    )

    # 5. Lưu kết quả
    meta.update({"count": 1, "dtype": "uint8", "nodata": 0})
    with rasterio.open(output_mask_path, "w", **meta) as out_dst:
        out_dst.write(mask, 1)
```
