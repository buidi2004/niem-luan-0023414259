# HƯỚNG DẪN XÂY DỰNG WEBGIS FRONTEND (CHO AI AGENT)

**Dự án:** NLCNPM23CS-28  
**Công nghệ:** React, Vite, `react-map-gl` (MapLibre GL JS).

## 1. YÊU CẦU RENDER LỚP MẬT ĐỘ (DENSITY LAYER)

* **Dữ liệu đầu vào:** API trả về file GeoJSON chứa hàng nghìn ô lưới. Mỗi feature có thuộc tính `density_class` (`Thưa`, `Trung bình`, `Dày`).
* **Tuyệt đối KHÔNG:** Dùng thư viện Leaflet cũ để vẽ hàng vạn Polygon vì trình duyệt sẽ bị crash.
* **Bắt buộc dùng:** Mapbox/MapLibre Vector Style hoặc tính năng `Source` + `Layer` của `react-map-gl` chạy bằng WebGL.

## 2. CODE SNIPPET CHUẨN VẼ CHOROPLETH MAP

Agent phải dùng `Layer` với kiểu `fill` và tô màu theo `density_class`:

```jsx
const layerStyle = {
  id: "density-layer",
  type: "fill",
  paint: {
    "fill-color": [
      "match",
      ["get", "density_class"],
      "Thưa", "#fef0d9",
      "Trung bình", "#fdcc8a",
      "Dày", "#fc8d59",
      "#ccc", // fallback
    ],
    "fill-opacity": 0.7,
  },
};

<Source id="density-data" type="geojson" data={geojsonData}>
  <Layer {...layerStyle} />
</Source>
```
