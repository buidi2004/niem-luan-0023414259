import math
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize, shapes as rasterio_shapes
from rasterio.transform import rowcol as raster_rowcol
from rasterio.warp import transform as warp_transform, transform_bounds as warp_transform_bounds
from rasterio.windows import Window, transform as window_transform
from scipy.ndimage import binary_fill_holes, label as ndimage_label
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box, mapping, shape as shapely_shape
from shapely.validation import explain_validity, make_valid

CLASS_MAPPING: Dict[int, str] = {
    0: "Background / Unclassified",
    1: "Rừng tràm",
    2: "Cỏ ngập nước",
    3: "Mặt nước",
    4: "Đất trống / Đê kênh",
}

VN2000_DONGTHAP_PROJ4 = (
    "+proj=tmerc +lat_0=0 +lon_0=105.5 +k=0.9999 +x_0=500000 +y_0=0 "
    "+ellps=WGS84 +towgs84=-191.90441429,-39.30318279,-111.45032835,"
    "-0.00928836,0.01975479,-0.00427372,0.252906278 +units=m +no_defs"
)

TARGET_CRS = "EPSG:32648"


def standardize_tramchim_boundary(vector_path: str) -> gpd.GeoDataFrame:
    """Load a VN-2000 Dong Thap vector boundary and reproject to EPSG:32648."""
    gdf = gpd.read_file(vector_path)
    if gdf.crs is None:
        gdf = gdf.set_crs(VN2000_DONGTHAP_PROJ4)
    return gdf.to_crs(TARGET_CRS)


def _resolve_vector_crs(gdf: gpd.GeoDataFrame, vector_path: str) -> gpd.GeoDataFrame:
    """Resolve missing CRS safely: RFC 7946 GeoJSON defaults to EPSG:4326, legacy SHP to VN-2000."""
    if gdf.crs is not None:
        return gdf
    ext = Path(vector_path).suffix.lower()
    if ext in {".geojson", ".json"}:
        return gdf.set_crs("EPSG:4326")
    return gdf.set_crs(VN2000_DONGTHAP_PROJ4)


def _parse_class_id(value: Any) -> Optional[int]:
    """Parse integer class label in [0, 4] or return None when missing/invalid."""
    if value is None or pd.isna(value):
        return None
    try:
        if isinstance(value, bool):
            return None
        num = float(value)
        if not num.is_integer():
            return None
        cls_id = int(num)
        return cls_id if 0 <= cls_id <= 4 else None
    except (TypeError, ValueError):
        return None


def _parse_buffer_m(value: Any, default_radius_m: float = 10.0) -> float:
    """Parse optional buffer radius in meters for linear labels, clamped safely to [2.5, 50.0]."""
    if value is None or pd.isna(value):
        return default_radius_m
    try:
        val = float(value)
        if not math.isfinite(val) or val <= 0:
            return default_radius_m
        return max(2.5, min(50.0, val))
    except (TypeError, ValueError):
        return default_radius_m


def _resolve_buffered_geometry(geom: Any, buffer_m: Optional[float] = None, fix_invalid: bool = True) -> Tuple[Any, bool]:
    """Convert LineString/MultiLineString/Point geometries into metric Polygons via Shapely .buffer()."""
    if geom is None or geom.is_empty:
        return geom, False
    is_linear = False
    resolved = geom
    if resolved.geom_type in {"LineString", "MultiLineString"}:
        radius = _parse_buffer_m(buffer_m, default_radius_m=10.0)
        resolved = resolved.buffer(radius)
        is_linear = True
    elif resolved.geom_type == "Point":
        radius = _parse_buffer_m(buffer_m, default_radius_m=15.0)
        resolved = resolved.buffer(radius)
        is_linear = True
    if fix_invalid and resolved is not None and not resolved.is_empty and not resolved.is_valid:
        resolved = make_valid(resolved)
    return resolved, is_linear


def validate_label_vector(
    vector_path: str,
    reference_tiff_path: Optional[str] = None,
    class_col: str = "class_id",
) -> Dict[str, Any]:
    """Validate QGIS label polygons against schema [0..7], geometry validity, and raster extent."""
    gdf = gpd.read_file(vector_path)
    missing_crs = gdf.crs is None
    gdf = _resolve_vector_crs(gdf, vector_path)

    if class_col not in gdf.columns:
        raise ValueError(f"Thiếu cột '{class_col}' trong file nhãn {vector_path}")

    target_crs = TARGET_CRS
    ref_box = None
    if reference_tiff_path:
        with rasterio.open(reference_tiff_path) as ref_src:
            target_crs = str(ref_src.crs or TARGET_CRS)
            ref_box = box(*ref_src.bounds)

    if str(gdf.crs) != target_crs:
        gdf = gdf.to_crs(target_crs)

    invalid_geoms: List[Dict[str, Any]] = []
    invalid_classes: List[Dict[str, Any]] = []
    outside_bounds: List[int] = []
    per_class_polys = {k: 0 for k in range(1, 5)}
    per_class_ha = {k: 0.0 for k in range(1, 5)}
    valid_count = 0

    for idx, row in gdf.iterrows():
        fid = int(row.get("fid", idx)) if "fid" in gdf.columns else int(idx)
        raw_geom = row.geometry
        if raw_geom is None or raw_geom.is_empty:
            invalid_geoms.append({"fid": fid, "reason": "Empty geometry"})
            continue
        buf_val = row.get("buffer_m") if "buffer_m" in gdf.columns else None
        geom, _ = _resolve_buffered_geometry(raw_geom, buf_val, fix_invalid=False)
        if geom is None or geom.is_empty:
            invalid_geoms.append({"fid": fid, "reason": "Empty buffered geometry"})
            continue
        if not geom.is_valid:
            invalid_geoms.append({"fid": fid, "reason": explain_validity(geom)})
            continue

        cls_id = _parse_class_id(row[class_col])
        if cls_id is None:
            invalid_classes.append({"fid": fid, "value": None if pd.isna(row[class_col]) else str(row[class_col])})
            continue

        if ref_box is not None and not geom.intersects(ref_box):
            outside_bounds.append(fid)
            continue

        valid_count += 1
        if 1 <= cls_id <= 4:
            per_class_polys[cls_id] = per_class_polys.get(cls_id, 0) + 1
            per_class_ha[cls_id] = round(per_class_ha.get(cls_id, 0.0) + geom.area / 10000.0, 2)

    low_sample_classes = [
        {"class_id": k, "name": CLASS_MAPPING[k], "polygons": per_class_polys[k], "area_ha": per_class_ha[k]}
        for k in range(1, 5)
        if 0 < per_class_polys[k] < 3 or per_class_ha[k] < 0.5
    ]

    return {
        "vector_path": vector_path,
        "crs": target_crs,
        "missing_crs": missing_crs,
        "total_features": int(len(gdf)),
        "valid_features": valid_count,
        "invalid_geometry_count": len(invalid_geoms),
        "invalid_geometries": invalid_geoms[:10],
        "invalid_class_count": len(invalid_classes),
        "invalid_classes": invalid_classes[:10],
        "outside_bounds_count": len(outside_bounds),
        "outside_bounds_fids": outside_bounds[:10],
        "per_class_polygons": {CLASS_MAPPING[k]: v for k, v in per_class_polys.items()},
        "per_class_ha": {CLASS_MAPPING[k]: v for k, v in per_class_ha.items()},
        "low_sample_warnings": low_sample_classes,
        "ready_to_rasterize": valid_count > 0 and len(invalid_geoms) == 0 and len(invalid_classes) == 0,
    }


def vector_to_mask(
    vector_path: str,
    reference_tiff_path: str,
    output_mask_path: str,
    class_col: str = "class_id",
    strict: bool = True,
    all_touched_small: bool = False,
) -> str:
    """Rasterize QGIS label polygons aligned strictly to a reference GeoTIFF grid."""
    with rasterio.open(reference_tiff_path) as ref_src:
        meta = ref_src.meta.copy()
        transform = ref_src.transform
        out_shape = (ref_src.height, ref_src.width)
        ref_crs = ref_src.crs

    gdf = gpd.read_file(vector_path)
    gdf = _resolve_vector_crs(gdf, vector_path)
    if ref_crs is not None and gdf.crs != ref_crs:
        gdf = gdf.to_crs(ref_crs)

    if class_col not in gdf.columns:
        raise ValueError(f"Column '{class_col}' not found in label file {vector_path}")

    records = []
    bad_rows = []
    has_buf_col = "buffer_m" in gdf.columns
    for idx, row in gdf.iterrows():
        geom_raw = row.geometry
        if geom_raw is None or geom_raw.is_empty:
            continue
        buf_val = row.get("buffer_m") if has_buf_col else None
        geom, is_line = _resolve_buffered_geometry(geom_raw, buf_val)
        if geom is None or geom.is_empty:
            continue
        cls_id = _parse_class_id(row[class_col])
        if cls_id is None:
            bad_rows.append(int(idx))
            continue
        records.append((geom, cls_id, float(geom.area), is_line))

    if strict and bad_rows:
        raise ValueError(
            f"Phát hiện {len(bad_rows)} polygon có '{class_col}' rỗng hoặc ngoài 0..4 (dòng: {bad_rows[:10]}). "
            "Vui lòng sửa trên QGIS trước khi rasterize."
        )
    if not records:
        raise ValueError(f"Không có polygon nhãn hợp lệ (0..4) nào trong {vector_path}")

    # Burn larger base polygons first so small canals, dykes, and ponds overlay cleanly on top.
    ignore_val = 255
    records.sort(key=lambda item: item[2], reverse=True)
    if all_touched_small:
        base_shapes = [(geom, cls_id) for geom, cls_id, area, is_line in records if area >= 400.0 and cls_id != 7 and not is_line]
        small_shapes = [(geom, cls_id) for geom, cls_id, area, is_line in records if area < 400.0 or cls_id == 7 or is_line]
        mask = (
            rasterize(shapes=base_shapes, out_shape=out_shape, transform=transform, fill=ignore_val, dtype="uint8")
            if base_shapes
            else np.full(out_shape, ignore_val, dtype=np.uint8)
        )
        if small_shapes:
            mask = rasterize(
                shapes=small_shapes,
                out=mask,
                transform=transform,
                dtype="uint8",
                all_touched=True,
            )
    else:
        shapes = ((geom, cls_id) for geom, cls_id, _, _ in records)
        mask = rasterize(
            shapes=shapes,
            out_shape=out_shape,
            transform=transform,
            fill=ignore_val,
            dtype="uint8",
        )

    out_path = Path(output_mask_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta.update(
        {
            "driver": "GTiff",
            "count": 1,
            "dtype": "uint8",
            "nodata": ignore_val,
            "compress": "deflate",
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
        }
    )
    with rasterio.open(out_path, "w", **meta) as out_dst:
        out_dst.write(mask, 1)

    return str(out_path)


def diagnose_label_spectral_consistency(
    vector_path: str,
    reference_tiff_path: str,
    class_col: str = "class_id",
) -> Dict[str, Any]:
    """Check each drawn polygon against actual Sentinel-2 pixels (NDVI/MNDWI) to catch Esri date drift or tiny specks."""
    with rasterio.open(reference_tiff_path) as ref_src:
        bands = ref_src.read()
        transform = ref_src.transform
        out_shape = (ref_src.height, ref_src.width)
        ref_crs = ref_src.crs

    if bands.shape[0] < 7:
        return {"warnings": [], "polygon_diagnostics": []}

    ndvi = bands[5]
    mndwi = bands[6]
    gdf = gpd.read_file(vector_path)
    gdf = _resolve_vector_crs(gdf, vector_path)
    if ref_crs is not None and gdf.crs != ref_crs:
        gdf = gdf.to_crs(ref_crs)

    warnings_list: List[str] = []
    diagnostics: List[Dict[str, Any]] = []
    has_buf_col = "buffer_m" in gdf.columns
    for idx, row in gdf.iterrows():
        raw_geom = row.geometry
        cls_id = _parse_class_id(row.get(class_col))
        if raw_geom is None or raw_geom.is_empty or cls_id is None or cls_id == 0:
            continue
        geom, is_line = _resolve_buffered_geometry(raw_geom, row.get("buffer_m") if has_buf_col else None)
        if geom is None or geom.is_empty:
            continue

        pm = rasterize(
            [(geom, 1)],
            out_shape=out_shape,
            transform=transform,
            fill=0,
            dtype="uint8",
            all_touched=True,
        ) > 0
        px = int(pm.sum())
        if px == 0:
            continue

        mean_ndvi = float(np.nanmean(ndvi[pm]))
        std_ndvi = float(np.nanstd(ndvi[pm])) if px >= 2 else 0.0
        mean_mndwi = float(np.nanmean(mndwi[pm]))
        area_m2 = float(geom.area)
        poly_warn = []
        if (not is_line and area_m2 < 400.0) or px < 3:
            poly_warn.append(
                f"quá nhỏ / dễ bị Điểm ảnh lai ({area_m2:.0f} m² ≈ {px} px 10m): nên bỏ qua thành lớp 0, chỉ khoanh mảng lõi >= 400 m² hoặc dùng Vẽ Đường cho kênh/đê"
            )
        if px >= 4 and std_ndvi > 0.17:
            poly_warn.append(
                f"pha tạp nhiều màu (std NDVI={std_ndvi:.2f}): dễ dính ranh giới 2 lớp — hãy khoanh gọn vào vùng lõi đồng màu"
            )
        if cls_id in {3, 4} and mean_ndvi >= 0.42:
            poly_warn.append(
                f"lệch ảnh nền: gán '{CLASS_MAPPING[cls_id]}' nhưng Sentinel-2 kỳ 2025 đang có cây/cỏ xanh (NDVI={mean_ndvi:.2f})"
            )
        if cls_id in {1, 2} and mean_ndvi < 0.18:
            poly_warn.append(
                f"lệch phổ: gán '{CLASS_MAPPING[cls_id]}' nhưng Sentinel-2 kỳ 2025 có NDVI thấp ({mean_ndvi:.2f})"
            )
        if poly_warn:
            label_tag = "Đường đệm" if is_line else "Đa giác"
            warnings_list.append(f"{label_tag} #{idx + 1}: " + "; ".join(poly_warn) + ".")

        diagnostics.append(
            {
                "index": idx + 1,
                "class_id": cls_id,
                "class_name": CLASS_MAPPING[cls_id],
                "area_m2": round(area_m2, 1),
                "pixels_10m": px,
                "mean_ndvi": round(mean_ndvi, 3),
                "mean_mndwi": round(mean_mndwi, 3),
                "warnings": poly_warn,
            }
        )

    return {"warnings": warnings_list, "polygon_diagnostics": diagnostics}


def get_tramchim_waterways(aoi_polygon) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Fetch OSM waterways and dykes/roads for an EPSG:4326 polygon via osmnx >= 2.0."""
    try:
        import osmnx as ox
    except ImportError as exc:
        raise RuntimeError(
            "osmnx is required to fetch OSM canal/dyke features. Install osmnx>=2.0.0."
        ) from exc

    waterways = ox.features_from_polygon(
        aoi_polygon,
        tags={"waterway": True, "natural": "water"},
    )
    dykes = ox.features_from_polygon(
        aoi_polygon,
        tags={"highway": True},
    )
    return waterways, dykes


def _round_coords_nested(coords: Any, precision: int = 6) -> Any:
    if isinstance(coords, (list, tuple)):
        if coords and isinstance(coords[0], (int, float)):
            return [round(float(coords[0]), precision), round(float(coords[1]), precision)]
        return [_round_coords_nested(c, precision) for c in coords]
    return coords


def _clean_exterior_polygon(geom: Any, min_area_m2: float, simplify_m: float = 3.5) -> Optional[Polygon]:
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = make_valid(geom)
    if geom.geom_type == "MultiPolygon":
        polys = [p for p in geom.geoms if p.area >= min_area_m2]
        if not polys:
            return None
        geom = max(polys, key=lambda p: p.area)
    if geom.geom_type != "Polygon" or geom.area < min_area_m2:
        return None
    simplified = geom.simplify(simplify_m, preserve_topology=True)
    if simplified.geom_type == "MultiPolygon":
        simplified = max(simplified.geoms, key=lambda p: p.area)
    if simplified.geom_type != "Polygon":
        return None
    shell = Polygon(simplified.exterior)
    if not shell.is_valid:
        shell = make_valid(shell)
        if shell.geom_type == "MultiPolygon":
            shell = max(shell.geoms, key=lambda p: p.area)
        if shell.geom_type != "Polygon":
            return None
    if shell.area < min_area_m2 or len(shell.exterior.coords) < 4:
        return None
    return shell


def _crop_bounds_grid(
    src,
    bounds_wgs84: List[float],
    max_dim: Optional[int] = None,
    crop_dim: Optional[int] = None,
) -> Tuple[Any, int, int, int, int, int, int]:
    """Intersect EPSG:4326 [west, south, east, north] with raster grid, optionally center-cropping large windows."""
    if len(bounds_wgs84) != 4:
        raise ValueError("bounds phải gồm đủ 4 giá trị [west, south, east, north].")
    src_crs = src.crs or rasterio.crs.CRS.from_string(TARGET_CRS)
    minx, miny, maxx, maxy = warp_transform_bounds("EPSG:4326", src_crs, *bounds_wgs84)
    ix0 = max(float(src.bounds.left), float(minx))
    iy0 = max(float(src.bounds.bottom), float(miny))
    ix1 = min(float(src.bounds.right), float(maxx))
    iy1 = min(float(src.bounds.top), float(maxy))
    if ix1 <= ix0 or iy1 <= iy0:
        raise ValueError("Khung vùng chọn nằm ngoài phạm vi ảnh VQG Tràm Chim (tramchim_2025_dry.tif).")

    r_top, c_left = raster_rowcol(src.transform, ix0, iy1, op=math.floor)
    r_bot, c_right = raster_rowcol(src.transform, ix1, iy0, op=math.ceil)
    r0 = max(0, min(src.height - 1, int(r_top)))
    r1 = max(r0 + 1, min(src.height, int(r_bot)))
    c0 = max(0, min(src.width - 1, int(c_left)))
    c1 = max(c0 + 1, min(src.width, int(c_right)))
    vh, vw = r1 - r0, c1 - c0
    if max_dim and crop_dim and (vh > max_dim or vw > max_dim):
        mid_r = (r0 + r1) // 2
        mid_c = (c0 + c1) // 2
        ch = min(vh, crop_dim)
        cw = min(vw, crop_dim)
        r0 = max(0, mid_r - ch // 2)
        r1 = min(src.height, r0 + ch)
        c0 = max(0, mid_c - cw // 2)
        c1 = min(src.width, c0 + cw)
        vh, vw = r1 - r0, c1 - c0
    return src_crs, r0, r1, c0, c1, vh, vw


def _guess_cluster_class_id(b3: float, b4: float, b8: float, ndvi: float, mndwi: float) -> int:
    """Provide sensible initial 4-class guess (1..4) for an unsupervised K-Means color cluster."""
    if mndwi > -0.05 or ndvi < 0.16:
        return 3  # Mặt nước
    if ndvi >= 0.44 and mndwi < -0.20 and b3 <= 680.0 and b4 <= 720.0 and 1100.0 <= b8 <= 2850.0:
        return 1  # Rừng tràm
    if ndvi >= 0.22:
        return 2  # Cỏ ngập nước (Cỏ ống, Lúa ma, Cỏ năng, Sen/Súng)
    return 4  # Đất trống / Đê kênh


def _vectorize_mask_balanced(
    mask_arr: np.ndarray,
    sub_transform: Any,
    src_crs: Any,
    min_area: float,
    max_features: int,
    simplify_m: float,
    source_tag: str,
    prefix: str,
    group_to_class: Optional[Dict[int, int]] = None,
    max_area_m2: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Vectorize label/cluster array via rasterio.features.shapes, filter >= min_area, and return GeoJSON features."""
    from shapely.geometry import shape as shapely_shape

    per_group: Dict[int, List[Tuple[Polygon, float]]] = {}
    oversized: Dict[int, List[Tuple[Polygon, float]]] = {}
    for geom_dict, val in rasterio_shapes(mask_arr, mask=(mask_arr > 0), transform=sub_transform):
        gid = int(val)
        if gid <= 0:
            continue
        poly = _clean_exterior_polygon(shapely_shape(geom_dict), min_area_m2=min_area, simplify_m=simplify_m)
        if poly is None:
            continue
        area_m2 = float(poly.area)
        if max_area_m2 is not None and area_m2 > max_area_m2:
            oversized.setdefault(gid, []).append((poly, area_m2))
            continue
        per_group.setdefault(gid, []).append((poly, area_m2))

    # Fall back to oversized blobs only when fewer than 2 compact polygons exist (e.g. tiny synthetic test scenes)
    if sum(len(items) for items in per_group.values()) < 2 and oversized:
        for gid, items in oversized.items():
            per_group.setdefault(gid, []).extend(items)

    for items in per_group.values():
        items.sort(key=lambda item: item[1], reverse=True)

    for gid in per_group:
        per_group[gid].sort(key=lambda item: item[1], reverse=True)

    selected: List[Tuple[int, int, Polygon, float]] = []
    keys = sorted(per_group.keys())
    depth = 0
    while len(selected) < max_features and keys:
        progressed = False
        for gid in keys:
            items = per_group[gid]
            if depth < len(items):
                poly, area_m2 = items[depth]
                cls_id = int(group_to_class.get(gid, 1)) if group_to_class is not None else gid
                if 1 <= cls_id <= 7:
                    selected.append((cls_id, gid, poly, area_m2))
                    progressed = True
                    if len(selected) >= max_features:
                        break
        if not progressed:
            break
        depth += 1

    if not selected:
        return [], {}

    utm_gdf = gpd.GeoDataFrame(
        {
            "class_id": [c for c, _, _, _ in selected],
            "cluster_id": [g for _, g, _, _ in selected],
            "area_m2": [round(a, 1) for _, _, _, a in selected],
        },
        geometry=[p for _, _, p, _ in selected],
        crs=src_crs,
    )
    wgs_gdf = utm_gdf.to_crs("EPSG:4326")

    features: List[Dict[str, Any]] = []
    class_counts: Dict[str, int] = {}
    batch_tag = uuid.uuid4().hex[:6]
    for idx, row in wgs_gdf.iterrows():
        cls_id = int(row["class_id"])
        cls_name = CLASS_MAPPING.get(cls_id, str(cls_id))
        class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
        geom_json = mapping(row.geometry)
        geom_json["coordinates"] = _round_coords_nested(geom_json["coordinates"], 6)
        props: Dict[str, Any] = {
            "class_id": cls_id,
            "area_m2": float(row["area_m2"]),
            "source": source_tag,
        }
        if source_tag == "kmeans_cluster":
            props["cluster_id"] = int(row["cluster_id"])
        features.append(
            {
                "id": f"{prefix}-{batch_tag}-{idx + 1}",
                "type": "Feature",
                "properties": props,
                "geometry": geom_json,
            }
        )
    return features, class_counts


def prelabel_region_from_raster(
    reference_tiff_path: str,
    bounds_wgs84: List[float],
    model: Optional[Any] = None,
    weights_path: Optional[str] = None,
    min_area_m2: float = 400.0,
    target_classes: Optional[List[int]] = None,
    max_features: int = 45,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Run U-Net over a requested WGS84 viewport and vectorize regions >= min_area_m2 with rasterio.features.shapes."""
    from worker.inference import classify, fast_majority_filter, load_model

    min_area = max(300.0, float(min_area_m2))
    target_set = {int(c) for c in (target_classes or []) if 1 <= int(c) <= 7}

    with rasterio.open(reference_tiff_path) as src:
        # Keep zoomed-out prelabel sweeps fast and focused on the center 160x160 pixels (~1.6 x 1.6 km)
        src_crs, r0, r1, c0, c1, vh, vw = _crop_bounds_grid(src, bounds_wgs84, max_dim=260, crop_dim=160)

        # Ensure >= 256x256 context for U-Net sliding window so border regions have full receptive field.
        pad_h = max(64, (256 - vh + 1) // 2 if vh < 256 else 64)
        pad_w = max(64, (256 - vw + 1) // 2 if vw < 256 else 64)
        ctx_r0 = max(0, r0 - pad_h)
        ctx_c0 = max(0, c0 - pad_w)
        ctx_r1 = min(src.height, r1 + pad_h)
        ctx_c1 = min(src.width, c1 + pad_w)
        if ctx_r1 - ctx_r0 < 256 and src.height >= 256:
            ctx_r0 = max(0, min(ctx_r0, src.height - 256))
            ctx_r1 = min(src.height, ctx_r0 + 256)
        if ctx_c1 - ctx_c0 < 256 and src.width >= 256:
            ctx_c0 = max(0, min(ctx_c0, src.width - 256))
            ctx_c1 = min(src.width, ctx_c0 + 256)

        ctx_win = Window(ctx_c0, ctx_r0, ctx_c1 - ctx_c0, ctx_r1 - ctx_r0)
        ctx_data = src.read(window=ctx_win).astype(np.float32)

        active_model = model if model is not None else (load_model(weights_path, device=device) if weights_path else None)
        pred_ctx, valid_ctx, method = classify(ctx_data, active_model, device=device)
        pred_ctx = fast_majority_filter(pred_ctx, size=3)
        pred_ctx[~valid_ctx] = 0

        top_off = r0 - ctx_r0
        left_off = c0 - ctx_c0
        sub_mask = pred_ctx[top_off : top_off + vh, left_off : left_off + vw].astype(np.uint8)
        sub_transform = window_transform(Window(c0, r0, vw, vh), src.transform)

    if target_set:
        keep_arr = np.isin(sub_mask, list(target_set))
        sub_mask = np.where(keep_arr, sub_mask, 0).astype(np.uint8)

    features, class_counts = _vectorize_mask_balanced(
        sub_mask,
        sub_transform,
        src_crs,
        min_area=min_area,
        max_features=max_features,
        simplify_m=3.5,
        source_tag="ai_prelabel",
        prefix="ai",
        max_area_m2=120_000.0,
    )
    return {
        "features": features,
        "count": len(features),
        "model": method,
        "class_counts": class_counts,
    }


def auto_cluster_region_from_raster(
    reference_tiff_path: str,
    bounds_wgs84: List[float],
    n_clusters: int = 5,
    min_area_m2: float = 400.0,
    max_features: int = 80,
) -> Dict[str, Any]:
    """Unsupervised K-Means clustering on Sentinel-2 [B8, B4, B3] inside bounds -> GeoJSON FeatureCollection."""
    from sklearn.cluster import KMeans
    from worker.inference import fast_majority_filter

    min_area = max(300.0, float(min_area_m2))
    requested_k = max(2, min(8, int(n_clusters)))

    with rasterio.open(reference_tiff_path) as src:
        src_crs, r0, r1, c0, c1, vh, vw = _crop_bounds_grid(src, bounds_wgs84, max_dim=320, crop_dim=240)
        win = Window(c0, r0, vw, vh)
        bands = src.read(window=win).astype(np.float32)
        sub_transform = window_transform(win, src.transform)

    if bands.shape[0] < 4:
        raise ValueError("Ảnh Sentinel-2 thiếu kênh B3, B4, B8 để phân cụm K-Means.")

    b3, b4, b8 = bands[1], bands[2], bands[3]
    valid = np.isfinite(b8) & np.isfinite(b4) & np.isfinite(b3) & ((b8 + b4 + b3) > 0)
    if int(valid.sum()) < max(4, requested_k):
        raise ValueError("Khung vừa vẽ có quá ít pixel hợp lệ để phân cụm màu K-Means.")

    b11 = bands[4] if bands.shape[0] >= 5 else b8
    ndvi = (b8 - b4) / (b8 + b4 + 1e-6)
    mndwi = (b3 - b11) / (b3 + b11 + 1e-6)

    feats_2d = np.stack([b8[valid], b4[valid], b3[valid]], axis=1)
    k = min(requested_k, len(np.unique(feats_2d, axis=0)))
    k = max(1, k)
    kmeans = KMeans(n_clusters=k, n_init="auto", random_state=42)
    labels_1d = kmeans.fit_predict(feats_2d) + 1  # 1..k

    cluster_map = np.zeros((vh, vw), dtype=np.uint8)
    cluster_map[valid] = labels_1d.astype(np.uint8)
    if vh >= 10 and vw >= 10:
        cluster_map = fast_majority_filter(cluster_map, size=3).astype(np.uint8)
        cluster_map[~valid] = 0

    group_to_class: Dict[int, int] = {}
    for cid in range(1, k + 1):
        m = cluster_map == cid
        if not np.any(m):
            continue
        group_to_class[cid] = _guess_cluster_class_id(
            b3=float(np.nanmean(b3[m])),
            b4=float(np.nanmean(b4[m])),
            b8=float(np.nanmean(b8[m])),
            ndvi=float(np.nanmean(ndvi[m])),
            mndwi=float(np.nanmean(mndwi[m])),
        )

    features, class_counts = _vectorize_mask_balanced(
        cluster_map,
        sub_transform,
        src_crs,
        min_area=min_area,
        max_features=max_features,
        simplify_m=2.5,
        source_tag="kmeans_cluster",
        prefix="km",
        group_to_class=group_to_class,
        max_area_m2=500_000.0,
    )
    return {
        "type": "FeatureCollection",
        "features": features,
        "count": len(features),
        "clusters": k,
        "class_counts": class_counts,
    }


def _score_spectral_classes(
    mean_b3: float,
    mean_b4: float,
    mean_b8: float,
    mean_b11: float,
    mean_ndvi: float,
    mean_mndwi: float,
    mean_ndmi: float,
    std_b8: float,
    is_line: bool = False,
) -> Tuple[Dict[int, float], Dict[int, str]]:
    """Compute calibrated spectral likelihood scores (sum=1) and Vietnamese explanations for classes 1..7."""
    def _gauss(val: float, center: float, sigma: float) -> float:
        return math.exp(-0.5 * ((val - center) / max(sigma, 1e-6)) ** 2)

    rel_tex = std_b8 / max(mean_b8, 1.0)
    raw: Dict[int, float] = {}
    reasons: Dict[int, str] = {}

    # 1: Rừng tràm (đỏ sẫm/nâu đỏ đậm: B3/B4 thấp, NIR vừa 1200..2800, tán ẩm NDMI >= -0.05, tán nhám)
    s1 = (
        0.55
        + 2.2 * _gauss(mean_ndvi, 0.56, 0.16)
        + 1.6 * _gauss(mean_b8, 1950.0, 580.0)
        + 1.3 * _gauss(mean_b3, 560.0, 140.0)
        + 1.1 * _gauss(mean_b4, 480.0, 160.0)
        + (0.6 if mean_ndmi >= -0.02 else -0.4)
        + (0.5 if rel_tex >= 0.06 else 0.0)
        - (2.0 if mean_ndvi < 0.30 or mean_mndwi > -0.08 else 0.0)
    )
    raw[1] = max(0.05, s1)
    reasons[1] = f"NDVI={mean_ndvi:.2f}, NIR B8={mean_b8:.0f}, B3={mean_b3:.0f} (tán sẫm, nhám)"

    # 2: Cỏ ngập nước (gom Cỏ ống, Lúa ma, Cỏ năng, Sen/Súng: đỏ tươi/hồng mượt, NDVI >= 0.24)
    s2 = (
        0.55
        + 2.2 * _gauss(mean_ndvi, 0.52, 0.20)
        + 1.6 * _gauss(mean_b8, 2500.0, 900.0)
        + 1.0 * _gauss(mean_b3, 720.0, 200.0)
        + (0.45 if rel_tex < 0.09 else -0.10)
        - (2.0 if mean_ndvi < 0.20 or mean_mndwi > 0.02 else 0.0)
    )
    raw[2] = max(0.05, s2)
    reasons[2] = f"NDVI={mean_ndvi:.2f}, NIR B8={mean_b8:.0f} (thảm cỏ ngập nước / thủy sinh)"

    # 3: Mặt nước (xanh đen/thẫm: MNDWI > -0.05, NDVI rất thấp, B8 thấp)
    s3 = (
        0.45
        + 2.6 * _gauss(mean_mndwi, 0.25, 0.24)
        + 2.0 * _gauss(mean_ndvi, -0.08, 0.18)
        + 1.2 * _gauss(mean_b8, 450.0, 380.0)
        + (0.9 if is_line and mean_mndwi > -0.18 else 0.0)
        - (2.0 if mean_ndvi >= 0.36 and mean_mndwi < -0.15 else 0.0)
    )
    raw[3] = max(0.05, s3)
    reasons[3] = f"MNDWI={mean_mndwi:.2f}, NDVI={mean_ndvi:.2f}, B8={mean_b8:.0f} (mặt nước)"

    # 4: Đất trống / Đê kênh (NDVI thấp < 0.24, khô MNDWI < -0.05, phản xạ B4 sáng/tuyến đê)
    s4 = (
        0.45
        + 2.2 * _gauss(mean_ndvi, 0.14, 0.12)
        + 1.5 * _gauss(mean_mndwi, -0.22, 0.15)
        + 1.1 * _gauss(mean_b4, 980.0, 380.0)
        + (1.0 if is_line and mean_mndwi <= -0.12 else 0.0)
        - (1.8 if mean_ndvi >= 0.36 or mean_mndwi >= -0.02 else 0.0)
    )
    raw[4] = max(0.05, s4)
    reasons[4] = (
        f"Dạng tuyến / phản xạ sáng B4={mean_b4:.0f}, NDVI={mean_ndvi:.2f} (đất trống / đê kênh)"
        if is_line or mean_b4 >= 1000.0
        else f"NDVI={mean_ndvi:.2f} thấp, khô MNDWI={mean_mndwi:.2f} (đất trống / đê kênh)"
    )

    exps = {k: math.exp(v * 1.45) for k, v in raw.items()}
    total = sum(exps.values()) or 1.0
    probs = {k: exps[k] / total for k in raw}
    return probs, reasons


def inspect_label_geometry(
    reference_tiff_path: str,
    geometry_geojson: Dict[str, Any],
    buffer_m: Optional[float] = None,
    selected_class_id: Optional[int] = None,
    model: Optional[Any] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Inspect Sentinel-2 spectral signature + optional U-Net votes inside a drawn Polygon/LineString/Point."""
    from worker.inference import classify_with_probs

    raw_geom = shapely_shape(geometry_geojson)
    if raw_geom is None or raw_geom.is_empty:
        raise ValueError("Hình học gửi kiểm tra bị rỗng.")

    with rasterio.open(reference_tiff_path) as src:
        src_crs = src.crs or rasterio.crs.CRS.from_string(TARGET_CRS)
        utm_geom = gpd.GeoSeries([raw_geom], crs="EPSG:4326").to_crs(src_crs).iloc[0]
        resolved_geom, is_line = _resolve_buffered_geometry(utm_geom, buffer_m=buffer_m)
        if resolved_geom is None or resolved_geom.is_empty:
            raise ValueError("Không thể tạo vùng đệm kiểm tra cho hình vừa vẽ.")

        minx, miny, maxx, maxy = resolved_geom.bounds
        ix0 = max(float(src.bounds.left), float(minx))
        iy0 = max(float(src.bounds.bottom), float(miny))
        ix1 = min(float(src.bounds.right), float(maxx))
        iy1 = min(float(src.bounds.top), float(maxy))
        if ix1 <= ix0 or iy1 <= iy0:
            raise ValueError("Vùng vừa vẽ nằm ngoài phạm vi ảnh Sentinel-2 VQG Tràm Chim.")

        r0, c0 = raster_rowcol(src.transform, ix0, iy1, op=math.floor)
        r1, c1 = raster_rowcol(src.transform, ix1, iy0, op=math.ceil)
        r0 = max(0, min(src.height - 1, int(r0)))
        r1 = max(r0 + 1, min(src.height, int(r1)))
        c0 = max(0, min(src.width - 1, int(c0)))
        c1 = max(c0 + 1, min(src.width, int(c1)))
        vh, vw = r1 - r0, c1 - c0

        # Ensure >=256x256 padded context only when a U-Net model is loaded for spatial voting.
        if model is not None:
            pad_h = max(32, (256 - vh + 1) // 2 if vh < 256 else 32)
            pad_w = max(32, (256 - vw + 1) // 2 if vw < 256 else 32)
            ctx_r0 = max(0, r0 - pad_h)
            ctx_c0 = max(0, c0 - pad_w)
            ctx_r1 = min(src.height, r1 + pad_h)
            ctx_c1 = min(src.width, c1 + pad_w)
            if ctx_r1 - ctx_r0 < 256 and src.height >= 256:
                ctx_r0 = max(0, min(ctx_r0, src.height - 256))
                ctx_r1 = min(src.height, ctx_r0 + 256)
            if ctx_c1 - ctx_c0 < 256 and src.width >= 256:
                ctx_c0 = max(0, min(ctx_c0, src.width - 256))
                ctx_c1 = min(src.width, ctx_c0 + 256)
        else:
            ctx_r0, ctx_c0, ctx_r1, ctx_c1 = r0, c0, r1, c1

        ctx_win = Window(ctx_c0, ctx_r0, ctx_c1 - ctx_c0, ctx_r1 - ctx_r0)
        ctx_data = src.read(window=ctx_win).astype(np.float32)
        ctx_transform = window_transform(ctx_win, src.transform)

    inside_mask = (
        rasterize(
            [(resolved_geom, 1)],
            out_shape=(ctx_data.shape[1], ctx_data.shape[2]),
            transform=ctx_transform,
            fill=0,
            dtype="uint8",
            all_touched=True,
        )
        > 0
    )
    if ctx_data.shape[0] < 5:
        raise ValueError("Ảnh tham chiếu thiếu kênh phổ B2..B11 để nhận diện.")

    valid_ctx = np.isfinite(ctx_data[:5]).all(axis=0) & (ctx_data[:5].sum(axis=0) > 0)
    sel_px_mask = inside_mask & valid_ctx
    px_count = int(sel_px_mask.sum())
    if px_count == 0:
        raise ValueError("Không có pixel Sentinel-2 hợp lệ bên trong vùng vừa vẽ.")

    b3 = ctx_data[1][sel_px_mask]
    b4 = ctx_data[2][sel_px_mask]
    b8 = ctx_data[3][sel_px_mask]
    b11 = ctx_data[4][sel_px_mask]
    ndvi = (b8 - b4) / (b8 + b4 + 1e-6)
    mndwi = (b3 - b11) / (b3 + b11 + 1e-6)
    ndmi = (b8 - b11) / (b8 + b11 + 1e-6)

    mean_ndvi = float(np.nanmean(ndvi))
    std_ndvi = float(np.nanstd(ndvi)) if px_count >= 2 else 0.0
    mean_mndwi = float(np.nanmean(mndwi))
    mean_ndmi = float(np.nanmean(ndmi))
    mean_b3 = float(np.nanmean(b3))
    mean_b4 = float(np.nanmean(b4))
    mean_b8 = float(np.nanmean(b8))
    std_b8 = float(np.nanstd(b8)) if px_count >= 2 else 0.0
    mean_b11 = float(np.nanmean(b11))

    spectral_probs, reasons = _score_spectral_classes(
        mean_b3=mean_b3,
        mean_b4=mean_b4,
        mean_b8=mean_b8,
        mean_b11=mean_b11,
        mean_ndvi=mean_ndvi,
        mean_mndwi=mean_mndwi,
        mean_ndmi=mean_ndmi,
        std_b8=std_b8,
        is_line=is_line,
    )

    unet_probs_map: Optional[Dict[int, float]] = None
    model_used = "spectral_rules"
    if model is not None:
        _, probs_chw, _, model_used = classify_with_probs(ctx_data, model, device=device)
        if probs_chw is not None:
            if probs_chw.shape[0] == 5:
                raw_u = {c: float(np.nanmean(probs_chw[c][sel_px_mask])) for c in range(1, 5)}
            elif probs_chw.shape[0] >= 8:
                raw_u = {
                    1: float(np.nanmean(probs_chw[1][sel_px_mask])),
                    2: float(np.nanmean((probs_chw[2] + probs_chw[3] + probs_chw[4])[sel_px_mask])),
                    3: float(np.nanmean(probs_chw[5][sel_px_mask])),
                    4: float(np.nanmean((probs_chw[6] + probs_chw[7])[sel_px_mask])),
                }
            else:
                raw_u = {}
            u_sum = sum(raw_u.values())
            if u_sum > 1e-6:
                unet_probs_map = {c: raw_u[c] / u_sum for c in range(1, 5)}

    combined: Dict[int, float] = {}
    for c in range(1, 5):
        if unet_probs_map is not None:
            combined[c] = 0.55 * spectral_probs[c] + 0.45 * unet_probs_map[c]
        else:
            combined[c] = spectral_probs[c]
    comb_sum = sum(combined.values()) or 1.0
    combined = {c: combined[c] / comb_sum for c in range(1, 5)}

    ranked = sorted(combined.items(), key=lambda kv: kv[1], reverse=True)
    suggestions = [
        {
            "class_id": cid,
            "class_name": CLASS_MAPPING[cid],
            "confidence": round(prob * 100.0, 1),
            "spectral_pct": round(spectral_probs[cid] * 100.0, 1),
            "unet_pct": round(unet_probs_map[cid] * 100.0, 1) if unet_probs_map is not None else None,
            "reason": reasons[cid],
        }
        for cid, prob in ranked[:3]
    ]

    area_m2 = round(float(resolved_geom.area), 1)
    top1 = suggestions[0]
    top2 = suggestions[1] if len(suggestions) > 1 else None
    is_small = (not is_line and area_m2 < 400.0) or px_count < 4
    is_noisy = px_count >= 4 and std_ndvi > 0.17
    is_mixed_pixel = bool(is_small or is_noisy)

    if is_small:
        mixed_msg = (
            f"Cảnh báo Điểm ảnh lai: vùng chỉ {area_m2:.0f} m² ({px_count} pixel 10m < 400 m²). "
            "Theo chiến thuật Mixed Pixel, hãy bỏ qua mảng quá nhỏ (để lớp 0) hoặc dùng 'Đường' nếu là kênh/đê."
        )
    elif is_noisy:
        mixed_msg = (
            f"Vùng khoanh chứa nhiều màu pha tạp (std NDVI={std_ndvi:.2f}). "
            "Nên thu gọn đa giác vào phần lõi đồng nhất nhất."
        )
    else:
        mixed_msg = None

    verdict = "uncertain"
    if selected_class_id is not None and 1 <= int(selected_class_id) <= 7:
        sel_id = int(selected_class_id)
        sel_conf = combined.get(sel_id, 0.0) * 100.0
        if sel_id == top1["class_id"] and (not top2 or (top1["confidence"] - top2["confidence"]) >= 12.0):
            verdict = "match"
        elif sel_id != top1["class_id"] and (top1["confidence"] - sel_conf) >= 18.0:
            verdict = "mismatch"
        else:
            verdict = "uncertain"
    elif top1["confidence"] >= 48.0 and (not top2 or (top1["confidence"] - top2["confidence"]) >= 12.0):
        verdict = "match"

    summary_vi = f"Giống nhất [{top1['class_id']}: {top1['class_name']}] ({top1['confidence']}%) — {top1['reason']}"
    if verdict == "uncertain" and top2:
        summary_vi += f" | Cũng gần giống [{top2['class_id']}: {top2['class_name']}] ({top2['confidence']}%)"

    return {
        "area_m2": area_m2,
        "pixels_10m": px_count,
        "is_line": is_line,
        "is_mixed_pixel": is_mixed_pixel,
        "mixed_pixel_message": mixed_msg,
        "verdict": verdict,
        "suggested_class_id": int(top1["class_id"]),
        "suggestions": suggestions,
        "summary_vi": summary_vi,
        "model": model_used,
        "stats": {
            "mean_ndvi": round(mean_ndvi, 3),
            "std_ndvi": round(std_ndvi, 3),
            "mean_mndwi": round(mean_mndwi, 3),
            "mean_ndmi": round(mean_ndmi, 3),
            "mean_b3": round(mean_b3, 1),
            "mean_b4": round(mean_b4, 1),
            "mean_b8": round(mean_b8, 1),
            "mean_b11": round(mean_b11, 1),
            "std_b8": round(std_b8, 1),
        },
    }


def magic_wand_region_grow(
    reference_tiff_path: str,
    lng: float,
    lat: float,
    class_id: int = 1,
    tolerance: int = 16,
    min_area_m2: float = 300.0,
    window_px: int = 128,
) -> Dict[str, Any]:
    """Segment a connected spectrally uniform patch around (lng, lat) using cv2.floodFill + rasterio.features.shapes."""
    from shapely.geometry import shape as shapely_shape

    cls_id = int(class_id)
    if not (1 <= cls_id <= 7):
        raise ValueError("class_id phải trong khoảng [1..7].")
    min_area = max(300.0, float(min_area_m2))
    tol = max(4, min(48, int(tolerance)))

    with rasterio.open(reference_tiff_path) as src:
        src_crs = src.crs or rasterio.crs.CRS.from_string(TARGET_CRS)
        xs, ys = warp_transform("EPSG:4326", src_crs, [float(lng)], [float(lat)])
        x_utm, y_utm = float(xs[0]), float(ys[0])
        r0, c0 = raster_rowcol(src.transform, x_utm, y_utm)
        if not (0 <= r0 < src.height and 0 <= c0 < src.width):
            raise ValueError("Điểm click nằm ngoài phạm vi ảnh Sentinel-2 Tràm Chim.")

        half = max(32, int(window_px) // 2)
        wr0 = max(0, r0 - half)
        wr1 = min(src.height, r0 + half)
        wc0 = max(0, c0 - half)
        wc1 = min(src.width, c0 + half)
        win = Window(wc0, wr0, wc1 - wc0, wr1 - wr0)
        bands = src.read(window=win).astype(np.float32)
        win_tr = window_transform(win, src.transform)

    if bands.shape[0] < 5:
        raise ValueError("Ảnh Sentinel-2 thiếu kênh phổ để chạy Đũa thần.")

    sr, sc = r0 - wr0, c0 - wc0
    b3, b4, b8, b11 = bands[1], bands[2], bands[3], bands[4]
    valid = np.isfinite(bands[:5]).all(axis=0) & (bands[:5].sum(axis=0) > 0)
    if not valid[sr, sc]:
        raise ValueError("Điểm vừa click rơi vào vùng NoData ngoài ranh ảnh.")

    ndvi = (b8 - b4) / (b8 + b4 + 1e-6)
    mndwi = (b3 - b11) / (b3 + b11 + 1e-6)

    # Normalize [NIR B8, SWIR1 B11, NDVI] to uint8 for fixed-range OpenCV region growing.
    b8_u8 = np.clip(b8 / 4500.0, 0.0, 1.0) * 255.0
    b11_u8 = np.clip(b11 / 4000.0, 0.0, 1.0) * 255.0
    ndvi_u8 = np.clip((ndvi + 0.3) / 1.2, 0.0, 1.0) * 255.0
    feat_u8 = np.stack([b8_u8, b11_u8, ndvi_u8], axis=-1).astype(np.uint8)

    seed_mndwi = float(mndwi[sr, sc])
    h, w = b8.shape

    def _run_fill(cur_tol: int) -> np.ndarray:
        ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        cv2.floodFill(
            feat_u8.copy(),
            ff_mask,
            (int(sc), int(sr)),
            (255, 255, 255),
            loDiff=(cur_tol, cur_tol, cur_tol),
            upDiff=(cur_tol, cur_tol, cur_tol),
            flags=8 | (1 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE,
        )
        grown = (ff_mask[1:-1, 1:-1] > 0) & valid
        mndwi_band = np.abs(mndwi - seed_mndwi) <= (0.16 + cur_tol * 0.008)
        grown &= mndwi_band
        grown[sr, sc] = True
        lbl_arr, _ = ndimage_label(grown, structure=np.ones((3, 3), dtype=np.uint8))
        seed_lbl = int(lbl_arr[sr, sc])
        comp = lbl_arr == seed_lbl if seed_lbl > 0 else grown
        return binary_fill_holes(comp).astype(np.uint8)

    comp_mask = _run_fill(tol)
    px_count = int(comp_mask.sum())
    if px_count * 100.0 < min_area:
        comp_relaxed = _run_fill(min(48, tol + 8))
        if int(comp_relaxed.sum()) > px_count:
            comp_mask = comp_relaxed
            px_count = int(comp_mask.sum())

    if px_count * 100.0 < min_area:
        raise ValueError(
            f"Vùng đồng nhất quanh điểm click chỉ đạt {px_count * 100} m² (< {int(min_area)} m²). "
            "Hãy tăng độ nhạy Đũa thần hoặc dùng Kéo thả."
        )

    seed_pt = Point(x_utm, y_utm)
    candidates: List[Polygon] = []
    for geom_dict, val in rasterio_shapes(comp_mask, mask=(comp_mask == 1), transform=win_tr):
        if int(val) != 1:
            continue
        poly = _clean_exterior_polygon(shapely_shape(geom_dict), min_area_m2=min_area, simplify_m=2.5)
        if poly is not None:
            candidates.append(poly)

    if not candidates:
        raise ValueError("Không thể trích xuất đa giác Đũa thần hợp lệ >= 300 m².")

    containing = [p for p in candidates if p.covers(seed_pt)]
    best_poly = max(containing or candidates, key=lambda p: p.area)
    area_m2 = round(float(best_poly.area), 1)
    mean_ndvi = round(float(np.nanmean(ndvi[comp_mask == 1])), 3)

    wgs_poly = gpd.GeoSeries([best_poly], crs=src_crs).to_crs("EPSG:4326").iloc[0]
    geom_json = mapping(wgs_poly)
    geom_json["coordinates"] = _round_coords_nested(geom_json["coordinates"], 6)

    return {
        "feature": {
            "id": f"wand-{uuid.uuid4().hex[:8]}",
            "type": "Feature",
            "properties": {
                "class_id": cls_id,
                "area_m2": area_m2,
                "mean_ndvi": mean_ndvi,
                "source": "magic_wand",
            },
            "geometry": geom_json,
        },
        "area_m2": area_m2,
        "pixels_10m": px_count,
        "mean_ndvi": mean_ndvi,
    }


def _repair_polygon_geometry(geom: Any) -> Tuple[Any, bool]:
    """Repair self-intersecting polygons via Shapely buffer(0) / make_valid cleanly."""
    if geom is None or geom.is_empty or geom.is_valid:
        return geom, False
    repaired = geom.buffer(0) if geom.geom_type in {"Polygon", "MultiPolygon"} else make_valid(geom)
    if repaired is None or repaired.is_empty or not repaired.is_valid:
        repaired = make_valid(geom)
    if repaired is not None and repaired.geom_type == "GeometryCollection":
        polys = [g for g in repaired.geoms if g.geom_type in {"Polygon", "MultiPolygon"} and not g.is_empty]
        lines = [g for g in repaired.geoms if g.geom_type in {"LineString", "MultiLineString"} and not g.is_empty]
        if geom.geom_type in {"Polygon", "MultiPolygon"} and polys:
            from shapely.ops import unary_union

            repaired = unary_union(polys)
        elif lines:
            from shapely.ops import unary_union

            repaired = unary_union(lines)
    return repaired, True


def repair_and_filter_label_vector(
    vector_path: str,
    reference_tiff_path: Optional[str] = None,
    class_col: str = "class_id",
    min_poly_area_m2: float = 400.0,
) -> Dict[str, Any]:
    """Auto-repair self-intersecting label polygons cleanly and prune tiny <400 m² non-class-7 polygons."""
    import json as _json

    gdf = gpd.read_file(vector_path)
    gdf = _resolve_vector_crs(gdf, vector_path)
    if class_col not in gdf.columns or len(gdf) == 0:
        return {"repaired_geometries": 0, "dropped_small_polygons": 0}

    metric_crs = TARGET_CRS
    if reference_tiff_path:
        with rasterio.open(reference_tiff_path) as ref_src:
            metric_crs = str(ref_src.crs or TARGET_CRS)

    original_crs = gdf.crs or "EPSG:4326"
    utm_gdf = gdf.to_crs(metric_crs) if str(original_crs) != metric_crs else gdf.copy()

    repaired_count = 0
    dropped_small = 0
    kept_rows = []
    for idx, row in utm_gdf.iterrows():
        raw_geom = row.geometry
        if raw_geom is None or raw_geom.is_empty:
            continue
        cls_id = _parse_class_id(row.get(class_col))
        geom, was_repaired = _repair_polygon_geometry(raw_geom)
        if was_repaired:
            repaired_count += 1
        if geom is None or geom.is_empty:
            continue
        is_linear = geom.geom_type in {"LineString", "MultiLineString", "Point"}
        if not is_linear and cls_id != 4 and float(geom.area) < float(min_poly_area_m2):
            dropped_small += 1
            continue
        new_row = row.copy()
        new_row.geometry = geom
        kept_rows.append(new_row)

    if not kept_rows:
        if dropped_small > 0:
            raise ValueError(
                f"Đã lọc bỏ toàn bộ {dropped_small} đa giác nhỏ hơn {int(min_poly_area_m2)} m² (Điểm ảnh lai, không thuộc lớp 4)."
            )
        return {"repaired_geometries": repaired_count, "dropped_small_polygons": dropped_small}

    cleaned_utm = gpd.GeoDataFrame(kept_rows, crs=metric_crs)
    cleaned_out = cleaned_utm.to_crs("EPSG:4326")
    ext = Path(vector_path).suffix.lower()
    if ext in {".geojson", ".json"}:
        features = []
        for _, row in cleaned_out.iterrows():
            props = {k: v for k, v in row.items() if k != "geometry" and v is not None and not (isinstance(v, float) and math.isnan(v))}
            features.append({"type": "Feature", "properties": props, "geometry": mapping(row.geometry)})
        Path(vector_path).write_text(_json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        cleaned_out.to_file(vector_path)
    return {"repaired_geometries": repaired_count, "dropped_small_polygons": dropped_small}


def compute_train_dataset_stats(
    images_dir: str,
    masks_dir: str,
    out_cache_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute per-class (1..7) pixel counts & imbalance warnings across all training patches before training."""
    import json as _json
    from training.dataset import collect_paired_tiffs
    from training.train_unet import analyze_mask_class_balance

    imgs, msks = collect_paired_tiffs(images_dir, masks_dir)
    if not msks:
        empty = {
            "patches": 0,
            "web_patches": 0,
            "class_pixels": {f"{cid}:{CLASS_MAPPING[cid]}": 0 for cid in range(1, 5)},
            "class_pixels_by_id": {str(cid): 0 for cid in range(1, 5)},
            "class_shares": {str(cid): 0.0 for cid in range(1, 5)},
            "total_labeled_pixels": 0,
            "rare_classes": list(range(1, 5)),
            "imbalanced": True,
            "warnings": ["Chưa có cặp ảnh/mask 256×256 nào trong thư mục huấn luyện."],
            "auto_balancing": "Class Weights + Focal+Tversky + Oversampling lớp hiếm",
        }
        if out_cache_path:
            p = Path(out_cache_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(_json.dumps(empty, ensure_ascii=False, indent=2), encoding="utf-8")
        return empty

    masks_arr = []
    web_patches = 0
    for mp in msks:
        if Path(mp).name.startswith("web_"):
            web_patches += 1
        with rasterio.open(mp) as src:
            masks_arr.append(src.read(1).astype(np.int64))

    bal = analyze_mask_class_balance(masks_arr, num_classes=5)
    result = {
        "patches": len(imgs),
        "web_patches": web_patches,
        "class_pixels": bal["class_pixels"],
        "class_pixels_by_id": {str(k): int(v) for k, v in bal["class_pixels_by_id"].items()},
        "class_shares": bal["class_shares"],
        "total_labeled_pixels": int(bal["total_labeled_pixels"]),
        "rare_classes": [int(c) for c in bal["rare_classes"]],
        "imbalanced": bool(bal["imbalanced"]),
        "warnings": bal["warnings"],
        "auto_balancing": "Class Weights + Focal+Tversky + Oversampling lớp hiếm",
    }
    if out_cache_path:
        p = Path(out_cache_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def export_active_learning_overlays(
    reference_tiff_path: str,
    bounds_wgs84: List[float],
    out_pred_png: str,
    out_uncertainty_png: str,
    model: Optional[Any] = None,
    weights_path: Optional[str] = None,
    device: str = "cpu",
    top_hotspots: int = 5,
) -> Dict[str, Any]:
    """Generate viewport 10m AI classification overlay + Active Learning uncertainty heatmap & hotspots."""
    from worker.inference import (
        CLASS_PALETTE_4_RGBA,
        CLASS_PALETTE_RGBA,
        classify_with_probs,
        fast_majority_filter,
        load_model,
        save_rgba_overlay_png,
    )

    with rasterio.open(reference_tiff_path) as src:
        src_crs, r0, r1, c0, c1, vh, vw = _crop_bounds_grid(src, bounds_wgs84, max_dim=420, crop_dim=320)
        pad_h = max(48, (256 - vh + 1) // 2 if vh < 256 else 48)
        pad_w = max(48, (256 - vw + 1) // 2 if vw < 256 else 48)
        ctx_r0 = max(0, r0 - pad_h)
        ctx_c0 = max(0, c0 - pad_w)
        ctx_r1 = min(src.height, r1 + pad_h)
        ctx_c1 = min(src.width, c1 + pad_w)
        if ctx_r1 - ctx_r0 < 256 and src.height >= 256:
            ctx_r0 = max(0, min(ctx_r0, src.height - 256))
            ctx_r1 = min(src.height, ctx_r0 + 256)
        if ctx_c1 - ctx_c0 < 256 and src.width >= 256:
            ctx_c0 = max(0, min(ctx_c0, src.width - 256))
            ctx_c1 = min(src.width, ctx_c0 + 256)

        ctx_win = Window(ctx_c0, ctx_r0, ctx_c1 - ctx_c0, ctx_r1 - ctx_r0)
        ctx_data = src.read(window=ctx_win).astype(np.float32)
        active_model = model if model is not None else (load_model(weights_path, device=device) if weights_path else None)
        pred_ctx, probs_ctx, valid_ctx, method = classify_with_probs(ctx_data, active_model, device=device)
        pred_ctx = fast_majority_filter(pred_ctx, size=3)
        pred_ctx[~valid_ctx] = 0

        top_off = r0 - ctx_r0
        left_off = c0 - ctx_c0
        sub_mask = pred_ctx[top_off : top_off + vh, left_off : left_off + vw].astype(np.uint8)
        sub_valid = valid_ctx[top_off : top_off + vh, left_off : left_off + vw]
        sub_transform = window_transform(Window(c0, r0, vw, vh), src.transform)

        if probs_ctx is not None:
            sub_probs = probs_ctx[1:8, top_off : top_off + vh, left_off : left_off + vw]
            sorted_idx = np.argsort(sub_probs, axis=0)
            top1_idx = sorted_idx[-1] + 1
            top2_idx = sorted_idx[-2] + 1
            p1 = np.take_along_axis(sub_probs, sorted_idx[-1:], axis=0)[0]
            p2 = np.take_along_axis(sub_probs, sorted_idx[-2:-1], axis=0)[0]
            margin = np.clip(p1 - p2, 0.0, 1.0)
            uncertainty = np.where(sub_valid, np.clip(1.0 - margin * 1.6, 0.0, 1.0), 0.0)
            mean_conf = float(np.nanmean(p1[sub_valid])) * 100.0 if np.any(sub_valid) else 0.0
        else:
            ndvi_sub = ctx_data[5, top_off : top_off + vh, left_off : left_off + vw] if ctx_data.shape[0] > 5 else np.zeros((vh, vw), dtype=np.float32)
            gy, gx = np.gradient(np.nan_to_num(ndvi_sub, nan=0.0))
            grad = np.hypot(gx, gy)
            uncertainty = np.where(sub_valid, np.clip(grad / 0.28, 0.0, 1.0), 0.0)
            top1_idx = sub_mask
            top2_idx = np.zeros_like(sub_mask)
            mean_conf = 55.0

    Path(out_pred_png).parent.mkdir(parents=True, exist_ok=True)
    Path(out_uncertainty_png).parent.mkdir(parents=True, exist_ok=True)

    active_palette = CLASS_PALETTE_4_RGBA if int(sub_mask.max()) <= 4 else CLASS_PALETTE_RGBA
    pred_rgba = active_palette[np.clip(sub_mask, 0, len(active_palette) - 1)]
    bounds_out = save_rgba_overlay_png(pred_rgba, sub_transform, out_pred_png)

    unc_rgba = np.zeros((vh, vw, 4), dtype=np.uint8)
    hot = sub_valid & (uncertainty >= 0.35)
    unc_norm = np.clip((uncertainty - 0.35) / 0.65, 0.0, 1.0)
    unc_rgba[hot, 0] = 255
    unc_rgba[hot, 1] = np.clip((1.0 - unc_norm[hot]) * 185.0, 15, 210).astype(np.uint8)
    unc_rgba[hot, 2] = np.clip(unc_norm[hot] * 170.0, 0, 180).astype(np.uint8)
    unc_rgba[hot, 3] = np.clip(115 + unc_norm[hot] * 125.0, 115, 240).astype(np.uint8)
    save_rgba_overlay_png(unc_rgba, sub_transform, out_uncertainty_png)

    from labeling.active_points import suggest_margin_points
    from scipy.ndimage import uniform_filter

    margin_map = (
        margin.astype(np.float32)
        if "margin" in locals()
        else np.clip(1.0 - uncertainty.astype(np.float32), 0.0, 1.0)
    )
    core_pts = suggest_margin_points(
        margin_map,
        sub_valid,
        sub_transform,
        pixel_size_m=10.0,
        min_core_px=4,
        min_spacing_m=175.0,
        uncertainty_floor=0.35,
        max_points=max(1, int(top_hotspots)),
        top1_map=top1_idx,
        top2_map=top2_idx,
    )
    hotspots: List[Dict[str, Any]] = []
    for pt in core_pts:
        ry = int(round(pt["row"]))
        rx = int(round(pt["col"]))
        ry = max(0, min(vh - 1, ry))
        rx = max(0, min(vw - 1, rx))
        x_utm, y_utm = rasterio.transform.xy(sub_transform, ry, rx)
        lon_arr, lat_arr = warp_transform(src_crs, "EPSG:4326", [float(x_utm)], [float(y_utm)])
        hotspots.append(
            {
                "lng": round(float(lon_arr[0]), 6),
                "lat": round(float(lat_arr[0]), 6),
                "uncertainty_pct": round(float(pt["uncertainty"]) * 100.0, 1),
                "top1_id": int(top1_idx[ry, rx]),
                "top2_id": int(top2_idx[ry, rx]),
                "cluster_filtered": True,
            }
        )

    if not hotspots:
        smooth_unc = uniform_filter(uncertainty.astype(np.float32), size=5, mode="nearest")
        smooth_unc[~sub_valid] = 0.0
        flat_order = np.argsort(smooth_unc.ravel())[::-1]
        picked_px: List[Tuple[int, int]] = []
        min_sep_px = 18
        for flat_idx in flat_order[:400]:
            score = float(smooth_unc.ravel()[flat_idx])
            if score < 0.30:
                break
            ry, rx = divmod(int(flat_idx), vw)
            if any(math.hypot(ry - py, rx - px) < min_sep_px for py, px in picked_px):
                continue
            picked_px.append((ry, rx))
            x_utm, y_utm = rasterio.transform.xy(sub_transform, ry, rx)
            lon_arr, lat_arr = warp_transform(src_crs, "EPSG:4326", [float(x_utm)], [float(y_utm)])
            hotspots.append(
                {
                    "lng": round(float(lon_arr[0]), 6),
                    "lat": round(float(lat_arr[0]), 6),
                    "uncertainty_pct": round(score * 100.0, 1),
                    "top1_id": int(top1_idx[ry, rx]),
                    "top2_id": int(top2_idx[ry, rx]),
                    "cluster_filtered": False,
                }
            )
            if len(hotspots) >= max(1, int(top_hotspots)):
                break

    low_conf_share = float((hot.sum() / max(1, int(sub_valid.sum()))) * 100.0)
    return {
        "bounds": bounds_out,
        "model": method,
        "mean_confidence_pct": round(mean_conf, 1),
        "low_conf_share_pct": round(low_conf_share, 1),
        "hotspots": hotspots,
    }


def compute_pair_transition_hotspots(
    base_tiff_path: str,
    target_tiff_path: str,
    max_hotspots: int = 8,
) -> Dict[str, Any]:
    """Compute exact 10m pixel transitions and top Forest Loss / Fire hotspots across two classification GeoTIFFs."""
    with rasterio.open(base_tiff_path) as bsrc, rasterio.open(target_tiff_path) as tsrc:
        ix0 = max(float(bsrc.bounds.left), float(tsrc.bounds.left))
        iy0 = max(float(bsrc.bounds.bottom), float(tsrc.bounds.bottom))
        ix1 = min(float(bsrc.bounds.right), float(tsrc.bounds.right))
        iy1 = min(float(bsrc.bounds.top), float(tsrc.bounds.top))
        if ix1 <= ix0 or iy1 <= iy0:
            return {"transitions_ha": [], "loss_hotspots": []}

        br0, bc0 = raster_rowcol(bsrc.transform, ix0, iy1, op=round)
        br1, bc1 = raster_rowcol(bsrc.transform, ix1, iy0, op=round)
        tr0, tc0 = raster_rowcol(tsrc.transform, ix0, iy1, op=round)
        tr1, tc1 = raster_rowcol(tsrc.transform, ix1, iy0, op=round)
        h = min(max(0, br1 - br0), max(0, tr1 - tr0), bsrc.height - max(0, br0), tsrc.height - max(0, tr0))
        w = min(max(0, bc1 - bc0), max(0, tc1 - tc0), bsrc.width - max(0, bc0), tsrc.width - max(0, tc0))
        if h <= 0 or w <= 0:
            return {"transitions_ha": [], "loss_hotspots": []}

        b_win = Window(max(0, bc0), max(0, br0), w, h)
        t_win = Window(max(0, tc0), max(0, tr0), w, h)
        b_arr = bsrc.read(1, window=b_win)
        t_arr = tsrc.read(1, window=t_win)
        sub_tr = window_transform(t_win, tsrc.transform)
        crs_val = tsrc.crs or rasterio.crs.CRS.from_string(TARGET_CRS)

    valid = (b_arr >= 1) & (b_arr <= 7) & (t_arr >= 1) & (t_arr <= 7)
    max_cls = max(int(b_arr[valid].max()) if np.any(valid) else 4, int(t_arr[valid].max()) if np.any(valid) else 4)
    if max_cls <= 4:
        interesting_pairs = [
            (1, 4, "Rừng tràm → Đất trống / Đê kênh (Cảnh báo mất/cháy)"),
            (1, 3, "Rừng tràm → Mặt nước (Ngập sâu / Sạt)"),
            (1, 2, "Rừng tràm → Cỏ ngập nước (Suy giảm tán)"),
            (2, 1, "Cỏ ngập nước → Rừng tràm (Tái sinh / Phục hồi)"),
            (4, 1, "Đất trống → Rừng tràm (Trồng mới / Phục hồi)"),
            (3, 4, "Mặt nước → Đất trống (Khô hạn mùa khô)"),
        ]
        loss_targets = [3, 4]
    else:
        interesting_pairs = [
            (1, 6, "Rừng tràm → Đất trống/cháy (Cảnh báo mất/cháy)"),
            (1, 5, "Rừng tràm → Mặt nước (Ngập sâu / Sạt)"),
            (1, 2, "Rừng tràm → Cỏ / Lúa ma (Suy giảm tán)"),
            (2, 1, "Cỏ → Rừng tràm (Tái sinh / Phục hồi)"),
            (6, 1, "Đất trống → Rừng tràm (Trồng mới / Phục hồi)"),
            (5, 6, "Mặt nước → Đất khô (Khô hạn mùa khô)"),
        ]
        loss_targets = [5, 6]
    transitions = []
    for f_id, t_id, label_vi in interesting_pairs:
        px = int((valid & (b_arr == f_id) & (t_arr == t_id)).sum())
        if px > 0:
            transitions.append(
                {
                    "from_id": f_id,
                    "to_id": t_id,
                    "label": label_vi,
                    "ha": round(px * 100.0 / 10_000.0, 2),
                }
            )
    transitions.sort(key=lambda x: x["ha"], reverse=True)

    loss_mask = (valid & (b_arr == 1) & np.isin(t_arr, loss_targets)).astype(np.uint8)
    lbl_arr, n_comp = ndimage_label(loss_mask, structure=np.ones((3, 3), dtype=np.uint8))
    hotspots = []
    for cid in range(1, n_comp + 1):
        ys, xs = np.where(lbl_arr == cid)
        px = len(ys)
        if px < 20:
            continue
        cy, cx = float(ys.mean()), float(xs.mean())
        x_utm, y_utm = rasterio.transform.xy(sub_tr, cy, cx)
        lon_arr, lat_arr = warp_transform(crs_val, "EPSG:4326", [float(x_utm)], [float(y_utm)])
        to_vals, to_cnts = np.unique(t_arr[ys, xs], return_counts=True)
        dom_to = int(to_vals[int(np.argmax(to_cnts))])
        hotspots.append(
            {
                "lng": round(float(lon_arr[0]), 6),
                "lat": round(float(lat_arr[0]), 6),
                "area_ha": round(px * 100.0 / 10_000.0, 2),
                "kind": "Cháy/Đất trống" if dom_to in (4, 6) else "Ngập/Mặt nước",
            }
        )
    hotspots.sort(key=lambda x: x["area_ha"], reverse=True)
    return {
        "transitions_ha": transitions[:8],
        "loss_hotspots": hotspots[:max_hotspots],
    }
