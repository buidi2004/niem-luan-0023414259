import json
import math
import os
import time
from typing import Callable, List, Optional, Tuple, TypeVar

import ee
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine
from shapely.geometry import shape

T = TypeVar("T")

VALID_SCL_CLASSES = [4, 5, 6, 11]  # Vegetation, Non-vegetated, Water, Snow/Ice
TARGET_CRS = "EPSG:32648"
TARGET_SCALE = 10
DEFAULT_S2_BANDS = ["B2", "B3", "B4", "B8", "B11", "NDVI", "MNDWI"]
MAX_AOI_PIXELS = 16_000_000


def retry_with_backoff(fn: Callable[[], T], max_retries: int = 4, base_delay: float = 2.0) -> T:
    """Execute a GEE call with exponential backoff to handle quota/transient errors."""
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as exc:
            if "memory limit" in str(exc).lower() or attempt == max_retries - 1:
                raise
            time.sleep(base_delay * (2**attempt))
    raise RuntimeError("Unreachable retry state")


def init_gee() -> None:
    """Initialize Google Earth Engine using a Service Account JSON key."""
    key_path = os.getenv("GEE_PRIVATE_KEY_PATH", "/app/secrets/gee-key.json")
    if not key_path or not os.path.isfile(key_path):
        raise RuntimeError(
            "Chưa cấu hình Google Earth Engine: đặt file key Service Account tại "
            "secrets/gee-key.json và GEE_SERVICE_ACCOUNT trong .env"
        )

    with open(key_path, "r", encoding="utf-8") as f:
        key_data = json.load(f)

    service_account = os.getenv("GEE_SERVICE_ACCOUNT") or key_data.get("client_email")
    if not service_account:
        raise RuntimeError(
            "Thiếu client_email hoặc GEE_SERVICE_ACCOUNT để xác thực Google Earth Engine."
        )

    project = os.getenv("GEE_PROJECT") or key_data.get("project_id") or None
    credentials = ee.ServiceAccountCredentials(service_account, key_path)
    retry_with_backoff(lambda: ee.Initialize(credentials, project=project))


def mask_s2_clouds_scl(image: ee.Image) -> ee.Image:
    """Keep only valid Sentinel-2 L2A pixels using the SCL band (4, 5, 6, 11)."""
    scl = image.select("SCL")
    mask = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(11))
    return image.updateMask(mask)


def add_spectral_indices(image: ee.Image) -> ee.Image:
    """Compute NDVI, MNDWI, and NDMI bands directly on GEE servers."""
    ndvi = image.normalizedDifference(["B8", "B4"]).rename("NDVI")
    mndwi = image.normalizedDifference(["B3", "B11"]).rename("MNDWI")
    ndmi = image.normalizedDifference(["B8", "B11"]).rename("NDMI")
    return image.addBands([ndvi, mndwi, ndmi])


def get_sentinel2_composite(
    aoi_geojson: str,
    start_date: str,
    end_date: str,
    bands: Optional[List[str]] = None,
    clip: bool = True,
) -> ee.Image:
    """Build a cloud-masked Sentinel-2 L2A median composite (unclipped when full U-Net context is needed)."""
    geometry = ee.Geometry(json.loads(aoi_geojson))
    selected_bands = bands or DEFAULT_S2_BANDS

    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(geometry)
        .filterDate(start_date, end_date)
    )

    count = retry_with_backoff(lambda: s2.size().getInfo())
    if not count:
        raise ValueError(
            f"No Sentinel-2 scenes found between {start_date} and {end_date}. "
            "Please widen the date range."
        )

    # Pre-filter cloudy scenes and cap scene count so multi-year ranges never exceed GEE memory
    if count > 20:
        clean_s2 = s2.filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 50))
        clean_count = retry_with_backoff(lambda: clean_s2.size().getInfo())
        if clean_count > 0:
            s2 = clean_s2
            count = clean_count
    if count > 40:
        s2 = s2.sort("CLOUDY_PIXEL_PERCENTAGE").limit(40)

    raw_needed = sorted(
        set(["B2", "B3", "B4", "B8", "B11", "SCL"])
        | {b for b in selected_bands if b not in ("NDVI", "MNDWI", "NDMI")}
    )
    dataset = s2.select(raw_needed).map(mask_s2_clouds_scl)
    composite = add_spectral_indices(dataset.median()).select(selected_bands)
    return composite.clip(geometry) if clip else composite


def get_sentinel1_composite(
    aoi_geojson: str,
    start_date: str,
    end_date: str,
    orbit_pass: str = "DESCENDING",
) -> ee.Image:
    """Build a speckle-filtered Sentinel-1 GRD (IW, VV/VH) composite for flood season."""
    geometry = ee.Geometry(json.loads(aoi_geojson))

    s1 = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(geometry)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq("orbitProperties_pass", orbit_pass))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .select(["VV", "VH"])
    )

    count = retry_with_backoff(lambda: s1.size().getInfo())
    if not count:
        raise ValueError(
            f"No Sentinel-1 GRD scenes found between {start_date} and {end_date}. "
            "Please widen the date range."
        )
    if count > 40:
        s1 = s1.sort("system:time_start", False).limit(40)

    def _focal_median(image: ee.Image) -> ee.Image:
        return image.focal_median(radius=1.5, kernelType="square", units="pixels").copyProperties(
            image, ["system:time_start"]
        )

    return s1.map(_focal_median).median().clip(geometry)


def aoi_utm_grid(aoi_geojson: str, cell: int = 100) -> Tuple[float, float, int, int, Affine]:
    """Compute a 100m-snapped EPSG:32648 raster grid at 10m resolution for the AOI."""
    geom = shape(json.loads(aoi_geojson))
    minx, miny, maxx, maxy = gpd.GeoSeries([geom], crs=4326).to_crs(TARGET_CRS).total_bounds

    minx_s = math.floor(minx / cell) * cell
    miny_s = math.floor(miny / cell) * cell
    maxx_s = math.ceil(maxx / cell) * cell
    maxy_s = math.ceil(maxy / cell) * cell

    width = int(round((maxx_s - minx_s) / TARGET_SCALE))
    height = int(round((maxy_s - miny_s) / TARGET_SCALE))

    if width <= 0 or height <= 0:
        raise ValueError("Vùng quan tâm (AOI) không hợp lệ.")
    if width * height > MAX_AOI_PIXELS:
        raise ValueError(
            f"Vùng quan tâm (AOI) quá lớn ({width}x{height} pixel ở độ phân giải 10m). "
            "Vui lòng chọn vùng nhỏ hơn."
        )

    transform = rasterio.Affine(TARGET_SCALE, 0, minx_s, 0, -TARGET_SCALE, maxy_s)
    return float(minx_s), float(maxy_s), width, height, transform


def expand_context_grid(
    minx: float,
    maxy: float,
    width: int,
    height: int,
    min_ctx_px: int = 256,
) -> Tuple[int, int, float, float, int, int]:
    """Pad small AOI grids symmetrically to >= 256x256 real context pixels before U-Net inference."""
    target_w = max(width, min_ctx_px)
    target_h = max(height, min_ctx_px)
    pad_left = (target_w - width) // 2
    pad_top = (target_h - height) // 2
    ctx_minx = float(minx - pad_left * TARGET_SCALE)
    ctx_maxy = float(maxy + pad_top * TARGET_SCALE)
    return pad_left, pad_top, ctx_minx, ctx_maxy, target_w, target_h


def rasterize_aoi_mask(
    aoi_geojson: str,
    width: int,
    height: int,
    transform: Affine,
) -> np.ndarray:
    """Rasterize the exact EPSG:4326 AOI polygon onto the EPSG:32648 output grid."""
    geom = shape(json.loads(aoi_geojson))
    utm_geom = gpd.GeoSeries([geom], crs=4326).to_crs(TARGET_CRS).iloc[0]
    mask = rasterize(
        [(utm_geom, 1)],
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=True,
    )
    return mask > 0


def apply_aoi_mask(mask: np.ndarray, inside_aoi: np.ndarray, ignore_value: int = 255) -> np.ndarray:
    """Return a copy of the classification mask with pixels outside the AOI set to ignore (255).

    The in-memory mask/valid arrays used for grid density and area statistics must stay
    untouched (outside = 0 there); only persisted rasters/labels get the 255 ignore value.
    """
    if mask.shape != inside_aoi.shape:
        raise ValueError(f"apply_aoi_mask: mask shape {mask.shape} != AOI shape {inside_aoi.shape}")
    out = np.asarray(mask, dtype=np.uint8).copy()
    out[~np.asarray(inside_aoi, dtype=bool)] = np.uint8(ignore_value)
    return out


def refined_lee_speckle_filter(linear_arr: np.ndarray, window_size: int = 5) -> np.ndarray:
    """Apply local Lee speckle filter on linear-scale Sentinel-1 backscatter before dB conversion."""
    from scipy.ndimage import uniform_filter

    arr = np.maximum(np.asarray(linear_arr, dtype=np.float32), 1e-6)
    mean_local = uniform_filter(arr, size=window_size, mode="nearest")
    sq_mean = uniform_filter(arr ** 2, size=window_size, mode="nearest")
    var_local = np.maximum(0.0, sq_mean - mean_local ** 2)
    noise_var = np.maximum(float(np.median(var_local)), 1e-8)
    weight = var_local / np.maximum(var_local + noise_var, 1e-8)
    filtered = mean_local + weight * (arr - mean_local)
    return np.maximum(filtered, 1e-6).astype(np.float32)


def get_three_season_windows(year: int = 2025) -> dict:
    """Return 3 Tram Chim phenology windows: peak dry (Feb-Apr), transition (Jun-Jul), peak flood (Sep-Nov)."""
    return {
        "dry": (f"{year}-02-01", f"{year}-04-30"),
        "transition": (f"{year}-06-01", f"{year}-07-31"),
        "flood": (f"{year}-09-01", f"{year}-11-30"),
    }


def download_composite_array(
    composite: ee.Image,
    minx: float,
    maxy: float,
    width: int,
    height: int,
    bands: Optional[List[str]] = None,
    tile: int = 512,
    nodata_fill: float = 0.0,
) -> np.ndarray:
    """Download a GEE composite in EPSG:32648 tiles via computePixels into a (C, H, W) float32 array."""
    selected_bands = bands or DEFAULT_S2_BANDS
    img = composite.select(selected_bands).unmask(nodata_fill, sameFootprint=False).toFloat()
    out = np.zeros((len(selected_bands), height, width), dtype=np.float32)

    def _download_tile(x: int, y: int, w: int, h: int) -> np.ndarray:
        request = {
            "expression": img,
            "fileFormat": "NUMPY_NDARRAY",
            "grid": {
                "dimensions": {"width": w, "height": h},
                "affineTransform": {
                    "scaleX": TARGET_SCALE,
                    "shearX": 0,
                    "translateX": minx + x * TARGET_SCALE,
                    "shearY": 0,
                    "scaleY": -TARGET_SCALE,
                    "translateY": maxy - y * TARGET_SCALE,
                },
                "crsCode": TARGET_CRS,
            },
        }
        try:
            arr = retry_with_backoff(lambda req=request: ee.data.computePixels(req))
            tile_data = np.stack([arr[b] for b in selected_bands], axis=0).astype(np.float32)
            return np.where(np.isfinite(tile_data), tile_data, nodata_fill)
        except Exception as exc:
            if "memory limit" not in str(exc).lower() or max(w, h) <= 128:
                raise
            # Split tile to stay under GEE per-request memory limit
            if w >= h:
                w1 = w // 2
                left = _download_tile(x, y, w1, h)
                right = _download_tile(x + w1, y, w - w1, h)
                return np.concatenate([left, right], axis=2)
            h1 = h // 2
            top = _download_tile(x, y, w, h1)
            bot = _download_tile(x, y + h1, w, h - h1)
            return np.concatenate([top, bot], axis=1)

    from concurrent.futures import ThreadPoolExecutor

    tasks = []
    for y in range(0, height, tile):
        h = min(tile, height - y)
        for x in range(0, width, tile):
            w = min(tile, width - x)
            tasks.append((x, y, w, h))

    if len(tasks) <= 1:
        for x, y, w, h in tasks:
            out[:, y : y + h, x : x + w] = _download_tile(x, y, w, h)
    else:
        with ThreadPoolExecutor(max_workers=min(4, len(tasks))) as pool:
            for (x, y, w, h), tile_arr in zip(tasks, pool.map(lambda args: _download_tile(*args), tasks)):
                out[:, y : y + h, x : x + w] = tile_arr

    return out


def check_gee_scene_counts(
    aoi_geojson: str,
    start_date: str,
    end_date: str,
    orbit_pass: str = "DESCENDING",
) -> dict:
    """Fast preflight metadata query for available Sentinel-2 L2A & Sentinel-1 GRD scenes before full inference."""
    geometry = ee.Geometry(json.loads(aoi_geojson))
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(geometry)
        .filterDate(start_date, end_date)
    )
    s1 = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(geometry)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq("orbitProperties_pass", orbit_pass))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )
    s2_count = int(retry_with_backoff(lambda: s2.size().getInfo()) or 0)
    s1_count = int(retry_with_backoff(lambda: s1.size().getInfo()) or 0)
    return {"s2_scenes": s2_count, "s1_scenes": s1_count}
