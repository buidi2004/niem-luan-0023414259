import json
import os
import time
from typing import Callable, List, Optional, TypeVar

import ee

T = TypeVar("T")

VALID_SCL_CLASSES = [4, 5, 6, 11]  # Vegetation, Non-vegetated, Water, Snow/Ice
TARGET_CRS = "EPSG:32648"
TARGET_SCALE = 10
DEFAULT_S2_BANDS = ["B2", "B3", "B4", "B8", "B11", "NDVI", "MNDWI"]


def retry_with_backoff(fn: Callable[[], T], max_retries: int = 4, base_delay: float = 2.0) -> T:
    """Execute a GEE call with exponential backoff to handle quota/transient errors."""
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception:
            if attempt == max_retries - 1:
                raise
            time.sleep(base_delay * (2**attempt))
    raise RuntimeError("Unreachable retry state")


def init_gee() -> None:
    """Initialize Google Earth Engine using a Service Account."""
    service_account = os.getenv("GEE_SERVICE_ACCOUNT")
    key_path = os.getenv("GEE_PRIVATE_KEY_PATH")
    if service_account and key_path and os.path.exists(key_path):
        credentials = ee.ServiceAccountCredentials(service_account, key_path)
        ee.Initialize(credentials)
    else:
        ee.Initialize()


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
) -> ee.Image:
    """Build a cloud-masked Sentinel-2 L2A median composite clipped to the AOI."""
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

    dataset = s2.map(mask_s2_clouds_scl).map(add_spectral_indices)
    composite = dataset.median().select(selected_bands)
    return composite.clip(geometry)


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

    def _focal_median(image: ee.Image) -> ee.Image:
        return image.focal_median(radius=1.5, kernelType="square", units="pixels").copyProperties(
            image, ["system:time_start"]
        )

    return s1.map(_focal_median).median().clip(geometry)
