"""Auto-AOI fetcher and validator for Tram Chim National Park (7,000 - 7,700 ha in EPSG:32648)."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Tuple

import geopandas as gpd
from shapely.geometry import Polygon, mapping, shape

DEFAULT_AOI_PATH = "data/tram_chim_aoi.geojson"
FRONTEND_AOI_PATH = "frontend/src/data/tram_chim_aoi.json"
MIN_AREA_HA = 7000.0
MAX_AREA_HA = 7700.0


def _is_axis_aligned_bbox(geom) -> bool:
    """Return True if geometry is a plain 4-corner axis-aligned rectangle."""
    if not isinstance(geom, Polygon):
        return False
    coords = list(geom.exterior.coords)
    if len(coords) != 5:
        return False
    minx, miny, maxx, maxy = geom.bounds
    return all((abs(x - minx) < 1e-6 or abs(x - maxx) < 1e-6) and (abs(y - miny) < 1e-6 or abs(y - maxy) < 1e-6) for x, y in coords)


def validate_aoi_polygon(geojson_obj: Dict[str, Any], min_ha: float = MIN_AREA_HA, max_ha: float = MAX_AREA_HA) -> Tuple[Dict[str, Any], float]:
    """Validate that AOI is a real non-bbox Polygon/MultiPolygon with area in [7000, 7700] ha on EPSG:32648."""
    if geojson_obj.get("type") == "FeatureCollection":
        features = geojson_obj.get("features") or []
        if not features:
            raise ValueError("AOI FeatureCollection has no features.")
        geom = shape(features[0]["geometry"])
    elif geojson_obj.get("type") == "Feature":
        geom = shape(geojson_obj["geometry"])
    else:
        geom = shape(geojson_obj)

    if geom.is_empty or geom.geom_type not in {"Polygon", "MultiPolygon"}:
        raise ValueError(f"AOI must be Polygon or MultiPolygon, got {geom.geom_type}.")
    if _is_axis_aligned_bbox(geom):
        raise ValueError("AOI is an axis-aligned bounding box rectangle; real Tram Chim Polygon required.")

    area_m2 = float(gpd.GeoSeries([geom], crs="EPSG:4326").to_crs("EPSG:32648").area.iloc[0])
    area_ha = area_m2 / 10000.0
    if not (min_ha <= area_ha <= max_ha):
        raise ValueError(f"AOI area {area_ha:.2f} ha is outside required [{min_ha}, {max_ha}] ha range.")

    fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "Tram Chim National Park", "area_ha": round(area_ha, 2), "crs": "EPSG:4326"},
                "geometry": mapping(geom),
            }
        ],
    }
    return fc, round(area_ha, 2)


def _fetch_from_wdpa() -> Dict[str, Any]:
    import ee

    ee.Initialize()
    wdpa = ee.FeatureCollection("WCMC/WDPA/current/polygons").filter(ee.Filter.stringContains("NAME", "Tram Chim"))
    info = wdpa.getInfo()
    if not info or not info.get("features"):
        raise RuntimeError("No Tram Chim polygon found in WCMC/WDPA/current/polygons")
    return info


def _fetch_from_overpass() -> Dict[str, Any]:
    query = '[out:json][timeout:25];(relation["name"~"Tràm Chim|Tram Chim",i];way["name"~"Tràm Chim|Tram Chim",i];);out geom;'
    url = "https://overpass-api.de/api/interpreter?data=" + urllib.parse.quote(query)
    with urllib.request.urlopen(url, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    for el in data.get("elements", []):
        if el.get("type") == "way" and el.get("geometry"):
            coords = [[pt["lon"], pt["lat"]] for pt in el["geometry"]]
            if coords[0] != coords[-1]:
                coords.append(coords[0])
            return {"type": "Feature", "properties": {"name": "Tram Chim"}, "geometry": {"type": "Polygon", "coordinates": [coords]}}
    raise RuntimeError("No Tram Chim polygon found in Overpass OSM")


def fetch_and_validate_aoi(
    out_path: str = DEFAULT_AOI_PATH,
    sync_frontend_path: str = FRONTEND_AOI_PATH,
    min_ha: float = MIN_AREA_HA,
    max_ha: float = MAX_AREA_HA,
) -> Dict[str, Any]:
    """Fetch (WDPA -> OSM -> existing) Tram Chim Polygon, validate [7000, 7700] ha, and sync to web."""
    out_p = Path(out_path)
    raw_obj: Dict[str, Any] | None = None
    source = "existing"

    for name, fn in (("wdpa", _fetch_from_wdpa), ("overpass_osm", _fetch_from_overpass)):
        try:
            raw_obj = fn()
            source = name
            break
        except Exception:
            continue

    if raw_obj is None:
        if not out_p.is_file():
            raise FileNotFoundError(f"Could not fetch AOI from WDPA/OSM and {out_path} does not exist.")
        raw_obj = json.loads(out_p.read_text(encoding="utf-8"))

    fc, area_ha = validate_aoi_polygon(raw_obj, min_ha=min_ha, max_ha=max_ha)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(fc, ensure_ascii=False, indent=2), encoding="utf-8")

    if sync_frontend_path:
        fe_p = Path(sync_frontend_path)
        fe_p.parent.mkdir(parents=True, exist_ok=True)
        fe_p.write_text(json.dumps(fc, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"aoi_path": str(out_p), "source": source, "area_ha": area_ha}
