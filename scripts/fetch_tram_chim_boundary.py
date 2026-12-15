"""Tải ranh giới Polygon thật của VQG Tràm Chim từ OpenStreetMap (Overpass).

Relation OSM 7146562 "Vườn quốc gia Tràm Chim" (WDPA 303026): gồm các way
outer (và inner nếu có, ví dụ lõi dân cư bị khoét). Script lắp MultiPolygon
từ các way, đo diện tích trong EPSG:32648, và chỉ ghi file khi diện tích
nằm trong khoảng hợp lệ 7.000-7.700 ha (trừ khi truyền --force).

Đầu ra (cùng một nội dung, ghi đồng thời để frontend bundle được khi backend
không có sẵn):
  - data/tram_chim_aoi.geojson                 (nguồn sự thật cho GEE/worker/backend)
  - frontend/src/data/tram_chim_aoi.json       (bản bundle cho WebGIS; đuôi .json để Vite import)

Chạy trong môi trường ai_worker (đã có shapely/pyproj qua geopandas):
  python scripts/fetch_tram_chim_boundary.py [--force]
"""

import argparse
import json
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from pyproj import Transformer
from shapely.geometry import Polygon, mapping
from shapely.ops import unary_union

RELATION_ID = 7146562
ENDPOINTS = [
    "https://overpass.openstreetmap.fr/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
]
AREA_MIN_HA = 7000.0
AREA_MAX_HA = 7700.0

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_CANONICAL = REPO_ROOT / "data" / "tram_chim_aoi.geojson"
OUT_FRONTEND = REPO_ROOT / "frontend" / "src" / "data" / "tram_chim_aoi.json"


def fetch_relation(endpoint: str) -> dict:
    query = f"[out:json][timeout:60];(relation({RELATION_ID});way(r););out geom;"
    data = urllib.parse.urlencode({"data": query}).encode()
    req = urllib.request.Request(
        endpoint,
        data=data,
        headers={"User-Agent": "tramchim-webgis/fetch_tram_chim_boundary"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        return json.loads(resp.read().decode("utf-8"))


def assemble_boundary(payload: dict):
    relation = next((e for e in payload["elements"] if e["type"] == "relation"), None)
    if relation is None:
        raise ValueError("Overpass không trả về relation VQG Tràm Chim.")
    role_by_way = {m["ref"]: m.get("role", "outer") for m in relation.get("members", [])}
    outer_polys, inner_polys = [], []
    for el in payload["elements"]:
        if el["type"] != "way" or not el.get("geometry"):
            continue
        ring = [(p["lon"], p["lat"]) for p in el["geometry"]]
        if len(ring) < 4:
            continue
        poly = Polygon(ring)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            continue
        (inner_polys if role_by_way.get(el["id"]) == "inner" else outer_polys).append(poly)
    if not outer_polys:
        raise ValueError("Không lắp được polygon outer nào từ các way của relation.")
    geom = unary_union(outer_polys)
    if inner_polys:
        geom = geom.difference(unary_union(inner_polys))
    if not geom.is_valid:
        geom = geom.buffer(0)
    return geom, relation.get("tags", {})


def area_ha_epsg32648(geom) -> float:
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32648", always_xy=True)

    def _ring_area_m2(ring_coords) -> float:
        xs, ys = transformer.transform(
            [c[0] for c in ring_coords], [c[1] for c in ring_coords]
        )
        return abs(Polygon(list(zip(xs, ys))).area)

    polygons = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    total_m2 = 0.0
    for poly in polygons:
        total_m2 += _ring_area_m2(list(poly.exterior.coords))
        for interior in poly.interiors:
            total_m2 -= _ring_area_m2(list(interior.coords))
    return total_m2 / 10000.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Ghi file cả khi diện tích ngoài khoảng 7.000-7.700 ha")
    args = parser.parse_args()

    payload = None
    last_exc = None
    for endpoint in ENDPOINTS:
        try:
            payload = fetch_relation(endpoint)
            print(f"OK {endpoint}")
            break
        except Exception as exc:  # Overpass công cộng hay quá tải/502: thử endpoint khác
            print(f"FAIL {endpoint}: {exc}", file=sys.stderr)
            last_exc = exc
    if payload is None:
        print(f"Không tải được ranh giới từ endpoint nào: {last_exc}", file=sys.stderr)
        return 1

    geom, tags = assemble_boundary(payload)
    area_ha = area_ha_epsg32648(geom)
    print(f"Geometry: {geom.geom_type} | valid={geom.is_valid} | bounds={tuple(round(v, 6) for v in geom.bounds)}")
    print(f"Diện tích EPSG:32648 = {area_ha:.1f} ha (khoảng hợp lệ {AREA_MIN_HA:.0f}-{AREA_MAX_HA:.0f} ha)")

    if not (AREA_MIN_HA <= area_ha <= AREA_MAX_HA) and not args.force:
        print("DIỆN TÍCH NGOÀI KHOẢNG HỢP LỆ — không ghi file. Kiểm tra lại nguồn, hoặc chạy --force nếu đã duyệt.", file=sys.stderr)
        return 2

    feature = {
        "type": "Feature",
        "properties": {
            "name": tags.get("name:vi") or tags.get("name") or "Vườn quốc gia Tràm Chim",
            "name:en": tags.get("name:en", "Tram Chim National Park"),
            "source": f"OpenStreetMap relation/{RELATION_ID} (Overpass)",
            "wdpa_id": tags.get("ref:WDPA"),
            "area_ha_epsg32648": round(area_ha, 1),
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        },
        "geometry": mapping(geom),
    }
    text = json.dumps(feature, ensure_ascii=False)
    for out in (OUT_CANONICAL, OUT_FRONTEND):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"Đã ghi {out.relative_to(REPO_ROOT)} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
