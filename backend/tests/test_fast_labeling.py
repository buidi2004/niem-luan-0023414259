"""Tests for 4-class fast labeling endpoints: magic-wand, active-suggestions, and polygons rasterize."""

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from rasterio.transform import from_origin
from shapely.geometry import box

from app.core.config import settings
from app.db.session import get_db
from app.main import app


class _DummyDB:
    def query(self, *args, **kwargs):
        return self

    def filter(self, *args, **kwargs):
        return self

    def delete(self, *args, **kwargs):
        return 0

    def add(self, obj):
        pass

    def commit(self):
        pass

    def rollback(self):
        pass


def _override_db():
    yield _DummyDB()


@pytest.fixture()
def temp_data_dir(tmp_path: Path, monkeypatch):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Create a 300x300 10m synthetic Sentinel-2 2025 dry GeoTIFF around Tram Chim (EPSG:32648)
    # Center ~ (559500, 1185500) -> ~ (105.544, 10.724)
    transform = from_origin(558000.0, 1187000.0, 10.0, 10.0)
    h, w = 300, 300
    arr = np.full((6, h, w), 500.0, dtype=np.float32)
    # Create a distinct homogeneous forest patch in the center (rows 100..180, cols 100..180)
    arr[1, 100:180, 100:180] = 450.0   # B3
    arr[2, 100:180, 100:180] = 350.0   # B4
    arr[3, 100:180, 100:180] = 2400.0  # B8 -> high NDVI
    arr[4, 100:180, 100:180] = 900.0   # B11
    arr[5, :, :] = (arr[3] - arr[2]) / (arr[3] + arr[2] + 1e-6)

    ref_tif = raw_dir / "tramchim_2025_dry.tif"
    with rasterio.open(
        ref_tif,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=6,
        dtype="float32",
        crs="EPSG:32648",
        transform=transform,
    ) as dst:
        dst.write(arr)
        dst.descriptions = ("B2", "B3", "B4", "B8", "B11", "NDVI")

    # AOI covering the 3x3 km tile in WGS84
    aoi_fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {},
                "geometry": json.loads(
                    json.dumps(box(105.530, 10.712, 105.557, 10.738).__geo_interface__)
                ),
            }
        ],
    }
    (tmp_path / "tram_chim_aoi.geojson").write_text(json.dumps(aoi_fc), encoding="utf-8")

    monkeypatch.setattr(settings, "DATA_DIR", str(tmp_path))
    app.dependency_overrides[get_db] = _override_db
    yield tmp_path
    app.dependency_overrides.clear()


def test_magic_wand_endpoint(temp_data_dir: Path):
    client = TestClient(app)
    resp = client.post(
        "/api/labels/magic-wand",
        json={"lng": 105.543, "lat": 10.725, "class_id": 1, "tolerance": 18, "min_area_m2": 300.0},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["type"] == "Feature"
    assert data["properties"]["class_id"] == 1
    assert data["properties"]["source"] == "magic_wand"
    assert data["properties"]["area_m2"] >= 300.0
    assert data["geometry"]["type"] == "Polygon"


def test_active_suggestions_endpoint(temp_data_dir: Path):
    client = TestClient(app)
    resp = client.get("/api/labels/active-suggestions?top_k=10")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["count"] > 0
    assert len(data["suggestions"]) <= 10
    first = data["suggestions"][0]
    assert "lng" in first and "lat" in first and "entropy" in first and "block_id" in first


def test_save_and_rasterize_polygons_endpoint(temp_data_dir: Path):
    client = TestClient(app)
    # 60x60m polygon (>= 40m wide -> triggers 1px inward erosion)
    poly = box(105.540, 10.722, 105.541, 10.723)
    fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"class_id": 1, "source": "manual"},
                "geometry": poly.__geo_interface__,
            }
        ],
    }
    resp = client.post("/api/labels/polygons", json=fc)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["saved"] is True
    assert data["polygons"] == 1
    assert data["per_class"]["1"]["polygons"] == 1
    assert data["per_class"]["1"]["blocks_1km"] >= 1
    assert data["rasterize"]["eroded_polygons"] == 1
    assert data["rasterize"]["tiles_written"] >= 1
    assert (temp_data_dir / "manual_polygons.geojson").is_file()
    assert (temp_data_dir / "train" / "masks" / "mask_2025.tif").is_file()

