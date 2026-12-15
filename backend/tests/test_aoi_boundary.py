import json
import unittest
from pathlib import Path

from shapely.geometry import shape

from app.api.routes import _tram_chim_boundary_path, _validate_aoi_geometry


class TestAoiBoundaryEndpoint(unittest.TestCase):
    def test_boundary_file_exists_and_validates(self):
        path = _tram_chim_boundary_path()
        self.assertTrue(path.is_file(), f"Missing canonical boundary file: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        feature = payload["features"][0] if payload.get("type") == "FeatureCollection" else payload
        geom = shape(feature["geometry"])
        self.assertIn(geom.geom_type, ("Polygon", "MultiPolygon"))
        self.assertTrue(geom.is_valid)
        _validate_aoi_geometry(geom)  # must not raise (MultiPolygon accepted)

    def test_boundary_area_in_range(self):
        payload = json.loads(_tram_chim_boundary_path().read_text(encoding="utf-8"))
        feature = payload["features"][0] if payload.get("type") == "FeatureCollection" else payload
        props = feature.get("properties") or {}
        area_ha = float(props.get("area_ha_epsg32648", props.get("area_ha")))
        self.assertTrue(7000.0 <= area_ha <= 7700.0, f"AOI area {area_ha:.1f} ha outside 7000-7700 ha")


if __name__ == "__main__":
    unittest.main()
