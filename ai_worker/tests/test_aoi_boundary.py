import json
import unittest
from pathlib import Path

import numpy as np

from worker.gee_pipeline import apply_aoi_mask, rasterize_aoi_mask

import os

_CANDIDATES = [
    Path(os.getenv("DATA_DIR", "/app/data")) / "tram_chim_aoi.geojson",
    Path(__file__).resolve().parents[2] / "data" / "tram_chim_aoi.geojson",
]
BOUNDARY_PATH = next((p for p in _CANDIDATES if p.is_file()), _CANDIDATES[0])


def _load_boundary():
    with open(BOUNDARY_PATH, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if data.get("type") == "FeatureCollection":
        return data["features"][0]
    return data


class TestTramChimBoundary(unittest.TestCase):
    def test_boundary_file_area_in_range(self):
        import geopandas as gpd

        feature = _load_boundary()
        self.assertIn(feature["geometry"]["type"], ("Polygon", "MultiPolygon"))
        gdf = gpd.GeoDataFrame.from_features([feature], crs="EPSG:4326")
        area_ha = float(gdf.to_crs("EPSG:32648").area.iloc[0]) / 10000.0
        self.assertTrue(7000.0 <= area_ha <= 7700.0, f"AOI area {area_ha:.1f} ha outside 7000-7700 ha")
        # The recorded audit value must stay truthful if the source geometry changes.
        props = feature.get("properties") or {}
        recorded = props.get("area_ha_epsg32648", props.get("area_ha"))
        if recorded is not None:
            self.assertAlmostEqual(float(recorded), area_ha, delta=1.0)

    def test_rasterize_boundary_excludes_bbox_corners(self):
        from worker.gee_pipeline import aoi_utm_grid

        feature = _load_boundary()
        geometry_json = json.dumps(feature["geometry"])
        # Real EPSG:32648 grid snapped to 1km cells over the park bounds.
        _, _, width, height, transform = aoi_utm_grid(geometry_json, cell=1000)
        inside = rasterize_aoi_mask(geometry_json, width, height, transform)
        self.assertEqual(inside.shape, (height, width))
        self.assertTrue(inside.any())
        # The rectangular grid is larger than the polygon: some cells stay outside.
        self.assertLess(int(inside.sum()), width * height)

    def test_apply_aoi_mask_sets_outside_to_255(self):
        mask = np.ones((4, 5), dtype=np.uint8)
        inside = np.zeros((4, 5), dtype=bool)
        inside[1:3, 1:4] = True
        out = apply_aoi_mask(mask, inside)
        self.assertTrue((out[~inside] == 255).all())
        self.assertTrue((out[inside] == 1).all())
        self.assertTrue((mask == 1).all(), "apply_aoi_mask must not mutate the input mask")

    def test_apply_aoi_mask_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            apply_aoi_mask(np.ones((2, 2), dtype=np.uint8), np.ones((3, 3), dtype=bool))


if __name__ == "__main__":
    unittest.main()
