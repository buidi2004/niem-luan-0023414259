import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.warp import transform as warp_transform, transform_bounds as warp_transform_bounds
from shapely.geometry import LineString, Polygon, box

from worker.gee_pipeline import check_gee_scene_counts, expand_context_grid, rasterize_aoi_mask
from worker.geo_utils import (
    auto_cluster_region_from_raster,
    compute_pair_transition_hotspots,
    compute_train_dataset_stats,
    diagnose_label_spectral_consistency,
    export_active_learning_overlays,
    inspect_label_geometry,
    magic_wand_region_grow,
    prelabel_region_from_raster,
    repair_and_filter_label_vector,
    standardize_tramchim_boundary,
    validate_label_vector,
    vector_to_mask,
)
from worker.tasks import run_web_label_rasterize
from worker.inference import (
    _build_gaussian_weight_map,
    apply_phenology_postprocessing,
    build_unet_model,
    classify,
    classify_s1,
    compute_grid_density,
    compute_spectral_indices_numpy,
    fast_majority_filter,
    is_flood_season,
    load_model,
    save_classification_preview,
    sliding_window_inference,
)
from worker.seasonal_imagery import (
    RENDER_VER as IMAGERY_RENDER_VER,
    _apply_dos1_l1c,
    _fetch_s2_pair,
    _render_s1,
    _render_s2,
    _to_wgs84_png,
    build_seasonal_imagery,
    imagery_key,
)


class TestPipeline(unittest.TestCase):
    def test_spectral_indices_zero_guard(self):
        zeros = np.zeros((4, 4), dtype=np.float32)
        ndvi, ndwi, mndwi = compute_spectral_indices_numpy(zeros, zeros, zeros, zeros)
        self.assertTrue(np.isfinite(ndvi).all())
        self.assertTrue(np.isfinite(ndwi).all())
        self.assertTrue(np.isfinite(mndwi).all())

    def test_classify_fallback_and_nodata(self):
        data = np.full((7, 40, 40), -np.inf, dtype=np.float32)
        # Melaleuca forest cluster (dark canopy, moderate NIR, high NDVI)
        data[0, 10:20, 10:30] = 320.0
        data[1, 10:20, 10:30] = 510.0
        data[2, 10:20, 10:30] = 520.0
        data[3, 10:20, 10:30] = 1950.0
        data[4, 10:20, 10:30] = 1550.0
        data[5, 10:20, 10:30] = 0.58
        data[6, 10:20, 10:30] = -0.50
        # Open water cluster
        data[0, 20:30, 10:30] = 450.0
        data[1, 20:30, 10:30] = 700.0
        data[2, 20:30, 10:30] = 500.0
        data[3, 20:30, 10:30] = 350.0
        data[4, 20:30, 10:30] = 250.0
        data[5, 20:30, 10:30] = -0.18
        data[6, 20:30, 10:30] = 0.47

        mask, valid, method = classify(data, None, "cpu")
        self.assertEqual(method, "ndvi_threshold_fallback")
        self.assertTrue((mask[10:20, 10:30] == 1).all())
        self.assertTrue((mask[20:30, 10:30] == 5).all())
        self.assertTrue((mask[:10, :] == 0).all())
        self.assertFalse(valid[0, 0])

    def test_classify_s1_sar(self):
        s1 = np.full((2, 30, 30), -9999.0, dtype=np.float32)
        s1[0, 5:15, 5:15] = -10.0
        s1[1, 5:15, 5:15] = -15.0  # Forest canopy
        s1[0, 15:25, 15:25] = -20.0
        s1[1, 15:25, 15:25] = -25.0  # Open water
        mask, valid, method = classify_s1(s1)
        self.assertEqual(method, "s1_sar_flood_fallback")
        self.assertTrue((mask[5:15, 5:15] == 1).all())
        self.assertTrue((mask[15:25, 15:25] == 0).all())
        self.assertFalse(valid[0, 0])

    def test_phenology_and_flood_season(self):
        self.assertTrue(is_flood_season("2024-08-01", "2024-11-30"))
        self.assertTrue(is_flood_season("2024-07-15", "2024-08-05"))
        self.assertFalse(is_flood_season("2025-01-01", "2025-03-31"))

        mask = np.full((10, 10), 5, dtype=np.uint8)
        ndvi = np.full((10, 10), 0.45, dtype=np.float32)
        mndwi = np.full((10, 10), 0.2, dtype=np.float32)
        updated, cnt = apply_phenology_postprocessing(mask, ndvi, mndwi, flood_season=True)
        self.assertEqual(cnt, 100)
        self.assertTrue((updated == 1).all())

        # Dry season must never turn shallow/water edges into flooded Melaleuca
        dry_updated, dry_cnt = apply_phenology_postprocessing(mask, ndvi, mndwi, flood_season=False)
        self.assertEqual(dry_cnt, 0)
        self.assertTrue((dry_updated == 5).all())

        pad_l, pad_t, _, _, ctx_w, ctx_h = expand_context_grid(560000.0, 1185000.0, 20, 20, min_ctx_px=256)
        self.assertEqual((ctx_w, ctx_h), (256, 256))
        self.assertEqual((pad_l, pad_t), (118, 118))

        aoi_mask = rasterize_aoi_mask(
            '{"type":"Polygon","coordinates":[[[105.55,10.70],[105.552,10.70],[105.552,10.702],[105.55,10.702],[105.55,10.70]]]}',
            width=40,
            height=40,
            transform=Affine(10, 0, 560000, 0, -10, 1185000),
        )
        self.assertEqual(aoi_mask.shape, (40, 40))

    def test_grid_density_alignment_and_empty(self):
        transform = Affine(10, 0, 560000, 0, -10, 1185000)
        mask = np.zeros((20, 20), dtype=np.uint8)
        valid = np.ones((20, 20), dtype=bool)
        empty_gdf = compute_grid_density(mask, valid, transform)
        self.assertTrue(empty_gdf.empty)
        self.assertEqual(str(empty_gdf.crs), "EPSG:4326")

        mask[0:10, 0:10] = 1  # 100% -> Day
        mask[0:10, 10:14] = 1  # 40% -> Trung binh
        mask[10:12, 0:10] = 1  # 20% -> Thua
        gdf = compute_grid_density(mask, valid, transform)
        self.assertEqual(len(gdf), 3)
        self.assertEqual(set(gdf["density_class"]), {"Dày", "Trung bình", "Thưa"})
        self.assertTrue(((gdf["melaleuca_pct"] >= 0) & (gdf["melaleuca_pct"] <= 100)).all())

    def test_unet_sliding_window_small_and_regular(self):
        model = build_unet_model()
        small = np.zeros((6, 120, 120), dtype=np.float32)
        out_small = sliding_window_inference(model, small, patch_size=256, stride=128, device="cpu")
        self.assertEqual(out_small.shape, (120, 120))

        filtered = fast_majority_filter(out_small, size=3)
        self.assertEqual(filtered.shape, (120, 120))
        self.assertEqual(int((out_small == 0).sum()), 0)

        # Verify classify safely accepts 5-band [B2,B3,B4,B8,B11] by computing NDVI/MNDWI on the fly
        arr5 = np.full((5, 16, 16), 1200.0, dtype=np.float32)
        m5, v5, _ = classify(arr5, model, device="cpu")
        self.assertEqual(m5.shape, (16, 16))
        self.assertTrue(v5.all())
        self.assertEqual(int((m5 == 0).sum()), 0)

    def test_vector_to_mask_and_vn2000(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ref = tmp_dir / "ref.tif"
            vec = tmp_dir / "labels.geojson"
            msk = tmp_dir / "mask.tif"
            shp = tmp_dir / "vn2000.shp"

            transform = Affine(10, 0, 560000, 0, -10, 1185000)
            with rasterio.open(
                ref, "w", driver="GTiff", height=50, width=50, count=6,
                dtype="float32", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(np.zeros((6, 50, 50), dtype=np.float32))

            gpd.GeoDataFrame(
                {"class_id": [1]}, geometry=[box(560000, 1184700, 560300, 1185000)], crs="EPSG:32648"
            ).to_file(vec, driver="GeoJSON")
            vector_to_mask(str(vec), str(ref), str(msk))

            with rasterio.open(msk) as src:
                self.assertEqual(src.shape, (50, 50))
                self.assertEqual(str(src.crs), "EPSG:32648")
                self.assertGreater((src.read(1) == 1).sum(), 0)

            gpd.GeoDataFrame({"id": [1]}, geometry=[box(500000, 1180000, 500500, 1180500)]).to_file(shp)
            (tmp_dir / "vn2000.prj").unlink(missing_ok=True)
            gdf_utm = standardize_tramchim_boundary(str(shp))
            self.assertEqual(str(gdf_utm.crs), "EPSG:32648")

            png_path = tmp_dir / "preview.png"
            mask_arr = np.zeros((50, 50), dtype=np.uint8)
            mask_arr[10:20, 10:20] = 1
            bounds = save_classification_preview(mask_arr, transform, str(png_path))
            self.assertTrue(png_path.is_file())
            self.assertEqual(len(bounds), 4)
            self.assertLess(bounds[0], bounds[2])
            self.assertLess(bounds[1], bounds[3])

    def test_validate_labels_overlap_priority_and_checkpoint_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ref = tmp_dir / "ref.tif"
            vec = tmp_dir / "labels.gpkg"
            bad_vec = tmp_dir / "bad.geojson"
            msk = tmp_dir / "mask.tif"

            transform = Affine(10, 0, 560000, 0, -10, 1185000)
            with rasterio.open(
                ref, "w", driver="GTiff", height=50, width=50, count=7,
                dtype="float32", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(np.ones((7, 50, 50), dtype=np.float32) * 1000.0)

            # Small canal/dyke (4) inserted BEFORE big Melaleuca polygon (1); area sorting ensures 4 wins.
            small_canal = box(560150, 1184750, 560250, 1184850)
            big_forest = box(560050, 1184600, 560450, 1184950)
            gpd.GeoDataFrame(
                {"class_id": [4, 1]}, geometry=[small_canal, big_forest], crs="EPSG:32648"
            ).to_file(vec, driver="GPKG", layer="labels")

            report = validate_label_vector(str(vec), str(ref))
            self.assertTrue(report["ready_to_rasterize"])
            self.assertEqual(report["valid_features"], 2)

            vector_to_mask(str(vec), str(ref), str(msk), strict=True)
            with rasterio.open(msk) as src:
                arr = src.read(1)
                self.assertEqual(int(arr[20, 20]), 4)
                self.assertEqual(int(arr[10, 10]), 1)

            # Invalid class / bowtie should fail strict validation and be flagged in report
            bowtie = Polygon([(560100, 1184700), (560200, 1184800), (560200, 1184700), (560100, 1184800)])
            gpd.GeoDataFrame(
                {"class_id": [None, 99]}, geometry=[small_canal, bowtie], crs="EPSG:32648"
            ).to_file(bad_vec, driver="GeoJSON")
            bad_report = validate_label_vector(str(bad_vec), str(ref))
            self.assertFalse(bad_report["ready_to_rasterize"])
            self.assertEqual(bad_report["invalid_class_count"], 1)
            self.assertEqual(bad_report["invalid_geometry_count"], 1)
            with self.assertRaises(ValueError):
                vector_to_mask(str(bad_vec), str(ref), str(msk), strict=True)

            # Test loading structured checkpoint dict
            import torch
            model = build_unet_model(encoder_name="resnet34")
            ckpt_path = tmp_dir / "unet.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "encoder_name": "resnet34",
                    "in_channels": 6,
                    "classes": 8,
                },
                ckpt_path,
            )
            loaded = load_model(str(ckpt_path), device="cpu")
            self.assertIsNotNone(loaded)

    def test_run_web_label_rasterize_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ref = tmp_dir / "ref.tif"
            vec = tmp_dir / "web.geojson"
            msk = tmp_dir / "mask_2025.tif"
            png = tmp_dir / "web_mask.preview.png"
            t_img = tmp_dir / "train_img"
            t_msk = tmp_dir / "train_msk"

            transform = Affine(10, 0, 560000, 0, -10, 1185000)
            with rasterio.open(
                ref, "w", driver="GTiff", height=256, width=256, count=7,
                dtype="float32", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(np.full((7, 256, 256), 1200.0, dtype=np.float32))

            gpd.GeoDataFrame(
                {"class_id": [1, 3]},
                geometry=[box(560100, 1184700, 560140, 1184740), box(561200, 1183500, 561230, 1183530)],
                crs="EPSG:32648",
            ).to_crs("EPSG:4326").to_file(vec, driver="GeoJSON")

            res = run_web_label_rasterize(
                vector_path=str(vec),
                ref_tiff_path=str(ref),
                out_mask_path=str(msk),
                overlay_png_path=str(png),
                tile_images_dir=str(t_img),
                tile_masks_dir=str(t_msk),
            )
            self.assertEqual(res["status"], "Success")
            self.assertTrue(msk.is_file())
            self.assertTrue(png.is_file())
            self.assertEqual(res["polygons"], 2)
            self.assertEqual(res["tiles_written"], 1)
            self.assertGreater(res["class_pixels"]["1:Rừng tràm"], 0)
            self.assertGreater(res["class_pixels"]["3:Mặt nước"], 0)
            self.assertIsInstance(res.get("warnings"), list)
            self.assertIsInstance(res.get("polygon_diagnostics"), list)

    def test_small_polygon_all_touched_and_spectral_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ref = tmp_dir / "ref.tif"
            vec = tmp_dir / "tiny_conflict.geojson"
            msk_off = tmp_dir / "mask_off.tif"
            msk_on = tmp_dir / "mask_on.tif"

            transform = Affine(10, 0, 560000, 0, -10, 1185000)
            data = np.full((7, 64, 64), 1200.0, dtype=np.float32)
            data[5] = 0.62  # Sentinel-2 NDVI indicating dense green vegetation
            data[6] = -0.35
            with rasterio.open(
                ref, "w", driver="GTiff", height=64, width=64, count=7,
                dtype="float32", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(data)

            # 3m x 3m polygon missing pixel center (560055, 1184945), labeled bare soil (4) on NDVI=0.62
            gpd.GeoDataFrame(
                {"class_id": [4]},
                geometry=[box(560056, 1184946, 560059, 1184949)],
                crs="EPSG:32648",
            ).to_crs("EPSG:4326").to_file(vec, driver="GeoJSON")

            vector_to_mask(str(vec), str(ref), str(msk_off), all_touched_small=False)
            vector_to_mask(str(vec), str(ref), str(msk_on), all_touched_small=True)

            with rasterio.open(msk_off) as s_off, rasterio.open(msk_on) as s_on:
                self.assertEqual(int((s_off.read(1) == 4).sum()), 0)
                self.assertGreater(int((s_on.read(1) == 4).sum()), 0)

            diag = diagnose_label_spectral_consistency(str(vec), str(ref))
            self.assertEqual(len(diag["warnings"]), 1)
            self.assertIn("quá nhỏ", diag["warnings"][0])
            self.assertIn("lệch ảnh nền", diag["warnings"][0])
            self.assertAlmostEqual(diag["polygon_diagnostics"][0]["mean_ndvi"], 0.62, places=2)

    def test_prelabel_and_magic_wand_region_grow(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ref = tmp_dir / "s2_scene.tif"
            transform = Affine(10, 0, 560000, 0, -10, 1185000)
            arr = np.zeros((7, 256, 256), dtype=np.float32)
            # Surround: clean open water
            arr[0], arr[1], arr[2], arr[3], arr[4] = 600.0, 720.0, 650.0, 320.0, 220.0
            arr[5], arr[6] = -0.34, 0.53
            # Melaleuca forest square 30x30 px (90,000 m2) inside scene
            arr[0, 40:70, 40:70] = 400.0
            arr[1, 40:70, 40:70] = 520.0
            arr[2, 40:70, 40:70] = 450.0
            arr[3, 40:70, 40:70] = 1950.0
            arr[4, 40:70, 40:70] = 1050.0
            arr[5, 40:70, 40:70] = 0.625
            arr[6, 40:70, 40:70] = -0.34
            # Tiny 2 px (200 m2) speck to test < 300 m2 guard in Magic Wand
            arr[0, 5:7, 5:6] = 400.0
            arr[1, 5:7, 5:6] = 520.0
            arr[2, 5:7, 5:6] = 450.0
            arr[3, 5:7, 5:6] = 1950.0
            arr[4, 5:7, 5:6] = 1050.0
            arr[5, 5:7, 5:6] = 0.625
            arr[6, 5:7, 5:6] = -0.34

            with rasterio.open(
                ref, "w", driver="GTiff", height=256, width=256, count=7,
                dtype="float32", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(arr)

            bounds_wgs = list(warp_transform_bounds("EPSG:32648", "EPSG:4326", 560000, 1182440, 562560, 1185000))
            pre = prelabel_region_from_raster(str(ref), bounds_wgs, model=None, min_area_m2=400.0)
            self.assertGreaterEqual(pre["count"], 2)
            self.assertTrue(all(f["properties"]["area_m2"] >= 400.0 for f in pre["features"]))
            self.assertTrue(all(f["properties"]["source"] == "ai_prelabel" for f in pre["features"]))

            # Click center of 30x30 forest island -> Magic Wand extracts clean >= 300 m2 polygon
            seed_lon, seed_lat = warp_transform("EPSG:32648", "EPSG:4326", [560555.0], [1184445.0])
            wand = magic_wand_region_grow(str(ref), seed_lon[0], seed_lat[0], class_id=1, tolerance=16, min_area_m2=300.0)
            self.assertEqual(wand["feature"]["properties"]["class_id"], 1)
            self.assertEqual(wand["feature"]["properties"]["source"], "magic_wand")
            self.assertGreaterEqual(wand["area_m2"], 50000.0)

            # Click 2-px speck -> Magic Wand enforces >= 300 m2 minimum guard
            tiny_lon, tiny_lat = warp_transform("EPSG:32648", "EPSG:4326", [560055.0], [1184945.0])
            with self.assertRaises(ValueError):
                magic_wand_region_grow(str(ref), tiny_lon[0], tiny_lat[0], class_id=1, tolerance=10, min_area_m2=300.0)

    def test_gaussian_tta_and_onnx_inference(self):
        from training.train_unet import export_unet_to_onnx
        import torch

        g = _build_gaussian_weight_map(256)
        self.assertEqual(g.shape, (256, 256))
        self.assertGreater(float(g[128, 128]), 0.99)
        self.assertLess(float(g[0, 0]), 0.25)
        self.assertAlmostEqual(float(g.min()), 0.02, places=5)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pt_path = tmp_dir / "unet.pt"
            model = build_unet_model(encoder_name="resnet34")
            torch.save(
                {"model_state_dict": model.state_dict(), "encoder_name": "resnet34", "in_channels": 6, "classes": 8},
                pt_path,
            )
            onnx_path = export_unet_to_onnx(str(pt_path), patch_size=256)
            self.assertTrue(Path(onnx_path).is_file())

            ort_model = load_model(str(pt_path), device="cpu")
            self.assertTrue(getattr(ort_model, "is_onnx", False))

            scene = np.full((6, 300, 300), 0.25, dtype=np.float32)
            out = sliding_window_inference(
                ort_model, scene, patch_size=256, stride=128, device="cpu", use_tta=True, use_gaussian=True
            )
            self.assertEqual(out.shape, (300, 300))
            self.assertEqual(int((out == 0).sum()), 0)

    def test_auto_cluster_kmeans_extracts_distinct_polygons(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ref = tmp_dir / "s2_cluster.tif"
            transform = Affine(10, 0, 560000, 0, -10, 1185000)
            arr = np.zeros((7, 64, 64), dtype=np.float32)
            # Water surround (B3=700, B4=650, B8=300)
            arr[1], arr[2], arr[3] = 700.0, 650.0, 300.0
            arr[5], arr[6] = -0.35, 0.45
            # Bright grass block 15x15 px = 22,500 m2
            arr[1, 10:25, 10:25] = 850.0
            arr[2, 10:25, 10:25] = 550.0
            arr[3, 10:25, 10:25] = 3500.0
            arr[5, 10:25, 10:25] = 0.72
            arr[6, 10:25, 10:25] = -0.45
            # Bare soil block 12x12 px = 14,400 m2
            arr[1, 35:47, 35:47] = 1600.0
            arr[2, 35:47, 35:47] = 1900.0
            arr[3, 35:47, 35:47] = 2100.0
            arr[5, 35:47, 35:47] = 0.05
            arr[6, 35:47, 35:47] = -0.30

            with rasterio.open(
                ref, "w", driver="GTiff", height=64, width=64, count=7,
                dtype="float32", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(arr)

            bounds_wgs = list(warp_transform_bounds("EPSG:32648", "EPSG:4326", 560000, 1184360, 560640, 1185000))
            fc = auto_cluster_region_from_raster(str(ref), bounds_wgs, n_clusters=3, min_area_m2=400.0)
            self.assertEqual(fc["type"], "FeatureCollection")
            self.assertGreaterEqual(fc["count"], 3)
            self.assertTrue(all(f["properties"]["area_m2"] >= 400.0 for f in fc["features"]))
            self.assertTrue(all(f["properties"]["source"] == "kmeans_cluster" for f in fc["features"]))

    def test_line_string_buffer_and_inspect_spectral_disambiguation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ref = tmp_dir / "s2_inspect.tif"
            line_vec = tmp_dir / "canal_line.geojson"
            msk = tmp_dir / "line_mask.tif"

            transform = Affine(10, 0, 560000, 0, -10, 1185000)
            arr = np.zeros((7, 64, 64), dtype=np.float32)
            # Base: Melaleuca dark canopy (rows 0..32) with subtle canopy variation
            arr[1, :32, :] = 540.0
            arr[2, :32, :] = 460.0
            arr[3, :32, :] = 1900.0
            rng = np.random.default_rng(7)
            arr[3, :32, :] += rng.normal(0.0, 220.0, size=(32, 64)).astype(np.float32)
            arr[4, :32, :] = 1400.0
            arr[5, :32, :] = 0.61
            arr[6, :32, :] = -0.44

            # Bottom: Bright uniform Grass / Lua ma (rows 32..64)
            arr[1, 32:, :] = 780.0
            arr[2, 32:, :] = 620.0
            arr[3, 32:, :] = 3350.0
            arr[4, 32:, :] = 1650.0
            arr[5, 32:, :] = 0.69
            arr[6, 32:, :] = -0.36

            with rasterio.open(
                ref, "w", driver="GTiff", height=64, width=64, count=7,
                dtype="float32", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(arr)

            # Linear canal polyline converted via Shapely .buffer(buffer_m)
            canal_utm = LineString([(560060, 1184800), (560580, 1184800)])
            gpd.GeoDataFrame(
                {"class_id": [3], "buffer_m": [10.0]}, geometry=[canal_utm], crs="EPSG:32648"
            ).to_crs("EPSG:4326").to_file(line_vec, driver="GeoJSON")

            rep = validate_label_vector(str(line_vec), str(ref))
            self.assertTrue(rep["ready_to_rasterize"])
            self.assertEqual(rep["valid_features"], 1)

            vector_to_mask(str(line_vec), str(ref), str(msk), strict=True, all_touched_small=True)
            with rasterio.open(msk) as src:
                mask_arr = src.read(1)
                self.assertGreaterEqual(int((mask_arr == 3).sum()), 80)

            diag = diagnose_label_spectral_consistency(str(line_vec), str(ref))
            self.assertGreaterEqual(len(diag["polygon_diagnostics"]), 1)

            # Inspect grass block: should suggest class 2 and detect mismatch if tagged as class 3 (water)
            grass_wgs = gpd.GeoSeries([box(560150, 1184450, 560350, 1184600)], crs="EPSG:32648").to_crs("EPSG:4326").iloc[0]
            res_grass = inspect_label_geometry(str(ref), grass_wgs.__geo_interface__, selected_class_id=3)
            self.assertEqual(res_grass["suggested_class_id"], 2)
            self.assertEqual(res_grass["verdict"], "mismatch")
            self.assertFalse(res_grass["is_mixed_pixel"])

            # Inspect Melaleuca dark canopy: should distinguish forest (1) from grass (2)
            forest_wgs = gpd.GeoSeries([box(560150, 1184750, 560350, 1184900)], crs="EPSG:32648").to_crs("EPSG:4326").iloc[0]
            res_forest = inspect_label_geometry(str(ref), forest_wgs.__geo_interface__, selected_class_id=1)
            self.assertEqual(res_forest["suggested_class_id"], 1)

            # Tiny 10x10m box -> strict Mixed Pixel flag
            tiny_wgs = gpd.GeoSeries([box(560200, 1184500, 560210, 1184510)], crs="EPSG:32648").to_crs("EPSG:4326").iloc[0]
            res_tiny = inspect_label_geometry(str(ref), tiny_wgs.__geo_interface__, selected_class_id=2)
            self.assertTrue(res_tiny["is_mixed_pixel"])
            self.assertIsNotNone(res_tiny["mixed_pixel_message"])

    def test_repair_filter_vector_and_train_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ref = tmp_dir / "ref.tif"
            vec = tmp_dir / "dirty.geojson"
            img_dir = tmp_dir / "train_imgs"
            msk_dir = tmp_dir / "train_msks"
            img_dir.mkdir()
            msk_dir.mkdir()
            cache_json = tmp_dir / "train_stats_cache.json"

            transform = Affine(10, 0, 560000, 0, -10, 1185000)
            with rasterio.open(
                ref, "w", driver="GTiff", height=64, width=64, count=7,
                dtype="float32", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(np.full((7, 64, 64), 1000.0, dtype=np.float32))

            bowtie = Polygon([(560050, 1184950), (560150, 1184850), (560050, 1184850), (560150, 1184950), (560050, 1184950)])
            tiny_c2 = box(560200, 1184900, 560215, 1184915)  # 225 m² -> dropped
            tiny_c4 = box(560300, 1184900, 560315, 1184915)  # 225 m² class 4 -> kept
            canal = LineString([(560060, 1184750), (560300, 1184750)])
            gpd.GeoDataFrame(
                {"class_id": [1, 2, 4, 4], "buffer_m": [None, None, None, 5.0]},
                geometry=[bowtie, tiny_c2, tiny_c4, canal],
                crs="EPSG:32648",
            ).to_crs("EPSG:4326").to_file(vec, driver="GeoJSON")

            hygiene = repair_and_filter_label_vector(str(vec), str(ref), min_poly_area_m2=400.0)
            self.assertEqual(hygiene["repaired_geometries"], 1)
            self.assertEqual(hygiene["dropped_small_polygons"], 1)

            rep = validate_label_vector(str(vec), str(ref))
            self.assertTrue(rep["ready_to_rasterize"])
            self.assertEqual(rep["valid_features"], 3)

            with rasterio.open(
                img_dir / "patch_00.tif", "w", driver="GTiff", height=256, width=256, count=6,
                dtype="float32", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(np.full((6, 256, 256), 1200.0, dtype=np.float32))
            msk_arr = np.ones((256, 256), dtype=np.uint8)
            msk_arr[:10, :15] = 3  # 150 px rare class 3
            with rasterio.open(
                msk_dir / "patch_00.tif", "w", driver="GTiff", height=256, width=256, count=1,
                dtype="uint8", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(msk_arr, 1)

            stats = compute_train_dataset_stats(str(img_dir), str(msk_dir), out_cache_path=str(cache_json))
            self.assertEqual(stats["patches"], 1)
            self.assertEqual(stats["class_pixels_by_id"]["3"], 150)
            self.assertIn(3, stats["rare_classes"])
            self.assertTrue(stats["imbalanced"])
            self.assertTrue(cache_json.is_file())

    def test_active_learning_overlay_hotspots_and_compare_transitions(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ref = tmp_dir / "ref_300.tif"
            pred_png = tmp_dir / "vp_pred.png"
            unc_png = tmp_dir / "vp_unc.png"

            transform = Affine(10, 0, 560000, 0, -10, 1185000)
            arr = np.zeros((7, 300, 300), dtype=np.float32)
            arr[0] = 750.0
            arr[1] = 850.0
            arr[2] = 650.0
            arr[3] = 2800.0
            arr[4] = 1650.0
            arr[5] = 0.62
            arr[6] = -0.35
            arr[3, 150:, :] = 400.0
            arr[5, 150:, :] = -0.35
            with rasterio.open(
                ref, "w", driver="GTiff", height=300, width=300, count=7,
                dtype="float32", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(arr)

            inspect_wgs = gpd.GeoSeries([box(560500, 1184200, 561000, 1184700)], crs="EPSG:32648").to_crs("EPSG:4326").iloc[0]
            insp = inspect_label_geometry(str(ref), inspect_wgs.__geo_interface__, selected_class_id=1)
            self.assertIn("mean_b11", insp["stats"])
            self.assertAlmostEqual(insp["stats"]["mean_b11"], 1650.0, delta=5.0)

            west, south, east, north = warp_transform_bounds("EPSG:32648", "EPSG:4326", 560200, 1182400, 562400, 1184600)
            model = build_unet_model(encoder_name="resnet34")
            al_res = export_active_learning_overlays(
                reference_tiff_path=str(ref),
                bounds_wgs84=[west, south, east, north],
                out_pred_png=str(pred_png),
                out_uncertainty_png=str(unc_png),
                model=model,
                device="cpu",
                top_hotspots=4,
            )
            self.assertTrue(pred_png.is_file())
            self.assertTrue(unc_png.is_file())
            self.assertEqual(len(al_res["bounds"]), 4)
            self.assertEqual(al_res["model"], "unet")
            self.assertGreaterEqual(al_res["mean_confidence_pct"], 0.0)
            self.assertIsInstance(al_res["hotspots"], list)

            base_tif = tmp_dir / "cls_base.tif"
            target_tif = tmp_dir / "cls_target.tif"
            b_arr = np.full((64, 64), 2, dtype=np.uint8)
            b_arr[5:55, 5:55] = 1
            t_arr = b_arr.copy()
            t_arr[10:20, 10:20] = 6  # 100 px = 1.0 ha forest -> bare/fire
            t_arr[30:40, 30:35] = 5  # 50 px = 0.5 ha forest -> water
            t_arr[0:5, 0:10] = 1     # 50 px = 0.5 ha grass -> forest regrowth
            for p, data in ((base_tif, b_arr), (target_tif, t_arr)):
                with rasterio.open(
                    p, "w", driver="GTiff", height=64, width=64, count=1,
                    dtype="uint8", crs="EPSG:32648", transform=transform
                ) as dst:
                    dst.write(data, 1)

            cmp_res = compute_pair_transition_hotspots(str(base_tif), str(target_tif))
            pair_map = {(t["from_id"], t["to_id"]): t["ha"] for t in cmp_res["transitions_ha"]}
            self.assertAlmostEqual(pair_map[(1, 6)], 1.0, places=2)
            self.assertAlmostEqual(pair_map[(1, 5)], 0.5, places=2)
            self.assertAlmostEqual(pair_map[(2, 1)], 0.5, places=2)
            self.assertEqual(len(cmp_res["loss_hotspots"]), 2)
            self.assertEqual(cmp_res["loss_hotspots"][0]["kind"], "Cháy/Đất trống")
            self.assertAlmostEqual(cmp_res["loss_hotspots"][0]["area_ha"], 1.0, places=2)

        class _FakeSize:
            def __init__(self, n):
                self._n = n

            def getInfo(self):
                return self._n

        class _FakeCol:
            def __init__(self, n):
                self._n = n

            def filterBounds(self, _g):
                return self

            def filterDate(self, _s, _e):
                return self

            def filter(self, _f):
                return self

            def size(self):
                return _FakeSize(self._n)

        fake_ee_mod = type("FakeEE", (), {
            "Geometry": staticmethod(lambda g: g),
            "ImageCollection": staticmethod(lambda cid: _FakeCol(11 if "S2" in cid else 6)),
            "Filter": type("FakeFilter", (), {
                "eq": staticmethod(lambda *a: a),
                "listContains": staticmethod(lambda *a: a),
            })(),
        })
        with patch("worker.gee_pipeline.ee", fake_ee_mod):
            cnts = check_gee_scene_counts('{"type":"Polygon","coordinates":[[[105.5,10.7],[105.52,10.7],[105.52,10.72],[105.5,10.72],[105.5,10.7]]]}', "2025-01-01", "2025-03-31")
            self.assertEqual(cnts["s2_scenes"], 11)
            self.assertEqual(cnts["s1_scenes"], 6)

    def test_seasonal_imagery_dos1_lanczos_upsample_and_cache(self):
        from PIL import Image

        # 1) DOS1 haze removal drops milky L1C path radiance while leaving invalid pixels at 0
        raw_l1c = np.full((4, 32, 32), 1200.0, dtype=np.float32)
        raw_l1c[0] = 1030.0  # B2 TOA
        raw_l1c[1] = 860.0   # B3 TOA
        raw_l1c[2] = 595.0   # B4 TOA
        raw_l1c[3] = 2200.0  # B8 NIR
        valid = np.ones((32, 32), dtype=bool)
        valid[:4, :4] = False
        raw_l1c[:, ~valid] = 0.0
        cal = _apply_dos1_l1c(raw_l1c, valid)
        self.assertLess(float(cal[0, 10, 10]), 300.0)
        self.assertLess(float(cal[1, 10, 10]), 400.0)
        self.assertLess(float(cal[2, 10, 10]), 300.0)
        self.assertEqual(float(cal[0, 0, 0]), 0.0)

        # 2) Float32 NaN-masked Lanczos 1.5x warp produces crisp RGBA PNG with transparent masked corners
        rgb_f32, false_f32, s2_valid = _render_s2(raw_l1c, apply_dos1=True)
        self.assertEqual(rgb_f32.dtype, np.float32)
        self.assertTrue(np.isnan(rgb_f32[0, 0, 0]))
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            tf = Affine(10, 0, 560000, 0, -10, 1185000)
            out_png = tdir / "test_15x.png"
            bounds = _to_wgs84_png(rgb_f32, s2_valid, tf, out_png, upsample=1.5)
            self.assertEqual(len(bounds), 4)
            with Image.open(out_png) as im:
                self.assertEqual(im.mode, "RGBA")
                self.assertGreaterEqual(im.width, 40)  # 32px * 1.5x ~= 48px
                arr_out = np.asarray(im)
                self.assertEqual(int(arr_out[0, 0, 3]), 0)
                self.assertEqual(int(arr_out[im.height // 2, im.width // 2, 3]), 255)

            # 3) build_seasonal_imagery auto-rebuilds stale v1 cache and skips ready v2 cache + supports s1 mode
            k = imagery_key("2016-01-01", "2016-03-31", "auto")
            (tdir / f"{k}_rgb.png").write_bytes(b"old")
            (tdir / f"{k}_false.png").write_bytes(b"old")
            (tdir / f"{k}.json").write_text('{"key": "2016-01-01_2016-03-31", "render_ver": 1}', encoding="utf-8")

            s2_pair = (rgb_f32, false_f32, s2_valid, 12, "Sentinel-2 L1C", False)
            s1_arr = np.full((2, 32, 32), -10.0, dtype=np.float32)
            s1_arr[1] = -16.0
            s1_rgb, s1_false, s1_valid = _render_s1(s1_arr)
            s1_pair = (s1_rgb, s1_false, s1_valid, 18, "Sentinel-1 SAR")

            fake_ee = type("FakeEE", (), {"Geometry": staticmethod(lambda g: g)})
            with patch("worker.seasonal_imagery.init_gee"), \
                 patch("worker.seasonal_imagery.ee", fake_ee), \
                 patch("worker.seasonal_imagery.aoi_utm_grid", return_value=(560000.0, 1185000.0, 32, 32, tf)), \
                 patch("worker.seasonal_imagery._fetch_s2_pair", return_value=s2_pair) as mock_s2, \
                 patch("worker.seasonal_imagery._fetch_s1_pair", return_value=s1_pair) as mock_s1:
                meta = build_seasonal_imagery("2016-01-01", "2016-03-31", str(tdir), force=False)
                self.assertEqual(meta["render_ver"], IMAGERY_RENDER_VER)
                self.assertEqual(meta["sensor"], "Sentinel-2 L1C")
                self.assertEqual(mock_s2.call_count, 1)

                # Calling again uses ready v2 cache without calling GEE
                meta_cached = build_seasonal_imagery("2016-01-01", "2016-03-31", str(tdir), force=False)
                self.assertEqual(meta_cached["render_ver"], IMAGERY_RENDER_VER)
                self.assertEqual(mock_s2.call_count, 1)

                # Explicit radar S1 mode builds key suffixed with _s1
                meta_s1 = build_seasonal_imagery("2024-08-01", "2024-11-30", str(tdir), sensor_mode="s1")
                self.assertTrue(meta_s1["key"].endswith("_s1"))
                self.assertEqual(meta_s1["sensor"], "Sentinel-1 SAR")
                self.assertEqual(mock_s1.call_count, 1)

        # 4) Sparse 2016 L2A (sr_n=1) vs rich L1C (l1c_n=12) prefers L1C + DOS1 multi-scene median
        class _FakeS2Img:
            def select(self, *_a):
                return self

            def updateMask(self, *_a):
                return self

            def bitwiseAnd(self, *_a):
                return self

            def eq(self, *_a):
                return self

            def And(self, *_a):
                return self

        class _FakeS2Col:
            def __init__(self, n, filtered_n=None):
                self._n = n
                self._fn = filtered_n if filtered_n is not None else n

            def filterBounds(self, _g):
                return self

            def filterDate(self, _s, _e):
                return self

            def filter(self, _f):
                return _FakeS2Col(self._fn, self._fn)

            def map(self, _fn):
                return self

            def linkCollection(self, _cs, _bands):
                return self

            def sort(self, *_a):
                return self

            def limit(self, _k):
                return self

            def first(self):
                return _FakeS2Img()

            def mosaic(self):
                return _FakeS2Img()

            def qualityMosaic(self, *_a):
                return _FakeS2Img()

            def median(self):
                return _FakeS2Img()

            def select(self, *_a):
                return self

            def size(self):
                return type("_Sz", (), {"getInfo": lambda s: self._n})()

        fake_ee_s2 = type("FakeEES2", (), {
            "ImageCollection": staticmethod(
                lambda cid: _FakeS2Col(1, 1) if "S2_SR" in cid else (_FakeS2Col(0, 0) if "CLOUD_SCORE" in cid else _FakeS2Col(12, 9))
            ),
            "Image": staticmethod(lambda x: x),
            "Filter": type("FakeFilter", (), {
                "lt": staticmethod(lambda *a: a),
                "eq": staticmethod(lambda *a: a),
                "notNull": staticmethod(lambda *a: a),
            })(),
        })
        arr_rich = np.full((4, 16, 16), 950.0, dtype=np.float32)
        with patch("worker.seasonal_imagery.ee", fake_ee_s2), \
             patch("worker.seasonal_imagery.download_composite_array", return_value=arr_rich):
            _r, _f, _v, used_n, used_sensor, _sr = _fetch_s2_pair({}, "2016-01-01", "2016-04-01", 0.0, 0.0, 16, 16)
            self.assertEqual(used_sensor, "Sentinel-2 L1C")
            self.assertGreaterEqual(used_n, 1)

    def test_postprocess_physical_4class_separates_dry_sedge_water_and_dike(self):
        from worker.physical_features import compute_physical_bands_from_arrays, postprocess_physical_4class

        H, W = 40, 40
        inside_aoi = np.ones((H, W), dtype=bool)
        d_arr = np.zeros((5, H, W), dtype=np.float32)
        f_arr = np.zeros((5, H, W), dtype=np.float32)
        s1_d = np.full((2, H, W), -11.0, dtype=np.float32)
        s1_d[1] = -18.5
        s1_f = np.full((2, H, W), -10.5, dtype=np.float32)
        s1_f[1] = -18.5

        # Background: seasonal dry sedge / wetland grass in interior (NDVI_d ~ 0.25, MNDWI_d ~ -0.60, NDVI_f ~ 0.54)
        d_arr[0], d_arr[1], d_arr[2], d_arr[3], d_arr[4] = 750.0, 920.0, 1200.0, 2000.0, 3680.0
        f_arr[1], f_arr[2], f_arr[3], f_arr[4] = 800.0, 700.0, 2350.0, 1400.0

        # Vertical water canal at cols 4..6 (MNDWI_d ~ 0.05)
        d_arr[1, 5:35, 4:7] = 950.0
        d_arr[2, 5:35, 4:7] = 850.0
        d_arr[3, 5:35, 4:7] = 750.0
        d_arr[4, 5:35, 4:7] = 860.0
        s1_d[0, 5:35, 4:7] = -17.0

        # Adjacent bright embankment dike at col 7 (next to canal, BSI > 0.20, B4 = 1250)
        d_arr[0, 5:35, 7] = 1000.0
        d_arr[1, 5:35, 7] = 1100.0
        d_arr[2, 5:35, 7] = 1350.0
        d_arr[3, 5:35, 7] = 1800.0
        d_arr[4, 5:35, 7] = 3500.0
        f_arr[2, 5:35, 7] = 1200.0
        f_arr[3, 5:35, 7] = 1600.0

        raw = compute_physical_bands_from_arrays(d_arr, f_arr, s1_d, s1_f, np.ones((H, W), dtype=bool), inside_aoi)
        # Simulate model mistakenly predicting interior sedge (rows 15..25, cols 20..30) and dike (col 7) as Class 4
        p_ens = np.zeros((4, H, W), dtype=np.float32)
        p_ens[1] = 0.85  # default Grass
        p_ens[1, 15:25, 20:30] = 0.10
        p_ens[3, 15:25, 20:30] = 0.90  # Interior sedge wrongly predicted as Class 4
        p_ens[1, 5:35, 7] = 0.10
        p_ens[3, 5:35, 7] = 0.90       # True dike near canal as Class 4

        out, stats = postprocess_physical_4class((1 + np.argmax(p_ens, axis=0)).astype(np.uint8), p_ens, raw, inside_aoi)
        # Interior dry sedge must become Class 2 (Wetland Grass), NOT stay 4 or turn 3 (Water)
        self.assertTrue(np.all(out[16:24, 21:29] == 2))
        self.assertGreaterEqual(stats["interior_purple_to_grass"], 50)
        # Canal must be Class 3 (Water)
        self.assertTrue(np.all(out[10:30, 4:7] == 3))
        # Adjacent dike col 7 must stay Class 4 (Bare/Dike)
        self.assertTrue(np.all(out[10:30, 7] == 4))


if __name__ == "__main__":
    unittest.main()
