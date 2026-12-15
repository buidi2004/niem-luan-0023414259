import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import albumentations as A
import numpy as np
import rasterio
import torch
from rasterio.transform import Affine

from training.dataset import SentinelDataset, get_atmospheric_transforms, get_train_transforms
from training.prepare_data import (
    export_mask_overlay_png,
    export_s2_reference_overlays,
    tile_image_and_mask,
    write_false_color_tiff_qml,
    write_qgis_label_gpkg,
    write_qgis_project,
)
from training.train_unet import (
    _compute_class_weights,
    _spatial_group_key,
    _split_train_val_indices,
    analyze_mask_class_balance,
    train_unet,
)
from worker.inference import prepare_s2_model_input


class TestTrainingPipeline(unittest.TestCase):
    def test_dataset_augmentations_preserve_ndvi_and_bright_reflectance(self):
        spatial_tfms = get_train_transforms()
        spectral_tfms = get_atmospheric_transforms()

        self.assertTrue(any(isinstance(t, A.GridDistortion) and t.p == 0.2 for t in spatial_tfms.transforms))
        self.assertTrue(
            any(isinstance(t, A.RandomBrightnessContrast) and t.p == 0.2 for t in spectral_tfms.transforms)
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            img_path = tmp_dir / "img.tif"
            msk_path = tmp_dir / "msk.tif"

            transform = Affine(10, 0, 553500, 0, -10, 1184500)
            img = np.zeros((6, 256, 256), dtype=np.float32)
            img[:5, :, :] = 12500.0  # 1.25 after / 10000 normalization (> 1.0)
            img[5, :, :] = -0.45  # Negative water NDVI
            msk = np.ones((256, 256), dtype=np.uint8)

            with rasterio.open(
                img_path, "w", driver="GTiff", height=256, width=256, count=6,
                dtype="float32", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(img)

            with rasterio.open(
                msk_path, "w", driver="GTiff", height=256, width=256, count=1,
                dtype="uint8", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(msk, 1)

            ds = SentinelDataset([str(img_path)], [str(msk_path)], patch_size=256, stride=256, augment=True)
            ds.transforms = A.Compose(
                [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5), A.GridDistortion(p=1.0)]
            )
            ds.atmospheric_transforms = A.Compose(
                [A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, brightness_by_max=False, p=1.0)]
            )

            aug_img, _ = ds.get_item(0, augment=True)
            self.assertLess(float(aug_img[5].min()), -0.1)
            self.assertGreater(float(aug_img[:5].max()), 1.0)

            clean_img, clean_msk = ds.get_item(0, augment=False)
            self.assertAlmostEqual(float(clean_img[5, 0, 0]), -0.45, places=4)
            self.assertAlmostEqual(float(clean_img[0, 0, 0]), 1.25, places=4)
            self.assertEqual(int(clean_msk[0, 0]), 1)

    def test_train_unet_smoke_amp_and_onecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            img_path = tmp_dir / "scene.tif"
            msk_path = tmp_dir / "mask.tif"
            out_weights = tmp_dir / "weights.pt"

            transform = Affine(10, 0, 553500, 0, -10, 1184500)
            rng = np.random.default_rng(7)
            img = rng.uniform(500.0, 4000.0, size=(6, 512, 512)).astype(np.float32)
            img[5] = rng.uniform(-0.6, 0.8, size=(512, 512)).astype(np.float32)

            msk = np.zeros((512, 512), dtype=np.uint8)
            msk[20:240, 20:240] = 1
            msk[260:480, 260:480] = 2
            msk[20:240, 260:480] = 5

            with rasterio.open(
                img_path, "w", driver="GTiff", height=512, width=512, count=6,
                dtype="float32", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(img)

            with rasterio.open(
                msk_path, "w", driver="GTiff", height=512, width=512, count=1,
                dtype="uint8", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(msk, 1)

            summary = train_unet(
                image_paths=[str(img_path)],
                mask_paths=[str(msk_path)],
                out_weights=str(out_weights),
                encoder_name="resnet34",
                epochs=2,
                batch_size=2,
                accum_steps=3,
                amp_mode="auto",
                lr=1e-3,
                patch_size=256,
                stride=128,
            )

            self.assertTrue(out_weights.is_file())
            self.assertTrue(out_weights.with_suffix(".metrics.json").is_file())
            self.assertEqual(summary["scheduler"], "OneCycleLR")
            self.assertEqual(len(summary["history"]), 2)
            self.assertEqual(summary["fused_optimizer"], torch.cuda.is_available())
            self.assertEqual(summary["pin_memory"], torch.cuda.is_available())
            for ep in summary["history"]:
                self.assertTrue(np.isfinite(ep["train_loss"]))
                self.assertTrue(np.isfinite(ep["val_loss"]))
                self.assertGreaterEqual(ep["val_miou"], 0.0)

            epoch_events = []
            warm_summary = train_unet(
                image_paths=[str(img_path)],
                mask_paths=[str(msk_path)],
                out_weights=str(out_weights),
                encoder_name="resnet34",
                epochs=1,
                batch_size=2,
                accum_steps=1,
                amp_mode="auto",
                lr=3e-4,
                patch_size=256,
                stride=128,
                init_weights_path=str(out_weights),
                on_epoch_end=lambda ep, tot, st: epoch_events.append((ep, tot, st["val_miou"])),
            )
            self.assertTrue(warm_summary["warm_started"])
            self.assertEqual(len(epoch_events), 1)

    def test_qgis_templates_overlay_and_non_clobbering_tiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            gpkg_path = Path(write_qgis_label_gpkg(str(tmp_dir / "labels.gpkg")))
            qml_path = gpkg_path.with_suffix(".qml")
            fc_qml = Path(write_false_color_tiff_qml(str(tmp_dir / "ref.qml")))
            self.assertTrue(gpkg_path.is_file())
            self.assertTrue(qml_path.is_file())
            self.assertIn("ValueMap", qml_path.read_text(encoding="utf-8"))
            self.assertIn('redBand="4"', fc_qml.read_text(encoding="utf-8"))

            transform = Affine(10, 0, 553500, 0, -10, 1184500)
            img_a = tmp_dir / "scene_dry.tif"
            img_b = tmp_dir / "scene_flood.tif"
            msk = tmp_dir / "msk.tif"
            for p in (img_a, img_b):
                with rasterio.open(
                    p, "w", driver="GTiff", height=256, width=256, count=7,
                    dtype="float32", crs="EPSG:32648", transform=transform
                ) as dst:
                    dst.write(np.full((7, 256, 256), 1200.0, dtype=np.float32))
            with rasterio.open(
                msk, "w", driver="GTiff", height=256, width=256, count=1,
                dtype="uint8", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(np.ones((256, 256), dtype=np.uint8), 1)

            overlay_png = tmp_dir / "overlay.png"
            export_mask_overlay_png(str(img_a), str(msk), str(overlay_png))
            self.assertTrue(overlay_png.is_file())

            out_img = tmp_dir / "train_img"
            out_msk = tmp_dir / "train_msk"
            c1 = tile_image_and_mask(str(img_a), str(msk), str(out_img), str(out_msk), patch_size=256, stride=256)
            c2 = tile_image_and_mask(str(img_b), str(msk), str(out_img), str(out_msk), patch_size=256, stride=256)
            self.assertEqual(c1, 1)
            self.assertEqual(c2, 1)
            self.assertEqual(len(list(out_img.glob("*.tif"))), 2)

            # Verify bottom/right border pixels beyond 256 are covered cleanly when raster is 300x300
            edge_img = tmp_dir / "scene_edge.tif"
            edge_msk = tmp_dir / "msk_edge.tif"
            with rasterio.open(
                edge_img, "w", driver="GTiff", height=300, width=300, count=7,
                dtype="float32", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(np.full((7, 300, 300), 1200.0, dtype=np.float32))
            edge_arr = np.zeros((300, 300), dtype=np.uint8)
            edge_arr[280:295, 280:295] = 6
            with rasterio.open(
                edge_msk, "w", driver="GTiff", height=300, width=300, count=1,
                dtype="uint8", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(edge_arr, 1)
            edge_cnt = tile_image_and_mask(
                str(edge_img), str(edge_msk), str(out_img), str(out_msk),
                patch_size=256, stride=256, min_labeled_ratio=0.0,
            )
            self.assertEqual(edge_cnt, 1)

            self.assertEqual(_spatial_group_key("tramchim_2025_dry_patch_256_512.tif"), "256_512")
            self.assertEqual(_spatial_group_key("tramchim_2024_dry_patch_256_512.tif"), "256_512")

            qgs_path = Path(write_qgis_project(str(img_a), str(gpkg_path), str(tmp_dir / "proj.qgs")))
            self.assertTrue(qgs_path.is_file())
            self.assertIn("<Absolute type=\"bool\">false</Absolute>", qgs_path.read_text(encoding="utf-8"))

    def test_export_s2_reference_overlays_and_web_train_pinning(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ref_img = tmp_dir / "s2_ref.tif"
            ov_dir = tmp_dir / "overlays"
            transform = Affine(10, 0, 553500, 0, -10, 1184500)

            rng = np.random.default_rng(11)
            arr = rng.uniform(400.0, 3200.0, size=(7, 64, 64)).astype(np.float32)
            with rasterio.open(
                ref_img, "w", driver="GTiff", height=64, width=64, count=7,
                dtype="float32", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(arr)

            ov = export_s2_reference_overlays(str(ref_img), str(ov_dir))
            self.assertTrue(Path(ov["rgb_png"]).is_file())
            self.assertTrue(Path(ov["false_png"]).is_file())
            bounds_file = ov_dir / "ref_s2_2025_bounds.json"
            self.assertTrue(bounds_file.is_file())
            meta = json.loads(bounds_file.read_text(encoding="utf-8"))
            self.assertEqual(len(meta["bounds"]), 4)
            self.assertLess(meta["bounds"][0], meta["bounds"][2])

            img_paths = []
            msk_paths = []
            for name in ["patch_01.tif", "patch_02.tif", "patch_03.tif", "patch_04.tif", "patch_05.tif", "web_2025.tif"]:
                ip = tmp_dir / "imgs" / name
                mp = tmp_dir / "msks" / name
                ip.parent.mkdir(parents=True, exist_ok=True)
                mp.parent.mkdir(parents=True, exist_ok=True)
                with rasterio.open(
                    ip, "w", driver="GTiff", height=256, width=256, count=6,
                    dtype="float32", crs="EPSG:32648", transform=transform
                ) as dst:
                    dst.write(np.full((6, 256, 256), 1200.0, dtype=np.float32))
                with rasterio.open(
                    mp, "w", driver="GTiff", height=256, width=256, count=1,
                    dtype="uint8", crs="EPSG:32648", transform=transform
                ) as dst:
                    dst.write(np.ones((256, 256), dtype=np.uint8), 1)
                img_paths.append(str(ip))
                msk_paths.append(str(mp))

            ds = SentinelDataset(img_paths, msk_paths, patch_size=256, stride=256, augment=False)
            train_ds, val_ds = _split_train_val_indices(img_paths, ds)
            web_img_idx = len(img_paths) - 1
            train_img_ids = {ds.coords[i][0] for i in train_ds.indices}
            val_img_ids = {ds.coords[i][0] for i in val_ds.subset.indices}
            self.assertIn(web_img_idx, train_img_ids)
            self.assertNotIn(web_img_idx, val_img_ids)

    def test_focal_tversky_onnx_export_and_kill_switch(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            img_path = tmp_dir / "scene.tif"
            msk_path = tmp_dir / "mask.tif"
            out_weights = tmp_dir / "best.pt"
            out_onnx = tmp_dir / "best.onnx"
            transform = Affine(10, 0, 553500, 0, -10, 1184500)
            rng = np.random.default_rng(19)
            img = rng.uniform(400.0, 3500.0, size=(6, 256, 256)).astype(np.float32)
            img[5] = rng.uniform(-0.4, 0.75, size=(256, 256)).astype(np.float32)
            msk = np.ones((256, 256), dtype=np.uint8)
            msk[60:160, 60:160] = 5
            with rasterio.open(
                img_path, "w", driver="GTiff", height=256, width=256, count=6,
                dtype="float32", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(img)
            with rasterio.open(
                msk_path, "w", driver="GTiff", height=256, width=256, count=1,
                dtype="uint8", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(msk, 1)

            calls = {"n": 0}
            summary = train_unet(
                image_paths=[str(img_path)],
                mask_paths=[str(msk_path)],
                out_weights=str(out_weights),
                export_onnx_path=str(out_onnx),
                epochs=5,
                batch_size=1,
                accum_steps=1,
                patch_size=256,
                stride=256,
                on_epoch_end=lambda ep, tot, st: calls.__setitem__("n", ep),
                should_stop=lambda: calls["n"] >= 1,
            )
            self.assertIn("WeightedCE", summary["loss"])
            self.assertIn("Dice", summary["loss"])
            self.assertTrue(summary["stopped_early"])
            self.assertEqual(summary["completed_epochs"], 1)
            self.assertTrue(out_weights.is_file())
            self.assertTrue(out_onnx.is_file())

    def test_shared_preprocessing_class_balance_and_early_stopping(self):
        rng = np.random.default_rng(42)
        b2 = rng.uniform(300.0, 900.0, size=(16, 16)).astype(np.float32)
        b3 = rng.uniform(400.0, 1200.0, size=(16, 16)).astype(np.float32)
        b4 = rng.uniform(400.0, 1400.0, size=(16, 16)).astype(np.float32)
        b8 = rng.uniform(800.0, 3600.0, size=(16, 16)).astype(np.float32)
        b11 = rng.uniform(500.0, 2000.0, size=(16, 16)).astype(np.float32)
        ndvi = ((b8 - b4) / (b8 + b4 + 1e-6)).astype(np.float32)

        stacked_5 = np.stack([b2, b3, b4, b8, b11], axis=0)
        scrambled_6 = np.stack([b8, b4, b3, b2, ndvi, b11], axis=0)
        out_5 = prepare_s2_model_input(stacked_5, crs="EPSG:32648")
        out_6 = prepare_s2_model_input(
            scrambled_6,
            crs="EPSG:32648",
            band_descriptions=("B8", "B4", "B3", "B2", "NDVI", "B11"),
        )
        np.testing.assert_allclose(out_5, out_6, atol=1e-5)

        with self.assertRaises(ValueError):
            prepare_s2_model_input(stacked_5, crs="EPSG:4326")

        msk_bal = np.ones((256, 256), dtype=np.uint8)
        msk_bal[:10, :20] = 5  # 200 px -> rare class warning
        bal = analyze_mask_class_balance([msk_bal], num_classes=8, min_pixels_warn=400)
        self.assertIn(5, bal["rare_classes"])
        self.assertTrue(bal["imbalanced"])
        self.assertGreaterEqual(len(bal["warnings"]), 2)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            img_path = tmp_dir / "scene_es.tif"
            msk_path = tmp_dir / "mask_es.tif"
            out_weights = tmp_dir / "best_es.pt"
            out_onnx = tmp_dir / "best_es.onnx"
            transform = Affine(10, 0, 553500, 0, -10, 1184500)
            img_es = rng.uniform(400.0, 3200.0, size=(6, 256, 256)).astype(np.float32)
            img_es[5] = np.clip((img_es[3] - img_es[2]) / (img_es[3] + img_es[2] + 1e-6), -1.0, 1.0)
            with rasterio.open(
                img_path, "w", driver="GTiff", height=256, width=256, count=6,
                dtype="float32", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(img_es)
            with rasterio.open(
                msk_path, "w", driver="GTiff", height=256, width=256, count=1,
                dtype="uint8", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(msk_bal, 1)

            with patch("training.train_unet._validate_one_epoch", return_value=(0.45, 0.7, 0.62)):
                summary = train_unet(
                    image_paths=[str(img_path)],
                    mask_paths=[str(msk_path)],
                    out_weights=str(out_weights),
                    export_onnx_path=str(out_onnx),
                    epochs=4,
                    batch_size=1,
                    accum_steps=1,
                    patch_size=256,
                    stride=256,
                    early_stopping_patience=1,
                )
            self.assertFalse(summary["stopped_early"])
            self.assertTrue(summary["early_stopped_patience"])
            self.assertEqual(summary["best_epoch"], 1)
            self.assertEqual(summary["completed_epochs"], 2)
            self.assertTrue(out_weights.is_file())
            self.assertTrue(out_onnx.is_file())

            # tile_image_and_mask preserves band descriptions
            src_desc = ("B2", "B3", "B4", "B8", "B11", "NDVI")
            desc_img = tmp_dir / "desc_src.tif"
            desc_msk = tmp_dir / "desc_msk.tif"
            with rasterio.open(
                desc_img, "w", driver="GTiff", height=256, width=256, count=6,
                dtype="float32", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(img_es)
                dst.descriptions = src_desc
            with rasterio.open(
                desc_msk, "w", driver="GTiff", height=256, width=256, count=1,
                dtype="uint8", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(msk_bal, 1)
            tile_img_dir = tmp_dir / "t_imgs"
            tile_msk_dir = tmp_dir / "t_msks"
            written = tile_image_and_mask(str(desc_img), str(desc_msk), str(tile_img_dir), str(tile_msk_dir))
            self.assertEqual(written, 1)
            cut_tile = next(tile_img_dir.glob("*.tif"))
            with rasterio.open(cut_tile) as tsrc:
                self.assertEqual(tsrc.descriptions, src_desc)

    def test_per_class_iou_real_validation_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            img_path = tmp_dir / "scene_pci.tif"
            msk_path = tmp_dir / "mask_pci.tif"
            out_weights = tmp_dir / "pci.pt"
            transform = Affine(10, 0, 553500, 0, -10, 1184500)
            rng = np.random.default_rng(19)
            img = rng.uniform(500.0, 3400.0, size=(6, 256, 256)).astype(np.float32)
            img[5] = rng.uniform(-0.5, 0.7, size=(256, 256)).astype(np.float32)
            msk = np.full((256, 256), 1, dtype=np.uint8)
            msk[60:140, 60:140] = 2
            msk[160:220, 160:220] = 5
            with rasterio.open(
                img_path, "w", driver="GTiff", height=256, width=256, count=6,
                dtype="float32", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(img)
            with rasterio.open(
                msk_path, "w", driver="GTiff", height=256, width=256, count=1,
                dtype="uint8", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(msk, 1)

            summary = train_unet(
                image_paths=[str(img_path)],
                mask_paths=[str(msk_path)],
                out_weights=str(out_weights),
                encoder_name="resnet34",
                epochs=1,
                batch_size=1,
                accum_steps=1,
                patch_size=256,
                stride=256,
            )
            pci = summary.get("per_class_iou", {})
            self.assertIn("1", pci)
            self.assertIn("2", pci)
            self.assertIn("5", pci)
            for v in pci.values():
                self.assertGreaterEqual(v, 0.0)
                self.assertLessEqual(v, 1.0)
            metrics_payload = json.loads(out_weights.with_suffix(".metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics_payload.get("per_class_iou"), pci)

            ds = SentinelDataset([str(img_path)], [str(msk_path)], patch_size=256, stride=256, augment=False)
            self.assertEqual(ds.masks[0].dtype, np.uint8)
            x_t, y_t = ds.get_item(0, augment=False)
            self.assertEqual(y_t.dtype, torch.int64)
            bal_fast = analyze_mask_class_balance(ds.masks, num_classes=8)
            cw_cached = _compute_class_weights(ds, num_classes=8, class_counts=bal_fast["class_pixels_by_id"])
            cw_scan = _compute_class_weights(ds, num_classes=8)
            self.assertTrue(torch.allclose(cw_cached, cw_scan))
            # Class 5 has fewer pixels than Class 1, so its weight must be strictly higher
            self.assertGreater(float(cw_cached[5]), float(cw_cached[1]))

            # Verify SentinelDataset filters mostly-NoData image patches
            img_nodata = tmp_dir / "scene_nodata.tif"
            msk_nodata = tmp_dir / "mask_nodata.tif"
            big_img = np.zeros((6, 512, 512), dtype=np.float32)
            big_img[:, :256, :256] = img
            big_msk = np.ones((512, 512), dtype=np.uint8)
            with rasterio.open(
                img_nodata, "w", driver="GTiff", height=512, width=512, count=6,
                dtype="float32", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(big_img)
            with rasterio.open(
                msk_nodata, "w", driver="GTiff", height=512, width=512, count=1,
                dtype="uint8", crs="EPSG:32648", transform=transform
            ) as dst:
                dst.write(big_msk, 1)
            ds_filtered = SentinelDataset(
                [str(img_nodata)], [str(msk_nodata)],
                patch_size=256, stride=256, augment=False, min_valid_image_ratio=0.25,
            )
            self.assertEqual(len(ds_filtered), 1)
            self.assertEqual(ds_filtered.filtered_nodata_patches, 3)


if __name__ == "__main__":
    unittest.main()
