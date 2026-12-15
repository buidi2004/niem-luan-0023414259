import io
import json
import tempfile
import unittest
import zipfile
from datetime import date
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from fastapi import HTTPException
from shapely.geometry import Polygon

from pydantic import ValidationError

from app.api.routes import (
    ActiveOverlayRequest,
    AutoClusterRequest,
    ImageryRequest,
    InspectLabelRequest,
    MagicWandRequest,
    PredictRequest,
    PrelabelRequest,
    PreflightRequest,
    _clean_web_label_collection_with_stats,
    _compute_landcover_delta,
    _normalize_web_label_collection,
    _read_model_metrics,
    _validate_aoi_geometry,
    auto_cluster_web_labels,
    build_imagery,
    cancel_unet_retrain,
    create_prediction_task,
    delete_web_labels,
    generate_active_learning_overlay,
    get_active_retrain_job,
    get_active_learning_overlay_image,
    get_imagery_png,
    get_s2_reference_image,
    get_s2_reference_meta,
    get_system_status,
    get_task_result_bundle,
    get_task_result_file,
    get_unet_retrain_status,
    get_web_train_stats,
    inspect_web_label,
    list_cached_imagery,
    magic_wand_web_label,
    prelabel_viewport_labels,
    preflight_predict_scenes,
    rasterize_web_labels,
    rollback_model_checkpoint,
    sanitize_web_labels,
)
from app.core.config import settings


class TestBackendAPI(unittest.TestCase):
    def test_result_file_whitelist_and_lookup(self):
        tid = uuid4()
        with self.assertRaises(HTTPException) as ctx:
            get_task_result_file(tid, "secrets.json")
        self.assertEqual(ctx.exception.status_code, 404)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "outputs" / str(tid)
            out_dir.mkdir(parents=True)
            geojson_file = out_dir / "density.geojson"
            geojson_file.write_text('{"type":"FeatureCollection","features":[]}', encoding="utf-8")

            with patch.object(settings, "DATA_DIR", tmp):
                resp = get_task_result_file(tid, "density.geojson")
                self.assertEqual(resp.path, str(geojson_file))
                self.assertEqual(resp.media_type, "application/geo+json")

                with self.assertRaises(HTTPException) as missing:
                    get_task_result_file(tid, "classification.tif")
                self.assertEqual(missing.exception.status_code, 404)

    def test_predict_rejects_invalid_date_and_non_polygon(self):
        payload_bad_dates = PredictRequest(
            aoi_geojson={
                "type": "Polygon",
                "coordinates": [[[105.5, 10.7], [105.52, 10.7], [105.52, 10.72], [105.5, 10.72], [105.5, 10.7]]],
            },
            start_date=date(2025, 4, 1),
            end_date=date(2025, 1, 1),
        )
        with self.assertRaises(HTTPException) as ctx:
            create_prediction_task(payload_bad_dates, db=None)
        self.assertEqual(ctx.exception.status_code, 400)

        payload_point = PredictRequest(
            aoi_geojson={"type": "Point", "coordinates": [105.55, 10.71]},
            start_date=date(2025, 1, 1),
            end_date=date(2025, 2, 1),
        )
        with self.assertRaises(HTTPException) as ctx_pt:
            create_prediction_task(payload_point, db=None)
        self.assertEqual(ctx_pt.exception.status_code, 400)

    def test_validate_aoi_geometry_rejects_bowtie_and_tiny_or_huge(self):
        bowtie = Polygon([(105.5, 10.7), (105.52, 10.72), (105.52, 10.7), (105.5, 10.72), (105.5, 10.7)])
        with self.assertRaises(HTTPException) as ctx_bw:
            _validate_aoi_geometry(bowtie)
        self.assertEqual(ctx_bw.exception.status_code, 400)

        tiny = Polygon([(105.5, 10.7), (105.5001, 10.7), (105.5001, 10.7001), (105.5, 10.7001), (105.5, 10.7)])
        with self.assertRaises(HTTPException) as ctx_tiny:
            _validate_aoi_geometry(tiny)
        self.assertEqual(ctx_tiny.exception.status_code, 400)

        huge = Polygon([(104.0, 9.0), (107.0, 9.0), (107.0, 12.0), (104.0, 12.0), (104.0, 9.0)])
        with self.assertRaises(HTTPException) as ctx_huge:
            _validate_aoi_geometry(huge)
        self.assertEqual(ctx_huge.exception.status_code, 400)

    def test_model_mode_metrics_reader_and_landcover_delta(self):
        with self.assertRaises(ValidationError):
            PredictRequest(
                aoi_geojson={
                    "type": "Polygon",
                    "coordinates": [[[105.5, 10.7], [105.52, 10.7], [105.52, 10.72], [105.5, 10.72], [105.5, 10.7]]],
                },
                start_date=date(2025, 1, 1),
                end_date=date(2025, 3, 31),
                model_mode="invalid",
            )

        delta = _compute_landcover_delta(
            {"landcover_ha": {"Rừng tràm": 120.5, "Mặt nước": 15.0}},
            {"landcover_ha": {"Rừng tràm": 130.0, "Sen / Súng / Thủy sinh": 8.0}},
        )
        self.assertEqual(delta["Rừng tràm"]["delta_ha"], 9.5)
        self.assertEqual(delta["Mặt nước"]["delta_ha"], -15.0)
        self.assertEqual(delta["Sen / Súng / Thủy sinh"]["delta_ha"], 8.0)

        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "unet_resnet34.pt"
            metrics = Path(tmp) / "unet_resnet34.metrics.json"
            metrics.write_text(
                '{"encoder":"resnet34","precision":"float16","epochs":35,"best_val_miou":0.8363,"history":[{"val_miou":0.8363,"val_f1":0.8978}]}',
                encoding="utf-8",
            )
            parsed = _read_model_metrics(weights)
            self.assertEqual(parsed["best_val_miou"], 0.8363)
            self.assertEqual(parsed["best_val_f1"], 0.8978)

    def test_web_label_validation_and_rasterize_dispatch(self):
        with self.assertRaises(HTTPException):
            _normalize_web_label_collection({"type": "FeatureCollection", "features": []})
        with self.assertRaises(HTTPException):
            _normalize_web_label_collection(
                {
                    "type": "FeatureCollection",
                    "features": [
                        {
                            "type": "Feature",
                            "properties": {"class_id": 9},
                            "geometry": {
                                "type": "Polygon",
                                "coordinates": [[[105.5, 10.7], [105.51, 10.7], [105.51, 10.71], [105.5, 10.71], [105.5, 10.7]]],
                            },
                        }
                    ],
                }
            )

        valid_fc = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"class_id": "1"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[105.52, 10.70], [105.53, 10.70], [105.53, 10.71], [105.52, 10.71], [105.52, 10.70]]],
                    },
                }
            ],
        }
        cleaned = _normalize_web_label_collection(valid_fc)
        self.assertEqual(cleaned["features"][0]["properties"]["class_id"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            class _FakeRes:
                def get(self, timeout=45):
                    return {
                        "status": "Success",
                        "mask_path": f"{tmp}/train/masks/mask_2025.tif",
                        "polygons": 1,
                        "outside_bounds": 0,
                        "tiles_written": 1,
                        "class_pixels": {"1:Rừng tràm": 100},
                        "warnings": ["Đa giác #1: lệch ảnh nền"],
                    }

            with patch.object(settings, "DATA_DIR", tmp), patch(
                "app.api.routes.celery_client.send_task", return_value=_FakeRes()
            ) as mock_send:
                resp = rasterize_web_labels(valid_fc)
                self.assertEqual(resp["status"], "Success")
                self.assertEqual(resp["tiles_written"], 1)
                self.assertEqual(resp["warnings"], ["Đa giác #1: lệch ảnh nền"])
                self.assertTrue((Path(tmp) / "processed" / "web_labels.geojson").is_file())
                mock_send.assert_called_once()

                res_del = delete_web_labels()
                self.assertTrue(res_del["cleared"])
                self.assertFalse((Path(tmp) / "processed" / "web_labels.geojson").is_file())

    def test_s2_reference_endpoints(self):
        with self.assertRaises(HTTPException) as ctx:
            get_s2_reference_image("invalid")
        self.assertEqual(ctx.exception.status_code, 404)

        with tempfile.TemporaryDirectory() as tmp:
            proc_dir = Path(tmp) / "processed"
            proc_dir.mkdir(parents=True, exist_ok=True)
            (proc_dir / "ref_s2_2025_rgb.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            (proc_dir / "ref_s2_2025_false.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            (proc_dir / "ref_s2_2025_bounds.json").write_text('{"bounds": [105.4, 10.6, 105.6, 10.8]}', encoding="utf-8")

            with patch.object(settings, "DATA_DIR", tmp):
                meta = get_s2_reference_meta()
                self.assertEqual(meta["bounds"], [105.4, 10.6, 105.6, 10.8])
                self.assertEqual(meta["rgb_url"], "/api/labels/reference/rgb?season=dry")
                self.assertEqual(meta["false_url"], "/api/labels/reference/false?season=dry")

                img_resp = get_s2_reference_image("rgb")
                self.assertTrue(Path(img_resp.path).name == "ref_s2_2025_rgb.png")

    def test_prelabel_and_magic_wand_endpoints(self):
        with self.assertRaises(HTTPException) as ctx:
            prelabel_viewport_labels(PrelabelRequest(bounds=[105.6, 10.6, 105.5, 10.7]))
        self.assertEqual(ctx.exception.status_code, 400)

        class _FakePrelabelRes:
            def get(self, timeout=45):
                return {"status": "Success", "features": [{"type": "Feature"}], "count": 1, "model": "unet", "class_counts": {"Rừng tràm": 1}}

        with patch("app.api.routes.celery_client.send_task", return_value=_FakePrelabelRes()) as mock_pre:
            pre = prelabel_viewport_labels(PrelabelRequest(bounds=[105.5, 10.68, 105.56, 10.72], min_area_m2=400.0))
            self.assertEqual(pre["count"], 1)
            mock_pre.assert_called_once()

        with patch("app.api.routes.run_fast_magic_wand", return_value={"type": "Feature", "properties": {"class_id": 3, "area_m2": 1200.0}, "geometry": {"type": "Polygon", "coordinates": []}}) as mock_wand:
            wand = magic_wand_web_label(MagicWandRequest(lng=105.55, lat=10.71, class_id=3, tolerance=16))
            self.assertEqual(wand["properties"]["area_m2"], 1200.0)
            mock_wand.assert_called_once()

    def test_train_kill_switch_and_websocket_route(self):
        import asyncio
        from app.api.routes import get_unet_retrain_status, ws_unet_retrain_stream

        class _FakeRedisSync:
            def __init__(self):
                self.kv = {}
                self.published = []

            def setex(self, k, _ttl, v):
                self.kv[k] = v

            def get(self, k):
                return self.kv.get(k)

            def publish(self, ch, msg):
                self.published.append((ch, msg))

        fake_r = _FakeRedisSync()
        with patch("app.api.routes.redis.from_url", return_value=fake_r):
            res = cancel_unet_retrain("job-123")
            self.assertEqual(res["status"], "STOPPING")
            self.assertEqual(fake_r.kv.get("tramchim:train_stop:job-123"), "1")
            self.assertTrue(len(fake_r.published) == 1)
            polled = get_unet_retrain_status("job-123")
            self.assertEqual(polled["status"], "STOPPING")

        class _FakePubSub:
            async def subscribe(self, _ch):
                pass

            async def get_message(self, ignore_subscribe_messages=True, timeout=1.5):
                return None

            async def unsubscribe(self, _ch):
                pass

            async def aclose(self):
                pass

        class _FakeAsyncRedis:
            def pubsub(self):
                return _FakePubSub()

            async def get(self, _k):
                return '{"job_id": "job-123", "status": "SUCCESS", "progress_pct": 100, "history": []}'

            async def aclose(self):
                pass

        class _FakeWS:
            def __init__(self):
                self.accepted = False
                self.sent = []

            async def accept(self):
                self.accepted = True

            async def send_json(self, data):
                self.sent.append(data)

        fake_ws = _FakeWS()
        with patch("app.api.routes.aioredis.from_url", return_value=_FakeAsyncRedis()):
            asyncio.run(ws_unet_retrain_stream(fake_ws, "job-123"))
            self.assertTrue(fake_ws.accepted)
            self.assertEqual(fake_ws.sent[0]["status"], "SUCCESS")
            self.assertEqual(fake_ws.sent[0]["progress_pct"], 100)

    def test_auto_cluster_endpoint(self):
        with self.assertRaises(HTTPException) as ctx:
            auto_cluster_web_labels(AutoClusterRequest(bounds=[105.6, 10.68, 105.5, 10.72]))
        self.assertEqual(ctx.exception.status_code, 400)

        class _FakeClusterRes:
            def get(self, timeout=45):
                return {"type": "FeatureCollection", "status": "Success", "features": [{"type": "Feature"}], "count": 1, "clusters": 5}

        with patch("app.api.routes.celery_client.send_task", return_value=_FakeClusterRes()) as mock_km:
            out = auto_cluster_web_labels(AutoClusterRequest(bounds=[105.52, 10.69, 105.54, 10.71], n_clusters=5))
            self.assertEqual(out["type"], "FeatureCollection")
            self.assertEqual(out["count"], 1)
            mock_km.assert_called_once()

    def test_line_string_normalization_and_inspect_endpoint(self):
        fc = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"class_id": 3, "buffer_m": 5.0},
                    "geometry": {"type": "LineString", "coordinates": [[105.52, 10.70], [105.53, 10.71]]},
                },
                {
                    "type": "Feature",
                    "properties": {"class_id": 4},
                    "geometry": {"type": "LineString", "coordinates": [[105.54, 10.70], [105.55, 10.71]]},
                },
            ],
        }
        cleaned = _normalize_web_label_collection(fc)
        self.assertEqual(len(cleaned["features"]), 2)
        self.assertEqual(cleaned["features"][0]["geometry"]["type"], "LineString")
        self.assertEqual(cleaned["features"][0]["properties"]["buffer_m"], 5.0)
        self.assertEqual(cleaned["features"][1]["properties"]["buffer_m"], 10.0)

        with self.assertRaises(HTTPException) as ctx:
            inspect_web_label(InspectLabelRequest(geometry={"type": "GeometryCollection", "geometries": []}))
        self.assertEqual(ctx.exception.status_code, 400)

        class _FakeInspectRes:
            def get(self, timeout=30):
                return {"status": "Success", "suggested_class_id": 2, "verdict": "match", "suggestions": [{"class_id": 2, "confidence": 82.0}]}

        with patch("app.api.routes.celery_client.send_task", return_value=_FakeInspectRes()) as mock_insp:
            out = inspect_web_label(
                InspectLabelRequest(
                    geometry={"type": "Point", "coordinates": [105.55, 10.71]},
                    buffer_m=15.0,
                    selected_class_id=2,
                )
            )
            self.assertEqual(out["suggested_class_id"], 2)
            mock_insp.assert_called_once()

    def test_web_label_hygiene_and_train_stats_endpoint(self):
        fc = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"class_id": 1},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[
                            [105.5200, 10.7000],
                            [105.5220, 10.7020],
                            [105.5200, 10.7020],
                            [105.5220, 10.7000],
                            [105.5200, 10.7000],
                        ]],
                    },
                },
                {
                    "type": "Feature",
                    "properties": {"class_id": 2},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[
                            [105.53000, 10.70000],
                            [105.53012, 10.70000],
                            [105.53012, 10.70012],
                            [105.53000, 10.70012],
                            [105.53000, 10.70000],
                        ]],
                    },
                },
                {
                    "type": "Feature",
                    "properties": {"class_id": 4},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[
                            [105.54000, 10.70000],
                            [105.54012, 10.70000],
                            [105.54012, 10.70012],
                            [105.54000, 10.70012],
                            [105.54000, 10.70000],
                        ]],
                    },
                },
            ],
        }
        cleaned, stats = _clean_web_label_collection_with_stats(fc)
        self.assertEqual(stats["repaired_geometries"], 1)
        self.assertEqual(stats["dropped_small_polygons"], 1)
        self.assertEqual(len(cleaned["features"]), 2)
        self.assertEqual([f["properties"]["class_id"] for f in cleaned["features"]], [1, 4])

        with tempfile.TemporaryDirectory() as tmp:
            proc_dir = Path(tmp) / "processed"
            proc_dir.mkdir(parents=True)
            cache_payload = {"patches": 4, "imbalanced": True, "warnings": ["Thiếu lớp 4"], "rare_classes": [4]}
            (proc_dir / "train_stats_cache.json").write_text(
                __import__("json").dumps(cache_payload),
                encoding="utf-8",
            )
            with patch.object(settings, "DATA_DIR", tmp):
                cached = get_web_train_stats()
                self.assertEqual(cached["patches"], 4)
                self.assertTrue(cached["imbalanced"])

            class _FakeStatsRes:
                def get(self, timeout=20):
                    return {"patches": 9, "imbalanced": False, "warnings": []}

            with patch.object(settings, "DATA_DIR", tmp):
                (proc_dir / "train_stats_cache.json").unlink()
                with patch("app.api.routes.celery_client.send_task", return_value=_FakeStatsRes()) as mock_ts:
                    fresh = get_web_train_stats()
                    self.assertEqual(fresh["patches"], 9)
                    mock_ts.assert_called_once()

            # Stale cache count mismatch when real train/images + train/masks directories have older mtimes
            t_img = Path(tmp) / "train" / "images"
            t_msk = Path(tmp) / "train" / "masks"
            t_img.mkdir(parents=True)
            t_msk.mkdir(parents=True)
            (t_img / "a.tif").write_bytes(b"0")
            (t_msk / "a.tif").write_bytes(b"0")
            (t_img / "b.tif").write_bytes(b"0")
            (t_msk / "b.tif").write_bytes(b"0")
            (proc_dir / "train_stats_cache.json").write_text(
                __import__("json").dumps({"patches": 1, "web_patches": 0}),
                encoding="utf-8",
            )
            with patch.object(settings, "DATA_DIR", tmp):
                with patch("app.api.routes.celery_client.send_task", return_value=_FakeStatsRes()) as mock_stale:
                    refreshed = get_web_train_stats()
                    self.assertEqual(refreshed["patches"], 9)
                    mock_stale.assert_called_once()

        # Polling status when Redis snapshot lags behind Celery SUCCESS + stopped_early=True -> CANCELLED
        class _FakeSyncRedis:
            def get(self, key):
                return __import__("json").dumps({"job_id": "j1", "status": "RUNNING", "history": []})

        class _FakeCeleryRes:
            state = "SUCCESS"
            result = {"stopped_early": True, "best_val_miou": 0.55, "history": []}

        with (
            patch("app.api.routes.redis.from_url", return_value=_FakeSyncRedis()),
            patch("app.api.routes.celery_client.AsyncResult", return_value=_FakeCeleryRes()),
        ):
            poll_out = get_unet_retrain_status("j1")
            self.assertEqual(poll_out["status"], "CANCELLED")

    def test_preflight_bundle_active_overlay_and_rollback(self):
        aoi = {
            "type": "Polygon",
            "coordinates": [[[105.50, 10.68], [105.54, 10.68], [105.54, 10.72], [105.50, 10.72], [105.50, 10.68]]],
        }
        with self.assertRaises(HTTPException):
            preflight_predict_scenes(
                PreflightRequest(aoi_geojson=aoi, start_date=date(2025, 4, 1), end_date=date(2025, 1, 1))
            )

        class _FakeAsync:
            def __init__(self, data):
                self._data = data

            def get(self, timeout=25):
                return self._data

        with patch(
            "app.api.routes.celery_client.send_task",
            return_value=_FakeAsync({"s2_scenes": 8, "s1_scenes": 4, "flood_season": False, "recommendation": "OK"}),
        ) as mock_pre:
            pf = preflight_predict_scenes(
                PreflightRequest(aoi_geojson=aoi, start_date=date(2025, 1, 1), end_date=date(2025, 3, 31))
            )
            self.assertEqual(pf["s2_scenes"], 8)
            mock_pre.assert_called_once()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tid = uuid4()
            out_dir = tmp_dir / "outputs" / str(tid)
            out_dir.mkdir(parents=True)
            (out_dir / "density.geojson").write_text('{"type":"FeatureCollection","features":[]}', encoding="utf-8")
            (out_dir / "classification.tif").write_bytes(b"FAKE_TIF")

            proc_dir = tmp_dir / "processed"
            proc_dir.mkdir(parents=True)
            (proc_dir / "viewport_uncertainty.png").write_bytes(b"\x89PNG\r\n\x1a\n")

            models_dir = tmp_dir / "models"
            models_dir.mkdir(parents=True)
            wt = models_dir / "unet.pt"
            wt.write_bytes(b"pt")
            wt.with_name(wt.name + ".bak").write_bytes(b"pt_bak")
            wt.with_suffix(".metrics.json").write_text(
                json.dumps({"best_val_miou": 0.78, "encoder": "efficientnet-b0", "per_class_iou": {"1": 0.85}}),
                encoding="utf-8",
            )
            Path(str(wt.with_suffix(".metrics.json")) + ".bak").write_text(
                json.dumps({"best_val_miou": 0.74, "encoder": "resnet34", "epochs": 15}),
                encoding="utf-8",
            )

            class _FakeQuery:
                def count(self):
                    return 3

            class _FakeDb:
                def query(self, _model):
                    return _FakeQuery()

            with (
                patch.object(settings, "DATA_DIR", tmp),
                patch.object(settings, "MODEL_WEIGHTS_PATH", str(wt)),
                patch("app.api.routes.celery_client.control.ping", return_value=[]),
            ):
                zip_resp = get_task_result_bundle(tid)
                self.assertEqual(zip_resp.media_type, "application/zip")
                with zipfile.ZipFile(io.BytesIO(zip_resp.body), "r") as zf:
                    names = set(zf.namelist())
                    self.assertIn("density.geojson", names)
                    self.assertIn("classification.tif", names)
                    self.assertIn("classification.qml", names)
                    self.assertIn("paletted", zf.read("classification.qml").decode("utf-8"))

                sys_stat = get_system_status(db=_FakeDb())
                self.assertTrue(sys_stat["can_rollback"])
                self.assertEqual(sys_stat["active_model"], "unet_efficientnet-b0")
                self.assertEqual(sys_stat["model_metrics"]["per_class_iou"]["1"], 0.85)
                self.assertEqual(sys_stat["backup_metrics"]["best_val_miou"], 0.74)

                class _ActiveRedis:
                    def get(self, key):
                        if key == "tramchim:active_train_job":
                            return "job-active-1"
                        if key == "tramchim:train_state:job-active-1":
                            return json.dumps({"job_id": "job-active-1", "status": "RUNNING", "progress_pct": 45, "epoch_seconds": 3.2})
                        return None

                class _FakeRunRes:
                    state = "PROGRESS"
                    result = None

                with (
                    patch("app.api.routes.redis.from_url", return_value=_ActiveRedis()),
                    patch("app.api.routes.celery_client.AsyncResult", return_value=_FakeRunRes()),
                ):
                    act = get_active_retrain_job()
                    self.assertTrue(act["active"])
                    self.assertEqual(act["job_id"], "job-active-1")
                    self.assertEqual(act["epoch_seconds"], 3.2)

                with (
                    patch("app.api.routes.redis.from_url", side_effect=RuntimeError("offline")),
                    patch("app.api.routes.celery_client.control.inspect", side_effect=RuntimeError("offline")),
                ):
                    idle = get_active_retrain_job()
                    self.assertFalse(idle["active"])
                    self.assertIsNone(idle["job_id"])

                with self.assertRaises(HTTPException):
                    generate_active_learning_overlay(ActiveOverlayRequest(bounds=[105.6, 10.7, 105.5, 10.75]))

                with patch(
                    "app.api.routes.celery_client.send_task",
                    return_value=_FakeAsync({"status": "Success", "mean_confidence_pct": 81.2, "hotspots": []}),
                ):
                    al_res = generate_active_learning_overlay(ActiveOverlayRequest(bounds=[105.5, 10.7, 105.53, 10.73]))
                    self.assertEqual(al_res["mean_confidence_pct"], 81.2)

                with self.assertRaises(HTTPException):
                    get_active_learning_overlay_image("bad_kind")
                png_resp = get_active_learning_overlay_image("uncertainty")
                self.assertEqual(png_resp.media_type, "image/png")

                with patch(
                    "app.api.routes.celery_client.send_task",
                    return_value=_FakeAsync({"restored": True, "weights_path": str(wt)}),
                ):
                    rb = rollback_model_checkpoint()
                    self.assertTrue(rb["restored"])
                    self.assertEqual(rb["model_metrics"]["best_val_miou"], 0.78)

    def test_sanitize_web_labels_standardization_dedup_overlap_and_oob(self):
        from shapely.geometry import shape as shp_shape

        fc = {
            "type": "FeatureCollection",
            "features": [
                # 1) Legacy alias property 'label': 'Rừng tràm' + 3D Z coords
                {
                    "type": "Feature",
                    "properties": {"label": "Rừng tràm", "source": "import"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[
                            [105.510, 10.700, 12.0],
                            [105.514, 10.700, 12.0],
                            [105.514, 10.704, 12.0],
                            [105.510, 10.704, 12.0],
                            [105.510, 10.700, 12.0],
                        ]],
                    },
                },
                # 2) Near-duplicate of #1 (same class 1 via 'class' key) -> deduplicated
                {
                    "type": "Feature",
                    "properties": {"class": "1"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[
                            [105.5101, 10.7001],
                            [105.514, 10.7001],
                            [105.514, 10.704],
                            [105.5101, 10.704],
                            [105.5101, 10.7001],
                        ]],
                    },
                },
                # 3) Higher priority class 5 ('Mặt nước') overlapping #1 -> carves out #1
                {
                    "type": "Feature",
                    "properties": {"class_name": "Mặt nước"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[
                            [105.512, 10.700],
                            [105.516, 10.700],
                            [105.516, 10.704],
                            [105.512, 10.704],
                            [105.512, 10.700],
                        ]],
                    },
                },
                # 4) Out of Tram Chim bounds -> dropped
                {
                    "type": "Feature",
                    "properties": {"class_id": 2},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[
                            [106.50, 11.50],
                            [106.51, 11.50],
                            [106.51, 11.51],
                            [106.50, 11.51],
                            [106.50, 11.50],
                        ]],
                    },
                },
                # 5) Tiny < 400 m² non-class-7 sliver -> dropped
                {
                    "type": "Feature",
                    "properties": {"class_id": 2},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[
                            [105.53000, 10.71000],
                            [105.53010, 10.71000],
                            [105.53010, 10.71010],
                            [105.53000, 10.71010],
                            [105.53000, 10.71000],
                        ]],
                    },
                },
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(settings, "DATA_DIR", tmp):
                res = sanitize_web_labels(fc)

        self.assertEqual(res["features_before"], 5)
        self.assertEqual(res["features_after"], 2)
        self.assertEqual(res["deduplicated_polygons"], 1)
        self.assertEqual(res["dropped_out_of_bounds"], 1)
        self.assertEqual(res["dropped_small_polygons"], 1)
        self.assertGreaterEqual(res["resolved_overlaps"], 1)
        self.assertGreaterEqual(res["normalized_classes"], 3)

        out_feats = res["geojson"]["features"]
        g1 = shp_shape(next(f["geometry"] for f in out_feats if f["properties"]["class_id"] == 1))
        g3 = shp_shape(next(f["geometry"] for f in out_feats if f["properties"]["class_id"] == 3))
        self.assertFalse(g1.has_z)
        self.assertLess(g1.intersection(g3).area, 1e-11)

    def test_seasonal_imagery_validation_v2_cache_and_sensor_mode(self):
        with self.assertRaises(ValidationError):
            ImageryRequest(start_date=date(2024, 1, 1), end_date=date(2024, 3, 31), sensor_mode="bad")

        with self.assertRaises(HTTPException) as bad_dates:
            build_imagery(ImageryRequest(start_date=date(2024, 4, 1), end_date=date(2024, 1, 1)))
        self.assertEqual(bad_dates.exception.status_code, 400)

        with self.assertRaises(HTTPException) as pre_s2:
            build_imagery(ImageryRequest(start_date=date(2015, 1, 1), end_date=date(2015, 6, 1)))
        self.assertEqual(pre_s2.exception.status_code, 400)

        with self.assertRaises(HTTPException) as too_long:
            build_imagery(ImageryRequest(start_date=date(2020, 1, 1), end_date=date(2022, 1, 1)))
        self.assertEqual(too_long.exception.status_code, 400)

        with tempfile.TemporaryDirectory() as tmp:
            img_dir = Path(tmp) / "processed" / "imagery"
            img_dir.mkdir(parents=True)

            # v1 blurry cache must automatically re-dispatch instead of returning stale v1
            k_v1 = "2016-01-01_2016-03-31"
            (img_dir / f"{k_v1}_rgb.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            (img_dir / f"{k_v1}_false.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            (img_dir / f"{k_v1}.json").write_text('{"key": "2016-01-01_2016-03-31", "render_ver": 1}', encoding="utf-8")

            # crisp cache (including _s1 suffix) must be returned immediately
            k_v2 = "2024-08-01_2024-11-30_s1"
            (img_dir / f"{k_v2}_rgb.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            (img_dir / f"{k_v2}_false.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            (img_dir / f"{k_v2}.json").write_text(
                '{"key": "2024-08-01_2024-11-30_s1", "sensor": "Sentinel-1 SAR", "render_ver": 8}',
                encoding="utf-8",
            )

            class _FakeQueued:
                id = "job-img-2016"

            with patch.object(settings, "DATA_DIR", tmp), patch(
                "app.api.routes.celery_client.send_task", return_value=_FakeQueued()
            ) as mock_send:
                pending = build_imagery(ImageryRequest(start_date=date(2016, 1, 1), end_date=date(2016, 3, 31)))
                self.assertEqual(pending["state"], "pending")
                self.assertEqual(pending["job_id"], "job-img-2016")
                mock_send.assert_called_once()

                ready = build_imagery(
                    ImageryRequest(start_date=date(2024, 8, 1), end_date=date(2024, 11, 30), sensor_mode="s1")
                )
                self.assertEqual(ready["state"], "ready")
                self.assertEqual(ready["key"], k_v2)
                self.assertIn(f"/api/imagery/{k_v2}/rgb.png?v=8_", ready["rgb_url"])
                mock_send.assert_called_once()

                idx = list_cached_imagery()
                self.assertEqual({it["key"] for it in idx["items"]}, {k_v1, k_v2})

                png_resp = get_imagery_png(k_v2, "false")
                self.assertEqual(png_resp.media_type, "image/png")

                with self.assertRaises(HTTPException):
                    get_imagery_png("../etc/passwd", "rgb")
                with self.assertRaises(HTTPException):
                    get_imagery_png(k_v2, "ndvi")

    def test_split_test_lock_rejects_non_gps_writes(self):
        from app.api.routes import _sanitize_web_label_collection

        fc = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"class_id": 1, "split": "test", "label_source": "pseudo"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [105.55, 10.71],
                                [105.555, 10.71],
                                [105.555, 10.715],
                                [105.55, 10.715],
                                [105.55, 10.71],
                            ]
                        ],
                    },
                }
            ],
        }
        with self.assertRaises(HTTPException) as ctx:
            _sanitize_web_label_collection(fc)
        self.assertEqual(ctx.exception.status_code, 403)


if __name__ == "__main__":
    unittest.main()
