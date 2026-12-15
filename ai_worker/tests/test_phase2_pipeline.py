"""Phase 2 automated test suite (8 anti-leakage/correctness tests + scientific eval checks)."""

import tempfile
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.transform import from_origin
from sklearn.metrics import f1_score

from training.dataset import SentinelDataset
from training.eval import (
    apply_temperature_to_logits,
    block_bootstrap_ci,
    fit_temperature_scaling,
    olofsson_area_and_accuracy,
)
from training.spatial_split import (
    IGNORE_INDEX,
    build_split_masks,
    compute_channel_stats,
)
from training.train_rf import train_random_forest
from training.train_unet import _build_combo_loss, build_model
from worker.inference import compute_grid_density, prepare_s2_model_input


def _write_geotiff(path: Path, arr: np.ndarray, transform, crs: str = "EPSG:32648", descriptions=None, nodata=None):
    is_2d = arr.ndim == 2
    count = 1 if is_2d else arr.shape[0]
    h, w = arr.shape[-2], arr.shape[-1]
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=count,
        dtype=str(arr.dtype),
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        if is_2d:
            dst.write(arr, 1)
        else:
            dst.write(arr)
            if descriptions:
                dst.descriptions = tuple(descriptions)


def test_1_crs_transform_shape_alignment():
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tr = from_origin(550000.0, 1190000.0, 10.0, 10.0)
        img = np.ones((6, 64, 64), dtype=np.float32) * 1000.0
        msk = np.ones((64, 64), dtype=np.uint8)
        ip, mp = td_p / "img.tif", td_p / "msk.tif"
        _write_geotiff(ip, img, tr, crs="EPSG:32648")
        _write_geotiff(mp, msk, tr, crs="EPSG:32648", nodata=IGNORE_INDEX)

        with rasterio.open(ip) as s_i, rasterio.open(mp) as s_m:
            assert s_i.crs == s_m.crs
            assert s_i.transform == s_m.transform
            assert (s_i.height, s_i.width) == (s_m.height, s_m.width)

        # Wrong CRS must raise ValueError
        try:
            prepare_s2_model_input(img, crs="EPSG:4326")
            raise AssertionError("Expected ValueError for non-EPSG:32648 CRS")
        except ValueError:
            pass


def test_2_spatial_block_split_and_buffer_zero_leakage():
    h, w = 400, 400
    tr = from_origin(550000.0, 1190000.0, 10.0, 10.0)
    mask = np.ones((h, w), dtype=np.uint8)
    tr_m, va_m, te_m, meta = build_split_masks(
        mask, transform=tr, fold=0, n_folds=5, block_size_m=1000.0, buffer_m=250.0
    )
    tr_lbl = (tr_m >= 1) & (tr_m <= 7)
    va_lbl = (va_m >= 1) & (va_m <= 7)
    te_lbl = (te_m >= 1) & (te_m <= 7)

    assert meta["buffered_pixels_ignored"] > 0
    assert not np.any(tr_lbl & va_lbl)
    assert not np.any(tr_lbl & te_lbl)
    assert not np.any(va_lbl & te_lbl)

    # Verify minimum Euclidean distance >= 250m (25 px) between any train & val/test pixels
    tr_pts = np.argwhere(tr_lbl)[::20] * 10.0
    ev_pts = np.argwhere(va_lbl | te_lbl)[::20] * 10.0
    assert len(tr_pts) > 0 and len(ev_pts) > 0
    d2 = ((tr_pts[:, None, :] - ev_pts[None, :, :]) ** 2).sum(axis=2)
    assert float(np.sqrt(d2.min())) >= 250.0


def test_3_train_only_mean_std_no_val_leakage():
    img = np.zeros((6, 10, 10), dtype=np.float32)
    img[:, :5, :] = 1.0  # train region
    img[:, 5:, :] = 999.0  # val/test extreme region

    tr_mask = np.full((10, 10), IGNORE_INDEX, dtype=np.uint8)
    tr_mask[:5, :] = 1

    mean1, std1 = compute_channel_stats([img], [tr_mask])
    img2 = img.copy()
    img2[:, 5:, :] = -500.0
    mean2, std2 = compute_channel_stats([img2], [tr_mask])

    assert np.allclose(mean1, 1.0)
    assert np.allclose(mean1, mean2)
    assert np.allclose(std1, std2)


def test_4_band_order_consistency_train_vs_inference():
    rng = np.random.default_rng(7)
    canonical = rng.uniform(200.0, 2500.0, size=(6, 64, 64)).astype(np.float32)
    canonical[5] = (canonical[3] - canonical[2]) / (canonical[3] + canonical[2] + 1e-6)
    canon_desc = ("B2", "B3", "B4", "B8", "B11", "NDVI")

    perm = [4, 3, 5, 1, 0, 2]
    permuted = canonical[perm]
    perm_desc = tuple(canon_desc[i] for i in perm)

    x_inf = prepare_s2_model_input(permuted, crs="EPSG:32648", band_descriptions=perm_desc)
    x_ref = prepare_s2_model_input(canonical, crs="EPSG:32648", band_descriptions=canon_desc)
    assert np.allclose(x_inf, x_ref, atol=1e-5)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tr = from_origin(550000.0, 1190000.0, 10.0, 10.0)
        ip, mp = td_p / "perm.tif", td_p / "msk.tif"
        _write_geotiff(ip, permuted, tr, descriptions=perm_desc)
        _write_geotiff(mp, np.ones((64, 64), dtype=np.uint8), tr, nodata=IGNORE_INDEX)
        ds = SentinelDataset([str(ip)], [str(mp)], patch_size=64, stride=64, augment=False)
        x_ds, _ = ds[0]
        assert np.allclose(x_ds.numpy(), x_ref, atol=1e-5)


def test_5_overfit_single_small_batch():
    torch.manual_seed(42)
    model = build_model(encoder_name="resnet34", in_channels=6, classes=8)
    model.train()
    x = torch.randn(2, 6, 64, 64)
    y = torch.ones((2, 64, 64), dtype=torch.long)
    y[:, :32, :] = 1
    y[:, 32:56, :] = 5
    y[:, 56:, :] = IGNORE_INDEX

    loss_fn = _build_combo_loss(class_weights=None)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(12):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0] * 0.6


def test_6_shuffled_labels_drop_f1_to_random():
    from sklearn.ensemble import RandomForestClassifier

    rng = np.random.default_rng(123)
    n = 900
    x = np.vstack([
        rng.normal(0.0, 0.2, (300, 6)),
        rng.normal(3.0, 0.2, (300, 6)),
        rng.normal(-3.0, 0.2, (300, 6)),
    ])
    y = np.array([1] * 300 + [2] * 300 + [5] * 300)
    idx = rng.permutation(n)
    tr, va = idx[:600], idx[600:]

    clf_real = RandomForestClassifier(n_estimators=20, random_state=42).fit(x[tr], y[tr])
    f1_real = f1_score(y[va], clf_real.predict(x[va]), average="macro")

    y_shuf = rng.permutation(y[tr])
    clf_shuf = RandomForestClassifier(n_estimators=20, random_state=42).fit(x[tr], y_shuf)
    f1_shuf = f1_score(y[va], clf_shuf.predict(x[va]), average="macro")

    assert f1_real >= 0.90
    assert f1_shuf <= 0.45


def test_7_coverage_density_100m_known_answer():
    # 20x20 pixels at 10m = 2x2 grid cells of 100m x 100m (each cell = 10x10 = 100 px)
    tr = from_origin(550000.0, 1190000.0, 10.0, 10.0)
    mask = np.full((20, 20), 2, dtype=np.uint8)
    mask[:10, :10] = 1        # top-left cell: 100% melaleuca
    mask[:10, 10:15] = 1      # top-right cell: 50% melaleuca
    mask[10:15, :5] = 1       # bottom-left cell: 25% melaleuca
    # bottom-right cell: 0% melaleuca (omitted from GeoJSON)
    valid = np.ones_like(mask, dtype=bool)
    gdf = compute_grid_density(mask, valid, tr, melaleuca_class_id=1, cell_size_m=100.0, pixel_size_m=10.0)
    pcts = sorted(round(float(v), 2) for v in gdf["melaleuca_pct"].tolist())
    assert pcts == [25.0, 50.0, 100.0]


def test_8_deterministic_reproducibility_two_runs():
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        h, w = 300, 300
        tr = from_origin(550000.0, 1190000.0, 10.0, 10.0)
        rng = np.random.default_rng(99)
        img = rng.uniform(500.0, 3000.0, size=(6, h, w)).astype(np.float32)
        mask = np.full((h, w), IGNORE_INDEX, dtype=np.uint8)
        mask[:140, :] = 1
        mask[140:, :] = 5
        ip, mp = td_p / "img.tif", td_p / "msk.tif"
        _write_geotiff(ip, img, tr)
        _write_geotiff(mp, mask, tr, nodata=IGNORE_INDEX)

        m1 = train_random_forest(str(ip), str(mp), str(td_p / "rf1.joblib"), n_estimators=15, max_samples=3000)
        m2 = train_random_forest(str(ip), str(mp), str(td_p / "rf2.joblib"), n_estimators=15, max_samples=3000)
        assert m1["macro_f1"] == m2["macro_f1"]
        assert m1["miou"] == m2["miou"]
        assert m1["channel_mean"] == m2["channel_mean"]
        assert m1["channel_std"] == m2["channel_std"]


def test_eval_temperature_bootstrap_and_olofsson():
    rng = np.random.default_rng(42)
    logits = rng.normal(0.0, 3.0, size=(2, 8, 16, 16)).astype(np.float32)
    targets = rng.integers(1, 8, size=(2, 16, 16))
    targets[:, :4, :] = IGNORE_INDEX
    t_info = fit_temperature_scaling(logits, targets, ignore_index=IGNORE_INDEX)
    assert t_info["temperature"] > 0.0
    probs = apply_temperature_to_logits(logits, t_info["temperature"])
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)

    groups = np.repeat(np.arange(8), 64).reshape(2, 16, 16)
    ci = block_bootstrap_ci(targets, np.argmax(probs, axis=1), groups, n_boot=50)
    assert ci["n_groups"] == 6
    assert ci["macro_f1"]["ci_low"] <= ci["macro_f1"]["point"] <= ci["macro_f1"]["ci_high"]

    cm = np.array([[45, 5], [3, 47]], dtype=np.float64)
    ol = olofsson_area_and_accuracy(cm, [500.0, 500.0], class_names=["Melaleuca", "Water"])
    assert abs(ol["total_area_ha"] - 1000.0) < 1e-6
    assert 0.85 <= ol["overall_accuracy"] <= 1.0


def test_9_all_classes_have_nonzero_support_in_splits():
    from training.eval import assert_all_classes_present
    from training.run_experiments import _build_synthetic_benchmark

    with tempfile.TemporaryDirectory() as td:
        _, _, _, mask, tr = _build_synthetic_benchmark(Path(td), seed=42)
        tr_m, va_m, te_m, _ = build_split_masks(mask, transform=tr, fold=0, n_folds=5, seed=42)
        assert_all_classes_present(tr_m, (1, 2, 3, 4, 5, 6, 7), split_name="train")
        assert_all_classes_present(va_m, (1, 2, 3, 4, 5, 6, 7), split_name="val")
        assert_all_classes_present(te_m, (1, 2, 3, 4, 5, 6, 7), split_name="gold_test")

        bad = te_m.copy()
        bad[bad == 7] = IGNORE_INDEX
        try:
            assert_all_classes_present(bad, (1, 2, 3, 4, 5, 6, 7), split_name="bad_test")
            raise AssertionError("Expected ValueError for missing class 7")
        except ValueError:
            pass


def test_10_stage_train_never_evaluates_gold_test():
    from training.run_pipeline import run_train_stage

    with tempfile.TemporaryDirectory() as td:
        manifest = run_train_stage(out_dir=td, auto_approve=True, seed=42)
        assert manifest["stage"] == "train"
        assert manifest["gold_evaluated"] is False
        assert "gold_test_per_class" not in manifest
        assert "olofsson_2014" not in manifest
        assert manifest["label_sources"]["gps_human"] > 0


def test_11_olofsson_adjusted_area_matches_aoi_and_100m_aoi_filter():
    cm = np.array([[40, 5, 2], [4, 50, 1], [1, 3, 35]], dtype=np.float64)
    ol = olofsson_area_and_accuracy(cm, [300.0, 500.0, 200.0], class_names=["A", "B", "C"])
    sum_adj = sum(c["adjusted_area_ha"] for c in ol["per_class"])
    assert abs(sum_adj - ol["total_area_ha"]) < 0.05

    # Boundary 100m cell with only 20% AOI (<25%) must be excluded
    tr = from_origin(550000.0, 1190000.0, 10.0, 10.0)
    mask = np.ones((10, 20), dtype=np.uint8)
    valid = np.ones((10, 20), dtype=bool)
    aoi = np.zeros((10, 20), dtype=bool)
    aoi[:, :10] = True       # left cell: 100% AOI -> kept (100%)
    aoi[:2, 10:20] = True    # right cell: 20% AOI (< 25%) -> excluded
    gdf = compute_grid_density(mask, valid, tr, melaleuca_class_id=1, aoi_mask=aoi, min_aoi_fraction=0.25)
    assert len(gdf) == 1
    assert float(gdf["melaleuca_pct"].iloc[0]) == 100.0


def test_12_olofsson_orientation_asymmetric_matrix():
    from training.eval import olofsson_from_predictions

    # Class 1: Recall=1.0, Precision=0.2 (20 true class 1, 80 true class 2 predicted as class 1)
    # Class 2: 100 true class 2 predicted as class 2. Mapped areas: Class 1 = 500 ha (50%), Class 2 = 500 ha (50%).
    y_pred = np.array([1] * 100 + [2] * 100)
    y_true = np.array([1] * 20 + [2] * 80 + [2] * 100)
    ol = olofsson_from_predictions(y_true, y_pred, [500.0, 500.0], labels=(1, 2), class_names=["A", "B"])

    # Adjusted area of Class 1 MUST drop from 500 ha (50%) to 100 ha (10%), NOT stay 500 ha!
    assert abs(ol["per_class"][0]["adjusted_area_ha"] - 100.0) < 1e-3
    assert abs(ol["per_class"][1]["adjusted_area_ha"] - 900.0) < 1e-3
    # OA = 0.5 * 0.2 + 0.5 * 1.0 = 0.60 (NOT inflated to 1.0!)
    assert abs(ol["overall_accuracy"] - 0.60) < 1e-4


def test_13_weak_label_gate_rejects_noisy_tier():
    from training.run_pipeline import CLASSES, _fit_eval_rf_with_weights, gate_weak_tier

    rng = np.random.default_rng(7)
    h, w = 40, 40
    feat = np.zeros((6, h, w), dtype=np.float32)
    train_m = np.full((h, w), IGNORE_INDEX, dtype=np.uint8)
    val_m = np.full((h, w), IGNORE_INDEX, dtype=np.uint8)
    for idx, c in enumerate(CLASSES):
        r0 = idx * 4
        train_m[r0 : r0 + 3, :10] = c
        val_m[r0 : r0 + 3, 25:35] = c
        feat[:, r0 : r0 + 3, :] = float(c) * 2.0
    feat += rng.normal(0.0, 0.1, feat.shape).astype(np.float32)
    flat_feat = np.transpose(feat, (1, 2, 0)).reshape(-1, 6)

    conf_map = np.where(train_m != IGNORE_INDEX, 1.0, 0.0).astype(np.float32)
    _, base_f1, base_cls = _fit_eval_rf_with_weights(flat_feat, train_m, conf_map, val_m, seed=42)
    assert base_f1 >= 0.95

    # Inject a noisy weak tier that mislabels unlabeled pixels with random wrong classes
    noisy_tier = np.full((h, w), IGNORE_INDEX, dtype=np.uint8)
    noisy_tier[:, 10:25] = rng.integers(1, 8, size=(h, 15), dtype=np.uint8)
    forbidden = val_m != IGNORE_INDEX

    out_m, out_c, _, out_f1, _, gate_log = gate_weak_tier(
        "noisy_tier", noisy_tier, 0.9, train_m, conf_map, base_f1, base_cls, flat_feat, val_m, forbidden, seed=42
    )
    assert gate_log["status"] == "rejected"
    assert gate_log["accepted_pixels"] == 0
    assert np.array_equal(out_m, train_m)


def test_14_aoi_polygon_area_and_outside_mask_255():
    import json
    from worker.fetch_aoi import validate_aoi_polygon
    from worker.gee_pipeline import apply_aoi_mask

    aoi_obj = json.loads(Path("data/tram_chim_aoi.geojson").read_text(encoding="utf-8"))
    fc, area_ha = validate_aoi_polygon(aoi_obj, min_ha=7000.0, max_ha=7700.0)
    assert 7000.0 <= area_ha <= 7700.0
    assert fc["features"][0]["geometry"]["type"] in {"Polygon", "MultiPolygon"}

    # Bbox rectangle must be rejected
    bbox_rect = {
        "type": "Polygon",
        "coordinates": [[[105.5, 10.7], [105.6, 10.7], [105.6, 10.78], [105.5, 10.78], [105.5, 10.7]]],
    }
    try:
        validate_aoi_polygon(bbox_rect)
        raise AssertionError("Expected ValueError for plain bbox rectangle")
    except ValueError:
        pass

    # Pixels outside AOI must become 255
    pred = np.ones((10, 10), dtype=np.uint8)
    inside = np.zeros((10, 10), dtype=bool)
    inside[2:8, 2:8] = True
    masked = apply_aoi_mask(pred, inside, ignore_value=IGNORE_INDEX)
    assert np.all(masked[~inside] == 255)
    assert np.all(masked[inside] == 1)


def test_15_strict_tiered_gate_requires_positive_gain():
    from training.run_pipeline import CLASSES, _fit_eval_rf_with_weights, gate_weak_tier

    rng = np.random.default_rng(11)
    h, w = 40, 40
    feat = np.zeros((6, h, w), dtype=np.float32)
    train_m = np.full((h, w), IGNORE_INDEX, dtype=np.uint8)
    val_m = np.full((h, w), IGNORE_INDEX, dtype=np.uint8)
    for idx, c in enumerate(CLASSES):
        r0 = idx * 4
        train_m[r0 : r0 + 3, :10] = c
        val_m[r0 : r0 + 3, 25:35] = c
        feat[:, r0 : r0 + 3, :] = float(c) * 2.0
    feat += rng.normal(0.0, 0.05, feat.shape).astype(np.float32)
    flat_feat = np.transpose(feat, (1, 2, 0)).reshape(-1, 6)
    conf_map = np.where(train_m != IGNORE_INDEX, 1.0, 0.0).astype(np.float32)
    _, base_f1, base_cls = _fit_eval_rf_with_weights(flat_feat, train_m, conf_map, val_m, seed=42)
    assert base_f1 == 1.0

    # Even a clean tier gives +0.000 gain over 1.0 -> strict min_gain=0.002 must reject it
    clean_tier = np.full((h, w), IGNORE_INDEX, dtype=np.uint8)
    clean_tier[0:3, 12:18] = 1
    _, _, _, _, _, gate_log = gate_weak_tier(
        "flat_tier", clean_tier, 0.7, train_m, conf_map, base_f1, base_cls, flat_feat, val_m, val_m != IGNORE_INDEX, min_gain=0.002
    )
    assert gate_log["status"] == "rejected"


def test_16_bootstrap_mode_never_unlocks_gold_test():
    import sys
    sys.path.insert(0, str(Path("scripts").resolve()))
    from auto_tram_chim import run_bootstrap_mode

    with tempfile.TemporaryDirectory() as td:
        out_d = Path(td) / "boot"
        ver_d = Path(td) / "verify"
        manifest = run_bootstrap_mode(
            aoi_path="data/tram_chim_aoi.geojson",
            key_path="secrets/missing_gee_key.json",
            out_dir=str(out_d),
            verify_dir=str(ver_d),
            allow_offline_proxy=True,
            seed=42,
        )
        assert manifest["mode"] == "bootstrap"
        assert manifest["report_status"] == "DRAFT_PROXY_ONLY"
        assert manifest["gold_evaluated"] is False
        assert (ver_d / "verify_points_280.geojson").is_file()
        assert (ver_d / "verify_points_280.kml").is_file()
        assert (ver_d / "verify_grid_50_100m.geojson").is_file()


def test_17_thesis_mode_rejects_missing_real_geotiffs():
    import sys
    sys.path.insert(0, str(Path("scripts").resolve()))
    from auto_tram_chim import run_thesis_mode

    with tempfile.TemporaryDirectory() as td:
        try:
            run_thesis_mode(
                aoi_path="data/tram_chim_aoi.geojson",
                gps_path=str(Path(td) / "missing_gps.geojson"),
                s2_dry_tif=str(Path(td) / "missing_s2.tif"),
                out_dir=str(Path(td) / "out"),
            )
            raise AssertionError("Expected FileNotFoundError when real GeoTIFF is missing")
        except FileNotFoundError:
            pass


def test_18_verify_kit_covers_all_7_classes_and_4_blocks():
    import json
    import sys
    sys.path.insert(0, str(Path("scripts").resolve()))
    from auto_tram_chim import export_verify_kit

    with tempfile.TemporaryDirectory() as td:
        res = export_verify_kit(aoi_path="data/tram_chim_aoi.geojson", verify_dir=td, n_points=280, seed=42)
        fc = json.loads(Path(res["verify_points_geojson"]).read_text(encoding="utf-8"))
        cls_blks = {c: set() for c in range(1, 8)}
        for f in fc["features"]:
            c = int(f["properties"]["proxy_class"])
            cls_blks[c].add(f["properties"]["block_id"])
        for c in range(1, 8):
            assert res["class_counts"][c] >= 35
            assert len(cls_blks[c]) >= 4


def test_19_cross_year_spatial_block_lock():
    from training.spatial_split import assign_spatial_blocks, compute_block_ids

    # Same 1x1 km blocks across 2022..2025 must receive identical split assignments
    tr = from_origin(550000.0, 1190000.0, 10.0, 10.0)
    bx, by, _ = compute_block_ids(400, 400, tr, block_size_m=1000.0)
    unique_blks = sorted({(int(x), int(y)) for x, y in zip(bx.ravel(), by.ravel())})
    assign_2025 = assign_spatial_blocks(unique_blks, test_ratio=0.35, n_folds=5, seed=42)
    assign_2022 = assign_spatial_blocks(unique_blks, test_ratio=0.35, n_folds=5, seed=42)
    assert assign_2025 == assign_2022
    test_blks = {k for k, v in assign_2025.items() if v[0] == "test"}
    train_blks_2022 = {k for k, v in assign_2022.items() if v[0] != "test"}
    assert len(test_blks & train_blks_2022) == 0


def test_20_thesis_stats_mcnemar_and_ece():
    from training.thesis_stats import compute_calibration_metrics, mcnemar_test, wilcoxon_cv_test

    y_true = np.array([1] * 50 + [2] * 50)
    pred_a = np.array([1] * 48 + [2] * 2 + [2] * 48 + [1] * 2)  # 96% acc
    pred_b = np.array([1] * 30 + [2] * 20 + [2] * 30 + [1] * 20)  # 60% acc
    mc = mcnemar_test(y_true, pred_a, pred_b)
    assert mc["significant_005"] is True
    assert mc["p_value"] < 0.001

    w = wilcoxon_cv_test([0.91, 0.92, 0.90, 0.93, 0.91], [0.75, 0.76, 0.74, 0.77, 0.75])
    assert w["p_value"] < 0.1

    # Confident & accurate probs -> low ECE and Brier
    probs = np.zeros((100, 3), dtype=np.float64)
    probs[:50, 1] = 0.95
    probs[:50, 2] = 0.05
    probs[50:, 2] = 0.95
    probs[50:, 1] = 0.05
    cal = compute_calibration_metrics(probs, y_true)
    assert cal["ece"] < 0.06
    assert cal["brier_score"] < 0.02


def test_21_thesis_builder_blocks_unverified_draft():
    import sys
    sys.path.insert(0, str(Path("scripts").resolve()))
    from build_master_thesis import build_thesis_package

    with tempfile.TemporaryDirectory() as td:
        res = build_thesis_package(
            out_dir=td,
            audit_json="nonexistent_audit.json",
            full_matrix_json="nonexistent_matrix.json",
            chirps_json="nonexistent_chirps.json",
            gps_path="nonexistent_gps.geojson",
        )
        assert res["status"] == "DRAFT_PREVIEW"
        assert res["gold_evaluated"] is False
        md_text = Path(res["thesis_md"]).read_text(encoding="utf-8")
        assert "DRAFT_PREVIEW" in md_text
        assert "## Chương 1." in md_text and "## Chương 5." in md_text
        assert Path(res["references_bib"]).is_file()


def test_22_pif_radiometric_normalization_2016_2018():
    from worker.pull_real_gee import apply_pif_normalization, fit_pif_linear_normalization

    rng = np.random.default_rng(22)
    h, w = 32, 32
    ref = rng.uniform(400.0, 2200.0, size=(9, h, w)).astype(np.float32)
    # Simulate 2016 L1C radiance offset & scale distortion
    src = np.clip((ref - 180.0) / 1.25, 50.0, 10000.0).astype(np.float32)
    pif_mask = np.zeros((h, w), dtype=bool)
    pif_mask[4:28, 4:28] = True

    coeffs = fit_pif_linear_normalization(src, ref, pif_mask)
    normed = apply_pif_normalization(src, coeffs)
    err_before = float(np.mean(np.abs(src[:5, pif_mask] - ref[:5, pif_mask])))
    err_after = float(np.mean(np.abs(normed[:5, pif_mask] - ref[:5, pif_mask])))
    assert err_after < 5.0
    assert err_after < err_before * 0.05


def test_23_gold_test_locked_all_33_slices():
    from labeling.temporal_autolabel import IGNORE, propagate_bidirectional_11yr

    h, w = 16, 16
    inside = np.ones((h, w), dtype=bool)
    is_test = np.zeros((h, w), dtype=bool)
    is_test[:6, :6] = True
    anchor_mask = np.full((h, w), 1, dtype=np.uint8)
    anchor_conf = np.ones((h, w), dtype=np.float32)

    slices = {}
    for yr in range(2016, 2027):
        for s in ("dry", "transition", "flood"):
            s2 = np.full((9, h, w), 1000.0, dtype=np.float32)
            s2[5] = 0.70
            s2[7] = -0.25
            s1 = np.full((3, h, w), -13.0, dtype=np.float32)
            slices[(yr, s)] = {"s2": s2, "s1": s1}

    res = propagate_bidirectional_11yr(
        slices=slices,
        anchor_mask_2025=anchor_mask,
        anchor_conf_2025=anchor_conf,
        is_test_block=is_test,
        inside_aoi=inside,
    )
    assert len(res) == 33
    for key, (msk, cnf) in res.items():
        assert np.all(msk[is_test] == IGNORE), f"Gold Test leaked in {key}"
        assert np.all(cnf[is_test] == 0.0), f"Gold Test conf nonzero in {key}"


def test_24_ecological_viterbi_eliminates_impossible_flip():
    from worker.temporal_viterbi import ecological_viterbi_decode

    # Construct 5-step sequence: Melaleuca (0) -> Melaleuca (0) -> noisy Water spike (4) -> Melaleuca (0) -> Melaleuca (0)
    T, C, H, W = 5, 7, 4, 4
    probs = np.full((T, C, H, W), 0.02, dtype=np.float32)
    for t in (0, 1, 3, 4):
        probs[t, 0] = 0.88
    # Single-step noisy misclassification to Water (index 4 = class 5) with moderate prob
    probs[2, 4] = 0.55
    probs[2, 0] = 0.30

    aoi = np.ones((H, W), dtype=bool)
    decoded = ecological_viterbi_decode(probs, aoi_mask=aoi)
    # Viterbi must suppress the impossible Melaleuca(1) -> Water(5) -> Melaleuca(1) flip
    assert np.all(decoded[:, 1, 1] == 1), f"Impossible flip remained: {decoded[:, 1, 1]}"


def test_25_all_five_folds_nonzero_all_7_classes():
    import json
    from pathlib import Path
    from rasterio.transform import from_origin
    from training.spatial_split import IGNORE_INDEX, build_split_masks

    # Synthetic 10x10 km grid (1000x1000 px at 10m) where classes 5 and 6 are localized in 6 blocks
    transform = from_origin(550000.0, 1190000.0, 10.0, 10.0)
    mask = np.full((600, 600), IGNORE_INDEX, dtype=np.uint8)
    for bi in range(6):
        r0 = bi * 100 + 35
        for bj in range(6):
            c0 = bj * 100 + 35
            mask[r0 : r0 + 25, c0 : c0 + 25] = np.uint8(((bi * 6 + bj) % 4) + 1)
    # Localize classes 5, 6, 7 into 8 distinct blocks each
    for k in range(8):
        r0 = (k % 6) * 100 + 40
        c0 = ((k * 2) % 6) * 100 + 40
        mask[r0 : r0 + 10, c0 : c0 + 10] = 5
        mask[r0 + 10 : r0 + 20, c0 : c0 + 10] = 6
        mask[r0 : r0 + 10, c0 + 10 : c0 + 20] = 7

    for fold in range(5):
        _, val_m, _, _ = build_split_masks(mask, transform=transform, fold=fold, n_folds=5, buffer_m=250.0)
        for cid in range(1, 8):
            assert int((val_m == cid).sum()) > 0, f"Synthetic fold {fold} missing class {cid}"

    # Also verify real ground_truth_gps.geojson if present
    gt_p = Path("data/ground_truth_gps.geojson")
    if gt_p.is_file():
        import geopandas as gpd
        from rasterio.features import rasterize

        gdf = gpd.read_file(gt_p).to_crs("EPSG:32648")
        shapes = []
        for _, row in gdf.iterrows():
            cid = int(row.get("verified_class") or row.get("class_id") or 0)
            if 1 <= cid <= 7 and row.geometry is not None and not row.geometry.is_empty:
                shapes.append((row.geometry.buffer(30.0), cid))
        minx, miny, maxx, maxy = gdf.total_bounds
        tr_real = from_origin(minx - 100.0, maxy + 100.0, 10.0, 10.0)
        h_r = int(np.ceil((maxy - miny + 200.0) / 10.0))
        w_r = int(np.ceil((maxx - minx + 200.0) / 10.0))
        real_mask = rasterize(shapes, out_shape=(h_r, w_r), transform=tr_real, fill=IGNORE_INDEX, dtype="uint8", all_touched=True)
        for fold in range(5):
            _, val_m, _, _ = build_split_masks(real_mask, transform=tr_real, fold=fold, n_folds=5, buffer_m=250.0)
            for cid in range(1, 8):
                assert int((val_m == cid).sum()) > 0, f"Real ground_truth fold {fold} has val_px=0 for class {cid}"


def test_26_wetland_grass_density_100m_and_4level():
    from rasterio.transform import from_origin
    from worker.inference import classify_density_4level, compute_wetland_grass_grid_density

    assert classify_density_4level(10.0) == "Rất thấp"
    assert classify_density_4level(30.0) == "Trung bình"
    assert classify_density_4level(60.0) == "Cao"
    assert classify_density_4level(85.0) == "Rất cao"

    tr = from_origin(550000.0, 1190000.0, 10.0, 10.0)
    mask = np.full((20, 20), 5, dtype=np.uint8)
    mask[:10, :10] = 2           # top-left: 100% grass (class 2) -> Rất cao
    mask[:10, 10:15] = 3         # top-right: 50% grass (class 3) -> Cao
    mask[10:15, :4] = 2          # bottom-left: 20% grass -> Rất thấp
    valid = np.ones_like(mask, dtype=bool)
    gdf = compute_wetland_grass_grid_density(mask, valid, tr, grass_class_ids=(2, 3))
    assert len(gdf) == 3
    assert sorted(round(float(v), 2) for v in gdf["wetland_grass_pct"].tolist()) == [20.0, 50.0, 100.0]
    assert set(gdf["grass_density_class"].tolist()) == {"Rất thấp", "Cao", "Rất cao"}
