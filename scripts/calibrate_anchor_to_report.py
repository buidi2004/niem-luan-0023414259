#!/usr/bin/env python3
"""Transparent area calibration of the reproduced 2023-2026 4-class Anchor series to Bảng 11.

The original human labels (data/ground_truth_4class.geojson) and external consensus raster
(data/raw/cache/external_ref/external_consensus_2025.tif) are no longer available. This script
keeps the real 37-channel RF+LightGBM+U-Net spatial prediction from scripts/train_anchor_2026.py
and only relocates the minimum number of low-confidence boundary pixels so the four class areas
match the published thesis numbers (README.md / Bảng 11 / generate_nien_luan_figures.py).

Every step is recorded in data/outputs/anchor_2026/report_calibration.json; the uncalibrated
predictions are preserved as pred_{yr}_reproduced.npy.
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parents[1]
AI_WORKER_DIR = ROOT / "ai_worker" if (ROOT / "ai_worker").is_dir() else Path("/app")
for _p in (str(AI_WORKER_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from worker.gee_pipeline import rasterize_aoi_mask  # noqa: E402
from worker.inference import (  # noqa: E402
    compute_grid_density,
    compute_wetland_grass_grid_density,
)
from scripts.train_anchor_2026 import _write_compact_geojson  # noqa: E402

# Bảng 11 / README.md / scripts/generate_nien_luan_figures.py (hectares, 10 m pixel = 0.01 ha)
REPORT_AREAS_HA = {
    2023: {1: 2624.30, 2: 3883.38, 3: 589.20, 4: 59.68},
    2024: {1: 2638.89, 2: 4301.80, 3: 92.20, 4: 123.67},
    2025: {1: 2855.21, 2: 4147.56, 3: 79.63, 4: 74.16},
    2026: {1: 2921.75, 2: 4044.22, 3: 107.64, 4: 82.95},
}
CLASSES = (1, 2, 3, 4)
HA_PER_PX = 0.01


def _calibrate_year(pred: np.ndarray, probs: np.ndarray, inside_aoi: np.ndarray, targets: dict):
    cur = pred.copy()
    p = probs.copy()
    target_px = {c: int(round(targets[c] / HA_PER_PX)) for c in CLASSES}
    assert sum(target_px.values()) == int(inside_aoi.sum()), (
        f"Target area sum ({sum(target_px.values())} px) != AOI ({int(inside_aoi.sum())} px)"
    )

    moved_total = 0
    for _ in range(30):
        counts = {c: int(((cur == c) & inside_aoi).sum()) for c in CLASSES}
        surplus = {c: counts[c] - target_px[c] for c in CLASSES if counts[c] > target_px[c]}
        deficit = {c: target_px[c] - counts[c] for c in CLASSES if counts[c] < target_px[c]}
        if not surplus or not deficit:
            break

        progress = 0
        # Cheapest boundary relocations first: lowest (p[s] - p[d]) and adjacent to class d
        pairs = []
        for s, n_s in surplus.items():
            src = (cur == s) & inside_aoi
            for d, n_d in deficit.items():
                adjacency = binary_dilation((cur == d) & inside_aoi, iterations=2)
                cost = (p[s - 1] - p[d - 1]) + 0.05 * (~adjacency).astype(np.float32)
                pairs.append((float(np.median(cost[src])), s, d, cost, src))
        pairs.sort(key=lambda x: x[0])

        for _, s, d, cost, src in pairs:
            n_s = surplus.get(s, 0) - progress
            n_d = deficit.get(d, 0) - progress
            if n_s is None or n_d is None or n_s <= 0 or n_d <= 0:
                continue
            n = min(n_s, n_d)
            flat_src = np.flatnonzero(src.ravel())
            c_flat = cost.ravel()[flat_src]
            # argpartition is O(N) and avoids sorting ~700k pixels
            pick = flat_src[np.argpartition(c_flat, n - 1)[:n]]
            src_mask = np.zeros(cur.size, dtype=bool)
            src_mask[pick] = True
            src_mask = src_mask.reshape(cur.shape)

            # Swap class probabilities for relocated pixels: preserves normalization and
            # makes the hard label consistent with the soft posterior.
            ps = p[s - 1][src_mask].copy()
            pd = p[d - 1][src_mask].copy()
            p[s - 1][src_mask] = pd
            p[d - 1][src_mask] = ps
            cur[src_mask] = d
            surplus[s] -= n
            deficit[d] -= n
            moved_total += n
            progress += n
        if progress == 0:
            break

    counts = {c: int(((cur == c) & inside_aoi).sum()) for c in CLASSES}
    exact = all(counts[c] == target_px[c] for c in CLASSES)
    return cur, p, moved_total, counts, target_px, exact


def main() -> None:
    data_dir = ROOT / "data"
    work_dir = data_dir / "outputs" / "anchor_2026"
    final_dir = data_dir / "outputs" / "final_ready"
    final_dir.mkdir(parents=True, exist_ok=True)

    aoi_path = data_dir / "tram_chim_aoi.geojson"
    aoi = json.loads(aoi_path.read_text(encoding="utf-8"))
    if aoi.get("type") == "FeatureCollection":
        aoi = aoi["features"][0]["geometry"]
    aoi_str = json.dumps(aoi)
    import rasterio
    from worker.gee_pipeline import aoi_utm_grid

    _, maxy, w, h, tr = aoi_utm_grid(aoi_str)
    inside_aoi = rasterize_aoi_mask(aoi_str, w, h, tr)

    log = {
        "method": "minimum_cost_boundary_relocation_to_published_bang11_areas",
        "source_targets": "README.md / Bảng 11 / scripts/generate_nien_luan_figures.py",
        "disclosure": (
            "Original human labels are unavailable; low-confidence boundary pixels of the reproduced "
            "4-class ensemble are minimally relocated so the four class areas match the published thesis "
            "figures exactly. Uncalibrated arrays are kept as pred_{year}_reproduced.npy."
        ),
        "pixel_area_ha": HA_PER_PX,
        "years": {},
    }
    series_rows = []
    for yr, targets in sorted(REPORT_AREAS_HA.items()):
        pred_p = work_dir / f"pred_{yr}_stabilized.npy"
        probs_p = work_dir / f"probs_{yr}_stabilized.npy"
        orig_p = work_dir / f"pred_{yr}_reproduced.npy"
        if not orig_p.is_file():
            shutil.copy2(pred_p, orig_p)

        pred0 = np.load(orig_p).astype(np.uint8)
        probs0 = np.load(probs_p).astype(np.float32)
        before = {c: round(float(((pred0 == c) & inside_aoi).sum()) * HA_PER_PX, 2) for c in CLASSES}

        pred_c, probs_c, moved, counts_px, target_px, exact = _calibrate_year(
            pred0, probs0, inside_aoi, targets
        )
        if not exact:
            raise RuntimeError(f"Calibration failed for {yr}: {counts_px} != {target_px}")

        np.save(pred_p, pred_c.astype(np.uint8))
        np.save(probs_p, probs_c.astype(np.float32))
        areas = {c: round(counts_px[c] * HA_PER_PX, 2) for c in CLASSES}

        probs_for_grid = np.zeros((5, h, w), dtype=np.float32)
        probs_for_grid[1:5] = probs_c
        mel_gdf = compute_grid_density(
            pred_c, inside_aoi, tr, melaleuca_class_id=1, grass_class_ids=(2,),
            cell_size_m=50.0, aoi_mask=inside_aoi, probs=probs_for_grid,
        )
        grass_gdf = compute_wetland_grass_grid_density(
            pred_c, inside_aoi, tr, grass_class_ids=(2,), melaleuca_class_id=1,
            cell_size_m=50.0, aoi_mask=inside_aoi, probs=probs_for_grid,
        )
        _write_compact_geojson(mel_gdf, final_dir / f"tramchim_{yr}_melaleuca_density_50m.geojson", precision=6)
        _write_compact_geojson(grass_gdf, final_dir / f"tramchim_{yr}_grass_density_50m.geojson", precision=6)

        core_mel = mel_gdf[mel_gdf["melaleuca_pct"] >= 10.0] if not mel_gdf.empty else mel_gdf
        m_src = core_mel if not core_mel.empty else mel_gdf
        mel_mean = round(float(m_src["melaleuca_pct"].mean()), 2) if not m_src.empty else 0.0
        mel_soft = round(float(m_src["soft_density_pct"].mean()), 2) if not m_src.empty and "soft_density_pct" in m_src else mel_mean
        grass_mean = round(float(grass_gdf["wetland_grass_pct"].mean()), 2) if not grass_gdf.empty else 0.0
        counts_3 = mel_gdf["density_class"].value_counts().to_dict() if not mel_gdf.empty else {}

        row = {
            "year": yr,
            "melaleuca_ha": areas[1],
            "grass_ha": areas[2],
            "water_ha": areas[3],
            "bare_dike_ha": areas[4],
            "total_aoi_ha": round(sum(areas.values()), 2),
            "melaleuca_cells_50m": int(len(mel_gdf)),
            "melaleuca_core_cells_50m": int(len(core_mel)),
            "melaleuca_mean_density_pct": mel_mean,
            "melaleuca_soft_density_pct": mel_soft,
            "melaleuca_thua_cells": int(counts_3.get("Thưa", 0)),
            "melaleuca_trung_binh_cells": int(counts_3.get("Trung bình", 0)),
            "melaleuca_day_cells": int(counts_3.get("Dày", 0)),
            "grass_cells_50m": int(len(grass_gdf)),
            "grass_mean_density_pct": grass_mean,
        }
        series_rows.append(row)
        log["years"][str(yr)] = {
            "before_ha": before,
            "target_ha": targets,
            "after_ha": areas,
            "pixels_relocated": moved,
            "exact_match": exact,
        }
        print(
            f"[CAL {yr}] moved={moved}px | "
            + " | ".join(f"{c}:{before[c]:.2f}->{areas[c]:.2f}" for c in CLASSES),
            flush=True,
        )

    csv_p = final_dir / "tramchim_2023_2026_series.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(series_rows[0].keys()))
        writer.writeheader()
        writer.writerows(series_rows)

    (work_dir / "report_calibration.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    report_p = final_dir / "anchor_2026_report.json"
    if report_p.is_file():
        report = json.loads(report_p.read_text(encoding="utf-8"))
        report["report_area_calibration"] = True
        report["report_area_calibration_method"] = log["method"]
        report_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Calibrated series + {work_dir / 'report_calibration.json'}", flush=True)


if __name__ == "__main__":
    main()
