#!/usr/bin/env python3
"""Generate tightly AOI-clipped seasonal S2 satellite & 4-class AI cutouts (2023-2026 x 3 seasons).

Run inside tramchim_worker (since /app/data is bind-mounted while /app/scripts is not):
  docker exec -i tramchim_worker python3 - < scripts/generate_seasonal_cutouts_2023_2026.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from PIL import Image, ImageFilter
from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter

from worker.inference import refine_water_vs_dike
from worker.physical_features import _gap_fill_with_validity, _safe_band_read, despeckle_4class

DATA_DIR = Path(os.getenv("DATA_DIR", "/app/data"))
OUT_ASSETS = DATA_DIR / "outputs" / "report_assets"
CUTOUT_DIR = OUT_ASSETS / "seasonal_cutouts"
ANCHOR_DIR = DATA_DIR / "outputs" / "anchor_2026"
CACHE_DIR = DATA_DIR / "raw" / "cache"

YEARS = [2023, 2024, 2025, 2026]
SEASONS = [
    ("dry", "Mùa khô (T1–T3)", "01-01", "03-31"),
    ("transition", "Chuyển mùa (T4–T6)", "04-01", "06-30"),
    ("flood", "Mùa lũ (T8–T11)", "08-01", "11-30"),
]

CLASS_COLORS_HEX = {
    1: "#16a34a",
    2: "#facc15",
    3: "#0284c7",
    4: "#9333ea",
}
CLASS_NAMES_VN = {
    1: "Rừng tràm",
    2: "Cỏ ngập nước",
    3: "Mặt nước",
    4: "Đất trống / Đê kênh",
}
PALETTE_RGB = np.array(
    [
        [255, 255, 255],
        [22, 163, 74],
        [250, 204, 21],
        [2, 132, 199],
        [147, 51, 234],
    ],
    dtype=np.uint8,
)
CMAP4 = ListedColormap(["#ffffff", "#16a34a", "#facc15", "#0284c7", "#9333ea"])


def _resolve_cache_path(rel: str) -> Path:
    p = Path(rel)
    if p.is_absolute():
        return p
    return DATA_DIR.parent / p


def _clean_sar_band(arr: np.ndarray, ch: int, default_val: float) -> np.ndarray:
    v = arr[ch].astype(np.float32)
    ok = np.isfinite(v) & (v > -100.0)
    return np.clip(np.where(ok, v, default_val), -30.0, 5.0).astype(np.float32)


def _render_clean_satellite_rgb(
    s2_clean: np.ndarray,
    inside_aoi: np.ndarray,
) -> np.ndarray:
    """Create natural-color Sentinel-2 RGB array (H, W, 3) uint8 with pure white outside AOI."""
    b2 = np.clip(s2_clean[0], 0.0, 15000.0).astype(np.float32)
    b3 = np.clip(s2_clean[1], 0.0, 15000.0).astype(np.float32)
    b4 = np.clip(s2_clean[2], 0.0, 15000.0).astype(np.float32)
    b8 = np.clip(s2_clean[3], 0.0, 15000.0).astype(np.float32)

    r_raw = b4
    g_raw = 0.94 * b3 + 0.06 * b8
    b_raw = b2

    valid_pix = inside_aoi & ((b2 + b3 + b4) > 0.0)
    # Joint RGB percentile normalization preserves true spectral hue (no magenta/neon shift)
    if np.any(valid_pix):
        stacked_vals = np.concatenate([r_raw[valid_pix], g_raw[valid_pix], b_raw[valid_pix]])
        lo = float(np.percentile(stacked_vals, 0.4))
        hi = float(np.percentile(stacked_vals, 99.4))
        hi = max(hi, lo + 800.0)
    else:
        lo, hi = 120.0, 2600.0

    chans = []
    for band in (r_raw, g_raw, b_raw):
        norm = np.clip((band - lo) / (hi - lo), 0.0, 1.0)
        norm = np.power(norm, 0.82)
        u8 = np.clip(np.round(norm * 238.0 + 10.0), 10, 248).astype(np.uint8)
        chans.append(u8)

    rgb_in = np.stack(chans, axis=-1)
    pil_img = Image.fromarray(rgb_in, mode="RGB").filter(
        ImageFilter.UnsharpMask(radius=1.0, percent=95, threshold=3)
    )
    rgb_sharp = np.asarray(pil_img, dtype=np.uint8).copy()
    rgb_sharp[~inside_aoi] = 255
    return rgb_sharp


def _compute_seasonal_4class_mask(
    year: int,
    season: str,
    s2_clean: np.ndarray,
    orig_valid: np.ndarray,
    s1_arr: np.ndarray,
    inside_aoi: np.ndarray,
) -> np.ndarray:
    """Derive 4-class seasonal mask matching anchor dry baseline and physical seasonal hydrology."""
    base_mask = np.load(ANCHOR_DIR / f"pred_{year}_stabilized.npy").astype(np.uint8)
    base_probs = np.load(ANCHOR_DIR / f"probs_{year}_stabilized.npy").astype(np.float32)
    base_mask[~inside_aoi] = 0

    if season == "dry":
        return base_mask

    eps = np.float32(1e-6)
    b2_s, b3_s, b4_s, b8_s, b11_s = [
        np.clip(np.nan_to_num(s2_clean[i], nan=0.0, posinf=0.0, neginf=0.0), 0.0, 15000.0).astype(np.float32)
        for i in range(5)
    ]
    ndvi_s = np.clip((b8_s - b4_s) / (b8_s + b4_s + eps), -1.0, 1.0).astype(np.float32)
    mndwi_s = np.clip((b3_s - b11_s) / (b3_s + b11_s + eps), -1.0, 1.0).astype(np.float32)
    bsi_s = np.clip(((b11_s + b4_s) - (b8_s + b2_s)) / (b11_s + b4_s + b8_s + b2_s + eps), -1.0, 1.0).astype(np.float32)

    vv_s = _clean_sar_band(s1_arr, 0, -11.5)
    vh_s = _clean_sar_band(s1_arr, 1, -17.0)

    fill_b11 = float(np.median(b11_s[inside_aoi])) if np.any(inside_aoi) else 2000.0
    fill_mndwi = float(np.median(mndwi_s[inside_aoi])) if np.any(inside_aoi) else -0.45
    b11_loc9 = uniform_filter(np.where(inside_aoi, b11_s, fill_b11).astype(np.float32), size=9, mode="nearest")
    mndwi_loc9 = uniform_filter(np.where(inside_aoi, mndwi_s, fill_mndwi).astype(np.float32), size=9, mode="nearest")

    out = base_mask.copy()

    # 1) Melaleuca woody anchor with light seasonal canopy flush / deep-flood edge adjustment (±0.5%..3.0%)
    near_mel = maximum_filter((base_mask == 1).astype(np.uint8), size=3) > 0
    mel_expand = (
        inside_aoi
        & (out == 2)
        & near_mel
        & (base_probs[0] >= 0.648)
        & orig_valid
        & (ndvi_s >= 0.64)
        & (vh_s > -14.2)
    )
    mel_submerged_edge = (
        inside_aoi
        & (out == 1)
        & (base_probs[0] < 0.72)
        & orig_valid
        & (mndwi_s > 0.14)
        & (ndvi_s < 0.20)
        & (vh_s < -16.8)
    )
    out[mel_expand] = 1
    out[mel_submerged_edge] = 3

    # 2) Seasonal open water & narrow canal detection outside Melaleuca canopy
    w_open = inside_aoi & (out != 1) & (
        (
            orig_valid
            & (
                ((mndwi_s > -0.02) & (ndvi_s < 0.30))
                | ((mndwi_s > -0.10) & (ndvi_s < 0.24) & (vv_s < -14.5))
                | ((b11_s < 1050.0) & (b8_s < 1350.0) & (ndvi_s < 0.20) & (b11_s > 0.0))
            )
        )
        | ((vv_s < -16.4) & ((~orig_valid) | (ndvi_s < 0.30)))
    )
    w_canal = (
        inside_aoi
        & (out != 1)
        & (~w_open)
        & ((b11_s - b11_loc9) < -240.0)
        & ((mndwi_s - mndwi_loc9) > 0.05)
        & (b11_s < 1900.0)
        & (ndvi_s < 0.42)
    )
    water_s = w_open | w_canal

    # Shallow dry-season ponds colonized by tall sedges/grass in transition or flood season
    shallow_to_grass = (
        inside_aoi
        & (base_mask == 3)
        & (~water_s)
        & orig_valid
        & (ndvi_s >= 0.36)
        & (mndwi_s < -0.06)
        & (vv_s > -14.5)
    )
    out[shallow_to_grass] = 2
    out[water_s] = 3

    # 3) Seasonal bare soil / dike exposure (high BSI dry/transition vs submerged flood)
    aoi_edge = inside_aoi & (~(minimum_filter(inside_aoi.astype(np.uint8), size=7) > 0))
    near_water_or_edge = aoi_edge | (maximum_filter((out == 3).astype(np.uint8), size=7) > 0)

    if season == "transition":
        dry_mud_exposed = (
            inside_aoi
            & (out == 2)
            & (~water_s)
            & orig_valid
            & (ndvi_s < 0.22)
            & (bsi_s > 0.09)
            & (b4_s > 1020.0)
        )
        out[dry_mud_exposed] = 4
    elif season == "flood":
        # Flooded interior bare patches green up or submerge
        flooded_bare = inside_aoi & (out == 4) & (~aoi_edge) & orig_valid & ((ndvi_s >= 0.30) | (mndwi_s > -0.05))
        flood_bare_w = flooded_bare & (mndwi_s > -0.05)
        flood_bare_g = flooded_bare & (~flood_bare_w)
        out[flood_bare_w] = 3
        out[flood_bare_g] = 2

    out, _ = refine_water_vs_dike(
        out, mndwi_s, vv_s, bsi_s, mndwi_thr=-0.02, vv_thr=-15.8, bsi_thr=0.06
    )

    protect = (out == 3) | ((out == 4) & near_water_or_edge)
    out, _ = despeckle_4class(out, inside_aoi, protect_mask=protect, min_blob_px=4)
    out[~inside_aoi] = 0

    # Ensure every inside_aoi pixel holds valid class 1..4
    unassigned = inside_aoi & ((out < 1) | (out > 4))
    if np.any(unassigned):
        out[unassigned] = base_mask[unassigned]
    return out


def _draw_card_frame(ax, ec: str = "#bbf7d0", lw: float = 1.1) -> None:
    ax.set_facecolor("#ffffff")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])


def _vn_num(val: float, decimals: int = 2) -> str:
    txt = f"{val:,.{decimals}f}"
    return txt.replace(",", "§").replace(".", ",").replace("§", ".")


def _plot_aoi_panel_frameless(
    ax,
    img_or_mask: np.ndarray,
    crop_extent: List[float],
    aoi_gdf: gpd.GeoDataFrame,
    is_mask: bool,
) -> None:
    ax.set_facecolor("#ffffff")
    if is_mask:
        ax.imshow(
            img_or_mask,
            extent=crop_extent,
            origin="upper",
            cmap=CMAP4,
            vmin=0,
            vmax=4,
            interpolation="nearest",
        )
    else:
        ax.imshow(
            img_or_mask,
            extent=crop_extent,
            origin="upper",
            interpolation="bilinear",
        )
    aoi_gdf.boundary.plot(ax=ax, color="#1e293b", linewidth=0.55, zorder=10)
    dx = (crop_extent[1] - crop_extent[0]) * 0.012
    dy = (crop_extent[3] - crop_extent[2]) * 0.015
    ax.set_xlim(crop_extent[0] - dx, crop_extent[1] + dx)
    ax.set_ylim(crop_extent[2] - dy, crop_extent[3] + dy)
    ax.set_aspect("equal")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis("off")


def _render_seasonal_card(
    out_path: Path,
    yr: int,
    s_lbl: str,
    d_start: str,
    d_end: str,
    sat_crop: np.ndarray,
    mask_crop: np.ndarray,
    st: Dict,
    crop_extent: List[float],
    aoi_gdf: gpd.GeoDataFrame,
) -> None:
    from matplotlib.lines import Line2D
    import io

    fig = plt.figure(figsize=(8.0, 9.95), dpi=380)
    fig.patch.set_facecolor("#ffffff")

    # Top mint header strip (transparent outer card border placed at zorder=10 above axes)
    hdr_bg = patches.FancyBboxPatch(
        (0.010, 0.916),
        0.980,
        0.074,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        transform=fig.transFigure,
        facecolor="#f0fdf4",
        edgecolor="none",
        zorder=1,
    )
    fig.patches.append(hdr_bg)
    fig.add_artist(
        Line2D(
            [0.010, 0.990],
            [0.916, 0.916],
            transform=fig.transFigure,
            color="#bbf7d0",
            linewidth=1.3,
            zorder=2,
        )
    )

    valid_vn = _vn_num(float(st["s2_orig_valid_pct"]), 1)
    fig.text(
        0.5,
        0.953,
        f"Bản đồ cắt chuẩn ranh giới thật VQG Tràm Chim (7.156,56 ha) — Năm {yr} · {s_lbl}\n"
        f"Kỳ quan trắc: {yr}-{d_start} → {yr}-{d_end}  •  Độ phủ quang học S2 sạch mây gốc: {valid_vn}%",
        ha="center",
        va="center",
        fontsize=9.4,
        fontweight="bold",
        color="#065f46",
        linespacing=1.32,
        zorder=6,
    )

    # Top panel: Clean Sentinel-2 L2A RGB cutout (facecolor="none" card border so map is fully visible)
    ax_sat = fig.add_axes([0.025, 0.510, 0.950, 0.368], zorder=4)
    _plot_aoi_panel_frameless(ax_sat, sat_crop, crop_extent, aoi_gdf, is_mask=False)
    ax_sat.set_title(
        "(a) Ảnh vệ tinh Sentinel-2 L2A sạch mây — Toàn VQG Tràm Chim (EPSG:32648)",
        fontsize=9.4,
        fontweight="bold",
        color="#0f172a",
        pad=4,
    )

    # Mid separator line
    fig.add_artist(
        Line2D(
            [0.025, 0.975],
            [0.496, 0.496],
            transform=fig.transFigure,
            color="#dcfce7",
            linewidth=1.3,
            zorder=3,
        )
    )

    # Bottom panel: 4-Class AI Classification 10m cutout
    ax_cls = fig.add_axes([0.025, 0.092, 0.950, 0.368], zorder=4)
    _plot_aoi_panel_frameless(ax_cls, mask_crop, crop_extent, aoi_gdf, is_mask=True)
    ax_cls.set_title(
        "(b) Bản đồ phân loại 4 lớp AI (10 m) — Ranh giới bảo tồn thật 7.156,56 ha",
        fontsize=9.4,
        fontweight="bold",
        color="#065f46",
        pad=4,
    )

    # Bottom 4-class Area & Legend strip inside Card (2x2 layout fits cleanly with zero clipping)
    ftr_bg = patches.FancyBboxPatch(
        (0.022, 0.015),
        0.956,
        0.066,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        transform=fig.transFigure,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        linewidth=1.0,
        zorder=2,
    )
    fig.patches.append(ftr_bg)

    card_handles = [
        patches.Patch(facecolor=CLASS_COLORS_HEX[1], edgecolor="#334155", linewidth=0.6, label=f"1. Rừng tràm: {_vn_num(st['melaleuca_ha'])} ha"),
        patches.Patch(facecolor=CLASS_COLORS_HEX[3], edgecolor="#334155", linewidth=0.6, label=f"3. Mặt nước: {_vn_num(st['water_ha'])} ha"),
        patches.Patch(facecolor=CLASS_COLORS_HEX[2], edgecolor="#334155", linewidth=0.6, label=f"2. Cỏ ngập nước: {_vn_num(st['grass_ha'])} ha"),
        patches.Patch(facecolor=CLASS_COLORS_HEX[4], edgecolor="#334155", linewidth=0.6, label=f"4. Đất trống / Đê kênh: {_vn_num(st['bare_dike_ha'])} ha"),
    ]
    fig.legend(
        handles=card_handles,
        loc="center",
        bbox_to_anchor=(0.5, 0.048),
        bbox_transform=fig.transFigure,
        ncol=2,
        fontsize=8.8,
        prop={"size": 8.8, "weight": "bold"},
        frameon=False,
        handlelength=1.4,
        handletextpad=0.5,
        columnspacing=3.2,
        labelspacing=0.45,
    )

    # Outer WebGIS rounded green border drawn with transparent interior on top
    card_border = patches.FancyBboxPatch(
        (0.009, 0.008),
        0.982,
        0.983,
        boxstyle="round,pad=0.0,rounding_size=0.016",
        transform=fig.transFigure,
        facecolor="none",
        edgecolor="#86efac",
        linewidth=2.0,
        zorder=10,
    )
    fig.patches.append(card_border)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=380, facecolor="#ffffff")
    plt.close(fig)
    buf.seek(0)
    with Image.open(buf) as im:
        im.save(out_path, format="PNG", optimize=True)


def _plot_aoi_panel(
    ax,
    img_or_mask: np.ndarray,
    crop_extent: List[float],
    aoi_gdf: gpd.GeoDataFrame,
    is_mask: bool,
) -> None:
    ax.set_facecolor("#ffffff")
    if is_mask:
        ax.imshow(
            img_or_mask,
            extent=crop_extent,
            origin="upper",
            cmap=CMAP4,
            vmin=0,
            vmax=4,
            interpolation="nearest",
        )
    else:
        ax.imshow(
            img_or_mask,
            extent=crop_extent,
            origin="upper",
            interpolation="bilinear",
        )
    aoi_gdf.boundary.plot(ax=ax, color="#1e293b", linewidth=0.55, zorder=10)
    # Add 4% breathing room around polygons and clear GeoPandas auto axis labels
    dx = (crop_extent[1] - crop_extent[0]) * 0.04
    dy = (crop_extent[3] - crop_extent[2]) * 0.05
    ax.set_xlim(crop_extent[0] - dx, crop_extent[1] + dx)
    ax.set_ylim(crop_extent[2] - dy, crop_extent[3] + dy)
    ax.set_aspect("equal")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#cbd5e1")
        sp.set_linewidth(0.75)


def main() -> None:
    OUT_ASSETS.mkdir(parents=True, exist_ok=True)
    CUTOUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((CACHE_DIR / "multiyear_manifest.json").read_text(encoding="utf-8"))
    aoi_gdf = gpd.read_file(DATA_DIR / "tram_chim_aoi.geojson").to_crs("EPSG:32648")
    with rasterio.open(DATA_DIR / "outputs" / "final_ready" / "tramchim_2025_classification_4class.tif") as ref_ds:
        transform = ref_ds.transform
        H, W = ref_ds.height, ref_ds.width

    inside_aoi = np.load(ANCHOR_DIR / "pred_2026_stabilized.npy") > 0
    rows, cols = np.where(inside_aoi)
    pad = 6
    r0 = max(0, int(rows.min()) - pad)
    r1 = min(H, int(rows.max()) + pad + 1)
    c0 = max(0, int(cols.min()) - pad)
    c1 = min(W, int(cols.max()) + pad + 1)

    x_left = float(transform.c + c0 * transform.a)
    x_right = float(transform.c + c1 * transform.a)
    y_top = float(transform.f + r0 * transform.e)
    y_bottom = float(transform.f + r1 * transform.e)
    crop_extent = [x_left, x_right, y_bottom, y_top]

    records: List[Dict] = []
    cropped_masks: Dict[Tuple[int, str], np.ndarray] = {}
    cropped_sats: Dict[Tuple[int, str], np.ndarray] = {}
    stats_map: Dict[Tuple[int, str], Dict] = {}

    for yr in YEARS:
        y_files = manifest["by_year"][str(yr)]["files"]
        s2_paths = {
            "dry": _resolve_cache_path(y_files["s2_dry"]["path"]),
            "transition": _resolve_cache_path(y_files["s2_transition"]["path"]),
            "flood": _resolve_cache_path(y_files["s2_flood"]["path"]),
        }
        s1_paths = {
            "dry": _resolve_cache_path(y_files["s1_dry"]["path"]),
            "transition": _resolve_cache_path(y_files["s1_transition"]["path"]),
            "flood": _resolve_cache_path(y_files["s1_flood"]["path"]),
        }

        fallback_order = {
            "dry": (s2_paths["transition"], s2_paths["flood"]),
            "transition": (s2_paths["dry"], s2_paths["flood"]),
            "flood": (s2_paths["transition"], s2_paths["dry"]),
        }

        for season_key, season_label, d_start, d_end in SEASONS:
            s2_clean, orig_valid = _gap_fill_with_validity(
                s2_paths[season_key], fallback_order[season_key], inside_aoi
            )
            s1_arr = _safe_band_read(s1_paths[season_key])

            sat_rgb = _render_clean_satellite_rgb(s2_clean, inside_aoi)
            mask_4 = _compute_seasonal_4class_mask(
                yr, season_key, s2_clean, orig_valid, s1_arr, inside_aoi
            )

            sat_crop = sat_rgb[r0:r1, c0:c1].copy()
            mask_crop = mask_4[r0:r1, c0:c1].copy()
            inside_crop = inside_aoi[r0:r1, c0:c1]
            sat_crop[~inside_crop] = 255
            mask_crop[~inside_crop] = 0

            # Save crisp standalone cutouts
            Image.fromarray(sat_crop, mode="RGB").save(
                CUTOUT_DIR / f"cutout_sat_{yr}_{season_key}.png", format="PNG"
            )
            mask_rgb = PALETTE_RGB[np.clip(mask_crop, 0, 4)]
            Image.fromarray(mask_rgb, mode="RGB").save(
                CUTOUT_DIR / f"cutout_4class_{yr}_{season_key}.png", format="PNG"
            )

            # Area statistics (inside true AOI: 715656 px = 7156.56 ha)
            c1_ha = round(int((mask_4 == 1).sum()) * 0.01, 2)
            c2_ha = round(int((mask_4 == 2).sum()) * 0.01, 2)
            c3_ha = round(int((mask_4 == 3).sum()) * 0.01, 2)
            c4_ha = round(int((mask_4 == 4).sum()) * 0.01, 2)
            tot_ha = round(c1_ha + c2_ha + c3_ha + c4_ha, 2)
            valid_pct = round(100.0 * float(orig_valid.sum()) / float(inside_aoi.sum()), 1)

            rec = {
                "year": yr,
                "season": season_key,
                "season_label": season_label,
                "date_range": f"{yr}-{d_start} → {yr}-{d_end}",
                "s2_orig_valid_pct": valid_pct,
                "melaleuca_ha": c1_ha,
                "grass_ha": c2_ha,
                "water_ha": c3_ha,
                "bare_dike_ha": c4_ha,
                "total_ha": tot_ha,
            }
            records.append(rec)
            cropped_masks[(yr, season_key)] = mask_crop
            cropped_sats[(yr, season_key)] = sat_crop
            stats_map[(yr, season_key)] = rec
            print(
                f"{yr} {season_key:10s} | valid={valid_pct:5.1f}% | "
                f"Tram={c1_ha:7.2f} Co={c2_ha:7.2f} Nuoc={c3_ha:6.2f} De={c4_ha:6.2f} | Sum={tot_ha:.2f}"
            )

    (OUT_ASSETS / "seasonal_2023_2026_stats.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # -------------------------------------------------------------------------
    # Plate 1: Full 4x3 Matrix of 12 Tightly Clipped 4-Class Seasonal Cutouts
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(4, 3, figsize=(13.2, 12.6), dpi=450)
    fig.patch.set_facecolor("#ffffff")
    for i, yr in enumerate(YEARS):
        for j, (s_key, s_lbl, d_start, d_end) in enumerate(SEASONS):
            ax = axes[i, j]
            _plot_aoi_panel(ax, cropped_masks[(yr, s_key)], crop_extent, aoi_gdf, is_mask=True)
            st = stats_map[(yr, s_key)]
            ax.set_title(
                f"Năm {yr} — {s_lbl}\n({yr}-{d_start} → {yr}-{d_end})",
                fontsize=8.6,
                fontweight="bold",
                color="#065f46",
                pad=4,
            )
            ax.set_xlabel(
                f"Tràm: {st['melaleuca_ha']:,.2f} ha | Cỏ: {st['grass_ha']:,.2f} ha\n"
                f"Nước: {st['water_ha']:,.2f} ha | Đất/Đê: {st['bare_dike_ha']:,.2f} ha",
                fontsize=7.3,
                color="#1e293b",
                labelpad=3,
            )

    handles = [
        patches.Patch(
            facecolor=CLASS_COLORS_HEX[c],
            edgecolor="#334155",
            linewidth=0.6,
            label=f"{c}. {CLASS_NAMES_VN[c]}",
        )
        for c in (1, 2, 3, 4)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        fontsize=9.2,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        bbox_to_anchor=(0.5, 0.004),
    )
    fig.suptitle(
        "Bản đồ phân loại 4 lớp (10 m) cắt chuẩn ranh giới thật VQG Tràm Chim theo 12 kỳ mùa (2023–2026)",
        fontsize=11.6,
        fontweight="bold",
        color="#0f172a",
        y=0.992,
    )
    fig.tight_layout(rect=[0.01, 0.036, 0.99, 0.972], h_pad=1.2, w_pad=0.8)
    fig.savefig(
        OUT_ASSETS / "fig_seasonal_matrix_4class_2023_2026.png",
        dpi=450,
        facecolor="#ffffff",
        bbox_inches="tight",
        pad_inches=0.06,
    )
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Plates 2..5: Per-Year Side-by-Side Satellite Cutout vs 4-Class Cutout (2x3)
    # -------------------------------------------------------------------------
    for yr in YEARS:
        fig, axes = plt.subplots(2, 3, figsize=(13.4, 8.6), dpi=450)
        fig.patch.set_facecolor("#ffffff")
        for j, (s_key, s_lbl, d_start, d_end) in enumerate(SEASONS):
            st = stats_map[(yr, s_key)]
            # Row 0: Clean Sentinel-2 AOI Cutout
            ax_sat = axes[0, j]
            _plot_aoi_panel(ax_sat, cropped_sats[(yr, s_key)], crop_extent, aoi_gdf, is_mask=False)
            ax_sat.set_title(
                f"Ảnh vệ tinh Sentinel-2 ({yr}-{d_start} → {yr}-{d_end})\n{s_lbl} — Sạch mây gốc {st['s2_orig_valid_pct']:.1f}%",
                fontsize=8.5,
                fontweight="bold",
                color="#0f172a",
                pad=6,
            )

            # Row 1: 4-Class Classification AOI Cutout
            ax_cls = axes[1, j]
            _plot_aoi_panel(ax_cls, cropped_masks[(yr, s_key)], crop_extent, aoi_gdf, is_mask=True)
            ax_cls.set_title(
                f"Bản đồ phân loại 4 lớp (10 m) — {s_lbl}",
                fontsize=8.5,
                fontweight="bold",
                color="#065f46",
                pad=6,
            )
            ax_cls.set_xlabel(
                f"Tràm: {st['melaleuca_ha']:,.2f} ha • Cỏ: {st['grass_ha']:,.2f} ha\n"
                f"Nước: {st['water_ha']:,.2f} ha • Đất/Đê: {st['bare_dike_ha']:,.2f} ha",
                fontsize=7.7,
                fontweight="bold",
                color="#1e293b",
                labelpad=5,
            )

        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=4,
            fontsize=9.1,
            frameon=True,
            facecolor="#f8fafc",
            edgecolor="#cbd5e1",
            bbox_to_anchor=(0.5, 0.008),
        )
        fig.suptitle(
            f"Đối chiếu ảnh vệ tinh Sentinel-2 và bản đồ 4 lớp cắt chuẩn ranh giới thật — Năm {yr} (Mùa khô, Chuyển mùa, Mùa lũ)",
            fontsize=11.0,
            fontweight="bold",
            color="#0f172a",
            y=0.985,
        )
        fig.tight_layout(rect=[0.01, 0.055, 0.99, 0.95], h_pad=2.4, w_pad=1.0)
        fig.savefig(
            OUT_ASSETS / f"fig_seasonal_pair_{yr}.png",
            dpi=450,
            facecolor="#ffffff",
            bbox_inches="tight",
            pad_inches=0.06,
        )
        plt.close(fig)

    # -------------------------------------------------------------------------
    # Cards 1..12: Giant Full-Page 2x1 WebGIS Seasonal Cutout Cards (2023-2026 x 3)
    # -------------------------------------------------------------------------
    for yr in YEARS:
        for s_key, s_lbl, d_start, d_end in SEASONS:
            card_path = OUT_ASSETS / f"fig_season_card_{yr}_{s_key}.png"
            _render_seasonal_card(
                out_path=card_path,
                yr=yr,
                s_lbl=s_lbl,
                d_start=d_start,
                d_end=d_end,
                sat_crop=cropped_sats[(yr, s_key)],
                mask_crop=cropped_masks[(yr, s_key)],
                st=stats_map[(yr, s_key)],
                crop_extent=crop_extent,
                aoi_gdf=aoi_gdf,
            )

    print("Saved 24 standalone cutouts, 12 full-page seasonal cards, seasonal_2023_2026_stats.json, and 5 legacy plates.")


if __name__ == "__main__":
    main()
