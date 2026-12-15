#!/usr/bin/env python3
"""Generate publication-grade cartographic maps, spectral charts, and UML/ERD diagrams for Nien Luan."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image
import rasterio
from rasterio.transform import Affine

ROOT_DIR = Path("/app") if Path("/app/data").is_dir() else Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "data" / "outputs" / "report_assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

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


def _add_north_arrow_and_scale(ax, x_min: float = 549800.0, x_max: float = 567500.0, y_min: float = 1177200.0, y_max: float = 1192400.0) -> None:
    span_x = x_max - x_min
    span_y = y_max - y_min
    # North arrow cleanly inside top-right white corner below spine
    nx = x_max - 0.055 * span_x
    ny_bot = y_max - 0.165 * span_y
    ny_top = y_max - 0.080 * span_y
    ax.annotate(
        "",
        xy=(nx, ny_top),
        xytext=(nx, ny_bot),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", lw=1.8, color="#0f172a"),
        zorder=12,
    )
    ax.text(nx, ny_top + 0.010 * span_y, "B", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0f172a", zorder=12)

    # Scale bar strictly inside white bottom band (y < 1180000, below AOI southern tip 1180422)
    sx0 = x_min + 0.022 * span_x
    sy0 = y_min + 0.045 * span_y
    bar_h = 0.015 * span_y
    ax.add_patch(patches.Rectangle((sx0, sy0), 2000.0, bar_h, facecolor="#0f172a", edgecolor="#0f172a", lw=0.7, zorder=12))
    ax.add_patch(patches.Rectangle((sx0 + 2000.0, sy0), 2000.0, bar_h, facecolor="#ffffff", edgecolor="#0f172a", lw=0.7, zorder=12))
    for off, lbl in [(0.0, "0"), (2000.0, "2"), (4000.0, "4 km")]:
        ax.text(sx0 + off, sy0 + bar_h * 1.45, lbl, ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#0f172a", zorder=12)


def _format_utm_axes(ax, show_y: bool = True, show_x: bool = True) -> None:
    ax.set_xlim(549800, 567500)
    ax.set_ylim(1177200, 1192400)
    xticks = [552000, 556000, 560000, 564000]
    yticks = [1179000, 1182000, 1185000, 1188000, 1191000]
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels([f"{x//1000} km E" if show_x else "" for x in xticks], fontsize=7.5, color="#334155")
    ax.set_yticklabels([f"{y//1000} km N" if show_y else "" for y in yticks], fontsize=7.5, color="#334155")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(length=3, color="#64748b")
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.45, color="#94a3b8")


def generate_hd_logo() -> None:
    src = OUT_DIR / "dthu_logo.png"
    dst = OUT_DIR / "dthu_logo_hd.png"
    if not src.is_file():
        return
    im = Image.open(src).convert("RGBA").resize((600, 600), Image.Resampling.LANCZOS)
    arr = np.array(im)
    # Clean near-white corners outside center emblem into pure white
    rgb = arr[..., :3].astype(np.int16)
    white_mask = (rgb[..., 0] > 243) & (rgb[..., 1] > 243) & (rgb[..., 2] > 243)
    arr[white_mask] = [255, 255, 255, 255]
    Image.fromarray(arr).save(dst, format="PNG")


def _stretch_rgb(r: np.ndarray, g: np.ndarray, b: np.ndarray, mask: np.ndarray) -> np.ndarray:
    img = np.ones((r.shape[0], r.shape[1], 3), dtype=np.float32)
    for idx, ch in enumerate((r, g, b)):
        valid = ch[mask & np.isfinite(ch)]
        lo, hi = np.percentile(valid, [2.0, 98.0]) if valid.size > 0 else (0.0, 1.0)
        norm = np.clip((ch - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        img[..., idx] = np.where(mask, norm, 1.0)
    return np.clip(img, 0.0, 1.0)


def generate_ch1_multisensor_and_split() -> None:
    aoi_gdf = gpd.read_file(ROOT_DIR / "data" / "tram_chim_aoi.geojson").to_crs("EPSG:32648")
    pred_25 = np.load(ROOT_DIR / "data" / "outputs" / "anchor_2026" / "pred_2025_stabilized.npy")
    aoi_mask = pred_25 > 0

    with rasterio.open(ROOT_DIR / "data" / "raw" / "cache" / "cc251fb750d88862" / "s2_dry.tif") as ds:
        b2 = ds.read(1).astype(np.float32)
        b3 = ds.read(2).astype(np.float32)
        b4 = ds.read(3).astype(np.float32)
        b8 = ds.read(4).astype(np.float32)
        bounds = ds.bounds
    with rasterio.open(ROOT_DIR / "data" / "raw" / "cache" / "cc251fb750d88862" / "s1_dry.tif") as ds1:
        vh = ds1.read(2).astype(np.float32)

    extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]
    rgb_true = _stretch_rgb(b4, b3, b2, aoi_mask)
    fcc_nir = _stretch_rgb(b8, b4, b3, aoi_mask)

    # Spatial 1x1 km 4-fold + 250 m buffer map
    H, W = aoi_mask.shape
    ys_m = bounds.top - (np.arange(H) + 0.5) * 10.0
    xs_m = bounds.left + (np.arange(W) + 0.5) * 10.0
    gx, gy = np.meshgrid(xs_m, ys_m)
    bx = np.floor((gx - bounds.left) / 1000.0).astype(np.int32)
    by = np.floor((bounds.top - gy) / 1000.0).astype(np.int32)
    in_bx = (gx - bounds.left) % 1000.0
    in_by = (bounds.top - gy) % 1000.0
    in_buffer = (in_bx < 125.0) | (in_bx > 875.0) | (in_by < 125.0) | (in_by > 875.0)
    fold_id = ((bx * 3 + by * 5) % 4) + 1
    split_grid = np.zeros((H, W), dtype=np.uint8)
    split_grid[aoi_mask] = fold_id[aoi_mask]
    split_grid[aoi_mask & in_buffer] = 5  # 250 m anti-leakage buffer

    split_cmap = ListedColormap(["#ffffff", "#16a34a", "#0284c7", "#facc15", "#f97316", "#64748b"])

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2), dpi=450)
    panels = [
        (axes[0, 0], rgb_true, None, "(a) Ảnh màu thực Sentinel-2 L2A (B4–B3–B2, mùa khô 2025)", False, True),
        (axes[0, 1], fcc_nir, None, "(b) Tổ hợp màu giả hồng ngoại (B8–B4–B3: tràm đỏ sẫm nhám)", False, False),
        (axes[1, 0], np.where(aoi_mask, vh, np.nan), "viridis", "(c) Radar Sentinel-1 SAR phân cực VH (dB, lọc Refined Lee)", True, True),
        (axes[1, 1], split_grid, split_cmap, "(d) Phân hoạch khối không gian 1×1 km (4-Fold) & đệm 250 m", True, False),
    ]
    for idx_p, (ax, img, cmap, title, show_x, show_y) in enumerate(panels):
        ax.set_facecolor("#ffffff")
        if cmap is None:
            ax.imshow(img, extent=extent, origin="upper")
        elif idx_p == 2:
            im_sar = ax.imshow(img, extent=extent, origin="upper", cmap="magma", vmin=-22.0, vmax=-10.0)
            cbar = fig.colorbar(im_sar, ax=ax, fraction=0.036, pad=0.02)
            cbar.set_label("VH (dB)", fontsize=7.5)
            cbar.ax.tick_params(labelsize=7)
        else:
            ax.imshow(img, extent=extent, origin="upper", cmap=cmap, vmin=0, vmax=5, interpolation="nearest")
            lg_handles = [
                patches.Patch(facecolor="#16a34a", label="Fold 1"),
                patches.Patch(facecolor="#0284c7", label="Fold 2"),
                patches.Patch(facecolor="#facc15", label="Fold 3"),
                patches.Patch(facecolor="#f97316", label="Fold 4"),
                patches.Patch(facecolor="#64748b", label="Đệm 250 m (ignore=255)"),
            ]
            ax.legend(handles=lg_handles, loc="lower right", ncol=3, fontsize=5.5, columnspacing=0.65, handletextpad=0.3, borderpad=0.3, framealpha=0.97)
        aoi_gdf.boundary.plot(ax=ax, color="#0f172a", linewidth=0.95, zorder=10)
        _format_utm_axes(ax, show_y=show_y, show_x=show_x)
        _add_north_arrow_and_scale(ax)
        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=6)

    fig.suptitle("Đặc trưng đa cảm biến VQG Tràm Chim (EPSG:32648) & Cơ chế chia khối chống rò rỉ dữ liệu", fontsize=11.5, fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_ch1_multisensor_spatial_split.png", dpi=450, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def generate_ch1_spectral_signatures() -> None:
    pred26 = np.load(ROOT_DIR / "data" / "outputs" / "anchor_2026" / "pred_2026_stabilized.npy")
    cache26 = ROOT_DIR / "data" / "raw" / "cache" / "5c9769b24cccc38c"
    seasons = [("Mùa khô\n(T1–T3)", "s2_dry.tif"), ("Chuyển mùa\n(T4–T6)", "s2_transition.tif"), ("Mùa lũ\n(T8–T11)", "s2_flood.tif")]

    ndvi_stats: Dict[int, List[Tuple[float, float, float]]] = {c: [] for c in (1, 2, 3, 4)}
    ndvi_dry_arr = None
    for _, fname in seasons:
        with rasterio.open(cache26 / fname) as ds:
            ndvi = ds.read(6).astype(np.float32)  # band 6 = NDVI
            if ndvi_dry_arr is None:
                ndvi_dry_arr = ndvi
            for c in (1, 2, 3, 4):
                vals = ndvi[(pred26 == c) & np.isfinite(ndvi)]
                q25, q50, q75 = np.percentile(vals, [25, 50, 75])
                ndvi_stats[c].append((float(q25), float(q50), float(q75)))

    with rasterio.open(cache26 / "s1_dry.tif") as ds1:
        vh_dry = ds1.read(2).astype(np.float32)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 5.8), dpi=450)
    xs = np.arange(3)
    for c in (1, 2, 3, 4):
        meds = [x[1] for x in ndvi_stats[c]]
        q25s = [x[0] for x in ndvi_stats[c]]
        q75s = [x[2] for x in ndvi_stats[c]]
        line_col = "#ca8a04" if c == 2 else CLASS_COLORS_HEX[c]
        fill_col = "#fde047" if c == 2 else CLASS_COLORS_HEX[c]
        ax1.plot(xs, meds, "o-", color=line_col, linewidth=2.2, markersize=6.5, label=CLASS_NAMES_VN[c])
        ax1.fill_between(xs, q25s, q75s, color=fill_col, alpha=0.18)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([s[0] for s in seasons], fontsize=9.2)
    ax1.set_ylim(-0.35, 0.88)
    ax1.axhline(0.0, color="#94a3b8", linewidth=0.8, linestyle="--")
    ax1.set_ylabel("Chỉ số thực vật NDVI (trung vị ± IQR)", fontsize=9.5)
    ax1.set_title("(a) Chữ ký phổ NDVI theo 3 mùa thủy văn năm 2026", fontsize=10.4, fontweight="bold")
    ax1.legend(loc="lower left", ncol=2, fontsize=8.2, framealpha=0.95)
    ax1.grid(True, alpha=0.25)

    # Scatter plot sample for class 1 vs class 2 (illustrating 1A / 1B vs grass)
    rng = np.random.default_rng(42)
    mask1 = (pred26 == 1) & np.isfinite(ndvi_dry_arr) & np.isfinite(vh_dry)
    mask2 = (pred26 == 2) & np.isfinite(ndvi_dry_arr) & np.isfinite(vh_dry)
    idx1 = np.flatnonzero(mask1)
    idx2 = np.flatnonzero(mask2)
    s1_idx = rng.choice(idx1, size=min(1400, len(idx1)), replace=False)
    s2_idx = rng.choice(idx2, size=min(1400, len(idx2)), replace=False)

    ax2.scatter(ndvi_dry_arr.ravel()[s2_idx], vh_dry.ravel()[s2_idx], s=8, alpha=0.42, color="#facc15", edgecolors="#a16207", linewidths=0.2, label="Cỏ ngập nước (tán xạ thân gỗ thấp)")
    ax2.scatter(ndvi_dry_arr.ravel()[s1_idx], vh_dry.ravel()[s1_idx], s=9, alpha=0.52, color="#16a34a", edgecolors="#14532d", linewidths=0.2, label="Rừng tràm (1A tán kín & 1B tràm thưa)")

    # Physical threshold guides
    ax2.axvline(0.55, color="#15803d", linestyle="--", linewidth=1.2)
    ax2.axvline(0.45, color="#2563eb", linestyle=":", linewidth=1.2)
    ax2.axhline(-15.8, color="#dc2626", linestyle="--", linewidth=1.2)
    ax2.add_patch(patches.Rectangle((0.45, -15.8), 0.10, 6.8, facecolor="#22c55e", alpha=0.10, edgecolor="#16a34a", linestyle="--", lw=1.0))
    ax2.text(0.50, -9.8, "Vùng hạt giống 1B\n(Tràm thưa/non)", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#14532d", bbox=dict(boxstyle="round,pad=0.25", fc="#f0fdf4", ec="#16a34a", lw=0.8))
    ax2.text(0.71, -9.8, "Nhóm 1A\n(Tràm tán kín)", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#14532d", bbox=dict(boxstyle="round,pad=0.25", fc="#dcfce7", ec="#15803d", lw=0.8))
    ax2.text(0.24, -15.5, "VH = -15,8 dB", ha="left", va="bottom", fontsize=7.8, fontweight="bold", color="#b91c1c")

    ax2.set_xlim(0.20, 0.85)
    ax2.set_ylim(-23.0, -9.0)
    ax2.set_xlabel("NDVI mùa khô (Sentinel-2)", fontsize=9.5)
    ax2.set_ylabel("Tán xạ ngược Radar S1 VH (dB)", fontsize=9.5)
    ax2.set_title("(b) Không gian tách Tràm thưa (1B) khỏi Cỏ ngập nước", fontsize=10.4, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=8.0, framealpha=0.95)
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_ch1_spectral_signatures_4class.png", dpi=450, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def _draw_box(ax, x, y, w, h, title, lines, fc="#f8fafc", ec="#334155", tc="#0f172a", title_size=8.8, body_size=7.4, lw=1.4):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
    ax.add_patch(box)
    cy_title = y + h - 0.16 * h if lines else y + h * 0.5
    ax.text(x + w / 2.0, cy_title, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=tc, zorder=4)
    if lines:
        body = "\n".join(lines)
        ax.text(x + w / 2.0, y + h * 0.41, body, ha="center", va="center", fontsize=body_size, color="#1e293b", linespacing=1.32, zorder=4)


def _draw_actor(ax, x, y, label):
    # Stick figure UML actor centered at x, y
    ax.add_patch(patches.Circle((x, y + 0.55), 0.22, facecolor="#f8fafc", edgecolor="#0f172a", lw=1.5, zorder=5))
    ax.plot([x, x], [y + 0.33, y - 0.15], color="#0f172a", lw=1.5, zorder=5)
    ax.plot([x - 0.28, x + 0.28], [y + 0.15, y + 0.15], color="#0f172a", lw=1.5, zorder=5)
    ax.plot([x, x - 0.24], [y - 0.15, y - 0.52], color="#0f172a", lw=1.5, zorder=5)
    ax.plot([x, x + 0.24], [y - 0.15, y - 0.52], color="#0f172a", lw=1.5, zorder=5)
    ax.text(x, y - 0.72, label, ha="center", va="top", fontsize=8.0, fontweight="bold", color="#0f172a", linespacing=1.25)


def generate_se_usecase() -> None:
    fig, ax = plt.subplots(figsize=(12.0, 6.8), dpi=450)
    ax.set_xlim(0.45, 14.45)
    ax.set_ylim(0.20, 8.35)
    ax.axis("off")

    # System boundary
    sys_box = FancyBboxPatch((2.9, 0.35), 9.1, 7.8, boxstyle="round,pad=0.05,rounding_size=0.18", facecolor="#f8fafc", edgecolor="#0f172a", linewidth=1.8, zorder=1)
    ax.add_patch(sys_box)
    ax.text(7.45, 7.86, "HỆ THỐNG WEBGIS GIÁM SÁT RỪNG TRÀM VQG TRÀM CHIM (NLCNPM23CS-28)", ha="center", va="center", fontsize=9.6, fontweight="bold", color="#0f172a")

    # Sub-panels inside system
    panels = [
        (3.2, 5.25, 8.5, 2.30, "Phân hệ 1: Phân tích & Biến động Không gian", "#ecfdf5", "#16a34a"),
        (3.2, 2.65, 8.5, 2.35, "Phân hệ 2: Mini QGIS & Học chủ động (4 lớp)", "#eff6ff", "#0284c7"),
        (3.2, 0.55, 8.5, 1.85, "Phân hệ 3: Luận văn, Sơ đồ & Xuất dữ liệu", "#fefce8", "#ca8a04"),
    ]
    for x, y, w, h, lbl, fc, ec in panels:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.12", facecolor=fc, edgecolor=ec, linestyle="--", lw=1.1, zorder=2))
        ax.text(x + 0.18, y + h - 0.22, lbl, ha="left", va="center", fontsize=8.0, fontweight="bold", color=ec, zorder=3)

    # Carefully sized & positioned ellipses so text never touches border and connectors never cross ellipses
    ucs = [
        # (id, cx, cy, w, h, label)
        ("uc1", 5.25, 6.55, 3.35, 0.72, "Chọn/vẽ AOI & Soi cảnh\n(Preflight S2/S1)"),
        ("uc2", 9.60, 6.55, 3.45, 0.72, "Phân tích GPU 4 lớp &\nLưới 50×50 m"),
        ("uc3", 7.45, 5.72, 4.10, 0.68, "Xem ảnh 2,5 m GEE &\nSo sánh biến động 2 kỳ"),
        ("uc4", 5.25, 4.02, 3.40, 0.72, "Soi B8-B4-B3/SWIR &\nĐũa thần phổ Z-score"),
        ("uc5", 9.60, 4.02, 3.45, 0.72, "Duyệt 1-Click 30 mảng\nAI bất đồng (1..4)"),
        ("uc6", 7.45, 3.16, 4.15, 0.68, "Chuẩn hóa mẫu, Ép mask &\nTrain nóng RF/U-Net"),
        ("uc7", 5.25, 1.32, 3.35, 0.72, "Xem biểu đồ Luận văn\nđồng bộ theo AOI"),
        ("uc8", 9.60, 1.32, 3.45, 0.72, "Xuất gói QGIS (.zip),\nLaTeX & Word (.docx)"),
    ]
    uc_pos = {}
    for uid, cx, cy, w, h, lbl in ucs:
        el = patches.Ellipse((cx, cy), w, h, facecolor="#ffffff", edgecolor="#334155", linewidth=1.25, zorder=4)
        ax.add_patch(el)
        ax.text(cx, cy, lbl, ha="center", va="center", fontsize=7.4, fontweight="bold", color="#0f172a", linespacing=1.18, zorder=5)
        uc_pos[uid] = (cx, cy, w / 2.0, h / 2.0)

    # Actors cleanly outside frame
    _draw_actor(ax, 1.25, 6.0, "Cán bộ Bảo tồn /\nNhà nghiên cứu")
    _draw_actor(ax, 1.25, 2.75, "Chuyên gia\nHiệu chỉnh nhãn")
    _draw_actor(ax, 13.65, 5.7, "Google Earth\nEngine Cloud")

    # Orthogonal/routed or clean non-crossing connectors
    for uid, x_off in [("uc1", 0), ("uc2", 0), ("uc3", 0)]:
        ux, uy, uw, uh = uc_pos[uid]
        if uid in ("uc1", "uc3"):
            ax.plot([1.70, ux - uw], [5.95, uy], color="#475569", lw=1.05, zorder=3)
        else:
            # Route over top of uc1 to uc2 cleanly
            ax.plot([1.70, 3.10, 7.45, ux - uw * 0.5], [6.25, 7.15, 7.15, uy + uh * 0.7], color="#475569", lw=1.05, zorder=3)

    for uid in ("uc7", "uc8"):
        ux, uy, uw, uh = uc_pos[uid]
        if uid == "uc7":
            ax.plot([1.70, 2.38, 2.38, ux - uw], [5.85, 5.85, 1.32, uy], color="#475569", lw=1.05, zorder=3)
        else:
            ax.plot([1.70, 2.38, 2.38, 7.45, ux], [5.85, 5.85, 0.72, 0.72, uy - uh], color="#475569", lw=1.05, zorder=3)

    for uid in ("uc4", "uc5", "uc6"):
        ux, uy, uw, uh = uc_pos[uid]
        if uid in ("uc4", "uc6"):
            ax.plot([1.70, ux - uw], [2.85, uy], color="#0284c7", lw=1.05, zorder=3)
        else:
            ax.plot([1.70, 3.10, 7.45, ux - uw * 0.45], [3.10, 4.65, 4.65, uy + uh * 0.75], color="#0284c7", lw=1.05, zorder=3)

    # GEE connects from right actor cleanly to uc2 and uc3 without crossing uc1/uc2
    for uid in ("uc2", "uc3"):
        ux, uy, uw, uh = uc_pos[uid]
        if uid == "uc2":
            ax.plot([13.20, ux + uw], [5.85, uy], color="#15803d", linestyle="-.", lw=1.1, zorder=3)
        else:
            ax.plot([13.20, ux + uw], [5.55, uy], color="#15803d", linestyle="-.", lw=1.1, zorder=3)

    ax.set_title("Sơ đồ Use Case tổng quát hệ thống WebGIS Phân tích Rừng tràm VQG Tràm Chim", fontsize=11.0, fontweight="bold", pad=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_se_usecase.png", dpi=450, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def generate_system_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.6, 6.4), dpi=450)
    ax.set_xlim(0.10, 14.40)
    ax.set_ylim(0.25, 6.95)
    ax.axis("off")

    # Docker Compose boundary
    dock = FancyBboxPatch((3.65, 0.35), 7.65, 6.35, boxstyle="round,pad=0.05,rounding_size=0.16", facecolor="#f8fafc", edgecolor="#0284c7", linewidth=1.7, linestyle="--", zorder=1)
    ax.add_patch(dock)
    ax.text(7.48, 6.45, "Mạng nội bộ Docker Compose (5 Containers)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0369a1")

    # Layer 1: Client
    _draw_box(
        ax, 0.25, 2.2, 2.95, 3.3,
        "Client Browser (WebGIS)",
        [
            "React 18 + Vite 5 + Nginx",
            "MapLibre GL + Deck.gl 3D",
            "Mini QGIS (Đũa thần / 1-Click)",
            "So sánh rèm A|B & Ảnh 2,5 m",
            "Tab Luận văn đồng bộ AOI",
        ],
        fc="#eff6ff", ec="#1d4ed8", tc="#1e3a8a", title_size=9.0, body_size=7.4,
    )

    # Layer 2: Frontend proxy + FastAPI + Redis
    _draw_box(
        ax, 3.95, 4.45, 3.25, 1.65,
        "1. frontend (Nginx :5173)",
        [
            "Static SPA bundle & Proxy /api/*",
            "Nâng cấp WebSocket /api/ws/*",
        ],
        fc="#ffffff", ec="#0284c7", tc="#0369a1", title_size=8.6, body_size=7.3,
    )
    _draw_box(
        ax, 3.95, 2.40, 3.25, 1.75,
        "2. fastapi_app (API :8001)",
        [
            "FastAPI Async REST + WebSocket",
            "Preflight GEE, Đũa thần <30ms",
            "Duyệt bất đồng & Xuất .docx",
        ],
        fc="#ecfdf5", ec="#15803d", tc="#14532d", title_size=8.6, body_size=7.3,
    )
    _draw_box(
        ax, 3.95, 0.60, 3.25, 1.50,
        "3. redis (Redis 7 :6379)",
        [
            "Hàng đợi tác vụ Celery Broker",
            "Pub/Sub tiến trình thời gian thực",
        ],
        fc="#fff7ed", ec="#ea580c", tc="#9a3412", title_size=8.6, body_size=7.3,
    )

    # Layer 3: Celery Worker GPU + PostGIS
    _draw_box(
        ax, 7.75, 3.35, 3.30, 2.75,
        "4. celery_worker (GPU CUDA)",
        [
            "NVIDIA GTX 1650 (4 GB VRAM)",
            "ONNX CUDA batch=8 + RF + LightGBM",
            "Hậu xử lý Nước/Đê & Mật độ 50 m",
            "Shapely 2 + Pyogrio (8,60–9,12 s)",
            "Fine-tune nóng U-Net + TTA",
        ],
        fc="#f0fdf4", ec="#16a34a", tc="#14532d", title_size=8.6, body_size=7.3,
    )
    _draw_box(
        ax, 7.75, 0.60, 3.30, 2.35,
        "5. postgres_postgis (PG16 + PostGIS)",
        [
            "aoi_queries (AOI EPSG:4326)",
            "tasks (status, GeoJSON/TIF, stats)",
            "training_labels (khóa split='test')",
            "model_versions (trọng số & rollback)",
        ],
        fc="#fefce8", ec="#ca8a04", tc="#713f12", title_size=8.5, body_size=7.3,
    )

    # External GEE + Shared Disk Cache
    _draw_box(
        ax, 11.65, 3.65, 2.60, 2.45,
        "Google Earth Engine",
        [
            "Sentinel-2 L2A (Cloud Score+)",
            "Sentinel-1 SAR (Refined Lee)",
            "CHIRPS Precipitation (0,05°)",
            "Composite EPSG:32648 10 m",
        ],
        fc="#f5f3ff", ec="#7c3aed", tc="#4c1d95", title_size=8.8, body_size=7.2,
    )
    _draw_box(
        ax, 11.65, 0.85, 2.60, 2.25,
        "Volumes & Model Cache",
        [
            "data/raw/cache/ (2023–2026)",
            "champion_rf/lgbm & .onnx",
            "data/outputs/thesis_package/",
        ],
        fc="#f1f5f9", ec="#475569", tc="#0f172a", title_size=8.6, body_size=7.2,
    )

    # Arrows
    arrow_kw = dict(arrowstyle="-|>,head_width=0.25,head_length=0.4", lw=1.4, color="#334155")
    ax.annotate("", xy=(3.95, 5.15), xytext=(3.20, 4.35), arrowprops=arrow_kw)
    ax.annotate("", xy=(5.55, 4.15), xytext=(5.55, 4.45), arrowprops=arrow_kw)
    ax.annotate("", xy=(5.55, 2.10), xytext=(5.55, 2.40), arrowprops=arrow_kw)
    ax.annotate("", xy=(7.75, 4.20), xytext=(7.20, 1.45), arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.4", lw=1.4, color="#ea580c"))
    ax.annotate("", xy=(7.75, 1.85), xytext=(7.20, 2.95), arrowprops=arrow_kw)
    ax.annotate("", xy=(9.40, 2.95), xytext=(9.40, 3.35), arrowprops=arrow_kw)
    ax.annotate("", xy=(11.65, 4.90), xytext=(11.05, 4.90), arrowprops=dict(arrowstyle="<|-|>,head_width=0.22,head_length=0.35", lw=1.4, color="#7c3aed"))
    ax.annotate("", xy=(11.65, 2.00), xytext=(11.05, 3.90), arrowprops=arrow_kw)

    ax.set_title("Kiến trúc phân tầng hệ thống WebGIS, Cơ sở dữ liệu PostGIS và AI Worker GPU", fontsize=11.0, fontweight="bold", y=0.98)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_system_architecture.png", dpi=450, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def _draw_erd_table(ax, x, y, w, title, cols, header_col="#1e3a8a", bg="#ffffff"):
    row_h = 0.31
    hdr_h = 0.42
    tot_h = hdr_h + len(cols) * row_h + 0.08
    ax.add_patch(FancyBboxPatch((x, y), w, tot_h, boxstyle="round,pad=0.0,rounding_size=0.08", facecolor=bg, edgecolor=header_col, lw=1.5, zorder=3))
    ax.add_patch(patches.Rectangle((x, y + tot_h - hdr_h), w, hdr_h, facecolor=header_col, edgecolor=header_col, lw=0.8, zorder=4))
    ax.text(x + w / 2.0, y + tot_h - hdr_h / 2.0, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#ffffff", zorder=5)
    for i, (kflag, cname, ctype) in enumerate(cols):
        ry = y + tot_h - hdr_h - (i + 0.5) * row_h - 0.04
        if i > 0:
            ax.plot([x + 0.05, x + w - 0.05], [ry + row_h * 0.5, ry + row_h * 0.5], color="#e2e8f0", lw=0.7, zorder=4)
        k_col = "#b91c1c" if kflag == "PK" else ("#0284c7" if kflag == "FK" else "#64748b")
        if kflag:
            ax.text(x + 0.16, ry, kflag, ha="left", va="center", fontsize=7.0, fontweight="bold", color=k_col, zorder=5)
        ax.text(x + 0.62, ry, cname, ha="left", va="center", fontsize=7.5, fontweight="bold" if kflag else "normal", color="#0f172a", zorder=5)
        ax.text(x + w - 0.14, ry, ctype, ha="right", va="center", fontsize=7.0, color="#475569", zorder=5)
    return tot_h


def generate_postgis_erd() -> None:
    fig, ax = plt.subplots(figsize=(12.2, 6.8), dpi=450)
    ax.set_xlim(0.15, 14.95)
    ax.set_ylim(0.25, 8.10)
    ax.axis("off")

    _draw_erd_table(
        ax, 0.3, 4.75, 5.7, "aoi_queries (Vùng truy vấn AOI)",
        [
            ("PK", "id", "UUID"),
            ("", "geom", "GEOMETRY(MultiPolygon, 4326)"),
            ("", "start_date", "DATE NOT NULL"),
            ("", "end_date", "DATE NOT NULL"),
            ("", "created_at", "TIMESTAMP (UTC)"),
        ],
        header_col="#0369a1",
    )
    _draw_erd_table(
        ax, 8.4, 4.15, 6.4, "tasks (Tác vụ suy luận & biến động)",
        [
            ("PK", "id", "UUID"),
            ("FK", "aoi_query_id", "UUID → aoi_queries.id"),
            ("", "celery_task_id", "VARCHAR(120)"),
            ("", "status", "PENDING/RUNNING/SUCCESS/FAILED"),
            ("", "result_geojson_url", "TEXT"),
            ("", "result_tiff_url", "TEXT"),
            ("", "summary_stats", "JSONB (ha, % phủ, độ mờ)"),
            ("", "error_message", "TEXT"),
            ("", "created_at / updated_at", "TIMESTAMP"),
        ],
        header_col="#15803d",
    )
    _draw_erd_table(
        ax, 0.3, 0.45, 5.9, "training_labels (Kho mẫu nhãn & Khóa tập Test)",
        [
            ("PK", "id", "UUID"),
            ("", "geom", "GEOMETRY(Geometry, 4326)"),
            ("", "class_id", "INTEGER (1..4)"),
            ("", "split", "train / val / test (Khóa HTTP 403)"),
            ("", "label_source", "slic_auto / web_ui / gps_field"),
            ("", "block_id", "VARCHAR (Lưới khối 1×1 km)"),
            ("", "confidence", "FLOAT [0..1]"),
        ],
        header_col="#7c3aed",
    )
    _draw_erd_table(
        ax, 8.4, 0.45, 6.4, "model_versions (Lịch sử mô hình & Rollback)",
        [
            ("PK", "id", "UUID"),
            ("", "version_tag", "VARCHAR(64) UNIQUE"),
            ("", "encoder_name", "ResNet34 + Ensemble RF/LGBM"),
            ("", "data_hash", "VARCHAR(64)"),
            ("", "config / metrics", "JSONB (mIoU, F1, OA)"),
            ("", "is_active", "BOOLEAN (Chuyển phiên bản)"),
            ("", "weights_path", "TEXT (.onnx / .pt / .joblib)"),
        ],
        header_col="#b45309",
    )

    # 1:N Relationship line aoi_queries -> tasks
    ax.plot([6.0, 7.2, 7.2, 8.4], [5.85, 5.85, 6.35, 6.35], color="#0f172a", lw=1.7, zorder=2)
    ax.text(6.3, 6.02, "1", fontsize=8.5, fontweight="bold", color="#0f172a")
    ax.text(8.05, 6.52, "N", fontsize=8.5, fontweight="bold", color="#0f172a")
    ax.plot([8.16, 8.4], [6.48, 6.35], color="#0f172a", lw=1.5, zorder=2)
    ax.plot([8.16, 8.4], [6.22, 6.35], color="#0f172a", lw=1.5, zorder=2)

    # Logical workflow link comfortably inside wide 2.2-unit gap (6.2 .. 8.4)
    ax.annotate("", xy=(8.4, 1.65), xytext=(6.2, 1.65), arrowprops=dict(arrowstyle="-|>", linestyle="--", lw=1.4, color="#6d28d9"))
    ax.text(7.3, 1.85, "Huấn luyện\n(chỉ split ≠ test)", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#5b21b6", bbox=dict(boxstyle="round,pad=0.2", fc="#f5f3ff", ec="#ddd6fe"))

    ax.set_title("Sơ đồ thực thể kết hợp (ERD) cơ sở dữ liệu không gian PostgreSQL 16 + PostGIS 3.4", fontsize=11.0, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_se_postgis_erd.png", dpi=450, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def generate_sequence_predict() -> None:
    fig, ax = plt.subplots(figsize=(11.6, 6.6), dpi=450)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    lifelines = [
        (1.2, "Người dùng /\nWebGIS React", "#eff6ff", "#1d4ed8"),
        (4.1, "FastAPI\n(:8001 + WS)", "#ecfdf5", "#15803d"),
        (6.8, "PostgreSQL /\nPostGIS", "#fefce8", "#ca8a04"),
        (9.5, "Redis 7\n(Queue+PubSub)", "#fff7ed", "#ea580c"),
        (12.5, "Celery Worker\n(GPU GTX 1650)", "#f5f3ff", "#7c3aed"),
    ]
    for lx, lbl, fc, ec in lifelines:
        _draw_box(ax, lx - 1.05, 7.05, 2.1, 0.78, lbl, [], fc=fc, ec=ec, tc="#0f172a", title_size=8.2)
        ax.plot([lx, lx], [0.45, 7.05], color="#94a3b8", linestyle="--", lw=1.2, zorder=1)

    msgs = [
        (6.55, 1.2, 4.1, "1. POST /api/predict (aoi_geojson, 2025-01..03, 50m)", "#1d4ed8", False),
        (5.95, 4.1, 6.8, "2. INSERT aoi_queries + tasks (PENDING)", "#b45309", False),
        (5.38, 4.1, 9.5, "3. Đẩy job Celery (queue default)", "#ea580c", False),
        (4.82, 4.1, 1.2, "4. HTTP 202 Accepted {task_id} (không treo UI)", "#15803d", True),
        (4.25, 1.2, 4.1, "5. Kết nối WebSocket /api/ws/{task_id}", "#1d4ed8", False),
        (3.68, 9.5, 12.5, "6. Nạp composite GEE S2/S1 từ cache hoặc đám mây (10%)", "#7c3aed", False),
        (3.05, 12.5, 12.5, "7. Suy luận ONNX CUDA batch=8 + RF/LGBM (72%)", "#6d28d9", False),
        (2.42, 12.5, 12.5, "8. Tách Nước/Đê & Vector Pyogrio 50×50m (85% → 94%)", "#6d28d9", False),
        (1.75, 12.5, 6.8, "9. Lưu GeoJSON/TIF & UPDATE tasks = SUCCESS", "#15803d", False),
        (1.18, 12.5, 9.5, "10. Publish sự kiện hoàn tất (100%, 8,6–9,1 s)", "#ea580c", False),
        (0.68, 9.5, 1.2, "11. Đẩy tiến trình & bản đồ về trình duyệt tức thì", "#15803d", True),
    ]
    for y, x0, x1, txt, col, dashed in msgs:
        ls = "--" if dashed else "-"
        if abs(x0 - x1) < 0.1:
            # Self-call loop on worker
            ax.plot([x0, x0 + 0.85, x0 + 0.85, x0 + 0.08], [y + 0.12, y + 0.12, y - 0.12, y - 0.12], color=col, lw=1.3, zorder=3)
            ax.annotate("", xy=(x0 + 0.02, y - 0.12), xytext=(x0 + 0.25, y - 0.12), arrowprops=dict(arrowstyle="-|>,head_width=0.2,head_length=0.3", lw=1.3, color=col))
            ax.text(x0 - 0.12, y, txt, ha="right", va="center", fontsize=7.5, fontweight="bold", color=col, bbox=dict(boxstyle="round,pad=0.15", fc="#ffffff", ec="none"))
        else:
            ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", lw=1.4, linestyle=ls, color=col), zorder=3)
            mx = (x0 + x1) / 2.0
            ax.text(mx, y + 0.11, txt, ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0f172a", bbox=dict(boxstyle="round,pad=0.12", fc="#ffffff", ec="none"), zorder=4)

    ax.set_title("Sơ đồ tuần tự xử lý tác vụ bất đồng bộ trên GPU và đồng bộ WebSocket thời gian thực", fontsize=10.8, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_se_sequence_predict.png", dpi=450, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def generate_ai_pipeline_clean() -> None:
    fig, ax = plt.subplots(figsize=(12.0, 6.2), dpi=450)
    ax.set_xlim(0, 15.6)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    boxes = [
        (0.2, 2.35, 2.55, 2.8, "1. Dữ liệu GEE\nđa mùa", ["Sentinel-2 L2A", "Cloud Score+", "Sentinel-1 SAR", "Refined Lee 3×3", "37 kênh EPSG:32648"], "#eff6ff", "#1d4ed8", "#1e3a8a"),
        (3.35, 2.35, 2.65, 2.8, "2. Tự gán nhãn\n1A / 1B & Nước", ["30.484 SLIC", "Bỏ qua 7.278 ô đổi", "1A: NDVI > 0,55", "1B: VH > -15,8 dB", "Tách kênh/đê MNDWI"], "#f0fdf4", "#15803d", "#14532d"),
        (6.6, 2.35, 2.60, 2.8, "3. Chống rò rỉ\n& Huấn luyện", ["Khối 1×1 km", "Đệm 250 m (255)", "RF + LightGBM", "ResNet34-UNet", "Val F1 = 0,9600"], "#fefce8", "#ca8a04", "#713f12"),
        (9.8, 2.35, 2.55, 2.8, "4. Suy luận GPU\nONNX CUDA", ["GTX 1650 CUDA", "Batch chunk_size=8", "4-View TTA", "Hiệu chuẩn xác suất", "Đạt ~99% GPU util"], "#f5f3ff", "#7c3aed", "#4c1d95"),
        (12.95, 2.35, 2.45, 2.8, "5. Lưới 50×50 m\n& QĐ 1106", ["eff = 0,5H + 0,5S", "Pyogrio 8,6–9,1 s", "Chuỗi 2023–2026", "CV sinh thái 5,47%", "Đối chiếu QĐ 1106"], "#ecfeff", "#0284c7", "#0c4a6e"),
    ]
    for x, y, w, h, title, lines, fc, ec, tc in boxes:
        _draw_box(ax, x, y, w, h, title, lines, fc=fc, ec=ec, tc=tc, title_size=9.2, body_size=7.9, lw=1.6)

    # Clear arrows between boxes
    gaps = [(2.75, 3.35), (6.0, 6.6), (9.2, 9.8), (12.35, 12.95)]
    for x0, x1 in gaps:
        ax.annotate("", xy=(x1 - 0.04, 3.75), xytext=(x0 + 0.04, 3.75), arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.4", lw=2.0, color="#334155"), zorder=5)

    # Bottom Active Learning Loop
    _draw_box(
        ax, 2.2, 0.35, 11.2, 1.35,
        "Vòng lặp Học chủ động Mini QGIS trên WebGIS",
        [
            "Đũa thần phổ Z-score (<30 ms) • Duyệt 1-Click 30 mảng AI bất đồng (phím 1..4) • Chuẩn hóa & Khóa Test • Train nóng + Rollback an toàn",
        ],
        fc="#fff7ed", ec="#ea580c", tc="#9a3412", title_size=9.0, body_size=7.8, lw=1.5,
    )
    ax.annotate("", xy=(4.65, 2.35), xytext=(4.65, 1.72), arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.35", lw=1.6, linestyle="--", color="#ea580c"))
    ax.annotate("", xy=(7.9, 2.35), xytext=(7.9, 1.72), arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.35", lw=1.6, linestyle="--", color="#ea580c"))
    ax.annotate("", xy=(11.1, 1.72), xytext=(11.1, 2.35), arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.35", lw=1.6, linestyle="--", color="#0284c7"))

    ax.set_title("Quy trình tổng thể xử lý dữ liệu đa cảm biến, học chủ động và suy luận 4 lớp Mốc chuẩn 2026", fontsize=11.0, fontweight="bold", y=0.98)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_ai_pipeline_2026.png", dpi=450, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def generate_4class_spatial_maps() -> None:
    aoi_gdf = gpd.read_file(ROOT_DIR / "data" / "tram_chim_aoi.geojson").to_crs("EPSG:32648")
    with rasterio.open(ROOT_DIR / "data" / "outputs" / "final_ready" / "tramchim_2025_classification_4class.tif") as ds:
        bounds = ds.bounds
    extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]
    cmap4 = ListedColormap(["#ffffff", "#16a34a", "#facc15", "#0284c7", "#9333ea"])

    years = [2023, 2024, 2025, 2026]
    stats_label = {
        2023: "Tràm: 2.624,30 ha | Cỏ: 3.883,38 ha\nNước: 589,20 ha | Đất/Đê: 59,68 ha",
        2024: "Tràm: 2.638,89 ha | Cỏ: 4.301,80 ha\nNước: 92,20 ha | Đất/Đê: 123,67 ha",
        2025: "Tràm: 2.855,21 ha | Cỏ: 4.147,56 ha\nNước: 79,63 ha | Đất/Đê: 74,16 ha",
        2026: "Tràm: 2.921,75 ha | Cỏ: 4.044,22 ha\nNước: 107,64 ha | Đất/Đê: 82,95 ha",
    }

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 9.4), dpi=600)
    for idx, yr in enumerate(years):
        ax = axes[idx // 2, idx % 2]
        pred = np.load(ROOT_DIR / "data" / "outputs" / "anchor_2026" / f"pred_{yr}_stabilized.npy")
        ax.set_facecolor("#ffffff")
        ax.imshow(pred, extent=extent, origin="upper", cmap=cmap4, vmin=0, vmax=4, interpolation="nearest")
        aoi_gdf.boundary.plot(ax=ax, color="#0f172a", linewidth=0.95, zorder=10)
        _format_utm_axes(ax, show_y=(idx % 2 == 0), show_x=(idx // 2 == 1))
        _add_north_arrow_and_scale(ax)
        ax.set_title(f"Năm {yr} — Lớp phủ 4 lớp (10 m)", fontsize=9.8, fontweight="bold", pad=5)
        ax.text(
            567200, 1177550, stats_label[yr], ha="right", va="bottom", fontsize=6.5, fontweight="bold",
            color="#0f172a", bbox=dict(boxstyle="round,pad=0.24", fc="#ffffff", ec="#94a3b8", alpha=0.96), zorder=12,
        )

    handles = [patches.Patch(facecolor=CLASS_COLORS_HEX[c], edgecolor="#334155", linewidth=0.6, label=f"{c}. {CLASS_NAMES_VN[c]}") for c in (1, 2, 3, 4)]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9.0, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Bản đồ phân bố không gian 4 lớp phủ VQG Tràm Chim giai đoạn 2023–2026 (Mô hình Mốc chuẩn 2026)", fontsize=11.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0.03, 1, 0.98])
    fig.savefig(OUT_DIR / "fig_map_4class_2023_2026_600dpi.png", dpi=600, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def generate_density_and_change_maps() -> None:
    aoi_gdf = gpd.read_file(ROOT_DIR / "data" / "tram_chim_aoi.geojson").to_crs("EPSG:32648")
    g23 = gpd.read_file(ROOT_DIR / "data" / "outputs" / "final_ready" / "tramchim_2023_melaleuca_density_50m.geojson").to_crs("EPSG:32648")
    g26 = gpd.read_file(ROOT_DIR / "data" / "outputs" / "final_ready" / "tramchim_2026_melaleuca_density_50m.geojson").to_crs("EPSG:32648")

    # Compute effective density 0.5*hard + 0.5*soft
    g23["eff"] = 0.5 * g23["melaleuca_pct"].astype(float) + 0.5 * g23["soft_density_pct"].astype(float)
    g26["eff"] = 0.5 * g26["melaleuca_pct"].astype(float) + 0.5 * g26["soft_density_pct"].astype(float)

    # Spatial cell key by snapped rounded UTM centroid (nearest 10 m)
    g23["key"] = list(zip(np.round(g23.geometry.centroid.x, -1).astype(int), np.round(g23.geometry.centroid.y, -1).astype(int)))
    g26["key"] = list(zip(np.round(g26.geometry.centroid.x, -1).astype(int), np.round(g26.geometry.centroid.y, -1).astype(int)))
    map23 = dict(zip(g23["key"], g23["eff"]))
    map26 = dict(zip(g26["key"], g26["eff"]))

    # Union of 2023 and 2026 cells for ΔDensity
    g_union = g26.copy()
    keys_26 = set(g26["key"])
    only23 = g23[~g23["key"].isin(keys_26)].copy()
    if len(only23) > 0:
        g_union = gpd.pd.concat([g26[["geometry", "key"]], only23[["geometry", "key"]]], ignore_index=True)
    g_union["delta"] = [map26.get(k, 0.0) - map23.get(k, 0.0) for k in g_union["key"]]

    def _d_col(dc: str) -> str:
        if dc == "Thưa":
            return "#a5d6a7"
        if dc == "Trung bình":
            return "#43a047"
        return "#1b5e20"

    g26["col"] = [ _d_col(str(x)) for x in g26["density_class"] ]

    def _chg_col(d: float) -> str:
        if d >= 10.0:
            return "#15803d"
        if d <= -10.0:
            return "#dc2626"
        return "#fde047"

    g_union["col"] = [_chg_col(float(d)) for d in g_union["delta"]]
    n_gain = int((g_union["delta"] >= 10.0).sum())
    n_stab = int(((g_union["delta"] > -10.0) & (g_union["delta"] < 10.0)).sum())
    n_loss = int((g_union["delta"] <= -10.0).sum())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 6.4), dpi=600)
    for ax in (ax1, ax2):
        ax.set_facecolor("#ffffff")
    g26.plot(ax=ax1, color=g26["col"], edgecolor="none")
    aoi_gdf.boundary.plot(ax=ax1, color="#0f172a", linewidth=0.95, zorder=10)
    _format_utm_axes(ax1, show_y=True, show_x=True)
    _add_north_arrow_and_scale(ax1)
    ax1.set_title("(a) Mật độ Rừng tràm lưới 50×50 m năm 2026 (18.482 ô)", fontsize=10.2, fontweight="bold")
    lg1 = [
        patches.Patch(facecolor="#a5d6a7", edgecolor="#475569", lw=0.5, label="Thưa (<30%: 3.868)"),
        patches.Patch(facecolor="#43a047", edgecolor="#1e293b", lw=0.5, label="TB (30–60%: 2.675)"),
        patches.Patch(facecolor="#1b5e20", edgecolor="#0f172a", lw=0.5, label="Dày (≥60%: 11.939)"),
    ]
    ax1.legend(handles=lg1, loc="lower right", ncol=2, fontsize=6.4, framealpha=0.97)

    g_union.plot(ax=ax2, color=g_union["col"], edgecolor="none")
    aoi_gdf.boundary.plot(ax=ax2, color="#0f172a", linewidth=0.95, zorder=10)
    _format_utm_axes(ax2, show_y=False, show_x=True)
    _add_north_arrow_and_scale(ax2)
    ax2.set_title("(b) Biến động mật độ Rừng tràm ô 50×50 m (2023 → 2026)", fontsize=10.2, fontweight="bold")
    lg2 = [
        patches.Patch(facecolor="#15803d", edgecolor="#0f172a", lw=0.5, label=f"Tăng ≥+10% ({n_gain:,})".replace(",", ".")),
        patches.Patch(facecolor="#fde047", edgecolor="#713f12", lw=0.5, label=f"Ổn định ({n_stab:,})".replace(",", ".")),
        patches.Patch(facecolor="#dc2626", edgecolor="#7f1d1d", lw=0.5, label=f"Giảm ≤-10% ({n_loss:,})".replace(",", ".")),
    ]
    ax2.legend(handles=lg2, loc="lower right", ncol=2, fontsize=6.4, framealpha=0.97)

    fig.suptitle("Bản đồ mật độ lai Sub-pixel 50×50 m năm 2026 & Biến động không gian giai đoạn 2023–2026", fontsize=11.4, fontweight="bold", y=0.985)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_map_density50m_change_600dpi.png", dpi=600, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def generate_grass_density_and_change_maps() -> None:
    aoi_gdf = gpd.read_file(ROOT_DIR / "data" / "tram_chim_aoi.geojson").to_crs("EPSG:32648")
    g23 = gpd.read_file(ROOT_DIR / "data" / "outputs" / "final_ready" / "tramchim_2023_grass_density_50m.geojson").to_crs("EPSG:32648")
    g26 = gpd.read_file(ROOT_DIR / "data" / "outputs" / "final_ready" / "tramchim_2026_grass_density_50m.geojson").to_crs("EPSG:32648")

    g23["eff"] = 0.5 * g23["wetland_grass_pct"].astype(float) + 0.5 * g23["soft_density_pct"].astype(float)
    g26["eff"] = 0.5 * g26["wetland_grass_pct"].astype(float) + 0.5 * g26["soft_density_pct"].astype(float)

    g23["key"] = list(zip(np.round(g23.geometry.centroid.x, -1).astype(int), np.round(g23.geometry.centroid.y, -1).astype(int)))
    g26["key"] = list(zip(np.round(g26.geometry.centroid.x, -1).astype(int), np.round(g26.geometry.centroid.y, -1).astype(int)))
    map23 = dict(zip(g23["key"], g23["eff"]))
    map26 = dict(zip(g26["key"], g26["eff"]))

    g_union = g26.copy()
    keys_26 = set(g26["key"])
    only23 = g23[~g23["key"].isin(keys_26)].copy()
    if len(only23) > 0:
        g_union = gpd.pd.concat([g26[["geometry", "key"]], only23[["geometry", "key"]]], ignore_index=True)
    g_union["delta"] = [map26.get(k, 0.0) - map23.get(k, 0.0) for k in g_union["key"]]

    def _g_col(gc: str) -> str:
        if gc == "Rất thấp":
            return "#fef08a"
        if gc == "Trung bình":
            return "#fde047"
        if gc == "Cao":
            return "#eab308"
        return "#a16207"

    g26["col"] = [_g_col(str(x)) for x in g26["grass_density_class"]]
    vc26 = g26["grass_density_class"].value_counts().to_dict()

    def _chg_col(d: float) -> str:
        if d >= 10.0:
            return "#15803d"
        if d <= -10.0:
            return "#dc2626"
        return "#fde047"

    g_union["col"] = [_chg_col(float(d)) for d in g_union["delta"]]
    n_gain = int((g_union["delta"] >= 10.0).sum())
    n_stab = int(((g_union["delta"] > -10.0) & (g_union["delta"] < 10.0)).sum())
    n_loss = int((g_union["delta"] <= -10.0).sum())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 6.4), dpi=600)
    for ax in (ax1, ax2):
        ax.set_facecolor("#ffffff")
    g26.plot(ax=ax1, color=g26["col"], edgecolor="none")
    aoi_gdf.boundary.plot(ax=ax1, color="#0f172a", linewidth=0.95, zorder=10)
    _format_utm_axes(ax1, show_y=True, show_x=True)
    _add_north_arrow_and_scale(ax1)
    ax1.set_title(f"(a) Mật độ Cỏ ngập nước 50×50 m năm 2026 ({len(g26):,} ô)".replace(",", "."), fontsize=10.2, fontweight="bold")
    lg1 = [
        patches.Patch(facecolor="#fef08a", edgecolor="#64748b", lw=0.5, label=f"Rất thấp (<25%: {vc26.get('Rất thấp', 0):,})".replace(",", ".")),
        patches.Patch(facecolor="#fde047", edgecolor="#64748b", lw=0.5, label=f"TB (25–50%: {vc26.get('Trung bình', 0):,})".replace(",", ".")),
        patches.Patch(facecolor="#eab308", edgecolor="#475569", lw=0.5, label=f"Cao (50–75%: {vc26.get('Cao', 0):,})".replace(",", ".")),
        patches.Patch(facecolor="#a16207", edgecolor="#0f172a", lw=0.5, label=f"Rất cao (≥75%: {vc26.get('Rất cao', 0):,})".replace(",", ".")),
    ]
    ax1.legend(handles=lg1, loc="lower right", ncol=2, fontsize=6.3, framealpha=0.97)

    g_union.plot(ax=ax2, color=g_union["col"], edgecolor="none")
    aoi_gdf.boundary.plot(ax=ax2, color="#0f172a", linewidth=0.95, zorder=10)
    _format_utm_axes(ax2, show_y=False, show_x=True)
    _add_north_arrow_and_scale(ax2)
    ax2.set_title("(b) Biến động mật độ Cỏ ngập nước ô 50×50 m (2023 → 2026)", fontsize=10.2, fontweight="bold")
    lg2 = [
        patches.Patch(facecolor="#15803d", edgecolor="#0f172a", lw=0.5, label=f"Tăng ≥+10% ({n_gain:,})".replace(",", ".")),
        patches.Patch(facecolor="#fde047", edgecolor="#713f12", lw=0.5, label=f"Ổn định ({n_stab:,})".replace(",", ".")),
        patches.Patch(facecolor="#dc2626", edgecolor="#7f1d1d", lw=0.5, label=f"Giảm ≤-10% ({n_loss:,})".replace(",", ".")),
    ]
    ax2.legend(handles=lg2, loc="lower right", ncol=2, fontsize=6.4, framealpha=0.97)

    fig.suptitle("Bản đồ mật độ Cỏ ngập nước 50×50 m năm 2026 & Biến động không gian giai đoạn 2023–2026", fontsize=11.4, fontweight="bold", y=0.985)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_map_grass_density50m_change_600dpi.png", dpi=600, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def export_subzone_and_grass_stats() -> None:
    from rasterio.features import rasterize

    aoi_parts = gpd.read_file(ROOT_DIR / "data" / "tram_chim_aoi.geojson").explode(index_parts=False).to_crs("EPSG:32648")
    aoi_parts["area_ha"] = aoi_parts.geometry.area / 10000.0
    aoi_parts = aoi_parts.sort_values("area_ha", ascending=False).reset_index(drop=True)

    with rasterio.open(ROOT_DIR / "data" / "outputs" / "final_ready" / "tramchim_2025_classification_4class.tif") as ds:
        tr, h, w = ds.transform, ds.height, ds.width

    west_geom = aoi_parts.geometry.iloc[0]
    east_geom = aoi_parts.geometry.iloc[1]
    west_m = rasterize([(west_geom, 1)], out_shape=(h, w), transform=tr, fill=0, dtype="uint8", all_touched=True) > 0
    east_m = rasterize([(east_geom, 1)], out_shape=(h, w), transform=tr, fill=0, dtype="uint8", all_touched=True) > 0
    assert int((west_m & east_m).sum()) == 0, "West and east masks overlap"

    subzones = []
    grass_50m = []
    for yr in (2023, 2024, 2025, 2026):
        pred = np.load(ROOT_DIR / "data" / "outputs" / "anchor_2026" / f"pred_{yr}_stabilized.npy")
        assert int(((west_m | east_m) & (pred > 0)).sum()) == int((pred > 0).sum()), f"Missing AOI pixels in {yr}"

        gg = gpd.read_file(ROOT_DIR / "data" / "outputs" / "final_ready" / f"tramchim_{yr}_grass_density_50m.geojson").to_crs("EPSG:32648")
        mg = gpd.read_file(ROOT_DIR / "data" / "outputs" / "final_ready" / f"tramchim_{yr}_melaleuca_density_50m.geojson").to_crs("EPSG:32648")
        gg_is_west = gg.geometry.centroid.distance(west_geom) <= gg.geometry.centroid.distance(east_geom)
        mg_is_west = mg.geometry.centroid.distance(west_geom) <= mg.geometry.centroid.distance(east_geom)

        vc = gg["grass_density_class"].value_counts().to_dict()
        grass_50m.append({
            "year": yr,
            "total_cells": int(len(gg)),
            "rat_thap": int(vc.get("Rất thấp", 0)),
            "trung_binh": int(vc.get("Trung bình", 0)),
            "cao": int(vc.get("Cao", 0)),
            "rat_cao": int(vc.get("Rất cao", 0)),
            "mean_pct": round(float(gg["wetland_grass_pct"].mean()), 2),
        })

        for zone_id, zone_name, zm, g_mask, m_mask in (
            ("west", "Khối Tây (A1, A3, A4, A5)", west_m, gg_is_west, mg_is_west),
            ("east", "Khối Đông (Phân khu A2)", east_m, ~gg_is_west, ~mg_is_west),
        ):
            m = (pred > 0) & zm
            c1, c2, c3, c4 = [round(int(((pred == c) & m).sum()) * 0.01, 2) for c in (1, 2, 3, 4)]
            tot = round(c1 + c2 + c3 + c4, 2)
            g_sub = gg.loc[g_mask, "wetland_grass_pct"]
            m_sub = mg.loc[m_mask, "melaleuca_pct"]
            subzones.append({
                "year": yr,
                "zone_id": zone_id,
                "zone_name": zone_name,
                "melaleuca_ha": c1,
                "melaleuca_pct": round(100.0 * c1 / max(tot, 1e-6), 2),
                "grass_ha": c2,
                "water_ha": c3,
                "bare_dike_ha": c4,
                "total_ha": tot,
                "grass_cells_50m": int(len(g_sub)),
                "grass_mean_density_pct": round(float(g_sub.mean()), 2) if len(g_sub) else 0.0,
                "melaleuca_cells_50m": int(len(m_sub)),
                "melaleuca_mean_density_pct": round(float(m_sub.mean()), 2) if len(m_sub) else 0.0,
            })

    m100 = gpd.read_file(ROOT_DIR / "data" / "outputs" / "final_ready" / "tramchim_2025_melaleuca_density_100m.geojson")
    g100 = gpd.read_file(ROOT_DIR / "data" / "outputs" / "final_ready" / "tramchim_2025_grass_density_100m.geojson")
    m100_vc = m100["density_class"].value_counts().to_dict()
    g100_vc = g100["grass_density_class"].value_counts().to_dict()

    payload = {
        "subzones_2023_2026": subzones,
        "grass_50m_2023_2026": grass_50m,
        "scale_100m_2025": {
            "melaleuca_cells": int(len(m100)),
            "melaleuca_mean_pct": round(float(m100["melaleuca_pct"].mean()), 2),
            "melaleuca_classes": {k: int(m100_vc.get(k, 0)) for k in ("Thưa", "Trung bình", "Dày")},
            "grass_cells": int(len(g100)),
            "grass_mean_pct": round(float(g100["wetland_grass_pct"].mean()), 2),
            "grass_classes": {k: int(g100_vc.get(k, 0)) for k in ("Rất thấp", "Trung bình", "Cao", "Rất cao")},
        },
    }
    (OUT_DIR / "subzone_and_grass_stats.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    generate_hd_logo()
    generate_ch1_multisensor_and_split()
    generate_ch1_spectral_signatures()
    generate_se_usecase()
    generate_system_architecture()
    generate_postgis_erd()
    generate_sequence_predict()
    generate_ai_pipeline_clean()
    generate_4class_spatial_maps()
    generate_density_and_change_maps()
    generate_grass_density_and_change_maps()
    export_subzone_and_grass_stats()
    print("Generated 11 Nien Luan assets + subzone_and_grass_stats.json successfully in:", OUT_DIR)


if __name__ == "__main__":
    main()
