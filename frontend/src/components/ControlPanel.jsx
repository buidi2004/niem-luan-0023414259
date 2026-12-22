import { memo, useEffect, useMemo, useRef, useState } from "react";
import { fetchThesisReportDetail, fetchThesisReports, fetchThesisSummary, fetchVerifyKit, saveVerifyKit } from "../api/predict";

function isSameAoiRing(a, b) {
  if (!a || !b) return false;
  return JSON.stringify(a) === JSON.stringify(b);
}
import {
  LABEL_CLASSES,
  computeFeatureAreaM2,
  formatAreaLabel,
  getClassSatelliteStops,
  getEffectiveLabelColor,
  getLabelClassMeta,
} from "./labelClasses";
import tramChimBoundary from "../data/tram_chim_aoi.json";

const TRAM_CHIM_GEOMETRY =
  tramChimBoundary?.features?.[0]?.geometry ||
  tramChimBoundary?.geometry ||
  tramChimBoundary;

const LANDCOVER_COLORS = {
  "Rừng tràm": "#16a34a",
  "Cỏ ngập nước": "#facc15",
  "Mặt nước": "#0284c7",
  "Đất trống / Đê kênh": "#9333ea",
};

const CLASS4_ORDER = ["Rừng tràm", "Cỏ ngập nước", "Mặt nước", "Đất trống / Đê kênh"];

const ABLATION_LABELS_VI = {
  dry_s2_only: "Chỉ mùa khô (Sentinel-2)",
  transition_s2_only: "Chỉ chuyển tiếp (Sentinel-2)",
  flood_s2_only: "Chỉ mùa lũ (Sentinel-2)",
  flood_s1_only: "Chỉ mùa lũ (Radar S1)",
  dry_flood_s2_s1: "Khô + Lũ (S2 + Radar S1)",
  "3season_s2_s1_idx": "3 mùa (S2 + S1 + Chỉ số phổ)",
  "3season_plus_emb": "3 mùa + Embedding vệ tinh",
  spatial_context_rf: "Random Forest ngữ cảnh không gian",
  extratrees_spatial_ctx: "ExtraTrees ngữ cảnh không gian",
  slic_cotrain_4class: "Đồng huấn luyện SLIC 4 lớp (RF + U-Net mIoU=0,6289)",
  anchor_2026_4fold_cv: "Kiểm định chéo không gian 4-Fold (4 lớp 1A/1B)",
  anchor_2026_ensemble: "Mô hình Mốc chuẩn 2026 (Ensemble 4 lớp 1A/1B)",
};

const FIGURE_LABELS_VI = {
  "aoi_preview.png": "Ranh giới VQG Tràm Chim (7.120,8 ha vector / 7.156,56 ha lưới 10m — 71,57 km²)",
  "fig_anchor2026_series_600dpi.png": "Chuỗi biến động 4 lớp & mật độ Rừng tràm 50×50m (2023–2026)",
  "fig_2023_2026_4class_structure_600dpi.png": "Cơ cấu diện tích 4 lớp chuẩn & phân cấp ô mật độ 50×50m (2023–2026)",
  "fig_qd1106_comparison_2025_600dpi.png": "Đối chiếu che phủ rừng năm 2025: QĐ 1106/QĐ-BNNMT (42,03%) vs VQG Tràm Chim (39,90%)",
  "fig_4class_multifold_iou_600dpi.png": "Kiểm định chéo không gian 4-Fold & IoU từng lớp 4 lớp chuẩn (F1 = 0,9579)",
  "fig_ablation_4class_progression_600dpi.png": "So sánh Ablation tổ hợp mùa, cảm biến S2/S1 & kiến trúc Ensemble 4 lớp",
  "fig_2023_2026_chirps_melaleuca_600dpi.png": "Tương quan lượng mưa CHIRPS & diện tích Rừng tràm (2023–2026)",
  "fig_ndvi_drift_600dpi.png": "Độ trôi phổ theo mùa (Same-season NDVI / PSI)",
  "fig_learning_curve_600dpi.png": "Đường cong học theo cỡ mẫu nhãn đối chiếu (10%–100%)",
};

function ThesisResultsPanel({
  summaryStats = null,
  activeTaskId = null,
  startDate = "",
  endDate = "",
  aoiGeojson = null,
  gridSizeM = 50,
  isLoading = false,
  progressPct = 0,
  progressLabel = "",
  compareData = null,
  completedTasks = [],
  onSelectHistoryTask = null,
  onTabChange = null,
}) {
  const [data, setData] = useState(null);
  const [err, setErr] = useState("");
  const [selYear, setSelYear] = useState(2025);
  const [zoomIdx, setZoomIdx] = useState(null);
  const [zoomScale, setZoomScale] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const dragRef = useRef({ active: false, sx: 0, sy: 0, ox: 0, oy: 0 });
  const [reports, setReports] = useState([]);
  const [repAId, setRepAId] = useState("");
  const [repBId, setRepBId] = useState("");
  const [repModal, setRepModal] = useState(null);

  useEffect(() => {
    fetchThesisSummary().then(setData).catch((e) => setErr(e.message || "Lỗi tải dữ liệu luận văn"));
    fetchThesisReports()
      .then((res) => {
        const list = res?.reports || [];
        setReports(list);
        const baseline = list.find((r) => r.id === "exp_r0_baseline_5fold") || list[list.length - 1];
        const anchor = list.find((r) => r.id === "anchor_2026_4class") || list[0];
        if (baseline) setRepAId(baseline.id);
        if (anchor) setRepBId(anchor.id);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    const yr = Number(String(startDate || "").slice(0, 4));
    if (yr >= 2023 && yr <= 2026) setSelYear(yr);
  }, [startDate, activeTaskId]);

  const activeTaskObj = useMemo(
    () => completedTasks.find((t) => t.task_id === activeTaskId) || null,
    [completedTasks, activeTaskId]
  );
  const analyzedAoi = activeTaskObj?.aoi_geojson || aoiGeojson;
  const regionName = useMemo(() => getAoiPresetLabel(analyzedAoi, false), [analyzedAoi]);
  const aoiSelectionDiffers = Boolean(
    activeTaskObj?.aoi_geojson && aoiGeojson && !isSameAoiRing(activeTaskObj.aoi_geojson, aoiGeojson)
  );

  if (err) return <div style={{ fontSize: 11, color: "#dc2626" }}>{err}</div>;
  if (!data) return <div style={{ fontSize: 11, color: "#64748b" }}>Đang tải kết quả Luận văn & Sơ đồ...</div>;

  const abl = data.ablation_4class && Object.keys(data.ablation_4class).length > 0
    ? data.ablation_4class
    : (data.full_matrix?.ablation_val_macro_f1 || {});
  const anchor26 = data.anchor_2026 || {};
  const series2326 = anchor26.series_2023_2026 || [];
  const active2326 = series2326.find((r) => Number(r.year) === Number(selYear)) || series2326[series2326.length - 1];
  const mfAudit = anchor26.multi_fold_label_audit || [];
  const mfMeanF1 = mfAudit.length
    ? (mfAudit.reduce((s, r) => s + Number(r.macro_f1 || 0), 0) / mfAudit.length).toFixed(4)
    : null;
  const mfMeanOa = mfAudit.length
    ? (mfAudit.reduce((s, r) => s + Number(r.oa || 0), 0) / mfAudit.length).toFixed(4)
    : null;
  const bestRoundObj = (anchor26.rounds || []).find((r) => r.round === anchor26.best_round) || anchor26.rounds?.[0] || {};
  const pcIou = bestRoundObj.val_per_class_iou || {};
  const figs = data.figures || [];
  const hasLivePreview = Boolean(summaryStats?.preview_png_url);
  const livePreviewFig = hasLivePreview
    ? {
        name: "live_region_preview",
        title: `Bản đồ phân loại 4 lớp (10m) — ${regionName} (${startDate} → ${endDate})`,
        url: summaryStats.preview_png_url,
      }
    : null;
  const zoomItems = livePreviewFig ? [livePreviewFig, ...figs] : figs;
  const activeFig = zoomIdx !== null ? zoomItems[zoomIdx] : null;

  const liveLcMap = summaryStats?.landcover_ha || {};
  const liveLcRows = CLASS4_ORDER.map((name) => ({
    name,
    ha: Number(liveLcMap[name] || 0),
    color: LANDCOVER_COLORS[name] || "#94a3b8",
  }));
  const liveTotalHa = Number(
    summaryStats?.valid_area_ha ||
    summaryStats?.aoi_area_ha ||
    liveLcRows.reduce((acc, r) => acc + r.ha, 0)
  );
  const liveTotalKm2 = liveTotalHa > 0 ? (liveTotalHa / 100).toFixed(2) : "0.00";
  const melHaLive = Number(summaryStats?.melaleuca_area_ha || liveLcMap["Rừng tràm"] || 0);
  const melCovLivePct = liveTotalHa > 0 ? ((melHaLive / liveTotalHa) * 100).toFixed(2) : "0.00";
  const parkYearRow = series2326.find((r) => String(r.year) === String(startDate || "").slice(0, 4)) || active2326;
  const parkSharePct = parkYearRow && Number(parkYearRow.melaleuca_ha) > 0
    ? ((melHaLive / Number(parkYearRow.melaleuca_ha)) * 100).toFixed(1)
    : null;
  const isSubRegion = liveTotalHa > 0 && liveTotalHa < 7000;
  const densCounts = summaryStats?.density_class_counts || {};
  const thuaCnt = Number(densCounts["Thưa"] || 0);
  const tbCnt = Number(densCounts["Trung bình"] || 0);
  const dayCnt = Number(densCounts["Dày"] || 0);
  const maxDensCnt = Math.max(1, thuaCnt, tbCnt, dayCnt);
  const liveGridM = Number(summaryStats?.grid_size_m || gridSizeM || 50);
  const cellAreaHa = (liveGridM * liveGridM) / 10000;

  const matchingYearTask = completedTasks.find(
    (t) => String(t.start_date || "").startsWith(String(selYear)) && getTaskTotalHa(t) >= 6500
  );

  const handleDownloadRegionReport = () => {
    if (!summaryStats) return;
    const rowsMd = liveLcRows
      .map((r) => {
        const pct = liveTotalHa > 0 ? ((r.ha / liveTotalHa) * 100).toFixed(2) : "0.00";
        return `| ${r.name} | ${r.ha.toFixed(2)} | ${(r.ha / 100).toFixed(4)} | ${pct}% |`;
      })
      .join("\n");
    const rowsTex = liveLcRows
      .map((r) => {
        const pct = liveTotalHa > 0 ? ((r.ha / liveTotalHa) * 100).toFixed(2) : "0.00";
        return `${r.name} & ${r.ha.toFixed(2)} & ${(r.ha / 100).toFixed(4)} & ${pct}\\% \\\\`;
      })
      .join("\n");
    const mdOut = `# BÁO CÁO PHÂN TÍCH LỚP PHỦ 4 LỚP & MẬT ĐỘ RỪNG TRÀM (${regionName})

- **Thời gian phân tích:** \`${startDate}\` → \`${endDate}\` (\`${summaryStats.sensor || "Sentinel-2 L2A"}\`)
- **Diện tích vùng đã chọn:** **${liveTotalHa.toFixed(2)} ha** (**${liveTotalKm2} km²**)
- **Mô hình & Thiết bị:** \`${summaryStats.engine || summaryStats.method}\` (${summaryStats.gpu_name || summaryStats.device || "CUDA"}) • Lưới \`${liveGridM}×${liveGridM} m\` (${summaryStats.grid_cells || 0} ô, ${summaryStats.core_grid_cells || 0} ô lõi ≥10%)
- **Tỷ lệ che phủ Rừng tràm vùng chọn:** **${melCovLivePct}%** (${melHaLive.toFixed(2)} ha) — đối chiếu chuẩn toàn quốc 2025 theo **QĐ 1106/QĐ-BNNMT**: \`42,03%\` (\`14.971.553 ha\`, vùng ĐBSCL \`~221.000 ha\`).

## 1. Bảng diện tích 4 lớp phủ chuẩn (10 m)
| Lớp phủ | Diện tích (ha) | Diện tích (km²) | Tỷ lệ (%) |
| :--- | ---: | ---: | ---: |
${rowsMd}

## 2. Thống kê mật độ Rừng tràm & Cỏ ngập nước (Lưới ${liveGridM}×${liveGridM} m)
- **Mật độ Rừng tràm TB (cứng / mềm sub-pixel):** \`${summaryStats.mean_density_pct}%\` / \`${summaryStats.mean_soft_density_pct ?? summaryStats.mean_density_pct}%\`
- **Phân cấp ô Rừng tràm:** Thưa (<30%) = \`${thuaCnt}\` ô • Trung bình (30–60%) = \`${tbCnt}\` ô • Dày (≥60%) = \`${dayCnt}\` ô
- **Cỏ ngập nước:** \`${summaryStats.grass_area_ha ?? 0} ha\` • Mật độ TB \`${summaryStats.mean_grass_density_pct ?? 0}%\` (\`${summaryStats.grass_grid_cells ?? 0}\` ô)

## 3. Bảng LaTeX chèn Luận văn
\`\`\`latex
\\begin{table}[htbp]
\\centering
\\caption{Kết quả phân loại 4 lớp phủ tại ${regionName} (${startDate} -- ${endDate})}
\\begin{tabular}{lccc}
\\hline
Lớp phủ & Diện tích (ha) & Diện tích (km$^2$) & Tỷ lệ (\\%) \\\\
\\hline
${rowsTex}
\\hline
\\end{tabular}
\\end{table}
\`\`\`
`;
    const blob = new Blob([mdOut], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `BAO_CAO_VUNG_CHON_${startDate || "region"}_${endDate || "end"}.md`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const openZoom = (idx) => {
    setZoomIdx(idx);
    setZoomScale(1);
    setPan({ x: 0, y: 0 });
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8, fontSize: 11 }}>
      {isLoading && (
        <div style={{ background: "#fffbeb", border: "1px solid #fcd34d", borderRadius: 6, padding: 8, color: "#92400e" }}>
          <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 700, marginBottom: 4 }}>
            <span>{progressLabel || "Đang phân tích vùng đã chọn..."}</span>
            <span>{progressPct}%</span>
          </div>
          <div style={{ height: 5, background: "#fde68a", borderRadius: 4, overflow: "hidden" }}>
            <div style={{ width: `${Math.max(5, Math.min(100, progressPct))}%`, height: "100%", background: "#d97706" }} />
          </div>
        </div>
      )}

      {summaryStats ? (
        <div style={{ background: "#f0fdf4", padding: 8, borderRadius: 7, border: "1.5px solid #22c55e", display: "flex", flexDirection: "column", gap: 7 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 6 }}>
            <div>
              <div style={{ fontWeight: 800, color: "#14532d", fontSize: 12 }}>
                📊 Kết quả &amp; Sơ đồ trực tiếp — Vùng đã chọn
              </div>
              <div style={{ fontSize: 10.5, color: "#166534", fontWeight: 600 }}>
                {regionName} • {startDate} → {endDate}
              </div>
              {aoiSelectionDiffers && (
                <div style={{ fontSize: 9.5, color: "#b45309", marginTop: 2 }}>
                  ⚠ Vùng AOI chọn mới khác kết quả này — bấm <strong>Phân tích vùng đã chọn</strong> ở tab Phân tích AI để cập nhật.
                </div>
              )}
            </div>
            <span style={{ fontSize: 10, fontWeight: 700, padding: "2px 6px", borderRadius: 999, background: "#dcfce7", color: "#166534", border: "1px solid #86efac", whiteSpace: "nowrap" }}>
              {liveTotalHa.toFixed(2)} ha ({liveTotalKm2} km²)
            </span>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 5 }}>
            <div style={{ background: "#fff", padding: "5px 7px", borderRadius: 5, border: "1px solid #bbf7d0" }}>
              <div style={{ fontSize: 10, color: "#475569" }}>Rừng tràm / Che phủ vùng chọn</div>
              <div style={{ fontWeight: 800, fontSize: 12.5, color: "#15803d" }}>
                {melHaLive.toFixed(2)} ha ({melCovLivePct}%)
              </div>
              {isSubRegion && parkSharePct && (
                <div style={{ fontSize: 9.5, color: "#475569" }}>
                  Chiếm {parkSharePct}% tổng tràm toàn Vườn ({parkYearRow.melaleuca_ha} ha)
                </div>
              )}
            </div>
            <div style={{ background: "#fff", padding: "5px 7px", borderRadius: 5, border: "1px solid #bbf7d0" }}>
              <div style={{ fontSize: 10, color: "#475569" }}>Mật độ TB ({liveGridM}×{liveGridM}m)</div>
              <div style={{ fontWeight: 800, fontSize: 12.5, color: "#15803d" }}>
                {summaryStats.mean_density_pct}% • Soft {summaryStats.mean_soft_density_pct ?? summaryStats.mean_density_pct}%
              </div>
              <div style={{ fontSize: 9.5, color: "#475569" }}>
                {summaryStats.grid_cells} ô ({summaryStats.core_grid_cells} ô lõi ≥10%)
              </div>
            </div>
          </div>

          {/* Live SVG 1: 4-Class Landcover Structure */}
          <div style={{ background: "#fff", padding: 7, borderRadius: 5, border: "1px solid #dcfce7" }}>
            <div style={{ fontWeight: 700, color: "#0f172a", marginBottom: 4, fontSize: 10.5 }}>
              Sơ đồ cơ cấu 4 lớp phủ 10m (Tổng {liveTotalHa.toFixed(2)} ha = {liveTotalKm2} km²)
            </div>
            <svg width="100%" height="18" viewBox="0 0 300 18" style={{ display: "block", borderRadius: 4, overflow: "hidden", marginBottom: 5 }}>
              {(() => {
                let xAcc = 0;
                const denom = Math.max(0.01, liveLcRows.reduce((s, r) => s + r.ha, 0));
                return liveLcRows.map((r) => {
                  const w = (r.ha / denom) * 300;
                  const rect = <rect key={r.name} x={xAcc} y={0} width={Math.max(0, w)} height={18} fill={r.color} />;
                  xAcc += w;
                  return rect;
                });
              })()}
            </svg>
            <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
              {liveLcRows.map((r) => {
                const pct = liveTotalHa > 0 ? ((r.ha / liveTotalHa) * 100).toFixed(1) : "0.0";
                return (
                  <div key={r.name} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 10.5 }}>
                    <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                      <span style={{ width: 9, height: 9, borderRadius: 2, background: r.color, display: "inline-block" }} />
                      <span>{r.name}</span>
                    </span>
                    <span>
                      <strong>{r.ha.toFixed(2)} ha</strong> ({(r.ha / 100).toFixed(2)} km² • {pct}%)
                    </span>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Live SVG 2: 50x50m / 100x100m Melaleuca Density Distribution */}
          <div style={{ background: "#fff", padding: 7, borderRadius: 5, border: "1px solid #dcfce7" }}>
            <div style={{ fontWeight: 700, color: "#0f172a", marginBottom: 4, fontSize: 10.5 }}>
              Phân bố mật độ Rừng tràm lưới {liveGridM}×{liveGridM}m ({cellAreaHa} ha/ô) &amp; Cỏ ngập nước
            </div>
            <svg width="100%" height="62" viewBox="0 0 300 62" style={{ display: "block" }}>
              {[
                { label: "Thưa (<30%)", val: thuaCnt, fill: "#a5d6a7", textFill: "#166534", y: 2 },
                { label: "TB (30–60%)", val: tbCnt, fill: "#43a047", fill2: "#166534", y: 22 },
                { label: "Dày (≥60%)", val: dayCnt, fill: "#1b5e20", textFill: "#14532d", y: 42 },
              ].map((row) => {
                const barW = Math.max(2, Math.round((row.val / maxDensCnt) * 145));
                return (
                  <g key={row.label}>
                    <text x={0} y={row.y + 12} fontSize="9.5" fill="#334155">{row.label}</text>
                    <rect x={78} y={row.y + 2} width={barW} height={13} rx="2" fill={row.fill} />
                    <text x={82 + barW} y={row.y + 12} fontSize="9.5" fontWeight="bold" fill="#0f172a">
                      {row.val} ô ({(row.val * cellAreaHa).toFixed(1)} ha)
                    </text>
                  </g>
                );
              })}
            </svg>
            {summaryStats.grass_area_ha != null && (
              <div style={{ fontSize: 10, color: "#365314", marginTop: 3 }}>
                🌾 Cỏ ngập nước: <strong>{summaryStats.grass_area_ha} ha</strong> • Mật độ TB <strong>{summaryStats.mean_grass_density_pct}%</strong> ({summaryStats.grass_grid_cells} ô {liveGridM}m)
              </div>
            )}
          </div>

          <div style={{ fontSize: 10, color: "#334155", background: "#fff", padding: "5px 7px", borderRadius: 5, border: "1px solid #e2e8f0" }}>
            Đối chiếu <strong>QĐ 1106/QĐ-BNNMT (2025)</strong>: Toàn quốc <strong>42,03%</strong> (14.971.553 ha) • Vùng ĐBSCL <strong>~221.000 ha</strong> • Vùng đã chọn đạt <strong>{melCovLivePct}%</strong> ({(Number(melCovLivePct) - 42.03).toFixed(2)} điểm %).
          </div>

          {livePreviewFig && (
            <div
              onClick={() => openZoom(0)}
              title="Bấm để phóng to bản đồ 10m của vùng đã phân tích"
              style={{ border: "1px solid #86efac", borderRadius: 5, padding: 5, background: "#fff", cursor: "zoom-in" }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10.5, fontWeight: 700, marginBottom: 4, color: "#14532d" }}>
                <span>🗺 {livePreviewFig.title}</span>
                <span style={{ color: "#0284c7", whiteSpace: "nowrap" }}>🔍 Phóng to</span>
              </div>
              <img src={livePreviewFig.url} alt={livePreviewFig.title} style={{ width: "100%", maxHeight: 170, objectFit: "contain", background: "#f8fafc", borderRadius: 4 }} />
            </div>
          )}

          {compareData?.summary && (
            <div style={{ background: "#eff6ff", padding: 7, borderRadius: 5, border: "1px solid #93c5fd" }}>
              <div style={{ fontWeight: 700, color: "#1e3a8a", marginBottom: 3, fontSize: 10.5 }}>
                📈 Biến động 2 kỳ đang so sánh (ΔTràm: {compareData.summary.delta_area_ha > 0 ? "+" : ""}{compareData.summary.delta_area_ha} ha • ΔMật độ: {compareData.summary.delta_mean_pct > 0 ? "+" : ""}{compareData.summary.delta_mean_pct}%)
              </div>
              <div style={{ fontSize: 10, color: "#1e40af", marginBottom: 4 }}>
                Tăng: <strong>{compareData.summary.increased_cells}</strong> ô • Ổn định: <strong>{compareData.summary.stable_cells}</strong> ô • Giảm: <strong>{compareData.summary.decreased_cells}</strong> ô
              </div>
              {compareData.summary.landcover_delta_ha && (
                <div style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 10 }}>
                  {Object.entries(compareData.summary.landcover_delta_ha).map(([cls, info]) => (
                    <div key={cls} style={{ display: "flex", justifyContent: "space-between" }}>
                      <span>{cls}</span>
                      <span>
                        {info.base_ha} → {info.target_ha} ha{" "}
                        <strong style={{ color: info.delta_ha >= 0 ? "#15803d" : "#b91c1c" }}>
                          ({info.delta_ha > 0 ? "+" : ""}{info.delta_ha})
                        </strong>
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          <button
            type="button"
            onClick={handleDownloadRegionReport}
            style={{
              padding: "6px 8px",
              borderRadius: 5,
              border: "1px solid #15803d",
              background: "#fff",
              color: "#15803d",
              fontWeight: 700,
              fontSize: 10.5,
              cursor: "pointer",
            }}
          >
            ⬇ Xuất Báo cáo &amp; Bảng LaTeX vùng đang chọn (.md)
          </button>
        </div>
      ) : (
        <div style={{ background: "#f8fafc", padding: 8, borderRadius: 6, border: "1px dashed #94a3b8", color: "#475569", display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
          <span>Chưa chọn kết quả phân tích nào — bấm <strong>Phân tích vùng đã chọn</strong> ở tab Phân tích AI để cập nhật sơ đồ vùng tại đây.</span>
          {onTabChange && (
            <button
              type="button"
              onClick={() => onTabChange("analyze")}
              style={{ padding: "4px 7px", borderRadius: 4, border: "1px solid #15803d", background: "#15803d", color: "#fff", fontSize: 10, fontWeight: 700, cursor: "pointer", whiteSpace: "nowrap" }}
            >
              Về Phân tích AI
            </button>
          )}
        </div>
      )}

      <a
        href="/api/thesis/nien-luan.docx"
        download="BAO_CAO_NIEN_LUAN_NLCNPM23CS-28.docx"
        style={{
          display: "block",
          textAlign: "center",
          padding: "7px 8px",
          borderRadius: 6,
          background: "#1d4ed8",
          color: "#fff",
          fontWeight: 700,
          textDecoration: "none",
        }}
      >
        📄 Tải Báo cáo Niên luận Word (.docx — Mẫu ĐH Đồng Tháp)
      </a>
      <a
        href="/api/thesis/report.md"
        download="LUAN_VAN_THAC_SI_FULL.md"
        style={{
          display: "block",
          textAlign: "center",
          padding: "6px 8px",
          borderRadius: 6,
          background: "#15803d",
          color: "#fff",
          fontWeight: 700,
          textDecoration: "none",
        }}
      >
        ⬇ Xuất toàn bộ Luận văn Thạc sĩ 2023–2026 (LUAN_VAN_THAC_SI_FULL.md)
      </a>

      {reports.length > 0 && (
        <div style={{ background: "#f8fafc", padding: 8, borderRadius: 6, border: "1px solid #cbd5e1", display: "flex", flexDirection: "column", gap: 6 }}>
          <div style={{ fontWeight: 700, color: "#0f172a" }}>
            Đối chiếu & So sánh nhiều Báo cáo ({reports.length} báo cáo)
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <select value={repAId} onChange={(e) => setRepAId(e.target.value)} style={{ fontSize: 10.5, padding: 3, borderRadius: 4, border: "1px solid #cbd5e1" }}>
              {reports.map((r) => <option key={r.id} value={r.id}>A: {r.title}</option>)}
            </select>
            <select value={repBId} onChange={(e) => setRepBId(e.target.value)} style={{ fontSize: 10.5, padding: 3, borderRadius: 4, border: "1px solid #cbd5e1" }}>
              {reports.map((r) => <option key={r.id} value={r.id}>B: {r.title}</option>)}
            </select>
          </div>
          {(() => {
            const ra = reports.find((r) => r.id === repAId);
            const rb = reports.find((r) => r.id === repBId);
            if (!ra || !rb) return null;
            const dF1 = (ra.macro_f1 != null && rb.macro_f1 != null) ? (rb.macro_f1 - ra.macro_f1).toFixed(4) : "N/A";
            const dOa = (ra.overall_accuracy != null && rb.overall_accuracy != null) ? (rb.overall_accuracy - ra.overall_accuracy).toFixed(4) : "N/A";
            return (
              <div style={{ background: "#fff", padding: 6, borderRadius: 4, border: "1px solid #e2e8f0", fontSize: 10.5 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 700, borderBottom: "1px solid #e2e8f0", paddingBottom: 3, marginBottom: 3 }}>
                  <span>Chỉ số</span>
                  <span>A | B | Δ(B−A)</span>
                </div>
                <div style={{ display: "flex", justifyContent: "space-between" }}>
                  <span>Macro-F1</span>
                  <strong>{ra.macro_f1 ?? "N/A"} | {rb.macro_f1 ?? "N/A"} | {dF1}</strong>
                </div>
                <div style={{ display: "flex", justifyContent: "space-between" }}>
                  <span>Overall Acc</span>
                  <strong>{ra.overall_accuracy ?? "N/A"} | {rb.overall_accuracy ?? "N/A"} | {dOa}</strong>
                </div>
                <div style={{ marginTop: 4, color: "#475569" }}>
                  <div><strong>A:</strong> {ra.summary}</div>
                  <div><strong>B:</strong> {rb.summary}</div>
                </div>
                <div style={{ display: "flex", gap: 4, marginTop: 6, flexWrap: "wrap" }}>
                  <button
                    type="button"
                    onClick={() => fetchThesisReportDetail(ra.id).then(setRepModal)}
                    style={{ flex: 1, fontSize: 10, padding: "3px 5px", cursor: "pointer", borderRadius: 4, border: "1px solid #0284c7", background: "#e0f2fe", color: "#0369a1", fontWeight: 600 }}
                  >
                    👁 Xem A
                  </button>
                  <button
                    type="button"
                    onClick={() => fetchThesisReportDetail(rb.id).then(setRepModal)}
                    style={{ flex: 1, fontSize: 10, padding: "3px 5px", cursor: "pointer", borderRadius: 4, border: "1px solid #0284c7", background: "#e0f2fe", color: "#0369a1", fontWeight: 600 }}
                  >
                    👁 Xem B
                  </button>
                  <a href={`/api/thesis/reports/${ra.id}/download.md`} download={`${ra.id}.md`} style={{ fontSize: 10, padding: "3px 6px", borderRadius: 4, border: "1px solid #cbd5e1", background: "#fff", textDecoration: "none", color: "#0f172a" }}>⬇ A.md</a>
                  <a href={`/api/thesis/reports/${rb.id}/download.md`} download={`${rb.id}.md`} style={{ fontSize: 10, padding: "3px 6px", borderRadius: 4, border: "1px solid #cbd5e1", background: "#fff", textDecoration: "none", color: "#0f172a" }}>⬇ B.md</a>
                </div>
              </div>
            );
          })()}
        </div>
      )}
      {series2326.length > 0 && (
        <div style={{ background: "#f0fdf4", padding: 8, borderRadius: 6, border: "1px solid #86efac" }}>
          <div style={{ fontWeight: 700, color: "#15803d", marginBottom: 4 }}>
            Chuỗi Ổn định Sinh thái 4 Lớp (2023–2026, 50×50m) — Val F1: {anchor26.best_val_macro_f1}
          </div>
          <div style={{ display: "flex", gap: 4, marginBottom: 4 }}>
            {series2326.map((r) => {
              const yr = Number(r.year);
              const active = Number(active2326?.year) === yr;
              return (
                <button
                  key={yr}
                  type="button"
                  onClick={() => setSelYear(yr)}
                  style={{
                    flex: 1,
                    padding: "2px 4px",
                    fontSize: 10,
                    borderRadius: 4,
                    border: active ? "1px solid #16a34a" : "1px solid #cbd5e1",
                    background: active ? "#dcfce7" : "#fff",
                    fontWeight: active ? 700 : 400,
                    cursor: "pointer",
                  }}
                >
                  {yr}
                </button>
              );
            })}
          </div>
          {active2326 && (
            <div style={{ fontSize: 10.5, color: "#0f172a", lineHeight: 1.45 }}>
              <div>
                Rừng tràm: <strong>{active2326.melaleuca_ha} ha</strong> • Cỏ: <strong>{active2326.grass_ha} ha</strong>
              </div>
              <div>
                Mặt nước: <strong>{active2326.water_ha} ha</strong> • Đất/Đê: <strong>{active2326.bare_dike_ha} ha</strong> ({active2326.melaleuca_cells_50m} ô 50m)
              </div>
              <div style={{ color: "#475569", marginTop: 2 }}>
                Đối chiếu QĐ 1106/QĐ-BNNMT (2025): Toàn quốc 14.971.553 ha (42,03%) • ĐBSCL ~221.000 ha
              </div>
              {matchingYearTask && onSelectHistoryTask && (
                <button
                  type="button"
                  onClick={() => {
                    onSelectHistoryTask(matchingYearTask);
                    onTabChange?.("analyze");
                  }}
                  style={{
                    marginTop: 5,
                    padding: "3px 7px",
                    borderRadius: 4,
                    border: "1px solid #15803d",
                    background: "#fff",
                    color: "#15803d",
                    fontSize: 10,
                    fontWeight: 700,
                    cursor: "pointer",
                  }}
                >
                  🗺 Mở bản đồ Toàn Vườn năm {selYear}
                </button>
              )}
            </div>
          )}
        </div>
      )}
      {(() => {
        const entries = Object.entries(abl);
        const topEntry = entries.length > 0 ? entries.reduce((a, b) => (Number(b[1]) > Number(a[1]) ? b : a)) : null;
        const winKey = topEntry ? topEntry[0] : (data.full_matrix?.winner_on_val || "N/A");
        return (
          <>
            <div style={{ fontWeight: 700, color: "#16a34a" }}>
              Kết quả Ablation 4 lớp (Macro-F1 tập Val) — Cao nhất: {ABLATION_LABELS_VI[winKey] || winKey}
            </div>
            <div style={{ background: "#f8fafc", padding: 6, borderRadius: 6, border: "1px solid #e2e8f0" }}>
              {entries.map(([k, v]) => (
                <div key={k} style={{ display: "flex", justifyContent: "space-between", padding: "2px 0", gap: 6 }}>
                  <span>{ABLATION_LABELS_VI[k] || k}</span>
                  <strong>{v}</strong>
                </div>
              ))}
            </div>
          </>
        );
      })()}
      {mfMeanF1 && (
        <div style={{ background: "#f0fdf4", padding: 6, borderRadius: 6, border: "1px solid #bbf7d0" }}>
          <div>
            <strong>Kiểm định chéo không gian 4-Fold (4 lớp chuẩn):</strong> Mean Macro-F1 = <strong>{mfMeanF1}</strong> • Mean OA = <strong>{mfMeanOa}</strong> ({anchor26.aoi_total_ha || 7156.56} ha / {((anchor26.aoi_total_ha || 7156.56) / 100).toFixed(2)} km²)
          </div>
          {Object.keys(pcIou).length > 0 && (
            <div style={{ fontSize: 10, color: "#166534", marginTop: 2 }}>
              IoU từng lớp: {Object.entries(pcIou).map(([cls, val]) => `${cls} ${val}`).join(" • ")}
            </div>
          )}
        </div>
      )}
      <div style={{ fontWeight: 700, color: "#0369a1" }}>
        Biểu đồ &amp; Sơ đồ toàn VQG 2023–2026 (600 dpi) — bấm để phóng to / thu nhỏ
      </div>
      {figs.map((fg, idx) => {
        const displayTitle = fg.title || FIGURE_LABELS_VI[fg.name] || fg.name;
        const openIdx = livePreviewFig ? idx + 1 : idx;
        return (
          <div
            key={fg.name}
            onClick={() => openZoom(openIdx)}
            title="Bấm để phóng to / thu nhỏ & kéo xem chi tiết"
            style={{ border: "1px solid #cbd5e1", borderRadius: 6, padding: 4, background: "#fff", cursor: "zoom-in" }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10.5, fontWeight: 600, marginBottom: 4, gap: 6 }}>
              <span>{displayTitle}</span>
              <span style={{ color: "#0284c7", whiteSpace: "nowrap" }}>🔍 Phóng to</span>
            </div>
            <img src={fg.url} alt={displayTitle} loading="lazy" decoding="async" style={{ width: "100%", borderRadius: 4 }} />
          </div>
        );
      })}

      {activeFig && (
        <div
          style={{
            position: "fixed",
            inset: 0,
            zIndex: 9999,
            background: "rgba(15, 23, 42, 0.88)",
            display: "flex",
            flexDirection: "column",
          }}
          onWheel={(e) => {
            e.preventDefault();
            const delta = e.deltaY < 0 ? 0.25 : -0.25;
            setZoomScale((s) => Math.max(0.5, Math.min(5, Number((s + delta).toFixed(2)))));
          }}
        >
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              padding: "10px 16px",
              background: "#0f172a",
              color: "#fff",
              fontSize: 12,
              gap: 8,
            }}
          >
            <strong>{activeFig.title || FIGURE_LABELS_VI[activeFig.name] || activeFig.name} ({Math.round(zoomScale * 100)}%)</strong>
            <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
              <button type="button" onClick={() => setZoomScale((s) => Math.max(0.5, Number((s - 0.25).toFixed(2))))} style={{ padding: "4px 10px", cursor: "pointer" }}>➖ Thu nhỏ</button>
              <button type="button" onClick={() => setZoomScale((s) => Math.min(5, Number((s + 0.25).toFixed(2))))} style={{ padding: "4px 10px", cursor: "pointer" }}>➕ Phóng to</button>
              <button type="button" onClick={() => { setZoomScale(1); setPan({ x: 0, y: 0 }); }} style={{ padding: "4px 10px", cursor: "pointer" }}>100%</button>
              <button type="button" onClick={() => openZoom((zoomIdx - 1 + zoomItems.length) % zoomItems.length)} style={{ padding: "4px 10px", cursor: "pointer" }}>‹ Trước</button>
              <button type="button" onClick={() => openZoom((zoomIdx + 1) % zoomItems.length)} style={{ padding: "4px 10px", cursor: "pointer" }}>Sau ›</button>
              <button type="button" onClick={() => setZoomIdx(null)} style={{ padding: "4px 10px", background: "#dc2626", color: "#fff", border: "none", borderRadius: 4, cursor: "pointer", fontWeight: 700 }}>✕ Đóng</button>
            </div>
          </div>
          <div
            style={{
              flex: 1,
              overflow: "hidden",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              cursor: "grab",
            }}
            onMouseDown={(e) => {
              dragRef.current = { active: true, sx: e.clientX, sy: e.clientY, ox: pan.x, oy: pan.y };
            }}
            onMouseMove={(e) => {
              if (!dragRef.current.active) return;
              setPan({
                x: dragRef.current.ox + (e.clientX - dragRef.current.sx),
                y: dragRef.current.oy + (e.clientY - dragRef.current.sy),
              });
            }}
            onMouseUp={() => { dragRef.current.active = false; }}
            onMouseLeave={() => { dragRef.current.active = false; }}
          >
            <img
              src={activeFig.url}
              alt={activeFig.name}
              draggable={false}
              style={{
                maxWidth: "90vw",
                maxHeight: "82vh",
                transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoomScale})`,
                transformOrigin: "center center",
                transition: dragRef.current.active ? "none" : "transform 0.12s ease",
                background: "#fff",
                borderRadius: 6,
              }}
            />
          </div>
        </div>
      )}

      {repModal && (
        <div
          style={{
            position: "fixed",
            inset: 0,
            zIndex: 9999,
            background: "rgba(15, 23, 42, 0.85)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            padding: 20,
          }}
        >
          <div style={{ background: "#fff", width: "min(900px, 94vw)", maxHeight: "88vh", borderRadius: 8, display: "flex", flexDirection: "column", overflow: "hidden" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "10px 14px", background: "#0f172a", color: "#fff" }}>
              <strong>{repModal.title}</strong>
              <button type="button" onClick={() => setRepModal(null)} style={{ padding: "4px 10px", background: "#dc2626", color: "#fff", border: "none", borderRadius: 4, cursor: "pointer", fontWeight: 700 }}>✕ Đóng</button>
            </div>
            <pre style={{ flex: 1, overflow: "auto", padding: 14, margin: 0, fontSize: 12, lineHeight: 1.5, whiteSpace: "pre-wrap", fontFamily: "ui-monospace, SFMono-Regular, monospace", color: "#0f172a" }}>
              {repModal.markdown || JSON.stringify(repModal, null, 2)}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
}

function VerifyKitDrawer({ onFocusCoord }) {
  const [open, setOpen] = useState(false);
  const [kitFc, setKitFc] = useState(null);
  const [idx, setIdx] = useState(0);
  const [msg, setMsg] = useState("");
  const [busy, setBusy] = useState(false);

  const features = kitFc?.features || [];
  const current = features[idx] || null;

  const classStats = useMemo(() => {
    const counts = {};
    const blocks = {};
    for (let c = 1; c <= 4; c += 1) {
      counts[c] = 0;
      blocks[c] = new Set();
    }
    features.forEach((f) => {
      const p = f.properties || {};
      if (p.skipped) return;
      const cid = Number(p.verified_class || p.proxy_class);
      if (cid >= 1 && cid <= 4) {
        counts[cid] += 1;
        const coords = f.geometry?.coordinates || [];
        if (coords.length >= 2) {
          blocks[cid].add(`${Math.floor(coords[0] / 0.009)}_${Math.floor(coords[1] / 0.009)}`);
        }
      }
    });
    return { counts, blocks };
  }, [features]);

  const setPointClass = (clsOrSkip) => {
    if (!kitFc || !current) return;
    const nextFeatures = features.map((f, i) => {
      if (i !== idx) return f;
      return {
        ...f,
        properties: {
          ...(f.properties || {}),
          skipped: clsOrSkip === 0,
          verified_class: clsOrSkip === 0 ? null : clsOrSkip,
        },
      };
    });
    setKitFc({ ...kitFc, features: nextFeatures });
    if (idx + 1 < features.length) setIdx(idx + 1);
  };

  useEffect(() => {
    if (!open || !current) return;
    const coords = current.geometry?.coordinates;
    if (coords && coords.length >= 2 && onFocusCoord) {
      onFocusCoord(coords[0], coords[1], 16);
    }
  }, [open, idx, current, onFocusCoord]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e) => {
      const k = e.key?.toLowerCase();
      if (k >= "1" && k <= "4") {
        e.preventDefault();
        setPointClass(Number(k));
      } else if (k === "0" || k === "x") {
        e.preventDefault();
        setPointClass(0);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, idx, kitFc]);

  const handleLoad = async () => {
    setBusy(true);
    setMsg("");
    try {
      const fc = await fetchVerifyKit();
      setKitFc(fc);
      setIdx(0);
      setOpen(true);
    } catch (err) {
      setMsg(err.message || "Không tải được verify_points_280.geojson");
    } finally {
      setBusy(false);
    }
  };

  const handleSave = async () => {
    if (!kitFc) return;
    setBusy(true);
    setMsg("");
    try {
      const res = await saveVerifyKit(kitFc);
      setMsg(`Đã lưu ground_truth_gps.geojson (${JSON.stringify(res.classes_blocks)})`);
    } catch (err) {
      setMsg(err.message || "Lỗi lưu ground_truth_gps.geojson");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div style={{ marginBottom: 8, padding: 6, borderRadius: 6, background: "#f8fafc", border: "1px solid #cbd5e1" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 4 }}>
        <button
          type="button"
          onClick={open ? () => setOpen(false) : handleLoad}
          disabled={busy}
          style={{ fontSize: 10, fontWeight: 700, padding: "4px 8px", borderRadius: 4, border: "1px solid #0284c7", background: "#e0f2fe", color: "#0369a1", cursor: "pointer" }}
        >
          {open ? "▾ Ẩn duyệt 280 điểm" : "📋 Duyệt 280 điểm (1–4 / X)"}
        </button>
        {open && kitFc && (
          <button
            type="button"
            onClick={handleSave}
            disabled={busy}
            style={{ fontSize: 10, fontWeight: 700, padding: "4px 8px", borderRadius: 4, border: "1px solid #15803d", background: "#16a34a", color: "#fff", cursor: "pointer" }}
          >
            Lưu ground_truth_gps
          </button>
        )}
      </div>
      {open && current && (
        <div style={{ marginTop: 6, fontSize: 10, color: "#334155" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
            <button type="button" onClick={() => setIdx(Math.max(0, idx - 1))} disabled={idx === 0}>◀ Trước</button>
            <strong>Điểm #{idx + 1}/{features.length} • Gợi ý: Lớp {current.properties?.proxy_class}</strong>
            <button type="button" onClick={() => setIdx(Math.min(features.length - 1, idx + 1))} disabled={idx + 1 >= features.length}>Sau ▶</button>
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 3, marginBottom: 4 }}>
            {LABEL_CLASSES.map((lc) => (
              <button
                key={lc.id}
                type="button"
                onClick={() => setPointClass(lc.id)}
                style={{
                  fontSize: 10,
                  padding: "2px 6px",
                  borderRadius: 4,
                  border: `1px solid ${lc.color}`,
                  background: "#fff",
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 4,
                  cursor: "pointer",
                }}
              >
                <span style={{ width: 7, height: 7, borderRadius: 2, background: lc.color, display: "inline-block" }} />
                {lc.id}: {lc.name.split(" / ")[0]} ({classStats.counts[lc.id]}/{classStats.blocks[lc.id].size}k)
              </button>
            ))}
            <button type="button" onClick={() => setPointClass(0)} style={{ fontSize: 10, padding: "2px 5px", background: "#fef2f2", border: "1px solid #fca5a5", borderRadius: 4, cursor: "pointer" }}>
              Bỏ qua (X)
            </button>
          </div>
        </div>
      )}
      {msg && <div style={{ marginTop: 4, fontSize: 10, color: "#0f766e" }}>{msg}</div>}
    </div>
  );
}


const MONTH_YEARS = Array.from({ length: 4 }, (_, i) => 2026 - i);
const MONTH_OPTIONS = [
  { id: "all", label: "Cả năm" },
  { id: "dry", label: "Mùa khô (T1–T3)" },
  { id: "flood", label: "Mùa lũ (T8–T11)" },
  ...Array.from({ length: 12 }, (_, i) => ({ id: String(i + 1), label: `Tháng ${i + 1}` })),
];

function buildMonthRange(year, monthId) {
  const y = Number(year);
  const pad = (n) => String(n).padStart(2, "0");
  const lastDay = (m) => new Date(y, m, 0).getDate();
  let m0 = 1;
  let m1 = 12;
  if (monthId === "dry") [m0, m1] = [1, 3];
  else if (monthId === "flood") [m0, m1] = [8, 11];
  else if (monthId !== "all") m0 = m1 = Number(monthId);
  let end = `${y}-${pad(m1)}-${pad(lastDay(m1))}`;
  const today = new Date().toISOString().slice(0, 10);
  if (end > today) end = today;
  return { start: `${y}-${pad(m0)}-01`, end };
}

function suggestSensor(start, end) {
  const m0 = Number(start.slice(5, 7));
  const m1 = Number(end.slice(5, 7));
  const floodOverlap = start.slice(0, 4) !== end.slice(0, 4) || (m0 <= 11 && m1 >= 8);
  if (floodOverlap) return "Mùa lũ nhiều mây → kết hợp Radar S1 SAR + S2 Cloud Score+";
  return "Ảnh quang học S2 L2A Cloud Score+ (S1 Radar dự phòng)";
}

const SEASON_PRESETS = [
  { label: "Mùa khô 2026", start: "2026-01-01", end: "2026-03-31" },
  { label: "Mùa khô 2025", start: "2025-01-01", end: "2025-03-31" },
  { label: "Mùa lũ 2025", start: "2025-08-01", end: "2025-11-30" },
  { label: "Mùa khô 2024", start: "2024-01-01", end: "2024-03-31" },
  { label: "Mùa khô 2023", start: "2023-01-01", end: "2023-03-31" },
];

export const AOI_PRESETS = [
  {
    id: "full",
    label: "Toàn VQG Tràm Chim (ranh giới thật)",
    geojson: TRAM_CHIM_GEOMETRY,
  },
  {
    id: "a1",
    label: "Phân khu A1",
    geojson: {
      type: "Polygon",
      coordinates: [[[105.515, 10.69], [105.565, 10.69], [105.565, 10.735], [105.515, 10.735], [105.515, 10.69]]],
    },
  },
  {
    id: "a2",
    label: "Phân khu A2",
    geojson: {
      type: "Polygon",
      coordinates: [[[105.565, 10.68], [105.605, 10.68], [105.605, 10.725], [105.565, 10.725], [105.565, 10.68]]],
    },
  },
  {
    id: "sample",
    label: "Mẫu 2×2 km",
    geojson: {
      type: "Polygon",
      coordinates: [[[105.53, 10.70], [105.55, 10.70], [105.55, 10.72], [105.53, 10.72], [105.53, 10.70]]],
    },
  },
];

function getAoiPresetLabel(geom, short = false) {
  const matched = AOI_PRESETS.find((p) => isSameAoiRing(p.geojson, geom));
  if (!matched) return short ? "AOI chọn" : "Vùng AOI tùy chọn trên bản đồ";
  if (!short) return matched.label;
  if (matched.id === "full") return "Toàn VQG";
  if (matched.id === "a1") return "Khu A1";
  if (matched.id === "a2") return "Khu A2";
  if (matched.id === "sample") return "Mẫu 2×2km";
  return matched.label;
}

function getTaskTotalHa(task) {
  const ss = task?.summary_stats;
  if (!ss) return 0;
  return Number(
    ss.valid_area_ha ||
      ss.aoi_area_ha ||
      Object.values(ss.landcover_ha || {}).reduce((s, v) => s + Number(v || 0), 0)
  );
}

const DensityTrendChart = memo(function DensityTrendChart({ history }) {
  const completed = history
    .filter((item) => item.status === "SUCCESS" && item.summary_stats)
    .slice(0, 6)
    .reverse();

  if (completed.length === 0) return null;

  const maxArea = Math.max(
    1,
    ...completed.map((item) => Number(item.summary_stats.melaleuca_area_ha || 0))
  );

  const points = completed
    .map((item, idx) => {
      const slotW = 280 / completed.length;
      const x = idx * slotW + slotW / 2;
      const pct = Math.min(100, Math.max(0, Number(item.summary_stats.mean_density_pct || 0)));
      const y = 70 - Math.round((pct / 100) * 54);
      return `${x},${y}`;
    })
    .join(" ");

  return (
    <div style={{ borderTop: "1px solid #e0e0e0", paddingTop: 10 }}>
      <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 4 }}>
        Biểu đồ diện tích (ha) & mật độ TB (%)
      </div>
      <svg width="100%" height="102" viewBox="0 0 280 102" style={{ display: "block" }}>
        {completed.map((item, idx) => {
          const area = Number(item.summary_stats.melaleuca_area_ha || 0);
          const barW = Math.min(34, Math.floor(240 / completed.length) - 6);
          const slotW = 280 / completed.length;
          const x = idx * slotW + (slotW - barW) / 2;
          const barH = Math.max(4, Math.round((area / maxArea) * 56));
          const y = 70 - barH;
          const label = item.start_date ? item.start_date.slice(0, 7) : `#${idx + 1}`;
          return (
            <g key={item.task_id}>
              <rect x={x} y={y} width={barW} height={barH} rx="3" fill="#43a047" opacity="0.82" />
              <text x={x + barW / 2} y={Math.max(10, y - 3)} textAnchor="middle" fontSize="9" fill="#1b5e20">
                {area}
              </text>
              <text x={x + barW / 2} y={90} textAnchor="middle" fontSize="9" fill="#555">
                {label}
              </text>
            </g>
          );
        })}
        {completed.length >= 2 && (
          <polyline fill="none" stroke="#ef6c00" strokeWidth="2" points={points} />
        )}
        {completed.map((item, idx) => {
          const slotW = 280 / completed.length;
          const cx = idx * slotW + slotW / 2;
          const pct = Math.min(100, Math.max(0, Number(item.summary_stats.mean_density_pct || 0)));
          const cy = 70 - Math.round((pct / 100) * 54);
          return <circle key={`pt-${item.task_id}`} cx={cx} cy={cy} r="3" fill="#ef6c00" />;
        })}
      </svg>
      <div style={{ display: "flex", gap: 12, fontSize: 10, color: "#555" }}>
        <span>■ Cột: Diện tích tràm (ha)</span>
        <span style={{ color: "#ef6c00" }}>● Đường: Mật độ TB (%)</span>
      </div>
    </div>
  );
});

const ControlPanel = memo(function ControlPanel({
  activeTab = "analyze",
  onTabChange,
  systemStatus,
  wsRealtime = null,
  modelMode,
  onModelModeChange,
  gridSizeM = 50,
  onGridSizeMChange,
  smoothContours = true,
  onSmoothContoursChange,
  startDate,
  endDate,
  onStartDateChange,
  onEndDateChange,
  onAnalyze,
  matchingCachedTask = null,
  onLoadCachedTask,
  onCancelTask,
  isLoading,
  progressPct,
  progressLabel,
  status,
  statusTone,
  summaryStats,
  resultUrls,
  hasDensityData,
  hasGrassDensityData = false,
  densityLayerTarget = "melaleuca",
  onDensityLayerTargetChange,
  onExportCsv,
  drawTarget,
  isDrawing,
  draftCount,
  labelTool,
  lineBufferM = 5,
  onChangeLineBufferM,
  autoInspectEnabled = true,
  onToggleAutoInspect,
  autoSnapLabels,
  onToggleAutoSnapLabels,
  wandTolerance,
  onWandToleranceChange,
  clusterK = 5,
  onClusterKChange,
  isClustering = false,
  selectedLabelId,
  onSelectLabelFeature,
  undoDepth,
  onUndoLabelAction,
  isPrelabeling,
  isWandLoading,
  onAiPrelabelViewport,
  onStartDrawing,
  onStartLabelDrawing,
  onUndoDraftPoint,
  onFinishDrawing,
  onCancelDrawing,
  onSelectAoiPreset,
  aoiGeojson,
  maskDirty = false,
  trainEpochs = 15,
  onChangeTrainEpochs,
  onUploadAoiFile,
  selectedLabelClass,
  onSelectLabelClass,
  labelFeatures,
  showWebLabels,
  onToggleShowWebLabels,
  onDeleteLabelFeature,
  onDeleteLabelBatch,
  onChangeLabelFeatureClass,
  onCloneLabelFeature,
  onClearLabels,
  onClearAutoSeedLabels,
  showAnalysisInLabeling = false,
  onToggleShowAnalysisInLabeling,
  collapsed: collapsedProp,
  onToggleCollapse,
  tourEnabled = false,
  tourStep = 0,
  tourTotal = 9,
  onToggleTour,
  onImportLabelsFile,
  onExportLabelsGeojson,
  onSanitizeLabels,
  isSanitizingLabels = false,
  onSaveLabelsToBackend,
  isSavingLabels,
  labelFeedback,
  trainStats = null,
  trainStatsLoading = false,
  onRefreshTrainStats,
  trainEncoder = "resnet34",
  onChangeTrainEncoder,
  retrainStatus,
  isRetraining,
  onTriggerRetrain,
  onTriggerFastManualTrain,
  onNextActiveSuggestion,
  onFindClassHotspot,
  isLoadingSuggestions = false,
  onStartDisagreementReview,
  isReviewingDisagreement = false,
  isLoadingDisagreement = false,
  disagreementQueue = [],
  disagreementIdx = 0,
  onConfirmDisagreementClass,
  onSkipDisagreement,
  onStopDisagreementReview,
  blockStatsByClass = null,
  swipeCompareEnabled = false,
  onToggleSwipeCompare,
  onCancelRetrain,
  isRollingBack = false,
  onRollbackModel,
  crossClassOverlaps = null,
  polygonDiagnostics = null,
  onFocusCoord,
  onFocusLabelFeature,
  onShrinkLabelCore,
  activeOverlay = null,
  activeOverlayKind = "none",
  isOverlayLoading = false,
  onToggleActiveOverlay,
  preflightInfo = null,
  isPreflighting = false,
  onPreflightCheck,
  resultBundleUrl = null,
  onSwitchSatellite,
  s2RefKind,
  rawS2RefKind,
  s2Season = "dry",
  onChangeS2Season,
  s2Opacity = 1.0,
  onChangeS2Opacity,
  isPeekingRgb = false,
  onStartPeekRgb,
  onStopPeekRgb,
  onOpenLabelGuide,
  syncSatelliteColors = true,
  onToggleSyncSatelliteColors,
  onSelectS2Ref,
  history,
  activeTaskId,
  onSelectHistoryTask,
  onDeleteHistoryTask,
  compareData,
  onCompareTasks,
  onClearCompare,
}) {
  const fileInputRef = useRef(null);
  const labelImportRef = useRef(null);
  const completedTasks = useMemo(
    () => history.filter((item) => item.status === "SUCCESS"),
    [history]
  );
  const landcoverBreakdown = useMemo(() => {
    const entries = Object.entries(summaryStats?.landcover_ha || {});
    if (entries.length === 0) return null;
    const totalHa = Math.max(0.01, entries.reduce((acc, [, v]) => acc + Number(v || 0), 0));
    return entries.map(([name, ha]) => ({
      name,
      ha,
      pct: Math.round((Number(ha || 0) / totalHa) * 1000) / 10,
      swatch: LANDCOVER_COLORS[name] || "#90a4ae",
    }));
  }, [summaryStats?.landcover_ha]);
  const [baseCompareId, setBaseCompareId] = useState("");
  const [targetCompareId, setTargetCompareId] = useState("");
  const [historyFilter, setHistoryFilter] = useState("all");
  const [historyQuery, setHistoryQuery] = useState("");
  const [timelineYear, setTimelineYear] = useState(null);
  const [labelFilterMode, setLabelFilterMode] = useState("all");
  const [labelClassFilter, setLabelClassFilter] = useState("all");
  const [localCollapsed, setLocalCollapsed] = useState(false);
  const collapsed = typeof collapsedProp === "boolean" ? collapsedProp : localCollapsed;
  const setCollapsed = onToggleCollapse || setLocalCollapsed;

  const activeTaskObj = useMemo(
    () => completedTasks.find((t) => t.task_id === activeTaskId) || null,
    [completedTasks, activeTaskId]
  );
  const referenceAoi = activeTaskObj?.aoi_geojson || aoiGeojson;
  const sameAoiCompleted = useMemo(() => {
    const matched = completedTasks.filter((t) => isSameAoiRing(t.aoi_geojson, referenceAoi));
    return matched.length >= 1 ? matched : completedTasks;
  }, [completedTasks, referenceAoi]);
  const sameAoiHistory = useMemo(() => {
    const matched = history.filter((t) => isSameAoiRing(t.aoi_geojson, referenceAoi));
    return matched.length >= 1 ? matched : history;
  }, [history, referenceAoi]);

  if (collapsed) {
    return (
      <div
        style={{
          position: "absolute",
          top: 16,
          left: 16,
          display: "flex",
          gap: 6,
          alignItems: "center",
          zIndex: 6,
        }}
      >
        <button
          type="button"
          onClick={() => setCollapsed(false)}
          style={{
            padding: "8px 12px",
            borderRadius: 8,
            border: "1px solid #1b5e20",
            background: "rgba(255, 255, 255, 0.96)",
            color: "#1b5e20",
            fontFamily: "system-ui, sans-serif",
            fontSize: 12,
            fontWeight: 600,
            boxShadow: "0 2px 10px rgba(0,0,0,0.18)",
            cursor: "pointer",
          }}
        >
          ☰ Mở bảng điều khiển
        </button>
        {onToggleTour && (
          <button
            type="button"
            onClick={onToggleTour}
            title="Bật hoặc tắt hướng dẫn quy trình E2E cho người mới"
            style={{
              padding: "8px 10px",
              borderRadius: 8,
              border: tourEnabled ? "1px solid #ea580c" : "1px solid #cbd5e1",
              background: tourEnabled ? "#fff7ed" : "rgba(255, 255, 255, 0.96)",
              color: tourEnabled ? "#c2410c" : "#334155",
              fontFamily: "system-ui, sans-serif",
              fontSize: 12,
              fontWeight: 700,
              boxShadow: "0 2px 10px rgba(0,0,0,0.18)",
              cursor: "pointer",
            }}
          >
            {tourEnabled ? `🧭 Đang hướng dẫn (${tourStep + 1}/${tourTotal})` : "🧭 Hướng dẫn E2E"}
          </button>
        )}
      </div>
    );
  }

  const statusColors = {
    info: { bg: "#f1f8e9", border: "#c5e1a5", text: "#33691e" },
    error: { bg: "#ffebee", border: "#ef9a9a", text: "#b71c1c" },
    running: { bg: "#fff8e1", border: "#ffe082", text: "#8d6e00" },
  };
  const tone = statusColors[statusTone] || statusColors.info;

  const comparePool = sameAoiCompleted.length >= 2 ? sameAoiCompleted : completedTasks;
  const defaultTargetObj = comparePool[0] || completedTasks[0] || null;
  const defaultBaseObj =
    comparePool.find((t) => t.task_id !== defaultTargetObj?.task_id && t.start_date !== defaultTargetObj?.start_date) ||
    comparePool.find((t) => t.task_id !== defaultTargetObj?.task_id) ||
    completedTasks.find((t) => t.task_id !== defaultTargetObj?.task_id) ||
    null;
  const effectiveTarget = completedTasks.some((t) => t.task_id === targetCompareId)
    ? targetCompareId
    : defaultTargetObj?.task_id || "";
  const effectiveBase = completedTasks.some((t) => t.task_id === baseCompareId)
    ? baseCompareId
    : defaultBaseObj?.task_id || "";
  const selectedBaseObj = completedTasks.find((t) => t.task_id === effectiveBase) || null;
  const selectedTargetObj = completedTasks.find((t) => t.task_id === effectiveTarget) || null;
  const compareAoiMismatch = Boolean(
    selectedBaseObj?.aoi_geojson &&
      selectedTargetObj?.aoi_geojson &&
      !isSameAoiRing(selectedBaseObj.aoi_geojson, selectedTargetObj.aoi_geojson)
  );

  const [sidebarWidth, setSidebarWidth] = useState(390);
  const startSidebarDrag = (e) => {
    e.preventDefault();
    const startX = e.clientX;
    const startW = sidebarWidth;
    const onMove = (mv) => {
      const next = Math.max(300, Math.min(780, startW + (mv.clientX - startX)));
      setSidebarWidth(next);
    };
    const onUp = () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  return (
    <div
      style={{
        position: "absolute",
        top: 16,
        left: 16,
        background: "rgba(255, 255, 255, 0.96)",
        padding: "12px 14px",
        borderRadius: 10,
        boxShadow: "0 4px 16px rgba(0,0,0,0.16)",
        width: sidebarWidth,
        maxWidth: "calc(100vw - 32px)",
        boxSizing: "border-box",
        maxHeight: "calc(100vh - 32px)",
        overflowY: "auto",
        fontFamily: "system-ui, sans-serif",
        fontSize: 13,
        zIndex: 6,
      }}
    >
      <div
        onMouseDown={startSidebarDrag}
        title="Kéo trái/phải để phóng to hoặc thu nhỏ bảng điều khiển"
        style={{
          position: "absolute",
          top: 0,
          right: 0,
          width: 7,
          height: "100%",
          cursor: "ew-resize",
          zIndex: 10,
        }}
      />
      <div data-tour="system-header">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 6 }}>
        <h3 style={{ margin: "0 0 4px", fontSize: 15.5, color: "#1b5e20", lineHeight: 1.25 }}>
          NLCNPM23CS-28 — VQG Tràm Chim
        </h3>
        <div style={{ display: "flex", gap: 4, alignItems: "center", flexShrink: 0 }}>
          {onToggleTour && (
            <button
              type="button"
              onClick={onToggleTour}
              title={tourEnabled ? "Tắt hướng dẫn E2E tương tác" : "Bật hướng dẫn từng bước E2E cho người mới"}
              style={{
                border: tourEnabled ? "1px solid #ea580c" : "1px solid #fdba74",
                background: tourEnabled ? "#ea580c" : "#fff7ed",
                color: tourEnabled ? "#fff" : "#c2410c",
                borderRadius: 5,
                padding: "2px 7px",
                fontSize: 10.5,
                fontWeight: 700,
                cursor: "pointer",
                whiteSpace: "nowrap",
              }}
            >
              {tourEnabled ? `🧭 HD ${tourStep + 1}/${tourTotal}` : "🧭 Hướng dẫn E2E"}
            </button>
          )}
          <button
            type="button"
            title="Thu nhỏ chiều rộng bảng"
            onClick={() => setSidebarWidth((w) => Math.max(300, w - 80))}
            style={{ border: "1px solid #ddd", background: "#fafafa", borderRadius: 4, padding: "2px 6px", fontSize: 11, cursor: "pointer" }}
          >
            ⤡
          </button>
          <button
            type="button"
            title="Phóng to chiều rộng bảng"
            onClick={() => setSidebarWidth((w) => Math.min(780, w + 100))}
            style={{ border: "1px solid #ddd", background: "#fafafa", borderRadius: 4, padding: "2px 6px", fontSize: 11, cursor: "pointer" }}
          >
            ⤢
          </button>
          <button
            type="button"
            title="Thu gọn bảng điều khiển"
            onClick={() => setCollapsed(true)}
            style={{
              border: "1px solid #ddd",
              background: "#fafafa",
              borderRadius: 4,
              padding: "2px 6px",
              fontSize: 12,
              cursor: "pointer",
            }}
          >
            «
          </button>
        </div>
      </div>
      <div style={{ fontSize: 11.5, color: "#555", marginBottom: 6 }}>
        Phân tích lớp phủ 4 lớp & mật độ rừng tràm (lưới {gridSizeM}×{gridSizeM}m)
      </div>

      {systemStatus && (
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 7, fontSize: 10 }}>
          <span
            style={{
              padding: "2px 6px",
              borderRadius: 4,
              background: systemStatus.gee_configured ? "#e8f5e9" : "#ffebee",
              color: systemStatus.gee_configured ? "#1b5e20" : "#c62828",
            }}
          >
            {systemStatus.gee_configured ? "GEE: Sẵn sàng" : "GEE: Chưa có key"}
          </span>
          <span
            title="Mô hình Mốc chuẩn 2026 Val Macro-F1 = 96,0% (4 lớp 1A/1B) • WebGIS 6-băng U-Net mIoU = 53,5% (IoU Tràm = 79,1%)"
            style={{ padding: "2px 6px", borderRadius: 4, background: "#e3f2fd", color: "#0d47a1" }}
          >
            {systemStatus.weights_ready
              ? `AI: Ensemble+U-Net 4 lớp (F1 96.0%${
                  systemStatus.model_metrics?.best_val_miou != null
                    ? ` · U-Net ${Math.round(Number(systemStatus.model_metrics.best_val_miou) * 1000) / 10}%`
                    : ""
                })`
              : "AI: NDVI Fallback"}
          </span>
          <span
            style={{
              padding: "2px 6px",
              borderRadius: 4,
              background: systemStatus.worker_online ? "#e8f5e9" : "#fff3e0",
              color: systemStatus.worker_online ? "#1b5e20" : "#e65100",
            }}
          >
            {systemStatus.worker_online ? "Worker: Online" : "Worker: Offline"}
          </span>
          {wsRealtime && (
            <span
              title="Kết nối WebSocket thời gian thực giữa Frontend và Backend"
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: 4,
                padding: "2px 6px",
                borderRadius: 4,
                background: wsRealtime.connected ? "#ecfdf5" : "#fff7ed",
                color: wsRealtime.connected ? "#047857" : "#c2410c",
                fontWeight: 600,
              }}
            >
              <span
                style={{
                  width: 6,
                  height: 6,
                  borderRadius: "50%",
                  background: wsRealtime.connected ? "#10b981" : "#f59e0b",
                  animation: wsRealtime.connected ? "tramchim-pulse 2s infinite" : "none",
                }}
              />
              {wsRealtime.connected
                ? `Realtime WS${wsRealtime.rttMs != null ? ` (${wsRealtime.rttMs}ms)` : ""}`
                : "WS đang nối lại…"}
            </span>
          )}
        </div>
      )}

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1.15fr", gap: 5, marginBottom: 10 }}>
        <button
          type="button"
          onClick={() => onTabChange?.("analyze")}
          style={{
            padding: "6px 6px",
            fontSize: 11.5,
            fontWeight: 600,
            borderRadius: 6,
            border: activeTab === "analyze" ? "1px solid #1b5e20" : "1px solid #ddd",
            background: activeTab === "analyze" ? "#1b5e20" : "#fafafa",
            color: activeTab === "analyze" ? "#fff" : "#333",
            cursor: "pointer",
            whiteSpace: "nowrap",
          }}
        >
          Phân tích AI
        </button>
        <button
          type="button"
          onClick={() => onTabChange?.("labeling")}
          style={{
            padding: "6px 6px",
            fontSize: 11.5,
            fontWeight: 600,
            borderRadius: 6,
            border: activeTab === "labeling" ? "1px solid #00695c" : "1px solid #ddd",
            background: activeTab === "labeling" ? "#00695c" : "#fafafa",
            color: activeTab === "labeling" ? "#fff" : "#00695c",
            cursor: "pointer",
            whiteSpace: "nowrap",
          }}
        >
          Mini QGIS ({labelFeatures.length})
        </button>
        <button
          type="button"
          onClick={() => onTabChange?.("thesis")}
          style={{
            padding: "6px 6px",
            fontSize: 11,
            fontWeight: 700,
            borderRadius: 6,
            border: activeTab === "thesis" ? "1px solid #7c3aed" : "1px solid #ddd",
            background: activeTab === "thesis" ? "#7c3aed" : "#fafafa",
            color: activeTab === "thesis" ? "#fff" : "#7c3aed",
            cursor: "pointer",
            whiteSpace: "nowrap",
          }}
        >
          Luận văn & Sơ đồ
        </button>
      </div>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        {activeTab === "thesis" && (
          <div data-tour="thesis-panel">
            <ThesisResultsPanel
              summaryStats={summaryStats}
              activeTaskId={activeTaskId}
              startDate={startDate}
              endDate={endDate}
              aoiGeojson={aoiGeojson}
              gridSizeM={gridSizeM}
              isLoading={isLoading}
              progressPct={progressPct}
              progressLabel={progressLabel}
              compareData={compareData}
              completedTasks={completedTasks}
              onSelectHistoryTask={onSelectHistoryTask}
              onTabChange={onTabChange}
            />
          </div>
        )}
        {activeTab === "analyze" && (
          <>
        {/* Season presets + Dates + AOI */}
        <div
          data-tour="aoi-date-controls"
          style={{
            display: "flex",
            flexDirection: "column",
            gap: 8,
            padding: "8px 9px",
            borderRadius: 8,
            background: "#f8fafc",
            border: "1px solid #e2e8f0",
          }}
        >
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", fontSize: 11.5, fontWeight: 700, color: "#14532d" }}>
          <span>① Thời gian & Khu vực (2023–2026)</span>
          <span style={{ fontSize: 10, fontWeight: 500, color: "#64748b" }}>4 lớp chuẩn</span>
        </div>
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          {SEASON_PRESETS.map((preset) => {
            const isActiveSeason = startDate === preset.start && endDate === preset.end;
            return (
              <button
                key={preset.label}
                type="button"
                onClick={() => {
                  onStartDateChange(preset.start);
                  onEndDateChange(preset.end);
                }}
                style={{
                  fontSize: 11,
                  padding: "4px 8px",
                  borderRadius: 4,
                  border: isActiveSeason ? "1px solid #1b5e20" : "1px solid #c8e6c9",
                  background: isActiveSeason ? "#1b5e20" : "#f1f8e9",
                  color: isActiveSeason ? "#fff" : "#1b5e20",
                  fontWeight: isActiveSeason ? 600 : 500,
                  cursor: "pointer",
                }}
              >
                {preset.label}
              </button>
            );
          })}
        </div>

        {/* Year/month picker 2023–2026 */}
        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <select
            title="Chọn năm (2023–2026)"
            defaultValue=""
            onChange={(e) => {
              const [yr, mo] = (e.target.value || "").split("|");
              if (!yr) return;
              const r = buildMonthRange(yr, mo);
              onStartDateChange(r.start);
              onEndDateChange(r.end);
            }}
            style={{ fontSize: 11, padding: "3px 4px", flex: 1, minWidth: 0 }}
          >
            <option value="">Chọn nhanh năm / tháng…</option>
            {MONTH_YEARS.map((yr) => (
              <optgroup key={yr} label={`Năm ${yr}`}>
                {MONTH_OPTIONS.map((m) => (
                  <option key={`${yr}|${m.id}`} value={`${yr}|${m.id}`}>
                    {yr} · {m.label}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </div>
        {startDate && endDate && (
          <div style={{ fontSize: 10.5, color: "#475569" }}>📡 {suggestSensor(startDate, endDate)}</div>
        )}

        {/* Date inputs */}
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
          <label style={{ fontSize: 12 }}>
            Từ ngày
            <input
              type="date"
              value={startDate}
              onChange={(e) => onStartDateChange(e.target.value)}
              style={{ width: "100%", marginTop: 2, boxSizing: "border-box" }}
            />
          </label>
          <label style={{ fontSize: 12 }}>
            Đến ngày
            <input
              type="date"
              value={endDate}
              onChange={(e) => onEndDateChange(e.target.value)}
              style={{ width: "100%", marginTop: 2, boxSizing: "border-box" }}
            />
          </label>
        </div>

        {/* AOI presets */}
        <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
          {AOI_PRESETS.map((preset) => {
            const isActivePreset = isSameAoiRing(preset.geojson, aoiGeojson);
            return (
              <button
                key={preset.id}
                type="button"
                disabled={isLoading || isDrawing}
                onClick={() => onSelectAoiPreset(preset)}
                style={{
                  fontSize: 11,
                  padding: "3px 7px",
                  borderRadius: 4,
                  border: isActivePreset ? "1px solid #1b5e20" : "1px solid #dcdcdc",
                  background: isActivePreset ? "#e8f5e9" : "#fafafa",
                  color: isActivePreset ? "#1b5e20" : "#333",
                  fontWeight: isActivePreset ? 600 : 400,
                  cursor: isLoading || isDrawing ? "not-allowed" : "pointer",
                }}
              >
                {preset.label}
              </button>
            );
          })}
        </div>

        {/* AOI Drawing + Upload */}
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          {drawTarget !== "aoi" ? (
            <>
              <button
                type="button"
                onClick={onStartDrawing}
                disabled={isLoading || isDrawing}
                style={{
                  flex: 1,
                  padding: "6px 8px",
                  fontSize: 12,
                  borderRadius: 4,
                  border: "1px solid #1b5e20",
                  background: "#fff",
                  color: "#1b5e20",
                  cursor: isLoading || isDrawing ? "not-allowed" : "pointer",
                }}
              >
                Vẽ AOI trên bản đồ
              </button>
              <button
                type="button"
                disabled={isLoading || isDrawing}
                onClick={() => fileInputRef.current?.click()}
                style={{
                  padding: "6px 8px",
                  fontSize: 12,
                  borderRadius: 4,
                  border: "1px solid #ccc",
                  background: "#fafafa",
                  cursor: isLoading || isDrawing ? "not-allowed" : "pointer",
                }}
              >
                Tải GeoJSON
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept=".geojson,.json"
                style={{ display: "none" }}
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) onUploadAoiFile(file);
                  e.target.value = "";
                }}
              />
            </>
          ) : (
            <>
              <button
                type="button"
                onClick={onFinishDrawing}
                disabled={draftCount < 3}
                style={{
                  flex: 1,
                  padding: "6px 8px",
                  fontSize: 12,
                  borderRadius: 4,
                  border: "none",
                  background: draftCount >= 3 ? "#d84315" : "#bdbdbd",
                  color: "#fff",
                  cursor: draftCount >= 3 ? "pointer" : "not-allowed",
                }}
              >
                Chốt ({draftCount} điểm)
              </button>
              <button
                type="button"
                onClick={onUndoDraftPoint}
                disabled={draftCount === 0}
                style={{
                  padding: "6px 8px",
                  fontSize: 12,
                  borderRadius: 4,
                  border: "1px solid #ccc",
                  background: "#fff",
                  cursor: draftCount === 0 ? "not-allowed" : "pointer",
                }}
              >
                Hoàn tác
              </button>
              <button
                type="button"
                onClick={onCancelDrawing}
                style={{
                  padding: "6px 8px",
                  fontSize: 12,
                  borderRadius: 4,
                  border: "1px solid #ccc",
                  background: "#fff",
                  cursor: "pointer",
                }}
              >
                Hủy
              </button>
            </>
          )}
        </div>

        {drawTarget === "aoi" && (
          <div style={{ fontSize: 11, color: "#bf360c", background: "#fbe9e7", padding: 6, borderRadius: 4 }}>
            Click trên bản đồ để chọn ít nhất 3 đỉnh vùng AOI (double-click hoặc bấm "Chốt").
          </div>
        )}
        </div>

        <div
          data-tour="analyze-trigger"
          style={{
            display: "flex",
            flexDirection: "column",
            gap: 8,
            padding: "8px 9px",
            borderRadius: 8,
            background: "#ffffff",
            border: "1px solid #cbd5e1",
          }}
        >
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", fontSize: 11.5, fontWeight: 700, color: "#14532d", gap: 6 }}>
          <span>② Mô hình AI & Chạy Phân tích</span>
          {(systemStatus?.gpu_info?.cuda_available || systemStatus?.model_metrics?.device === "cuda") ? (
            <span
              title={systemStatus?.gpu_info?.gpu_name || "CUDA GPU đang kích hoạt trên worker"}
              style={{
                fontSize: 10,
                fontWeight: 700,
                padding: "2px 6px",
                borderRadius: 999,
                background: "#dcfce7",
                color: "#166534",
                border: "1px solid #86efac",
                whiteSpace: "nowrap",
              }}
            >
              ⚡ GPU: {(systemStatus?.gpu_info?.gpu_name || "CUDA").replace("NVIDIA GeForce ", "")}
            </span>
          ) : (
            <span style={{ fontSize: 10, fontWeight: 500, color: "#64748b" }}>Lưới 50×50m</span>
          )}
        </div>
        <label style={{ fontSize: 12, display: "flex", flexDirection: "column", gap: 3 }}>
          <span>Chế độ mô hình phân loại</span>
          <select
            value={modelMode}
            disabled={isLoading}
            onChange={(e) => onModelModeChange(e.target.value)}
            style={{ fontSize: 12, padding: "4px 6px", borderRadius: 4, border: "1px solid #ccc" }}
          >
            <option value="auto">Tự động (ưu tiên U-Net AI)</option>
            <option value="unet" disabled={!systemStatus?.weights_ready}>
              Chỉ dùng U-Net Deep Learning
            </option>
            <option value="fallback">Ngưỡng phổ vật lý (Fallback)</option>
          </select>
        </label>

        <div style={{ display: "flex", gap: 6, alignItems: "center", justifyContent: "space-between", fontSize: 11.5 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
            <span style={{ color: "#444" }}>Lưới:</span>
            {[50, 100].map((sz) => (
              <button
                key={sz}
                type="button"
                disabled={isLoading}
                onClick={() => onGridSizeMChange?.(sz)}
                style={{
                  padding: "3px 7px",
                  borderRadius: 4,
                  border: gridSizeM === sz ? "1.5px solid #1b5e20" : "1px solid #cbd5e1",
                  background: gridSizeM === sz ? "#e8f5e9" : "#fff",
                  color: gridSizeM === sz ? "#1b5e20" : "#444",
                  fontWeight: gridSizeM === sz ? 700 : 500,
                  cursor: isLoading ? "not-allowed" : "pointer",
                  fontSize: 11,
                }}
              >
                {sz}×{sz}m
              </button>
            ))}
          </div>
          <label style={{ display: "flex", alignItems: "center", gap: 4, cursor: "pointer", color: "#334155" }}>
            <input
              type="checkbox"
              checked={Boolean(smoothContours)}
              disabled={isLoading}
              onChange={(e) => onSmoothContoursChange?.(e.target.checked)}
            />
            <span>Mượt đường bao</span>
          </label>
        </div>

        {matchingCachedTask && !isLoading && matchingCachedTask.task_id !== activeTaskId && (
          <div
            style={{
              padding: "6px 8px",
              borderRadius: 6,
              background: "#f0fdf4",
              border: "1px solid #86efac",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 6,
            }}
          >
            <div style={{ fontSize: 10.5, color: "#166534", lineHeight: 1.35 }}>
              <strong>Đã có kết quả sẵn</strong> ({matchingCachedTask.summary_stats?.melaleuca_area_ha ?? "–"} ha tràm)
            </div>
            <button
              type="button"
              onClick={() => onLoadCachedTask?.(matchingCachedTask)}
              style={{
                padding: "4px 8px",
                borderRadius: 5,
                border: "none",
                background: "#16a34a",
                color: "#fff",
                fontSize: 11,
                fontWeight: 700,
                cursor: "pointer",
                whiteSpace: "nowrap",
              }}
            >
              ⚡ Mở ngay (&lt;0.1s)
            </button>
          </div>
        )}

        <div style={{ display: "flex", gap: 6, alignItems: "stretch" }}>
          <button
            type="button"
            onClick={onAnalyze}
            disabled={isLoading || isDrawing}
            style={{
              flex: 1,
              padding: "9px 10px",
              background: isLoading || isDrawing ? "#6c757d" : "#1b5e20",
              color: "#fff",
              border: "none",
              borderRadius: 6,
              fontWeight: 600,
              cursor: isLoading || isDrawing ? "not-allowed" : "pointer",
            }}
          >
            {isLoading ? "Đang xử lý..." : "Phân tích vùng đã chọn"}
          </button>
          {onPreflightCheck && (
            <button
              type="button"
              disabled={isPreflighting || isLoading || isDrawing}
              onClick={onPreflightCheck}
              title="Kiểm tra nhanh số cảnh Sentinel-2 & Sentinel-1 khả dụng trên GEE"
              style={{
                padding: "8px 9px",
                borderRadius: 6,
                border: "1px solid #0284c7",
                background: isPreflighting ? "#e0f2fe" : "#f0f9ff",
                color: "#0369a1",
                fontSize: 11,
                fontWeight: 600,
                cursor: isPreflighting || isLoading || isDrawing ? "not-allowed" : "pointer",
                whiteSpace: "nowrap",
              }}
            >
              {isPreflighting ? "Đang soi..." : "Soi cảnh S2/S1"}
            </button>
          )}
        </div>
        {preflightInfo && (
          <div
            style={{
              fontSize: 10.5,
              padding: "5px 8px",
              borderRadius: 5,
              background: preflightInfo.s2_scenes > 0 || preflightInfo.s1_scenes > 0 ? "#ecfdf5" : "#fff7ed",
              border: `1px solid ${preflightInfo.s2_scenes > 0 || preflightInfo.s1_scenes > 0 ? "#86efac" : "#fdba74"}`,
              color: "#1e293b",
              lineHeight: 1.4,
            }}
          >
            <div style={{ fontWeight: 700, marginBottom: 2 }}>
              S2 L2A: {preflightInfo.s2_scenes ?? 0} cảnh • S1 Radar: {preflightInfo.s1_scenes ?? 0} cảnh
              {preflightInfo.flood_season ? " (Mùa lũ)" : ""}
            </div>
            <div>{preflightInfo.recommendation}</div>
          </div>
        )}

        {/* Realtime progress bar */}
        {isLoading && (
          <div style={{ fontSize: 11 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 3, gap: 6 }}>
              <span>{progressLabel || "Đang xử lý..."}</span>
              <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <strong>{progressPct}%</strong>
                <button
                  type="button"
                  onClick={onCancelTask}
                  style={{
                    fontSize: 10,
                    padding: "1px 6px",
                    borderRadius: 4,
                    border: "1px solid #ef9a9a",
                    background: "#ffebee",
                    color: "#c62828",
                    cursor: "pointer",
                  }}
                >
                  Hủy
                </button>
              </span>
            </div>
            <div style={{ height: 6, background: "#e0e0e0", borderRadius: 4, overflow: "hidden" }}>
              <div
                style={{
                  width: `${Math.max(5, Math.min(100, progressPct))}%`,
                  height: "100%",
                  background: "#2e7d32",
                  transition: "width 0.3s ease",
                }}
              />
            </div>
          </div>
        )}

        <div
          style={{
            fontSize: 12,
            padding: "8px 10px",
            borderRadius: 6,
            background: tone.bg,
            border: `1px solid ${tone.border}`,
            color: tone.text,
            wordBreak: "break-word",
          }}
        >
          {status}
        </div>
        </div>

        {summaryStats && (
          <div style={{ borderTop: "1px solid #e0e0e0", paddingTop: 10 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8, gap: 6 }}>
              <div style={{ fontWeight: 700, color: "#14532d", fontSize: 12.5 }}>
                ③ Kết quả phân tích (4 lớp &amp; Mật độ)
              </div>
              {summaryStats.valid_area_ha != null && (
                <span style={{ fontSize: 10.5, fontWeight: 700, color: "#166534", background: "#f0fdf4", border: "1px solid #bbf7d0", padding: "2px 6px", borderRadius: 999 }}>
                  {summaryStats.valid_area_ha} ha ({(Number(summaryStats.valid_area_ha) / 100).toFixed(2)} km²)
                </span>
              )}
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6, marginBottom: 8 }}>
              <div style={{ background: "#f5f5f5", padding: 8, borderRadius: 6 }}>
                <div style={{ fontSize: 11, color: "#666" }}>Diện tích tràm</div>
                <div style={{ fontWeight: 700, fontSize: 15 }}>
                  {summaryStats.melaleuca_area_ha} ha
                </div>
              </div>
              <div style={{ background: "#f5f5f5", padding: 8, borderRadius: 6 }}>
                <div style={{ fontSize: 11, color: "#666" }}>Mật độ TB (ô ≥10%)</div>
                <div style={{ fontWeight: 700, fontSize: 15 }}>
                  {summaryStats.mean_density_pct}%
                </div>
                {summaryStats.mean_soft_density_pct != null && (
                  <div style={{ fontSize: 10, color: "#1b5e20" }}>
                    Mềm (Sub-pixel): {summaryStats.mean_soft_density_pct}%
                  </div>
                )}
              </div>
              <div style={{ background: "#f5f5f5", padding: 8, borderRadius: 6 }}>
                <div style={{ fontSize: 11, color: "#666" }}>
                  Số ô lưới {summaryStats.grid_size_m || 50}m
                </div>
                <div style={{ fontWeight: 700 }}>{summaryStats.grid_cells}</div>
              </div>
              <div style={{ background: "#f5f5f5", padding: 8, borderRadius: 6 }}>
                <div style={{ fontSize: 11, color: "#666" }}>Mô hình / Thiết bị</div>
                <div style={{ fontWeight: 600, fontSize: 11 }}>
                  {String(summaryStats.method || "").startsWith("unet")
                    ? summaryStats.engine === "onnx_cuda"
                      ? "U-Net ONNX • GPU CUDA"
                      : "U-Net"
                    : summaryStats.method === "anchor_2026_4class_report_calibrated"
                      ? "Mốc chuẩn 2026 • Hiệu chỉnh Bảng 11"
                      : summaryStats.method === "anchor_2026_4class_ensemble"
                        ? "Mốc chuẩn 2026 • Ensemble 4 lớp"
                      : summaryStats.method === "s1_sar_flood_fallback"
                        ? "Sentinel-1 SAR"
                        : "NDVI Fallback"}{" "}
                  {summaryStats.engine === "onnx_cuda"
                    ? ""
                    : `(${String(summaryStats.device || "cpu").toUpperCase()})`}
                </div>
                {(summaryStats.gpu_name || summaryStats.sensor || summaryStats.total_sec != null) && (
                  <div style={{ fontSize: 10, color: "#555" }}>
                    {summaryStats.gpu_name
                      ? String(summaryStats.gpu_name).replace("NVIDIA GeForce ", "")
                      : summaryStats.sensor}
                    {summaryStats.total_sec != null ? ` • ${summaryStats.total_sec}s` : ""}
                  </div>
                )}
              </div>
            </div>

            <div style={{ display: "flex", gap: 6, marginBottom: 8 }}>
              <button
                type="button"
                onClick={() => onDensityLayerTargetChange?.("melaleuca")}
                style={{
                  flex: 1,
                  padding: "6px 8px",
                  fontSize: 11,
                  fontWeight: 600,
                  borderRadius: 6,
                  border: densityLayerTarget === "melaleuca" ? "1.5px solid #1b5e20" : "1px solid #d0d7de",
                  background: densityLayerTarget === "melaleuca" ? "#e8f5e9" : "#fff",
                  color: densityLayerTarget === "melaleuca" ? "#1b5e20" : "#444",
                  cursor: "pointer",
                }}
              >
                🌳 Mật độ Rừng tràm ({summaryStats.grid_size_m || gridSizeM}m)
              </button>
              <button
                type="button"
                onClick={() => onDensityLayerTargetChange?.("grass")}
                disabled={!hasGrassDensityData && summaryStats?.grass_area_ha == null}
                style={{
                  flex: 1,
                  padding: "6px 8px",
                  fontSize: 11,
                  fontWeight: 600,
                  borderRadius: 6,
                  border: densityLayerTarget === "grass" ? "1.5px solid #558b2f" : "1px solid #d0d7de",
                  background: densityLayerTarget === "grass" ? "#f1f8e9" : "#fff",
                  color: densityLayerTarget === "grass" ? "#33691e" : "#444",
                  cursor: hasGrassDensityData || summaryStats?.grass_area_ha != null ? "pointer" : "not-allowed",
                  opacity: hasGrassDensityData || summaryStats?.grass_area_ha != null ? 1 : 0.6,
                }}
              >
                🌾 Mật độ Cỏ ngập nước ({summaryStats.grid_size_m || gridSizeM}m)
              </button>
            </div>

            {summaryStats.grass_area_ha != null && (
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6, marginBottom: 8, fontSize: 12 }}>
                <div style={{ background: "#f1f8e9", padding: 8, borderRadius: 6, border: "1px solid #dcedc8" }}>
                  <div style={{ fontSize: 11, color: "#33691e" }}>Diện tích Cỏ ngập nước</div>
                  <div style={{ fontWeight: 700, fontSize: 14, color: "#33691e" }}>{summaryStats.grass_area_ha} ha</div>
                </div>
                <div style={{ background: "#f1f8e9", padding: 8, borderRadius: 6, border: "1px solid #dcedc8" }}>
                  <div style={{ fontSize: 11, color: "#33691e" }}>Mật độ TB Cỏ ({summaryStats.grid_size_m || gridSizeM}m)</div>
                  <div style={{ fontWeight: 700, fontSize: 14, color: "#33691e" }}>{summaryStats.mean_grass_density_pct}% ({summaryStats.grass_grid_cells} ô)</div>
                </div>
              </div>
            )}

            {summaryStats.density_class_counts && (
              <div style={{ fontSize: 11, color: "#444", marginBottom: 6 }}>
                Phân bố ô: Thưa{" "}
                <strong>{summaryStats.density_class_counts["Thưa"] || 0}</strong> • Trung bình{" "}
                <strong>{summaryStats.density_class_counts["Trung bình"] || 0}</strong> • Dày{" "}
                <strong>{summaryStats.density_class_counts["Dày"] || 0}</strong>
                {summaryStats.flood_season
                  ? ` • Mùa lũ (${summaryStats.flooded_melaleuca_ha || 0} ha ngập)`
                  : ""}
              </div>
            )}

            {landcoverBreakdown && (
              <div style={{ fontSize: 11, color: "#333", marginBottom: 6, background: "#fafafa", padding: 6, borderRadius: 4 }}>
                <div style={{ fontWeight: 600, marginBottom: 4 }}>Diện tích lớp phủ 10m (ha):</div>
                <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                  {landcoverBreakdown.map((item) => (
                    <div key={item.name} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                      <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
                        <span style={{ width: 9, height: 9, borderRadius: 2, background: item.swatch, display: "inline-block" }} />
                        <span>{item.name}</span>
                      </span>
                      <span>
                        <strong>{item.ha} ha</strong> <span style={{ color: "#666" }}>({item.pct}%)</span>
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div style={{ display: "flex", gap: 10, fontSize: 12, flexWrap: "wrap", alignItems: "center" }}>
              {resultUrls?.geojson && (
                <a href={resultUrls.geojson} target="_blank" rel="noreferrer">
                  Tải GeoJSON
                </a>
              )}
              {resultUrls?.tiff && (
                <a href={resultUrls.tiff} target="_blank" rel="noreferrer">
                  Tải GeoTIFF
                </a>
              )}
              {resultUrls?.composite && (
                <a href={resultUrls.composite} target="_blank" rel="noreferrer">
                  Ảnh Sentinel-2
                </a>
              )}
              {resultBundleUrl && (
                <a href={resultBundleUrl} download style={{ fontWeight: 600, color: "#0d47a1" }}>
                  Tải gói QGIS (.zip)
                </a>
              )}
              {hasDensityData && (
                <button
                  type="button"
                  onClick={onExportCsv}
                  style={{
                    fontSize: 11,
                    padding: "3px 8px",
                    borderRadius: 4,
                    border: "1px solid #1b5e20",
                    background: "#fff",
                    color: "#1b5e20",
                    cursor: "pointer",
                  }}
                >
                  Xuất CSV
                </button>
              )}
              {onTabChange && (
                <button
                  type="button"
                  onClick={() => onTabChange("thesis")}
                  style={{
                    width: "100%",
                    marginTop: 2,
                    fontSize: 11.5,
                    fontWeight: 700,
                    padding: "6px 10px",
                    borderRadius: 6,
                    border: "1px solid #7c3aed",
                    background: "#f5f3ff",
                    color: "#6d28d9",
                    cursor: "pointer",
                  }}
                >
                  📊 Xem Sơ đồ &amp; Báo cáo Luận văn của vùng này →
                </button>
              )}
            </div>
          </div>
        )}

        {/* Compare 2 periods */}
        {completedTasks.length >= 2 && (
          <div style={{ borderTop: "1px solid #e0e0e0", paddingTop: 10 }}>
            <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
              So sánh biến động 2 kỳ
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr) minmax(0, 1fr)", gap: 6, marginBottom: 6 }}>
              <select
                value={effectiveBase}
                onChange={(e) => setBaseCompareId(e.target.value)}
                style={{ fontSize: 11, padding: 4, minWidth: 0, width: "100%", boxSizing: "border-box", overflow: "hidden", textOverflow: "ellipsis" }}
              >
                {completedTasks.map((t) => (
                  <option key={`b-${t.task_id}`} value={t.task_id}>
                    Gốc: [{getAoiPresetLabel(t.aoi_geojson, true)}] {t.start_date}
                    {t.summary_stats?.melaleuca_area_ha != null
                      ? ` (${t.summary_stats.melaleuca_area_ha}ha)`
                      : ""}
                  </option>
                ))}
              </select>
              <select
                value={effectiveTarget}
                onChange={(e) => setTargetCompareId(e.target.value)}
                style={{ fontSize: 11, padding: 4, minWidth: 0, width: "100%", boxSizing: "border-box", overflow: "hidden", textOverflow: "ellipsis" }}
              >
                {completedTasks.map((t) => (
                  <option key={`t-${t.task_id}`} value={t.task_id}>
                    Đích: [{getAoiPresetLabel(t.aoi_geojson, true)}] {t.start_date}
                    {t.summary_stats?.melaleuca_area_ha != null
                      ? ` (${t.summary_stats.melaleuca_area_ha}ha)`
                      : ""}
                  </option>
                ))}
              </select>
            </div>
            {compareAoiMismatch && (
              <div style={{ fontSize: 10, color: "#b45309", background: "#fffbeb", border: "1px solid #fde68a", padding: "3px 6px", borderRadius: 4, marginBottom: 5 }}>
                ⚠ Hai tác vụ đang khác khu vực AOI — nên chọn 2 kỳ cùng khu vực để so sánh biến động chuẩn.
              </div>
            )}
            <div style={{ display: "flex", gap: 6 }}>
              <button
                type="button"
                disabled={!effectiveBase || !effectiveTarget || effectiveBase === effectiveTarget}
                onClick={() => onCompareTasks(effectiveBase, effectiveTarget)}
                style={{
                  flex: 1,
                  padding: "5px 8px",
                  fontSize: 11,
                  borderRadius: 4,
                  border: "none",
                  background: effectiveBase === effectiveTarget ? "#bdbdbd" : "#0277bd",
                  color: "#fff",
                  cursor: effectiveBase === effectiveTarget ? "not-allowed" : "pointer",
                }}
              >
                So sánh 2 kỳ
              </button>
              {compareData && (
                <button
                  type="button"
                  onClick={onClearCompare}
                  style={{
                    padding: "5px 8px",
                    fontSize: 11,
                    borderRadius: 4,
                    border: "1px solid #ccc",
                    background: "#fff",
                    cursor: "pointer",
                  }}
                >
                  Thoát
                </button>
              )}
            </div>
            {compareData?.summary && (
              <div style={{ marginTop: 6, fontSize: 11, background: "#e3f2fd", padding: 8, borderRadius: 6 }}>
                <div>
                  Biến động diện tích:{" "}
                  <strong>
                    {compareData.summary.delta_area_ha > 0 ? "+" : ""}
                    {compareData.summary.delta_area_ha} ha
                  </strong>
                </div>
                <div>
                  Chênh mật độ TB:{" "}
                  <strong>
                    {compareData.summary.delta_mean_pct > 0 ? "+" : ""}
                    {compareData.summary.delta_mean_pct}%
                  </strong>
                </div>
                <div>
                  Tăng: <strong>{compareData.summary.increased_cells}</strong> • Giảm:{" "}
                  <strong>{compareData.summary.decreased_cells}</strong> • Ổn định:{" "}
                  <strong>{compareData.summary.stable_cells}</strong>
                </div>
                {compareData.summary.landcover_delta_ha &&
                  Object.keys(compareData.summary.landcover_delta_ha).length > 0 && (
                    <div style={{ marginTop: 6, paddingTop: 5, borderTop: "1px solid #bbdefb" }}>
                      <div style={{ fontWeight: 600, marginBottom: 2 }}>Biến động 4 lớp phủ (ha):</div>
                      {Object.entries(compareData.summary.landcover_delta_ha).map(([cls, info]) => (
                        <div key={cls} style={{ display: "flex", justifyContent: "space-between", gap: 6 }}>
                          <span>{cls}</span>
                          <span>
                            {info.base_ha} → {info.target_ha}{" "}
                            <strong style={{ color: info.delta_ha >= 0 ? "#1b5e20" : "#c62828" }}>
                              ({info.delta_ha > 0 ? "+" : ""}
                              {info.delta_ha})
                            </strong>
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                {compareData.summary.transitions_ha?.length > 0 && (
                  <div style={{ marginTop: 6, paddingTop: 5, borderTop: "1px solid #bbdefb" }}>
                    <div style={{ fontWeight: 600, marginBottom: 2 }}>Chuyển đổi 10m đáng chú ý (ha):</div>
                    {compareData.summary.transitions_ha.slice(0, 5).map((tr, idx) => (
                      <div key={idx} style={{ display: "flex", justifyContent: "space-between", gap: 6, fontSize: 10.5 }}>
                        <span>{tr.label}</span>
                        <strong>{tr.ha} ha</strong>
                      </div>
                    ))}
                  </div>
                )}
                {compareData.summary.loss_hotspots?.length > 0 && (
                  <div style={{ marginTop: 6, paddingTop: 5, borderTop: "1px solid #bbdefb" }}>
                    <div style={{ fontWeight: 600, color: "#b91c1c", marginBottom: 3 }}>
                      Điểm nóng mất rừng / ngập sâu (bấm để zoom):
                    </div>
                    <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                      {compareData.summary.loss_hotspots.map((hs, idx) => (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => onFocusCoord?.(hs.lng, hs.lat, 15.5)}
                          style={{
                            border: "1px solid #fca5a5",
                            background: "#fef2f2",
                            color: "#991b1b",
                            borderRadius: 4,
                            padding: "2px 6px",
                            fontSize: 10,
                            fontWeight: 600,
                            cursor: "pointer",
                          }}
                        >
                          #{idx + 1} · {hs.kind} ({hs.area_ha} ha)
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        <DensityTrendChart history={sameAoiHistory} />

        {history.length > 0 && (() => {
          const q = historyQuery.trim().toLowerCase();
          const filteredHistory = history.filter((item) => {
            if (historyFilter === "SUCCESS" && item.status !== "SUCCESS") return false;
            if (historyFilter === "FAILED" && item.status !== "FAILED") return false;
            const tag = getAoiPresetLabel(item.aoi_geojson, true);
            if (q && !`${tag} ${item.start_date} ${item.end_date} ${item.status}`.toLowerCase().includes(q)) return false;
            return true;
          });
          const succ = sameAoiHistory
            .filter((it) => it.status === "SUCCESS" && it.result_geojson_url && it.start_date)
            .sort((a, b) => String(a.start_date).localeCompare(String(b.start_date)));
          const activeIdx = succ.findIndex((it) => it.task_id === activeTaskId);
          const years = [...new Set(succ.map((it) => it.start_date.slice(0, 4)))];
          const tlYear =
            timelineYear ||
            (activeIdx >= 0 ? succ[activeIdx].start_date.slice(0, 4) : years[years.length - 1]);
          const quarterOf = (it) => Math.floor((Number(it.start_date.slice(5, 7)) - 1) / 3) + 1;
          const pickQuarter = (q) => {
            const list = succ.filter((it) => it.start_date.slice(0, 4) === tlYear && quarterOf(it) === q);
            return list.length ? list[list.length - 1] : null;
          };
          const stepTimeline = (dir) => {
            const base = activeIdx >= 0 ? activeIdx : dir > 0 ? -1 : succ.length;
            const nxt = succ[base + dir];
            if (nxt) {
              setTimelineYear(nxt.start_date.slice(0, 4));
              onSelectHistoryTask(nxt);
            }
          };
          const chipStyle = (on, disabled) => ({
            padding: "2px 7px",
            fontSize: 10.5,
            borderRadius: 4,
            border: on ? "1px solid #1b5e20" : "1px solid #cbd5e1",
            background: on ? "#1b5e20" : "#fff",
            color: on ? "#fff" : disabled ? "#cbd5e1" : "#1b5e20",
            fontWeight: 600,
            cursor: disabled ? "not-allowed" : "pointer",
          });
          const timelineBar =
            succ.length >= 1 ? (
              <div style={{ marginBottom: 6, padding: 6, background: "#f8fafc", border: "1px solid #e2e8f0", borderRadius: 6 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 4, flexWrap: "wrap", marginBottom: 4 }}>
                  <span style={{ fontSize: 10.5, fontWeight: 700, color: "#334155" }}>🕓 Xem bản đồ theo mốc:</span>
                  <button type="button" title="Kỳ trước" disabled={activeIdx <= 0 && activeIdx !== -1} onClick={() => stepTimeline(-1)} style={chipStyle(false, activeIdx === 0)}>◀</button>
                  <button type="button" title="Kỳ sau" disabled={activeIdx === succ.length - 1} onClick={() => stepTimeline(1)} style={chipStyle(false, activeIdx === succ.length - 1)}>▶</button>
                  <span style={{ fontSize: 10, color: "#64748b" }}>{activeIdx >= 0 ? `${activeIdx + 1}/${succ.length}` : `${succ.length} mốc`}</span>
                </div>
                <div style={{ display: "flex", gap: 4, flexWrap: "wrap", marginBottom: 4 }}>
                  {years.map((y) => (
                    <button key={y} type="button" onClick={() => setTimelineYear(y)} style={chipStyle(y === tlYear, false)}>{y}</button>
                  ))}
                </div>
                <div style={{ display: "flex", gap: 4 }}>
                  {[1, 2, 3, 4].map((q) => {
                    const it = pickQuarter(q);
                    return (
                      <button
                        key={q}
                        type="button"
                        disabled={!it}
                        title={it ? `${it.start_date} → ${it.end_date}` : `Chưa phân tích Q${q}/${tlYear}`}
                        onClick={() => it && onSelectHistoryTask(it)}
                        style={chipStyle(Boolean(it) && it.task_id === activeTaskId, !it)}
                      >
                        Q{q}
                      </button>
                    );
                  })}
                </div>
              </div>
            ) : null;
          return (
          <div style={{ borderTop: "1px solid #e0e0e0", paddingTop: 10 }}>
            {timelineBar}
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, marginBottom: 5 }}>
              <span style={{ fontSize: 12, fontWeight: 600 }}>
                Lịch sử tác vụ ({filteredHistory.length}/{history.length})
              </span>
              {history.length >= 2 && (
                <div style={{ display: "flex", gap: 3 }}>
                  {[
                    { id: "all", label: "Tất cả" },
                    { id: "SUCCESS", label: "Đạt" },
                    { id: "FAILED", label: "Lỗi" },
                  ].map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => setHistoryFilter(opt.id)}
                      style={{
                        padding: "1px 5px",
                        fontSize: 9.5,
                        borderRadius: 3,
                        border: historyFilter === opt.id ? "1px solid #1b5e20" : "1px solid #cbd5e1",
                        background: historyFilter === opt.id ? "#e8f5e9" : "#fff",
                        color: historyFilter === opt.id ? "#1b5e20" : "#475569",
                        fontWeight: 600,
                        cursor: "pointer",
                      }}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              )}
            </div>
            {history.length >= 2 && (
              <input
                type="text"
                placeholder="Lọc nhanh theo ngày (vd: 2025-01)..."
                value={historyQuery}
                onChange={(e) => setHistoryQuery(e.target.value)}
                style={{
                  width: "100%",
                  boxSizing: "border-box",
                  marginBottom: 5,
                  padding: "3px 6px",
                  fontSize: 10.5,
                  borderRadius: 4,
                  border: "1px solid #cbd5e1",
                }}
              />
            )}
            <div style={{ display: "flex", flexDirection: "column", gap: 4, maxHeight: 150, overflowY: "auto" }}>
              {filteredHistory.map((item) => {
                const isActive = item.task_id === activeTaskId;
                return (
                  <div
                    key={item.task_id}
                    style={{
                      display: "flex",
                      gap: 4,
                      alignItems: "center",
                    }}
                  >
                    <button
                      type="button"
                      onClick={() => onSelectHistoryTask(item)}
                      style={{
                        flex: 1,
                        textAlign: "left",
                        padding: "6px 8px",
                        borderRadius: 5,
                        border: isActive ? "1px solid #1b5e20" : "1px solid #e0e0e0",
                        background: isActive ? "#e8f5e9" : "#fff",
                        cursor: "pointer",
                        fontSize: 11,
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                      }}
                    >
                      <span>
                        [{getAoiPresetLabel(item.aoi_geojson, true)}] {item.start_date} → {item.end_date}
                        {item.summary_stats?.melaleuca_area_ha != null
                          ? ` (${item.summary_stats.melaleuca_area_ha} ha)`
                          : ""}
                      </span>
                      <span
                        style={{
                          fontWeight: 600,
                          color:
                            item.status === "SUCCESS"
                              ? "#1b5e20"
                              : item.status === "FAILED"
                                ? "#c62828"
                                : "#ef6c00",
                        }}
                      >
                        {item.status}
                      </span>
                    </button>
                    <button
                      type="button"
                      title="Xóa tác vụ"
                      onClick={() => onDeleteHistoryTask(item.task_id)}
                      style={{
                        padding: "5px 7px",
                        borderRadius: 5,
                        border: "1px solid #ffcdd2",
                        background: "#fff",
                        color: "#c62828",
                        cursor: "pointer",
                        fontSize: 11,
                        fontWeight: 700,
                      }}
                    >
                      ×
                    </button>
                  </div>
                );
              })}
            </div>
          </div>
          );
        })()}
          </>
        )}

        {/* Mini QGIS Web Labeling */}
        {activeTab === "labeling" && (
        <div>
          <div data-tour="mini-qgis-classes">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
            <span style={{ fontSize: 12, fontWeight: 700, color: "#00695c" }}>
              Mini QGIS — Vẽ 40 vùng (4 lớp) ({labelFeatures.length}/40)
            </span>
            <div style={{ display: "flex", gap: 4 }}>
              {onOpenLabelGuide && (
                <button
                  type="button"
                  onClick={onOpenLabelGuide}
                  title="Xem hướng dẫn viễn thám B8-B4-B3, 3 nguyên tắc vàng & phím tắt"
                  style={{
                    fontSize: 10,
                    padding: "2px 6px",
                    borderRadius: 4,
                    border: "1px solid #0284c7",
                    background: "#e0f2fe",
                    color: "#0369a1",
                    fontWeight: 700,
                    cursor: "pointer",
                  }}
                >
                  ? Hướng dẫn B8-B4-B3
                </button>
              )}
            </div>
          </div>

          {(() => {
            const counts4 = { 1: 0, 2: 0, 3: 0, 4: 0 };
            for (const f of labelFeatures) {
              const cid = Number(f.properties?.class_id || 0);
              if (cid >= 1 && cid <= 4) counts4[cid] += 1;
            }
            const hasSavedData = Number(trainStats?.patches || 0) > 0;
            const step1Done = [1, 2, 3, 4].every((c) => counts4[c] >= 10) || hasSavedData;
            const step2Done = !maskDirty && hasSavedData;
            const step3Done = Boolean(systemStatus?.weights_ready && retrainStatus?.status === "SUCCESS");
            const steps = [
              { num: 1, title: "Vẽ 40 vùng", done: step1Done, active: !step1Done },
              { num: 2, title: "Ép Mask", done: step2Done, active: (step1Done || labelFeatures.length > 0) && !step2Done },
              { num: 3, title: "Train AI", done: step3Done, active: step2Done && !isRetraining },
            ];
            return (
              <div
                title="Quy trình 3 bước chuẩn cho người mới: Vẽ mẫu các lớp trên nền B8-B4-B3 -> Lưu & Ép Mask AI -> Huấn luyện U-Net"
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(3, 1fr)",
                  gap: 4,
                  marginBottom: 6,
                  fontSize: 10,
                }}
              >
                {steps.map((st) => (
                  <div
                    key={st.num}
                    style={{
                      padding: "3px 5px",
                      borderRadius: 4,
                      textAlign: "center",
                      fontWeight: 700,
                      border: st.done
                        ? "1px solid #86efac"
                        : st.active
                          ? "1px solid #0284c7"
                          : "1px solid #e2e8f0",
                      background: st.done ? "#f0fdf4" : st.active ? "#f0f9ff" : "#f8fafc",
                      color: st.done ? "#166534" : st.active ? "#0369a1" : "#64748b",
                    }}
                  >
                    {st.done ? `✓ ${st.num}. ${st.title}` : `${st.num}. ${st.title}`}
                  </div>
                ))}
              </div>
            );
          })()}

          <div style={{ display: "flex", alignItems: "center", gap: 4, marginBottom: 6 }}>
            <button
              type="button"
              onClick={() => onSelectS2Ref("false")}
              title="Màu giả Cận hồng ngoại (B8-B4-B3) — tiêu chuẩn bắt buộc để tách rạch ròi nước/cỏ/rừng tràm"
              style={{
                flex: 1,
                fontSize: 10,
                padding: "4px 6px",
                borderRadius: 4,
                border: s2RefKind === "false" ? "1.5px solid #00695c" : "1px solid #cfd8dc",
                background: s2RefKind === "false" ? "#00695c" : "#fff",
                color: s2RefKind === "false" ? "#fff" : "#37474f",
                fontWeight: 700,
                cursor: "pointer",
              }}
            >
              {isPeekingRgb ? "B8-B4-B3 (Chuẩn)" : s2RefKind === "false" ? "✓ B8-B4-B3 (Chuẩn)" : "Bật B8-B4-B3"}
            </button>
            <button
              type="button"
              onClick={() => onSelectS2Ref("swir")}
              title="Màu giả Ẩm/Ngập SWIR (B11-B8-B4) để tách đồng cỏ năng, đất cháy và vùng ngập"
              style={{
                flex: 1,
                fontSize: 10,
                padding: "4px 6px",
                borderRadius: 4,
                border: s2RefKind === "swir" ? "1.5px solid #7c3aed" : "1px solid #cfd8dc",
                background: s2RefKind === "swir" ? "#7c3aed" : "#fff",
                color: s2RefKind === "swir" ? "#fff" : "#37474f",
                fontWeight: 700,
                cursor: "pointer",
              }}
            >
              {s2RefKind === "swir" ? "✓ B11-B8-B4" : "B11-B8-B4"}
            </button>
            {onStartPeekRgb && (
              <button
                type="button"
                onPointerDown={(e) => {
                  e.preventDefault();
                  onStartPeekRgb();
                }}
                onPointerUp={onStopPeekRgb}
                onPointerCancel={onStopPeekRgb}
                title="Nhấn giữ chuột (hoặc giữ phím R) để soi nhanh Màu Thật RGB — thả tay tự quay lại B8-B4-B3"
                style={{
                  flex: 1,
                  fontSize: 10,
                  padding: "4px 6px",
                  borderRadius: 4,
                  border: isPeekingRgb ? "1.5px solid #d97706" : "1px solid #0284c7",
                  background: isPeekingRgb ? "#fef3c7" : "#f0f9ff",
                  color: isPeekingRgb ? "#92400e" : "#0369a1",
                  fontWeight: 700,
                  cursor: "pointer",
                  userSelect: "none",
                }}
              >
                {isPeekingRgb ? "Đang soi RGB..." : "👁 Giữ soi RGB (R)"}
              </button>
            )}
            <button
              type="button"
              onClick={() => onSelectS2Ref((rawS2RefKind ?? s2RefKind) === "none" ? "false" : "none")}
              title="Tạm ẩn lớp phủ S2 để nhìn bản đồ nền Esri/OSM"
              style={{
                fontSize: 10,
                padding: "4px 6px",
                borderRadius: 4,
                border: (rawS2RefKind ?? s2RefKind) === "none" ? "1px solid #dc2626" : "1px solid #cbd5e1",
                background: (rawS2RefKind ?? s2RefKind) === "none" ? "#fef2f2" : "#fff",
                color: (rawS2RefKind ?? s2RefKind) === "none" ? "#b91c1c" : "#475569",
                cursor: "pointer",
              }}
            >
              {(rawS2RefKind ?? s2RefKind) === "none" ? "Hiện S2" : "Ẩn S2"}
            </button>
          </div>

          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 6,
              marginBottom: 6,
              padding: "3px 6px",
              borderRadius: 4,
              background: "#f8fafc",
              border: "1px solid #e2e8f0",
              fontSize: 10,
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 3 }}>
              <span style={{ color: "#475569", fontWeight: 600 }}>Mùa S2:</span>
              {onChangeS2Season && (
                <>
                  <button
                    type="button"
                    onClick={() => onChangeS2Season("dry")}
                    style={{
                      padding: "1px 6px",
                      borderRadius: 3,
                      border: s2Season === "dry" ? "1px solid #d97706" : "1px solid #cbd5e1",
                      background: s2Season === "dry" ? "#fef3c7" : "#fff",
                      color: s2Season === "dry" ? "#92400e" : "#475569",
                      fontWeight: 700,
                      cursor: "pointer",
                    }}
                  >
                    Khô
                  </button>
                  <button
                    type="button"
                    onClick={() => onChangeS2Season("flood")}
                    style={{
                      padding: "1px 6px",
                      borderRadius: 3,
                      border: s2Season === "flood" ? "1px solid #0284c7" : "1px solid #cbd5e1",
                      background: s2Season === "flood" ? "#e0f2fe" : "#fff",
                      color: s2Season === "flood" ? "#0369a1" : "#475569",
                      fontWeight: 700,
                      cursor: "pointer",
                    }}
                  >
                    Lũ
                  </button>
                </>
              )}
            </div>
            {onChangeS2Opacity && (
              <label
                title="Độ đậm lớp Sentinel-2 (100% để không bị trộn màu nền Google/Esri bên dưới)"
                style={{ display: "flex", alignItems: "center", gap: 4, color: "#334155", fontWeight: 600 }}
              >
                <span>Đậm {Math.round(s2Opacity * 100)}%</span>
                <input
                  type="range"
                  min={50}
                  max={100}
                  step={5}
                  value={Math.round(s2Opacity * 100)}
                  onChange={(e) => onChangeS2Opacity(Number(e.target.value) / 100)}
                  style={{ width: 62, cursor: "pointer" }}
                />
              </label>
            )}
          </div>

          {(() => {
            const counts4 = { 1: 0, 2: 0, 3: 0, 4: 0 };
            const blocks4 = { 1: new Set(), 2: new Set(), 3: new Set(), 4: new Set() };
            for (const f of labelFeatures) {
              const cid = Number(f.properties?.class_id || 0);
              if (cid >= 1 && cid <= 4) {
                counts4[cid] += 1;
                const coords = f.geometry?.coordinates;
                const pt =
                  f.geometry?.type === "Polygon"
                    ? coords?.[0]?.[0]
                    : f.geometry?.type === "LineString"
                      ? coords?.[0]
                      : null;
                if (Array.isArray(pt) && pt.length >= 2) {
                  const bx = Math.floor((Number(pt[0]) - 105.0) * 111.0);
                  const by = Math.floor((Number(pt[1]) - 10.0) * 110.5);
                  blocks4[cid].add(`${bx}_${by}`);
                }
              }
            }
            return (
              <>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4, marginBottom: 5 }}>
                  {LABEL_CLASSES.map((cls) => {
                    const srvStat = blockStatsByClass?.[String(cls.id)];
                    const cnt = srvStat ? Number(srvStat.polygons) : counts4[cls.id] || 0;
                    const blk = srvStat ? Number(srvStat.blocks_1km) : blocks4[cls.id].size;
                    const active = Number(selectedLabelClass) === cls.id;
                    const doneTarget = cnt >= 8 && blk >= 6;
                    const swatch = getEffectiveLabelColor(cls.id, { s2RefKind, syncSatelliteColors });
                    return (
                      <button
                        key={cls.id}
                        type="button"
                        onClick={() => onSelectLabelClass(cls.id)}
                        title={`${cls.id}. ${cls.name} — ${cnt} vùng / ${blk} khối 1×1 km (Mục tiêu: ≥8 vùng, ≥6 khối)`}
                        style={{
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "space-between",
                          gap: 4,
                          padding: "5px 6px",
                          borderRadius: 5,
                          border: active ? `2px solid ${cls.color}` : "1px solid #cbd5e1",
                          background: active ? "#f0fdf4" : "#fff",
                          cursor: "pointer",
                          fontSize: 10.5,
                          fontWeight: active ? 700 : 500,
                          color: "#0f172a",
                          textAlign: "left",
                        }}
                      >
                        <span style={{ display: "flex", alignItems: "center", gap: 5, minWidth: 0 }}>
                          <span
                            style={{
                              width: 11,
                              height: 11,
                              borderRadius: 3,
                              background: swatch,
                              border: "1px solid rgba(0,0,0,0.25)",
                              flexShrink: 0,
                            }}
                          />
                          <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                            {cls.id}. {cls.name}
                          </span>
                        </span>
                        <span
                          style={{
                            fontSize: 9.5,
                            fontWeight: 700,
                            padding: "1px 4px",
                            borderRadius: 4,
                            background: doneTarget ? "#dcfce7" : "#f1f5f9",
                            color: doneTarget ? "#166534" : "#475569",
                            flexShrink: 0,
                          }}
                        >
                          {doneTarget ? `✓ ${cnt}v/${blk}k` : `${cnt}v/${blk}k`}
                        </span>
                      </button>
                    );
                  })}
                </div>
                <div style={{ display: "flex", gap: 4, marginBottom: 5 }}>
                  {onNextActiveSuggestion && (
                    <button
                      type="button"
                      disabled={isLoadingSuggestions}
                      onClick={onNextActiveSuggestion}
                      title={`Bay tới ô ${gridSizeM}×${gridSizeM}m có độ bất định (entropy) cao nhất chưa gán nhãn`}
                      style={{
                        flex: 1,
                        padding: "4px 6px",
                        fontSize: 10.5,
                        fontWeight: 700,
                        borderRadius: 4,
                        border: "1px solid #e11d48",
                        background: "#fff1f2",
                        color: "#be123c",
                        cursor: isLoadingSuggestions ? "wait" : "pointer",
                      }}
                    >
                      {isLoadingSuggestions ? "Đang tìm..." : "🎯 Điểm gợi ý"}
                    </button>
                  )}
                  {onFindClassHotspot && (
                    <button
                      type="button"
                      disabled={isLoadingSuggestions}
                      onClick={onFindClassHotspot}
                      title={`Bay thẳng tới vùng rõ nét nhất của Lớp ${selectedLabelClass} (đặc biệt hữu ích cho Lớp 4 Đất trống / Đê kênh)`}
                      style={{
                        flex: 1,
                        padding: "4px 6px",
                        fontSize: 10.5,
                        fontWeight: 700,
                        borderRadius: 4,
                        border: "1px solid #d97706",
                        background: "#fffbeb",
                        color: "#92400e",
                        cursor: isLoadingSuggestions ? "wait" : "pointer",
                      }}
                    >
                      {isLoadingSuggestions ? "..." : `🔍 Tìm Lớp ${selectedLabelClass}`}
                    </button>
                  )}
                  {onToggleSwipeCompare && (
                    <button
                      type="button"
                      onClick={onToggleSwipeCompare}
                      title="Bật thanh kéo rèm so sánh trực tiếp 2 lớp ảnh ngay khi vẽ nhãn"
                      style={{
                        padding: "4px 7px",
                        fontSize: 10.5,
                        fontWeight: 700,
                        borderRadius: 4,
                        border: swipeCompareEnabled ? "1px solid #d97706" : "1px solid #cbd5e1",
                        background: swipeCompareEnabled ? "#fef3c7" : "#fff",
                        color: swipeCompareEnabled ? "#92400e" : "#475569",
                        cursor: "pointer",
                      }}
                    >
                      {swipeCompareEnabled ? "⇄ Tắt rèm" : "⇄ Rèm"}
                    </button>
                  )}
                </div>
                {onStartDisagreementReview && (
                  <div style={{ marginBottom: 6 }}>
                    <button
                      type="button"
                      disabled={isLoadingDisagreement}
                      onClick={onStartDisagreementReview}
                      title="So sánh LightGBM/RF vs U-Net 2026, tự zoom tới từng mảng bất đồng cao (ưu tiên Tràm thưa – Cỏ) để bấm 1..4 duyệt 1-click"
                      style={{
                        width: "100%",
                        padding: "5px 8px",
                        fontSize: 11,
                        fontWeight: 700,
                        borderRadius: 5,
                        border: isReviewingDisagreement ? "1.5px solid #be123c" : "1px solid #7c3aed",
                        background: isReviewingDisagreement ? "#ffe4e6" : "#f5f3ff",
                        color: isReviewingDisagreement ? "#9f1239" : "#5b21b6",
                        cursor: isLoadingDisagreement ? "wait" : "pointer",
                      }}
                    >
                      {isLoadingDisagreement
                        ? "Đang lọc 30 mảng bất đồng..."
                        : isReviewingDisagreement
                          ? `⚡ Đang duyệt mảng ${disagreementIdx + 1}/${disagreementQueue.length} (bấm phím 1..4)`
                          : "⚡ Duyệt mảng AI phân vân (1-Click)"}
                    </button>
                    {isReviewingDisagreement && disagreementQueue[disagreementIdx] && (() => {
                      const curItem = disagreementQueue[disagreementIdx];
                      return (
                        <div
                          style={{
                            marginTop: 5,
                            padding: "6px 7px",
                            borderRadius: 5,
                            border: "1px solid #fda4af",
                            background: "#fff1f2",
                            fontSize: 10.5,
                          }}
                        >
                          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
                            <strong style={{ color: "#881337" }}>
                              Mảng #{disagreementIdx + 1}/{disagreementQueue.length} ({curItem.area_m2} m²)
                            </strong>
                            {curItem.is_melaleuca_grass_overlap && (
                              <span style={{ background: "#fef08a", color: "#854d0e", padding: "1px 5px", borderRadius: 3, fontWeight: 700, fontSize: 9.5 }}>
                                Tràm thưa – Cỏ
                              </span>
                            )}
                          </div>
                          <div style={{ color: "#4c0519", marginBottom: 5, fontSize: 10 }}>
                            GBDT: <b>{curItem.gbdt_class_name}</b> vs U-Net: <b>{curItem.unet_class_name}</b> • Entropy: {curItem.entropy}
                          </div>
                          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 3, marginBottom: 4 }}>
                            {LABEL_CLASSES.map((cls) => (
                              <button
                                key={cls.id}
                                type="button"
                                onClick={() => onConfirmDisagreementClass?.(cls.id)}
                                style={{
                                  padding: "4px 5px",
                                  fontSize: 10,
                                  fontWeight: 700,
                                  borderRadius: 4,
                                  border: `1px solid ${cls.color}`,
                                  background: "#fff",
                                  color: "#1e293b",
                                  cursor: "pointer",
                                  textAlign: "left",
                                }}
                              >
                                [{cls.id}] {cls.name}
                              </button>
                            ))}
                          </div>
                          <div style={{ display: "flex", gap: 4 }}>
                            <button
                              type="button"
                              onClick={onSkipDisagreement}
                              style={{
                                flex: 1,
                                padding: "3px 6px",
                                fontSize: 10,
                                borderRadius: 4,
                                border: "1px solid #cbd5e1",
                                background: "#fff",
                                cursor: "pointer",
                              }}
                            >
                              Bỏ qua →
                            </button>
                            <button
                              type="button"
                              onClick={onStopDisagreementReview}
                              style={{
                                padding: "3px 8px",
                                fontSize: 10,
                                borderRadius: 4,
                                border: "1px solid #fca5a5",
                                background: "#fee2e2",
                                color: "#991b1b",
                                cursor: "pointer",
                              }}
                            >
                              Thoát (Esc)
                            </button>
                          </div>
                        </div>
                      );
                    })()}
                  </div>
                )}
                {Number(selectedLabelClass) === 4 && (
                  <div
                    style={{
                      fontSize: 10,
                      color: "#92400e",
                      background: "#fffbeb",
                      border: "1px solid #fde68a",
                      borderRadius: 4,
                      padding: "4px 6px",
                      marginBottom: 5,
                      lineHeight: 1.35,
                    }}
                  >
                    <strong>Mẹo Lớp 4 (Đê kênh / Đất trống):</strong> Bấm <strong>🔍 Tìm Lớp 4</strong> để bay tới bãi đất trống rõ nhất, hoặc chọn <strong>Đường</strong> + <strong>Ẩn S2</strong> để tô dọc tuyến đê trắng trên nền Vệ tinh nét cao!
                  </div>
                )}
              </>
            );
          })()}

          {(() => {
            const curMeta = getLabelClassMeta(selectedLabelClass);
            const stops = getClassSatelliteStops(selectedLabelClass, s2RefKind === "rgb" ? "rgb" : "false");
            const activeFill = getEffectiveLabelColor(selectedLabelClass, { s2RefKind, syncSatelliteColors });
            return (
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6, marginBottom: 6, fontSize: 10, background: "#f8fafc", border: "1px solid #e2e8f0", borderRadius: 4, padding: "3px 6px" }}>
                <div style={{ display: "flex", alignItems: "center", gap: 5, minWidth: 0 }}>
                  <span
                    title={`Dải màu ${s2RefKind === "rgb" ? "S2 Thật 2025" : "S2 B8-B4-B3"} của lớp ${curMeta.id}`}
                    style={{
                      width: 34,
                      height: 11,
                      borderRadius: 3,
                      border: "1px solid rgba(0,0,0,0.25)",
                      background: `linear-gradient(90deg, ${stops.lo} 0%, ${stops.mid} 50%, ${stops.hi} 100%)`,
                      flexShrink: 0,
                    }}
                  />
                  <span style={{ color: "#64748b" }}>→</span>
                  <span
                    style={{
                      width: 11,
                      height: 11,
                      borderRadius: 2,
                      background: activeFill,
                      border: "1px solid rgba(0,0,0,0.25)",
                      flexShrink: 0,
                    }}
                  />
                  <span
                    title={`${curMeta.colorHint} — ${curMeta.drawAction}`}
                    style={{ color: "#334155", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
                  >
                    {curMeta.colorHint} • {curMeta.drawAction}
                  </span>
                </div>
                {onToggleSyncSatelliteColors && (
                  <button
                    type="button"
                    onClick={() => onToggleSyncSatelliteColors((v) => !v)}
                    title="Đồng nhất màu nhãn dán với sắc độ bản đồ vệ tinh đang bật"
                    style={{
                      padding: "1px 5px",
                      fontSize: 9.5,
                      borderRadius: 3,
                      border: syncSatelliteColors ? "1px solid #0f766e" : "1px solid #cbd5e1",
                      background: syncSatelliteColors ? "#ccfbf1" : "#fff",
                      color: syncSatelliteColors ? "#0f766e" : "#475569",
                      fontWeight: 700,
                      cursor: "pointer",
                      flexShrink: 0,
                    }}
                  >
                    {syncSatelliteColors ? "Theo màu S2" : "Màu chuẩn"}
                  </button>
                )}
              </div>
            );
          })()}

          {/* Mini QGIS Tools (Polygon + Linear Canal/Dyke + AI Spectral Assist) */}
          </div>
          <div data-tour="mini-qgis-tools">
          <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 3, marginBottom: 3 }}>
            {[
              { id: "rect", label: "Kéo ô", title: "Kéo thả hình chữ nhật >= 400 m²" },
              { id: "lasso", label: "Tự do", title: "Kéo thả tự do >= 400 m²" },
              { id: "poly", label: "Đỉnh", title: "Chấm đỉnh đa giác (Space để chốt)" },
              { id: "line", label: "Đường", title: "Click dọc tim kênh/rạch/đê — Backend tự buffer rộng 10–20m" },
            ].map((tool) => {
              const active = drawTarget === "label" && labelTool === tool.id;
              return (
                <button
                  key={tool.id}
                  type="button"
                  title={tool.title}
                  disabled={isLoading || drawTarget === "aoi"}
                  onClick={() => onStartLabelDrawing(tool.id)}
                  style={{
                    padding: "4px 2px",
                    fontSize: 10,
                    fontWeight: active ? 700 : 500,
                    borderRadius: 4,
                    border: active ? "1px solid #00695c" : "1px solid #cfd8dc",
                    background: active ? "#00695c" : "#fff",
                    color: active ? "#fff" : "#263238",
                    cursor: isLoading || drawTarget === "aoi" ? "not-allowed" : "pointer",
                  }}
                >
                  {tool.label}
                </button>
              );
            })}
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 3, marginBottom: 6 }}>
            {[
              { id: "wand", label: "Đũa thần", title: "Click 1 điểm tách vùng đồng nhất theo phổ" },
              { id: "probe", label: "Soi phổ ?", title: "Click vào vùng nhiều màu để AI đọc phổ B8-B4-B3 và gợi ý đúng lớp" },
              { id: "edit", label: "Sửa đỉnh", title: "Chọn và kéo thả chỉnh điểm neo" },
            ].map((tool) => {
              const active = drawTarget === "label" && labelTool === tool.id;
              const isProbe = tool.id === "probe";
              return (
                <button
                  key={tool.id}
                  type="button"
                  title={tool.title}
                  disabled={isLoading || drawTarget === "aoi"}
                  onClick={() => onStartLabelDrawing(tool.id)}
                  style={{
                    padding: "4px 2px",
                    fontSize: 10,
                    fontWeight: active || isProbe ? 700 : 500,
                    borderRadius: 4,
                    border: active
                      ? "1px solid #0284c7"
                      : isProbe
                        ? "1px solid #7dd3fc"
                        : "1px solid #cfd8dc",
                    background: active ? "#0284c7" : isProbe ? "#f0f9ff" : "#fff",
                    color: active ? "#fff" : isProbe ? "#0369a1" : "#263238",
                    cursor: isLoading || drawTarget === "aoi" ? "not-allowed" : "pointer",
                  }}
                >
                  {tool.label}
                </button>
              );
            })}
          </div>

          {/* Auto-snap & continuous draw + Undo controls */}
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, marginBottom: 6, fontSize: 11 }}>
            <label style={{ display: "flex", alignItems: "center", gap: 4, cursor: "pointer", color: "#004d40" }}>
              <input
                type="checkbox"
                checked={autoSnapLabels}
                onChange={(e) => onToggleAutoSnapLabels(e.target.checked)}
              />
              <span>Tự canh lưới 10m & ≥300m²</span>
            </label>
            <div style={{ display: "flex", gap: 4 }}>
              <button
                type="button"
                disabled={undoDepth === 0 && draftCount === 0}
                onClick={onUndoLabelAction}
                title="Hoàn tác (Z / Ctrl+Z)"
                style={{
                  padding: "2px 6px",
                  fontSize: 10,
                  borderRadius: 4,
                  border: "1px solid #ccc",
                  background: "#fff",
                  cursor: undoDepth === 0 && draftCount === 0 ? "not-allowed" : "pointer",
                }}
              >
                ↺ Undo ({undoDepth})
              </button>
              {drawTarget === "label" && (
                <button
                  type="button"
                  onClick={onCancelDrawing}
                  title="Tạm dừng vẽ để di chuyển tự do (Esc)"
                  style={{
                    padding: "2px 6px",
                    fontSize: 10,
                    borderRadius: 4,
                    border: "1px solid #ef9a9a",
                    background: "#ffebee",
                    color: "#c62828",
                    cursor: "pointer",
                  }}
                >
                  Dừng
                </button>
              )}
            </div>
          </div>

          {labelTool === "wand" && drawTarget === "label" && (
            <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 10, marginBottom: 6, color: "#004d40" }}>
              <span>Độ nhạy Đũa thần ({wandTolerance}):</span>
              <input
                type="range"
                min="8"
                max="32"
                step="2"
                value={wandTolerance}
                onChange={(e) => onWandToleranceChange(Number(e.target.value))}
                style={{ flex: 1 }}
              />
            </label>
          )}

          {labelTool === "cluster" && drawTarget === "label" && (
            <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 10, marginBottom: 6, color: "#4a148c" }}>
              <span>Số cụm màu K-Means (k={clusterK}):</span>
              <input
                type="range"
                min="2"
                max="8"
                step="1"
                value={clusterK}
                onChange={(e) => onClusterKChange?.(Number(e.target.value))}
                style={{ flex: 1 }}
              />
            </label>
          )}

          {drawTarget === "label" && labelTool === "line" && onChangeLineBufferM && (
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6, marginBottom: 6, fontSize: 10.5, background: "#f0fdfa", border: "1px solid #99f6e4", borderRadius: 4, padding: "4px 6px" }}>
              <span style={{ color: "#115e59", fontWeight: 600 }}>Bề rộng kênh/đê:</span>
              <div style={{ display: "flex", gap: 4 }}>
                {[
                  { r: 5, label: "10m (r=5m)" },
                  { r: 10, label: "20m (buffer 10m)" },
                ].map((opt) => (
                  <button
                    key={opt.r}
                    type="button"
                    onClick={() => onChangeLineBufferM(opt.r)}
                    style={{
                      padding: "2px 6px",
                      fontSize: 10,
                      borderRadius: 4,
                      border: lineBufferM === opt.r ? "1px solid #0f766e" : "1px solid #cbd5e1",
                      background: lineBufferM === opt.r ? "#0f766e" : "#fff",
                      color: lineBufferM === opt.r ? "#fff" : "#334155",
                      fontWeight: 600,
                      cursor: "pointer",
                    }}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
          )}

          {drawTarget === "label" && ((labelTool === "poly" && draftCount > 0) || (labelTool === "line" && draftCount > 0)) && (
            <div style={{ display: "flex", gap: 4, marginBottom: 6 }}>
              <button
                type="button"
                onClick={onFinishDrawing}
                disabled={labelTool === "line" ? draftCount < 2 : draftCount < 3}
                style={{
                  flex: 1,
                  padding: "4px 8px",
                  fontSize: 11,
                  borderRadius: 4,
                  border: "none",
                  background: (labelTool === "line" ? draftCount >= 2 : draftCount >= 3) ? "#00695c" : "#bdbdbd",
                  color: "#fff",
                  cursor: (labelTool === "line" ? draftCount >= 2 : draftCount >= 3) ? "pointer" : "not-allowed",
                }}
              >
                {labelTool === "line"
                  ? `Chốt đường (${draftCount} điểm • Space)`
                  : `Chốt đa giác (${draftCount} đỉnh • Space)`}
              </button>
              <button
                type="button"
                onClick={onUndoDraftPoint}
                style={{
                  padding: "4px 8px",
                  fontSize: 11,
                  borderRadius: 4,
                  border: "1px solid #ccc",
                  background: "#fff",
                  cursor: "pointer",
                }}
              >
                Lùi đỉnh
              </button>
            </div>
          )}

          {/* Import GeoJSON + Optional AI Helpers (collapsed to keep 40-polygon manual workflow clean) */}
          <div style={{ display: "flex", gap: 4, alignItems: "center", marginBottom: 6 }}>
            <button
              type="button"
              disabled={isLoading}
              onClick={() => labelImportRef.current?.click()}
              style={{
                padding: "4px 8px",
                fontSize: 10.5,
                borderRadius: 4,
                border: "1px solid #cbd5e1",
                background: "#fff",
                cursor: isLoading ? "not-allowed" : "pointer",
              }}
            >
              Nạp GeoJSON
            </button>
            <input
              ref={labelImportRef}
              type="file"
              accept=".geojson,.json"
              style={{ display: "none" }}
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) onImportLabelsFile(file);
                e.target.value = "";
              }}
            />
            <details style={{ flex: 1, fontSize: 10 }}>
              <summary style={{ cursor: "pointer", color: "#475569", userSelect: "none" }}>
                Công cụ phụ trợ AI (tùy chọn)
              </summary>
              <div style={{ display: "flex", gap: 4, flexWrap: "wrap", marginTop: 4 }}>
                <button
                  type="button"
                  disabled={isPrelabeling || isLoading || isClustering}
                  onClick={onAiPrelabelViewport}
                  style={{
                    flex: 1,
                    padding: "4px 6px",
                    fontSize: 10,
                    fontWeight: 600,
                    borderRadius: 4,
                    border: "1px solid #1565c0",
                    background: "#e3f2fd",
                    color: "#0d47a1",
                    cursor: isPrelabeling || isLoading || isClustering ? "not-allowed" : "pointer",
                  }}
                >
                  {isPrelabeling ? "AI đang khoanh..." : "AI Gán nhãn tự động"}
                </button>
                <button
                  type="button"
                  disabled={isClustering || isLoading || drawTarget === "aoi"}
                  onClick={() => onStartLabelDrawing("cluster")}
                  title="Kéo thả khung chữ nhật để K-Means tự bóc tách mảng màu trên B8-B4-B3"
                  style={{
                    flex: 1,
                    padding: "4px 6px",
                    fontSize: 10,
                    fontWeight: 700,
                    borderRadius: 4,
                    border: "1px solid #6a1b9a",
                    background: drawTarget === "label" && labelTool === "cluster" ? "#6a1b9a" : "#f3e5f5",
                    color: drawTarget === "label" && labelTool === "cluster" ? "#fff" : "#4a148c",
                    cursor: isClustering || isLoading || drawTarget === "aoi" ? "not-allowed" : "pointer",
                  }}
                >
                  {isClustering ? "Đang bóc màu..." : "Bóc màu K-Means"}
                </button>
              </div>
              <div style={{ marginTop: 4 }}>
                <VerifyKitDrawer onFocusCoord={onFocusCoord} />
              </div>
            </details>
          </div>

          <div
            style={{
              fontSize: 10,
              color: drawTarget === "label" ? "#004d40" : "#8d6e00",
              background: drawTarget === "label" ? "#e0f2f1" : "#fff8e1",
              border: drawTarget === "label" ? "none" : "1px solid #ffe082",
              padding: "4px 6px",
              borderRadius: 4,
              marginBottom: 5,
              lineHeight: 1.35,
            }}
          >
            {drawTarget === "label" ? (
              <>
                <strong>Đang bật công cụ:</strong>{" "}
                {labelTool === "rect" && "Nhấn giữ & kéo thả mảng lõi ≥400m². "}
                {labelTool === "lasso" && "Nhấn giữ lia tự do mảng lõi ≥400m². "}
                {labelTool === "poly" && "Click thả đỉnh, Space/Double-click chốt. "}
                {labelTool === "line" && `Click dọc giữa lòng kênh/đê (Space/Double-click chốt → buffer rộng ${lineBufferM * 2}m). `}
                {labelTool === "wand" && (isWandLoading ? "Đang chạy Đũa thần..." : "Click 1 điểm vào hồ/mảng đồng nhất. ")}
                {labelTool === "probe" && "Click vào vùng nhiều màu chưa rõ để AI đọc phổ B8-B4-B3 gợi ý lớp. "}
                {labelTool === "cluster" && (isClustering ? "Đang chạy K-Means..." : `Kéo thả khung chữ nhật bao vùng để bóc ${clusterK} mảng màu. `)}
                {labelTool === "edit" && "Click hình trên bản đồ, kéo điểm neo/trung điểm hoặc Delete. "}
                Giữ R soi Màu Thật RGB • Phím 1–4 • W Đũa thần • P Vẽ đa giác • Enter Lưu • Ctrl+Z hoàn tác.
              </>
            ) : (
              "Đang tạm dừng vẽ (xem/kéo bản đồ). Bấm 1 công cụ ở trên (Kéo ô / Tự do / K-Means / Đũa thần) để vẽ lại."
            )}
          </div>
          </div>

          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 10.5, marginBottom: 5, gap: 6, flexWrap: "wrap" }}>
            <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
              <label style={{ display: "flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={showWebLabels}
                  onChange={(e) => onToggleShowWebLabels(e.target.checked)}
                />
                <span>Hiện nhãn (H)</span>
              </label>
              {onToggleShowAnalysisInLabeling && (
                <label style={{ display: "flex", alignItems: "center", gap: 4, cursor: "pointer", color: "#546e7a" }}>
                  <input
                    type="checkbox"
                    checked={showAnalysisInLabeling}
                    onChange={(e) => onToggleShowAnalysisInLabeling(e.target.checked)}
                  />
                  <span>Hiện lưới AI cũ</span>
                </label>
              )}
              {onToggleAutoInspect && (
                <label
                  title="Tự động kiểm tra phổ B8-B4-B3 và gợi ý lớp ngay sau khi vẽ xong"
                  style={{ display: "flex", alignItems: "center", gap: 4, cursor: "pointer", color: "#0369a1", fontWeight: 600 }}
                >
                  <input
                    type="checkbox"
                    checked={autoInspectEnabled}
                    onChange={(e) => onToggleAutoInspect(e.target.checked)}
                  />
                  <span>AI Soi phổ</span>
                </label>
              )}
            </div>
            <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
              {onClearAutoSeedLabels &&
                labelFeatures.some(
                  (f) => f.properties?.source === "ai_prelabel" || f.properties?.source === "kmeans_cluster"
                ) && (
                  <button
                    type="button"
                    onClick={onClearAutoSeedLabels}
                    style={{ border: "1px solid #ffcc80", background: "#fff8e1", color: "#e65100", fontSize: 10, borderRadius: 4, padding: "1px 5px", cursor: "pointer" }}
                  >
                    Xóa mồi AI
                  </button>
                )}
              {labelFeatures.length > 0 && (
                <button
                  type="button"
                  onClick={onClearLabels}
                  style={{ border: "none", background: "transparent", color: "#c62828", fontSize: 10.5, cursor: "pointer" }}
                >
                  Xóa hết
                </button>
              )}
            </div>
          </div>

          {labelFeedback && (
            <div
              style={{
                marginBottom: 5,
                fontSize: 10.5,
                padding: "5px 6px",
                borderRadius: 4,
                background:
                  labelFeedback.tone === "error"
                    ? "#ffebee"
                    : labelFeedback.tone === "running"
                      ? "#fff8e1"
                      : "#e8f5e9",
                color:
                  labelFeedback.tone === "error"
                    ? "#b71c1c"
                    : labelFeedback.tone === "running"
                      ? "#8d6e00"
                      : "#1b5e20",
              }}
            >
              <div>{labelFeedback.text}</div>
              {labelFeedback.warnings?.length > 0 && (
                <ul style={{ margin: "3px 0", paddingLeft: 14 }}>
                  {labelFeedback.warnings.map((w, i) => (
                    <li key={i} style={{ color: "#bf360c", marginBottom: 2 }}>{w}</li>
                  ))}
                </ul>
              )}
              {labelFeedback.previewUrl && (
                <a href={labelFeedback.previewUrl} target="_blank" rel="noreferrer" style={{ fontWeight: 600 }}>
                  Xem ảnh kiểm chứng mask_2025
                </a>
              )}
            </div>
          )}

          {onToggleActiveOverlay && (
            <details style={{ marginBottom: 6, padding: "5px 6px", borderRadius: 5, background: "#f8fafc", border: "1px solid #cbd5e1" }}>
              <summary style={{ fontSize: 10.5, fontWeight: 700, color: "#0f172a", cursor: "pointer", userSelect: "none" }}>
                🔍 Soi bản đồ AI 10m & vùng bối rối (nâng cao)
              </summary>
              <div style={{ display: "flex", gap: 5, alignItems: "center", flexWrap: "wrap", marginTop: 5 }}>
                <button
                  type="button"
                  disabled={isOverlayLoading}
                  onClick={() => onToggleActiveOverlay("pred")}
                  style={{
                    flex: 1,
                    padding: "3px 6px",
                    fontSize: 10.5,
                    fontWeight: 600,
                    borderRadius: 4,
                    border: activeOverlayKind === "pred" ? "1.5px solid #0f766e" : "1px solid #94a3b8",
                    background: activeOverlayKind === "pred" ? "#0f766e" : "#fff",
                    color: activeOverlayKind === "pred" ? "#fff" : "#0f172a",
                    cursor: isOverlayLoading ? "wait" : "pointer",
                  }}
                >
                  {isOverlayLoading && activeOverlayKind !== "uncertainty" ? "Đang soi..." : "Soi AI 10m"}
                </button>
                <button
                  type="button"
                  disabled={isOverlayLoading}
                  onClick={() => onToggleActiveOverlay("uncertainty")}
                  title="Tô cam/đỏ các vùng ranh giới AI đang bối rối nhất để ưu tiên gán nhãn"
                  style={{
                    flex: 1,
                    padding: "3px 6px",
                    fontSize: 10.5,
                    fontWeight: 600,
                    borderRadius: 4,
                    border: activeOverlayKind === "uncertainty" ? "1.5px solid #b45309" : "1px solid #f59e0b",
                    background: activeOverlayKind === "uncertainty" ? "#b45309" : "#fffbeb",
                    color: activeOverlayKind === "uncertainty" ? "#fff" : "#92400e",
                    cursor: isOverlayLoading ? "wait" : "pointer",
                  }}
                >
                  {isOverlayLoading ? "Đang quét..." : "Vùng bối rối"}
                </button>
              </div>
              {activeOverlayKind !== "none" && activeOverlay && (
                <div style={{ marginTop: 4, fontSize: 10, color: "#334155" }}>
                  <div>
                    Model: <strong>{activeOverlay.model}</strong> • Tin cậy TB:{" "}
                    <strong>{activeOverlay.mean_confidence_pct}%</strong> • Bối rối:{" "}
                    <strong>{activeOverlay.low_conf_share_pct}%</strong>
                  </div>
                  {activeOverlay.hotspots?.length > 0 && (
                    <div style={{ display: "flex", gap: 4, flexWrap: "wrap", marginTop: 4 }}>
                      {activeOverlay.hotspots.map((h, idx) => (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => onFocusCoord?.(h.lng, h.lat, 16)}
                          title={`Độ bối rối ${h.uncertainty_pct}% — Lớp ${h.top1_id} vs ${h.top2_id}`}
                          style={{
                            border: "1px solid #fb923c",
                            background: "#fff7ed",
                            color: "#9a3412",
                            borderRadius: 4,
                            padding: "1px 5px",
                            fontSize: 10,
                            fontWeight: 700,
                            cursor: "pointer",
                          }}
                        >
                          Điểm #{idx + 1} ({h.uncertainty_pct}%)
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </details>
          )}

          {crossClassOverlaps?.count > 0 && (
            <div
              style={{
                marginBottom: 5,
                padding: "5px 6px",
                borderRadius: 4,
                background: "#fef2f2",
                border: "1px solid #fca5a5",
                color: "#991b1b",
                fontSize: 10.5,
                fontWeight: 600,
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: 6,
              }}
            >
              <span>⚠ {crossClassOverlaps.count} cặp đa giác chồng lấn khác lớp (viền đỏ nét đứt).</span>
              {onSanitizeLabels && (
                <button
                  type="button"
                  disabled={isSanitizingLabels}
                  onClick={onSanitizeLabels}
                  style={{
                    padding: "2px 6px",
                    fontSize: 10,
                    fontWeight: 700,
                    borderRadius: 4,
                    border: "1px solid #b91c1c",
                    background: "#dc2626",
                    color: "#fff",
                    cursor: isSanitizingLabels ? "wait" : "pointer",
                    whiteSpace: "nowrap",
                  }}
                >
                  {isSanitizingLabels ? "Đang cắt..." : "✨ Tự cắt chồng lấn"}
                </button>
              )}
            </div>
          )}

          {labelFeatures.length > 0 && (() => {
            const isAiSeedFeat = (f) =>
              f.properties?.source === "ai_prelabel" || f.properties?.source === "kmeans_cluster";
            const issueCount = labelFeatures.filter((f) => {
              const d = polygonDiagnostics?.get(f.id);
              return d?.hasError || d?.hasWarn;
            }).length;
            const aiCount = labelFeatures.filter(isAiSeedFeat).length;
            const manualCount = labelFeatures.length - aiCount;
            const perClassCounts = {};
            labelFeatures.forEach((f) => {
              const c = String(Number(f.properties?.class_id || 1));
              perClassCounts[c] = (perClassCounts[c] || 0) + 1;
            });
            const effectiveMode =
              labelFilterMode === "issues" && issueCount === 0
                ? "all"
                : labelFilterMode === "ai" && aiCount === 0
                  ? "all"
                  : labelFilterMode;
            const visibleList = labelFeatures.filter((f) => {
              if (labelClassFilter !== "all" && String(Number(f.properties?.class_id || 1)) !== labelClassFilter) {
                return false;
              }
              if (effectiveMode === "issues") {
                const d = polygonDiagnostics?.get(f.id);
                return Boolean(d?.hasError || d?.hasWarn);
              }
              if (effectiveMode === "ai") return isAiSeedFeat(f);
              if (effectiveMode === "manual") return !isAiSeedFeat(f);
              return true;
            });
            const isFiltered = visibleList.length < labelFeatures.length;
            const filteredAreaM2 = visibleList.reduce((acc, f) => acc + computeFeatureAreaM2(f), 0);
            return (
              <>
                <div style={{ display: "flex", gap: 4, marginBottom: 4, fontSize: 10, flexWrap: "wrap", alignItems: "center" }}>
                  <button
                    type="button"
                    onClick={() => setLabelFilterMode("all")}
                    style={{
                      padding: "2px 6px",
                      borderRadius: 4,
                      border: effectiveMode === "all" ? "1px solid #00695c" : "1px solid #cbd5e1",
                      background: effectiveMode === "all" ? "#e0f2f1" : "#fff",
                      color: "#0f172a",
                      fontWeight: 600,
                      cursor: "pointer",
                    }}
                  >
                    Tất cả ({labelFeatures.length})
                  </button>
                  {issueCount > 0 && (
                    <button
                      type="button"
                      onClick={() => setLabelFilterMode("issues")}
                      style={{
                        padding: "2px 6px",
                        borderRadius: 4,
                        border: effectiveMode === "issues" ? "1px solid #dc2626" : "1px solid #fca5a5",
                        background: effectiveMode === "issues" ? "#fee2e2" : "#fff5f5",
                        color: "#991b1b",
                        fontWeight: 700,
                        cursor: "pointer",
                      }}
                    >
                      ⚠ Cần sửa ({issueCount})
                    </button>
                  )}
                  {aiCount > 0 && (
                    <button
                      type="button"
                      onClick={() => setLabelFilterMode(effectiveMode === "ai" ? "all" : "ai")}
                      style={{
                        padding: "2px 5px",
                        borderRadius: 4,
                        border: effectiveMode === "ai" ? "1px solid #0284c7" : "1px solid #cbd5e1",
                        background: effectiveMode === "ai" ? "#e0f2fe" : "#fff",
                        color: "#0369a1",
                        fontWeight: 600,
                        cursor: "pointer",
                      }}
                    >
                      Mồi AI ({aiCount})
                    </button>
                  )}
                  {manualCount > 0 && aiCount > 0 && (
                    <button
                      type="button"
                      onClick={() => setLabelFilterMode(effectiveMode === "manual" ? "all" : "manual")}
                      style={{
                        padding: "2px 5px",
                        borderRadius: 4,
                        border: effectiveMode === "manual" ? "1px solid #166534" : "1px solid #cbd5e1",
                        background: effectiveMode === "manual" ? "#dcfce7" : "#fff",
                        color: "#166534",
                        fontWeight: 600,
                        cursor: "pointer",
                      }}
                    >
                      Vẽ tay ({manualCount})
                    </button>
                  )}
                  <select
                    title="Lọc danh sách nhãn theo lớp phủ (1..4)"
                    value={labelClassFilter}
                    onChange={(e) => setLabelClassFilter(e.target.value)}
                    style={{
                      marginLeft: "auto",
                      fontSize: 10,
                      padding: "2px 4px",
                      borderRadius: 4,
                      border: "1px solid #cbd5e1",
                      background: "#fff",
                      color: "#334155",
                    }}
                  >
                    <option value="all">Mọi lớp</option>
                    {LABEL_CLASSES.map((c) => {
                      const cnt = perClassCounts[String(c.id)] || 0;
                      if (cnt === 0 && labelClassFilter !== String(c.id)) return null;
                      return (
                        <option key={c.id} value={String(c.id)}>
                          {c.id}: {c.name.split(" / ")[0]} ({cnt})
                        </option>
                      );
                    })}
                  </select>
                </div>
                {isFiltered && (
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 10, color: "#475569", marginBottom: 4 }}>
                    <span>
                      Đang lọc: <strong>{visibleList.length}</strong> hình ({formatAreaLabel(filteredAreaM2)})
                    </span>
                    {onDeleteLabelBatch && visibleList.length > 0 && (
                      <button
                        type="button"
                        onClick={() => onDeleteLabelBatch(visibleList.map((f) => f.id))}
                        style={{
                          padding: "1px 5px",
                          fontSize: 9.5,
                          borderRadius: 3,
                          border: "1px solid #fca5a5",
                          background: "#fff5f5",
                          color: "#b91c1c",
                          fontWeight: 600,
                          cursor: "pointer",
                        }}
                      >
                        Xóa {visibleList.length} hình đang lọc
                      </button>
                    )}
                  </div>
                )}
                <div style={{ display: "flex", flexDirection: "column", gap: 3, maxHeight: 124, overflowY: "auto", marginBottom: 6 }}>
                  {visibleList.map((feat, idx) => {
                    const cid = Number(feat.properties?.class_id || 1);
                    const isLineFeat = feat.geometry?.type === "LineString";
                    const areaM2 = computeFeatureAreaM2(feat);
                    const isSel = selectedLabelId === feat.id;
                    const diag = polygonDiagnostics?.get(feat.id);
                    const isSeed =
                      feat.properties?.source === "ai_prelabel" || feat.properties?.source === "kmeans_cluster";
                    return (
                      <div
                        key={feat.id || idx}
                        title={diag?.issues?.length ? diag.issues.join(" • ") : undefined}
                        onClick={() => {
                          onSelectLabelFeature(feat.id);
                          onFocusLabelFeature?.(feat);
                          if (drawTarget !== "label" || labelTool !== "edit") {
                            onStartLabelDrawing("edit");
                          }
                        }}
                        style={{
                          display: "flex",
                          alignItems: "center",
                          gap: 4,
                          fontSize: 11,
                          padding: "2px 4px",
                          borderRadius: 4,
                          background: isSel ? "#e0f2f1" : diag?.hasError ? "#fef2f2" : "transparent",
                          border: isSel
                            ? "1px solid #80cbc4"
                            : diag?.hasError
                              ? "1px solid #fca5a5"
                              : "1px solid transparent",
                          cursor: "pointer",
                        }}
                      >
                        <span
                          style={{
                            width: 9,
                            height: 9,
                            borderRadius: 2,
                            background: getEffectiveLabelColor(cid, { s2RefKind, syncSatelliteColors }),
                            border: "1px solid rgba(0,0,0,0.2)",
                            flexShrink: 0,
                          }}
                        />
                        <span style={{ color: "#666", minWidth: 20 }}>#{labelFeatures.indexOf(feat) + 1}</span>
                        {(diag?.hasError || diag?.hasWarn) && (
                          <span
                            title={diag.issues.join(" • ")}
                            style={{ fontSize: 10, color: diag.hasError ? "#dc2626" : "#d97706", fontWeight: 700 }}
                          >
                            ⚠
                          </span>
                        )}
                        {isLineFeat && (
                          <span style={{ fontSize: 9, background: "#ccfbf1", color: "#0f766e", padding: "0 3px", borderRadius: 3, fontWeight: 700 }}>
                            Đường
                          </span>
                        )}
                        {isSeed && (
                          <span style={{ fontSize: 9, background: "#e0f2fe", color: "#0369a1", padding: "0 3px", borderRadius: 3, fontWeight: 700 }}>
                            AI
                          </span>
                        )}
                        <select
                          value={cid}
                          onClick={(e) => e.stopPropagation()}
                          onChange={(e) => onChangeLabelFeatureClass(feat.id, Number(e.target.value))}
                          style={{ flex: 1, minWidth: 0, fontSize: 10.5, padding: "2px 3px", borderRadius: 4, border: "1px solid #ddd" }}
                        >
                          {LABEL_CLASSES.map((c) => (
                            <option key={c.id} value={c.id}>
                              {c.id}: {c.name}
                            </option>
                          ))}
                        </select>
                        <span
                          title={!isLineFeat && areaM2 < 400 ? "Nhỏ hơn 400 m² — dễ dính Điểm ảnh lai" : undefined}
                          style={{ fontSize: 10, color: !isLineFeat && areaM2 < 400 ? "#d97706" : "#555", minWidth: 46, textAlign: "right" }}
                        >
                          {formatAreaLabel(areaM2)}
                        </span>
                        {onShrinkLabelCore && !isLineFeat && areaM2 >= 800 && (
                          <button
                            type="button"
                            title="Thu lõi -10m loại pixel rìa"
                            onClick={(e) => {
                              e.stopPropagation();
                              onShrinkLabelCore(feat.id);
                            }}
                            style={{
                              border: "1px solid #bae6fd",
                              background: "#f0f9ff",
                              color: "#0369a1",
                              borderRadius: 4,
                              padding: "1px 4px",
                              fontSize: 10,
                              cursor: "pointer",
                            }}
                          >
                            ⊙
                          </button>
                        )}
                        {onCloneLabelFeature && (
                          <button
                            type="button"
                            title="Nhân bản sang cạnh bên"
                            onClick={(e) => {
                              e.stopPropagation();
                              onCloneLabelFeature(feat.id);
                            }}
                            style={{
                              border: "1px solid #bfdbfe",
                              background: "#eff6ff",
                              color: "#1d4ed8",
                              borderRadius: 4,
                              padding: "1px 5px",
                              fontSize: 11,
                              cursor: "pointer",
                            }}
                          >
                            ⧉
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onDeleteLabelFeature(feat.id);
                          }}
                          style={{
                            border: "1px solid #ffcdd2",
                            background: "#fff",
                            color: "#c62828",
                            borderRadius: 4,
                            padding: "1px 5px",
                            fontSize: 11,
                            cursor: "pointer",
                          }}
                        >
                          ×
                        </button>
                      </div>
                    );
                  })}
                </div>
              </>
            );
          })()}

          <div data-tour="mini-qgis-train">
          <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
            {onSanitizeLabels && (
              <button
                type="button"
                disabled={isSanitizingLabels || isSavingLabels || labelFeatures.length === 0}
                onClick={onSanitizeLabels}
                title="Tự động sửa hình tự cắt, cắt chồng lấn khác lớp, lọc trùng lặp, bỏ vùng ngoài biên & rác < 400m² (hoàn tác được bằng Z)"
                style={{
                  padding: "6px 7px",
                  fontSize: 10.5,
                  fontWeight: 700,
                  borderRadius: 4,
                  border: "1px solid #0284c7",
                  background: isSanitizingLabels || labelFeatures.length === 0 ? "#e2e8f0" : "#f0f9ff",
                  color: labelFeatures.length === 0 ? "#94a3b8" : "#0369a1",
                  cursor: isSanitizingLabels || isSavingLabels || labelFeatures.length === 0 ? "not-allowed" : "pointer",
                }}
              >
                {isSanitizingLabels ? "Đang lọc..." : "✨ Chuẩn hóa & Lọc sạch"}
              </button>
            )}
            <button
              type="button"
              disabled={isSavingLabels || isSanitizingLabels || labelFeatures.length === 0}
              onClick={onSaveLabelsToBackend}
              style={{
                flex: 1,
                minWidth: 118,
                padding: "6px 8px",
                fontSize: 11,
                fontWeight: 600,
                borderRadius: 4,
                border: maskDirty && labelFeatures.length > 0 ? "1.5px solid #f59e0b" : "none",
                background: isSavingLabels || labelFeatures.length === 0 ? "#bdbdbd" : maskDirty ? "#047857" : "#00695c",
                color: "#fff",
                cursor: isSavingLabels || isSanitizingLabels || labelFeatures.length === 0 ? "not-allowed" : "pointer",
              }}
            >
              {isSavingLabels
                ? "Đang ép Mask..."
                : maskDirty && labelFeatures.length > 0
                  ? "Lưu & Ép Mask AI *"
                  : "Lưu & Ép Mask AI"}
            </button>
            <button
              type="button"
              disabled={labelFeatures.length === 0}
              onClick={onExportLabelsGeojson}
              style={{
                padding: "6px 8px",
                fontSize: 11,
                borderRadius: 4,
                border: "1px solid #00695c",
                background: "#fff",
                color: "#00695c",
                cursor: labelFeatures.length === 0 ? "not-allowed" : "pointer",
              }}
            >
              Xuất GeoJSON
            </button>
          </div>

          {(trainStats || trainStatsLoading) && (
            <div
              style={{
                marginTop: 6,
                padding: "6px 7px",
                borderRadius: 5,
                border: `1px solid ${trainStats?.imbalanced ? "#fcd34d" : "#cbd5e1"}`,
                background: trainStats?.imbalanced ? "#fffbeb" : "#f8fafc",
                fontSize: 10.5,
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
                <strong style={{ color: trainStats?.imbalanced ? "#b45309" : "#0f172a" }}>
                  Thống kê Pixel trước Train ({trainStats?.patches ?? 0} patch)
                </strong>
                {onRefreshTrainStats && (
                  <button
                    type="button"
                    disabled={trainStatsLoading}
                    title="Làm mới thống kê pixel lớp mẫu"
                    onClick={onRefreshTrainStats}
                    style={{
                      border: "1px solid #cbd5e1",
                      background: "#fff",
                      borderRadius: 4,
                      padding: "1px 5px",
                      fontSize: 10,
                      cursor: "pointer",
                    }}
                  >
                    {trainStatsLoading ? "..." : "↻"}
                  </button>
                )}
              </div>
              {trainStats && (
                <>
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "2px 8px" }}>
                    {LABEL_CLASSES.map((c) => {
                      const px = Number(trainStats.class_pixels_by_id?.[String(c.id)] || 0);
                      const isRare = (trainStats.rare_classes || []).includes(c.id) || px < 400;
                      const share = trainStats.class_shares?.[String(c.id)] ?? 0;
                      return (
                        <div
                          key={c.id}
                          onClick={() => onSelectLabelClass?.(c.id)}
                          title={`Bấm để chọn nhanh lớp ${c.id}: ${c.name} để vẽ bổ sung mẫu`}
                          style={{
                            display: "flex",
                            justifyContent: "space-between",
                            alignItems: "center",
                            gap: 4,
                            padding: "1px 3px",
                            borderRadius: 3,
                            background: selectedLabelClass === c.id ? "#e0f2fe" : "transparent",
                            color: isRare ? "#b45309" : "#334155",
                            fontWeight: isRare ? 600 : 400,
                            cursor: "pointer",
                          }}
                        >
                          <span style={{ display: "flex", alignItems: "center", gap: 4, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                            <span
                              style={{
                                width: 7,
                                height: 7,
                                borderRadius: 2,
                                background: getEffectiveLabelColor(c.id, { s2RefKind, syncSatelliteColors }),
                                flexShrink: 0,
                              }}
                            />
                            {c.id}: {c.name.split(" / ")[0]}
                          </span>
                          <span style={{ fontVariantNumeric: "tabular-nums" }}>
                            {px.toLocaleString()} ({share}%)
                          </span>
                        </div>
                      );
                    })}
                  </div>
                  {trainStats.warnings?.length > 0 && (
                    <div style={{ marginTop: 4, color: "#92400e", fontSize: 10, lineHeight: 1.35 }}>
                      {trainStats.warnings[0]} — Bấm trực tiếp vào lớp chữ vàng ở trên để chọn & vẽ bổ sung (AI cũng tự bật Oversampling).
                    </div>
                  )}
                </>
              )}
            </div>
          )}

          <div style={{ display: "flex", gap: 4, marginTop: 6, flexWrap: "wrap", alignItems: "center" }}>
            {!isRetraining && onChangeTrainEncoder && (
              <select
                title="Kiến trúc Backbone U-Net — Người mới nên chọn ResNet34 (ổn định trên GTX 1650)"
                value={trainEncoder}
                onChange={(e) => onChangeTrainEncoder(e.target.value)}
                style={{
                  fontSize: 10.5,
                  padding: "4px 4px",
                  borderRadius: 4,
                  border: "1px solid #90caf9",
                  background: "#f8fafc",
                  color: "#0d47a1",
                  fontWeight: 600,
                }}
              >
                <option value="resnet34">ResNet34 (Khuyên dùng)</option>
                <option value="efficientnet-b0">EfficientNet-B0 (Nhẹ)</option>
              </select>
            )}
            {!isRetraining && onChangeTrainEpochs && (
              <select
                title="Số epoch huấn luyện lại U-Net"
                value={trainEpochs}
                onChange={(e) => onChangeTrainEpochs(Number(e.target.value))}
                style={{
                  fontSize: 10.5,
                  padding: "4px 4px",
                  borderRadius: 4,
                  border: "1px solid #90caf9",
                  background: "#f8fafc",
                  color: "#0d47a1",
                  fontWeight: 600,
                }}
              >
                <option value={10}>10 ep</option>
                <option value={15}>15 ep</option>
                <option value={30}>30 ep</option>
              </select>
            )}
            {onTriggerFastManualTrain ? (
              <>
                <button
                  type="button"
                  disabled={isRetraining || isSavingLabels}
                  onClick={onTriggerFastManualTrain}
                  title={`Train nhanh Spatial RF/LightGBM (~15s) + Fine-tune U-Net 4 lớp (patience=6) & xuất bản đồ mật độ ${gridSizeM}×${gridSizeM}m`}
                  style={{
                    flex: 1,
                    minWidth: 165,
                    padding: "6px 8px",
                    fontSize: 11,
                    fontWeight: 700,
                    borderRadius: 4,
                    border: "1px solid #0f766e",
                    background: isRetraining ? "#ccfbf1" : "#0f766e",
                    color: isRetraining ? "#0f766e" : "#fff",
                    cursor: isRetraining || isSavingLabels ? "not-allowed" : "pointer",
                  }}
                >
                  {isRetraining
                    ? `Đang train (${retrainStatus?.progress_pct ?? 10}%)`
                    : "⚡ Train nhanh 4 lớp (RF + U-Net)"}
                </button>
                {!isRetraining && (
                  <details style={{ width: "100%", fontSize: 10 }}>
                    <summary style={{ cursor: "pointer", color: "#475569", userSelect: "none" }}>
                      Tùy chọn nâng cao (Chỉ train lại U-Net)
                    </summary>
                    <button
                      type="button"
                      disabled={isRetraining || isSavingLabels}
                      onClick={onTriggerRetrain}
                      style={{
                        marginTop: 4,
                        width: "100%",
                        padding: "4px 8px",
                        fontSize: 10.5,
                        fontWeight: 600,
                        borderRadius: 4,
                        border: "1px solid #1565c0",
                        background: "#fff",
                        color: "#1565c0",
                        cursor: isRetraining || isSavingLabels ? "not-allowed" : "pointer",
                      }}
                    >
                      Huấn luyện U-Net riêng ({trainEncoder}, {trainEpochs} ep)
                    </button>
                  </details>
                )}
              </>
            ) : (
              <button
                type="button"
                disabled={isRetraining || isSavingLabels}
                onClick={onTriggerRetrain}
                style={{
                  flex: 1,
                  minWidth: 120,
                  padding: "5px 8px",
                  fontSize: 11,
                  fontWeight: 600,
                  borderRadius: 4,
                  border: "1px solid #1565c0",
                  background: isRetraining ? "#e3f2fd" : "#fff",
                  color: "#1565c0",
                  cursor: isRetraining || isSavingLabels ? "not-allowed" : "pointer",
                }}
              >
                {isRetraining
                  ? `Đang train (${retrainStatus?.progress_pct ?? 10}%)`
                  : "Huấn luyện U-Net"}
              </button>
            )}
            {isRetraining && (
              <button
                type="button"
                disabled={retrainStatus?.status === "STOPPING"}
                onClick={onCancelRetrain}
                title="Dừng ngay và vẫn giữ lại file trọng số Best + ONNX"
                style={{
                  padding: "5px 8px",
                  fontSize: 11,
                  fontWeight: 700,
                  borderRadius: 4,
                  border: "1px solid #c62828",
                  background: retrainStatus?.status === "STOPPING" ? "#ffcdd2" : "#d32f2f",
                  color: "#fff",
                  cursor: retrainStatus?.status === "STOPPING" ? "not-allowed" : "pointer",
                }}
              >
                {retrainStatus?.status === "STOPPING" ? "Đang dừng..." : "Dừng khẩn cấp"}
              </button>
            )}
            {!isRetraining && systemStatus?.can_rollback && onRollbackModel && (
              <button
                type="button"
                disabled={isRollingBack}
                onClick={onRollbackModel}
                title="Khôi phục trọng số U-Net + ONNX bản trước đó (.bak)"
                style={{
                  padding: "4px 7px",
                  fontSize: 10.5,
                  fontWeight: 600,
                  borderRadius: 4,
                  border: "1px solid #f59e0b",
                  background: "#fffbeb",
                  color: "#92400e",
                  cursor: isRollingBack ? "wait" : "pointer",
                }}
              >
                {isRollingBack ? "Đang khôi phục..." : "↺ Hoàn nguyên model cũ"}
              </button>
            )}
          </div>

          {retrainStatus && (
            <div style={{ marginTop: 6, padding: 6, borderRadius: 4, background: "#f5f9ff", border: "1px solid #bbdefb", fontSize: 10 }}>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4, color: "#0d47a1", fontWeight: 600 }}>
                <span>{retrainStatus.label || "Đang xử lý..."}</span>
                <span>{retrainStatus.progress_pct ?? 0}%</span>
              </div>
              {(retrainStatus.device_name || retrainStatus.epoch_seconds != null) && (
                <div style={{ fontSize: 9.5, color: "#334155", marginBottom: 4, display: "flex", justifyContent: "space-between", gap: 6, flexWrap: "wrap" }}>
                  <span>
                    ⚡ {retrainStatus.device_name || "GPU"}
                    {retrainStatus.vram_peak_mb > 0
                      ? ` • VRAM ${retrainStatus.vram_peak_mb}/${retrainStatus.vram_total_mb || 4096} MB`
                      : ""}
                  </span>
                  {retrainStatus.epoch_seconds != null && (
                    <span>
                      ~{retrainStatus.epoch_seconds}s/ep
                      {retrainStatus.eta_seconds > 0 ? ` (còn ~${retrainStatus.eta_seconds}s)` : ""}
                    </span>
                  )}
                </div>
              )}
              <div style={{ width: "100%", height: 6, borderRadius: 3, background: "#e3f2fd", overflow: "hidden", marginBottom: 4 }}>
                <div
                  style={{
                    width: `${Math.min(100, Math.max(4, Number(retrainStatus.progress_pct || 0)))}%`,
                    height: "100%",
                    background: retrainStatus.status === "CANCELLED" ? "#ef6c00" : retrainStatus.status === "FAILED" ? "#d32f2f" : "#1565c0",
                    transition: "width 0.3s ease",
                  }}
                />
              </div>
              {retrainStatus.history?.length >= 2 && (
                <div>
                  <svg width="100%" height="56" viewBox="0 0 260 56" style={{ display: "block", background: "#fff", borderRadius: 3, border: "1px solid #e3f2fd" }}>
                    {(() => {
                      const hist = retrainStatus.history;
                      const maxLoss = Math.max(0.5, ...hist.map((h) => Number(h.val_loss || h.train_loss || 0)));
                      const ptsLoss = hist
                        .map((h, i) => {
                          const x = hist.length > 1 ? 8 + (i * 244) / (hist.length - 1) : 130;
                          const y = 50 - Math.min(1, Number(h.val_loss || 0) / maxLoss) * 42;
                          return `${x.toFixed(1)},${y.toFixed(1)}`;
                        })
                        .join(" ");
                      const ptsIou = hist
                        .map((h, i) => {
                          const x = hist.length > 1 ? 8 + (i * 244) / (hist.length - 1) : 130;
                          const y = 50 - Math.min(1, Number(h.val_miou || 0)) * 42;
                          return `${x.toFixed(1)},${y.toFixed(1)}`;
                        })
                        .join(" ");
                      return (
                        <>
                          <polyline fill="none" stroke="#ef6c00" strokeWidth="1.8" points={ptsLoss} />
                          <polyline fill="none" stroke="#2e7d32" strokeWidth="1.8" points={ptsIou} />
                        </>
                      );
                    })()}
                  </svg>
                  <div style={{ display: "flex", gap: 10, marginTop: 2, color: "#455a64" }}>
                    <span style={{ color: "#ef6c00" }}>— Val Loss</span>
                    <span style={{ color: "#2e7d32" }}>— Val mIoU</span>
                    {retrainStatus.best_val_miou != null && (
                      <span>Best: <strong>{(Number(retrainStatus.best_val_miou) * 100).toFixed(1)}%</strong></span>
                    )}
                  </div>
                </div>
              )}
            </div>
          )}

          {(() => {
            const pci =
              retrainStatus?.result?.per_class_iou ||
              systemStatus?.model_metrics?.per_class_iou ||
              null;
            const hasPci = pci && Object.keys(pci).length > 0;
            const mm = systemStatus?.model_metrics;
            if (!hasPci && !mm?.best_val_miou) return null;
            return (
              <div
                style={{
                  marginTop: 6,
                  padding: "6px 7px",
                  borderRadius: 5,
                  border: "1px solid #dbeafe",
                  background: "#f8fafc",
                  fontSize: 10,
                }}
              >
                {hasPci ? (
                  <>
                    <div style={{ fontWeight: 700, color: "#0f172a", marginBottom: 4 }}>
                      IoU từng lớp (1..4 — bấm lớp yếu để bổ sung mẫu)
                    </div>
                    <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                      {LABEL_CLASSES.map((c) => {
                        const raw = pci[String(c.id)];
                        if (raw == null) return null;
                        const pct = Math.round(Number(raw) * 1000) / 10;
                        const weak = pct < 55;
                        return (
                          <div
                            key={c.id}
                            onClick={() => onSelectLabelClass?.(c.id)}
                            style={{ display: "flex", alignItems: "center", gap: 5, cursor: "pointer" }}
                          >
                            <span style={{ width: 92, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", color: weak ? "#b91c1c" : "#334155", fontWeight: weak ? 700 : 500 }}>
                              {c.id}: {c.name.split(" / ")[0]}
                            </span>
                            <div style={{ flex: 1, height: 6, background: "#e2e8f0", borderRadius: 3, overflow: "hidden" }}>
                              <div
                                style={{
                                  width: `${Math.max(3, Math.min(100, pct))}%`,
                                  height: "100%",
                                  background: weak ? "#dc2626" : pct < 75 ? "#f59e0b" : "#16a34a",
                                }}
                              />
                            </div>
                            <span style={{ width: 34, textAlign: "right", fontWeight: 700, color: weak ? "#b91c1c" : "#1e293b" }}>
                              {pct}%
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </>
                ) : (
                  <div style={{ color: "#334155", lineHeight: 1.4 }}>
                    Model đang chạy: <strong>{mm.encoder || "resnet34"}</strong> • mIoU{" "}
                    <strong>{Math.round(Number(mm.best_val_miou || 0) * 1000) / 10}%</strong> • F1{" "}
                    <strong>{Math.round(Number(mm.best_val_f1 || 0) * 1000) / 10}%</strong> ({mm.patches ?? 0} patch).{" "}
                    <span style={{ color: "#64748b" }}>Huấn luyện 1 lượt để hiển thị bảng IoU chi tiết từng lớp.</span>
                  </div>
                )}
                {systemStatus?.can_rollback &&
                  systemStatus?.backup_metrics?.best_val_miou != null &&
                  mm?.best_val_miou != null && (() => {
                    const curPct = Math.round(Number(mm.best_val_miou) * 1000) / 10;
                    const oldPct = Math.round(Number(systemStatus.backup_metrics.best_val_miou) * 1000) / 10;
                    const delta = Math.round((curPct - oldPct) * 10) / 10;
                    return (
                      <div
                        style={{
                          marginTop: 4,
                          paddingTop: 4,
                          borderTop: "1px solid #e2e8f0",
                          color: delta >= 0 ? "#166534" : "#b91c1c",
                          fontWeight: 600,
                        }}
                      >
                        So với bản .bak ({oldPct}%): {delta >= 0 ? `+${delta}% (Tốt hơn)` : `${delta}% — Nên bấm ↺ Hoàn nguyên model cũ`}
                      </div>
                    );
                  })()}
              </div>
            );
          })()}

          </div>
          </div>
        )}
      </div>
    </div>
  );
});

export default ControlPanel;
