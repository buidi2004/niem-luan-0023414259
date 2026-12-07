import { memo, useMemo, useRef, useState } from "react";

function isSameAoiRing(a, b) {
  const ra = a?.coordinates?.[0];
  const rb = b?.coordinates?.[0];
  if (!ra || !rb || ra.length !== rb.length) return false;
  for (let i = 0; i < ra.length; i += 1) {
    if (ra[i]?.[0] !== rb[i]?.[0] || ra[i]?.[1] !== rb[i]?.[1]) return false;
  }
  return true;
}
import {
  LABEL_CLASSES,
  computeFeatureAreaM2,
  formatAreaLabel,
  getClassSatelliteStops,
  getEffectiveLabelColor,
  getLabelClassMeta,
} from "./labelClasses";

const LANDCOVER_COLORS = {
  "Rừng tràm": "#1b5e20",
  "Cỏ / Lúa ma - Cỏ ống": "#8bc34a",
  "Đồng cỏ năng": "#cddc39",
  "Sen / Súng / Thủy sinh": "#e91e63",
  "Mặt nước": "#03a9f4",
  "Đất trống / Đất cháy": "#8d6e63",
  "Đê / Kênh / Công trình": "#ff9800",
};

const MONTH_YEARS = Array.from({ length: 11 }, (_, i) => 2026 - i);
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
  if (start < "2017-04-01") return "Trước 04/2017 chưa có ảnh S2 L2A → dùng Radar S1";
  if (floodOverlap) return "Mùa lũ nhiều mây → tự chuyển Radar S1 nếu S2 bị che";
  return "Ảnh quang học S2 L2A (S1 dự phòng)";
}

const SEASON_PRESETS = [
  { label: "Mùa khô 2025", start: "2025-01-01", end: "2025-03-31" },
  { label: "Mùa lũ 2024", start: "2024-08-01", end: "2024-11-30" },
  { label: "Mùa khô 2024", start: "2024-01-01", end: "2024-03-31" },
];

export const AOI_PRESETS = [
  {
    id: "full",
    label: "Toàn Tràm Chim",
    geojson: {
      type: "Polygon",
      coordinates: [[[105.48, 10.66], [105.62, 10.66], [105.62, 10.76], [105.48, 10.76], [105.48, 10.66]]],
    },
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
  modelMode,
  onModelModeChange,
  startDate,
  endDate,
  onStartDateChange,
  onEndDateChange,
  onAnalyze,
  onCancelTask,
  isLoading,
  progressPct,
  progressLabel,
  status,
  statusTone,
  summaryStats,
  resultUrls,
  hasDensityData,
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

  if (collapsed) {
    return (
      <button
        type="button"
        onClick={() => setCollapsed(false)}
        style={{
          position: "absolute",
          top: 16,
          left: 16,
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
          zIndex: 6,
        }}
      >
        ☰ Mở bảng điều khiển
      </button>
    );
  }

  const statusColors = {
    info: { bg: "#f1f8e9", border: "#c5e1a5", text: "#33691e" },
    error: { bg: "#ffebee", border: "#ef9a9a", text: "#b71c1c" },
    running: { bg: "#fff8e1", border: "#ffe082", text: "#8d6e00" },
  };
  const tone = statusColors[statusTone] || statusColors.info;

  const effectiveBase = completedTasks.some((t) => t.task_id === baseCompareId)
    ? baseCompareId
    : completedTasks[1]?.task_id || "";
  const effectiveTarget = completedTasks.some((t) => t.task_id === targetCompareId)
    ? targetCompareId
    : completedTasks[0]?.task_id || "";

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
        width: 375,
        boxSizing: "border-box",
        maxHeight: "calc(100vh - 32px)",
        overflowY: "auto",
        fontFamily: "system-ui, sans-serif",
        fontSize: 13,
        zIndex: 6,
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 8 }}>
        <h3 style={{ margin: "0 0 4px", fontSize: 16, color: "#1b5e20" }}>
          NLCNPM23CS-28 — VQG Tràm Chim
        </h3>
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
      <div style={{ fontSize: 11.5, color: "#555", marginBottom: 6 }}>
        Phân tích lớp phủ & mật độ rừng tràm (lưới 100×100m)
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
          <span style={{ padding: "2px 6px", borderRadius: 4, background: "#e3f2fd", color: "#0d47a1" }}>
            {systemStatus.weights_ready
              ? `AI: U-Net${
                  systemStatus.model_metrics?.best_val_miou != null
                    ? ` (mIoU ${Math.round(Number(systemStatus.model_metrics.best_val_miou) * 1000) / 10}%)`
                    : ""
                }`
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
        </div>
      )}

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6, marginBottom: 10 }}>
        <button
          type="button"
          onClick={() => onTabChange?.("analyze")}
          style={{
            padding: "6px 8px",
            fontSize: 12,
            fontWeight: 600,
            borderRadius: 6,
            border: activeTab === "analyze" ? "1px solid #1b5e20" : "1px solid #ddd",
            background: activeTab === "analyze" ? "#1b5e20" : "#fafafa",
            color: activeTab === "analyze" ? "#fff" : "#333",
            cursor: "pointer",
          }}
        >
          Phân tích AI
        </button>
        <button
          type="button"
          onClick={() => onTabChange?.("labeling")}
          style={{
            padding: "6px 8px",
            fontSize: 12,
            fontWeight: 600,
            borderRadius: 6,
            border: activeTab === "labeling" ? "1px solid #00695c" : "1px solid #ddd",
            background: activeTab === "labeling" ? "#00695c" : "#fafafa",
            color: activeTab === "labeling" ? "#fff" : "#00695c",
            cursor: "pointer",
          }}
        >
          Mini QGIS ({labelFeatures.length})
        </button>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        {activeTab === "analyze" && (
          <>
        {/* Season presets */}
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

        {/* Year/month picker 2016–2026 */}
        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <select
            title="Chọn năm (2016–2026)"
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

        {summaryStats && (
          <div style={{ borderTop: "1px solid #e0e0e0", paddingTop: 10 }}>
            <div style={{ fontWeight: 600, marginBottom: 8 }}>Kết quả phân tích</div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6, marginBottom: 8 }}>
              <div style={{ background: "#f5f5f5", padding: 8, borderRadius: 6 }}>
                <div style={{ fontSize: 11, color: "#666" }}>Diện tích tràm</div>
                <div style={{ fontWeight: 700, fontSize: 15 }}>
                  {summaryStats.melaleuca_area_ha} ha
                </div>
              </div>
              <div style={{ background: "#f5f5f5", padding: 8, borderRadius: 6 }}>
                <div style={{ fontSize: 11, color: "#666" }}>Mật độ TB</div>
                <div style={{ fontWeight: 700, fontSize: 15 }}>
                  {summaryStats.mean_density_pct}%
                </div>
              </div>
              <div style={{ background: "#f5f5f5", padding: 8, borderRadius: 6 }}>
                <div style={{ fontSize: 11, color: "#666" }}>Số ô lưới 1 ha</div>
                <div style={{ fontWeight: 700 }}>{summaryStats.grid_cells}</div>
              </div>
              <div style={{ background: "#f5f5f5", padding: 8, borderRadius: 6 }}>
                <div style={{ fontSize: 11, color: "#666" }}>Mô hình / Thiết bị</div>
                <div style={{ fontWeight: 600, fontSize: 11 }}>
                  {String(summaryStats.method || "").startsWith("unet")
                    ? summaryStats.engine === "onnx_cuda"
                      ? "U-Net ONNX"
                      : "U-Net"
                    : summaryStats.method === "s1_sar_flood_fallback"
                      ? "Sentinel-1 SAR"
                      : "NDVI Fallback"}{" "}
                  ({String(summaryStats.device || "cpu").toUpperCase()})
                </div>
                {summaryStats.sensor && (
                  <div style={{ fontSize: 10, color: "#555" }}>{summaryStats.sensor}</div>
                )}
              </div>
            </div>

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
            </div>
          </div>
        )}

        {/* Compare 2 periods */}
        {completedTasks.length >= 2 && (
          <div style={{ borderTop: "1px solid #e0e0e0", paddingTop: 10 }}>
            <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
              So sánh biến động 2 kỳ
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6, marginBottom: 6 }}>
              <select
                value={effectiveBase}
                onChange={(e) => setBaseCompareId(e.target.value)}
                style={{ fontSize: 11, padding: 4 }}
              >
                {completedTasks.map((t) => (
                  <option key={`b-${t.task_id}`} value={t.task_id}>
                    Gốc: {t.start_date}
                    {t.summary_stats?.melaleuca_area_ha != null
                      ? ` (${t.summary_stats.melaleuca_area_ha}ha)`
                      : ""}
                  </option>
                ))}
              </select>
              <select
                value={effectiveTarget}
                onChange={(e) => setTargetCompareId(e.target.value)}
                style={{ fontSize: 11, padding: 4 }}
              >
                {completedTasks.map((t) => (
                  <option key={`t-${t.task_id}`} value={t.task_id}>
                    Đích: {t.start_date}
                    {t.summary_stats?.melaleuca_area_ha != null
                      ? ` (${t.summary_stats.melaleuca_area_ha}ha)`
                      : ""}
                  </option>
                ))}
              </select>
            </div>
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
                      <div style={{ fontWeight: 600, marginBottom: 2 }}>Biến động 7 lớp phủ (ha):</div>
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

        <DensityTrendChart history={history} />

        {history.length > 0 && (() => {
          const q = historyQuery.trim().toLowerCase();
          const filteredHistory = history.filter((item) => {
            if (historyFilter === "SUCCESS" && item.status !== "SUCCESS") return false;
            if (historyFilter === "FAILED" && item.status !== "FAILED") return false;
            if (q && !`${item.start_date} ${item.end_date} ${item.status}`.toLowerCase().includes(q)) return false;
            return true;
          });
          const succ = history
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
                        {item.start_date} → {item.end_date}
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
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
            <span style={{ fontSize: 12, fontWeight: 700, color: "#00695c" }}>
              Mini QGIS — Gán nhãn AI ({labelFeatures.length})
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
                  ? Hướng dẫn
                </button>
              )}
              <button
                type="button"
                onClick={onSwitchSatellite}
                style={{
                  fontSize: 10,
                  padding: "2px 6px",
                  borderRadius: 4,
                  border: "1px solid #80cbc4",
                  background: "#e0f2f1",
                  color: "#00695c",
                  cursor: "pointer",
                }}
              >
                Nền Esri
              </button>
            </div>
          </div>

          {(() => {
            const coveredClasses = new Set(labelFeatures.map((f) => Number(f.properties?.class_id || 1)));
            const hasSavedData = Number(trainStats?.patches || 0) > 0;
            const step1Done = coveredClasses.size >= 3 || hasSavedData;
            const step2Done = !maskDirty && hasSavedData;
            const step3Done = Boolean(systemStatus?.weights_ready && retrainStatus?.status === "SUCCESS");
            const steps = [
              { num: 1, title: "Vẽ mẫu", done: step1Done, active: !step1Done },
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

          <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 4 }}>
            <span
              style={{
                width: 14,
                height: 14,
                borderRadius: 3,
                background: getEffectiveLabelColor(selectedLabelClass, { s2RefKind, syncSatelliteColors }),
                border: "1px solid rgba(0,0,0,0.22)",
                display: "inline-block",
                flexShrink: 0,
              }}
            />
            <select
              value={selectedLabelClass}
              onChange={(e) => onSelectLabelClass(Number(e.target.value))}
              style={{ flex: 1, fontSize: 12, padding: "4px 6px", borderRadius: 4, border: "1px solid #ccc" }}
            >
              {LABEL_CLASSES.map((cls) => (
                <option key={cls.id} value={cls.id}>
                  {cls.id}: {cls.name}
                </option>
              ))}
            </select>
          </div>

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

          {/* AI Prelabel + K-Means Color Clustering + Import */}
          <div style={{ display: "flex", gap: 4, flexWrap: "wrap", marginBottom: 6 }}>
            <button
              type="button"
              disabled={isPrelabeling || isLoading || isClustering}
              onClick={onAiPrelabelViewport}
              style={{
                flex: 1,
                padding: "5px 6px",
                fontSize: 11,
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
              title="Kéo thả khung chữ nhật để K-Means tự bóc tách 5 mảng màu trên B8-B4-B3"
              style={{
                flex: 1,
                padding: "5px 6px",
                fontSize: 11,
                fontWeight: 700,
                borderRadius: 4,
                border: "1px solid #6a1b9a",
                background: drawTarget === "label" && labelTool === "cluster" ? "#6a1b9a" : "#f3e5f5",
                color: drawTarget === "label" && labelTool === "cluster" ? "#fff" : "#4a148c",
                cursor: isClustering || isLoading || drawTarget === "aoi" ? "not-allowed" : "pointer",
              }}
            >
              {isClustering ? "Đang bóc màu..." : "Chạm mồi màu (K-Means)"}
            </button>
            <button
              type="button"
              disabled={isLoading}
              onClick={() => labelImportRef.current?.click()}
              style={{
                padding: "5px 6px",
                fontSize: 11,
                borderRadius: 4,
                border: "1px solid #ccc",
                background: "#fff",
                cursor: isLoading ? "not-allowed" : "pointer",
              }}
            >
              Nạp JSON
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
                Giữ R soi Màu Thật RGB • Giữ Space/Chuột phải kéo map • Phím 1–7 • Z hoàn tác.
              </>
            ) : (
              "Đang tạm dừng vẽ (xem/kéo bản đồ). Bấm 1 công cụ ở trên (Kéo ô / Tự do / K-Means / Đũa thần) để vẽ lại."
            )}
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
            <div style={{ marginBottom: 6, padding: "5px 6px", borderRadius: 5, background: "#f8fafc", border: "1px solid #cbd5e1" }}>
              <div style={{ display: "flex", gap: 5, alignItems: "center", flexWrap: "wrap" }}>
                <span style={{ fontSize: 10.5, fontWeight: 700, color: "#0f172a" }}>Active Learning:</span>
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
            </div>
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
                    title="Lọc danh sách nhãn theo lớp phủ (1..7)"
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
            <button
              type="button"
              disabled={isRetraining || isSavingLabels}
              onClick={onTriggerRetrain}
              style={{
                flex: 1,
                minWidth: 135,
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
                      IoU từng lớp (1..7 — bấm lớp yếu để bổ sung mẫu)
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
        )}
      </div>
    </div>
  );
});

export default ControlPanel;
