import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { guessPeriod } from "./components/imageryPeriods";
import { useSeasonalImagery } from "./hooks/useSeasonalImagery";
import {
  autoClusterBox,
  cancelRetrainUnet,
  cancelTask,
  clearWebLabels,
  compareTasks,
  deleteTask,
  fetchActiveRetrainJob,
  fetchActiveSuggestions,
  fetchClassSuggestions,
  fetchDisagreementSuperpixels,
  fetchRetrainStatus,
  fetchS2ReferenceMeta,
  fetchSystemStatus,
  fetchTaskHistory,
  fetchTaskStatus,
  fetchTrainStats,
  fetchWebLabels,
  generateActiveOverlay,
  getResultBundleUrl,
  getSystemWebSocketUrl,
  getTaskWebSocketUrl,
  getTrainWebSocketUrl,
  inspectWebLabel,
  magicWandLabel,
  preflightScenes,
  prelabelViewport,
  rollbackModelCheckpoint,
  sanitizeWebLabels,
  saveManualPolygons,
  startFastManualTrain,
  startRetrainUnet,
  submitPrediction,
} from "./api/predict";
import ControlPanel, { AOI_PRESETS } from "./components/ControlPanel";
import DensityMap from "./components/DensityMap";
import GuidedTourOverlay, { E2E_TOUR_STEPS } from "./components/GuidedTourOverlay";
import {
  DEFAULT_S2_GRID_ORIGIN,
  MIN_LABEL_AREA_M2,
  RECOMMENDED_MIN_AREA_M2,
  computeFeatureAreaM2,
  computeLineLengthM,
  computePolygonMetrics,
  findCrossClassOverlaps,
  getEffectiveLabelColor,
  getFeatureCenterLngLat,
  getLabelClassMeta,
  hasSelfIntersection,
  resolveImportedClassId,
  shiftGeometryByMeters,
  shrinkPolygonToCore,
  stripZCoords,
} from "./components/labelClasses";

const STORAGE_KEY_LABELS = "tramchim_web_labels_v1";
const STORAGE_KEY_TOUR = "tramchim_e2e_tour_enabled_v1";

function loadInitialTourEnabled() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY_TOUR);
    if (raw === null) return true; // First visit auto-opens beginner E2E tour
    return raw === "1" || raw === "true";
  } catch {
    return true;
  }
}

function loadInitialLabels() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY_LABELS);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function extractPolygonGeometry(parsed) {
  if (!parsed || typeof parsed !== "object") return null;
  if (parsed.type === "Polygon") return parsed;
  if (parsed.type === "Feature" && parsed.geometry?.type === "Polygon") {
    return parsed.geometry;
  }
  if (parsed.type === "FeatureCollection" && Array.isArray(parsed.features)) {
    const poly = parsed.features.find((f) => f.geometry?.type === "Polygon");
    return poly ? poly.geometry : null;
  }
  return null;
}

function flattenLabelFeatures(rawList, fallbackClassId = 1, prefix = "imp") {
  const out = [];
  const stamp = Date.now();
  const pushGeometry = (g, baseId, baseProps, rawProps) => {
    if (!g) return;
    if (g.type === "GeometryCollection" && Array.isArray(g.geometries || g.geoms)) {
      (g.geometries || g.geoms).forEach((sub, si) =>
        pushGeometry(sub, `${baseId}-g${si}`, baseProps, rawProps)
      );
      return;
    }
    if (g.type === "Polygon" && Array.isArray(g.coordinates) && g.coordinates[0]?.length >= 3) {
      const cleanCoords = stripZCoords(g.coordinates);
      cleanCoords.forEach((ring) => {
        if (!Array.isArray(ring) || ring.length < 3) return;
        const first = ring[0];
        const last = ring[ring.length - 1];
        if (first[0] !== last[0] || first[1] !== last[1]) ring.push([...first]);
      });
      const validRings = cleanCoords.filter((ring) => Array.isArray(ring) && ring.length >= 4);
      const outer = validRings[0];
      if (!outer || outer.length < 4) return;
      const areaM2 = computePolygonMetrics(outer).areaM2;
      out.push({
        id: baseId,
        type: "Feature",
        properties: { ...baseProps, area_m2: rawProps?.area_m2 ?? areaM2 },
        geometry: { type: "Polygon", coordinates: validRings },
      });
    } else if (g.type === "MultiPolygon" && Array.isArray(g.coordinates)) {
      g.coordinates.forEach((polyCoords, partIdx) => {
        pushGeometry({ type: "Polygon", coordinates: polyCoords }, `${baseId}-p${partIdx}`, baseProps, rawProps);
      });
    } else if (g.type === "LineString" && Array.isArray(g.coordinates) && g.coordinates.length >= 2) {
      const cleanLine = stripZCoords(g.coordinates);
      if (cleanLine.length < 2) return;
      const buf = Math.max(2.5, Math.min(50, Number(rawProps?.buffer_m || 10)));
      const lenM = computeLineLengthM(cleanLine);
      out.push({
        id: baseId,
        type: "Feature",
        properties: { ...baseProps, buffer_m: buf, length_m: lenM, area_m2: Math.round(lenM * buf * 2) },
        geometry: { type: "LineString", coordinates: cleanLine },
      });
    } else if (g.type === "MultiLineString" && Array.isArray(g.coordinates)) {
      g.coordinates.forEach((lineCoords, partIdx) => {
        pushGeometry({ type: "LineString", coordinates: lineCoords }, `${baseId}-l${partIdx}`, baseProps, rawProps);
      });
    }
  };
  (Array.isArray(rawList) ? rawList : []).forEach((f, idx) => {
    const g = f?.geometry;
    if (!g) return;
    const { classId } = resolveImportedClassId(f.properties, fallbackClassId);
    const baseProps = {
      class_id: classId,
      ...(f.properties?.source ? { source: f.properties.source } : {}),
    };
    pushGeometry(g, f.id || `${prefix}-${stamp}-${idx}`, baseProps, f.properties || {});
  });
  return out;
}

export default function App() {
  const [activeTab, setActiveTab] = useState("analyze");
  const [aoiGeojson, setAoiGeojson] = useState(AOI_PRESETS[0].geojson);

  useEffect(() => {
    let alive = true;
    fetch("/api/aoi")
      .then((r) => (r.ok ? r.json() : null))
      .then((fc) => {
        const geom =
          fc?.features?.[0]?.geometry ||
          fc?.geometry ||
          (fc?.type === "Polygon" || fc?.type === "MultiPolygon" ? fc : null);
        if (alive && geom) setAoiGeojson(geom);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, []);
  const [drawTarget, setDrawTarget] = useState(null); // null | "aoi" | "label"
  const [labelTool, setLabelTool] = useState("rect"); // "rect" | "lasso" | "poly" | "line" | "wand" | "probe" | "cluster" | "edit"
  const [lineBufferM, setLineBufferM] = useState(5);
  const [autoInspectEnabled, setAutoInspectEnabled] = useState(true);
  const [inspectResult, setInspectResult] = useState(null);
  const [inspectLoading, setInspectLoading] = useState(false);
  const inspectTargetRef = useRef({ kind: "probe", featureId: null });
  const inspectSeqRef = useRef(0);
  const s2MetaPromiseRef = useRef(null);
  const [autoSnapLabels, setAutoSnapLabels] = useState(true);
  const [wandTolerance, setWandTolerance] = useState(10);
  const [clusterK, setClusterK] = useState(5);
  const [selectedLabelId, setSelectedLabelId] = useState(null);
  const [draftCoords, setDraftCoords] = useState([]);
  const [selectedLabelClass, setSelectedLabelClass] = useState(1);
  const [labelFeatures, setLabelFeatures] = useState(loadInitialLabels);
  const [undoDepth, setUndoDepth] = useState(0);
  const [showWebLabels, setShowWebLabels] = useState(true);
  const [isSavingLabels, setIsSavingLabels] = useState(false);
  const [isSanitizingLabels, setIsSanitizingLabels] = useState(false);
  const [maskDirty, setMaskDirty] = useState(false);
  const [trainEpochs, setTrainEpochs] = useState(15);
  const [isPrelabeling, setIsPrelabeling] = useState(false);
  const [isClustering, setIsClustering] = useState(false);
  const [isWandLoading, setIsWandLoading] = useState(false);
  const [labelFeedback, setLabelFeedback] = useState(null);
  const [s2RefMeta, setS2RefMeta] = useState(null);
  const [s2RefKind, setS2RefKind] = useState("none"); // "none" | "rgb" | "false" | "swir"
  const [s2Season, setS2Season] = useState("dry"); // "dry" | "flood"
  const [s2Opacity, setS2Opacity] = useState(1.0);
  const [swipeCompareEnabled, setSwipeCompareEnabled] = useState(false);
  const [swipeSplitPct, setSwipeSplitPct] = useState(50);
  const [activeSuggestions, setActiveSuggestions] = useState([]);
  const [activeSuggestionIdx, setActiveSuggestionIdx] = useState(0);
  const [classHotspots, setClassHotspots] = useState({});
  const [isLoadingSuggestions, setIsLoadingSuggestions] = useState(false);
  const [disagreementQueue, setDisagreementQueue] = useState([]);
  const [disagreementIdx, setDisagreementIdx] = useState(0);
  const [isReviewingDisagreement, setIsReviewingDisagreement] = useState(false);
  const [isLoadingDisagreement, setIsLoadingDisagreement] = useState(false);
  const [labeledBlocksGeojson, setLabeledBlocksGeojson] = useState(null);
  const [blockStatsByClass, setBlockStatsByClass] = useState(null);
  const [isPeekingRgb, setIsPeekingRgb] = useState(false);
  const [showLabelGuide, setShowLabelGuide] = useState(false);
  const [syncSatelliteColors, setSyncSatelliteColors] = useState(false);
  const [showAnalysisInLabeling, setShowAnalysisInLabeling] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [retrainJobId, setRetrainJobId] = useState(null);
  const [retrainStatus, setRetrainStatus] = useState(null);
  const [trainStats, setTrainStats] = useState(null);
  const [trainStatsLoading, setTrainStatsLoading] = useState(false);
  const [serverDiagnostics, setServerDiagnostics] = useState([]);
  const [trainEncoder, setTrainEncoder] = useState("resnet34");
  const [activeOverlay, setActiveOverlay] = useState(null);
  const [activeOverlayKind, setActiveOverlayKind] = useState("none");
  const [isOverlayLoading, setIsOverlayLoading] = useState(false);
  const [preflightInfo, setPreflightInfo] = useState(null);
  const [isPreflighting, setIsPreflighting] = useState(false);
  const [isRollingBack, setIsRollingBack] = useState(false);
  const [flyToRequest, setFlyToRequest] = useState(null);
  const isDrawing = drawTarget !== null;
  const labelFeaturesRef = useRef(labelFeatures);
  labelFeaturesRef.current = labelFeatures;
  const undoStackRef = useRef([]);
  const peekCleanupRef = useRef(null);
  const spacePanUsedRef = useRef(false);
  const historyLoadSeqRef = useRef(0);
  const historyAbortRef = useRef(null);
  const mapBoundsRef = useRef([105.51, 10.68, 105.59, 10.74]);

  const [basemap, setBasemap] = useState("satellite");
  const [wsRealtime, setWsRealtime] = useState({ connected: false, rttMs: null });
  const [tourEnabled, setTourEnabled] = useState(loadInitialTourEnabled);
  const [tourStep, setTourStep] = useState(0);
  const [viewMode, setViewMode] = useState("2d");
  const [opacity, setOpacity] = useState(0.72);
  const [showClassification, setShowClassification] = useState(false);
  const [visibleClasses, setVisibleClasses] = useState({
    Thưa: true,
    "Trung bình": true,
    Dày: true,
  });

  const [systemStatus, setSystemStatus] = useState(null);
  const [modelMode, setModelMode] = useState("auto");
  const [gridSizeM, setGridSizeM] = useState(50);
  const [smoothContours, setSmoothContours] = useState(true);
  const [startDate, setStartDate] = useState("2025-01-01");
  const [endDate, setEndDate] = useState("2025-03-31");
  const [taskId, setTaskId] = useState(null);
  const [activeTaskId, setActiveTaskId] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const [progressLabel, setProgressLabel] = useState("");
  const [status, setStatus] = useState("Sẵn sàng phân tích");
  const [statusTone, setStatusTone] = useState("info");

  const [summaryStats, setSummaryStats] = useState(null);
  const [resultUrls, setResultUrls] = useState(null);
  const [densityGeojson, setDensityGeojson] = useState(null);
  const [grassDensityGeojson, setGrassDensityGeojson] = useState(null);
  const [densityLayerTarget, setDensityLayerTarget] = useState("melaleuca");
  const [compareData, setCompareData] = useState(null);
  const [history, setHistory] = useState([]);
  const [focusTrigger, setFocusTrigger] = useState(0);
  const didAutoLoadRef = useRef(false);
  const seasonal = useSeasonalImagery();
  const seasonalRef = useRef(seasonal);
  seasonalRef.current = seasonal;

  const handleToggleClass = useCallback((cls) => {
    setVisibleClasses((prev) => ({
      ...prev,
      [cls]: prev[cls] === false,
    }));
  }, []);

  const loadCompletedTask = useCallback(async (item, { preserveAoi = false } = {}) => {
    const seq = (historyLoadSeqRef.current += 1);
    if (historyAbortRef.current) {
      try {
        historyAbortRef.current.abort();
      } catch {
        // Ignore abort errors
      }
    }
    const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    historyAbortRef.current = controller;
    const signal = controller?.signal;

    setActiveTaskId(item.task_id);
    if (!preserveAoi && item.aoi_geojson) setAoiGeojson(item.aoi_geojson);
    if (item.start_date) setStartDate(item.start_date);
    if (item.end_date) setEndDate(item.end_date);
    setSummaryStats(item.summary_stats || null);
    setResultUrls(
      item.result_geojson_url || item.result_tiff_url
        ? {
            geojson: item.result_geojson_url,
            tiff: item.result_tiff_url,
            composite: item.result_composite_url || `/api/results/${item.task_id}/composite.tif`,
          }
        : null
    );
    if (item.result_geojson_url) {
      const grassUrl = item.summary_stats?.grass_geojson_url || `/api/results/${item.task_id}/grass_density.geojson`;
      try {
        const [res, gRes] = await Promise.all([
          fetch(item.result_geojson_url, { signal }),
          fetch(grassUrl, { signal }).catch(() => null),
        ]);
        if (seq !== historyLoadSeqRef.current) return;
        const [melData, grassData] = await Promise.all([
          res && res.ok ? res.json() : Promise.resolve(null),
          gRes && gRes.ok ? gRes.json() : Promise.resolve(null),
        ]);
        if (seq !== historyLoadSeqRef.current) return;
        setDensityGeojson(melData);
        setGrassDensityGeojson(grassData);
      } catch (err) {
        if (err?.name === "AbortError" || seq !== historyLoadSeqRef.current) return;
        setDensityGeojson(null);
        setGrassDensityGeojson(null);
      }
      if (seq !== historyLoadSeqRef.current) return;
      setFocusTrigger((n) => n + 1);
      setStatus(`Đang xem kết quả ${item.start_date} → ${item.end_date}`);
      setStatusTone("info");
      if (seasonalRef.current?.enabled && seasonalRef.current?.compareMode === "single") {
        const gp = guessPeriod(item.start_date, item.end_date);
        if (gp) seasonalRef.current.selectSlot("a", gp.year, gp.period);
      }
    } else {
      setDensityGeojson(null);
    }
  }, []);

  const refreshHistoryAndSystem = useCallback(async () => {
    try {
      const [items, sys] = await Promise.all([fetchTaskHistory(30), fetchSystemStatus()]);
      setHistory(items);
      setSystemStatus(sys);
      if (!didAutoLoadRef.current) {
        didAutoLoadRef.current = true;
        const _taskHa = (i) =>
          Number(
            i?.summary_stats?.valid_area_ha ||
              i?.summary_stats?.aoi_area_ha ||
              Object.values(i?.summary_stats?.landcover_ha || {}).reduce((s, v) => s + Number(v || 0), 0)
          );
        const latestFullPark = items.find((i) => i.status === "SUCCESS" && i.result_geojson_url && _taskHa(i) >= 6500);
        const latestSuccess = latestFullPark || items.find((i) => i.status === "SUCCESS" && i.result_geojson_url);
        if (latestSuccess) {
          await loadCompletedTask(latestSuccess);
        }
      }
    } catch {
      // Backend might be restarting
    }
  }, [loadCompletedTask]);

  const refreshTrainStats = useCallback(async () => {
    setTrainStatsLoading(true);
    try {
      const stats = await fetchTrainStats();
      setTrainStats(stats);
    } catch {
      // Worker might be warming up
    } finally {
      setTrainStatsLoading(false);
    }
  }, []);

  useEffect(() => {
    refreshHistoryAndSystem();
    fetchActiveRetrainJob()
      .then((res) => {
        if (res?.active && res.job_id) {
          setRetrainJobId(res.job_id);
          setRetrainStatus(res);
        }
      })
      .catch(() => {});
    if (labelFeaturesRef.current.length === 0) {
      fetchWebLabels()
        .then((fc) => {
          const loaded = flattenLabelFeatures(fc?.features, 1, "srv");
          if (loaded.length > 0) {
            setLabelFeatures(loaded);
            setMaskDirty(false);
          }
        })
        .catch(() => {});
    }
  }, [refreshHistoryAndSystem]);

  useEffect(() => {
    const timer = setTimeout(() => {
      try {
        localStorage.setItem(STORAGE_KEY_LABELS, JSON.stringify(labelFeatures));
      } catch {
        // Ignore storage quota issues
      }
    }, 220);
    return () => clearTimeout(timer);
  }, [labelFeatures]);

  useEffect(() => {
    if (!retrainJobId) return undefined;
    let closed = false;
    let terminalHandled = false;
    let pollTimer = null;

    const handleTerminal = (res) => {
      if (closed || terminalHandled) return;
      if (res.status === "SUCCESS" || res.status === "CANCELLED" || res.status === "FAILED") {
        terminalHandled = true;
        if (pollTimer) {
          clearInterval(pollTimer);
          pollTimer = null;
        }
        setRetrainJobId(null);
        setActiveOverlay(null);
        setActiveOverlayKind("none");
        refreshHistoryAndSystem();
        refreshTrainStats();
        const miou = res.result?.best_val_miou ?? res.best_val_miou ?? 0;
        const miouPct = Math.round(Number(miou) * 1000) / 10;
        if (res.status === "SUCCESS") {
          const stopNote = res.result?.early_stopped_patience
            ? ` (Early Stop tại ep ${res.result?.best_epoch || "?"})`
            : "";
          setLabelFeedback({
            tone: "info",
            text: `Huấn luyện hoàn tất${stopNote} & xuất ONNX — Best mIoU ${miouPct}%.`,
          });
        } else if (res.status === "CANCELLED") {
          setLabelFeedback({
            tone: "running",
            text: `Đã dừng an toàn (Kill Switch) — vẫn bảo toàn trọng số tốt nhất (mIoU ${miouPct}%) & ONNX.`,
          });
        } else {
          setLabelFeedback({ tone: "error", text: `Lỗi huấn luyện: ${res.error || "Failed"}` });
        }
      }
    };

    let ws = null;
    try {
      ws = new WebSocket(getTrainWebSocketUrl(retrainJobId));
      ws.onmessage = (evt) => {
        if (closed) return;
        try {
          const data = JSON.parse(evt.data);
          setRetrainStatus(data);
          handleTerminal(data);
        } catch {
          // Ignore malformed frame
        }
      };
      ws.onerror = () => {
        if (!pollTimer && !closed && !terminalHandled) {
          pollTimer = setInterval(async () => {
            try {
              const res = await fetchRetrainStatus(retrainJobId);
              if (!closed) {
                setRetrainStatus(res);
                handleTerminal(res);
              }
            } catch {
              // Keep retrying until resolved
            }
          }, 3000);
        }
      };
      ws.onclose = () => {
        if (!pollTimer && !closed && !terminalHandled) {
          pollTimer = setInterval(async () => {
            try {
              const res = await fetchRetrainStatus(retrainJobId);
              if (!closed) {
                setRetrainStatus(res);
                handleTerminal(res);
              }
            } catch {
              // Ignore
            }
          }, 3000);
        }
      };
    } catch {
      pollTimer = setInterval(async () => {
        try {
          const res = await fetchRetrainStatus(retrainJobId);
          if (!closed) {
            setRetrainStatus(res);
            handleTerminal(res);
          }
        } catch {
          setRetrainJobId(null);
        }
      }, 2500);
    }

    return () => {
      closed = true;
      if (ws && ws.readyState < 2) ws.close();
      if (pollTimer) clearInterval(pollTimer);
    };
  }, [retrainJobId, refreshHistoryAndSystem]);

  useEffect(() => {
    if (typeof document === "undefined") return undefined;
    if (retrainJobId && retrainStatus) {
      const pct = retrainStatus.progress_pct ?? 10;
      const miouTxt =
        retrainStatus.val_miou != null ? ` • mIoU ${Math.round(Number(retrainStatus.val_miou) * 1000) / 10}%` : "";
      document.title = `[${pct}%${miouTxt}] Đang train U-Net — Tràm Chim`;
    } else {
      document.title = "NLCNPM23CS-28 — VQG Tràm Chim WebGIS";
    }
    return undefined;
  }, [retrainJobId, retrainStatus]);

  useEffect(() => {
    if (typeof window === "undefined" || typeof WebSocket === "undefined") return undefined;
    let closed = false;
    let ws = null;
    let pingTimer = null;
    let retryTimer = null;
    let attempt = 0;

    const connect = () => {
      if (closed) return;
      try {
        ws = new WebSocket(getSystemWebSocketUrl());
        ws.onopen = () => {
          attempt = 0;
          setWsRealtime((prev) => ({ ...prev, connected: true }));
          try {
            ws.send(JSON.stringify({ type: "ping", t: performance.now() }));
          } catch {
            // Ignore
          }
          pingTimer = setInterval(() => {
            if (ws && ws.readyState === WebSocket.OPEN) {
              try {
                ws.send(JSON.stringify({ type: "ping", t: performance.now() }));
              } catch {
                // Ignore
              }
            }
          }, 8000);
        };
        ws.onmessage = (evt) => {
          if (closed) return;
          try {
            const msg = JSON.parse(evt.data);
            if (msg.type === "pong" && typeof msg.t === "number") {
              const rtt = Math.max(1, Math.round(performance.now() - msg.t));
              setWsRealtime({ connected: true, rttMs: rtt });
            } else if (msg.system) {
              setSystemStatus(msg.system);
              if (msg.type === "event" && (msg.event === "task_done" || msg.event === "train_done")) {
                refreshHistoryAndSystem();
              }
            }
          } catch {
            // Ignore malformed WS frame
          }
        };
        const scheduleReconnect = () => {
          if (pingTimer) {
            clearInterval(pingTimer);
            pingTimer = null;
          }
          if (closed) return;
          setWsRealtime((prev) => ({ ...prev, connected: false }));
          const waitMs = Math.min(5000, 1000 * Math.pow(2, attempt));
          attempt += 1;
          retryTimer = setTimeout(connect, waitMs);
        };
        ws.onerror = () => {
          ws?.close();
        };
        ws.onclose = scheduleReconnect;
      } catch {
        setWsRealtime({ connected: false, rttMs: null });
      }
    };

    connect();
    return () => {
      closed = true;
      if (pingTimer) clearInterval(pingTimer);
      if (retryTimer) clearTimeout(retryTimer);
      if (ws && ws.readyState < 2) ws.close();
    };
  }, [refreshHistoryAndSystem]);

  useEffect(() => {
    if (!taskId) return undefined;
    let cancelled = false;
    let ws = null;
    let pollTimer = null;
    let terminalHandled = false;
    let transientErrors = 0;

    const handleTaskUpdate = async (data) => {
      if (cancelled || terminalHandled || !data) return;
      setProgressPct(data.progress_pct ?? 10);
      setProgressLabel(data.progress_label || data.status);
      setStatus(`Trạng thái: ${data.status}`);
      setStatusTone("running");

      if (data.status === "SUCCESS") {
        terminalHandled = true;
        if (pollTimer) {
          clearInterval(pollTimer);
          pollTimer = null;
        }
        setCompareData(null);
        setSummaryStats(data.summary_stats || null);
        setResultUrls({
          geojson: data.result_geojson_url,
          tiff: data.result_tiff_url,
          composite: data.result_composite_url || `/api/results/${data.task_id}/composite.tif`,
        });
        if (data.result_geojson_url) {
          const grassUrl = data.summary_stats?.grass_geojson_url || `/api/results/${data.task_id}/grass_density.geojson`;
          try {
            const [res, gRes] = await Promise.all([
              fetch(data.result_geojson_url),
              fetch(grassUrl).catch(() => null),
            ]);
            const [melData, grassData] = await Promise.all([
              res && res.ok ? res.json() : Promise.resolve(null),
              gRes && gRes.ok ? gRes.json() : Promise.resolve(null),
            ]);
            if (!cancelled) {
              setDensityGeojson(melData);
              setGrassDensityGeojson(grassData);
            }
          } catch {
            if (!cancelled) {
              setDensityGeojson(null);
              setGrassDensityGeojson(null);
            }
          }
        } else {
          setDensityGeojson(null);
          setGrassDensityGeojson(null);
        }
        if (cancelled) return;
        setFocusTrigger((n) => n + 1);
        setProgressPct(100);
        setProgressLabel("Hoàn tất");
        setStatus("Hoàn tất phân tích");
        setStatusTone("info");
        setIsLoading(false);
        setTaskId(null);
        refreshHistoryAndSystem();
      } else if (data.status === "FAILED") {
        terminalHandled = true;
        if (pollTimer) {
          clearInterval(pollTimer);
          pollTimer = null;
        }
        setStatus(`Lỗi: ${data.error_message || "Task failed"}`);
        setStatusTone("error");
        setIsLoading(false);
        setTaskId(null);
        refreshHistoryAndSystem();
      }
    };

    const startFallbackPoll = () => {
      if (pollTimer || cancelled || terminalHandled) return;
      pollTimer = setInterval(async () => {
        try {
          const data = await fetchTaskStatus(taskId);
          transientErrors = 0;
          await handleTaskUpdate(data);
        } catch (err) {
          transientErrors += 1;
          if (!cancelled && transientErrors >= 8) {
            clearInterval(pollTimer);
            pollTimer = null;
            setStatus(`Mất kết nối theo dõi tác vụ: ${err.message}`);
            setStatusTone("error");
            setIsLoading(false);
            setTaskId(null);
          }
        }
      }, 2000);
    };

    try {
      ws = new WebSocket(getTaskWebSocketUrl(taskId));
      ws.onmessage = (evt) => {
        if (cancelled) return;
        try {
          handleTaskUpdate(JSON.parse(evt.data));
        } catch {
          // Ignore malformed WS frame
        }
      };
      ws.onerror = startFallbackPoll;
      ws.onclose = startFallbackPoll;
    } catch {
      startFallbackPoll();
    }

    return () => {
      cancelled = true;
      if (ws && ws.readyState < 2) ws.close();
      if (pollTimer) clearInterval(pollTimer);
    };
  }, [taskId, refreshHistoryAndSystem]);

  const handleAnalyze = async () => {
    if (!startDate || !endDate || endDate < startDate) {
      setStatus("Ngày kết thúc phải lớn hơn hoặc bằng ngày bắt đầu.");
      setStatusTone("error");
      return;
    }
    setIsLoading(true);
    setCompareData(null);
    setSummaryStats(null);
    setResultUrls(null);
    setProgressPct(5);
    setProgressLabel("Đang gửi yêu cầu...");
    setStatus("Đang gửi yêu cầu phân tích...");
    setStatusTone("running");
    try {
      const res = await submitPrediction({
        aoiGeojson,
        startDate,
        endDate,
        modelMode,
        gridSizeM,
        smoothContours,
      });
      setTaskId(res.task_id);
      setActiveTaskId(res.task_id);
      setStatus(`Đã tạo task ${res.task_id.slice(0, 8)}... (${res.status})`);
      refreshHistoryAndSystem();
    } catch (err) {
      setStatus(`Không thể gửi yêu cầu: ${err.message}`);
      setStatusTone("error");
      setIsLoading(false);
    }
  };

  const pushUndoSnapshot = useCallback((snapshot) => {
    const nextStack = [...undoStackRef.current.slice(-29), snapshot];
    undoStackRef.current = nextStack;
    setUndoDepth(nextStack.length);
  }, []);

  const commitLabelFeatures = useCallback(
    (updaterOrNext) => {
      const cur = labelFeaturesRef.current;
      const next = typeof updaterOrNext === "function" ? updaterOrNext(cur) : updaterOrNext;
      pushUndoSnapshot(cur);
      labelFeaturesRef.current = next;
      setLabelFeatures(next);
      setMaskDirty(next.length > 0);
    },
    [pushUndoSnapshot]
  );

  const handleSelectLabelFeature = useCallback((nextId) => {
    setSelectedLabelId(nextId);
    if (!nextId || inspectTargetRef.current.featureId !== nextId) {
      inspectSeqRef.current += 1;
      inspectTargetRef.current = { kind: "probe", featureId: null };
      setInspectLoading(false);
      setInspectResult(null);
    }
  }, []);

  const handleUndoLabelAction = useCallback(() => {
    if (
      (drawTarget === "aoi" ||
        (drawTarget === "label" && (labelTool === "poly" || labelTool === "line"))) &&
      draftCoords.length > 0
    ) {
      setDraftCoords((prev) => prev.slice(0, -1));
      return;
    }
    if (undoStackRef.current.length === 0) return;
    const prevSnapshot = undoStackRef.current[undoStackRef.current.length - 1];
    undoStackRef.current = undoStackRef.current.slice(0, -1);
    setUndoDepth(undoStackRef.current.length);
    labelFeaturesRef.current = prevSnapshot;
    setLabelFeatures(prevSnapshot);
    if (prevSnapshot.length === 0) {
      setMaskDirty(false);
    }
    if (selectedLabelId && !prevSnapshot.some((f) => f.id === selectedLabelId)) {
      setSelectedLabelId(null);
    }
    if (inspectTargetRef.current.featureId && !prevSnapshot.some((f) => f.id === inspectTargetRef.current.featureId)) {
      inspectSeqRef.current += 1;
      inspectTargetRef.current = { kind: "probe", featureId: null };
      setInspectLoading(false);
      setInspectResult(null);
    }
    setLabelFeedback({ tone: "info", text: "Đã hoàn tác thao tác nhãn gần nhất (Z / Ctrl+Z)." });
  }, [drawTarget, labelTool, draftCoords.length, selectedLabelId]);

  const handleStartDrawing = () => {
    setDraftCoords([]);
    setViewMode("2d");
    setDrawTarget("aoi");
    setStatus("Đang vẽ AOI mới trên bản đồ...");
    setStatusTone("info");
  };

  const ensureS2RefMetaLoaded = useCallback(async () => {
    if (s2RefMeta) return s2RefMeta;
    if (s2MetaPromiseRef.current) return s2MetaPromiseRef.current;
    const req = (async () => {
      try {
        const meta = await fetchS2ReferenceMeta();
        setS2RefMeta(meta);
        // Preload only lightweight ~350 KB previews (never the 47.5 MB full PNGs when XYZ tiles exist)
        const lightUrls = meta?.false_tiles_url
          ? [meta?.false_preview_url, meta?.rgb_preview_url].filter(Boolean)
          : [meta?.false_url, meta?.rgb_url].filter(Boolean);
        lightUrls.forEach((url) => {
          const img = new window.Image();
          img.decoding = "async";
          img.src = url;
          img.decode?.().catch(() => {});
        });
        return meta;
      } catch (err) {
        setLabelFeedback({ tone: "error", text: `Chưa tải được ảnh Sentinel-2 2025: ${err.message}` });
        return null;
      } finally {
        s2MetaPromiseRef.current = null;
      }
    })();
    s2MetaPromiseRef.current = req;
    return req;
  }, [s2RefMeta]);

  const handleSelectS2Ref = useCallback(
    async (kind) => {
      setS2RefKind(kind);
      if (kind === "none") return;
      const meta = await ensureS2RefMetaLoaded();
      if (!meta) {
        setS2RefKind("none");
      }
    },
    [ensureS2RefMetaLoaded]
  );

  const stopPeekingRgb = useCallback(() => {
    if (peekCleanupRef.current) {
      peekCleanupRef.current();
      peekCleanupRef.current = null;
    }
    setIsPeekingRgb(false);
  }, []);

  const startPeekingRgb = useCallback(() => {
    ensureS2RefMetaLoaded();
    setIsPeekingRgb(true);
    if (!peekCleanupRef.current) {
      const release = () => stopPeekingRgb();
      window.addEventListener("pointerup", release);
      window.addEventListener("pointercancel", release);
      window.addEventListener("blur", release);
      peekCleanupRef.current = () => {
        window.removeEventListener("pointerup", release);
        window.removeEventListener("pointercancel", release);
        window.removeEventListener("blur", release);
      };
    }
  }, [ensureS2RefMetaLoaded, stopPeekingRgb]);

  useEffect(() => () => stopPeekingRgb(), [stopPeekingRgb]);

  const handleStartLabelDrawing = (toolOverride = null) => {
    const nextTool = typeof toolOverride === "string" ? toolOverride : labelTool || "rect";
    setDraftCoords([]);
    setViewMode("2d");
    setLabelTool(nextTool);
    setDrawTarget("label");
    setShowWebLabels(true);
    if (s2RefKind !== "false") {
      handleSelectS2Ref("false");
    }
    const meta = getLabelClassMeta(selectedLabelClass);
    const toolLabel = {
      rect: "Kéo khung chữ nhật",
      lasso: "Kéo tự do (Lasso)",
      poly: "Chấm đỉnh đa giác",
      line: `Vẽ Đường (buffer rộng ${lineBufferM * 2}m)`,
      wand: "Đũa thần 1-click",
      probe: "Soi màu nhận diện AI",
      cluster: `Chạm mồi màu K-Means (k=${clusterK})`,
      edit: "Chọn & kéo sửa đỉnh",
    }[nextTool];
    setStatus(`Mini QGIS (${toolLabel}) • B8-B4-B3: lớp ${meta.id} — ${meta.name}`);
    setStatusTone("info");
  };

  const handleAddDraftPoint = (coord) => {
    setDraftCoords((prev) => {
      const last = prev[prev.length - 1];
      if (last && Math.abs(last[0] - coord[0]) < 1e-6 && Math.abs(last[1] - coord[1]) < 1e-6) {
        return prev;
      }
      return [...prev, coord];
    });
  };

  const handleUndoDraftPoint = () => {
    setDraftCoords((prev) => prev.slice(0, -1));
  };

  const runFeatureInspect = useCallback(async (geometry, bufferM, selectedClassId, targetInfo) => {
    if (!geometry) return;
    const seq = (inspectSeqRef.current += 1);
    inspectTargetRef.current = targetInfo;
    setInspectLoading(true);
    try {
      const res = await inspectWebLabel({ geometry, bufferM, selectedClassId });
      if (seq === inspectSeqRef.current) {
        setInspectResult(res);
      }
    } catch {
      // Non-blocking diagnostic; keep labeling flow uninterrupted
    } finally {
      if (seq === inspectSeqRef.current) {
        setInspectLoading(false);
      }
    }
  }, []);

  const handleInspectFeature = useCallback(
    (feat) => {
      if (!feat?.geometry) return;
      const isLine = feat.geometry.type === "LineString";
      const buf = isLine ? Number(feat.properties?.buffer_m || 10) : null;
      const cid = Number(feat.properties?.class_id || 1);
      runFeatureInspect(feat.geometry, buf, cid, { kind: "feature", featureId: feat.id });
    },
    [runFeatureInspect]
  );

  const handleProbeColorClick = useCallback(
    (coord) => {
      const seq = (inspectSeqRef.current += 1);
      inspectTargetRef.current = { kind: "probe", featureId: null };
      setSelectedLabelId(null);
      setInspectLoading(true);
      inspectWebLabel({
        geometry: { type: "Point", coordinates: coord },
        bufferM: 15,
        selectedClassId: Number(selectedLabelClass),
      })
        .then((res) => {
          if (seq !== inspectSeqRef.current) return;
          const sugCid = Number(res?.suggested_class_id || res?.suggestions?.[0]?.class_id || 0);
          if (sugCid >= 1 && sugCid <= 4) {
            setSelectedLabelClass(sugCid);
            const sugMeta = getLabelClassMeta(sugCid);
            const topConf = res?.suggestions?.[0]?.confidence;
            setStatus(
              `AI gợi ý & tự chọn lớp ${sugCid}: ${sugMeta.name}${topConf != null ? ` (${topConf}%)` : ""} — bấm Xác nhận hoặc vẽ ngay.`
            );
          } else {
            setStatus(res.summary_vi || "Đã nhận diện phổ Sentinel-2");
          }
          setInspectResult(res);
          setStatusTone("info");
        })
        .catch((err) => {
          if (seq !== inspectSeqRef.current) return;
          setLabelFeedback({ tone: "error", text: `Lỗi soi phổ AI: ${err.message}` });
        })
        .finally(() => {
          if (seq === inspectSeqRef.current) {
            setInspectLoading(false);
          }
        });
    },
    [selectedLabelClass]
  );

  const handleCompleteLabelRing = useCallback(
    (ring, extraProps = {}) => {
      if (!Array.isArray(ring) || ring.length < 4) return false;
      const metrics = computePolygonMetrics(ring);
      if (metrics.areaM2 < MIN_LABEL_AREA_M2) {
        setLabelFeedback({
          tone: "error",
          text: `Từ chối Điểm ảnh lai: vùng vừa vẽ chỉ ${metrics.areaM2} m² (< ${MIN_LABEL_AREA_M2} m²). Hãy bỏ qua (lớp 0), khoanh lõi >= 400 m² hoặc dùng 'Đường' cho kênh/đê hẹp.`,
        });
        setStatusTone("error");
        setStatus(`Từ chối vùng ${metrics.areaM2} m² (Mixed Pixel)`);
        return false;
      }
      if (hasSelfIntersection(ring)) {
        setLabelFeedback({
          tone: "error",
          text: "Đa giác bị tự cắt cạnh — hãy vẽ lại đường bao không giao cắt.",
        });
        setStatus("Đa giác bị tự cắt cạnh");
        setStatusTone("error");
        return false;
      }
      const clsId = Number(selectedLabelClass);
      const meta = getLabelClassMeta(clsId);
      const newFeat = {
        id: `lbl-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        type: "Feature",
        properties: {
          class_id: clsId,
          area_m2: metrics.areaM2,
          source: extraProps.source || "manual",
        },
        geometry: { type: "Polygon", coordinates: [ring] },
      };
      commitLabelFeatures((prev) => [...prev, newFeat]);
      setSelectedLabelId(newFeat.id);
      const isSmallWarn = metrics.areaM2 < RECOMMENDED_MIN_AREA_M2;
      setLabelFeedback({
        tone: isSmallWarn ? "running" : "info",
        text: isSmallWarn
          ? `Đã thêm lớp ${meta.id} (${metrics.areaM2} m² < 400 m²): cẩn thận Điểm ảnh lai — ưu tiên khoanh lõi rộng hơn hoặc gán lớp 0.`
          : `Đã thêm nhãn lớp ${meta.id} (${meta.name}) • ${metrics.areaM2.toLocaleString()} m² (~${metrics.pixels10m} px).`,
      });
      setStatus(`Đã thêm lớp ${meta.id}: ${metrics.areaM2} m² (${metrics.pixels10m} px)`);
      setStatusTone("info");
      if (autoInspectEnabled) {
        runFeatureInspect(newFeat.geometry, null, clsId, { kind: "feature", featureId: newFeat.id });
      }
      return true;
    },
    [autoInspectEnabled, commitLabelFeatures, runFeatureInspect, selectedLabelClass]
  );

  const handleCompleteLabelLine = useCallback(
    (coords, extraProps = {}) => {
      if (!Array.isArray(coords) || coords.length < 2) return false;
      const lenM = computeLineLengthM(coords);
      if (lenM < 15) {
        setLabelFeedback({
          tone: "error",
          text: `Đoạn đường chỉ dài ${lenM}m (< 15m). Hãy chấm dọc theo lòng kênh/đê dài tối thiểu 15–20m.`,
        });
        return false;
      }
      const clsId = Number(selectedLabelClass);
      const meta = getLabelClassMeta(clsId);
      const areaM2 = Math.round(lenM * lineBufferM * 2);
      const newFeat = {
        id: `line-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        type: "Feature",
        properties: {
          class_id: clsId,
          buffer_m: lineBufferM,
          length_m: lenM,
          area_m2: areaM2,
          source: extraProps.source || "draw_line",
        },
        geometry: { type: "LineString", coordinates: coords },
      };
      commitLabelFeatures((prev) => [...prev, newFeat]);
      setSelectedLabelId(newFeat.id);
      setLabelFeedback({
        tone: "info",
        text: `Đã vẽ Đường lớp ${meta.id} (${meta.name}): dài ${lenM}m, tự đệm rộng ${lineBufferM * 2}m (~${areaM2.toLocaleString()} m²).`,
      });
      if (autoInspectEnabled) {
        runFeatureInspect(newFeat.geometry, lineBufferM, clsId, { kind: "feature", featureId: newFeat.id });
      }
      return true;
    },
    [autoInspectEnabled, commitLabelFeatures, lineBufferM, runFeatureInspect, selectedLabelClass]
  );

  const handleFinishDrawing = useCallback(() => {
    if (drawTarget === "label" && labelTool === "line") {
      if (draftCoords.length < 2) return;
      if (handleCompleteLabelLine(draftCoords, { source: "draw_line" })) {
        setDraftCoords([]);
      }
      return;
    }
    if (draftCoords.length < 3) return;
    if (hasSelfIntersection(draftCoords)) {
      setStatus("Đa giác bị tự cắt cạnh — bấm Hoàn tác để sửa đỉnh cuối trước khi chốt.");
      setStatusTone("error");
      return;
    }
    const ring = [...draftCoords, draftCoords[0]];
    if (drawTarget === "label") {
      if (handleCompleteLabelRing(ring, { source: "draw_poly" })) {
        setDraftCoords([]);
      }
      return;
    }

    const metrics = computePolygonMetrics(ring);
    if (metrics.areaM2 < 5000) {
      setStatus(`Vùng AOI quá nhỏ (${Math.round(metrics.areaM2)} m² < 0.5 ha). Hãy khoanh vùng tối thiểu 0.5 ha (~70×70m).`);
      setStatusTone("error");
      return;
    }
    setAoiGeojson({ type: "Polygon", coordinates: [ring] });
    setDraftCoords([]);
    setDrawTarget(null);
    setStatus(`Đã cập nhật AOI (${draftCoords.length} đỉnh • ${(metrics.areaM2 / 10000).toFixed(1)} ha)`);
    setStatusTone("info");
  }, [draftCoords, drawTarget, handleCompleteLabelLine, handleCompleteLabelRing, labelTool]);

  const handleCancelDrawing = () => {
    setDraftCoords([]);
    setSelectedLabelId(null);
    setDrawTarget(null);
    setStatus("Đã dừng chế độ vẽ");
    setStatusTone("info");
  };

  const handleSelectAoiPreset = (preset) => {
    setAoiGeojson(preset.geojson);
    setDraftCoords([]);
    setDrawTarget(null);
    setCompareData(null);
    setFocusTrigger((n) => n + 1);
    setStatus(`Đã chọn vùng: ${preset.label}`);
    setStatusTone("info");
  };

  const handleUploadAoiFile = async (file) => {
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      const poly = extractPolygonGeometry(parsed);
      if (!poly) {
        throw new Error("File không chứa GeoJSON Polygon hợp lệ.");
      }
      setAoiGeojson(poly);
      setCompareData(null);
      setFocusTrigger((n) => n + 1);
      setStatus(`Đã nạp AOI từ file ${file.name}`);
      setStatusTone("info");
    } catch (err) {
      setStatus(`Lỗi đọc file GeoJSON: ${err.message}`);
      setStatusTone("error");
    }
  };

  const handleSelectHistoryTask = async (item) => {
    setCompareData(null);
    if (item.status === "SUCCESS" && item.result_geojson_url) {
      await loadCompletedTask(item);
      return;
    }
    historyLoadSeqRef.current += 1;
    setActiveTaskId(item.task_id);
    if (item.aoi_geojson) setAoiGeojson(item.aoi_geojson);
    if (item.start_date) setStartDate(item.start_date);
    if (item.end_date) setEndDate(item.end_date);
    setSummaryStats(item.summary_stats || null);
    setResultUrls(null);
    if (item.status === "FAILED") {
      setDensityGeojson(null);
      setGrassDensityGeojson(null);
      setStatus(`Lỗi: ${item.error_message || "Task failed"}`);
      setStatusTone("error");
    } else {
      setTaskId(item.task_id);
      setIsLoading(true);
      setStatus(`Trạng thái: ${item.status}`);
      setStatusTone("running");
    }
  };

  const handleDeleteHistoryTask = async (idToDelete) => {
    try {
      await deleteTask(idToDelete);
      if (activeTaskId === idToDelete) {
        setActiveTaskId(null);
        setSummaryStats(null);
        setResultUrls(null);
        setDensityGeojson(null);
        setGrassDensityGeojson(null);
      }
      setCompareData((prev) =>
        prev?.base_task?.task_id === idToDelete || prev?.target_task?.task_id === idToDelete ? null : prev
      );
      setStatus("Đã xóa tác vụ khỏi lịch sử");
      setStatusTone("info");
      refreshHistoryAndSystem();
    } catch (err) {
      setStatus(`Không thể xóa tác vụ: ${err.message}`);
      setStatusTone("error");
    }
  };

  const handleCompareTasks = async (baseId, targetId) => {
    try {
      setStatus("Đang tính biến động giữa 2 kỳ...");
      setStatusTone("running");
      const result = await compareTasks(baseId, targetId);
      setCompareData(result);
      setFocusTrigger((n) => n + 1);
      setStatus(
        `So sánh ${result.base_task.start_date} → ${result.target_task.start_date} (${result.summary.total_cells} ô lưới)`
      );
      setStatusTone("info");
    } catch (err) {
      setStatus(`Lỗi so sánh: ${err.message}`);
      setStatusTone("error");
    }
  };

  const handleExportCsv = () => {
    if (!densityGeojson?.features?.length) return;
    const rows = [["cell_index", "melaleuca_pct", "density_class", "centroid_lon", "centroid_lat"]];
    densityGeojson.features.forEach((feat, idx) => {
      const ring = feat.geometry?.coordinates?.[0] || [];
      const count = Math.max(1, ring.length - 1);
      let sumLon = 0;
      let sumLat = 0;
      for (let i = 0; i < count; i += 1) {
        sumLon += ring[i]?.[0] || 0;
        sumLat += ring[i]?.[1] || 0;
      }
      rows.push([
        idx + 1,
        feat.properties?.melaleuca_pct ?? 0,
        `"${feat.properties?.density_class || ""}"`,
        (sumLon / count).toFixed(6),
        (sumLat / count).toFixed(6),
      ]);
    });
    const csv = `\uFEFF${rows.map((r) => r.join(",")).join("\n")}`;
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `tramchim_density_${startDate}_${endDate}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleCancelTask = async () => {
    if (!taskId) return;
    try {
      await cancelTask(taskId);
      setIsLoading(false);
      setTaskId(null);
      setProgressPct(0);
      setProgressLabel("");
      setStatus("Đã hủy tác vụ theo yêu cầu.");
      setStatusTone("info");
      refreshHistoryAndSystem();
    } catch (err) {
      setStatus(`Không hủy được tác vụ: ${err.message}`);
      setStatusTone("error");
    }
  };

  const handleDeleteLabelFeature = useCallback(
    (idToDelete) => {
      commitLabelFeatures((prev) => prev.filter((f) => f.id !== idToDelete));
      if (selectedLabelId === idToDelete) setSelectedLabelId(null);
      if (inspectTargetRef.current.featureId === idToDelete) {
        inspectSeqRef.current += 1;
        inspectTargetRef.current = { kind: "probe", featureId: null };
        setInspectLoading(false);
        setInspectResult(null);
      }
    },
    [commitLabelFeatures, selectedLabelId]
  );

  const handleChangeLabelFeatureClass = useCallback(
    (idToUpdate, newClassId) => {
      const cid = Number(newClassId);
      commitLabelFeatures((prev) =>
        prev.map((f) => (f.id === idToUpdate ? { ...f, properties: { ...f.properties, class_id: cid } } : f))
      );
      if (inspectTargetRef.current.kind === "feature" && inspectTargetRef.current.featureId === idToUpdate) {
        setInspectResult((prev) => {
          if (!prev?.suggestions?.length) return prev;
          const top1 = prev.suggestions[0];
          const top2 = prev.suggestions[1];
          const sel = prev.suggestions.find((s) => Number(s.class_id) === cid);
          const selConf = sel ? Number(sel.confidence) : 0;
          let nextVerdict = "uncertain";
          if (cid === Number(top1.class_id) && (!top2 || top1.confidence - top2.confidence >= 12)) {
            nextVerdict = "match";
          } else if (cid !== Number(top1.class_id) && top1.confidence - selConf >= 18) {
            nextVerdict = "mismatch";
          }
          return { ...prev, verdict: nextVerdict };
        });
      }
    },
    [commitLabelFeatures]
  );

  const handleChangeLineWidth = useCallback(
    (idToUpdate, nextRadiusM) => {
      const r = Number(nextRadiusM) || 5;
      commitLabelFeatures((prev) =>
        prev.map((f) => {
          if (f.id !== idToUpdate || f.geometry?.type !== "LineString") return f;
          const lenM = computeLineLengthM(f.geometry.coordinates);
          return {
            ...f,
            properties: { ...f.properties, buffer_m: r, length_m: lenM, area_m2: Math.round(lenM * r * 2) },
          };
        })
      );
    },
    [commitLabelFeatures]
  );

  const handleApplyInspectClass = useCallback(
    (classId) => {
      const cid = Number(classId);
      setSelectedLabelClass(cid);
      const target = inspectTargetRef.current;
      const fid = target.kind === "feature" ? target.featureId || selectedLabelId : null;
      if (fid) {
        handleChangeLabelFeatureClass(fid, cid);
        setInspectResult((prev) => (prev ? { ...prev, verdict: "match" } : null));
      } else {
        setInspectResult(null);
      }
      const meta = getLabelClassMeta(cid);
      setStatus(`Đã áp dụng gợi ý AI: lớp ${meta.id} — ${meta.name}`);
      setStatusTone("info");
    },
    [handleChangeLabelFeatureClass, selectedLabelId]
  );

  const handleBeginLabelEdit = useCallback(() => {
    pushUndoSnapshot(labelFeaturesRef.current);
  }, [pushUndoSnapshot]);

  const handleCloneLabelFeature = useCallback(
    (idToClone, dxM = 25, dyM = -25) => {
      const target = labelFeaturesRef.current.find((f) => f.id === idToClone);
      if (!target?.geometry) return null;
      const clonedGeom = shiftGeometryByMeters(target.geometry, dxM, dyM);
      const cloneId = `lbl-clone-${Date.now()}-${Math.floor(Math.random() * 1000)}`;
      const clonedFeat = {
        ...target,
        id: cloneId,
        properties: {
          ...(target.properties || {}),
          source: "clone",
        },
        geometry: clonedGeom,
      };
      commitLabelFeatures((prev) => [...prev, clonedFeat]);
      setSelectedLabelId(cloneId);
      setDrawTarget("label");
      setLabelTool("edit");
      setShowWebLabels(true);
      const meta = getLabelClassMeta(Number(clonedFeat.properties?.class_id || 1));
      setLabelFeedback({
        tone: "info",
        text: `Đã nhân bản vùng lớp ${meta.id} (${meta.name}). Dùng phím mũi tên (10m) hoặc kéo để căn vị trí mới.`,
      });
      return cloneId;
    },
    [commitLabelFeatures]
  );

  const handleUpdateLabelFeatureRing = useCallback((idToUpdate, nextCoords, geomType = "Polygon") => {
    setMaskDirty(true);
    setLabelFeatures((prev) =>
      prev.map((f) => {
        if (f.id !== idToUpdate) return f;
        if (geomType === "LineString" || f.geometry?.type === "LineString") {
          const lenM = computeLineLengthM(nextCoords);
          const buf = Number(f.properties?.buffer_m || 10);
          return {
            ...f,
            properties: { ...f.properties, length_m: lenM, area_m2: Math.round(lenM * buf * 2) },
            geometry: { type: "LineString", coordinates: nextCoords },
          };
        }
        const metrics = computePolygonMetrics(nextCoords);
        return {
          ...f,
          properties: { ...f.properties, area_m2: metrics.areaM2 },
          geometry: { type: "Polygon", coordinates: [nextCoords] },
        };
      })
    );
  }, []);

  const handleNudgeSelectedFeature = useCallback(
    (idToNudge, dxM, dyM, pushUndo = true) => {
      if (!idToNudge || (!dxM && !dyM)) return;
      const target = labelFeaturesRef.current.find((f) => f.id === idToNudge);
      if (!target?.geometry) return;
      const shiftedGeom = shiftGeometryByMeters(target.geometry, dxM, dyM);
      if (shiftedGeom.type === "Polygon" && shiftedGeom.coordinates?.[0]) {
        if (pushUndo) handleBeginLabelEdit();
        handleUpdateLabelFeatureRing(idToNudge, shiftedGeom.coordinates[0], "Polygon");
      } else if (shiftedGeom.type === "LineString" && shiftedGeom.coordinates) {
        if (pushUndo) handleBeginLabelEdit();
        handleUpdateLabelFeatureRing(idToNudge, shiftedGeom.coordinates, "LineString");
      }
    },
    [handleBeginLabelEdit, handleUpdateLabelFeatureRing]
  );

  const handleClearLabels = async () => {
    commitLabelFeatures([]);
    setMaskDirty(false);
    setSelectedLabelId(null);
    inspectSeqRef.current += 1;
    inspectTargetRef.current = { kind: "probe", featureId: null };
    setInspectLoading(false);
    setInspectResult(null);
    setLabelFeedback(null);
    setServerDiagnostics([]);
    try {
      await clearWebLabels();
      refreshTrainStats();
    } catch {
      // Ignore if backend unavailable
    }
  };

  const handleShrinkLabelCore = useCallback(
    (idToShrink) => {
      const target = labelFeaturesRef.current.find((f) => f.id === idToShrink);
      const ring = target?.geometry?.type === "Polygon" ? target.geometry.coordinates?.[0] : null;
      if (!ring) return;
      const res = shrinkPolygonToCore(ring, 10);
      if (!res) {
        setLabelFeedback({
          tone: "error",
          text: `Vùng nhãn quá nhỏ để thu lõi -10m (cần giữ ≥ ${RECOMMENDED_MIN_AREA_M2} m² và không tự cắt).`,
        });
        return;
      }
      handleBeginLabelEdit();
      handleUpdateLabelFeatureRing(idToShrink, res.ring, "Polygon");
      setLabelFeedback({
        tone: "info",
        text: `Đã thu gọn lõi -10m (còn ${res.areaM2} m²), loại bỏ pixel rìa pha tạp.`,
      });
    },
    [handleBeginLabelEdit, handleUpdateLabelFeatureRing]
  );

  const handleFocusCoord = useCallback((lngOrObj, latOrZoom, maybeZoom = 15.5) => {
    let rawLng = lngOrObj;
    let rawLat = latOrZoom;
    let z = maybeZoom;
    if (Array.isArray(lngOrObj)) {
      rawLng = lngOrObj[0];
      rawLat = lngOrObj[1];
      z = typeof latOrZoom === "number" ? latOrZoom : 15.5;
    } else if (lngOrObj && typeof lngOrObj === "object") {
      rawLng = lngOrObj.lng ?? lngOrObj.lon;
      rawLat = lngOrObj.lat;
      z = typeof latOrZoom === "number" ? latOrZoom : 15.5;
    }
    const x = Number(rawLng);
    const y = Number(rawLat);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return;
    setFlyToRequest({ lng: x, lat: y, zoom: z, ts: Date.now() });
  }, []);

  const handleFocusLabelFeature = useCallback(
    (feat) => {
      const center = getFeatureCenterLngLat(feat);
      if (center) {
        handleFocusCoord(center[0], center[1], 15.5);
      }
    },
    [handleFocusCoord]
  );

  const handleToggleActiveOverlay = useCallback(
    async (kind) => {
      if (kind === "none" || activeOverlayKind === kind) {
        setActiveOverlayKind("none");
        return;
      }
      setIsOverlayLoading(true);
      try {
        const res = await generateActiveOverlay({ bounds: mapBoundsRef.current });
        const stamp = Date.now();
        setActiveOverlay({
          predUrl: res.pred_url ? `${res.pred_url}?t=${stamp}` : null,
          uncertaintyUrl: res.uncertainty_url ? `${res.uncertainty_url}?t=${stamp}` : null,
          bounds: res.bounds,
          hotspots: res.hotspots || [],
          model: res.model,
          mean_confidence_pct: res.mean_confidence_pct,
          low_conf_share_pct: res.low_conf_share_pct,
        });
        setActiveOverlayKind(kind);
        setLabelFeedback({
          tone: "info",
          text:
            kind === "pred"
              ? `AI vừa soi khung nhìn 10m (${res.model}) — Độ tin cậy TB ${res.mean_confidence_pct}%.`
              : `Active Learning: ${res.low_conf_share_pct}% pixel ranh giới có margin thấp (${(res.hotspots || []).length} điểm nóng).`,
        });
      } catch (err) {
        setLabelFeedback({ tone: "error", text: `Lỗi soi AI khung nhìn: ${err.message}` });
      } finally {
        setIsOverlayLoading(false);
      }
    },
    [activeOverlayKind]
  );

  const handleRollbackModel = useCallback(async () => {
    setIsRollingBack(true);
    try {
      await rollbackModelCheckpoint();
      setActiveOverlay(null);
      setActiveOverlayKind("none");
      await refreshHistoryAndSystem();
      setLabelFeedback({
        tone: "info",
        text: "Đã hoàn nguyên trọng số U-Net + ONNX về bản sao lưu (.bak) trước đó.",
      });
    } catch (err) {
      setLabelFeedback({ tone: "error", text: `Lỗi hoàn nguyên model: ${err.message}` });
    } finally {
      setIsRollingBack(false);
    }
  }, [refreshHistoryAndSystem]);

  const handlePreflightCheck = useCallback(async () => {
    setIsPreflighting(true);
    try {
      const res = await preflightScenes({ aoiGeojson, startDate, endDate });
      setPreflightInfo(res);
    } catch (err) {
      setPreflightInfo({
        s2_scenes: 0,
        s1_scenes: 0,
        flood_season: false,
        recommendation: `Không kiểm tra được GEE: ${err.message}`,
      });
    } finally {
      setIsPreflighting(false);
    }
  }, [aoiGeojson, startDate, endDate]);

  useEffect(() => {
    setPreflightInfo(null);
  }, [aoiGeojson, startDate, endDate]);

  const handleClearAutoSeedLabels = () => {
    const manualOnly = labelFeaturesRef.current.filter((f) => {
      const src = f.properties?.source;
      return src !== "ai_prelabel" && src !== "kmeans_cluster";
    });
    const removed = labelFeaturesRef.current.length - manualOnly.length;
    if (removed === 0) return;
    commitLabelFeatures(manualOnly);
    setSelectedLabelId((prev) =>
      manualOnly.some((f) => f.id === prev) ? prev : null
    );
    if (
      inspectTargetRef.current.featureId &&
      !manualOnly.some((f) => f.id === inspectTargetRef.current.featureId)
    ) {
      inspectSeqRef.current += 1;
      inspectTargetRef.current = { kind: "probe", featureId: null };
      setInspectLoading(false);
      setInspectResult(null);
    }
    setLabelFeedback({
      tone: "info",
      text: `Đã xóa ${removed} đa giác mồi AI/K-Means, giữ nguyên ${manualOnly.length} đa giác bạn vẽ tay.`,
    });
  };

  const handleDeleteLabelBatch = useCallback(
    (idsToRemove) => {
      const idSet = new Set(idsToRemove || []);
      if (idSet.size === 0) return;
      const kept = labelFeaturesRef.current.filter((f) => !idSet.has(f.id));
      const removed = labelFeaturesRef.current.length - kept.length;
      if (removed === 0) return;
      commitLabelFeatures(kept);
      setSelectedLabelId((prev) => (prev && idSet.has(prev) ? null : prev));
      setServerDiagnostics([]);
      setLabelFeedback({
        tone: "info",
        text: `Đã xóa ${removed} vùng thuộc nhóm đang lọc (bấm Z / Ctrl+Z để hoàn tác).`,
      });
    },
    [commitLabelFeatures]
  );

  const handleSanitizeLabels = async () => {
    if (labelFeaturesRef.current.length === 0) return;
    setIsSanitizingLabels(true);
    setLabelFeedback({
      tone: "running",
      text: "Đang chuẩn hóa dữ liệu: sửa hình tự cắt, bỏ ngoài biên, khử trùng lặp & cắt chồng lấn khác lớp...",
    });
    try {
      const fc = {
        type: "FeatureCollection",
        features: labelFeaturesRef.current.map((f) => ({
          type: "Feature",
          properties: {
            class_id: Number(f.properties?.class_id || 1),
            ...(f.geometry?.type === "LineString" ? { buffer_m: Number(f.properties?.buffer_m || 10) } : {}),
            ...(f.properties?.source ? { source: f.properties.source } : {}),
          },
          geometry: f.geometry,
        })),
      };
      const res = await sanitizeWebLabels(fc);
      const cleaned = flattenLabelFeatures(res.geojson?.features || [], 1, "cln");
      commitLabelFeatures(cleaned);
      setSelectedLabelId(null);
      setServerDiagnostics([]);
      const notes = [];
      if (res.repaired_geometries > 0) notes.push(`sửa ${res.repaired_geometries} hình tự cắt`);
      if (res.resolved_overlaps > 0) notes.push(`cắt ${res.resolved_overlaps} chồng lấn khác lớp`);
      if (res.deduplicated_polygons > 0) notes.push(`gộp ${res.deduplicated_polygons} hình trùng`);
      if (res.dropped_small_polygons > 0) notes.push(`lọc ${res.dropped_small_polygons} rác < 400 m²`);
      if (res.dropped_out_of_bounds > 0) notes.push(`bỏ ${res.dropped_out_of_bounds} hình ngoài VQG`);
      if (res.normalized_classes > 0) notes.push(`chuẩn hóa ${res.normalized_classes} mã lớp`);
      setLabelFeedback({
        tone: "info",
        text:
          notes.length > 0
            ? `Đã chuẩn hóa (${res.features_before} → ${res.features_after} hình): ${notes.join(", ")}. Bấm Z nếu muốn hoàn tác.`
            : `Dữ liệu đã sạch chuẩn (${res.features_after} hình hợp lệ, không chồng lấn/trùng lặp).`,
      });
    } catch (err) {
      setLabelFeedback({ tone: "error", text: `Lỗi chuẩn hóa dữ liệu: ${err.message}` });
    } finally {
      setIsSanitizingLabels(false);
    }
  };

  const handleImportLabelsFile = async (file) => {
    try {
      const parsed = JSON.parse(await file.text());
      const list = Array.isArray(parsed?.features)
        ? parsed.features
        : parsed?.type === "Feature"
          ? [parsed]
          : [];
      const mappedCount = list.filter((f) => resolveImportedClassId(f?.properties, selectedLabelClass).normalized).length;
      const valid = flattenLabelFeatures(list, selectedLabelClass, "imp");
      if (valid.length === 0) throw new Error("Không tìm thấy đa giác Polygon hoặc Đường hợp lệ trong file.");
      commitLabelFeatures((prev) => [...prev, ...valid]);
      setShowWebLabels(true);
      setLabelFeedback({
        tone: "info",
        text: `Đã nạp & chuẩn hóa 2D ${valid.length} đa giác/đường từ ${file.name}${mappedCount > 0 ? ` (tự ánh xạ ${mappedCount} tên/mã lớp)` : ""}. Bấm 'Chuẩn hóa & Lọc sạch' nếu cần khử trùng/chồng lấn.`,
      });
    } catch (err) {
      setLabelFeedback({ tone: "error", text: `Lỗi đọc GeoJSON nhãn: ${err.message}` });
    }
  };

  const handleAiPrelabelViewport = async () => {
    setIsPrelabeling(true);
    setShowWebLabels(true);
    setLabelFeedback({ tone: "running", text: "AI U-Net đang dự đoán & khoanh vùng mẫu trong khung nhìn..." });
    try {
      const bounds = mapBoundsRef.current || [105.51, 10.68, 105.59, 10.74];
      const res = await prelabelViewport({ bounds, minAreaM2: 400, maxFeatures: 20 });
      const returned = Array.isArray(res?.features) ? res.features : [];
      if (returned.length === 0) {
        setLabelFeedback({
          tone: "running",
          text: "Không tìm thấy mảng gọn (400 m²–12 ha) ở giữa khung xem. Hãy zoom gần vùng cần gán nhãn hoặc dùng K-Means.",
        });
        return;
      }
      commitLabelFeatures((prev) => [...prev, ...returned]);
      setDrawTarget("label");
      setLabelTool("edit");
      handleSelectLabelFeature(returned[0]?.id || null);
      const summary = Object.entries(res.class_counts || {})
        .map(([k, v]) => `${k}: ${v}`)
        .join(" • ");
      setLabelFeedback({
        tone: "info",
        text: `AI tạo ${returned.length} đa giác mồi ở tâm vùng xem. Click đa giác bất kỳ để đổi lớp ngay trên bản đồ hoặc bấm "Xóa mồi AI". (${summary})`,
      });
    } catch (err) {
      setLabelFeedback({ tone: "error", text: `Lỗi AI gán nhãn mồi: ${err.message}` });
    } finally {
      setIsPrelabeling(false);
    }
  };

  const handleClusterBoxComplete = useCallback(
    async (bounds) => {
      if (isClustering) return;
      setIsClustering(true);
      setShowWebLabels(true);
      setLabelFeedback({
        tone: "running",
        text: `Đang phân cụm màu K-Means (k=${clusterK}) trên [B8, B4, B3]...`,
      });
      try {
        const res = await autoClusterBox({
          bounds,
          nClusters: clusterK,
          minAreaM2: 400,
          maxFeatures: 25,
        });
        const returned = Array.isArray(res?.features) ? res.features : [];
        if (returned.length === 0) {
          setLabelFeedback({
            tone: "running",
            text: "Không tìm thấy mảng cụm màu >= 400 m² trong khung vừa kéo. Hãy khoanh khung rộng hơn.",
          });
          return;
        }
        commitLabelFeatures((prev) => [...prev, ...returned]);
        setDrawTarget("label");
        setLabelTool("edit");
        handleSelectLabelFeature(returned[0]?.id || null);
        const summary = Object.entries(res.class_counts || {})
          .map(([k, v]) => `${k}: ${v}`)
          .join(" • ");
        setLabelFeedback({
          tone: "info",
          text: `K-Means bóc tách ${returned.length} đa giác. Click chọn đa giác để đổi lớp 1–4 ngay trên thanh nổi phía trên bản đồ. (${summary})`,
        });
      } catch (err) {
        setLabelFeedback({ tone: "error", text: `Lỗi phân cụm K-Means: ${err.message}` });
      } finally {
        setIsClustering(false);
      }
    },
    [clusterK, commitLabelFeatures, isClustering]
  );

  const handleMagicWandClick = useCallback(
    async (coord) => {
      if (isWandLoading) return;
      setIsWandLoading(true);
      const meta = getLabelClassMeta(selectedLabelClass);
      setLabelFeedback({
        tone: "running",
        text: `Đũa thần đang tách vùng phổ lớp ${meta.id} (${meta.name})...`,
      });
      try {
        const res = await magicWandLabel({
          lng: coord[0],
          lat: coord[1],
          classId: Number(selectedLabelClass),
          tolerance: wandTolerance,
          minAreaM2: MIN_LABEL_AREA_M2,
        });
        const rawFeat = res?.feature || (res?.type === "Feature" ? res : null);
        if (!rawFeat?.geometry) throw new Error("Không tạo được đa giác từ Đũa thần.");
        const feat = rawFeat.id ? rawFeat : { ...rawFeat, id: `wand-${Date.now()}-${Math.random().toString(36).slice(2, 6)}` };
        const areaM2 = res?.area_m2 ?? feat.properties?.area_m2 ?? computeFeatureAreaM2(feat);
        const meanNdvi = res?.mean_ndvi ?? feat.properties?.mean_ndvi;
        commitLabelFeatures((prev) => [...prev, feat]);
        handleSelectLabelFeature(feat.id);
        setShowWebLabels(true);
        setLabelFeedback({
          tone: "info",
          text: `Đũa thần: Đã tạo vùng lớp ${meta.id} (${meta.name}) • ${areaM2} m²${meanNdvi != null ? ` (NDVI ${meanNdvi})` : ""}. Click điểm khác để tiếp tục.`,
        });
        if (autoInspectEnabled) {
          runFeatureInspect(feat.geometry, null, Number(selectedLabelClass), { kind: "feature", featureId: feat.id });
        }
      } catch (err) {
        setLabelFeedback({ tone: "error", text: `Đũa thần: ${err.message}` });
      } finally {
        setIsWandLoading(false);
      }
    },
    [autoInspectEnabled, commitLabelFeatures, handleSelectLabelFeature, isWandLoading, runFeatureInspect, selectedLabelClass, wandTolerance]
  );

  useEffect(() => {
    const isEditableTag = (target) => {
      const tag = target?.tagName;
      return (
        tag === "TEXTAREA" ||
        tag === "SELECT" ||
        (tag === "INPUT" && !["checkbox", "radio", "range", "button"].includes(target.type))
      );
    };
    const onKeyDown = (e) => {
      if (isEditableTag(e.target)) return;
      const tag = e.target?.tagName;

      // Always keep Space from scrolling page or accidentally re-clicking focused toolbar buttons while drawing/labeling
      if (e.key === " " || e.code === "Space") {
        if (!e.repeat) spacePanUsedRef.current = false;
        if (activeTab === "labeling" || isDrawing || tag !== "BUTTON") {
          e.preventDefault();
        }
        return;
      }

      if (tag === "BUTTON" && e.key === "Enter") return;
      if (activeTab !== "labeling" && drawTarget !== "label" && drawTarget !== "aoi") return;

      if (e.key.toLowerCase() === "z" && !e.altKey && (!e.shiftKey || e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        handleUndoLabelAction();
        return;
      }

      if (
        ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key) &&
        drawTarget === "label" &&
        labelTool === "edit" &&
        selectedLabelId &&
        draftCoords.length === 0 &&
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey
      ) {
        e.preventDefault();
        const step = e.shiftKey ? 50 : 10;
        const dxM = e.key === "ArrowLeft" ? -step : e.key === "ArrowRight" ? step : 0;
        const dyM = e.key === "ArrowUp" ? step : e.key === "ArrowDown" ? -step : 0;
        handleNudgeSelectedFeature(selectedLabelId, dxM, dyM, !e.repeat);
        return;
      }

      if (/^[1-4]$/.test(e.key) && !e.ctrlKey && !e.metaKey && !e.altKey) {
        const clsId = Number(e.key);
        if (isReviewingDisagreement && disagreementQueue[disagreementIdx]) {
          e.preventDefault();
          handleConfirmDisagreementClass(clsId);
          return;
        }
        const meta = getLabelClassMeta(clsId);
        setSelectedLabelClass(clsId);
        if (drawTarget === "label" && labelTool === "edit" && selectedLabelId) {
          handleChangeLabelFeatureClass(selectedLabelId, clsId);
          setStatus(`Đổi đa giác đang chọn sang lớp ${meta.id}: ${meta.name}`);
        } else {
          setStatus(`Phím tắt: Chọn lớp ${meta.id} — ${meta.name}`);
        }
        setStatusTone("info");
        return;
      }

      if (e.key.toLowerCase() === "w" && !e.ctrlKey && !e.metaKey && !e.altKey) {
        e.preventDefault();
        handleStartLabelDrawing("wand");
        return;
      }

      if (e.key.toLowerCase() === "p" && !e.ctrlKey && !e.metaKey && !e.altKey) {
        e.preventDefault();
        handleStartLabelDrawing("poly");
        return;
      }

      if (e.key === "Enter") {
        const minPts = drawTarget === "label" && labelTool === "line" ? 2 : 3;
        if (
          (drawTarget === "aoi" || (drawTarget === "label" && (labelTool === "poly" || labelTool === "line"))) &&
          draftCoords.length >= minPts
        ) {
          e.preventDefault();
          handleFinishDrawing();
        } else if (activeTab === "labeling" && labelFeatures.length > 0 && !isSavingLabels) {
          e.preventDefault();
          handleSaveLabelsToBackend();
        }
        return;
      }

      if (e.key === "Escape") {
        if (isReviewingDisagreement) {
          handleStopDisagreementReview();
        } else if (showLabelGuide) {
          setShowLabelGuide(false);
        } else if (draftCoords.length > 0) {
          setDraftCoords([]);
        } else if (selectedLabelId) {
          setSelectedLabelId(null);
        } else if (isDrawing) {
          setDrawTarget(null);
          setStatus("Đã tạm dừng chế độ vẽ (nhấn công cụ để vẽ tiếp)");
          setStatusTone("info");
        }
        return;
      }

      if (e.key.toLowerCase() === "r" && !e.ctrlKey && !e.metaKey && !e.altKey) {
        if (!e.repeat) startPeekingRgb();
        return;
      }

      if (e.key.toLowerCase() === "h" && !e.ctrlKey && !e.metaKey && !e.altKey) {
        setShowWebLabels((v) => !v);
        return;
      }

      if ((e.key === "Delete" || e.key === "Backspace") && selectedLabelId && draftCoords.length === 0) {
        e.preventDefault();
        handleDeleteLabelFeature(selectedLabelId);
      }
    };
    const onKeyUp = (e) => {
      if (e.key.toLowerCase() === "r") {
        stopPeekingRgb();
        return;
      }
      if ((e.key === " " || e.code === "Space") && !isEditableTag(e.target)) {
        const usedPan = spacePanUsedRef.current;
        spacePanUsedRef.current = false;
        if (!usedPan) {
          const minPts = drawTarget === "label" && labelTool === "line" ? 2 : 3;
          if (
            (drawTarget === "aoi" || (drawTarget === "label" && (labelTool === "poly" || labelTool === "line"))) &&
            draftCoords.length >= minPts
          ) {
            handleFinishDrawing();
          }
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", stopPeekingRgb);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", stopPeekingRgb);
    };
  }, [
    activeTab,
    drawTarget,
    labelTool,
    draftCoords.length,
    selectedLabelId,
    isDrawing,
    showLabelGuide,
    isReviewingDisagreement,
    disagreementQueue,
    disagreementIdx,
    handleUndoLabelAction,
    handleFinishDrawing,
    handleChangeLabelFeatureClass,
    handleDeleteLabelFeature,
    handleNudgeSelectedFeature,
    startPeekingRgb,
    stopPeekingRgb,
  ]);

  const buildCleanLabelFc = () => ({
    type: "FeatureCollection",
    features: labelFeatures.map((f) => ({
      type: "Feature",
      properties: {
        class_id: Number(f.properties?.class_id || 1),
        ...(f.geometry?.type === "LineString"
          ? { buffer_m: Number(f.properties?.buffer_m || 10) }
          : {}),
      },
      geometry: f.geometry,
    })),
  });

  const handleExportLabelsGeojson = () => {
    const fc = buildCleanLabelFc();
    const blob = new Blob([JSON.stringify(fc, null, 2)], { type: "application/geo+json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "labels.geojson";
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleSaveLabelsToBackend = async () => {
    if (labelFeatures.length === 0) {
      setLabelFeedback({ tone: "error", text: "Vui lòng vẽ ít nhất 1 đa giác hoặc đường trước khi lưu." });
      return false;
    }
    setIsSavingLabels(true);
    setLabelFeedback({ tone: "running", text: "Đang lưu PostGIS, co viền 1px (>=40m) & rasterize mask 10m..." });
    try {
      const fc = buildCleanLabelFc();
      const res = await saveManualPolygons(fc);
      setMaskDirty(false);
      if (res.per_class) setBlockStatsByClass(res.per_class);
      if (res.labeled_blocks) setLabeledBlocksGeojson(res.labeled_blocks);
      refreshTrainStats();

      const clsSummary = Object.values(res.per_class || {})
        .map((c) => `${c.name}: ${c.polygons}v/${c.blocks_1km}k`)
        .join(" • ");
      const rast = res.rasterize || {};
      const erodedNote = rast.eroded_polygons > 0 ? ` (co viền ${rast.eroded_polygons} vùng)` : "";
      setLabelFeedback({
        tone: rast.tiles_written === 0 ? "running" : "info",
        text: `Đã lưu PostGIS & ép mask (${res.polygons} vùng${erodedNote} → ${rast.tiles_written || 0} patch train). ${clsSummary}`,
      });
      return true;
    } catch (err) {
      setLabelFeedback({ tone: "error", text: `Lỗi lưu nhãn: ${err.message}` });
      return false;
    } finally {
      setIsSavingLabels(false);
    }
  };

  const handleNextActiveSuggestion = async () => {
    setIsLoadingSuggestions(true);
    try {
      let list = activeSuggestions;
      let idx = activeSuggestionIdx;
      if (!list || list.length === 0) {
        const res = await fetchActiveSuggestions(25);
        list = res?.suggestions || [];
        setActiveSuggestions(list);
        idx = 0;
      }
      if (!list.length) {
        const msg = `Không còn ô ${gridSizeM}×${gridSizeM}m nào chưa gán nhãn có độ bất định cao.`;
        setStatus(msg);
        setStatusTone("info");
        setLabelFeedback({ tone: "info", text: msg });
        return;
      }
      const target = list[idx % list.length];
      setActiveSuggestionIdx((idx + 1) % list.length);
      handleFocusCoord(target.lng, target.lat, 14.5);
      const msg = `Gợi ý #${(idx % list.length) + 1}/${list.length} (${target.zone}, khối ${target.block_id}, entropy=${target.entropy}) — hãy chấm nhãn vùng này!`;
      setStatus(msg);
      setStatusTone("info");
      setLabelFeedback({ tone: "info", text: msg });
    } catch (err) {
      setLabelFeedback({ tone: "error", text: `Lỗi tải điểm gợi ý: ${err.message}` });
    } finally {
      setIsLoadingSuggestions(false);
    }
  };

  const handleFindClassHotspot = async () => {
    const cid = Number(selectedLabelClass) || 4;
    setIsLoadingSuggestions(true);
    try {
      let entry = classHotspots[cid];
      if (!entry || !entry.list?.length) {
        const res = await fetchClassSuggestions(cid, 12);
        entry = { list: res?.suggestions || [], idx: 0 };
      }
      if (!entry.list.length) {
        const msg = `Không tìm thấy vùng nổi bật rõ cho lớp ${cid}.`;
        setStatus(msg);
        setStatusTone("info");
        setLabelFeedback({ tone: "info", text: msg });
        return;
      }
      const curIdx = entry.idx % entry.list.length;
      const target = entry.list[curIdx];
      setClassHotspots((prev) => ({
        ...prev,
        [cid]: { list: entry.list, idx: (curIdx + 1) % entry.list.length },
      }));
      handleFocusCoord(target.lng, target.lat, 15.5);
      const msg = `Đã bay tới điểm mẫu Lớp ${cid} (${target.class_name}) #${curIdx + 1}/${entry.list.length} (khối ${target.block_id}) — giữ R soi RGB hoặc bấm W Đũa thần / Vẽ Đường!`;
      setStatus(msg);
      setStatusTone("info");
      setLabelFeedback({ tone: "info", text: msg });
    } catch (err) {
      setLabelFeedback({ tone: "error", text: `Lỗi tìm mẫu lớp ${cid}: ${err.message}` });
    } finally {
      setIsLoadingSuggestions(false);
    }
  };

  const activeReviewFeature = useMemo(() => {
    if (!isReviewingDisagreement || !disagreementQueue[disagreementIdx]) return null;
    const item = disagreementQueue[disagreementIdx];
    return {
      type: "FeatureCollection",
      features: [
        {
          type: "Feature",
          id: item.id,
          geometry: item.geometry,
          properties: {
            sid: item.sid,
            gbdt_class: item.gbdt_class,
            unet_class: item.unet_class,
          },
        },
      ],
    };
  }, [isReviewingDisagreement, disagreementQueue, disagreementIdx]);

  const handleStartDisagreementReview = async () => {
    setIsLoadingDisagreement(true);
    try {
      const res = await fetchDisagreementSuperpixels(30);
      const items = res?.items || [];
      if (!items.length) {
        setStatus("Không còn mảng bất đồng nào chưa gán nhãn.");
        setStatusTone("info");
        setIsReviewingDisagreement(false);
        return;
      }
      setDisagreementQueue(items);
      setDisagreementIdx(0);
      setIsReviewingDisagreement(true);
      setDrawTarget(null);
      if (s2RefKind === "none") handleSelectS2Ref("false");
      handleFocusCoord(items[0].lng, items[0].lat, 16.0);
      const msg = `Bắt đầu duyệt ${items.length} mảng AI phân vân — bấm phím 1..4 hoặc click lớp để chốt 1-click!`;
      setStatus(msg);
      setStatusTone("info");
      setLabelFeedback({ tone: "info", text: msg });
    } catch (err) {
      setLabelFeedback({ tone: "error", text: `Lỗi tải mảng bất đồng: ${err.message}` });
    } finally {
      setIsLoadingDisagreement(false);
    }
  };

  const handleConfirmDisagreementClass = (clsId) => {
    const item = disagreementQueue[disagreementIdx];
    if (!item) return;
    const meta = getLabelClassMeta(clsId);
    const newFeat = {
      type: "Feature",
      id: `disagree_${item.sid}_${Date.now()}`,
      geometry: item.geometry,
      properties: {
        class_id: clsId,
        class_name: meta.name,
        source: "ai_disagreement_1click",
        sid: item.sid,
      },
    };
    pushUndoSnapshot(labelFeaturesRef.current);
    setLabelFeatures((prev) => [...prev, newFeat]);
    setMaskDirty(true);

    const nextIdx = disagreementIdx + 1;
    if (nextIdx < disagreementQueue.length) {
      setDisagreementIdx(nextIdx);
      const nxt = disagreementQueue[nextIdx];
      handleFocusCoord(nxt.lng, nxt.lat, 16.0);
      setStatus(`Đã chốt Lớp ${clsId} (${meta.name}) • Mảng #${nextIdx + 1}/${disagreementQueue.length}`);
    } else {
      setIsReviewingDisagreement(false);
      setStatus(`Hoàn thành duyệt tất cả ${disagreementQueue.length} mảng phân vân! Hãy bấm Lưu & Ép Mask AI.`);
    }
    setStatusTone("info");
  };

  const handleSkipDisagreement = () => {
    const nextIdx = disagreementIdx + 1;
    if (nextIdx < disagreementQueue.length) {
      setDisagreementIdx(nextIdx);
      const nxt = disagreementQueue[nextIdx];
      handleFocusCoord(nxt.lng, nxt.lat, 16.0);
    } else {
      setIsReviewingDisagreement(false);
      setStatus("Đã duyệt hết danh sách mảng phân vân.");
    }
  };

  const handleStopDisagreementReview = () => {
    setIsReviewingDisagreement(false);
    setStatus("Đã thoát chế độ duyệt mảng phân vân.");
    setStatusTone("info");
  };

  const handleTriggerFastManualTrain = async () => {
    try {
      if (maskDirty && labelFeaturesRef.current.length > 0) {
        setLabelFeedback({ tone: "running", text: "Đang lưu & ép mask nhãn tay trước khi train nhanh..." });
        const saved = await handleSaveLabelsToBackend();
        if (!saved) return;
      }
      const res = await startFastManualTrain(25, trainEncoder);
      setRetrainJobId(res.job_id);
      setRetrainStatus({
        job_id: res.job_id,
        status: "RUNNING",
        label: "Đang train nhanh 4 lớp (RF/LightGBM ~15s + U-Net 2025)...",
        progress_pct: 5,
        history: [],
      });
      setLabelFeedback({
        tone: "running",
        text: `Đang chạy Train nhanh 4 lớp trên nhãn tay & xuất mật độ ${gridSizeM}×${gridSizeM}m...`,
      });
    } catch (err) {
      setLabelFeedback({ tone: "error", text: `Không khởi chạy được train nhanh: ${err.message}` });
    }
  };

  const handleTriggerRetrain = async () => {
    try {
      if (!maskDirty && labelFeaturesRef.current.length === 0 && (!trainStats || Number(trainStats.patches || 0) === 0)) {
        setLabelFeedback({
          tone: "error",
          text: "Chưa có mẫu nhãn nào để học: Bước 1 hãy chọn lớp (1..4) và vẽ ít nhất 10 vùng lõi/lớp trên bản đồ → Bước 2 bấm Lưu & Ép Mask AI.",
        });
        return;
      }
      if (maskDirty && labelFeaturesRef.current.length > 0) {
        setLabelFeedback({ tone: "running", text: "Phát hiện nhãn chưa lưu — đang tự động Ép Mask AI trước khi huấn luyện..." });
        const saved = await handleSaveLabelsToBackend();
        if (!saved) return;
      }
      const res = await startRetrainUnet(trainEpochs, trainEncoder);
      setRetrainJobId(res.job_id);
      setRetrainStatus({
        job_id: res.job_id,
        status: "PENDING",
        progress_pct: 10,
        label: "Đang mở luồng WebSocket & khởi tạo GPU...",
        history: [],
      });
      setLabelFeedback({ tone: "running", text: "Đang kết nối luồng huấn luyện trực tiếp (Focal+Tversky + ONNX)..." });
    } catch (err) {
      setLabelFeedback({ tone: "error", text: `Không thể huấn luyện: ${err.message}` });
    }
  };

  const handleCancelRetrain = async () => {
    if (!retrainJobId) return;
    try {
      await cancelRetrainUnet(retrainJobId);
      setRetrainStatus((prev) => ({
        ...(prev || {}),
        status: "STOPPING",
        label: "Đã gửi Kill Switch — đang giữ trọng số tốt nhất...",
      }));
    } catch (err) {
      setLabelFeedback({ tone: "error", text: `Lỗi dừng huấn luyện: ${err.message}` });
    }
  };

  const effectiveS2RefKind = isPeekingRgb ? "rgb" : s2RefKind;
  const labelGeojson = useMemo(
    () => ({
      type: "FeatureCollection",
      features: labelFeatures,
    }),
    [labelFeatures]
  );
  const crossClassOverlaps = useMemo(() => findCrossClassOverlaps(labelFeatures), [labelFeatures]);
  const polygonDiagnostics = useMemo(() => {
    const srvByIdx = new Map();
    if (Array.isArray(serverDiagnostics)) {
      serverDiagnostics.forEach((d) => {
        if (d?.index != null && Array.isArray(d.warnings) && d.warnings.length > 0) {
          srvByIdx.set(Number(d.index), d.warnings);
        }
      });
    }
    const map = new Map();
    labelFeatures.forEach((f, idx) => {
      const isLine = f.geometry?.type === "LineString";
      const cid = Number(f.properties?.class_id || 1);
      const ring = isLine ? f.geometry?.coordinates : f.geometry?.coordinates?.[0];
      const areaM2 = computeFeatureAreaM2(f);
      const isSmall = !isLine && cid !== 7 && areaM2 < MIN_LABEL_AREA_M2;
      const isThinOrEdge = !isLine && areaM2 < RECOMMENDED_MIN_AREA_M2;
      const selfInt = !isLine && Array.isArray(ring) && hasSelfIntersection(ring);
      const isOverlap = Boolean(f.id && crossClassOverlaps.conflictIds?.has(f.id));
      const srvWarns = srvByIdx.get(idx + 1) || [];
      const issues = [];
      if (selfInt) issues.push("Tự cắt nhau");
      if (isSmall) issues.push(`< ${MIN_LABEL_AREA_M2} m² (bị lọc)`);
      else if (isThinOrEdge) issues.push(`< ${RECOMMENDED_MIN_AREA_M2} m² (dễ dính biên)`);
      if (isOverlap) issues.push("Chồng lấn lớp khác");
      srvWarns.forEach((w) => issues.push(w));
      map.set(f.id, {
        hasError: selfInt || isSmall || isOverlap || srvWarns.length > 0,
        hasWarn: isThinOrEdge && !isSmall && !selfInt && !isOverlap && srvWarns.length === 0,
        issues,
      });
    });
    return map;
  }, [labelFeatures, crossClassOverlaps, serverDiagnostics]);
  const handleBoundsChange = useCallback((b) => {
    mapBoundsRef.current = b;
  }, []);
  const handleDismissInspect = useCallback(() => {
    inspectSeqRef.current += 1;
    inspectTargetRef.current = { kind: "probe", featureId: null };
    setInspectLoading(false);
    setInspectResult(null);
  }, []);
  const handleDeselectLabel = useCallback(() => handleSelectLabelFeature(null), [handleSelectLabelFeature]);
  const handleSwitchSatellite = useCallback(() => setBasemap("satellite"), []);
  const handleOpenLabelGuide = useCallback(() => setShowLabelGuide(true), []);
  const handleClearCompare = useCallback(() => setCompareData(null), []);
  const handleSpacePanActivity = useCallback(() => {
    spacePanUsedRef.current = true;
  }, []);
  const handlePickLabelClass = useCallback(
    (cid) => {
      setSelectedLabelClass(cid);
      if (selectedLabelId && labelTool === "edit") {
        handleChangeLabelFeatureClass(selectedLabelId, cid);
      } else if (selectedLabelId) {
        handleSelectLabelFeature(null);
      }
    },
    [selectedLabelId, labelTool, handleChangeLabelFeatureClass, handleSelectLabelFeature]
  );
  const activeFalseUrl = s2Season === "flood" ? (s2RefMeta?.flood_false_url || s2RefMeta?.false_url || null) : (s2RefMeta?.false_url || null);
  const activeSwirUrl = s2Season === "flood" ? (s2RefMeta?.flood_swir_url || s2RefMeta?.swir_url || null) : (s2RefMeta?.swir_url || null);
  const activeRgbUrl = s2Season === "flood" ? (s2RefMeta?.flood_rgb_url || s2RefMeta?.rgb_url || null) : (s2RefMeta?.rgb_url || null);
  const activeFalseTilesUrl =
    s2Season === "flood"
      ? (s2RefMeta?.flood_false_tiles_url || s2RefMeta?.false_tiles_url || null)
      : (s2RefMeta?.false_tiles_url || null);
  const activeRgbTilesUrl =
    s2Season === "flood"
      ? (s2RefMeta?.flood_rgb_tiles_url || s2RefMeta?.rgb_tiles_url || null)
      : (s2RefMeta?.rgb_tiles_url || null);
  const activeFalsePreviewUrl =
    s2Season === "flood"
      ? (s2RefMeta?.flood_false_preview_url || s2RefMeta?.false_preview_url || null)
      : (s2RefMeta?.false_preview_url || null);
  const activeRgbPreviewUrl =
    s2Season === "flood"
      ? (s2RefMeta?.flood_rgb_preview_url || s2RefMeta?.rgb_preview_url || null)
      : (s2RefMeta?.rgb_preview_url || null);

  const matchingCachedTask = useMemo(() => {
    const bboxKey = (geom) => {
      if (!geom?.coordinates) return "";
      let w = Infinity;
      let s = Infinity;
      let e = -Infinity;
      let n = -Infinity;
      const walk = (arr) => {
        if (!Array.isArray(arr)) return;
        if (typeof arr[0] === "number" && typeof arr[1] === "number") {
          w = Math.min(w, arr[0]);
          e = Math.max(e, arr[0]);
          s = Math.min(s, arr[1]);
          n = Math.max(n, arr[1]);
        } else {
          arr.forEach(walk);
        }
      };
      walk(geom.coordinates);
      return Number.isFinite(w) ? `${w.toFixed(3)},${s.toFixed(3)},${e.toFixed(3)},${n.toFixed(3)}` : "";
    };
    const curKey = bboxKey(aoiGeojson);
    const curGrid = Number(gridSizeM || 50);
    return (
      history.find((item) => {
        if (item.status !== "SUCCESS" || !item.result_geojson_url) return false;
        if (item.start_date !== startDate || item.end_date !== endDate) return false;
        const itemGrid = Number(item.summary_stats?.grid_size_m || 50);
        if (itemGrid !== curGrid) return false;
        if (item.aoi_geojson && curKey) {
          return bboxKey(item.aoi_geojson) === curKey;
        }
        return true;
      }) || null
    );
  }, [history, startDate, endDate, gridSizeM, aoiGeojson]);

  const handleLoadCachedTask = useCallback(
    (item) => {
      if (!item) return;
      setCompareData(null);
      loadCompletedTask(item, { preserveAoi: true });
    },
    [loadCompletedTask]
  );
  const s2RefOverlayUrl =
    effectiveS2RefKind === "rgb"
      ? activeRgbUrl
      : effectiveS2RefKind === "swir"
        ? activeSwirUrl
        : effectiveS2RefKind === "false"
          ? activeFalseUrl
          : null;
  const s2RefBounds = s2RefMeta?.bounds || null;
  const s2GridOrigin = s2RefMeta?.bounds
    ? [s2RefMeta.bounds[0], s2RefMeta.bounds[3]]
    : DEFAULT_S2_GRID_ORIGIN;
  const activeDrawColor =
    drawTarget === "label"
      ? getEffectiveLabelColor(selectedLabelClass, { s2RefKind: effectiveS2RefKind, syncSatelliteColors })
      : "#d84315";
  const hideAnalysisLayers = activeTab === "labeling" && !showAnalysisInLabeling;

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY_TOUR, tourEnabled ? "1" : "0");
    } catch {
      // Ignore storage quota issues
    }
  }, [tourEnabled]);

  const handleTabSwitch = useCallback(
    (nextTab) => {
      setActiveTab(nextTab);
      if (nextTab === "labeling") {
        setShowWebLabels(true);
        handleSelectS2Ref("false");
        if (!trainStats && !trainStatsLoading) {
          refreshTrainStats();
        }
        if (!drawTarget || drawTarget === "aoi") {
          handleStartLabelDrawing(labelTool);
        }
      } else {
        if (drawTarget === "label") setDrawTarget(null);
        setDraftCoords([]);
        setSelectedLabelId(null);
        inspectSeqRef.current += 1;
        setInspectLoading(false);
        setInspectResult(null);
        setS2RefKind("none");
        setActiveOverlayKind("none");
        setSwipeCompareEnabled(false);
        setIsReviewingDisagreement(false);
        stopPeekingRgb();
      }
    },
    [drawTarget, handleSelectS2Ref, handleStartLabelDrawing, labelTool, refreshTrainStats, stopPeekingRgb, trainStats, trainStatsLoading]
  );

  const handleToggleTour = useCallback(() => {
    setTourEnabled((prev) => !prev);
  }, []);

  const handlePrepareTourStep = useCallback(
    (step) => {
      if (!step) return;
      setSidebarCollapsed(false);
      if (step.tab && step.tab !== activeTab) {
        handleTabSwitch(step.tab);
      }
    },
    [activeTab, handleTabSwitch]
  );

  return (
    <div style={{ width: "100vw", height: "100vh", position: "relative" }}>
      <DensityMap
        densityGeojson={
          densityLayerTarget === "grass" && grassDensityGeojson?.features?.length
            ? grassDensityGeojson
            : densityGeojson
        }
        densityLayerTarget={densityLayerTarget}
        compareData={compareData}
        aoiGeojson={aoiGeojson}
        basemap={basemap}
        onBasemapChange={setBasemap}
        viewMode={viewMode}
        onViewModeChange={setViewMode}
        opacity={opacity}
        onOpacityChange={setOpacity}
        showClassification={showClassification}
        onToggleClassification={setShowClassification}
        previewPngUrl={summaryStats?.preview_png_url || null}
        previewBounds={summaryStats?.preview_bounds || null}
        s2RefUrl={s2RefOverlayUrl}
        s2FalseUrl={activeFalseUrl}
        s2SwirUrl={activeSwirUrl}
        s2RgbUrl={activeRgbUrl}
        s2FalseTilesUrl={activeFalseTilesUrl}
        s2RgbTilesUrl={activeRgbTilesUrl}
        s2FalsePreviewUrl={activeFalsePreviewUrl}
        s2RgbPreviewUrl={activeRgbPreviewUrl}
        s2RefBounds={s2RefBounds}
        s2RefKind={effectiveS2RefKind}
        s2Opacity={s2Opacity}
        swipeCompareEnabled={swipeCompareEnabled}
        swipeSplitPct={swipeSplitPct}
        onChangeSwipeSplitPct={setSwipeSplitPct}
        labeledBlocksGeojson={labeledBlocksGeojson}
        seasonal={seasonal}
        isPeekingRgb={isPeekingRgb}
        onStartPeekRgb={startPeekingRgb}
        onStopPeekRgb={stopPeekingRgb}
        onToggleShowWebLabels={setShowWebLabels}
        syncSatelliteColors={syncSatelliteColors}
        onToggleSyncSatelliteColors={setSyncSatelliteColors}
        selectedLabelClass={selectedLabelClass}
        onPickLabelClass={handlePickLabelClass}
        hideAnalysisLayers={hideAnalysisLayers}
        sidebarCollapsed={sidebarCollapsed}
        labelGeojson={labelGeojson}
        showWebLabels={showWebLabels}
        visibleClasses={visibleClasses}
        onToggleClass={handleToggleClass}
        isDrawing={isDrawing}
        drawTarget={drawTarget}
        labelTool={labelTool}
        lineBufferM={lineBufferM}
        autoSnapLabels={autoSnapLabels}
        s2GridOrigin={s2GridOrigin}
        selectedLabelId={selectedLabelId}
        draftCoords={draftCoords}
        drawColor={activeDrawColor}
        inspectResult={inspectResult}
        inspectLoading={inspectLoading}
        onAddDraftPoint={handleAddDraftPoint}
        onFinishDrawing={handleFinishDrawing}
        onCompleteLabelRing={handleCompleteLabelRing}
        onClusterBoxComplete={handleClusterBoxComplete}
        onMagicWandClick={handleMagicWandClick}
        onProbeColorClick={handleProbeColorClick}
        onInspectFeature={handleInspectFeature}
        onApplyInspectClass={handleApplyInspectClass}
        onDismissInspect={handleDismissInspect}
        onChangeLineWidth={handleChangeLineWidth}
        onSelectLabelFeature={handleSelectLabelFeature}
        onBeginLabelEdit={handleBeginLabelEdit}
        onUpdateLabelFeatureRing={handleUpdateLabelFeatureRing}
        onBoundsChange={handleBoundsChange}
        onSelectLabelTool={handleStartLabelDrawing}
        onChangeLabelFeatureClass={handleChangeLabelFeatureClass}
        onCloneLabelFeature={handleCloneLabelFeature}
        onShrinkLabelCore={handleShrinkLabelCore}
        onDeleteLabelFeature={handleDeleteLabelFeature}
        onDeselectLabel={handleDeselectLabel}
        onStopDrawing={handleCancelDrawing}
        onSpacePanActivity={handleSpacePanActivity}
        activeOverlay={activeOverlay}
        activeOverlayKind={activeOverlayKind}
        overlapConflictIds={crossClassOverlaps.conflictIds}
        flyToRequest={flyToRequest}
        activeReviewFeature={activeReviewFeature}
        focusTrigger={focusTrigger}
      />
      <ControlPanel
        activeTab={activeTab}
        collapsed={sidebarCollapsed}
        onToggleCollapse={setSidebarCollapsed}
        tourEnabled={tourEnabled}
        tourStep={tourStep}
        tourTotal={E2E_TOUR_STEPS.length}
        onToggleTour={handleToggleTour}
        showAnalysisInLabeling={showAnalysisInLabeling}
        onToggleShowAnalysisInLabeling={setShowAnalysisInLabeling}
        onClearAutoSeedLabels={handleClearAutoSeedLabels}
        onTabChange={handleTabSwitch}
        systemStatus={systemStatus}
        wsRealtime={wsRealtime}
        modelMode={modelMode}
        onModelModeChange={setModelMode}
        gridSizeM={gridSizeM}
        onGridSizeMChange={setGridSizeM}
        smoothContours={smoothContours}
        onSmoothContoursChange={setSmoothContours}
        startDate={startDate}
        endDate={endDate}
        onStartDateChange={setStartDate}
        onEndDateChange={setEndDate}
        onAnalyze={handleAnalyze}
        matchingCachedTask={matchingCachedTask}
        onLoadCachedTask={handleLoadCachedTask}
        onCancelTask={handleCancelTask}
        isLoading={isLoading}
        progressPct={progressPct}
        progressLabel={progressLabel}
        status={status}
        statusTone={statusTone}
        summaryStats={summaryStats}
        resultUrls={resultUrls}
        hasDensityData={Boolean(densityGeojson?.features?.length)}
        hasGrassDensityData={Boolean(grassDensityGeojson?.features?.length)}
        densityLayerTarget={densityLayerTarget}
        onDensityLayerTargetChange={setDensityLayerTarget}
        onExportCsv={handleExportCsv}
        drawTarget={drawTarget}
        isDrawing={isDrawing}
        draftCount={draftCoords.length}
        labelTool={labelTool}
        lineBufferM={lineBufferM}
        onChangeLineBufferM={setLineBufferM}
        autoInspectEnabled={autoInspectEnabled}
        onToggleAutoInspect={setAutoInspectEnabled}
        autoSnapLabels={autoSnapLabels}
        onToggleAutoSnapLabels={setAutoSnapLabels}
        wandTolerance={wandTolerance}
        onWandToleranceChange={setWandTolerance}
        clusterK={clusterK}
        onClusterKChange={setClusterK}
        isClustering={isClustering}
        selectedLabelId={selectedLabelId}
        onSelectLabelFeature={handleSelectLabelFeature}
        aoiGeojson={aoiGeojson}
        maskDirty={maskDirty}
        trainEpochs={trainEpochs}
        onChangeTrainEpochs={setTrainEpochs}
        undoDepth={undoDepth}
        onUndoLabelAction={handleUndoLabelAction}
        isPrelabeling={isPrelabeling}
        isWandLoading={isWandLoading}
        onAiPrelabelViewport={handleAiPrelabelViewport}
        onStartDrawing={handleStartDrawing}
        onStartLabelDrawing={handleStartLabelDrawing}
        onUndoDraftPoint={handleUndoDraftPoint}
        onFinishDrawing={handleFinishDrawing}
        onCancelDrawing={handleCancelDrawing}
        onSelectAoiPreset={handleSelectAoiPreset}
        onUploadAoiFile={handleUploadAoiFile}
        selectedLabelClass={selectedLabelClass}
        onSelectLabelClass={setSelectedLabelClass}
        labelFeatures={labelFeatures}
        showWebLabels={showWebLabels}
        onToggleShowWebLabels={setShowWebLabels}
        onDeleteLabelFeature={handleDeleteLabelFeature}
        onDeleteLabelBatch={handleDeleteLabelBatch}
        onChangeLabelFeatureClass={handleChangeLabelFeatureClass}
        onCloneLabelFeature={handleCloneLabelFeature}
        onClearLabels={handleClearLabels}
        onImportLabelsFile={handleImportLabelsFile}
        onExportLabelsGeojson={handleExportLabelsGeojson}
        onSanitizeLabels={handleSanitizeLabels}
        isSanitizingLabels={isSanitizingLabels}
        onSaveLabelsToBackend={handleSaveLabelsToBackend}
        isSavingLabels={isSavingLabels}
        labelFeedback={labelFeedback}
        trainStats={trainStats}
        trainStatsLoading={trainStatsLoading}
        onRefreshTrainStats={refreshTrainStats}
        trainEncoder={trainEncoder}
        onChangeTrainEncoder={setTrainEncoder}
        retrainStatus={retrainStatus}
        isRetraining={Boolean(retrainJobId)}
        onTriggerRetrain={handleTriggerRetrain}
        onTriggerFastManualTrain={handleTriggerFastManualTrain}
        onNextActiveSuggestion={handleNextActiveSuggestion}
        onFindClassHotspot={handleFindClassHotspot}
        isLoadingSuggestions={isLoadingSuggestions}
        onStartDisagreementReview={handleStartDisagreementReview}
        isReviewingDisagreement={isReviewingDisagreement}
        isLoadingDisagreement={isLoadingDisagreement}
        disagreementQueue={disagreementQueue}
        disagreementIdx={disagreementIdx}
        onConfirmDisagreementClass={handleConfirmDisagreementClass}
        onSkipDisagreement={handleSkipDisagreement}
        onStopDisagreementReview={handleStopDisagreementReview}
        blockStatsByClass={blockStatsByClass}
        swipeCompareEnabled={swipeCompareEnabled}
        onToggleSwipeCompare={() => setSwipeCompareEnabled((v) => !v)}
        onCancelRetrain={handleCancelRetrain}
        isRollingBack={isRollingBack}
        onRollbackModel={handleRollbackModel}
        crossClassOverlaps={crossClassOverlaps}
        polygonDiagnostics={polygonDiagnostics}
        onFocusCoord={handleFocusCoord}
        onFocusLabelFeature={handleFocusLabelFeature}
        onShrinkLabelCore={handleShrinkLabelCore}
        activeOverlay={activeOverlay}
        activeOverlayKind={activeOverlayKind}
        isOverlayLoading={isOverlayLoading}
        onToggleActiveOverlay={handleToggleActiveOverlay}
        preflightInfo={preflightInfo}
        isPreflighting={isPreflighting}
        onPreflightCheck={handlePreflightCheck}
        resultBundleUrl={getResultBundleUrl(activeTaskId)}
        onSwitchSatellite={handleSwitchSatellite}
        s2RefKind={effectiveS2RefKind}
        rawS2RefKind={s2RefKind}
        s2Season={s2Season}
        onChangeS2Season={setS2Season}
        s2Opacity={s2Opacity}
        onChangeS2Opacity={setS2Opacity}
        isPeekingRgb={isPeekingRgb}
        onStartPeekRgb={startPeekingRgb}
        onStopPeekRgb={stopPeekingRgb}
        onOpenLabelGuide={handleOpenLabelGuide}
        syncSatelliteColors={syncSatelliteColors}
        onToggleSyncSatelliteColors={setSyncSatelliteColors}
        onSelectS2Ref={handleSelectS2Ref}
        history={history}
        activeTaskId={activeTaskId}
        onSelectHistoryTask={handleSelectHistoryTask}
        onDeleteHistoryTask={handleDeleteHistoryTask}
        compareData={compareData}
        onCompareTasks={handleCompareTasks}
        onClearCompare={handleClearCompare}
      />

      {showLabelGuide && (
        <div
          role="dialog"
          aria-modal="true"
          onClick={() => setShowLabelGuide(false)}
          style={{
            position: "fixed",
            inset: 0,
            background: "rgba(15, 23, 42, 0.56)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            padding: 20,
            zIndex: 50,
            fontFamily: "system-ui, sans-serif",
          }}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            style={{
              background: "#fff",
              borderRadius: 12,
              maxWidth: 640,
              width: "100%",
              maxHeight: "88vh",
              overflowY: "auto",
              padding: "18px 20px",
              boxShadow: "0 16px 40px rgba(0,0,0,0.28)",
              fontSize: 12.5,
              lineHeight: 1.5,
              color: "#1e293b",
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
              <h3 style={{ margin: 0, fontSize: 15, color: "#00695c" }}>
                Hướng dẫn gán nhãn chuẩn Viễn thám (Màu giả B8-B4-B3)
              </h3>
              <button
                type="button"
                onClick={() => setShowLabelGuide(false)}
                style={{ border: "1px solid #cbd5e1", background: "#f8fafc", borderRadius: 6, padding: "2px 8px", cursor: "pointer", fontWeight: 700 }}
              >
                ✕
              </button>
            </div>

            <div style={{ background: "#f0fdfa", border: "1px solid #99f6e4", borderRadius: 8, padding: "9px 11px", marginBottom: 12 }}>
              <strong style={{ color: "#0f766e", display: "block", marginBottom: 4 }}>
                Vì sao bắt buộc khóa nền Màu giả B8-B4-B3 khi gán nhãn?
              </strong>
              <ul style={{ margin: 0, paddingLeft: 18 }}>
                <li><strong>Lật tẩy nước & bùn mùa khô:</strong> Ảnh RGB thường nhìn bùn, nước đục, cỏ khô gần giống nhau (nâu xám). Trên B8-B4-B3, tia cận hồng ngoại bị nước hấp thụ sạch nên mặt nước & kênh luôn hiện <strong>đen thui / xanh lam đặc kịt</strong>.</li>
                <li><strong>Soi rạch ròi Diệp lục (Tràm vs Cỏ):</strong> Cỏ / lúa ma rực lên <strong>đỏ tươi / hồng sáng mịn</strong>, còn Rừng tràm có cấu trúc tán nhám nên hiện <strong>đỏ thẫm / nâu tía</strong>.</li>
                <li><strong>Soi nhanh Màu Thật (RGB):</strong> Khi cần kiểm tra một điểm sáng là nhà/đường hay đất trống, hãy <strong>nhấn giữ nút 👁 Soi Màu Thật</strong> (hoặc giữ phím <strong>R</strong>) — vừa buông tay hệ thống tự bật lại <strong>B8-B4-B3</strong> ngay.</li>
              </ul>
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, marginBottom: 12 }}>
              <div style={{ border: "1px solid #e2e8f0", borderRadius: 8, padding: 9, background: "#f8fafc" }}>
                <strong style={{ color: "#1b5e20", display: "block", marginBottom: 4 }}>Quy trình 4 bước cực nhàn</strong>
                <ol style={{ margin: 0, paddingLeft: 17 }}>
                  <li>Chọn lớp ở danh sách hoặc bấm thẳng lên <strong>Bảng Nối màu góc dưới phải</strong>.</li>
                  <li>Dùng <strong>Kéo ô / Tự do / Đũa thần / K-Means</strong> khoanh các mảng lõi <em>&ldquo;rõ như ban ngày&rdquo;</em>; kênh/đê mảnh dùng <strong>Đường</strong>.</li>
                  <li>Chỗ pha tạp nhiều màu chưa chắc → bấm <strong>Soi phổ ?</strong> để AI đọc chỉ số NDVI / NIR B8 và gợi ý Top 3 lớp.</li>
                  <li>Rải mỗi lớp <strong>15–20 mảng lõi</strong> → bấm <strong>Lưu & Ép Mask AI</strong> → <strong>Huấn luyện lại U-Net</strong>.</li>
                </ol>
              </div>
              <div style={{ border: "1px solid #e2e8f0", borderRadius: 8, padding: 9, background: "#f8fafc" }}>
                <strong style={{ color: "#0369a1", display: "block", marginBottom: 4 }}>Phím tắt thần tốc</strong>
                <ul style={{ margin: 0, paddingLeft: 17 }}>
                  <li><strong>Giữ R</strong> (hoặc nút 👁): Soi lướt ảnh RGB Thật, nhả tay về ngay B8-B4-B3.</li>
                  <li><strong>Phím H:</strong> Bật/tắt nhanh nhãn vẽ để soi từng pixel 10m nguyên bản.</li>
                  <li><strong>Giữ Space + Kéo (hoặc Chuột phải):</strong> Di chuyển bản đồ mọi lúc không mất công cụ đang vẽ.</li>
                  <li><strong>Cuộn / + / − / Mũi tên:</strong> Phóng to, thu nhỏ & trượt khung nhìn mượt mà.</li>
                  <li><strong>Phím 1–4:</strong> Chọn nhanh 4 lớp phủ (hoặc đổi lớp đa giác đang sửa).</li>
                  <li><strong>Click lại đỉnh đầu / Space / Enter:</strong> Tự khép kín <strong>Đa giác</strong> hoặc chốt <strong>Đường</strong>.</li>
                  <li><strong>Z / Ctrl+Z / Delete / Esc:</strong> Hoàn tác / Xóa hình đang chọn / Tạm dừng vẽ.</li>
                  <li><strong>Nhân bản + Phím mũi tên:</strong> Sao chép vùng & dịch 10m (giữ Shift dịch 50m).</li>
                </ul>
              </div>
            </div>

            <div style={{ display: "flex", justifyContent: "flex-end" }}>
              <button
                type="button"
                onClick={() => setShowLabelGuide(false)}
                style={{
                  padding: "7px 14px",
                  borderRadius: 6,
                  border: "none",
                  background: "#00695c",
                  color: "#fff",
                  fontWeight: 700,
                  cursor: "pointer",
                }}
              >
                Đã hiểu, tiếp tục gán nhãn trên B8-B4-B3
              </button>
            </div>
          </div>
        </div>
      )}
      <GuidedTourOverlay
        enabled={tourEnabled}
        stepIdx={tourStep}
        onStepChange={setTourStep}
        onClose={() => setTourEnabled(false)}
        onPrepareStep={handlePrepareTourStep}
      />
    </div>
  );
}
