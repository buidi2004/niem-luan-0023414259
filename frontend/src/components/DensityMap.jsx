import { Suspense, lazy, memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import Map, {
  Layer,
  NavigationControl,
  Popup,
  ScaleControl,
  Source,
} from "react-map-gl/maplibre";
import ErrorBoundary from "./ErrorBoundary";
import Fallback2DMap from "./Fallback2DMap";
import LiveDrawOverlay from "./LiveDrawOverlay";
import { SeasonalImageryControl, SeasonalSplitDivider } from "./SeasonalImageryControl";
import { BASEMAPS, buildMapLibreRasterStyle, getBasemapConfig } from "./basemaps";
import {
  LABEL_CLASSES,
  RECOMMENDED_SAMPLES_PER_CLASS,
  computeFeatureAreaM2,
  computeLineBufferRing,
  findClosestLabelFeature,
  formatAreaLabel,
  getClassSatelliteStops,
  getEffectiveLabelColor,
  getLabelClassMeta,
} from "./labelClasses";
import { useMiniQgisPointer } from "./useMiniQgisPointer";

const Deck3DMap = lazy(() => import("./Deck3DMap"));

const MAP_PIXEL_RATIO =
  typeof window !== "undefined" ? Math.min(2, Math.max(window.devicePixelRatio || 1, 2)) : 2;
const MAP_FULL_STYLE = { width: "100%", height: "100%" };
const OVERLAY_TRANSITION_ZERO = { duration: 0 };

function HoverTooltipBox({ subscribeHover, getHover, hidden, renderDetails }) {
  const [info, setInfo] = useState(() => getHover?.() || null);
  useEffect(() => subscribeHover(setInfo), [subscribeHover]);
  if (hidden || !info) return null;
  const maxLeft = typeof window !== "undefined" ? Math.max(16, window.innerWidth - 220) : 1000;
  const maxTop = typeof window !== "undefined" ? Math.max(16, window.innerHeight - 95) : 700;
  return (
    <div
      style={{
        position: "absolute",
        left: Math.min(info.x + 12, maxLeft),
        top: Math.min(info.y + 12, maxTop),
        pointerEvents: "none",
        background: "rgba(25, 25, 25, 0.88)",
        color: "#fff",
        padding: "6px 10px",
        borderRadius: 6,
        fontFamily: "system-ui, sans-serif",
        fontSize: 11,
        lineHeight: 1.45,
        zIndex: 10,
        boxShadow: "0 2px 6px rgba(0,0,0,0.25)",
      }}
    >
      {renderDetails(info.properties)}
    </div>
  );
}

const TRAM_CHIM_CENTER = {
  longitude: 105.55,
  latitude: 10.71,
  zoom: 12,
  pitch: 0,
  bearing: 0,
};

const AOI_FILL_STYLE = {
  id: "aoi-fill",
  type: "fill",
  paint: {
    "fill-color": "#2e7d32",
    "fill-opacity": 0.08,
  },
};

const AOI_OUTLINE_STYLE = {
  id: "aoi-outline",
  type: "line",
  paint: {
    "line-color": "#1b5e20",
    "line-width": 2,
    "line-dasharray": [2, 2],
  },
};

const DRAFT_LINE_STYLE = {
  id: "draft-line",
  type: "line",
  paint: {
    "line-color": "#d84315",
    "line-width": 2.5,
  },
};

const DRAFT_POINTS_STYLE = {
  id: "draft-points",
  type: "circle",
  paint: {
    "circle-radius": 5,
    "circle-color": "#d84315",
    "circle-stroke-color": "#ffffff",
    "circle-stroke-width": 1.5,
  },
};

function computeGeometryBounds(geojson) {
  if (!geojson) return null;
  let minLng = Infinity;
  let minLat = Infinity;
  let maxLng = -Infinity;
  let maxLat = -Infinity;

  const visit = (coords) => {
    if (typeof coords[0] === "number") {
      minLng = Math.min(minLng, coords[0]);
      maxLng = Math.max(maxLng, coords[0]);
      minLat = Math.min(minLat, coords[1]);
      maxLat = Math.max(maxLat, coords[1]);
      return;
    }
    coords.forEach(visit);
  };

  if (geojson.type === "FeatureCollection") {
    geojson.features?.forEach((f) => f.geometry && visit(f.geometry.coordinates));
  } else if (geojson.type === "Feature") {
    geojson.geometry && visit(geojson.geometry.coordinates);
  } else if (geojson.coordinates) {
    visit(geojson.coordinates);
  }

  if (!Number.isFinite(minLng)) return null;
  return [minLng, minLat, maxLng, maxLat];
}

function computeFitView(bounds, wrapEl, webglMode = true) {
  const [w, s, e, n] = bounds;
  const cw = Math.max(320, (wrapEl?.clientWidth || 960) - 96);
  const ch = Math.max(240, (wrapEl?.clientHeight || 680) - 96);
  const latRad = (lat) => {
    const sin = Math.sin((Math.max(-85, Math.min(85, lat)) * Math.PI) / 180);
    return Math.log((1 + sin) / (1 - sin)) / 2;
  };
  const lonFrac = Math.max(1e-5, (e - w) / 360);
  const latFrac = Math.max(1e-5, (latRad(n) - latRad(s)) / (2 * Math.PI));
  const worldTile = webglMode ? 512 : 256;
  const zx = Math.log2(cw / (worldTile * lonFrac));
  const zy = Math.log2(ch / (worldTile * latFrac));
  return {
    longitude: (w + e) / 2,
    latitude: (s + n) / 2,
    zoom: Math.min(16, Math.max(9.5, Number(Math.min(zx, zy).toFixed(2)))),
  };
}

function getDeckColor(props, isCompare, alpha) {
  if (isCompare) {
    if (props.change_type === "Tăng") return [46, 125, 50, alpha];
    if (props.change_type === "Giảm") return [211, 47, 47, alpha];
    return [207, 216, 220, alpha];
  }
  if (props.density_class === "Thưa") return [165, 214, 167, alpha];
  if (props.density_class === "Trung bình") return [67, 160, 71, alpha];
  if (props.density_class === "Dày") return [27, 94, 32, alpha];
  return [204, 204, 204, alpha];
}

// MapLibre GL v4 and deck.gl v9 (luma.gl) require WebGL2 — probing WebGL1 gives false
// positives on machines that have WebGL1 but no WebGL2 (app then crashes later).
// The probe context is always released so repeated mounts cannot exhaust the
// browser's limited pool of active WebGL contexts ("Too many active WebGL contexts").
function probeWebGL2() {
  try {
    if (typeof window === "undefined" || !window.WebGL2RenderingContext) return false;
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("webgl2", {
      antialias: false,
      depth: false,
      stencil: false,
      failIfMajorPerformanceCaveat: false,
    });
    if (!ctx) return false;
    try {
      ctx.getExtension("WEBGL_lose_context")?.loseContext();
    } catch {
      // Best-effort release; a leaked probe context is reclaimed with the canvas.
    }
    return true;
  } catch {
    return false;
  }
}

function isWebGLAvailable() {
  return probeWebGL2();
}

const DensityMap = memo(function DensityMap({
  densityGeojson,
  densityLayerTarget = "melaleuca",
  compareData,
  aoiGeojson,
  basemap,
  onBasemapChange,
  viewMode,
  onViewModeChange,
  opacity,
  onOpacityChange,
  showClassification,
  onToggleClassification,
  previewPngUrl,
  previewBounds,
  s2RefUrl,
  s2FalseUrl,
  s2SwirUrl,
  s2RgbUrl,
  s2FalseTilesUrl,
  s2RgbTilesUrl,
  s2FalsePreviewUrl,
  s2RgbPreviewUrl,
  s2RefBounds,
  s2RefKind = "false",
  s2Opacity = 1.0,
  swipeCompareEnabled = false,
  swipeSplitPct = 50,
  onChangeSwipeSplitPct,
  labeledBlocksGeojson = null,
  seasonal = null,
  isPeekingRgb = false,
  onStartPeekRgb,
  onStopPeekRgb,
  onToggleShowWebLabels,
  syncSatelliteColors = true,
  onToggleSyncSatelliteColors,
  selectedLabelClass = 1,
  onPickLabelClass,
  hideAnalysisLayers = false,
  sidebarCollapsed = false,
  labelGeojson,
  showWebLabels,
  visibleClasses,
  onToggleClass,
  isDrawing,
  drawTarget,
  labelTool = "rect",
  lineBufferM = 5,
  autoSnapLabels = true,
  s2GridOrigin,
  selectedLabelId,
  draftCoords,
  drawColor = "#d84315",
  inspectResult = null,
  inspectLoading = false,
  onAddDraftPoint,
  onFinishDrawing,
  onCompleteLabelRing,
  onClusterBoxComplete,
  onMagicWandClick,
  onProbeColorClick,
  onInspectFeature,
  onApplyInspectClass,
  onDismissInspect,
  onChangeLineWidth,
  onSelectLabelFeature,
  onBeginLabelEdit,
  onUpdateLabelFeatureRing,
  onBoundsChange,
  onSelectLabelTool,
  onChangeLabelFeatureClass,
  onCloneLabelFeature,
  onShrinkLabelCore,
  onDeleteLabelFeature,
  onDeselectLabel,
  onStopDrawing,
  onSpacePanActivity,
  activeOverlay = null,
  activeOverlayKind = "none",
  overlapConflictIds = null,
  flyToRequest = null,
  focusTrigger,
  activeReviewFeature = null,
}) {
  const [viewState, setViewState] = useState(TRAM_CHIM_CENTER);
  const [selectedCell, setSelectedCell] = useState(null);
  const [isHoveringCell, setIsHoveringCell] = useState(false);
  const hoverStateRef = useRef(null);
  const hoverListenersRef = useRef(new Set());
  const [mapError, setMapError] = useState("");
  const [webglUnavailable, setWebglUnavailable] = useState(() => !isWebGLAvailable());

  const retryWebGL = useCallback(() => {
    if (probeWebGL2()) {
      setWebglUnavailable(false);
      setMapError("");
      return true;
    }
    return false;
  }, []);

  // A transient failure (GPU process restart, tab sleep, driver reset) must not latch the
  // fallback for the whole session: while unavailable, re-probe periodically and whenever
  // the tab becomes visible/focused again, and switch back to WebGL as soon as it recovers.
  useEffect(() => {
    if (!webglUnavailable) return undefined;
    const retry = () => retryWebGL();
    const timer = setInterval(retry, 30000);
    const onVisible = () => {
      if (document.visibilityState === "visible") retry();
    };
    document.addEventListener("visibilitychange", onVisible);
    window.addEventListener("focus", onVisible);
    return () => {
      clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisible);
      window.removeEventListener("focus", onVisible);
    };
  }, [webglUnavailable, retryWebGL]);
  const [legendCollapsed, setLegendCollapsed] = useState(false);
  const [s2SharpEnhance, setS2SharpEnhance] = useState(true);
  // Sentinel-2 is 10 m/pixel: past zoom ~14 each image pixel covers several screen pixels,
  // so nearest-neighbour ("pixelated") turns the map into giant squares. Smooth resampling
  // keeps water/field edges readable at every zoom level.
  const crispResampling = "linear";
  const seasonalActive = Boolean(seasonal?.enabled);
  const effectiveHideAnalysis =
    hideAnalysisLayers || (seasonalActive && Boolean(seasonal?.hideDensityWhileViewing));
  const mapWrapRef = useRef(null);
  const mapRef = useRef(null);
  const splitImgRef = useRef(null);
  const basemapPaintRef = useRef("");

  const emitHoverInfo = useCallback((next) => {
    hoverStateRef.current = next;
    setIsHoveringCell((prev) => {
      const flag = Boolean(next);
      return prev === flag ? prev : flag;
    });
    hoverListenersRef.current.forEach((fn) => fn(next));
  }, []);

  const subscribeHover = useCallback((fn) => {
    hoverListenersRef.current.add(fn);
    return () => hoverListenersRef.current.delete(fn);
  }, []);

  const getHover = useCallback(() => hoverStateRef.current, []);

  const effective3D = viewMode === "3d" && !isDrawing;

  useEffect(() => {
    setViewState((prev) => ({
      ...prev,
      pitch: effective3D ? 50 : 0,
      bearing: effective3D ? -18 : 0,
    }));
  }, [effective3D]);

  useEffect(() => {
    if (!focusTrigger) return;
    const bounds =
      computeGeometryBounds(compareData?.diff_geojson) ||
      computeGeometryBounds(densityGeojson) ||
      computeGeometryBounds(aoiGeojson);
    if (!bounds) return;

    mapRef.current?.getMap?.()?.stop?.();
    const fit = computeFitView(bounds, mapWrapRef.current, !webglUnavailable);
    setViewState((prev) => ({
      ...prev,
      ...fit,
    }));
    setSelectedCell(null);
  }, [focusTrigger, aoiGeojson, densityGeojson, compareData, webglUnavailable]);

  useEffect(() => {
    if (!flyToRequest || flyToRequest.lng == null || flyToRequest.lat == null) return;
    const mapObj = mapRef.current?.getMap?.();
    const targetZoom = Math.max(viewState.zoom ?? 12, flyToRequest.zoom ?? 15);
    if (!webglUnavailable && !effective3D && mapObj?.easeTo) {
      mapObj.stop?.();
      mapObj.easeTo({ center: [flyToRequest.lng, flyToRequest.lat], zoom: targetZoom, duration: 280 });
    } else {
      setViewState((prev) => ({
        ...prev,
        longitude: flyToRequest.lng,
        latitude: flyToRequest.lat,
        zoom: Math.max(prev.zoom ?? 12, flyToRequest.zoom ?? 15),
      }));
    }
  }, [flyToRequest, webglUnavailable, effective3D]);

  const isCompare = Boolean(compareData?.diff_geojson);

  const filteredGeojson = useMemo(() => {
    if (isCompare) return compareData.diff_geojson;
    if (!densityGeojson) return null;
    if (densityLayerTarget === "grass") return densityGeojson;
    return {
      ...densityGeojson,
      features: (densityGeojson.features || []).filter(
        (f) => visibleClasses[f.properties?.density_class] !== false
      ),
    };
  }, [isCompare, compareData, densityGeojson, visibleClasses, densityLayerTarget]);

  const aoiFeature = useMemo(() => {
    if (!aoiGeojson) return null;
    return { type: "Feature", properties: {}, geometry: aoiGeojson };
  }, [aoiGeojson]);

  const draftLineFeature = useMemo(() => {
    if (!isDrawing || draftCoords.length < 2) return null;
    const isOpenLine = drawTarget === "label" && labelTool === "line";
    const closed = isOpenLine
      ? draftCoords
      : draftCoords.length >= 3
        ? [...draftCoords, draftCoords[0]]
        : draftCoords;
    return {
      type: "Feature",
      properties: {},
      geometry: { type: "LineString", coordinates: closed },
    };
  }, [isDrawing, drawTarget, labelTool, draftCoords]);

  const draftPointsCollection = useMemo(() => {
    if (!isDrawing || draftCoords.length === 0) return null;
    return {
      type: "FeatureCollection",
      features: draftCoords.map((coord, idx) => ({
        type: "Feature",
        properties: { index: idx },
        geometry: { type: "Point", coordinates: coord },
      })),
    };
  }, [isDrawing, draftCoords]);

  const screenToLngLat = useCallback((sx, sy) => {
    const mapObj = mapRef.current?.getMap?.() || mapRef.current;
    if (!mapObj?.unproject) return null;
    const pt = mapObj.unproject([sx, sy]);
    return pt ? [pt.lng, pt.lat] : null;
  }, []);

  const lngLatToScreen = useCallback((lngOrPair, latArg) => {
    const lng = Array.isArray(lngOrPair) ? lngOrPair[0] : lngOrPair;
    const lat = Array.isArray(lngOrPair) ? lngOrPair[1] : latArg;
    if (!Number.isFinite(lng) || !Number.isFinite(lat)) return null;
    const mapObj = mapRef.current?.getMap?.() || mapRef.current;
    if (!mapObj?.project) return null;
    const pt = mapObj.project([lng, lat]);
    return pt ? [pt.x, pt.y] : null;
  }, []);

  const handlePanDeltaPx = useCallback((dx, dy) => {
    setViewState((prev) => {
      const z = prev.zoom ?? 12;
      const scale = 256 * Math.pow(2, z);
      const lng = prev.longitude ?? 105.55;
      const lat = prev.latitude ?? 10.71;
      const clampedLat = Math.max(-85.051128, Math.min(85.051128, lat));
      const sinLat = Math.sin((clampedLat * Math.PI) / 180);
      const wx = ((lng + 180) / 360) * scale - dx;
      const wy = (0.5 - Math.log((1 + sinLat) / (1 - sinLat)) / (4 * Math.PI)) * scale - dy;
      const nextLng = (wx / scale) * 360 - 180;
      const n = Math.PI - (2 * Math.PI * wy) / scale;
      const nextLat = (180 / Math.PI) * Math.atan(0.5 * (Math.exp(n) - Math.exp(-n)));
      return { ...prev, longitude: nextLng, latitude: nextLat };
    });
  }, []);

  useEffect(() => {
    if (effectiveHideAnalysis) setSelectedCell(null);
  }, [effectiveHideAnalysis]);

  const useParentPointer = !webglUnavailable && !effective3D;

  useEffect(() => {
    const onMapKeyDown = (e) => {
      const tag = e.target?.tagName;
      if (
        tag === "TEXTAREA" ||
        tag === "SELECT" ||
        (tag === "INPUT" && !["checkbox", "radio", "range", "button"].includes(e.target.type))
      ) {
        return;
      }
      if (e.ctrlKey || e.metaKey || e.altKey) return;

      if (e.key === "=" || e.key === "+") {
        e.preventDefault();
        setViewState((prev) => ({ ...prev, zoom: Math.min(19, Number(((prev.zoom ?? 12) + 0.5).toFixed(2))) }));
        return;
      }
      if (e.key === "-" || e.key === "_") {
        e.preventDefault();
        setViewState((prev) => ({ ...prev, zoom: Math.max(5, Number(((prev.zoom ?? 12) - 0.5).toFixed(2))) }));
        return;
      }

      const isNudgingFeature =
        drawTarget === "label" &&
        labelTool === "edit" &&
        Boolean(selectedLabelId) &&
        (!draftCoords || draftCoords.length === 0);
      if (!isNudgingFeature && ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key)) {
        e.preventDefault();
        const stepPx = e.shiftKey ? 160 : 80;
        const dx = e.key === "ArrowLeft" ? stepPx : e.key === "ArrowRight" ? -stepPx : 0;
        const dy = e.key === "ArrowUp" ? stepPx : e.key === "ArrowDown" ? -stepPx : 0;
        handlePanDeltaPx(dx, dy);
      }
    };
    window.addEventListener("keydown", onMapKeyDown);
    return () => window.removeEventListener("keydown", onMapKeyDown);
  }, [drawTarget, labelTool, selectedLabelId, draftCoords, handlePanDeltaPx]);

  const pointer = useMiniQgisPointer({
    enabled: useParentPointer,
    containerRef: mapWrapRef,
    isDrawing,
    drawTarget,
    labelTool,
    lineBufferM,
    autoSnapLabels,
    s2GridOrigin,
    labelGeojson,
    showWebLabels,
    selectedLabelId,
    draftCoords,
    screenToLngLat,
    lngLatToScreen,
    onPanDeltaPx: isDrawing ? handlePanDeltaPx : null,
    onSpacePanActivity,
    onAddDraftPoint,
    onFinishDrawing,
    onCompleteLabelRing,
    onClusterBoxComplete,
    onMagicWandClick,
    onProbeColorClick,
    onSelectLabelFeature,
    onBeginLabelEdit,
    onUpdateLabelFeatureRing,
  });

  useEffect(() => {
    if (webglUnavailable || !onBoundsChange) return undefined;
    const t = setTimeout(() => {
      const mapObj = mapRef.current?.getMap?.() || mapRef.current;
      if (mapObj?.getBounds) {
        const b = mapObj.getBounds();
        onBoundsChange([
          Number(b.getWest().toFixed(6)),
          Number(b.getSouth().toFixed(6)),
          Number(b.getEast().toFixed(6)),
          Number(b.getNorth().toFixed(6)),
        ]);
        return;
      }
      const spanLon = 360 / Math.pow(2, viewState.zoom ?? 12);
      const spanLat = spanLon * 0.65;
      onBoundsChange([
        Number(((viewState.longitude ?? 105.55) - spanLon / 2).toFixed(6)),
        Number(((viewState.latitude ?? 10.71) - spanLat / 2).toFixed(6)),
        Number(((viewState.longitude ?? 105.55) + spanLon / 2).toFixed(6)),
        Number(((viewState.latitude ?? 10.71) + spanLat / 2).toFixed(6)),
      ]);
    }, 60);
    return () => clearTimeout(t);
  }, [webglUnavailable, viewState, onBoundsChange]);

  const labelDisplayPolygons = useMemo(() => {
    if (!showWebLabels || !labelGeojson?.features?.length) return null;
    const feats = [];
    for (const feat of labelGeojson.features) {
      const geom = feat?.geometry;
      if (!geom) continue;
      if (geom.type === "LineString") {
        const bufRing = computeLineBufferRing(geom.coordinates, feat.properties?.buffer_m || 10);
        if (bufRing && bufRing.length >= 4) {
          feats.push({
            ...feat,
            geometry: { type: "Polygon", coordinates: [bufRing] },
          });
        }
      } else {
        feats.push(feat);
      }
    }
    return { type: "FeatureCollection", features: feats };
  }, [showWebLabels, labelGeojson]);

  const labelCenterlines = useMemo(() => {
    if (!showWebLabels || !labelGeojson?.features?.length) return null;
    const lines = labelGeojson.features.filter((f) => f?.geometry?.type === "LineString");
    return lines.length > 0 ? { type: "FeatureCollection", features: lines } : null;
  }, [showWebLabels, labelGeojson]);

  const selectedLabelCollections = useMemo(() => {
    if (!showWebLabels || !selectedLabelId || !labelGeojson?.features?.length) return null;
    const feat = labelGeojson.features.find((f) => f.id === selectedLabelId);
    if (!feat?.geometry) return null;
    const isLine = feat.geometry.type === "LineString";
    const open = isLine ? feat.geometry.coordinates : feat.geometry.coordinates?.[0]?.slice(0, -1);
    if (!open || open.length < (isLine ? 2 : 3)) return null;

    const segs = isLine ? open.length - 1 : open.length;
    const midpoints = [];
    for (let idx = 0; idx < segs; idx += 1) {
      const a = open[idx];
      const b = open[(idx + 1) % open.length];
      midpoints.push({
        type: "Feature",
        properties: { idx },
        geometry: { type: "Point", coordinates: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2] },
      });
    }
    let outlineGeom = feat.geometry;
    if (isLine) {
      const bufRing = computeLineBufferRing(open, feat.properties?.buffer_m || 10);
      if (bufRing) outlineGeom = { type: "Polygon", coordinates: [bufRing] };
    }
    return {
      outline: { type: "Feature", properties: {}, geometry: outlineGeom },
      vertices: {
        type: "FeatureCollection",
        features: open.map((coord, idx) => ({
          type: "Feature",
          properties: { idx },
          geometry: { type: "Point", coordinates: coord },
        })),
      },
      midpoints: { type: "FeatureCollection", features: midpoints },
    };
  }, [showWebLabels, selectedLabelId, labelGeojson]);

  const livePreviewCollection = useMemo(() => {
    if (!isDrawing || !pointer.livePreview) return null;
    const lp = pointer.livePreview;
    if (lp.ring && lp.ring.length >= 4) {
      return {
        fill: { type: "Feature", properties: { valid: lp.valid ? 1 : 0 }, geometry: { type: "Polygon", coordinates: [lp.ring] } },
        line: { type: "Feature", properties: { valid: lp.valid ? 1 : 0 }, geometry: { type: "LineString", coordinates: lp.ring } },
      };
    }
    if (lp.openCoords && lp.openCoords.length >= 2) {
      return {
        fill: null,
        line: { type: "Feature", properties: { valid: 1 }, geometry: { type: "LineString", coordinates: lp.openCoords } },
      };
    }
    return null;
  }, [isDrawing, pointer.livePreview]);

  const webLabelFillStyle = useMemo(
    () => ({
      id: "web-labels-fill",
      type: "fill",
      paint: {
        "fill-color": [
          "match",
          ["get", "class_id"],
          ...LABEL_CLASSES.flatMap((c) => [c.id, getEffectiveLabelColor(c.id, { s2RefKind, syncSatelliteColors })]),
          "#9333ea",
        ],
        "fill-opacity": syncSatelliteColors && s2RefKind !== "none" ? 0.24 : 0.18,
      },
    }),
    [s2RefKind, syncSatelliteColors]
  );

  const webLabelOutlineStyle = useMemo(
    () => ({
      id: "web-labels-outline",
      type: "line",
      paint: {
        "line-color":
          syncSatelliteColors && s2RefKind !== "none"
            ? "#ffffff"
            : [
                "match",
                ["get", "class_id"],
                ...LABEL_CLASSES.flatMap((c) => [c.id, c.color]),
                "#9333ea",
              ],
        "line-width": syncSatelliteColors && s2RefKind !== "none" ? 1.6 : 2,
      },
    }),
    [s2RefKind, syncSatelliteColors]
  );

  const activeDraftLineStyle = useMemo(
    () => ({
      ...DRAFT_LINE_STYLE,
      paint: { ...DRAFT_LINE_STYLE.paint, "line-color": drawColor },
    }),
    [drawColor]
  );

  const activeDraftPointsStyle = useMemo(
    () => ({
      ...DRAFT_POINTS_STYLE,
      paint: { ...DRAFT_POINTS_STYLE.paint, "circle-color": drawColor },
    }),
    [drawColor]
  );

  const hideDensityFill = Boolean(showClassification && !isCompare && previewPngUrl && viewMode === "2d");

  const densityLayerStyle = useMemo(() => {
    if (isCompare) {
      return {
        id: "density-layer",
        type: "fill",
        paint: {
          "fill-color": [
            "match",
            ["get", "change_type"],
            "Tăng",
            "#2e7d32",
            "Giảm",
            "#d32f2f",
            "Ổn định",
            "#cfd8dc",
            "#cccccc",
          ],
          "fill-opacity": opacity,
          "fill-outline-color": "#37474f",
        },
      };
    }
    if (densityLayerTarget === "grass") {
      return {
        id: "density-layer",
        type: "fill",
        paint: {
          "fill-color": [
            "match",
            ["get", "grass_density_class"],
            "Rất thấp",
            "#f0f4c3",
            "Trung bình",
            "#cddc39",
            "Cao",
            "#9e9d24",
            "Rất cao",
            "#558b2f",
            "#cccccc",
          ],
          "fill-opacity": hideDensityFill ? 0 : opacity,
          "fill-outline-color": hideDensityFill ? "rgba(255,255,255,0.55)" : "#33691e",
        },
      };
    }
    return {
      id: "density-layer",
      type: "fill",
      paint: {
        "fill-color": [
          "match",
          ["get", "density_class"],
          "Thưa",
          "#a5d6a7",
          "Trung bình",
          "#43a047",
          "Dày",
          "#1b5e20",
          "#cccccc",
        ],
        "fill-opacity": hideDensityFill ? 0 : opacity,
        "fill-outline-color": hideDensityFill ? "rgba(255,255,255,0.55)" : "#0d3b12",
      },
    };
  }, [isCompare, opacity, hideDensityFill, densityLayerTarget]);

  const boundsToQuad = (bounds) => {
    if (!bounds || bounds.length !== 4) return null;
    const [w, s, e, n] = bounds;
    return [
      [w, n],
      [e, n],
      [e, s],
      [w, s],
    ];
  };

  const imageCoordinates = useMemo(() => boundsToQuad(previewBounds), [previewBounds]);
  const s2RefCoordinates = useMemo(() => boundsToQuad(s2RefBounds), [s2RefBounds]);
  const activeOverlayCoordinates = useMemo(() => boundsToQuad(activeOverlay?.bounds), [activeOverlay?.bounds]);
  const seasonalACoords = useMemo(
    () => boundsToQuad(seasonal?.layerA?.meta?.bounds),
    [seasonal?.layerA?.meta?.bounds]
  );
  const seasonalBCoords = useMemo(
    () => boundsToQuad(seasonal?.layerB?.meta?.bounds),
    [seasonal?.layerB?.meta?.bounds]
  );

  const s2FalsePaint = useMemo(
    () => ({
      "raster-opacity": s2RefKind === "false" ? s2Opacity : 0,
      "raster-opacity-transition": OVERLAY_TRANSITION_ZERO,
      "raster-fade-duration": 0,
      "raster-resampling": crispResampling,
      "raster-contrast": s2SharpEnhance ? 0.14 : 0,
      "raster-saturation": s2SharpEnhance ? 0.08 : 0,
    }),
    [s2RefKind, s2Opacity, crispResampling, s2SharpEnhance]
  );

  const s2SwirPaint = useMemo(
    () => ({
      "raster-opacity": s2RefKind === "swir" ? s2Opacity : 0,
      "raster-opacity-transition": OVERLAY_TRANSITION_ZERO,
      "raster-fade-duration": 0,
      "raster-resampling": crispResampling,
      "raster-contrast": s2SharpEnhance ? 0.14 : 0,
      "raster-saturation": s2SharpEnhance ? 0.08 : 0,
    }),
    [s2RefKind, s2Opacity, crispResampling, s2SharpEnhance]
  );

  const s2RgbPaint = useMemo(
    () => ({
      "raster-opacity": s2RefKind === "rgb" ? s2Opacity : 0,
      "raster-opacity-transition": OVERLAY_TRANSITION_ZERO,
      "raster-fade-duration": 0,
      "raster-resampling": crispResampling,
      "raster-contrast": s2SharpEnhance ? 0.16 : 0,
      "raster-saturation": s2SharpEnhance ? 0.18 : 0,
    }),
    [s2RefKind, s2Opacity, crispResampling, s2SharpEnhance]
  );

  const seasonalContrast = s2SharpEnhance ? (seasonal?.colorMode === "rgb" ? 0.14 : 0.12) : 0;
  const seasonalSat = s2SharpEnhance ? (seasonal?.colorMode === "rgb" ? 0.14 : 0.08) : 0;

  const seasonalAPaint = useMemo(
    () => ({
      "raster-opacity": seasonal?.layerA?.opacity ?? 1,
      "raster-opacity-transition": OVERLAY_TRANSITION_ZERO,
      "raster-fade-duration": 0,
      "raster-resampling": crispResampling,
      "raster-contrast": seasonalContrast,
      "raster-saturation": seasonalSat,
    }),
    [seasonal?.layerA?.opacity, crispResampling, seasonalContrast, seasonalSat]
  );

  const seasonalBPaint = useMemo(
    () => ({
      "raster-opacity":
        !seasonal?.layerB || seasonal?.compareMode === "split" ? 0 : (seasonal.layerB.opacity ?? 1),
      "raster-opacity-transition": OVERLAY_TRANSITION_ZERO,
      "raster-fade-duration": 0,
      "raster-resampling": crispResampling,
      "raster-contrast": seasonalContrast,
      "raster-saturation": seasonalSat,
    }),
    [seasonal?.layerB, seasonal?.compareMode, crispResampling, seasonalContrast, seasonalSat]
  );

  const activeOverlayPaint = useMemo(
    () => ({
      "raster-opacity": 0.72,
      "raster-opacity-transition": OVERLAY_TRANSITION_ZERO,
      "raster-fade-duration": 0,
      "raster-resampling": crispResampling,
    }),
    [crispResampling]
  );

  const classificationPaint = useMemo(
    () => ({
      "raster-opacity": opacity,
      "raster-fade-duration": 0,
      "raster-resampling": crispResampling,
    }),
    [opacity, crispResampling]
  );

  const interactiveLayerIds = useMemo(
    () => (isDrawing || effectiveHideAnalysis || !filteredGeojson ? [] : ["density-layer"]),
    [isDrawing, effectiveHideAnalysis, filteredGeojson]
  );

  const syncBasemapPaint = useCallback(() => {
    const mapObj = mapRef.current?.getMap?.();
    if (!mapObj || !mapObj.isStyleLoaded?.() || !mapObj.getLayer?.("basemap-raster-layer")) return;
    const bmCfg = getBasemapConfig(basemap);
    const z = viewState.zoom ?? 12;
    const resampling = z > (bmCfg.maxNativeZoom ?? 18) + 1.5 ? "nearest" : "linear";
    const enhanceSat = (basemap === "satellite" || basemap === "esri_satellite") && s2SharpEnhance;
    const key = `${basemap}:${resampling}:${enhanceSat ? 1 : 0}`;
    if (basemapPaintRef.current === key) return;
    basemapPaintRef.current = key;
    try {
      mapObj.setPaintProperty("basemap-raster-layer", "raster-resampling", resampling);
      mapObj.setPaintProperty("basemap-raster-layer", "raster-contrast", enhanceSat ? 0.16 : 0);
      mapObj.setPaintProperty("basemap-raster-layer", "raster-saturation", enhanceSat ? 0.14 : 0);
    } catch {
      basemapPaintRef.current = "";
    }
  }, [basemap, viewState.zoom, s2SharpEnhance]);

  useEffect(() => {
    basemapPaintRef.current = "";
  }, [basemap]);

  useEffect(() => {
    if (!webglUnavailable && !effective3D) {
      syncBasemapPaint();
    }
  }, [webglUnavailable, effective3D, syncBasemapPaint]);

  const showWebGLSplitOverlay =
    !webglUnavailable &&
    !effective3D &&
    !hideAnalysisLayers &&
    seasonalActive &&
    seasonal?.compareMode === "split" &&
    Boolean(seasonal?.layerB?.url && seasonal?.layerB?.meta?.bounds);

  const syncSplitImgRect = useCallback(() => {
    const img = splitImgRef.current;
    const bounds = seasonal?.layerB?.meta?.bounds;
    const mapObj = mapRef.current?.getMap?.();
    if (!img || !bounds || !mapObj?.project) return;
    const [w, s, e, n] = bounds;
    const tl = mapObj.project([w, n]);
    const br = mapObj.project([e, s]);
    if (!tl || !br) return;
    const left = Math.round(tl.x);
    const top = Math.round(tl.y);
    const width = Math.max(1, Math.round(br.x - tl.x));
    const height = Math.max(1, Math.round(br.y - tl.y));
    img.style.transform = `translate3d(${left}px, ${top}px, 0)`;
    img.style.width = `${width}px`;
    img.style.height = `${height}px`;
  }, [seasonal?.layerB?.meta?.bounds]);

  useEffect(() => {
    if (!showWebGLSplitOverlay) return undefined;
    const mapObj = mapRef.current?.getMap?.();
    syncSplitImgRect();
    if (!mapObj?.on) return undefined;
    mapObj.on("render", syncSplitImgRect);
    mapObj.on("resize", syncSplitImgRect);
    return () => {
      mapObj.off?.("render", syncSplitImgRect);
      mapObj.off?.("resize", syncSplitImgRect);
    };
  }, [showWebGLSplitOverlay, syncSplitImgRect, viewState]);

  const overlapCollection = useMemo(() => {
    if (!overlapConflictIds?.size || !labelDisplayPolygons?.features?.length) return null;
    const feats = labelDisplayPolygons.features.filter((f) => overlapConflictIds.has(f.id));
    return feats.length > 0 ? { type: "FeatureCollection", features: feats } : null;
  }, [overlapConflictIds, labelDisplayPolygons]);

  const activeHotspotCollection = useMemo(() => {
    if (activeOverlayKind === "none" || !activeOverlay?.hotspots?.length) return null;
    return {
      type: "FeatureCollection",
      features: activeOverlay.hotspots.map((h, i) => ({
        type: "Feature",
        properties: { idx: i + 1, uncertainty_pct: h.uncertainty_pct },
        geometry: { type: "Point", coordinates: [h.lng, h.lat] },
      })),
    };
  }, [activeOverlayKind, activeOverlay]);

  const handleMapClick = (event) => {
    if (isDrawing) return;
    if (showWebLabels && hideAnalysisLayers && onSelectLabelFeature && labelGeojson?.features?.length) {
      const hit = findClosestLabelFeature(labelGeojson.features, [event.lngLat.lng, event.lngLat.lat]);
      onSelectLabelFeature(hit ? hit.id : null);
      return;
    }
    const feature = event.features && event.features[0];
    if (feature) {
      setSelectedCell({
        longitude: event.lngLat.lng,
        latitude: event.lngLat.lat,
        properties: feature.properties,
      });
    } else {
      setSelectedCell(null);
    }
  };

  const handleMapDoubleClick = (event) => {
    if (isDrawing) {
      event.preventDefault();
    }
  };

  const handleMouseMove = useCallback(
    (event) => {
      if (isDrawing || effectiveHideAnalysis) {
        if (hoverStateRef.current) emitHoverInfo(null);
        return;
      }
      const feature = event.features && event.features[0];
      if (feature) {
        const cur = hoverStateRef.current;
        if (
          cur &&
          cur.properties === feature.properties &&
          Math.abs(cur.x - event.point.x) < 3 &&
          Math.abs(cur.y - event.point.y) < 3
        ) {
          return;
        }
        emitHoverInfo({
          x: event.point.x,
          y: event.point.y,
          properties: feature.properties,
        });
      } else if (hoverStateRef.current) {
        emitHoverInfo(null);
      }
    },
    [isDrawing, effectiveHideAnalysis, emitHoverInfo]
  );

  const selectedLabelEntry = useMemo(() => {
    if (!showWebLabels || !selectedLabelId || !labelGeojson?.features?.length) return null;
    const idx = labelGeojson.features.findIndex((f) => f.id === selectedLabelId);
    if (idx < 0) return null;
    const feat = labelGeojson.features[idx];
    const clsId = Number(feat.properties?.class_id || 1);
    const meta = getLabelClassMeta(clsId);
    const areaM2 = computeFeatureAreaM2(feat);
    const isLine = feat.geometry?.type === "LineString";
    const bufferM = Number(feat.properties?.buffer_m || 10);
    return { idx, feat, clsId, meta, areaM2, isLine, bufferM };
  }, [showWebLabels, selectedLabelId, labelGeojson]);

  const labelCountsByClass = useMemo(() => {
    const counts = { 1: 0, 2: 0, 3: 0, 4: 0 };
    for (const f of labelGeojson?.features || []) {
      const c = Number(f?.properties?.class_id || 0);
      if (c >= 1 && c <= 4) counts[c] += 1;
    }
    return counts;
  }, [labelGeojson]);

  const activeMapStyle = useMemo(() => buildMapLibreRasterStyle(basemap), [basemap]);
  const cursor = pointer.isPanning
    ? "grabbing"
    : pointer.isSpaceHeld
      ? "grab"
      : isDrawing
        ? labelTool === "edit"
          ? pointer.isActiveDrag
            ? "grabbing"
            : "pointer"
          : "crosshair"
        : isHoveringCell
          ? "pointer"
          : "grab";

  const handleFitBounds = () => {
    const bounds = hideAnalysisLayers && s2RefBounds
      ? s2RefBounds
      : computeGeometryBounds(compareData?.diff_geojson) ||
        computeGeometryBounds(densityGeojson) ||
        computeGeometryBounds(aoiGeojson) ||
        seasonal?.layerA?.meta?.bounds ||
        s2RefBounds;
    if (!bounds) return;
    const fit = computeFitView(bounds, mapWrapRef.current, !webglUnavailable);
    const mapObj = mapRef.current?.getMap?.();
    if (!webglUnavailable && !effective3D && mapObj?.easeTo) {
      mapObj.stop?.();
      mapObj.easeTo({ center: [fit.longitude, fit.latitude], zoom: fit.zoom, duration: 280 });
    } else {
      setViewState((prev) => ({
        ...prev,
        ...fit,
      }));
    }
  };

  const renderCellDetails = (props) => {
    if (isCompare) {
      const sign = Number(props.delta_pct) > 0 ? "+" : "";
      return (
        <>
          <strong>Biến động ô {props.grid_size_m || 50}×{props.grid_size_m || 50}m</strong>
          <div>
            Kỳ gốc → Kỳ đích: <strong>{props.base_pct}% → {props.target_pct}%</strong>
          </div>
          <div>
            Chênh lệch: <strong>{sign}{props.delta_pct}% ({props.change_type})</strong>
          </div>
        </>
      );
    }
    return (
      <>
        <strong>Ô lưới {props.grid_size_m || 50}×{props.grid_size_m || 50}m</strong>
        <div>
          Mật độ tràm: <strong>{props.melaleuca_pct ?? 0}%</strong> ({props.melaleuca_level4 || props.density_class})
        </div>
        {props.soft_density_pct !== undefined && (
          <div>
            Mật độ mềm (Sub-pixel): <strong>{props.soft_density_pct}%</strong>
          </div>
        )}
        {props.wetland_grass_pct !== undefined && (
          <div>
            Cỏ ngập nước: <strong>{props.wetland_grass_pct}%</strong> ({props.grass_density_class})
          </div>
        )}
      </>
    );
  };

  return (
    <div
      ref={mapWrapRef}
      tabIndex={0}
      data-map-zoom={(viewState.zoom ?? 12).toFixed(2)}
      data-map-lon={(viewState.longitude ?? 105.55).toFixed(6)}
      data-map-lat={(viewState.latitude ?? 10.71).toFixed(6)}
      data-map-bearing={(viewState.bearing ?? 0).toFixed(1)}
      onPointerDownCapture={useParentPointer ? pointer.handlePointerDown : undefined}
      onPointerMove={useParentPointer ? pointer.handleContainerPointerMove : undefined}
      onPointerLeave={useParentPointer ? pointer.handleContainerPointerLeave : undefined}
      onContextMenu={(e) => {
        if (isDrawing || pointer.wasRecentRightPan()) e.preventDefault();
      }}
      onDoubleClick={useParentPointer ? pointer.handleDoubleClick : undefined}
      style={{
        width: "100%",
        height: "100%",
        position: "relative",
        background: "#e8edf2",
        outline: "none",
        touchAction: "none",
      }}
    >
      <ErrorBoundary
        title="Lỗi render bản đồ WebGL / 3D"
        onReset={() => {
          setMapError("");
          if (viewMode === "3d") onViewModeChange("2d");
        }}
      >
        {webglUnavailable ? (
          <Fallback2DMap
            viewState={viewState}
            onViewStateChange={setViewState}
            basemap={basemap}
            aoiFeature={aoiFeature}
            filteredGeojson={filteredGeojson}
            isCompare={isCompare}
            opacity={opacity}
            showClassification={showClassification}
            previewPngUrl={previewPngUrl}
            previewBounds={previewBounds}
            s2RefUrl={s2RefUrl}
            s2FalseUrl={s2FalseUrl}
            s2RgbUrl={s2RgbUrl}
            s2RefBounds={s2RefBounds}
            s2RefKind={s2RefKind}
            s2SharpEnhance={s2SharpEnhance}
            seasonal={!hideAnalysisLayers ? seasonal : null}
            syncSatelliteColors={syncSatelliteColors}
            hideAnalysisLayers={effectiveHideAnalysis}
            activeOverlay={activeOverlay}
            activeOverlayKind={activeOverlayKind}
            overlapConflictIds={overlapConflictIds}
            labelGeojson={labelGeojson}
            showWebLabels={showWebLabels}
            isDrawing={isDrawing}
            drawTarget={drawTarget}
            labelTool={labelTool}
            lineBufferM={lineBufferM}
            autoSnapLabels={autoSnapLabels}
            s2GridOrigin={s2GridOrigin}
            selectedLabelId={selectedLabelId}
            draftCoords={draftCoords}
            drawColor={drawColor}
            onAddDraftPoint={onAddDraftPoint}
            onFinishDrawing={onFinishDrawing}
            onCompleteLabelRing={onCompleteLabelRing}
            onClusterBoxComplete={onClusterBoxComplete}
            onMagicWandClick={onMagicWandClick}
            onProbeColorClick={onProbeColorClick}
            onSelectLabelFeature={onSelectLabelFeature}
            onBeginLabelEdit={onBeginLabelEdit}
            onUpdateLabelFeatureRing={onUpdateLabelFeatureRing}
            onBoundsChange={onBoundsChange}
            onSelectCell={setSelectedCell}
            onHoverCell={emitHoverInfo}
            onSpacePanActivity={onSpacePanActivity}
          />
        ) : effective3D ? (
          <>
            <Suspense fallback={null}>
              <Deck3DMap
                viewState={viewState}
                onViewStateChange={setViewState}
                activeMapStyle={activeMapStyle}
                filteredGeojson={filteredGeojson}
                hideAnalysisLayers={hideAnalysisLayers}
                opacity={opacity}
                isCompare={isCompare}
                hasHover={isHoveringCell}
                onHoverInfo={emitHoverInfo}
                onSelectCell={setSelectedCell}
                onDeckError={(err) => {
                  const msg = err?.message || "Lỗi khởi tạo chế độ 3D WebGL";
                  const lower = msg.toLowerCase();
                  // Only a context-creation failure means WebGL is truly unavailable; other
                  // deck.gl errors (e.g. transient GPU resets) must not latch the 2D fallback.
                  if (lower.includes("webgl") && lower.includes("context")) {
                    setWebglUnavailable(true);
                  }
                  setMapError(msg);
                  onViewModeChange("2d");
                }}
                onMapError={(evt) => {
                  const msg = evt?.error?.message || "Không tải được nền bản đồ";
                  const lower = msg.toLowerCase();
                  const typeStr = `${evt?.type || ""} ${evt?.error?.type || ""}`;
                  if (typeStr.includes("webglcontextlost") || lower.includes("context lost")) {
                    // Transient: MapLibre usually restores by itself; never latch for a lost context.
                    setMapError("Mất ngữ cảnh WebGL tạm thời — đang chờ khôi phục, nếu không sẽ tự thử lại.");
                    return;
                  }
                  if (
                    typeStr.includes("webglcontextcreationerror") ||
                    (lower.includes("webgl") && lower.includes("creat"))
                  ) {
                    setWebglUnavailable(true);
                    setMapError("Trình duyệt chưa bật WebGL — đã tự chuyển sang bản đồ 2D dự phòng.");
                    return;
                  }
                  setMapError(msg);
                }}
              />
            </Suspense>
            <div
              data-map-ui="true"
              style={{
                position: "absolute",
                top: 16,
                right: 16,
                display: "flex",
                flexDirection: "column",
                borderRadius: 6,
                overflow: "hidden",
                boxShadow: "0 1px 4px rgba(0,0,0,0.25)",
                background: "#fff",
                zIndex: 6,
              }}
            >
              <button
                type="button"
                title="Phóng to"
                onClick={() => setViewState((prev) => ({ ...prev, zoom: Math.min(19, (prev.zoom ?? 12) + 1) }))}
                style={{ width: 30, height: 30, border: "none", borderBottom: "1px solid #eee", background: "#fff", cursor: "pointer", fontWeight: 700 }}
              >
                +
              </button>
              <button
                type="button"
                title="Thu nhỏ"
                onClick={() => setViewState((prev) => ({ ...prev, zoom: Math.max(5, (prev.zoom ?? 12) - 1) }))}
                style={{ width: 30, height: 30, border: "none", background: "#fff", cursor: "pointer", fontWeight: 700 }}
              >
                −
              </button>
            </div>
          </>
        ) : (
          <Map
            ref={mapRef}
            {...viewState}
            onMove={(evt) => setViewState(evt.viewState)}
            minZoom={5}
            maxZoom={19}
            pixelRatio={MAP_PIXEL_RATIO}
            antialias={true}
            mapStyle={activeMapStyle}
            style={MAP_FULL_STYLE}
            cursor={cursor}
            dragPan={!isDrawing}
            boxZoom={!isDrawing}
            dragRotate={false}
            touchPitch={false}
            pitchWithRotate={false}
            keyboard={false}
            interactiveLayerIds={interactiveLayerIds}
            doubleClickZoom={!isDrawing}
            onClick={handleMapClick}
            onDblClick={handleMapDoubleClick}
            onMouseMove={handleMouseMove}
            onMouseLeave={() => emitHoverInfo(null)}
            onStyleData={() => syncBasemapPaint()}
            onLoad={() => {
              setMapError("");
              syncBasemapPaint();
              syncSplitImgRect();
              if (onBoundsChange && mapRef.current?.getBounds) {
                const b = mapRef.current.getBounds();
                onBoundsChange([
                  Number(b.getWest().toFixed(6)),
                  Number(b.getSouth().toFixed(6)),
                  Number(b.getEast().toFixed(6)),
                  Number(b.getNorth().toFixed(6)),
                ]);
              }
            }}
            onError={(evt) => {
              const msg = evt?.error?.message || "Không khởi tạo được WebGL hoặc nền bản đồ";
              const lower = msg.toLowerCase();
              const typeStr = `${evt?.type || ""} ${evt?.error?.type || ""}`;
              if (typeStr.includes("webglcontextlost") || lower.includes("context lost")) {
                setMapError("Mất ngữ cảnh WebGL tạm thời — đang chờ khôi phục, nếu không sẽ tự thử lại.");
                return;
              }
              if (
                typeStr.includes("webglcontextcreationerror") ||
                (lower.includes("webgl") && lower.includes("creat"))
              ) {
                setWebglUnavailable(true);
                setMapError("Trình duyệt chưa bật WebGL — đã tự chuyển sang bản đồ 2D dự phòng.");
                return;
              }
              setMapError(msg);
            }}
          >
            <NavigationControl position="top-right" />
            <ScaleControl position="bottom-left" unit="metric" />

            {!hideAnalysisLayers && seasonalActive && seasonal?.layerA?.url && seasonalACoords && (
              seasonal.layerA.tilesUrl ? (
                <Source
                  key={`sa-${seasonal.layerA.tilesUrl}`}
                  id="seasonal-a-src"
                  type="raster"
                  tiles={[seasonal.layerA.tilesUrl]}
                  tileSize={256}
                  bounds={seasonal.layerA.meta.bounds}
                  minzoom={8}
                  maxzoom={19}
                >
                  <Layer id="seasonal-a-layer" type="raster" paint={seasonalAPaint} />
                </Source>
              ) : (
                <Source
                  key={`sa-img-${seasonal.layerA.url}`}
                  id="seasonal-a-src"
                  type="image"
                  url={seasonal.layerA.url}
                  coordinates={seasonalACoords}
                >
                  <Layer id="seasonal-a-layer" type="raster" paint={seasonalAPaint} />
                </Source>
              )
            )}

            {!hideAnalysisLayers &&
              seasonalActive &&
              seasonal?.layerB?.url &&
              seasonalBCoords && (
                seasonal.layerB.tilesUrl ? (
                  <Source
                    key={`sb-${seasonal.layerB.tilesUrl}`}
                    id="seasonal-b-src"
                    type="raster"
                    tiles={[seasonal.layerB.tilesUrl]}
                    tileSize={256}
                    bounds={seasonal.layerB.meta.bounds}
                    minzoom={8}
                    maxzoom={19}
                  >
                    <Layer id="seasonal-b-layer" type="raster" paint={seasonalBPaint} />
                  </Source>
                ) : (
                  <Source
                    key={`sb-img-${seasonal.layerB.url}`}
                    id="seasonal-b-src"
                    type="image"
                    url={seasonal.layerB.url}
                    coordinates={seasonalBCoords}
                  >
                    <Layer id="seasonal-b-layer" type="raster" paint={seasonalBPaint} />
                  </Source>
                )
              )}

            {(s2RefKind === "false" || isPeekingRgb) && s2RefBounds && (s2FalseTilesUrl || s2FalseUrl || s2RefUrl) && (
              s2FalseTilesUrl ? (
                <Source
                  key={`s2f-${s2FalseTilesUrl}`}
                  id="s2-ref-false"
                  type="raster"
                  tiles={[s2FalseTilesUrl]}
                  tileSize={256}
                  bounds={s2RefBounds}
                  minzoom={8}
                  maxzoom={19}
                >
                  <Layer id="s2-ref-false-layer" type="raster" paint={s2FalsePaint} />
                </Source>
              ) : s2RefCoordinates ? (
                <Source id="s2-ref-false" type="image" url={s2FalseUrl || s2RefUrl} coordinates={s2RefCoordinates}>
                  <Layer id="s2-ref-false-layer" type="raster" paint={s2FalsePaint} />
                </Source>
              ) : null
            )}

            {s2RefKind === "swir" && s2SwirUrl && s2RefCoordinates && (
              <Source id="s2-ref-swir" type="image" url={s2SwirUrl} coordinates={s2RefCoordinates}>
                <Layer id="s2-ref-swir-layer" type="raster" paint={s2SwirPaint} />
              </Source>
            )}

            {s2RefKind === "rgb" && s2RefBounds && (s2RgbTilesUrl || s2RgbUrl) && (
              s2RgbTilesUrl ? (
                <Source
                  key={`s2r-${s2RgbTilesUrl}`}
                  id="s2-ref-rgb"
                  type="raster"
                  tiles={[s2RgbTilesUrl]}
                  tileSize={256}
                  bounds={s2RefBounds}
                  minzoom={8}
                  maxzoom={19}
                >
                  <Layer id="s2-ref-rgb-layer" type="raster" paint={s2RgbPaint} />
                </Source>
              ) : s2RefCoordinates ? (
                <Source id="s2-ref-rgb" type="image" url={s2RgbUrl} coordinates={s2RefCoordinates}>
                  <Layer id="s2-ref-rgb-layer" type="raster" paint={s2RgbPaint} />
                </Source>
              ) : null
            )}

            {labeledBlocksGeojson && (
              <Source id="labeled-1km-blocks" type="geojson" data={labeledBlocksGeojson}>
                <Layer
                  id="labeled-1km-blocks-fill"
                  type="fill"
                  paint={{ "fill-color": "#0ea5e9", "fill-opacity": 0.05 }}
                />
                <Layer
                  id="labeled-1km-blocks-line"
                  type="line"
                  paint={{
                    "line-color": "#0284c7",
                    "line-width": 1.25,
                    "line-opacity": 0.55,
                    "line-dasharray": [4, 3],
                  }}
                />
              </Source>
            )}

            {activeOverlayKind !== "none" && activeOverlayCoordinates && (
              <Source
                id="active-learning-overlay"
                type="image"
                url={activeOverlayKind === "pred" ? activeOverlay.predUrl : activeOverlay.uncertaintyUrl}
                coordinates={activeOverlayCoordinates}
              >
                <Layer id="active-learning-overlay-layer" type="raster" paint={activeOverlayPaint} />
              </Source>
            )}

            {activeHotspotCollection && (
              <Source id="active-learning-hotspots" type="geojson" data={activeHotspotCollection}>
                <Layer
                  id="active-learning-hotspots-layer"
                  type="circle"
                  paint={{
                    "circle-radius": 7,
                    "circle-color": "#e11d48",
                    "circle-stroke-color": "#ffffff",
                    "circle-stroke-width": 2,
                  }}
                />
              </Source>
            )}

            {overlapCollection && (
              <Source id="overlap-conflict-outline" type="geojson" data={overlapCollection}>
                <Layer
                  id="overlap-conflict-layer"
                  type="line"
                  paint={{
                    "line-color": "#ff1744",
                    "line-width": 3,
                    "line-dasharray": [3, 2],
                  }}
                />
              </Source>
            )}

            {aoiFeature && (
              <Source id="aoi-data" type="geojson" data={aoiFeature}>
                <Layer {...AOI_FILL_STYLE} />
                <Layer {...AOI_OUTLINE_STYLE} />
              </Source>
            )}

            {!effectiveHideAnalysis && showClassification && !isCompare && previewPngUrl && imageCoordinates && (
              <Source id="classification-preview" type="image" url={previewPngUrl} coordinates={imageCoordinates}>
                <Layer id="classification-preview-layer" type="raster" paint={classificationPaint} />
              </Source>
            )}

            {!effectiveHideAnalysis && filteredGeojson && (
              <Source id="density-data" type="geojson" data={filteredGeojson}>
                <Layer {...densityLayerStyle} />
              </Source>
            )}

            {labelDisplayPolygons?.features?.length > 0 && (
              <Source id="web-labels-data" type="geojson" data={labelDisplayPolygons}>
                <Layer {...webLabelFillStyle} />
                <Layer {...webLabelOutlineStyle} />
              </Source>
            )}

            {labelCenterlines && (
              <Source id="web-labels-centerlines" type="geojson" data={labelCenterlines}>
                <Layer
                  id="web-labels-centerlines-layer"
                  type="line"
                  paint={{ "line-color": "#ffffff", "line-width": 1.6, "line-dasharray": [3, 2] }}
                />
              </Source>
            )}

            {selectedLabelCollections && (
              <>
                <Source id="sel-label-outline" type="geojson" data={selectedLabelCollections.outline}>
                  <Layer
                    id="sel-label-outline-halo"
                    type="line"
                    paint={{ "line-color": "#ffffff", "line-width": 4.5 }}
                  />
                  <Layer
                    id="sel-label-outline-core"
                    type="line"
                    paint={{ "line-color": "#ffeb3b", "line-width": 2.4 }}
                  />
                </Source>
                {drawTarget === "label" && labelTool === "edit" && (
                  <>
                    <Source id="sel-label-midpoints" type="geojson" data={selectedLabelCollections.midpoints}>
                      <Layer
                        id="sel-label-midpoints-layer"
                        type="circle"
                        paint={{
                          "circle-radius": 4,
                          "circle-color": "rgba(255,255,255,0.85)",
                          "circle-stroke-color": "#37474f",
                          "circle-stroke-width": 1.2,
                        }}
                      />
                    </Source>
                    <Source id="sel-label-vertices" type="geojson" data={selectedLabelCollections.vertices}>
                      <Layer
                        id="sel-label-vertices-layer"
                        type="circle"
                        paint={{
                          "circle-radius": 5.5,
                          "circle-color": "#ffffff",
                          "circle-stroke-color": "#e65100",
                          "circle-stroke-width": 2,
                        }}
                      />
                    </Source>
                  </>
                )}
              </>
            )}

            {draftLineFeature && (
              <Source id="draft-line-data" type="geojson" data={draftLineFeature}>
                <Layer {...activeDraftLineStyle} />
              </Source>
            )}

            {draftPointsCollection && (
              <Source id="draft-points-data" type="geojson" data={draftPointsCollection}>
                <Layer {...activeDraftPointsStyle} />
              </Source>
            )}

            {activeReviewFeature && (
              <Source id="disagreement-review-data" type="geojson" data={activeReviewFeature}>
                <Layer
                  id="disagreement-review-fill"
                  type="fill"
                  paint={{
                    "fill-color": "#f43f5e",
                    "fill-opacity": 0.24,
                  }}
                />
                <Layer
                  id="disagreement-review-outline"
                  type="line"
                  paint={{
                    "line-color": "#facc15",
                    "line-width": 3,
                  }}
                />
              </Source>
            )}

            {selectedCell && (
              <Popup
                longitude={selectedCell.longitude}
                latitude={selectedCell.latitude}
                anchor="bottom"
                closeOnClick={false}
                onClose={() => setSelectedCell(null)}
              >
                <div style={{ fontFamily: "system-ui, sans-serif", fontSize: 12, lineHeight: 1.5 }}>
                  {renderCellDetails(selectedCell.properties)}
                </div>
              </Popup>
            )}
          </Map>
        )}
      </ErrorBoundary>

      {showWebGLSplitOverlay && (
        <div
          style={{
            position: "absolute",
            inset: 0,
            clipPath: `inset(0 0 0 ${seasonal.splitPct}%)`,
            pointerEvents: "none",
            zIndex: 2,
            overflow: "hidden",
          }}
        >
          <img
            ref={splitImgRef}
            src={seasonal.layerB.previewUrl || seasonal.layerB.url}
            alt="Ảnh GEE Kỳ B 10m"
            decoding="async"
            draggable={false}
            style={{
              position: "absolute",
              top: 0,
              left: 0,
              maxWidth: "none",
              transformOrigin: "0 0",
              imageRendering: crispResampling === "nearest" ? "pixelated" : "auto",
              filter: s2SharpEnhance
                ? seasonal.colorMode === "rgb"
                  ? "contrast(1.14) saturate(1.14)"
                  : "contrast(1.12) saturate(1.08)"
                : undefined,
              pointerEvents: "none",
            }}
          />
        </div>
      )}

      {!hideAnalysisLayers &&
        !effective3D &&
        seasonalActive &&
        seasonal?.compareMode === "split" &&
        seasonal?.layerA &&
        seasonal?.layerB && (
          <SeasonalSplitDivider
            containerRef={mapWrapRef}
            splitPct={seasonal.splitPct}
            onChangeSplitPct={seasonal.setSplitPct}
            slotA={seasonal.slots.a}
            slotB={seasonal.slots.b}
          />
        )}

      {swipeCompareEnabled &&
        !effective3D &&
        s2RefBounds &&
        (s2RgbUrl || s2FalseUrl) &&
        (() => {
          const nw = lngLatToScreen(s2RefBounds[0], s2RefBounds[3]);
          const se = lngLatToScreen(s2RefBounds[2], s2RefBounds[1]);
          if (!nw || !se) return null;
          const imgW = Math.max(1, se[0] - nw[0]);
          const imgH = Math.max(1, se[1] - nw[1]);
          const rightUrl =
            seasonal?.layerB?.previewUrl ||
            seasonal?.layerB?.url ||
            (s2RefKind === "rgb"
              ? s2FalsePreviewUrl || s2FalseUrl || s2RefUrl
              : s2RgbPreviewUrl || s2RgbUrl);
          if (!rightUrl) return null;
          const leftLabel = s2RefKind === "rgb" ? "RGB Thật" : "B8-B4-B3 (Mùa khô)";
          const rightLabel = seasonal?.layerB?.url ? "Mùa lũ / Kỳ B" : s2RefKind === "rgb" ? "B8-B4-B3" : "RGB Thật";
          return (
            <>
              <div
                style={{
                  position: "absolute",
                  inset: 0,
                  clipPath: `inset(0 0 0 ${swipeSplitPct}%)`,
                  pointerEvents: "none",
                  zIndex: 3,
                  overflow: "hidden",
                }}
              >
                <img
                  src={rightUrl}
                  alt={rightLabel}
                  draggable={false}
                  style={{
                    position: "absolute",
                    left: nw[0],
                    top: nw[1],
                    width: imgW,
                    height: imgH,
                    maxWidth: "none",
                    imageRendering: crispResampling === "nearest" ? "pixelated" : "auto",
                    pointerEvents: "none",
                  }}
                />
              </div>
              <div
                data-map-ui="true"
                onPointerDown={(e) => {
                  e.preventDefault();
                  e.stopPropagation();
                  const wrap = mapWrapRef.current;
                  if (!wrap || !onChangeSwipeSplitPct) return;
                  const onMove = (ev) => {
                    const rect = wrap.getBoundingClientRect();
                    const pct = Math.max(5, Math.min(95, ((ev.clientX - rect.left) / Math.max(1, rect.width)) * 100));
                    onChangeSwipeSplitPct(Math.round(pct));
                  };
                  const onUp = () => {
                    window.removeEventListener("pointermove", onMove);
                    window.removeEventListener("pointerup", onUp);
                  };
                  window.addEventListener("pointermove", onMove);
                  window.addEventListener("pointerup", onUp);
                }}
                title="Kéo trái/phải để so sánh 2 lớp ảnh ngay khi vẽ nhãn"
                style={{
                  position: "absolute",
                  top: 0,
                  bottom: 0,
                  left: `${swipeSplitPct}%`,
                  width: 3,
                  background: "#f59e0b",
                  boxShadow: "0 0 6px rgba(0,0,0,0.45)",
                  cursor: "ew-resize",
                  zIndex: 12,
                  transform: "translateX(-50%)",
                }}
              >
                <div
                  style={{
                    position: "absolute",
                    top: "50%",
                    left: "50%",
                    transform: "translate(-50%, -50%)",
                    background: "#f59e0b",
                    color: "#111827",
                    fontSize: 11,
                    fontWeight: 800,
                    padding: "4px 6px",
                    borderRadius: 999,
                    whiteSpace: "nowrap",
                    boxShadow: "0 2px 6px rgba(0,0,0,0.3)",
                  }}
                >
                  ⇄
                </div>
              </div>
              <div
                style={{
                  position: "absolute",
                  top: 52,
                  left: "50%",
                  transform: "translateX(-50%)",
                  zIndex: 12,
                  pointerEvents: "none",
                  display: "flex",
                  gap: 10,
                  fontSize: 10.5,
                  fontWeight: 700,
                  background: "rgba(15, 23, 42, 0.78)",
                  color: "#f8fafc",
                  padding: "3px 10px",
                  borderRadius: 999,
                }}
              >
                <span>◀ {leftLabel}</span>
                <span style={{ color: "#fbbf24" }}>|</span>
                <span>{rightLabel} ▶</span>
              </div>
            </>
          );
        })()}

      {(mapError || webglUnavailable) && (
        <div
          style={{
            position: "absolute",
            bottom: 16,
            left: "50%",
            transform: "translateX(-50%)",
            pointerEvents: "none",
            background: "#fff8e1",
            border: "1px solid #ffd54f",
            color: "#795548",
            padding: "6px 12px",
            borderRadius: 6,
            fontFamily: "system-ui, sans-serif",
            fontSize: 11,
            zIndex: 12,
            maxWidth: 420,
            textAlign: "center",
          }}
        >
          {mapError || "Trình duyệt đang tắt WebGL — đang dùng bản đồ 2D dự phòng."}
          {webglUnavailable && (
            <button
              type="button"
              onClick={retryWebGL}
              style={{
                display: "block",
                margin: "6px auto 0",
                padding: "3px 10px",
                fontSize: 11,
                fontWeight: 700,
                borderRadius: 4,
                border: "1px solid #795548",
                background: "#fff",
                color: "#795548",
                cursor: "pointer",
                pointerEvents: "auto",
              }}
            >
              ↻ Thử lại WebGL
            </button>
          )}
        </div>
      )}

      <HoverTooltipBox
        subscribeHover={subscribeHover}
        getHover={getHover}
        hidden={Boolean(selectedCell)}
        renderDetails={renderCellDetails}
      />

      {(webglUnavailable || viewMode === "3d") && selectedCell && (
        <div
          data-map-ui="true"
          style={{
            position: "absolute",
            top: 70,
            right: 16,
            background: "rgba(255,255,255,0.96)",
            padding: "10px 12px",
            borderRadius: 8,
            boxShadow: "0 2px 10px rgba(0,0,0,0.2)",
            fontFamily: "system-ui, sans-serif",
            fontSize: 12,
            lineHeight: 1.5,
            zIndex: 10,
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", gap: 12 }}>
            <div>{renderCellDetails(selectedCell.properties)}</div>
            <button
              type="button"
              onClick={() => setSelectedCell(null)}
              style={{ border: "none", background: "transparent", cursor: "pointer", fontWeight: 700 }}
            >
              ×
            </button>
          </div>
        </div>
      )}

      {!webglUnavailable && viewMode !== "3d" && (
        <LiveDrawOverlay
          subscribePreview={pointer.subscribePreview}
          getPreview={pointer.getPreview}
          lngLatToScreen={lngLatToScreen}
          isDrawing={isDrawing}
          drawColor={drawColor}
        />
      )}

      {/* Top-left Mini QGIS Floating Stack (Quick-Edit / Active Tool Pill + AI Verdict) */}
      {(selectedLabelEntry || drawTarget === "label" || inspectLoading || inspectResult) && (
        <div
          style={{
            position: "absolute",
            top: 16,
            left: sidebarCollapsed ? 192 : 404,
            maxWidth: sidebarCollapsed
              ? "clamp(220px, calc(100% - 570px), 680px)"
              : "clamp(220px, calc(100% - 780px), 560px)",
            display: "flex",
            flexDirection: "column",
            alignItems: "flex-start",
            gap: 6,
            zIndex: 9,
            pointerEvents: "none",
          }}
        >
          {selectedLabelEntry ? (
            <div
              data-map-ui="true"
              style={{
                pointerEvents: "auto",
                background: "rgba(255, 255, 255, 0.96)",
                border: `2px solid ${selectedLabelEntry.meta.color}`,
                borderRadius: 8,
                padding: "6px 9px",
                boxShadow: "0 3px 12px rgba(0,0,0,0.22)",
                display: "flex",
                alignItems: "center",
                gap: 6,
                flexWrap: "wrap",
                fontFamily: "system-ui, sans-serif",
                fontSize: 11.5,
              }}
            >
          <span
            style={{
              width: 11,
              height: 11,
              borderRadius: 3,
              background: getEffectiveLabelColor(selectedLabelEntry.clsId, { s2RefKind, syncSatelliteColors }),
              border: "1px solid rgba(0,0,0,0.22)",
              flexShrink: 0,
            }}
          />
          <strong style={{ color: "#111827" }}>#{selectedLabelEntry.idx + 1}</strong>
          <select
            value={selectedLabelEntry.clsId}
            onChange={(e) =>
              onChangeLabelFeatureClass?.(selectedLabelEntry.feat.id, Number(e.target.value))
            }
            style={{
              padding: "3px 6px",
              fontSize: 11.5,
              fontWeight: 600,
              borderRadius: 4,
              border: "1px solid #cbd5e1",
              background: "#fff",
              cursor: "pointer",
            }}
          >
            {LABEL_CLASSES.map((c) => (
              <option key={c.id} value={c.id}>
                {c.id}: {c.name}
              </option>
            ))}
          </select>
          <span style={{ color: "#475569", fontWeight: 600 }}>
            {selectedLabelEntry.isLine
              ? `Đường • rộng ${selectedLabelEntry.bufferM * 2}m (${formatAreaLabel(selectedLabelEntry.areaM2)})`
              : formatAreaLabel(selectedLabelEntry.areaM2)}
          </span>
          {selectedLabelEntry.isLine && onChangeLineWidth && (
            <div style={{ display: "flex", gap: 3 }}>
              {[
                { radius: 5, label: "10m" },
                { radius: 10, label: "20m" },
              ].map((opt) => (
                <button
                  key={opt.radius}
                  type="button"
                  title={`Đặt vùng đệm bán kính ${opt.radius}m (rộng ${opt.label})`}
                  onClick={() => onChangeLineWidth(selectedLabelEntry.feat.id, opt.radius)}
                  style={{
                    padding: "2px 5px",
                    fontSize: 10,
                    borderRadius: 4,
                    border:
                      selectedLabelEntry.bufferM === opt.radius
                        ? "1px solid #00695c"
                        : "1px solid #cbd5e1",
                    background: selectedLabelEntry.bufferM === opt.radius ? "#00695c" : "#f8fafc",
                    color: selectedLabelEntry.bufferM === opt.radius ? "#fff" : "#334155",
                    fontWeight: 700,
                    cursor: "pointer",
                  }}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          )}
          {(selectedLabelEntry.feat.properties?.source === "ai_prelabel" ||
            selectedLabelEntry.feat.properties?.source === "kmeans_cluster") && (
            <span
              style={{
                background: "#e0f2fe",
                color: "#0369a1",
                padding: "1px 5px",
                borderRadius: 4,
                fontSize: 10,
                fontWeight: 700,
              }}
            >
              Mồi AI
            </span>
          )}
          {onInspectFeature && (
            <button
              type="button"
              disabled={inspectLoading}
              title="AI phân tích phổ B8-B4-B3 và dự đoán lớp phủ của hình này"
              onClick={() => onInspectFeature(selectedLabelEntry.feat)}
              style={{
                padding: "3px 7px",
                fontSize: 11,
                borderRadius: 4,
                border: "1px solid #0284c7",
                background: "#e0f2fe",
                color: "#0369a1",
                fontWeight: 700,
                cursor: inspectLoading ? "wait" : "pointer",
              }}
            >
              {inspectLoading ? "Đang soi..." : "AI Soi phổ"}
            </button>
          )}
          {onSelectLabelTool && labelTool !== "edit" && (
            <button
              type="button"
              onClick={() => onSelectLabelTool("edit")}
              style={{
                padding: "3px 7px",
                fontSize: 11,
                borderRadius: 4,
                border: "1px solid #d97706",
                background: "#fffbeb",
                color: "#b45309",
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              Sửa đỉnh
            </button>
          )}
          {onStartPeekRgb && (
            <button
              type="button"
              onPointerDown={(e) => {
                e.preventDefault();
                onStartPeekRgb();
              }}
              onPointerUp={onStopPeekRgb}
              onPointerCancel={onStopPeekRgb}
              title="Nhấn giữ chuột (hoặc giữ phím R) để xem nhanh Màu Thật RGB"
              style={{
                padding: "3px 6px",
                fontSize: 10.5,
                borderRadius: 4,
                border: isPeekingRgb ? "1px solid #d97706" : "1px solid #0284c7",
                background: isPeekingRgb ? "#fef3c7" : "#f0f9ff",
                color: isPeekingRgb ? "#92400e" : "#0369a1",
                fontWeight: 700,
                cursor: "pointer",
                userSelect: "none",
              }}
            >
              {isPeekingRgb ? "RGB..." : "👁 RGB"}
            </button>
          )}
          {onShrinkLabelCore && !selectedLabelEntry.isLine && (
            <button
              type="button"
              title="Thu gọn biên vào lõi 10m để loại bỏ pixel rìa lai tạp"
              onClick={() => onShrinkLabelCore(selectedLabelEntry.feat.id)}
              style={{
                padding: "3px 7px",
                fontSize: 11,
                borderRadius: 4,
                border: "1px solid #80cbc4",
                background: "#f0fdfa",
                color: "#0f766e",
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              ⊙ Thu lõi -10m
            </button>
          )}
          {onCloneLabelFeature && (
            <button
              type="button"
              title="Nhân bản hình này sang cạnh bên"
              onClick={() => onCloneLabelFeature(selectedLabelEntry.feat.id)}
              style={{
                padding: "3px 7px",
                fontSize: 11,
                borderRadius: 4,
                border: "1px solid #90caf9",
                background: "#eff6ff",
                color: "#1d4ed8",
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              ⧉ Nhân bản
            </button>
          )}
          <button
            type="button"
            onClick={() => onDeleteLabelFeature?.(selectedLabelEntry.feat.id)}
            style={{
              padding: "3px 7px",
              fontSize: 11,
              borderRadius: 4,
              border: "1px solid #ef9a9a",
              background: "#fef2f2",
              color: "#b91c1c",
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            Xóa
          </button>
          <button
            type="button"
            title="Bỏ chọn"
            onClick={() => onDeselectLabel?.()}
            style={{
              padding: "2px 6px",
              fontSize: 11,
              borderRadius: 4,
              border: "1px solid #cbd5e1",
              background: "#f8fafc",
              color: "#475569",
              cursor: "pointer",
            }}
          >
            ✕
          </button>
        </div>
      ) : drawTarget === "label" ? (
        <div
          data-map-ui="true"
          style={{
            pointerEvents: "auto",
            background: "rgba(17, 24, 39, 0.86)",
            color: "#f8fafc",
            borderRadius: 7,
            padding: "5px 9px",
            fontSize: 11,
            display: "flex",
            alignItems: "center",
            gap: 8,
            fontFamily: "system-ui, sans-serif",
            boxShadow: "0 2px 8px rgba(0,0,0,0.22)",
          }}
        >
          <span>
            <strong>
              {labelTool === "rect"
                ? "Kéo ô"
                : labelTool === "cluster"
                  ? "Bóc màu K-Means"
                  : labelTool === "lasso"
                    ? "Tự do"
                    : labelTool === "line"
                      ? `Vẽ Đường (rộng ${lineBufferM * 2}m)`
                      : labelTool === "probe"
                        ? "Soi màu AI"
                        : labelTool === "poly"
                          ? "Chấm đỉnh"
                          : labelTool === "wand"
                            ? "Đũa thần"
                            : "Sửa đỉnh"}
            </strong>{" "}
            • Chuột phải kéo map
          </span>
          {(labelTool === "poly" && draftCoords.length >= 3) ||
          (labelTool === "line" && draftCoords.length >= 2) ? (
            <button
              type="button"
              onClick={onFinishDrawing}
              style={{
                padding: "2px 7px",
                fontSize: 10.5,
                borderRadius: 4,
                border: "none",
                background: "#16a34a",
                color: "#fff",
                fontWeight: 700,
                cursor: "pointer",
              }}
            >
              Chốt ({draftCoords.length}đ)
            </button>
          ) : null}
          {onStartPeekRgb && (
            <button
              type="button"
              onPointerDown={(e) => {
                e.preventDefault();
                onStartPeekRgb();
              }}
              onPointerUp={onStopPeekRgb}
              onPointerCancel={onStopPeekRgb}
              title="Nhấn giữ chuột (hoặc giữ phím R) để xem nhanh Màu Thật RGB"
              style={{
                padding: "2px 7px",
                fontSize: 10.5,
                borderRadius: 4,
                border: isPeekingRgb ? "1px solid #f59e0b" : "1px solid rgba(255,255,255,0.35)",
                background: isPeekingRgb ? "#fbbf24" : "rgba(255,255,255,0.12)",
                color: isPeekingRgb ? "#111827" : "#f8fafc",
                fontWeight: 700,
                cursor: "pointer",
                userSelect: "none",
              }}
            >
              {isPeekingRgb ? "Đang soi RGB..." : "👁 Giữ soi RGB (R)"}
            </button>
          )}
          {onToggleShowWebLabels && (
            <button
              type="button"
              onClick={() => onToggleShowWebLabels((v) => !v)}
              title="Ẩn/hiện lớp nhãn (phím H) để soi rõ từng pixel ảnh vệ tinh"
              style={{
                padding: "2px 6px",
                fontSize: 10.5,
                borderRadius: 4,
                border: "1px solid rgba(255,255,255,0.28)",
                background: showWebLabels ? "rgba(255,255,255,0.12)" : "#dc2626",
                color: "#f8fafc",
                cursor: "pointer",
              }}
            >
              {showWebLabels ? "Ẩn nhãn (H)" : "Hiện nhãn (H)"}
            </button>
          )}
          {onStopDrawing && (
            <button
              type="button"
              onClick={onStopDrawing}
              style={{
                padding: "2px 6px",
                fontSize: 10.5,
                borderRadius: 4,
                border: "1px solid rgba(255,255,255,0.28)",
                background: "transparent",
                color: "#e2e8f0",
                cursor: "pointer",
              }}
            >
              Dừng (Esc)
            </button>
          )}
        </div>
      ) : null}

      {(inspectLoading || inspectResult) && (
        <div
          data-map-ui="true"
          style={{
            pointerEvents: "auto",
            background: "rgba(255, 255, 255, 0.97)",
            border:
              inspectResult?.is_mixed_pixel || inspectResult?.verdict === "mismatch"
                ? "1.5px solid #ef6c00"
                : "1.5px solid #0284c7",
            borderRadius: 8,
            padding: "7px 10px",
            boxShadow: "0 4px 14px rgba(0,0,0,0.18)",
            fontFamily: "system-ui, sans-serif",
            fontSize: 11,
          }}
        >
          {inspectLoading ? (
            <span style={{ color: "#0369a1", fontWeight: 600 }}>
              Đang đọc phổ Sentinel-2 B8-B4-B3 & mô hình AI...
            </span>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                  <span
                    style={{
                      padding: "1px 6px",
                      borderRadius: 4,
                      fontWeight: 700,
                      fontSize: 10.5,
                      background:
                        inspectResult.verdict === "match"
                          ? "#dcfce7"
                          : inspectResult.verdict === "mismatch"
                            ? "#fee2e2"
                            : "#fef3c7",
                      color:
                        inspectResult.verdict === "match"
                          ? "#166534"
                          : inspectResult.verdict === "mismatch"
                            ? "#991b1b"
                            : "#92400e",
                    }}
                  >
                    {inspectResult.verdict === "match"
                      ? "AI Khớp lớp"
                      : inspectResult.verdict === "mismatch"
                        ? "Nghi gán nhầm lớp!"
                        : "Phổ lai / Gần nhau"}
                  </span>
                  <span style={{ color: "#334155", fontWeight: 600 }}>
                    NDVI {inspectResult.stats?.mean_ndvi} • MNDWI {inspectResult.stats?.mean_mndwi} • B8 {inspectResult.stats?.mean_b8} ({inspectResult.pixels_10m} px)
                  </span>
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
                  {inspectResult.suggested_class_id != null && onApplyInspectClass && (
                    <button
                      type="button"
                      onClick={() => onApplyInspectClass(inspectResult.suggested_class_id)}
                      style={{
                        padding: "2px 7px",
                        fontSize: 10.5,
                        fontWeight: 700,
                        borderRadius: 4,
                        border: "none",
                        background: "#0f766e",
                        color: "#fff",
                        cursor: "pointer",
                      }}
                    >
                      ✓ Xác nhận lớp {inspectResult.suggested_class_id}
                    </button>
                  )}
                  {onDismissInspect && (
                    <button
                      type="button"
                      onClick={onDismissInspect}
                      style={{ border: "none", background: "transparent", cursor: "pointer", color: "#64748b", fontWeight: 700 }}
                    >
                      ✕
                    </button>
                  )}
                </div>
              </div>
              {inspectResult.stats && (
                <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 6, background: "#f8fafc", padding: "4px 6px", borderRadius: 4, border: "1px solid #e2e8f0" }}>
                  {[
                    { k: "B3", val: inspectResult.stats.mean_b3, max: 3500, col: "#16a34a" },
                    { k: "B4", val: inspectResult.stats.mean_b4, max: 3500, col: "#dc2626" },
                    { k: "B8 (NIR)", val: inspectResult.stats.mean_b8, max: 4500, col: "#9333ea" },
                    { k: "B11 (SWIR)", val: inspectResult.stats.mean_b11, max: 4000, col: "#d97706" },
                  ].map((b) => {
                    const wPct = b.val != null ? Math.min(100, Math.max(4, Math.round((Number(b.val) / b.max) * 100))) : 0;
                    return (
                      <div key={b.k} style={{ fontSize: 9.5 }}>
                        <div style={{ display: "flex", justifyContent: "space-between", color: "#475569" }}>
                          <strong>{b.k}</strong>
                          <span>{b.val ?? "–"}</span>
                        </div>
                        <div style={{ height: 4, background: "#e2e8f0", borderRadius: 2, overflow: "hidden", marginTop: 2 }}>
                          <div style={{ width: `${wPct}%`, height: "100%", background: b.col }} />
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
              {inspectResult.mixed_pixel_message && (
                <div style={{ color: "#c2410c", background: "#fff7ed", padding: "3px 6px", borderRadius: 4, fontSize: 10.5 }}>
                  {inspectResult.mixed_pixel_message}
                </div>
              )}
              <div style={{ display: "flex", gap: 5, flexWrap: "wrap", alignItems: "center" }}>
                <span style={{ color: "#475569", fontWeight: 600 }}>
                  {inspectResult.suggested_class_id
                    ? `AI đã chọn sẵn lớp ${inspectResult.suggested_class_id} (bấm để xác nhận/đổi):`
                    : "AI gợi ý (click để áp dụng):"}
                </span>
                {(inspectResult.suggestions || []).map((cand, i) => {
                  const cm = getLabelClassMeta(cand.class_id);
                  const stops = getClassSatelliteStops(cand.class_id, s2RefKind === "rgb" ? "rgb" : "false");
                  const effColor = getEffectiveLabelColor(cand.class_id, { s2RefKind, syncSatelliteColors });
                  return (
                    <button
                      key={cand.class_id}
                      type="button"
                      title={cand.reason}
                      onClick={() => onApplyInspectClass?.(cand.class_id)}
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: 4,
                        padding: "3px 7px",
                        borderRadius: 5,
                        border: i === 0 ? `1.5px solid ${effColor}` : "1px solid #cbd5e1",
                        background: i === 0 ? "#f8fafc" : "#fff",
                        color: "#0f172a",
                        fontSize: 11,
                        fontWeight: i === 0 ? 700 : 500,
                        cursor: "pointer",
                      }}
                    >
                      <span
                        style={{
                          width: 16,
                          height: 9,
                          borderRadius: 2,
                          background: `linear-gradient(90deg, ${stops.lo}, ${stops.mid}, ${stops.hi})`,
                          border: "1px solid rgba(0,0,0,0.2)",
                        }}
                      />
                      <span
                        style={{
                          width: 8,
                          height: 8,
                          borderRadius: 2,
                          background: effColor,
                          border: "1px solid rgba(0,0,0,0.2)",
                        }}
                      />
                      <span>{cand.class_id}: {cm.name.split(" / ")[0]}</span>
                      <span style={{ color: "#0369a1", fontWeight: 700 }}>{cand.confidence}%</span>
                    </button>
                  );
                })}
              </div>
              {inspectResult.suggestions?.[0]?.reason && (
                <div style={{ fontSize: 10, color: "#475569" }}>
                  Lý do hàng đầu: {inspectResult.suggestions[0].reason}
                </div>
              )}
            </div>
          )}
        </div>
      )}
        </div>
      )}

      {/* Top-right Map Layer Controls */}
      <div
        data-map-ui="true"
        style={{
          position: "absolute",
          top: 16,
          right: 54,
          background: "rgba(255, 255, 255, 0.95)",
          padding: "8px 10px",
          borderRadius: 8,
          boxShadow: "0 2px 10px rgba(0,0,0,0.16)",
          fontFamily: "system-ui, sans-serif",
          fontSize: 12,
          display: "flex",
          flexDirection: "column",
          gap: 6,
          zIndex: 5,
          maxWidth: 310,
        }}
      >
        <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
          {BASEMAPS.map((bm) => (
            <button
              key={bm.id}
              type="button"
              onClick={() => onBasemapChange(bm.id)}
              style={{
                padding: "4px 7px",
                fontSize: 11,
                borderRadius: 4,
                border: "1px solid #ccc",
                background: basemap === bm.id ? "#1b5e20" : "#fff",
                color: basemap === bm.id ? "#fff" : "#333",
                cursor: "pointer",
              }}
            >
              {bm.label}
            </button>
          ))}
        </div>

        {!hideAnalysisLayers && (
          <SeasonalImageryControl
            seasonal={seasonal}
            hasAnalysisData={Boolean(densityGeojson?.features?.length || previewPngUrl)}
          />
        )}

        <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
          <button
            type="button"
            onClick={handleFitBounds}
            title={hideAnalysisLayers && s2RefBounds ? "Phóng tới toàn cảnh ảnh Sentinel-2 2025 VQG Tràm Chim" : "Phóng tới vùng AOI / kết quả"}
            style={{
              padding: "3px 8px",
              fontSize: 11,
              borderRadius: 4,
              border: "1px solid #1b5e20",
              background: "#f1f8e9",
              color: "#1b5e20",
              cursor: "pointer",
            }}
          >
            {hideAnalysisLayers && s2RefBounds ? "Zoom vùng S2" : "Zoom AOI"}
          </button>
          <button
            type="button"
            disabled={isDrawing || webglUnavailable}
            title={webglUnavailable ? "Cần bật WebGL để dùng 3D deck.gl" : "Chuyển 2D / 3D"}
            onClick={() => onViewModeChange(viewMode === "2d" ? "3d" : "2d")}
            style={{
              padding: "3px 8px",
              fontSize: 11,
              fontWeight: 600,
              borderRadius: 4,
              border: "1px solid #1b5e20",
              background: webglUnavailable
                ? "#eeeeee"
                : viewMode === "3d"
                  ? "#ef6c00"
                  : "#fff",
              color: webglUnavailable
                ? "#888888"
                : viewMode === "3d"
                  ? "#fff"
                  : "#1b5e20",
              cursor: isDrawing || webglUnavailable ? "not-allowed" : "pointer",
            }}
          >
            {webglUnavailable ? "2D (Không WebGL)" : viewMode === "3d" ? "3D deck.gl" : "2D"}
          </button>
          {(s2RefKind !== "none" || seasonalActive || basemap === "satellite") && (
            <button
              type="button"
              onClick={() => setS2SharpEnhance((v) => !v)}
              title="Tăng độ nét & tách tương phản ảnh vệ tinh theo thời gian thực (bấm để đổi Nét cao / Gốc)"
              style={{
                padding: "3px 7px",
                fontSize: 10.5,
                fontWeight: 700,
                borderRadius: 4,
                border: s2SharpEnhance ? "1px solid #0f766e" : "1px solid #cbd5e1",
                background: s2SharpEnhance ? "#ccfbf1" : "#fff",
                color: s2SharpEnhance ? "#0f766e" : "#475569",
                cursor: "pointer",
              }}
            >
              {s2SharpEnhance ? "✨ Nét cao" : "Ảnh gốc"}
            </button>
          )}
        </div>

        <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 11 }}>
          <span>Độ mờ: {Math.round(opacity * 100)}%</span>
          <input
            type="range"
            min="0.1"
            max="1"
            step="0.05"
            value={opacity}
            onChange={(e) => onOpacityChange(Number(e.target.value))}
            style={{ flex: 1 }}
          />
        </label>

        {!effectiveHideAnalysis && !isCompare && previewPngUrl && viewMode === "2d" && (
          <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11, cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={showClassification}
              onChange={(e) => onToggleClassification(e.target.checked)}
            />
            <span>Hiện lớp phân loại 10m</span>
          </label>
        )}

        {!effectiveHideAnalysis && !isCompare && densityGeojson && (
          <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
            {["Thưa", "Trung bình", "Dày"].map((cls) => {
              const active = visibleClasses[cls] !== false;
              return (
                <button
                  key={cls}
                  type="button"
                  onClick={() => onToggleClass(cls)}
                  style={{
                    fontSize: 11,
                    padding: "2px 6px",
                    borderRadius: 4,
                    border: active ? "1px solid #1b5e20" : "1px solid #ccc",
                    background: active ? "#e8f5e9" : "#f5f5f5",
                    color: active ? "#1b5e20" : "#999",
                    cursor: "pointer",
                  }}
                >
                  {cls}
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Bottom-right Legend */}
      <div
        data-map-ui="true"
        data-tour="map-legend"
        style={{
          position: "absolute",
          bottom: hideAnalysisLayers ? 16 : 28,
          right: 16,
          background: "rgba(255, 255, 255, 0.94)",
          padding: hideAnalysisLayers ? "7px 9px" : "10px 12px",
          borderRadius: 8,
          boxShadow: "0 2px 8px rgba(0,0,0,0.16)",
          fontFamily: "system-ui, sans-serif",
          fontSize: hideAnalysisLayers ? 11 : 12,
          zIndex: 6,
        }}
      >
        {hideAnalysisLayers ? (
          <div style={{ minWidth: legendCollapsed ? 185 : 310, maxWidth: 385 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, marginBottom: legendCollapsed ? 0 : 5 }}>
              <span style={{ fontWeight: 700, color: isPeekingRgb ? "#b45309" : "#00695c", fontSize: 11.5 }}>
                {isPeekingRgb
                  ? "Đang soi Màu Thật RGB (buông tay về B8-B4-B3)"
                  : `Nối màu Vệ tinh ⇄ Số (${s2RefKind === "rgb" ? "RGB" : s2RefKind === "none" ? "B8-B4-B3 • S2 tắt" : "B8-B4-B3"})`}
              </span>
              <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
                {!legendCollapsed && onToggleSyncSatelliteColors && (
                  <button
                    type="button"
                    onClick={() => onToggleSyncSatelliteColors((v) => !v)}
                    title="Bật để màu nhãn trên bản đồ đồng nhất trực tiếp với dải màu vệ tinh S2"
                    style={{
                      padding: "2px 6px",
                      fontSize: 10,
                      borderRadius: 4,
                      border: syncSatelliteColors ? "1px solid #0f766e" : "1px solid #cbd5e1",
                      background: syncSatelliteColors ? "#0f766e" : "#f8fafc",
                      color: syncSatelliteColors ? "#fff" : "#334155",
                      fontWeight: 700,
                      cursor: "pointer",
                    }}
                  >
                    {syncSatelliteColors ? "Đồng nhất S2" : "Màu chuẩn"}
                  </button>
                )}
                <button
                  type="button"
                  title={legendCollapsed ? "Mở bảng đối chiếu màu" : "Thu gọn bảng màu"}
                  onClick={() => setLegendCollapsed((c) => !c)}
                  style={{
                    padding: "1px 6px",
                    fontSize: 11,
                    borderRadius: 4,
                    border: "1px solid #cbd5e1",
                    background: "#fff",
                    color: "#475569",
                    fontWeight: 700,
                    cursor: "pointer",
                  }}
                >
                  {legendCollapsed ? "+" : "–"}
                </button>
              </div>
            </div>
            {!legendCollapsed && (
              <>
                <div style={{ display: "grid", gridTemplateColumns: "46px 28px 1fr 42px", gap: "3px 6px", alignItems: "center", fontSize: 9.5, color: "#64748b", marginBottom: 3, padding: "0 4px" }}>
                  <span>Ảnh S2</span>
                  <span>Nhãn</span>
                  <span>Màu vệ tinh → Cách khoanh</span>
                  <span style={{ textAlign: "right" }}>Mẫu</span>
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                  {LABEL_CLASSES.map((lc) => {
                    const stops = getClassSatelliteStops(lc.id, s2RefKind === "rgb" ? "rgb" : "false");
                    const effColor = getEffectiveLabelColor(lc.id, { s2RefKind, syncSatelliteColors });
                    const activeCls = selectedLabelEntry ? selectedLabelEntry.clsId : Number(selectedLabelClass);
                    const isActiveRow = activeCls === lc.id;
                    const curCount = labelCountsByClass[lc.id] || 0;
                    const doneTarget = curCount >= RECOMMENDED_SAMPLES_PER_CLASS;
                    return (
                      <button
                        key={lc.id}
                        type="button"
                        title={`${lc.id}: ${lc.name} — ${lc.colorHint} → ${lc.drawAction}`}
                        onClick={() => onPickLabelClass?.(lc.id)}
                        style={{
                          display: "grid",
                          gridTemplateColumns: "46px 28px 1fr 42px",
                          gap: 6,
                          alignItems: "center",
                          textAlign: "left",
                          padding: "3px 4px",
                          borderRadius: 5,
                          border: isActiveRow ? `1.5px solid ${effColor}` : "1px solid transparent",
                          background: isActiveRow ? "#f0fdfa" : "transparent",
                          cursor: "pointer",
                        }}
                      >
                        <span
                          style={{
                            width: 46,
                            height: 13,
                            borderRadius: 3,
                            border: "1px solid rgba(0,0,0,0.28)",
                            background: `linear-gradient(90deg, ${stops.lo} 0%, ${stops.mid} 50%, ${stops.hi} 100%)`,
                            display: "inline-block",
                          }}
                        />
                        <span
                          style={{
                            width: 12,
                            height: 12,
                            borderRadius: 2,
                            border: "1px solid rgba(0,0,0,0.28)",
                            background: effColor,
                            display: "inline-block",
                          }}
                        />
                        <span style={{ fontSize: 10.5, lineHeight: 1.25, color: "#1e293b", minWidth: 0 }}>
                          <strong style={{ display: "block", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                            {lc.id}: {lc.name.split(" / ")[0]} — <span style={{ color: "#0f766e" }}>{lc.colorHint}</span>
                          </strong>
                          <span style={{ fontSize: 9.5, color: "#64748b", display: "block" }}>{lc.drawAction}</span>
                        </span>
                        <span
                          title={`Mỗi lớp nên khoanh 15–20 mảng lõi (hiện có ${curCount})`}
                          style={{
                            fontSize: 9.5,
                            fontWeight: 700,
                            textAlign: "right",
                            padding: "1px 4px",
                            borderRadius: 4,
                            background: doneTarget ? "#dcfce7" : curCount > 0 ? "#e0f2fe" : "#f1f5f9",
                            color: doneTarget ? "#166534" : curCount > 0 ? "#0369a1" : "#64748b",
                          }}
                        >
                          {curCount}/{RECOMMENDED_SAMPLES_PER_CLASS}{doneTarget ? "✓" : ""}
                        </span>
                      </button>
                    );
                  })}
                </div>
                <div style={{ marginTop: 5, padding: "4px 6px", borderRadius: 5, background: "#f0fdf4", border: "1px solid #bbf7d0", fontSize: 9.5, color: "#166534", lineHeight: 1.35 }}>
                  <strong>3 nguyên tắc vàng:</strong> Chỉ khoanh lõi &ldquo;rõ như ban ngày&rdquo; (15–20 mảng/lớp) • Bỏ qua chỗ lem nhem mép ranh (để lớp 0) • Kênh/đê dùng <strong>Đường</strong>.
                </div>
              </>
            )}
          </div>
        ) : (
          <>
            <div style={{ fontWeight: 600, marginBottom: 6 }}>
              {isCompare ? "Biến động mật độ (2 kỳ)" : "Mật độ rừng tràm (50×50m)"}
            </div>
            {(isCompare
              ? [
                  { label: "Tăng (≥ +5%)", color: "#2e7d32" },
                  { label: "Ổn định (-5% .. +5%)", color: "#cfd8dc" },
                  { label: "Giảm (≤ -5%)", color: "#d32f2f" },
                ]
              : [
                  { label: "Thưa (< 30%)", color: "#a5d6a7" },
                  { label: "Trung bình (30–60%)", color: "#43a047" },
                  { label: "Dày (≥ 60%)", color: "#1b5e20" },
                ]
            ).map((item) => (
              <div key={item.label} style={{ display: "flex", alignItems: "center", gap: 8, marginTop: 4 }}>
                <span
                  style={{
                    width: 14,
                    height: 14,
                    display: "inline-block",
                    background: item.color,
                    border: "1px solid #555",
                    borderRadius: 2,
                  }}
                />
                <span>{item.label}</span>
              </div>
            ))}
            {!isCompare && showClassification && previewPngUrl && (
              <div style={{ marginTop: 8, paddingTop: 6, borderTop: "1px solid #e0e0e0", fontSize: 11 }}>
                <div style={{ fontWeight: 600, marginBottom: 4 }}>Lớp phủ 10m (4 lớp)</div>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "3px 8px" }}>
                  {[
                    { label: "Rừng tràm", color: "#16a34a" },
                    { label: "Cỏ ngập nước", color: "#facc15" },
                    { label: "Mặt nước", color: "#0284c7" },
                    { label: "Đất trống / Đê kênh", color: "#9333ea" },
                  ].map((lc) => (
                    <div key={lc.label} style={{ display: "flex", alignItems: "center", gap: 5 }}>
                      <span style={{ width: 11, height: 11, background: lc.color, display: "inline-block", borderRadius: 2 }} />
                      <span>{lc.label}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
});

export default DensityMap;
