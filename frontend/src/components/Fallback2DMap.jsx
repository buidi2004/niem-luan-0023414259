import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { getBasemapConfig } from "./basemaps";
import LiveDrawOverlay from "./LiveDrawOverlay";
import { computeLineBufferRing, findClosestLabelFeature, getEffectiveLabelColor, getLabelClassMeta, pointInRing } from "./labelClasses";
import { useMiniQgisPointer } from "./useMiniQgisPointer";

const TILE_SIZE = 256;
// Seasonal/reference overlays are single <img> elements the size of the park extent:
// at zoom 18 that box is ~26k px wide, beyond the browser ~16k raster cap, so Chrome
// downscales then stretches it (vertical smearing). Zoom 17 keeps the box (~13k px) under the cap.
const FALLBACK_MAX_ZOOM = 17;

function lngToWorldX(lng, zoom) {
  return ((lng + 180) / 360) * TILE_SIZE * Math.pow(2, zoom);
}

function latToWorldY(lat, zoom) {
  const clamped = Math.max(-85.051128, Math.min(85.051128, lat));
  const sinLat = Math.sin((clamped * Math.PI) / 180);
  const ratio = 0.5 - Math.log((1 + sinLat) / (1 - sinLat)) / (4 * Math.PI);
  return ratio * TILE_SIZE * Math.pow(2, zoom);
}

function worldToLngLat(wx, wy, zoom) {
  const scale = TILE_SIZE * Math.pow(2, zoom);
  const lng = (wx / scale) * 360 - 180;
  const n = Math.PI - (2 * Math.PI * wy) / scale;
  const lat = (180 / Math.PI) * Math.atan(0.5 * (Math.exp(n) - Math.exp(-n)));
  return [lng, lat];
}

function getFeatureStyle(props, isCompare) {
  if (isCompare) {
    if (props?.change_type === "Tăng") return { fill: "#2e7d32", stroke: "#1b5e20" };
    if (props?.change_type === "Giảm") return { fill: "#d32f2f", stroke: "#b71c1c" };
    return { fill: "#cfd8dc", stroke: "#546e7a" };
  }
  if (props?.density_class === "Thưa") return { fill: "#a5d6a7", stroke: "#2e7d32" };
  if (props?.density_class === "Trung bình") return { fill: "#43a047", stroke: "#1b5e20" };
  if (props?.density_class === "Dày") return { fill: "#1b5e20", stroke: "#0d3b12" };
  return { fill: "#cccccc", stroke: "#666666" };
}

const Fallback2DMap = memo(function Fallback2DMap({
  viewState,
  onViewStateChange,
  basemap,
  aoiFeature,
  filteredGeojson,
  isCompare,
  opacity,
  showClassification,
  previewPngUrl,
  previewBounds,
  s2RefUrl,
  s2FalseUrl,
  s2RgbUrl,
  s2RefBounds,
  s2RefKind = "false",
  s2SharpEnhance = true,
  seasonal = null,
  syncSatelliteColors = true,
  hideAnalysisLayers = false,
  activeOverlay = null,
  activeOverlayKind = "none",
  overlapConflictIds = null,
  labelGeojson,
  showWebLabels,
  isDrawing,
  drawTarget,
  labelTool = "rect",
  lineBufferM = 5,
  autoSnapLabels = true,
  s2GridOrigin,
  selectedLabelId,
  draftCoords,
  drawColor = "#d84315",
  onAddDraftPoint,
  onFinishDrawing,
  onCompleteLabelRing,
  onClusterBoxComplete,
  onMagicWandClick,
  onProbeColorClick,
  onSelectLabelFeature,
  onBeginLabelEdit,
  onUpdateLabelFeatureRing,
  onBoundsChange,
  onSelectCell,
  onHoverCell,
  onSpacePanActivity,
}) {
  const containerRef = useRef(null);
  const canvasRef = useRef(null);
  const overlayCanvasRef = useRef(null);
  const lastHoverRef = useRef(-1);
  const wheelRafRef = useRef(0);
  const wheelPendingRef = useRef({ deltaZ: 0, sx: 0, sy: 0 });
  const [size, setSize] = useState({ width: 1000, height: 700 });
  const [hoveredIdx, setHoveredIdx] = useState(-1);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return undefined;
    const updateSize = () => {
      if (el.clientWidth && el.clientHeight) {
        setSize({ width: el.clientWidth, height: el.clientHeight });
      }
    };
    updateSize();
    if (typeof ResizeObserver !== "undefined") {
      const obs = new ResizeObserver(updateSize);
      obs.observe(el);
      return () => obs.disconnect();
    }
    window.addEventListener("resize", updateSize);
    return () => window.removeEventListener("resize", updateSize);
  }, []);

  const zoom = Math.min(viewState.zoom ?? 12, FALLBACK_MAX_ZOOM);
  const centerWX = lngToWorldX(viewState.longitude ?? 105.55, zoom);
  const centerWY = latToWorldY(viewState.latitude ?? 10.71, zoom);
  const originX = centerWX - size.width / 2;
  const originY = centerWY - size.height / 2;

  useEffect(() => {
    if (!onBoundsChange) return;
    const [w, n] = worldToLngLat(originX, originY, zoom);
    const [e, s] = worldToLngLat(originX + size.width, originY + size.height, zoom);
    onBoundsChange([Number(w.toFixed(6)), Number(s.toFixed(6)), Number(e.toFixed(6)), Number(n.toFixed(6))]);
  }, [originX, originY, size.width, size.height, zoom, onBoundsChange]);

  const screenToLngLat = useCallback(
    (sx, sy) => worldToLngLat(originX + sx, originY + sy, zoom),
    [originX, originY, zoom]
  );

  const lngLatToScreen = useCallback(
    (lng, lat) => [lngToWorldX(lng, zoom) - originX, latToWorldY(lat, zoom) - originY],
    [originX, originY, zoom]
  );

  const handlePanDeltaPx = useCallback(
    (dx, dy) => {
      onViewStateChange((prev) => {
        const curZ = prev.zoom ?? 12;
        const cWX = lngToWorldX(prev.longitude ?? 105.55, curZ);
        const cWY = latToWorldY(prev.latitude ?? 10.71, curZ);
        const [newLng, newLat] = worldToLngLat(cWX - dx, cWY - dy, curZ);
        return { ...prev, longitude: newLng, latitude: newLat };
      });
    },
    [onViewStateChange]
  );

  const findHitFeature = useCallback(
    (lng, lat) => {
      const features = filteredGeojson?.features || [];
      for (let i = features.length - 1; i >= 0; i -= 1) {
        const ring = features[i].geometry?.coordinates?.[0];
        if (ring && pointInRing(lng, lat, ring)) {
          return { index: i, feature: features[i] };
        }
      }
      return null;
    },
    [filteredGeojson]
  );

  const zoomAtScreenPoint = useCallback(
    (sx, sy, deltaZ) => {
      const el = containerRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      onViewStateChange((prev) => {
        const curZ = prev.zoom ?? 12;
        const nextZ = Math.max(5, Math.min(FALLBACK_MAX_ZOOM, Number((curZ + deltaZ).toFixed(2))));
        if (nextZ === curZ) return prev;
        const cWX = lngToWorldX(prev.longitude ?? 105.55, curZ);
        const cWY = latToWorldY(prev.latitude ?? 10.71, curZ);
        const [cursorLng, cursorLat] = worldToLngLat(
          cWX - rect.width / 2 + sx,
          cWY - rect.height / 2 + sy,
          curZ
        );
        const targetCursorWX = lngToWorldX(cursorLng, nextZ);
        const targetCursorWY = latToWorldY(cursorLat, nextZ);
        const [newCenterLng, newCenterLat] = worldToLngLat(
          targetCursorWX - (sx - rect.width / 2),
          targetCursorWY - (sy - rect.height / 2),
          nextZ
        );
        return { ...prev, longitude: newCenterLng, latitude: newCenterLat, zoom: nextZ };
      });
    },
    [onViewStateChange]
  );

  const handleDoubleClickZoom = useCallback(
    (sx, sy) => zoomAtScreenPoint(sx, sy, 1),
    [zoomAtScreenPoint]
  );

  const pointer = useMiniQgisPointer({
    enabled: true,
    containerRef,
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
    onPanDeltaPx: handlePanDeltaPx,
    onDoubleClickZoom: handleDoubleClickZoom,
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
    onInspectHover: (sx, sy, coord) => {
      if (hideAnalysisLayers) {
        if (lastHoverRef.current !== -1) {
          lastHoverRef.current = -1;
          setHoveredIdx(-1);
        }
        onHoverCell(null);
        return;
      }
      const hit = findHitFeature(coord[0], coord[1]);
      if (hit) {
        if (lastHoverRef.current !== hit.index) {
          lastHoverRef.current = hit.index;
          setHoveredIdx(hit.index);
        }
        onHoverCell({ x: sx, y: sy, properties: hit.feature.properties });
      } else {
        if (lastHoverRef.current !== -1) {
          lastHoverRef.current = -1;
          setHoveredIdx(-1);
        }
        onHoverCell(null);
      }
    },
    onInspectClick: (_sx, _sy, coord) => {
      if (showWebLabels && hideAnalysisLayers && onSelectLabelFeature) {
        const labelHit = findClosestLabelFeature(labelGeojson?.features || [], coord);
        onSelectLabelFeature(labelHit ? labelHit.id : null);
        return;
      }
      if (hideAnalysisLayers) {
        onSelectCell(null);
        return;
      }
      const hit = findHitFeature(coord[0], coord[1]);
      if (hit) {
        onSelectCell({ longitude: coord[0], latitude: coord[1], properties: hit.feature.properties });
      } else {
        onSelectCell(null);
      }
    },
  });

  // Non-passive rAF-coalesced wheel zoom anchored cleanly at cursor
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return undefined;
    const flushWheel = () => {
      wheelRafRef.current = 0;
      const { deltaZ, sx, sy } = wheelPendingRef.current;
      wheelPendingRef.current.deltaZ = 0;
      if (Math.abs(deltaZ) >= 0.01) {
        zoomAtScreenPoint(sx, sy, Math.max(-0.75, Math.min(0.75, deltaZ)));
      }
    };
    const onWheel = (e) => {
      e.preventDefault();
      const rect = el.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;
      const scaleFactor = e.deltaMode === 1 ? 0.16 : 0.004;
      const deltaZ = Math.max(-0.6, Math.min(0.6, -e.deltaY * scaleFactor));
      if (Math.abs(deltaZ) < 0.01) return;
      wheelPendingRef.current.deltaZ += deltaZ;
      wheelPendingRef.current.sx = sx;
      wheelPendingRef.current.sy = sy;
      if (!wheelRafRef.current) {
        wheelRafRef.current = requestAnimationFrame(flushWheel);
      }
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => {
      el.removeEventListener("wheel", onWheel);
      if (wheelRafRef.current) {
        cancelAnimationFrame(wheelRafRef.current);
        wheelRafRef.current = 0;
      }
    };
  }, [zoomAtScreenPoint]);

  const basemapCfg = getBasemapConfig(basemap);
  const basemapOverZoom = zoom > (basemapCfg.maxNativeZoom ?? 16) + 0.2;

  const tiles = useMemo(() => {
    const maxNative = basemapCfg.maxNativeZoom ?? 16;
    const tz = Math.max(2, Math.min(maxNative, Math.floor(zoom + 0.35)));
    const tilePx = TILE_SIZE * Math.pow(2, zoom - tz);
    const maxIdx = Math.pow(2, tz) - 1;
    const minTX = Math.max(0, Math.floor(originX / tilePx));
    const maxTX = Math.min(maxIdx, Math.floor((originX + size.width) / tilePx));
    const minTY = Math.max(0, Math.floor(originY / tilePx));
    const maxTY = Math.min(maxIdx, Math.floor((originY + size.height) / tilePx));

    const list = [];
    for (let tx = minTX; tx <= maxTX; tx += 1) {
      for (let ty = minTY; ty <= maxTY; ty += 1) {
        const url = basemapCfg.tileUrl
          .replace("{z}", String(tz))
          .replace("{x}", String(tx))
          .replace("{y}", String(ty));
        const left = Math.round(tx * tilePx - originX);
        const top = Math.round(ty * tilePx - originY);
        const right = Math.round((tx + 1) * tilePx - originX);
        const bottom = Math.round((ty + 1) * tilePx - originY);
        list.push({
          key: `${basemapCfg.id}-${tz}-${tx}-${ty}`,
          url,
          left,
          top,
          width: Math.max(1, right - left),
          height: Math.max(1, bottom - top),
        });
      }
    }
    return list;
  }, [basemapCfg, zoom, originX, originY, size.width, size.height]);

  const canvasDpr = typeof window !== "undefined" ? Math.min(2, Math.max(window.devicePixelRatio || 1, 2)) : 2;
  // 10 m source pixels: pixelated rendering at deep zoom looks like huge blocks, and a CSS
  // filter would defeat it anyway, so always let the browser interpolate smoothly.
  const s2ImageRendering = "auto";
  // Smooth resampling no longer conflicts with CSS filters, so enhancement can stay on at
  // every zoom level (it only sharpens perception of the interpolated image).
  const s2Filter = s2SharpEnhance
    ? s2RefKind === "rgb"
      ? "contrast(1.14) saturate(1.16)"
      : "contrast(1.12) saturate(1.08)"
    : undefined;
  const seasonalFilter = s2SharpEnhance
    ? seasonal?.colorMode === "rgb"
      ? "contrast(1.14) saturate(1.14)"
      : "contrast(1.12) saturate(1.08)"
    : undefined;

  const computeRect = useCallback(
    (bounds) => {
      if (!bounds || bounds.length !== 4) return null;
      const [w, s, e, n] = bounds;
      const x0 = Math.round((lngToWorldX(w, zoom) - originX) * canvasDpr) / canvasDpr;
      const y0 = Math.round((latToWorldY(n, zoom) - originY) * canvasDpr) / canvasDpr;
      const x1 = Math.round((lngToWorldX(e, zoom) - originX) * canvasDpr) / canvasDpr;
      const y1 = Math.round((latToWorldY(s, zoom) - originY) * canvasDpr) / canvasDpr;
      return {
        left: x0,
        top: y0,
        width: Math.max(1, x1 - x0),
        height: Math.max(1, y1 - y0),
      };
    },
    [zoom, originX, originY, canvasDpr]
  );

  const s2RefRect = useMemo(
    () => (s2FalseUrl || s2RgbUrl || s2RefUrl ? computeRect(s2RefBounds) : null),
    [s2FalseUrl, s2RgbUrl, s2RefUrl, s2RefBounds, computeRect]
  );

  const previewRect = useMemo(() => {
    if (hideAnalysisLayers || !showClassification || isCompare || !previewPngUrl) return null;
    return computeRect(previewBounds);
  }, [hideAnalysisLayers, showClassification, isCompare, previewPngUrl, previewBounds, computeRect]);

  const activeOverlayRect = useMemo(() => {
    if (activeOverlayKind === "none" || !activeOverlay?.bounds) return null;
    return computeRect(activeOverlay.bounds);
  }, [activeOverlayKind, activeOverlay, computeRect]);

  const seasonalRectA = useMemo(
    () => (seasonal?.layerA?.meta?.bounds ? computeRect(seasonal.layerA.meta.bounds) : null),
    [seasonal?.layerA, computeRect]
  );

  const seasonalRectB = useMemo(
    () => (seasonal?.layerB?.meta?.bounds ? computeRect(seasonal.layerB.meta.bounds) : null),
    [seasonal?.layerB, computeRect]
  );

  // Precompute bbox per grid cell once so panning over 6,000+ polygons stays >60fps.
  const indexedDensityFeatures = useMemo(() => {
    const features = filteredGeojson?.features;
    if (!features?.length) return [];
    return features.map((feat) => {
      const ring = feat.geometry?.coordinates?.[0];
      let minLng = Infinity;
      let minLat = Infinity;
      let maxLng = -Infinity;
      let maxLat = -Infinity;
      if (ring) {
        for (let k = 0; k < ring.length; k += 1) {
          const x = ring[k][0];
          const y = ring[k][1];
          if (x < minLng) minLng = x;
          if (x > maxLng) maxLng = x;
          if (y < minLat) minLat = y;
          if (y > maxLat) maxLat = y;
        }
      }
      return {
        feat,
        ring,
        minLng,
        minLat,
        maxLng,
        maxLat,
        style: getFeatureStyle(feat.properties, isCompare),
      };
    });
  }, [filteredGeojson, isCompare]);

  // Base vector layer (AOI + choropleth grid + saved labels). Never resizes bitmap unnecessarily or redraws on hover/rubber-band.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = canvasDpr;
    const targetW = Math.round(size.width * dpr);
    const targetH = Math.round(size.height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.clearRect(0, 0, size.width, size.height);

    const drawRing = (ring) => {
      if (!ring || ring.length < 2) return;
      ctx.beginPath();
      ring.forEach((pt, idx) => {
        const x = lngToWorldX(pt[0], zoom) - originX;
        const y = latToWorldY(pt[1], zoom) - originY;
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
    };

    const aoiCoords = aoiFeature?.geometry?.coordinates;
    const aoiRings =
      aoiFeature?.geometry?.type === "MultiPolygon"
        ? (aoiCoords || []).map((poly) => poly?.[0]).filter(Boolean)
        : aoiCoords?.[0]
          ? [aoiCoords[0]]
          : [];
    if (aoiRings.length) {
      aoiRings.forEach((ring) => {
        drawRing(ring);
        ctx.closePath();
      });
      ctx.save();
      ctx.fillStyle = "rgba(46, 125, 50, 0.08)";
      ctx.fill();
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = "#1b5e20";
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.restore();
    }

    const hideDensityFill = Boolean(showClassification && !isCompare && previewPngUrl);
    if (!hideAnalysisLayers && indexedDensityFeatures.length > 0) {
      const [viewW, viewN] = worldToLngLat(originX - 20, originY - 20, zoom);
      const [viewE, viewS] = worldToLngLat(originX + size.width + 20, originY + size.height + 20, zoom);
      ctx.save();
      ctx.lineWidth = 1;
      for (let i = 0; i < indexedDensityFeatures.length; i += 1) {
        const item = indexedDensityFeatures[i];
        if (
          !item.ring ||
          item.maxLng < viewW ||
          item.minLng > viewE ||
          item.maxLat < viewS ||
          item.minLat > viewN
        ) {
          continue;
        }
        drawRing(item.ring);
        ctx.closePath();
        if (!hideDensityFill) {
          ctx.globalAlpha = opacity;
          ctx.fillStyle = item.style.fill;
          ctx.fill();
        }
        ctx.globalAlpha = 1;
        ctx.strokeStyle = hideDensityFill ? "rgba(255,255,255,0.65)" : item.style.stroke;
        ctx.stroke();
      }
      ctx.restore();
    }

    if (showWebLabels && labelGeojson?.features?.length) {
      for (let i = 0; i < labelGeojson.features.length; i += 1) {
        const feat = labelGeojson.features[i];
        const geom = feat.geometry;
        if (!geom) continue;
        const isLineGeom = geom.type === "LineString";
        const ring = isLineGeom
          ? computeLineBufferRing(geom.coordinates, feat.properties?.buffer_m || 10)
          : geom.coordinates?.[0];
        if (!ring || ring.length < 4) continue;
        const isSelected = Boolean(selectedLabelId && feat.id === selectedLabelId);
        const isConflict = Boolean(overlapConflictIds && overlapConflictIds.has(feat.id));
        const cid = feat.properties?.class_id;
        const meta = getLabelClassMeta(cid);
        const fillColor = getEffectiveLabelColor(cid, { s2RefKind, syncSatelliteColors });
        const strokeColor = isSelected
          ? "#ffeb3b"
          : isConflict
            ? "#ff1744"
            : syncSatelliteColors && s2RefKind !== "none"
              ? "#ffffff"
              : meta.color;

        drawRing(ring);
        ctx.closePath();
        ctx.save();
        ctx.globalAlpha = isSelected ? 0.36 : syncSatelliteColors && s2RefKind !== "none" ? 0.24 : 0.18;
        ctx.fillStyle = fillColor;
        ctx.fill();
        if (isSelected || isConflict) {
          ctx.globalAlpha = 1;
          ctx.strokeStyle = isConflict && !isSelected ? "#ffeb3b" : "#ffffff";
          ctx.lineWidth = isConflict && !isSelected ? 3.2 : 4;
          ctx.stroke();
        }
        ctx.globalAlpha = 0.96;
        ctx.strokeStyle = strokeColor;
        ctx.lineWidth = isSelected || isConflict ? 2.4 : syncSatelliteColors && s2RefKind !== "none" ? 1.6 : 1.8;
        if (isConflict && !isSelected) ctx.setLineDash([5, 3]);
        ctx.stroke();

        if (isLineGeom && geom.coordinates?.length >= 2) {
          drawRing(geom.coordinates);
          ctx.strokeStyle = isSelected ? "#ffeb3b" : "#ffffff";
          ctx.lineWidth = 1.6;
          ctx.setLineDash([4, 3]);
          ctx.stroke();
        }
        ctx.restore();
      }
    }
  }, [size, zoom, originX, originY, aoiFeature, indexedDensityFeatures, opacity, selectedLabelId, overlapConflictIds, showClassification, previewPngUrl, hideAnalysisLayers, s2RefKind, syncSatelliteColors, labelGeojson, showWebLabels]);

  // Lightweight interactive overlay canvas (hover outline + selected vertex handles + committed draft points)
  useEffect(() => {
    const canvas = overlayCanvasRef.current;
    if (!canvas) return;
    const dpr = canvasDpr;
    const targetW = Math.round(size.width * dpr);
    const targetH = Math.round(size.height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.clearRect(0, 0, size.width, size.height);

    const drawRing = (ring) => {
      if (!ring || ring.length < 2) return;
      ctx.beginPath();
      ring.forEach((pt, idx) => {
        const x = lngToWorldX(pt[0], zoom) - originX;
        const y = latToWorldY(pt[1], zoom) - originY;
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
    };

    if (!hideAnalysisLayers && hoveredIdx >= 0 && filteredGeojson?.features?.[hoveredIdx]) {
      const hRing = filteredGeojson.features[hoveredIdx].geometry?.coordinates?.[0];
      if (hRing) {
        drawRing(hRing);
        ctx.closePath();
        ctx.strokeStyle = "#000000";
        ctx.lineWidth = 1.8;
        ctx.stroke();
      }
    }

    if (showWebLabels && selectedLabelId && drawTarget === "label" && labelTool === "edit" && labelGeojson?.features?.length) {
      const selFeat = labelGeojson.features.find((f) => f.id === selectedLabelId);
      const geom = selFeat?.geometry;
      if (geom) {
        const isLineGeom = geom.type === "LineString";
        const openPts = isLineGeom ? geom.coordinates : geom.coordinates?.[0]?.slice(0, -1);
        if (openPts && openPts.length >= (isLineGeom ? 2 : 3)) {
          const segs = isLineGeom ? openPts.length - 1 : openPts.length;
          for (let v = 0; v < segs; v += 1) {
            const a = openPts[v];
            const b = openPts[(v + 1) % openPts.length];
            const mx = lngToWorldX((a[0] + b[0]) / 2, zoom) - originX;
            const my = latToWorldY((a[1] + b[1]) / 2, zoom) - originY;
            ctx.beginPath();
            ctx.arc(mx, my, 3.8, 0, Math.PI * 2);
            ctx.fillStyle = "rgba(255, 255, 255, 0.85)";
            ctx.fill();
            ctx.strokeStyle = "#37474f";
            ctx.lineWidth = 1.2;
            ctx.stroke();
          }
          for (let v = 0; v < openPts.length; v += 1) {
            const a = openPts[v];
            const vx = lngToWorldX(a[0], zoom) - originX;
            const vy = latToWorldY(a[1], zoom) - originY;
            ctx.beginPath();
            ctx.arc(vx, vy, 5.5, 0, Math.PI * 2);
            ctx.fillStyle = "#ffffff";
            ctx.fill();
            ctx.strokeStyle = "#e65100";
            ctx.lineWidth = 2;
            ctx.stroke();
          }
        }
      }
    }

    if (isDrawing && draftCoords.length > 0) {
      if (draftCoords.length >= 2) {
        const isOpenLine = drawTarget === "label" && labelTool === "line";
        const closed = isOpenLine
          ? draftCoords
          : draftCoords.length >= 3
            ? [...draftCoords, draftCoords[0]]
            : draftCoords;
        drawRing(closed);
        ctx.strokeStyle = drawColor;
        ctx.lineWidth = 2.5;
        ctx.stroke();
      }
      draftCoords.forEach((pt) => {
        const cx = lngToWorldX(pt[0], zoom) - originX;
        const cy = latToWorldY(pt[1], zoom) - originY;
        ctx.beginPath();
        ctx.arc(cx, cy, 5, 0, Math.PI * 2);
        ctx.fillStyle = drawColor;
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      });
    }
  }, [size, zoom, originX, originY, hideAnalysisLayers, hoveredIdx, filteredGeojson, showWebLabels, selectedLabelId, drawTarget, labelTool, labelGeojson, isDrawing, draftCoords, drawColor]);

  const activeCursor = pointer.isPanning
    ? "grabbing"
    : pointer.isSpaceHeld
      ? "grab"
      : isDrawing
        ? labelTool === "edit"
          ? pointer.isActiveDrag
            ? "grabbing"
            : "pointer"
          : "crosshair"
        : hoveredIdx >= 0
          ? "pointer"
          : "grab";

  return (
    <div
      ref={containerRef}
      tabIndex={0}
      onPointerDown={pointer.handlePointerDown}
      onPointerMove={pointer.handleContainerPointerMove}
      onPointerLeave={() => {
        setHoveredIdx(-1);
        onHoverCell(null);
        pointer.handleContainerPointerLeave();
      }}
      onContextMenu={(e) => {
        if (isDrawing || pointer.wasRecentRightPan()) e.preventDefault();
      }}
      onDoubleClick={pointer.handleDoubleClick}
      style={{
        width: "100%",
        height: "100%",
        position: "relative",
        overflow: "hidden",
        background: basemap === "dark" ? "#263238" : "#e3e8ee",
        cursor: activeCursor,
        userSelect: "none",
        touchAction: "none",
        outline: "none",
      }}
    >
      {/* Raster basemap tiles */}
      <div style={{ position: "absolute", inset: 0, pointerEvents: "none" }}>
        {tiles.map((t) => (
          <img
            key={t.key}
            src={t.url}
            alt=""
            decoding="async"
            draggable={false}
            onError={(ev) => {
              ev.currentTarget.style.display = "none";
            }}
            style={{
              position: "absolute",
              left: t.left,
              top: t.top,
              width: t.width,
              height: t.height,
              maxWidth: "none",
              imageRendering: basemapOverZoom ? "pixelated" : "auto",
              pointerEvents: "none",
            }}
          />
        ))}
        {seasonalRectA && seasonal?.layerA && (
          <img
            src={seasonal.layerA.url}
            alt="Ảnh GEE Kỳ A 10m"
            decoding="async"
            draggable={false}
            style={{
              position: "absolute",
              left: seasonalRectA.left,
              top: seasonalRectA.top,
              width: seasonalRectA.width,
              height: seasonalRectA.height,
              maxWidth: "none",
              opacity: seasonal.layerA.opacity,
              imageRendering: s2ImageRendering,
              filter: seasonalFilter,
              pointerEvents: "none",
            }}
          />
        )}
        {seasonalRectB && seasonal?.layerB && (
          seasonal.compareMode === "split" ? (
            <div
              style={{
                position: "absolute",
                inset: 0,
                clipPath: `inset(0 0 0 ${seasonal.splitPct}%)`,
                pointerEvents: "none",
              }}
            >
              <img
                src={seasonal.layerB.url}
                alt="Ảnh GEE Kỳ B 10m"
                decoding="async"
                draggable={false}
                style={{
                  position: "absolute",
                  left: seasonalRectB.left,
                  top: seasonalRectB.top,
                  width: seasonalRectB.width,
                  height: seasonalRectB.height,
                  maxWidth: "none",
                  opacity: 1,
                  imageRendering: s2ImageRendering,
                  filter: seasonalFilter,
                  pointerEvents: "none",
                }}
              />
            </div>
          ) : (
            <img
              src={seasonal.layerB.url}
              alt="Ảnh GEE Kỳ B 10m"
              decoding="async"
              draggable={false}
              style={{
                position: "absolute",
                left: seasonalRectB.left,
                top: seasonalRectB.top,
                width: seasonalRectB.width,
                height: seasonalRectB.height,
                  maxWidth: "none",
                opacity: seasonal.layerB.opacity,
                imageRendering: s2ImageRendering,
                filter: seasonalFilter,
                pointerEvents: "none",
              }}
            />
          )
        )}
        {s2RefRect && (s2FalseUrl || s2RefUrl) && (
          <img
            src={s2FalseUrl || s2RefUrl}
            alt="Ảnh Sentinel-2 B8-B4-B3"
            decoding="async"
            draggable={false}
            style={{
              position: "absolute",
              left: s2RefRect.left,
              top: s2RefRect.top,
              width: s2RefRect.width,
              height: s2RefRect.height,
              maxWidth: "none",
              opacity: s2RefKind === "false" ? 1 : 0,
              imageRendering: s2ImageRendering,
              filter: s2RefKind === "false" ? s2Filter : undefined,
              pointerEvents: "none",
            }}
          />
        )}
        {s2RefRect && s2RgbUrl && (
          <img
            src={s2RgbUrl}
            alt="Ảnh Sentinel-2 Thật RGB"
            decoding="async"
            draggable={false}
            style={{
              position: "absolute",
              left: s2RefRect.left,
              top: s2RefRect.top,
              width: s2RefRect.width,
              height: s2RefRect.height,
              maxWidth: "none",
              opacity: s2RefKind === "rgb" ? 1 : 0,
              imageRendering: s2ImageRendering,
              filter: s2RefKind === "rgb" ? s2Filter : undefined,
              pointerEvents: "none",
            }}
          />
        )}
        {activeOverlayRect && (activeOverlayKind === "pred" ? activeOverlay?.predUrl : activeOverlay?.uncertaintyUrl) && (
          <img
            src={activeOverlayKind === "pred" ? activeOverlay.predUrl : activeOverlay.uncertaintyUrl}
            alt="Active Learning AI Overlay"
            decoding="async"
            draggable={false}
            style={{
              position: "absolute",
              left: activeOverlayRect.left,
              top: activeOverlayRect.top,
              width: activeOverlayRect.width,
              height: activeOverlayRect.height,
              maxWidth: "none",
              opacity: 0.72,
              imageRendering: s2ImageRendering,
              pointerEvents: "none",
            }}
          />
        )}
        {previewRect && (
          <img
            src={previewPngUrl}
            alt="Phân loại 10m"
            decoding="async"
            draggable={false}
            style={{
              position: "absolute",
              left: previewRect.left,
              top: previewRect.top,
              width: previewRect.width,
              height: previewRect.height,
              maxWidth: "none",
              opacity,
              imageRendering: s2ImageRendering,
              pointerEvents: "none",
            }}
          />
        )}
      </div>

      {/* High-speed Canvas vector base + isolated interactive overlays */}
      <canvas
        ref={canvasRef}
        style={{
          position: "absolute",
          inset: 0,
          width: "100%",
          height: "100%",
          pointerEvents: "none",
        }}
      />
      <canvas
        ref={overlayCanvasRef}
        style={{
          position: "absolute",
          inset: 0,
          width: "100%",
          height: "100%",
          pointerEvents: "none",
        }}
      />
      <LiveDrawOverlay
        subscribePreview={pointer.subscribePreview}
        getPreview={pointer.getPreview}
        lngLatToScreen={lngLatToScreen}
        isDrawing={isDrawing}
        drawColor={drawColor}
      />

      {/* Zoom controls */}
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
          onClick={(e) => {
            e.stopPropagation();
            onViewStateChange((prev) => ({
              ...prev,
              zoom: Math.min(FALLBACK_MAX_ZOOM, (prev.zoom ?? 12) + 1),
            }));
          }}
          style={{ width: 30, height: 30, border: "none", borderBottom: "1px solid #eee", background: "#fff", cursor: "pointer", fontWeight: 700 }}
        >
          +
        </button>
        <button
          type="button"
          title="Thu nhỏ"
          onClick={(e) => {
            e.stopPropagation();
            onViewStateChange((prev) => ({
              ...prev,
              zoom: Math.max(5, (prev.zoom ?? 12) - 1),
            }));
          }}
          style={{ width: 30, height: 30, border: "none", background: "#fff", cursor: "pointer", fontWeight: 700 }}
        >
          −
        </button>
      </div>

      {/* Attribution + coordinates */}
      <div
        style={{
          position: "absolute",
          bottom: 8,
          left: 16,
          background: "rgba(255,255,255,0.86)",
          padding: "3px 8px",
          borderRadius: 4,
          fontSize: 10,
          fontFamily: "system-ui, sans-serif",
          color: "#333",
          pointerEvents: "none",
        }}
      >
        {basemapCfg.attribution} • {(viewState.latitude ?? 10.71).toFixed(4)}°N,{" "}
        {(viewState.longitude ?? 105.55).toFixed(4)}°E • z{(zoom).toFixed(1)}
      </div>
    </div>
  );
});

export default Fallback2DMap;
