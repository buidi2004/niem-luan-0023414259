import { useCallback, useEffect, useRef, useState } from "react";
import {
  MIN_LABEL_AREA_M2,
  buildSnappedRect,
  computeLineBufferRing,
  computeLineLengthM,
  computePolygonMetrics,
  findClosestLabelFeature,
  roundCoord,
  simplifyFreehandCoords,
  snapCoordToGrid,
  snapRingCoords,
} from "./labelClasses";

function isClosingPolyTarget(draft, sx, sy, snappedCoord, projFn) {
  if (!Array.isArray(draft) || draft.length < 3) return false;
  const first = draft[0];
  if (!first) return false;
  if (snappedCoord && snappedCoord[0] === first[0] && snappedCoord[1] === first[1]) {
    return true;
  }
  const firstPx = projFn ? projFn(first[0], first[1]) : null;
  return Boolean(firstPx && Math.hypot(firstPx[0] - sx, firstPx[1] - sy) <= 14);
}

/**
 * Unified non-interrupting pointer controller for Mini QGIS and AOI drawing across
 * both MapLibre WebGL and Fallback 2D Canvas. Attaches global window listeners during drags
 * so cursor excursions over panels never break a stroke.
 */
export function useMiniQgisPointer({
  enabled = true,
  containerRef,
  isDrawing,
  drawTarget,
  labelTool,
  lineBufferM = 5,
  autoSnapLabels,
  s2GridOrigin,
  labelGeojson,
  showWebLabels,
  selectedLabelId,
  draftCoords,
  screenToLngLat,
  lngLatToScreen,
  onPanDeltaPx,
  onDoubleClickZoom,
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
  onInspectHover,
  onInspectClick,
}) {
  const [isActiveDrag, setIsActiveDrag] = useState(false);
  const [isSpaceHeld, setIsSpaceHeld] = useState(false);
  const [isPanning, setIsPanning] = useState(false);
  const spaceHeldRef = useRef(false);
  const recentRightPanRef = useRef(0);
  const previewRef = useRef(null);
  const previewListenersRef = useRef(new Set());
  const dragSessionRef = useRef(null);
  const cleanupWindowRef = useRef(null);
  const rafHoverRef = useRef(0);
  const pendingHoverLocRef = useRef(null);

  const emitPreview = useCallback((next) => {
    previewRef.current = next;
    previewListenersRef.current.forEach((fn) => fn(next));
  }, []);

  const subscribePreview = useCallback((listener) => {
    previewListenersRef.current.add(listener);
    return () => {
      previewListenersRef.current.delete(listener);
    };
  }, []);

  const getPreview = useCallback(() => previewRef.current, []);

  const latestRef = useRef({});
  latestRef.current = {
    enabled,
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
    onPanDeltaPx,
    onDoubleClickZoom,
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
    onInspectHover,
    onInspectClick,
  };

  useEffect(() => {
    if (!enabled) {
      spaceHeldRef.current = false;
      setIsSpaceHeld(false);
      setIsPanning(false);
      return undefined;
    }
    const isEditableTarget = (el) => {
      const tag = el?.tagName;
      return (
        tag === "TEXTAREA" ||
        tag === "SELECT" ||
        (tag === "INPUT" && !["checkbox", "radio", "range", "button"].includes(el.type))
      );
    };
    const onKeyDown = (ev) => {
      if (ev.key !== " " && ev.code !== "Space") return;
      if (isEditableTarget(ev.target)) return;
      if (!spaceHeldRef.current) {
        spaceHeldRef.current = true;
        setIsSpaceHeld(true);
      }
    };
    const releaseSpace = () => {
      if (spaceHeldRef.current) {
        spaceHeldRef.current = false;
        setIsSpaceHeld(false);
      }
    };
    const onKeyUp = (ev) => {
      if (ev.key === " " || ev.code === "Space") releaseSpace();
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", releaseSpace);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", releaseSpace);
      releaseSpace();
    };
  }, [enabled]);

  useEffect(
    () => () => {
      if (rafHoverRef.current) {
        cancelAnimationFrame(rafHoverRef.current);
        rafHoverRef.current = 0;
      }
      if (cleanupWindowRef.current) {
        cleanupWindowRef.current();
        cleanupWindowRef.current = null;
      }
    },
    []
  );

  // Clear temporary drag preview cleanly when switching tools or cancelling draw
  useEffect(() => {
    emitPreview(null);
    if (!isDrawing && dragSessionRef.current) {
      dragSessionRef.current = null;
      setIsActiveDrag(false);
      setIsPanning(false);
    }
  }, [isDrawing, drawTarget, labelTool, emitPreview]);

  const toLocalXY = useCallback(
    (clientX, clientY) => {
      const rect = containerRef.current?.getBoundingClientRect();
      if (!rect) return null;
      return { sx: clientX - rect.left, sy: clientY - rect.top, rect };
    },
    [containerRef]
  );

  const findHandleHit = useCallback((sx, sy) => {
    const { showWebLabels: show, labelGeojson: fc, selectedLabelId: selId, lngLatToScreen: proj } =
      latestRef.current;
    if (!show || !selId || !fc?.features?.length) return null;
    const feat = fc.features.find((f) => f.id === selId);
    if (!feat?.geometry) return null;
    const isLine = feat.geometry.type === "LineString";
    const open = isLine
      ? feat.geometry.coordinates
      : feat.geometry.coordinates?.[0]?.slice(0, -1);
    if (!open || open.length < (isLine ? 2 : 3)) return null;

    for (let i = 0; i < open.length; i += 1) {
      const pt = proj(open[i][0], open[i][1]);
      if (pt && Math.hypot(pt[0] - sx, pt[1] - sy) <= 10) {
        return { kind: "vertex", feat, vertexIdx: i, isLine };
      }
    }
    const segCount = isLine ? open.length - 1 : open.length;
    for (let i = 0; i < segCount; i += 1) {
      const a = open[i];
      const b = open[(i + 1) % open.length];
      const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      const pt = proj(mid[0], mid[1]);
      if (pt && Math.hypot(pt[0] - sx, pt[1] - sy) <= 9) {
        return { kind: "midpoint", feat, insertAfterIdx: i, midCoord: mid, isLine };
      }
    }
    return null;
  }, []);

  const findLabelFeatureAtCoord = useCallback((coord) => {
    const { showWebLabels: show, labelGeojson: fc } = latestRef.current;
    if (!show || !fc?.features?.length || !coord) return null;
    return findClosestLabelFeature(fc.features, coord);
  }, []);

  const handleContainerPointerLeave = useCallback(() => {
    if (rafHoverRef.current) {
      cancelAnimationFrame(rafHoverRef.current);
      rafHoverRef.current = 0;
    }
    pendingHoverLocRef.current = null;
    if (!dragSessionRef.current) {
      emitPreview(null);
    }
  }, [emitPreview]);

  const handleContainerPointerMove = useCallback(
    (e) => {
      if (dragSessionRef.current) return;
      pendingHoverLocRef.current = { clientX: e.clientX, clientY: e.clientY };
      if (rafHoverRef.current) return;
      rafHoverRef.current = requestAnimationFrame(() => {
        rafHoverRef.current = 0;
        const pending = pendingHoverLocRef.current;
        if (!pending || dragSessionRef.current) return;
        const loc = toLocalXY(pending.clientX, pending.clientY);
        if (!loc) return;
        const { sx, sy } = loc;
        const {
          isDrawing: activeDraw,
          drawTarget: target,
          labelTool: tool,
          autoSnapLabels: snap,
          s2GridOrigin: origin,
          draftCoords: draft,
          lngLatToScreen: proj,
          screenToLngLat: unproj,
          onInspectHover: hoverCb,
        } = latestRef.current;

        const coord = unproj(sx, sy);
        if (!coord) return;

        if (activeDraw && ((target === "aoi") || (target === "label" && (tool === "poly" || tool === "line")))) {
          const snapped = target === "label" && snap ? snapCoordToGrid(coord, origin, 10) : roundCoord(coord);
          if (tool === "line") {
            const previewLine = draft.length > 0 ? [...draft, snapped] : [snapped];
            const lenM = previewLine.length >= 2 ? computeLineLengthM(previewLine) : 0;
            const bufR = Number(latestRef.current.lineBufferM || 5);
            const bufRing = previewLine.length >= 2 ? computeLineBufferRing(previewLine, bufR) : null;
            emitPreview({
              openCoords: previewLine,
              ring: bufRing,
              sx,
              sy,
              valid: lenM >= 15,
              hud:
                previewLine.length >= 2
                  ? `Dài ${lenM}m • Rộng ${bufR * 2}m (~${Math.round(lenM * bufR * 2).toLocaleString()} m²)${
                      lenM < 15 ? " • Kéo ≥15m" : ""
                    }`
                  : `Chấm tim kênh/đê (tự đệm rộng ${bufR * 2}m)`,
            });
            return;
          }
          if (draft.length > 0) {
            const nearStart = isClosingPolyTarget(draft, sx, sy, snapped, proj);
            const previewOpen = nearStart ? draft : [...draft, snapped];
            const metrics = computePolygonMetrics(previewOpen);
            const valid = metrics.areaM2 >= MIN_LABEL_AREA_M2;
            emitPreview({
              openCoords: previewOpen,
              ring: previewOpen.length >= 3 ? [...previewOpen, previewOpen[0]] : null,
              closeTarget: nearStart ? draft[0] : null,
              sx,
              sy,
              valid: target === "aoi" ? true : valid,
              hud:
                target === "label"
                  ? `${metrics.areaM2.toLocaleString()} m² (~${metrics.pixels10m} px)${
                      nearStart ? " • Click khép kín" : snap ? " • Lưới 10m" : ""
                    }`
                  : `${draft.length} đỉnh${nearStart ? " • Click khép kín AOI" : ""}`,
            });
          } else {
            emitPreview({
              openCoords: null,
              ring: null,
              closeTarget: null,
              sx,
              sy,
              valid: true,
              hud: snap && target === "label" ? "Chấm đỉnh (Lưới 10m)" : "Chấm đỉnh AOI",
            });
          }
          return;
        }

        if (activeDraw && target === "label" && tool === "probe") {
          emitPreview({
            openCoords: null,
            ring: null,
            sx,
            sy,
            valid: true,
            hud: "Click vào vùng màu chưa rõ để AI nhận diện",
          });
          return;
        }

        if (!activeDraw && hoverCb) {
          hoverCb(sx, sy, coord);
        }
      });
    },
    [toLocalXY, emitPreview]
  );

  const handlePointerDown = useCallback(
    (e) => {
      const st = latestRef.current;
      if (!st.enabled) return;
      if (e.target.closest("[data-map-ui='true'], .maplibregl-ctrl, .maplibregl-popup")) return;
      // Clear focus from toolbar buttons/selects so Space/hotkeys apply cleanly to the map canvas
      if (containerRef.current && document.activeElement !== containerRef.current) {
        containerRef.current.focus?.({ preventScroll: true });
      }
      const loc = toLocalXY(e.clientX, e.clientY);
      if (!loc) return;
      const { sx, sy } = loc;

      // Middle click, Right click, Shift+Left, or Space+Left always pans without cancelling active drawing tool
      if (
        e.button === 1 ||
        e.button === 2 ||
        (e.button === 0 && (e.shiftKey || spaceHeldRef.current))
      ) {
        const panSource = e.button === 2 ? "right" : spaceHeldRef.current ? "space" : "other";
        if (!st.onPanDeltaPx) {
          if (e.button === 0 && spaceHeldRef.current) {
            dragSessionRef.current = {
              mode: "pan_or_click",
              panSource: "space",
              startClientX: e.clientX,
              startClientY: e.clientY,
              lastClientX: e.clientX,
              lastClientY: e.clientY,
              moved: false,
            };
          } else {
            return;
          }
        } else {
          e.preventDefault();
          dragSessionRef.current = {
            mode: "pan",
            panSource,
            lastClientX: e.clientX,
            lastClientY: e.clientY,
            startClientX: e.clientX,
            startClientY: e.clientY,
            moved: false,
          };
          setIsPanning(true);
        }
      } else if (e.button !== 0) {
        return;
      } else if (st.isDrawing && st.drawTarget === "label" && (st.labelTool === "rect" || st.labelTool === "cluster")) {
        e.preventDefault();
        const coord = st.screenToLngLat(sx, sy);
        if (!coord) return;
        dragSessionRef.current = {
          mode: st.labelTool === "cluster" ? "cluster_box" : "rect",
          startClientX: e.clientX,
          startClientY: e.clientY,
          startCoord: coord,
          curCoord: coord,
          movedPx: 0,
        };
      } else if (st.isDrawing && st.drawTarget === "label" && st.labelTool === "lasso") {
        e.preventDefault();
        const coord = st.screenToLngLat(sx, sy);
        if (!coord) return;
        dragSessionRef.current = {
          mode: "lasso",
          startClientX: e.clientX,
          startClientY: e.clientY,
          lastSx: sx,
          lastSy: sy,
          points: [roundCoord(coord)],
          pathPx: 0,
        };
      } else if (st.isDrawing && st.drawTarget === "label" && st.labelTool === "edit") {
        const hitHandle = findHandleHit(sx, sy);
        if (hitHandle) {
          e.preventDefault();
          e.stopPropagation();
          const isLine = hitHandle.isLine;
          const open = isLine
            ? hitHandle.feat.geometry.coordinates
            : hitHandle.feat.geometry.coordinates[0].slice(0, -1);
          let vertexIdx = hitHandle.vertexIdx;
          let workingOpen = [...open];
          let insertedMidpoint = false;
          if (hitHandle.kind === "midpoint") {
            insertedMidpoint = true;
            workingOpen.splice(hitHandle.insertAfterIdx + 1, 0, roundCoord(hitHandle.midCoord));
            vertexIdx = hitHandle.insertAfterIdx + 1;
          }
          dragSessionRef.current = {
            mode: "vertex",
            featId: hitHandle.feat.id,
            vertexIdx,
            isLine,
            insertedMidpoint,
            vertexMoved: insertedMidpoint,
            startClientX: e.clientX,
            startClientY: e.clientY,
            latestClientX: e.clientX,
            latestClientY: e.clientY,
            workingOpen,
          };
        } else {
          // Click to select label polygon OR drag to pan (Fallback2D relies on onPanDeltaPx, MapLibre handles native dragPan)
          dragSessionRef.current = {
            mode: "pan_or_edit_click",
            startClientX: e.clientX,
            startClientY: e.clientY,
            lastClientX: e.clientX,
            lastClientY: e.clientY,
            moved: false,
          };
        }
      } else {
        // Click tools ("poly", "wand", "aoi", or inspect mode)
        dragSessionRef.current = {
          mode: "pan_or_click",
          startClientX: e.clientX,
          startClientY: e.clientY,
          lastClientX: e.clientX,
          lastClientY: e.clientY,
          moved: false,
        };
      }

      if (!dragSessionRef.current) return;
      setIsActiveDrag(true);

      let winRafId = 0;
      const flushWinMove = () => {
        winRafId = 0;
        const sess = dragSessionRef.current;
        if (!sess) return;
        const cur = latestRef.current;

        if (sess.mode === "pan" || sess.mode === "pan_or_edit_click" || sess.mode === "pan_or_click") {
          if (sess.moved && cur.onPanDeltaPx && (sess.pendingDx || sess.pendingDy)) {
            const dx = sess.pendingDx || 0;
            const dy = sess.pendingDy || 0;
            sess.pendingDx = 0;
            sess.pendingDy = 0;
            cur.onPanDeltaPx(dx, dy);
          }
          return;
        }

        const locNow = toLocalXY(sess.latestClientX ?? sess.startClientX, sess.latestClientY ?? sess.startClientY);
        if (!locNow) return;
        const { sx: nx, sy: ny } = locNow;

        if (sess.mode === "rect" || sess.mode === "cluster_box") {
          const coord = cur.screenToLngLat(nx, ny);
          if (!coord) return;
          sess.curCoord = coord;
          const rectRes = buildSnappedRect(sess.startCoord, coord, {
            autoSnap: cur.autoSnapLabels,
            minAreaM2: MIN_LABEL_AREA_M2,
            gridOrigin: cur.s2GridOrigin,
          });
          const valid = rectRes.areaM2 >= MIN_LABEL_AREA_M2;
          const prefix = sess.mode === "cluster_box" ? "K-Means bóc màu • " : "";
          emitPreview({
            ring: rectRes.ring,
            openCoords: rectRes.ring.slice(0, -1),
            sx: nx,
            sy: ny,
            valid,
            hud: `${prefix}${rectRes.widthM}×${rectRes.heightM}m • ${rectRes.areaM2.toLocaleString()} m² (${rectRes.pixels10m} px)${
              sess.mode === "rect" && rectRes.autoAdjusted ? " • Tự canh ≥300m²" : !valid ? " • Dưới 300m²!" : ""
            }`,
          });
          return;
        }

        if (sess.mode === "lasso") {
          const previewRing = sess.points.length >= 3 ? [...sess.points, sess.points[0]] : null;
          const metrics = previewRing ? computePolygonMetrics(previewRing) : { areaM2: 0, pixels10m: 0 };
          emitPreview({
            ring: previewRing,
            openCoords: sess.points,
            sx: nx,
            sy: ny,
            valid: metrics.areaM2 >= MIN_LABEL_AREA_M2,
            hud: previewRing
              ? `${metrics.areaM2.toLocaleString()} m² (~${metrics.pixels10m} px)${
                  metrics.areaM2 < MIN_LABEL_AREA_M2 ? " • Kéo rộng ≥300m²" : ""
                }`
              : "Đang lia vùng tự do...",
          });
          return;
        }

        if (sess.mode === "vertex") {
          const coord = cur.screenToLngLat(nx, ny);
          if (!coord) return;
          if (Math.hypot((sess.latestClientX ?? sess.startClientX) - sess.startClientX, (sess.latestClientY ?? sess.startClientY) - sess.startClientY) >= 2) {
            sess.vertexMoved = true;
          }
          if (!sess.vertexMoved) return;
          const nextPt = cur.autoSnapLabels
            ? snapCoordToGrid(coord, cur.s2GridOrigin, 10)
            : roundCoord(coord);
          sess.workingOpen[sess.vertexIdx] = nextPt;
          if (sess.isLine) {
            const lenM = computeLineLengthM(sess.workingOpen);
            const bufR = Number(cur.lineBufferM || 5);
            const bufRing = computeLineBufferRing(sess.workingOpen, bufR);
            emitPreview({
              ring: bufRing,
              openCoords: sess.workingOpen,
              editVertices: sess.workingOpen,
              activeVertexIdx: sess.vertexIdx,
              sx: nx,
              sy: ny,
              valid: lenM >= 15,
              hud: `Dài ${lenM}m • Rộng ${bufR * 2}m`,
            });
          } else {
            const nextRing = [...sess.workingOpen, sess.workingOpen[0]];
            const metrics = computePolygonMetrics(nextRing);
            emitPreview({
              ring: nextRing,
              openCoords: sess.workingOpen,
              editVertices: sess.workingOpen,
              activeVertexIdx: sess.vertexIdx,
              sx: nx,
              sy: ny,
              valid: metrics.areaM2 >= MIN_LABEL_AREA_M2,
              hud: `${metrics.areaM2.toLocaleString()} m² (~${metrics.pixels10m} px)`,
            });
          }
        }
      };

      const handleWinMove = (ev) => {
        const sess = dragSessionRef.current;
        if (!sess) return;
        const cur = latestRef.current;

        if (sess.mode === "pan" || sess.mode === "pan_or_edit_click" || sess.mode === "pan_or_click") {
          const totalDist = Math.hypot(ev.clientX - sess.startClientX, ev.clientY - sess.startClientY);
          if (totalDist > 4) {
            if (!sess.moved) {
              sess.moved = true;
              setIsPanning(true);
              if (sess.panSource === "space") cur.onSpacePanActivity?.();
            }
            if (sess.panSource === "right") {
              recentRightPanRef.current = Date.now();
            }
          }
          if (sess.moved && cur.onPanDeltaPx) {
            sess.pendingDx = (sess.pendingDx || 0) + (ev.clientX - sess.lastClientX);
            sess.pendingDy = (sess.pendingDy || 0) + (ev.clientY - sess.lastClientY);
          }
          sess.lastClientX = ev.clientX;
          sess.lastClientY = ev.clientY;
        } else if (sess.mode === "lasso") {
          const locNow = toLocalXY(ev.clientX, ev.clientY);
          if (locNow) {
            const { sx: nx, sy: ny } = locNow;
            sess.latestClientX = ev.clientX;
            sess.latestClientY = ev.clientY;
            const stepPx = Math.hypot(nx - sess.lastSx, ny - sess.lastSy);
            if (stepPx >= 6) {
              const coord = cur.screenToLngLat(nx, ny);
              if (coord) {
                sess.lastSx = nx;
                sess.lastSy = ny;
                sess.pathPx += stepPx;
                sess.points.push(roundCoord(coord));
              }
            }
          }
        } else {
          sess.latestClientX = ev.clientX;
          sess.latestClientY = ev.clientY;
          sess.movedPx = Math.hypot(ev.clientX - sess.startClientX, ev.clientY - sess.startClientY);
        }

        if (!winRafId) {
          winRafId = requestAnimationFrame(flushWinMove);
        }
      };

      const handleWinUp = (ev) => {
        if (winRafId) {
          cancelAnimationFrame(winRafId);
          winRafId = 0;
        }
        if (cleanupWindowRef.current) {
          cleanupWindowRef.current();
          cleanupWindowRef.current = null;
        }
        const sess = dragSessionRef.current;
        dragSessionRef.current = null;
        setIsActiveDrag(false);
        setIsPanning(false);
        emitPreview(null);
        if (!sess) return;

        const cur = latestRef.current;
        if (
          (sess.mode === "pan" || sess.mode === "pan_or_edit_click" || sess.mode === "pan_or_click") &&
          sess.moved &&
          cur.onPanDeltaPx &&
          (sess.pendingDx || sess.pendingDy)
        ) {
          cur.onPanDeltaPx(sess.pendingDx || 0, sess.pendingDy || 0);
          sess.pendingDx = 0;
          sess.pendingDy = 0;
        }
        const locUp = toLocalXY(ev.clientX, ev.clientY);
        const ux = locUp ? locUp.sx : sx;
        const uy = locUp ? locUp.sy : sy;

        if (sess.mode === "rect" || sess.mode === "cluster_box") {
          const dist = Math.hypot(ev.clientX - sess.startClientX, ev.clientY - sess.startClientY);
          if (dist < 6) return;
          const endCoord = cur.screenToLngLat(ux, uy) || sess.curCoord;
          const rectRes = buildSnappedRect(sess.startCoord, endCoord, {
            autoSnap: cur.autoSnapLabels,
            minAreaM2: MIN_LABEL_AREA_M2,
            gridOrigin: cur.s2GridOrigin,
          });
          if (sess.mode === "cluster_box") {
            const xs = rectRes.ring.map((p) => p[0]);
            const ys = rectRes.ring.map((p) => p[1]);
            const w = Math.min(...xs);
            const eLng = Math.max(...xs);
            const sLat = Math.min(...ys);
            const nLat = Math.max(...ys);
            if (eLng - w < 1e-5 || nLat - sLat < 1e-5) return;
            cur.onClusterBoxComplete?.([
              Number(w.toFixed(6)),
              Number(sLat.toFixed(6)),
              Number(eLng.toFixed(6)),
              Number(nLat.toFixed(6)),
            ]);
          } else {
            cur.onCompleteLabelRing?.(rectRes.ring, {
              source: "draw_rect",
              area_m2: rectRes.areaM2,
            });
          }
          return;
        }

        if (sess.mode === "lasso") {
          if (sess.pathPx < 10 || sess.points.length < 3) return;
          let pts = simplifyFreehandCoords(sess.points, 2.5);
          if (pts.length < 3) pts = sess.points;
          let ring = [...pts, pts[0]];
          if (cur.autoSnapLabels) {
            ring = snapRingCoords(ring, cur.s2GridOrigin, 10);
          }
          const metrics = computePolygonMetrics(ring);
          cur.onCompleteLabelRing?.(ring, {
            source: "draw_lasso",
            area_m2: metrics.areaM2,
          });
          return;
        }

        if (sess.mode === "vertex") {
          const dist = Math.hypot(ev.clientX - sess.startClientX, ev.clientY - sess.startClientY);
          if (!sess.insertedMidpoint && dist < 2) return;
          const upCoord = cur.screenToLngLat(ux, uy);
          if (upCoord && dist >= 2) {
            sess.workingOpen[sess.vertexIdx] = cur.autoSnapLabels
              ? snapCoordToGrid(upCoord, cur.s2GridOrigin, 10)
              : roundCoord(upCoord);
          }
          cur.onBeginLabelEdit?.();
          const finalCoords = sess.isLine ? [...sess.workingOpen] : [...sess.workingOpen, sess.workingOpen[0]];
          cur.onUpdateLabelFeatureRing?.(sess.featId, finalCoords, sess.isLine ? "LineString" : "Polygon");
          return;
        }

        if (sess.moved) return;

        const coord = cur.screenToLngLat(ux, uy);
        if (!coord) return;

        if (sess.mode === "pan_or_edit_click") {
          const hit = findLabelFeatureAtCoord(coord);
          cur.onSelectLabelFeature?.(hit ? hit.id : null);
          return;
        }

        if (cur.isDrawing && cur.drawTarget === "label") {
          if (cur.labelTool === "wand") {
            cur.onMagicWandClick?.(roundCoord(coord));
            return;
          }
          if (cur.labelTool === "probe") {
            cur.onProbeColorClick?.(roundCoord(coord));
            return;
          }
          if (cur.labelTool === "poly" || cur.labelTool === "line") {
            const pt = cur.autoSnapLabels
              ? snapCoordToGrid(coord, cur.s2GridOrigin, 10)
              : roundCoord(coord);
            if (cur.labelTool === "poly" && isClosingPolyTarget(cur.draftCoords, ux, uy, pt, cur.lngLatToScreen)) {
              cur.onFinishDrawing?.();
              return;
            }
            const last = cur.draftCoords?.[cur.draftCoords.length - 1];
            const lastPx = last ? cur.lngLatToScreen(last[0], last[1]) : null;
            if (lastPx && Math.hypot(lastPx[0] - ux, lastPx[1] - uy) < 5) {
              return;
            }
            cur.onAddDraftPoint?.(pt);
            return;
          }
        } else if (cur.isDrawing && cur.drawTarget === "aoi") {
          const snappedAoi = roundCoord(coord);
          if (isClosingPolyTarget(cur.draftCoords, ux, uy, snappedAoi, cur.lngLatToScreen)) {
            cur.onFinishDrawing?.();
            return;
          }
          cur.onAddDraftPoint?.(snappedAoi);
          return;
        }

        if (!cur.isDrawing && cur.onInspectClick) {
          cur.onInspectClick(ux, uy, coord);
        }
      };

      const detach = () => {
        if (winRafId) {
          cancelAnimationFrame(winRafId);
          winRafId = 0;
        }
        window.removeEventListener("pointermove", handleWinMove);
        window.removeEventListener("pointerup", handleWinUp);
        window.removeEventListener("pointercancel", handleWinUp);
      };
      cleanupWindowRef.current = detach;
      window.addEventListener("pointermove", handleWinMove);
      window.addEventListener("pointerup", handleWinUp);
      window.addEventListener("pointercancel", handleWinUp);
    },
    [findHandleHit, findLabelFeatureAtCoord, toLocalXY, emitPreview]
  );

  const handleDoubleClick = useCallback(
    (e) => {
      const st = latestRef.current;
      if (!st.enabled) return;
      if (e.target.closest("[data-map-ui='true'], .maplibregl-ctrl, .maplibregl-popup")) return;
      const loc = toLocalXY(e.clientX, e.clientY);
      if (!loc) return;

      if (st.isDrawing && st.drawTarget === "label" && st.labelTool === "edit" && st.selectedLabelId) {
        const hitHandle = findHandleHit(loc.sx, loc.sy);
        if (hitHandle?.kind === "vertex") {
          const isLine = hitHandle.isLine;
          const open = isLine
            ? hitHandle.feat.geometry.coordinates
            : hitHandle.feat.geometry.coordinates[0].slice(0, -1);
          if (open.length > (isLine ? 2 : 3)) {
            e.preventDefault();
            st.onBeginLabelEdit?.();
            const nextOpen = open.filter((_, i) => i !== hitHandle.vertexIdx);
            st.onUpdateLabelFeatureRing?.(
              hitHandle.feat.id,
              isLine ? nextOpen : [...nextOpen, nextOpen[0]],
              isLine ? "LineString" : "Polygon"
            );
          }
          return;
        }
      }

      if (
        st.isDrawing &&
        ((st.drawTarget === "aoi" && st.draftCoords.length >= 3) ||
          (st.drawTarget === "label" && st.labelTool === "poly" && st.draftCoords.length >= 3) ||
          (st.drawTarget === "label" && st.labelTool === "line" && st.draftCoords.length >= 2))
      ) {
        e.preventDefault();
        st.onFinishDrawing?.();
        return;
      }

      if (!st.isDrawing && st.onDoubleClickZoom) {
        e.preventDefault();
        st.onDoubleClickZoom(loc.sx, loc.sy);
      }
    },
    [findHandleHit, toLocalXY]
  );

  const wasRecentRightPan = useCallback(() => Date.now() - recentRightPanRef.current < 400, []);

  return {
    subscribePreview,
    getPreview,
    isActiveDrag,
    isSpaceHeld,
    isPanning,
    wasRecentRightPan,
    handlePointerDown,
    handleContainerPointerMove,
    handleContainerPointerLeave,
    handleDoubleClick,
  };
}
