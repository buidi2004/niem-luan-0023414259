import { useEffect, useRef, useState } from "react";

const OVERLAY_DPR =
  typeof window !== "undefined" ? Math.min(2, Math.max(window.devicePixelRatio || 1, 1.5)) : 1.5;

/**
 * Isolated 60fps overlay canvas + floating measurement pill driven by ref subscriptions
 * from useMiniQgisPointer so rubber-band drawing and vertex dragging cause zero parent re-renders.
 */
export default function LiveDrawOverlay({
  subscribePreview,
  getPreview,
  lngLatToScreen,
  isDrawing,
  drawColor = "#d84315",
}) {
  const canvasRef = useRef(null);
  const hudRef = useRef(null);
  const [hasHud, setHasHud] = useState(false);

  useEffect(() => {
    if (!subscribePreview) return undefined;

    const paint = (lp) => {
      const canvas = canvasRef.current;
      if (canvas) {
        const rect = canvas.getBoundingClientRect();
        const w = Math.max(1, Math.round(rect.width));
        const h = Math.max(1, Math.round(rect.height));
        const dpr = OVERLAY_DPR;
        const targetW = Math.round(w * dpr);
        const targetH = Math.round(h * dpr);
        if (canvas.width !== targetW || canvas.height !== targetH) {
          canvas.width = targetW;
          canvas.height = targetH;
        }
        const ctx = canvas.getContext("2d");
        if (ctx) {
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.lineJoin = "round";
          ctx.lineCap = "round";
          ctx.clearRect(0, 0, w, h);

          if (isDrawing && lp && lngLatToScreen) {
            const color = lp.valid ? drawColor : "#d32f2f";
            const ptsToDraw = lp.ring && lp.ring.length >= 4 ? lp.ring : lp.openCoords;
            if (ptsToDraw && ptsToDraw.length >= 2) {
              ctx.beginPath();
              let started = false;
              for (let i = 0; i < ptsToDraw.length; i += 1) {
                const sPt = lngLatToScreen(ptsToDraw[i][0], ptsToDraw[i][1]);
                if (!sPt) continue;
                if (!started) {
                  ctx.moveTo(sPt[0], sPt[1]);
                  started = true;
                } else {
                  ctx.lineTo(sPt[0], sPt[1]);
                }
              }
              if (started) {
                if (lp.ring && lp.ring.length >= 4) {
                  ctx.closePath();
                  ctx.save();
                  ctx.globalAlpha = 0.24;
                  ctx.fillStyle = color;
                  ctx.fill();
                  ctx.restore();
                }
                ctx.save();
                ctx.setLineDash([5, 4]);
                ctx.strokeStyle = color;
                ctx.lineWidth = 2.5;
                ctx.stroke();
                ctx.restore();
              }
            }

            if (lp.closeTarget) {
              const cPt = lngLatToScreen(lp.closeTarget[0], lp.closeTarget[1]);
              if (cPt) {
                ctx.beginPath();
                ctx.arc(cPt[0], cPt[1], 8.5, 0, Math.PI * 2);
                ctx.fillStyle = "rgba(34, 197, 94, 0.28)";
                ctx.fill();
                ctx.strokeStyle = "#16a34a";
                ctx.lineWidth = 2.5;
                ctx.stroke();
              }
            }

            if (Array.isArray(lp.editVertices) && lp.editVertices.length > 0) {
              for (let i = 0; i < lp.editVertices.length; i += 1) {
                const sPt = lngLatToScreen(lp.editVertices[i][0], lp.editVertices[i][1]);
                if (!sPt) continue;
                const isActive = i === lp.activeVertexIdx;
                ctx.beginPath();
                ctx.arc(sPt[0], sPt[1], isActive ? 6.5 : 5, 0, Math.PI * 2);
                ctx.fillStyle = isActive ? "#ffeb3b" : "#ffffff";
                ctx.fill();
                ctx.strokeStyle = "#e65100";
                ctx.lineWidth = 2;
                ctx.stroke();
              }
            }
          }
        }
      }

      const hudEl = hudRef.current;
      const showHud = Boolean(isDrawing && lp?.hud);
      setHasHud((prev) => (prev === showHud ? prev : showHud));
      if (hudEl && showHud) {
        const maxLeft = Math.max(12, (canvas?.clientWidth || 1000) - 245);
        hudEl.style.left = `${Math.min(maxLeft, Math.max(12, (lp.sx ?? 16) + 14))}px`;
        hudEl.style.top = `${Math.max(12, (lp.sy ?? 40) - 30)}px`;
        hudEl.style.background = lp.valid ? "rgba(0, 77, 64, 0.92)" : "rgba(183, 28, 28, 0.92)";
        hudEl.textContent = lp.hud;
      }
    };

    paint(getPreview?.() || null);
    return subscribePreview(paint);
  }, [subscribePreview, getPreview, lngLatToScreen, isDrawing, drawColor]);

  return (
    <>
      <canvas
        ref={canvasRef}
        style={{
          position: "absolute",
          inset: 0,
          width: "100%",
          height: "100%",
          pointerEvents: "none",
          zIndex: 4,
        }}
      />
      <div
        ref={hudRef}
        style={{
          display: hasHud ? "block" : "none",
          position: "absolute",
          left: 16,
          top: 16,
          pointerEvents: "none",
          background: "rgba(0, 77, 64, 0.92)",
          color: "#fff",
          padding: "4px 8px",
          borderRadius: 5,
          fontFamily: "system-ui, sans-serif",
          fontSize: 11,
          fontWeight: 600,
          whiteSpace: "nowrap",
          boxShadow: "0 2px 6px rgba(0,0,0,0.28)",
          zIndex: 11,
        }}
      />
    </>
  );
}
