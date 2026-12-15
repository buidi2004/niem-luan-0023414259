import { memo, useCallback, useEffect, useRef } from "react";
import { IMAGERY_YEARS, PERIOD_OPTIONS, periodLabel } from "./imageryPeriods";

const COMPARE_MODES = [
  { id: "split", label: "Kéo vạch A|B" },
  { id: "fade", label: "Pha mờ" },
  { id: "blink", label: "Chớp A⇄B" },
];

export const SeasonalImageryControl = memo(function SeasonalImageryControl({
  seasonal,
  hasAnalysisData = false,
}) {
  if (!seasonal) return null;
  const {
    enabled,
    slots,
    colorMode,
    setColorMode,
    srMode,
    setSrMode,
    compareMode,
    setCompareMode,
    mix,
    setMix,
    hideDensityWhileViewing,
    setHideDensityWhileViewing,
    load,
    selectSlot,
    swapAB,
    toggleCompare,
    activateDefault,
    close,
  } = seasonal;

  const slotA = slots.a;
  const slotB = slots.b;
  const isComparing = compareMode !== "single";

  const noticeBase = {
    display: "flex",
    alignItems: "center",
    gap: 6,
    fontSize: 10.5,
    lineHeight: 1.45,
    padding: "4px 7px",
    borderRadius: 5,
    border: "1px solid transparent",
  };

  const renderSlotMeta = (slot, tag, slotId) => {
    const label = periodLabel(slot.year, slot.period);
    if (slot.state === "loading") {
      const pct = Math.max(5, Math.min(99, Number(slot.progressPct || 15)));
      return (
        <div
          role="status"
          aria-live="polite"
          style={{ ...noticeBase, flexDirection: "column", gap: 4, background: "#e0f2fe", borderColor: "#7dd3fc", color: "#075985", fontWeight: 600 }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", width: "100%" }}>
            <span>⏳ <strong>{tag} — {label}</strong></span>
            <span>{pct}%</span>
          </div>
          <div style={{ width: "100%", height: 5, background: "#bae6fd", borderRadius: 99, overflow: "hidden" }}>
            <div style={{ width: `${pct}%`, height: "100%", background: "#0284c7", transition: "width 0.3s ease" }} />
          </div>
          <span style={{ fontSize: 10, color: "#0369a1" }}>
            {slot.progressLabel || "Đang dựng/tải ảnh GEE…"}
          </span>
        </div>
      );
    }
    if (slot.state === "failed") {
      return (
        <div
          role="alert"
          style={{ ...noticeBase, background: "#fef2f2", borderColor: "#fecaca", color: "#991b1b", fontWeight: 600 }}
        >
          <span aria-hidden="true">⚠</span>
          <span style={{ flex: 1 }}>
            <strong>{tag} — {label}:</strong> {slot.error || "Chưa có dữ liệu ảnh cho kỳ này."}
          </span>
          <button
            type="button"
            title={`Thử lại ảnh ${label}`}
            onClick={() => load(slotId, slot.year, slot.period, { sensorMode: slot.sensorMode })}
            style={{
              padding: "2px 8px",
              fontSize: 10.5,
              fontWeight: 700,
              borderRadius: 4,
              border: "1px solid #b91c1c",
              background: "#fff",
              color: "#b91c1c",
              cursor: "pointer",
              whiteSpace: "nowrap",
            }}
          >
            ↻ Thử lại
          </button>
        </div>
      );
    }
    if (slot.meta) {
      const secTxt = slot.loadMs != null ? `${(slot.loadMs / 1000).toFixed(2)}s` : "Cache";
      const fastBadge = slot.fromCache || (slot.loadMs != null && slot.loadMs < 1500) ? "⚡ Tải nhanh" : "✓ Sẵn sàng";
      return (
        <div
          role="status"
          aria-live="polite"
          style={{ ...noticeBase, background: "#dcfce7", borderColor: "#86efac", color: "#166534", fontWeight: 600 }}
        >
          <span>
            <strong>{fastBadge} ({secTxt}) · {tag} — {label}:</strong> {slot.meta.sensor} ·{" "}
            {slot.meta.sr_applied ? "Siêu nét AI 2.5m" : "Nét 10m"} (v{slot.meta.render_ver || 11}) ·
            hợp lệ {slot.meta.valid_pct}%
          </span>
        </div>
      );
    }
    return null;
  };

  return (
    <div
      data-tour="map-imagery-controls"
      style={{
        display: "flex",
        flexDirection: "column",
        gap: 5,
        padding: "5px 6px",
        borderRadius: 6,
        background: enabled ? "#f0fdf4" : "#f8fafc",
        border: enabled ? "1px solid #86efac" : "1px solid #e2e8f0",
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
        <span style={{ fontSize: 11, fontWeight: 700, color: enabled ? "#166534" : "#334155" }}>
          🛰 Ảnh GEE 2.5m AI (2023–2026)
        </span>
        <div style={{ display: "flex", gap: 4 }}>
          {enabled ? (
            <>
              <button
                type="button"
                title="Dựng lại ảnh Kỳ A sắc nét mới nhất (bỏ cache)"
                disabled={slotA.state === "loading"}
                onClick={() =>
                  load("a", slotA.year, slotA.period, { force: true, sensorMode: slotA.sensorMode })
                }
                style={{
                  padding: "2px 6px",
                  fontSize: 10.5,
                  borderRadius: 4,
                  border: "1px solid #cbd5e1",
                  background: "#fff",
                  color: "#334155",
                  cursor: slotA.state === "loading" ? "wait" : "pointer",
                }}
              >
                ↻
              </button>
              <button
                type="button"
                onClick={close}
                title="Tắt lớp ảnh GEE 2.5m để xem nền Vệ tinh"
                style={{
                  padding: "2px 7px",
                  fontSize: 10.5,
                  fontWeight: 700,
                  borderRadius: 4,
                  border: "1px solid #dc2626",
                  background: "#fef2f2",
                  color: "#b91c1c",
                  cursor: "pointer",
                }}
              >
                Tắt
              </button>
            </>
          ) : (
            <button
              type="button"
              onClick={activateDefault}
              title="Bật ảnh vệ tinh 2.5m AI sắc nét theo từng năm & mùa từ Google Earth Engine"
              style={{
                padding: "2px 8px",
                fontSize: 10.5,
                fontWeight: 700,
                borderRadius: 4,
                border: "1px solid #15803d",
                background: "#16a34a",
                color: "#fff",
                cursor: "pointer",
              }}
            >
              Bật ảnh 2.5m
            </button>
          )}
        </div>
      </div>

      {/* Kỳ A controls */}
      <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
        {enabled && (
          <span style={{ fontSize: 10.5, fontWeight: 800, color: "#15803d", minWidth: 14 }}>A</span>
        )}
        <select
          aria-label="Chọn năm ảnh GEE Kỳ A"
          title="Chọn năm 2023–2026 (tự tải & dựng ảnh 10m ngay)"
          value={slotA.year}
          onChange={(e) => selectSlot("a", Number(e.target.value), slotA.period, slotA.sensorMode)}
          style={{
            width: 68,
            fontSize: 11,
            padding: "3px 4px",
            borderRadius: 4,
            border: "1px solid #cbd5e1",
            background: "#fff",
            fontWeight: 600,
          }}
        >
          {IMAGERY_YEARS.map((y) => (
            <option key={y} value={y}>
              {y}
            </option>
          ))}
        </select>
        <select
          aria-label="Chọn mùa hoặc tháng Kỳ A"
          title="Chọn Cả năm, Mùa khô, Mùa lũ, Quý hoặc Tháng 1–12"
          value={slotA.period}
          onChange={(e) => selectSlot("a", slotA.year, e.target.value, slotA.sensorMode)}
          style={{
            flex: 1,
            fontSize: 11,
            padding: "3px 4px",
            borderRadius: 4,
            border: "1px solid #cbd5e1",
            background: "#fff",
          }}
        >
          {PERIOD_OPTIONS.map((p) => (
            <option key={p.id} value={p.id}>
              {p.label}
            </option>
          ))}
        </select>
        <button
          type="button"
          title="Đổi nhanh Auto (ưu tiên Sentinel-2, tự chuyển Radar S1 khi mây dày) sang Radar S1 xuyên mây"
          onClick={() =>
            selectSlot(
              "a",
              slotA.year,
              slotA.period,
              slotA.sensorMode === "s1" ? "auto" : "s1"
            )
          }
          style={{
            padding: "3px 5px",
            fontSize: 10,
            fontWeight: 700,
            borderRadius: 4,
            border: slotA.sensorMode === "s1" ? "1px solid #0284c7" : "1px solid #cbd5e1",
            background: slotA.sensorMode === "s1" ? "#e0f2fe" : "#fff",
            color: slotA.sensorMode === "s1" ? "#0369a1" : "#475569",
            cursor: "pointer",
            whiteSpace: "nowrap",
          }}
        >
          {slotA.sensorMode === "s1" ? "Radar S1" : "S2/S1"}
        </button>
      </div>

      {enabled && (
        <>
          {renderSlotMeta(slotA, "Kỳ A", "a")}

          <div style={{ display: "flex", gap: 4, flexWrap: "wrap", alignItems: "center" }}>
            {[
              { id: "rgb", label: "Màu thật" },
              { id: "false", label: "Hồng ngoại" },
            ].map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => setColorMode(m.id)}
                style={{
                  padding: "2px 6px",
                  fontSize: 10.5,
                  borderRadius: 4,
                  border: colorMode === m.id ? "1px solid #0f766e" : "1px solid #cbd5e1",
                  background: colorMode === m.id ? "#0f766e" : "#fff",
                  color: colorMode === m.id ? "#fff" : "#334155",
                  fontWeight: 600,
                  cursor: "pointer",
                }}
              >
                {m.label}
              </button>
            ))}

            <button
              type="button"
              onClick={() => toggleCompare()}
              title="Bật/tắt đối chiếu Kỳ A với Kỳ B theo năm & mùa khác"
              style={{
                marginLeft: "auto",
                padding: "2px 7px",
                fontSize: 10.5,
                fontWeight: 700,
                borderRadius: 4,
                border: isComparing ? "1px solid #1d4ed8" : "1px solid #cbd5e1",
                background: isComparing ? "#1d4ed8" : "#fff",
                color: isComparing ? "#fff" : "#1e293b",
                cursor: "pointer",
              }}
            >
              {isComparing ? "Đang đối chiếu A|B" : "⚖ Đối chiếu B"}
            </button>
          </div>

          {hasAnalysisData && (
            <label
              style={{
                display: "flex",
                alignItems: "center",
                gap: 5,
                fontSize: 10.5,
                color: "#334155",
                cursor: "pointer",
              }}
            >
              <input
                type="checkbox"
                checked={!hideDensityWhileViewing}
                onChange={(e) => setHideDensityWhileViewing(!e.target.checked)}
              />
              <span>Hiện lớp lưới mật độ AI đè lên ảnh</span>
            </label>
          )}

          {isComparing && (
            <div
              style={{
                display: "flex",
                flexDirection: "column",
                gap: 4,
                paddingTop: 4,
                borderTop: "1px dashed #86efac",
              }}
            >
              <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
                <span style={{ fontSize: 10.5, fontWeight: 800, color: "#1d4ed8", minWidth: 14 }}>
                  B
                </span>
                <select
                  aria-label="Chọn năm ảnh GEE Kỳ B"
                  value={slotB.year}
                  onChange={(e) =>
                    selectSlot("b", Number(e.target.value), slotB.period, slotB.sensorMode)
                  }
                  style={{
                    width: 68,
                    fontSize: 11,
                    padding: "3px 4px",
                    borderRadius: 4,
                    border: "1px solid #cbd5e1",
                    background: "#fff",
                    fontWeight: 600,
                  }}
                >
                  {IMAGERY_YEARS.map((y) => (
                    <option key={y} value={y}>
                      {y}
                    </option>
                  ))}
                </select>
                <select
                  aria-label="Chọn mùa hoặc tháng Kỳ B"
                  value={slotB.period}
                  onChange={(e) =>
                    selectSlot("b", slotB.year, e.target.value, slotB.sensorMode)
                  }
                  style={{
                    flex: 1,
                    fontSize: 11,
                    padding: "3px 4px",
                    borderRadius: 4,
                    border: "1px solid #cbd5e1",
                    background: "#fff",
                  }}
                >
                  {PERIOD_OPTIONS.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  title="Đổi nhanh Radar S1 / Auto cho Kỳ B"
                  onClick={() =>
                    selectSlot(
                      "b",
                      slotB.year,
                      slotB.period,
                      slotB.sensorMode === "s1" ? "auto" : "s1"
                    )
                  }
                  style={{
                    padding: "3px 5px",
                    fontSize: 10,
                    fontWeight: 700,
                    borderRadius: 4,
                    border: slotB.sensorMode === "s1" ? "1px solid #0284c7" : "1px solid #cbd5e1",
                    background: slotB.sensorMode === "s1" ? "#e0f2fe" : "#fff",
                    color: slotB.sensorMode === "s1" ? "#0369a1" : "#475569",
                    cursor: "pointer",
                  }}
                >
                  {slotB.sensorMode === "s1" ? "Radar S1" : "S2/S1"}
                </button>
              </div>

              {renderSlotMeta(slotB, "Kỳ B", "b")}

              <div style={{ display: "flex", gap: 3, alignItems: "center", flexWrap: "wrap" }}>
                {COMPARE_MODES.map((cm) => (
                  <button
                    key={cm.id}
                    type="button"
                    onClick={() => setCompareMode(cm.id)}
                    style={{
                      padding: "2px 6px",
                      fontSize: 10,
                      borderRadius: 4,
                      border: compareMode === cm.id ? "1px solid #1d4ed8" : "1px solid #cbd5e1",
                      background: compareMode === cm.id ? "#dbeafe" : "#fff",
                      color: compareMode === cm.id ? "#1e40af" : "#475569",
                      fontWeight: compareMode === cm.id ? 700 : 500,
                      cursor: "pointer",
                    }}
                  >
                    {cm.label}
                  </button>
                ))}
                <button
                  type="button"
                  title="Hoán đổi vị trí Kỳ A và Kỳ B"
                  onClick={swapAB}
                  style={{
                    padding: "2px 6px",
                    fontSize: 10,
                    borderRadius: 4,
                    border: "1px solid #cbd5e1",
                    background: "#fff",
                    color: "#334155",
                    cursor: "pointer",
                  }}
                >
                  ⇄ Đổi
                </button>
              </div>

              {compareMode === "fade" && (
                <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 10.5 }}>
                  <span>Pha A→B: {Math.round(mix * 100)}%</span>
                  <input
                    type="range"
                    min="0"
                    max="1"
                    step="0.05"
                    value={mix}
                    onChange={(e) => setMix(Number(e.target.value))}
                    style={{ flex: 1 }}
                  />
                </label>
              )}

              {compareMode === "split" && (
                <div style={{ fontSize: 10, color: "#1e40af" }}>
                  Trái: <strong>{periodLabel(slotA.year, slotA.period)}</strong> | Phải:{" "}
                  <strong>{periodLabel(slotB.year, slotB.period)}</strong> (kéo thanh dọc trên bản đồ)
                </div>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
});

export const SeasonalSplitDivider = memo(function SeasonalSplitDivider({
  containerRef,
  splitPct,
  onChangeSplitPct,
  slotA,
  slotB,
}) {
  const dragRef = useRef(false);

  const updateFromClientX = useCallback(
    (clientX) => {
      const rect = containerRef.current?.getBoundingClientRect();
      if (!rect || rect.width <= 0) return;
      const pct = Math.max(5, Math.min(95, ((clientX - rect.left) / rect.width) * 100));
      onChangeSplitPct(Math.round(pct * 10) / 10);
    },
    [containerRef, onChangeSplitPct]
  );

  useEffect(() => {
    const onMove = (e) => {
      if (!dragRef.current) return;
      e.preventDefault();
      updateFromClientX(e.clientX);
    };
    const onUp = () => {
      dragRef.current = false;
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
    };
  }, [updateFromClientX]);

  return (
    <div
      data-map-ui="true"
      onPointerDown={(e) => {
        e.stopPropagation();
        e.preventDefault();
        dragRef.current = true;
        updateFromClientX(e.clientX);
      }}
      title="Kéo trái / phải để đối chiếu ảnh Kỳ A và Kỳ B"
      style={{
        position: "absolute",
        top: 0,
        bottom: 0,
        left: `${splitPct}%`,
        transform: "translateX(-50%)",
        width: 24,
        cursor: "ew-resize",
        zIndex: 4,
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        userSelect: "none",
      }}
    >
      <div
        style={{
          position: "absolute",
          top: 0,
          bottom: 0,
          width: 2,
          background: "#ffffff",
          boxShadow: "0 0 6px rgba(0,0,0,0.65)",
          pointerEvents: "none",
        }}
      />
      <div
        style={{
          position: "relative",
          width: 30,
          height: 30,
          borderRadius: "50%",
          background: "#1d4ed8",
          border: "2px solid #ffffff",
          color: "#ffffff",
          fontSize: 12,
          fontWeight: 800,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          boxShadow: "0 2px 8px rgba(0,0,0,0.4)",
          pointerEvents: "none",
        }}
      >
        ⇄
      </div>
      <div
        style={{
          position: "absolute",
          bottom: 42,
          right: 18,
          background: "rgba(21, 128, 61, 0.92)",
          color: "#fff",
          fontSize: 10.5,
          fontWeight: 700,
          padding: "3px 7px",
          borderRadius: 4,
          whiteSpace: "nowrap",
          boxShadow: "0 1px 5px rgba(0,0,0,0.3)",
          pointerEvents: "none",
        }}
      >
        ◀ A: {periodLabel(slotA.year, slotA.period)}
      </div>
      <div
        style={{
          position: "absolute",
          bottom: 42,
          left: 18,
          background: "rgba(29, 78, 216, 0.92)",
          color: "#fff",
          fontSize: 10.5,
          fontWeight: 700,
          padding: "3px 7px",
          borderRadius: 4,
          whiteSpace: "nowrap",
          boxShadow: "0 1px 5px rgba(0,0,0,0.3)",
          pointerEvents: "none",
        }}
      >
        B: {periodLabel(slotB.year, slotB.period)} ▶
      </div>
    </div>
  );
});
