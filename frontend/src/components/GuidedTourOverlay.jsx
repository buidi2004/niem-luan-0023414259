import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";

export const E2E_TOUR_STEPS = [
  {
    id: "system-header",
    phase: "Giai đoạn 1/6",
    tab: "analyze",
    anchor: "system-header",
    title: "Kiểm tra Trạng thái Hệ thống & Kiến trúc 3 Phân hệ",
    whatToDo:
      "Quan sát 4 đèn trạng thái ở đầu bảng: GEE (Sẵn sàng), AI (Ensemble+U-Net 4 lớp · F1 96.0%), Worker (Online) và Realtime WS (độ trễ ms). Bạn có thể chuyển nhanh giữa 3 tab: Phân tích AI, Mini QGIS và Luận văn & Sơ đồ.",
    whyMatters:
      "Hệ thống tách biệt 3 tầng: WebGIS (React/MapLibre) gửi lệnh → FastAPI/PostGIS điều phối tác vụ bất đồng bộ → Celery AI Worker chạy GPU (Sliding Window 256×256) không làm đơ trình duyệt.",
    shortcut: "Kéo mép phải bảng điều khiển để mở rộng hoặc bấm « thu gọn khi cần soi toàn màn hình.",
  },
  {
    id: "map-imagery-controls",
    phase: "Giai đoạn 1/6",
    tab: "analyze",
    anchor: "map-imagery-controls",
    title: "Bản đồ Nền Vệ tinh HD & Ảnh GEE 2.5m AI (2023–2026)",
    whatToDo:
      "Giữ nền «Vệ tinh» (Google HD z=20) hoặc bật «Ảnh GEE 2.5m AI» để xem Sentinel-2 siêu phân giải 2,5 m/px sạch mây theo năm (2023–2026) và 4 kỳ (Cả năm, Mùa khô, Chuyển mùa, Mùa lũ). Bật «So sánh A|B» để kéo vạch đối chiếu 2 năm.",
    whyMatters:
      "Toàn bộ 16 tổ hợp 2023–2026 được lọc mây Google Cloud Score+, siêu phân giải SEN2SRLite_RGBN (10m → 2,5m) và cắt XYZ tile từ RAM (< 5ms) để mắt thường nhìn rõ từng tán tràm, kênh mương và bờ đê.",
    shortcut: "Nút «✨ Nét cao» tăng tương phản cục bộ tức thời trên Canvas GPU mà không làm lệch dữ liệu gốc.",
  },
  {
    id: "aoi-date-controls",
    phase: "Giai đoạn 2/6",
    tab: "analyze",
    anchor: "aoi-date-controls",
    title: "Thiết lập Mốc Thời gian (2023–2026) & Vùng Nghiên cứu AOI",
    whatToDo:
      "Chọn nhanh Preset mùa (vd: Mùa khô 2026, Mùa lũ 2025...) hoặc chọn Tháng/Năm, sau đó chọn AOI «Toàn VQG Tràm Chim (7.120,8 ha)», phân khu A1/A2, tự vẽ đa giác hoặc nạp file GeoJSON riêng.",
    whyMatters:
      "Hệ thống tự gợi ý cảm biến tối ưu theo mùa: Mùa khô T1–T4 dùng quang học Sentinel-2 L2A; Mùa lũ T8–T11 kết hợp Radar Sentinel-1 SAR (VV/VH) xuyên mây. Mọi tính toán diện tích đều quy chiếu về EPSG:32648 (UTM Zone 48N).",
    shortcut: "Khi vẽ AOI mới, click chọn ít nhất 3 đỉnh rồi bấm Double-Click hoặc nút «Chốt».",
  },
  {
    id: "analyze-trigger",
    phase: "Giai đoạn 2/6",
    tab: "analyze",
    anchor: "analyze-trigger",
    title: "Soi Cảnh S2/S1 (Preflight), Lưới 50×50m & Phân tích AI",
    whatToDo:
      "1) Bấm «Soi cảnh S2/S1» để kiểm tra trước số cảnh sạch mây khả dụng trên GEE. 2) Chọn lưới «50×50m» (hoặc 100×100m) + chế độ «Tự động (ưu tiên U-Net AI)». 3) Bấm «Phân tích vùng đã chọn» — tiến độ và kết quả được đẩy về trình duyệt theo thời gian thực qua WebSocket.",
    whyMatters:
      "Kiểm tra Preflight trước giúp tránh chạy nhầm khoảng ngày mù mây. Pipeline tự động lấy composite GEE, suy luận cửa sổ trượt 256×256 + hậu xử lý vật lý 4 lớp và tính mật độ phân vùng.",
    shortcut: "Nếu cần hủy giữa chừng, bấm «Hủy» ngay trên thanh tiến trình để giải phóng GPU Worker.",
  },
  {
    id: "map-legend",
    phase: "Giai đoạn 3/6",
    tab: "analyze",
    anchor: "map-legend",
    title: "Đọc Bản đồ 4 Lớp phủ 10m, Mật độ 50×50m & Xuất Gói QGIS",
    whatToDo:
      "Bật «Hiện lớp phân loại 10m» để xem 4 màu tách biệt rõ trên bản đồ: Xanh lá (#16a34a) Rừng tràm · Vàng (#facc15) Cỏ ngập nước · Xanh dương (#0284c7) Mặt nước · Tím (#9333ea) Đất trống/Đê kênh. Bấm Thưa / Trung bình / Dày để lọc ô mật độ 50×50m, chọn «So sánh 2 kỳ» hoặc tải «Gói QGIS (.zip)».",
    whyMatters:
      "Mật độ từng ô 50×50m dùng công thức lai eff_pct = 0.5×hard + 0.5×soft phản ánh trung thực cả tràm non/thưa, đồng thời loại bỏ các ô nhiễu đơn lẻ. Gói .zip xuất sẵn .qml để mở lên QGIS giữ nguyên bảng 4 màu chuẩn.",
    shortcut: "Kéo thanh «Độ mờ» hoặc bấm «2D / 3D deck.gl» để quan sát nổi 3D cột mật độ rừng tràm.",
  },
  {
    id: "mini-qgis-classes",
    phase: "Giai đoạn 4/6",
    tab: "labeling",
    anchor: "mini-qgis-classes",
    title: "Mini QGIS Màu giả B8-B4-B3 & Duyệt 1-Click Mảng AI Phân vân",
    whatToDo:
      "Chọn 1 trong 4 lớp mục tiêu (phím 1..4) dựa theo dải màu Hồng ngoại B8-B4-B3 (Nước = đen thẫm, Cỏ = đỏ tươi mịn, Tràm = đỏ thẫm nhám, Đất/Đê = nâu tím/vệt thẳng). Để gán nhãn nhanh nhất, bấm «⚡ Duyệt mảng AI phân vân (1-Click)» để hệ thống tự zoom tới 30 mảng SLIC có entropy cao nhất (ưu tiên vùng giao thoa Tràm thưa – Cỏ) rồi nhấn phím 1..4 xác nhận.",
    whyMatters:
      "Ảnh RGB thường khiến bùn đục, nước nông và cỏ úa nhìn rất giống nhau. Kênh cận hồng ngoại B8 phản xạ cực mạnh với lá cây và bị nước hấp thụ hoàn toàn, giúp phân tách 4 lớp chính xác gấp bội.",
    shortcut: "Nhấn giữ phím «R» (hoặc nút 👁 Giữ soi RGB) để liếc nhanh màu thật rồi buông tay tự quay về B8-B4-B3.",
  },
  {
    id: "mini-qgis-tools",
    phase: "Giai đoạn 4/6",
    tab: "labeling",
    anchor: "mini-qgis-tools",
    title: "Khoanh Mẫu Lõi Thuần Nhất, Vẽ Đường Kênh/Đê & AI Soi Phổ",
    whatToDo:
      "Dùng «Kéo ô / Tự do / Đỉnh / Đũa thần» khoanh các mảng lõi đồng nhất (≥ 400 m²), hoặc chọn «Đường» vẽ dọc tim kênh/đê mảnh (tự buffer rộng 10–20 m). Khi gặp mảng nhiều màu phân vân, bấm «Soi phổ ?» để AI đọc phản xạ B3–B4–B8–B11 và gợi ý Top lớp tin cậy.",
    whyMatters:
      "Áp dụng 3 nguyên tắc vàng: chỉ khoanh vùng lõi «rõ như ban ngày» và bỏ qua ranh giới pha tạp (giữ pixel biên ở ignore_index=0 để AI không học nhiễu trộn phổ 10m).",
    shortcut: "Giữ Space + kéo chuột (hoặc chuột phải) để kéo bản đồ bất cứ lúc nào • Phím H bật/tắt nhãn • Ctrl+Z hoàn tác.",
  },
  {
    id: "mini-qgis-train",
    phase: "Giai đoạn 5/6",
    tab: "labeling",
    anchor: "mini-qgis-train",
    title: "Chuẩn hóa, Ép Mask AI & Huấn luyện lại RF + U-Net 4 Lớp",
    whatToDo:
      "Khi đã rải mẫu đủ 4 lớp: 1) Bấm «✨ Chuẩn hóa & Lọc sạch» để vá hình học & xóa vùng chồng lấn. 2) Bấm «Lưu & Ép Mask AI» để rasterize mask & kiểm tra «Thống kê Pixel trước Train». 3) Bấm «⚡ Train nhanh 4 lớp (RF + U-Net)» và theo dõi biểu đồ Val Loss / Val mIoU trực tiếp.",
    whyMatters:
      "Pipeline huấn luyện chuẩn hóa theo từng patch, áp dụng oversampling cho lớp hiếm (như Đất trống/Đê kênh), tự động sao lưu trọng số .bak trước khi ghi đè — nếu mIoU giảm chỉ cần 1 click «↺ Hoàn nguyên model cũ».",
    shortcut: "Có nút «Dừng khẩn cấp» (Kill Switch) bảo toàn ngay trọng số Best mIoU & ONNX nếu cần dừng sớm.",
  },
  {
    id: "thesis-panel",
    phase: "Giai đoạn 6/6",
    tab: "thesis",
    anchor: "thesis-panel",
    title: "Chuỗi 2023–2026 (QĐ 1106), Sơ đồ 600 DPI & Xuất Luận văn",
    whatToDo:
      "Xem bảng chuỗi ổn định sinh thái 4 lớp giai đoạn 2023–2026 (lưới 50×50m) đối chiếu Quyết định 1106/QĐ-BNNMT (2025), so sánh các báo cáo thực nghiệm A|B, bấm phóng to kiểm tra các biểu đồ 600 DPI và bấm «⬇ Xuất báo cáo đầy đủ» để tải LUAN_VAN_THAC_SI_FULL.md.",
    whyMatters:
      "Toàn bộ chỉ số Macro-F1, Overall Accuracy kèm khoảng tin cậy ±95% Olofsson (2014) được đồng bộ trực tiếp từ thực nghiệm trên máy chủ, đảm bảo tính nhất quán tuyệt đối giữa WebGIS và Luận văn.",
    shortcut: "Bạn có thể bật/tắt lại Hướng dẫn E2E này bất kỳ lúc nào qua nút «🧭 Hướng dẫn E2E» ở thanh đầu trang.",
  },
];

const OPTIMIZATION_ITEMS = [
  {
    layer: "Backend HTTP",
    item: "GZipMiddleware + Cache-Control",
    impact: "Giảm ~80–88% dung lượng truyền tải",
    reason:
      "Các file GeoJSON kết quả (mật độ 50×50m, ranh giới VQG, bảng tổng hợp) trước đây trả về JSON thuần chưa nén. Bật GZipMiddleware (≥1KB) + Cache-Control giúp trình duyệt tải & giải nén nhanh hơn nhiều lần.",
  },
  {
    layer: "Backend API",
    item: "Cache Worker Ping (/api/system/status)",
    impact: "512 ms -> < 5 ms",
    reason:
      "Mỗi lần mở web hay xong tác vụ, Celery control.ping chờ hết timeout 500ms. Bộ nhớ đệm TTL 8s (tách riêng id hàm để mock unit test vẫn chạy thẳng) giảm trễ 100× mà vẫn phản ánh tươi trạng thái DB & model.",
  },
  {
    layer: "AI Active Learning",
    item: "Cache SLIC Superpixel 2026 (fast_labeling)",
    impact: "2.476 ms -> ~35 ms (~70×)",
    reason:
      "Trước đây mỗi lần bấm «Duyệt mảng AI phân vân» phải phân mảnh lại ~69.500 siêu điểm ảnh SLIC 6 kênh từ đầu. Nay tầng SLIC tĩnh được đệm theo mtime file gốc, chỉ cập nhật động các ô người dùng vừa vẽ thêm.",
  },
  {
    layer: "Vệ tinh 2.5m AI",
    item: "Cloud Score+ + SEN2SR Reflect-Pad + XYZ Tiles",
    impact: "Chuyển năm < 0,1s · Tile 2 ms",
    reason:
      "Thay ảnh cắt chéo mù mây bằng 12 tổ hợp Cloud Score+ toàn khung, đệm phản xạ 16 px triệt tiêu viền FFT, warp cubic đa luồng và cắt XYZ tile từ RAM PIL LRU cache.",
  },
  {
    layer: "Real-time WS",
    item: "WebSocket Task + System Heartbeat + Nginx Flush",
    impact: "Cập nhật tức thì (< 15 ms)",
    reason:
      "Thay cơ chế polling dễ đứt bằng 2 kênh WebSocket (/api/ws/tasks/{id} + /api/ws/system) đẩy trực tiếp từ Redis Pub/Sub qua Nginx proxy_buffering off, có auto-reconnect và fallback chống rớt mạng.",
  },
  {
    layer: "Frontend WebGIS",
    item: "Dọn 16 file thừa, chặn tải PNG 20MB & AbortController",
    impact: "Gọn bundle & hết tải thừa",
    reason:
      "Gỡ bỏ toàn bộ thư mục demo/UI thừa (90 gói npm), chặn preload PNG 20MB khi đã có XYZ tiles 2.5m, dùng Promise.all + AbortController khi đổi mốc thời gian và gom gọn nút nâng cao.",
  },
];

export function GuidedTourOverlay({
  enabled,
  stepIdx,
  onStepChange,
  onClose,
  onPrepareStep,
}) {
  const [viewTab, setViewTab] = useState("guide"); // "guide" | "opt"
  const [targetRect, setTargetRect] = useState(null);
  const [winSize, setWinSize] = useState(() => ({
    w: typeof window !== "undefined" ? window.innerWidth : 1366,
    h: typeof window !== "undefined" ? window.innerHeight : 768,
  }));
  const popupRef = useRef(null);
  const [popupSize, setPopupSize] = useState({ w: 368, h: 315 });

  const safeIdx = Math.max(0, Math.min(E2E_TOUR_STEPS.length - 1, Number(stepIdx) || 0));
  const step = E2E_TOUR_STEPS[safeIdx];

  const measureTarget = useCallback(() => {
    if (!enabled || !step?.anchor) {
      setTargetRect(null);
      return;
    }
    const el = document.querySelector(`[data-tour="${step.anchor}"]`);
    if (!el) {
      setTargetRect(null);
      return;
    }
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) {
      setTargetRect(null);
      return;
    }
    setTargetRect({
      left: r.left,
      top: r.top,
      right: r.right,
      bottom: r.bottom,
      width: r.width,
      height: r.height,
    });
  }, [enabled, step?.anchor]);

  useEffect(() => {
    if (!enabled || !step) return undefined;
    onPrepareStep?.(step);
    const timers = [40, 180, 420].map((delay, idx) =>
      setTimeout(() => {
        const el = document.querySelector(`[data-tour="${step.anchor}"]`);
        if (el && idx === 0) {
          try {
            el.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "nearest" });
          } catch {
            // Ignore
          }
        }
        measureTarget();
      }, delay)
    );
    return () => timers.forEach(clearTimeout);
  }, [enabled, safeIdx, step, onPrepareStep, measureTarget]);

  useLayoutEffect(() => {
    if (!enabled) return undefined;
    const onWinChange = () => {
      setWinSize({ w: window.innerWidth, h: window.innerHeight });
      measureTarget();
    };
    window.addEventListener("resize", onWinChange);
    window.addEventListener("scroll", measureTarget, true);

    const el = step?.anchor ? document.querySelector(`[data-tour="${step.anchor}"]`) : null;
    let ro = null;
    if (el && typeof ResizeObserver !== "undefined") {
      ro = new ResizeObserver(measureTarget);
      ro.observe(el);
    }
    const popupEl = popupRef.current;
    let pro = null;
    if (popupEl && typeof ResizeObserver !== "undefined") {
      pro = new ResizeObserver(() => {
        const pr = popupEl.getBoundingClientRect();
        if (pr.width > 0 && pr.height > 0) {
          setPopupSize({ w: pr.width, h: pr.height });
        }
      });
      pro.observe(popupEl);
    }

    return () => {
      window.removeEventListener("resize", onWinChange);
      window.removeEventListener("scroll", measureTarget, true);
      ro?.disconnect();
      pro?.disconnect();
    };
  }, [enabled, step?.anchor, viewTab, measureTarget]);

  useEffect(() => {
    if (!enabled) return undefined;
    const onKeyDown = (e) => {
      if (e.target && ["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName)) return;
      if (e.key === "Escape") {
        e.preventDefault();
        onClose?.();
      } else if (e.key === "ArrowRight") {
        if (safeIdx < E2E_TOUR_STEPS.length - 1) {
          e.preventDefault();
          onStepChange?.(safeIdx + 1);
        }
      } else if (e.key === "ArrowLeft") {
        if (safeIdx > 0) {
          e.preventDefault();
          onStepChange?.(safeIdx - 1);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [enabled, safeIdx, onStepChange, onClose]);

  const layout = useMemo(() => {
    const pad = 12;
    const pw = Math.min(viewTab === "opt" ? 430 : 376, winSize.w - pad * 2);
    const ph = Math.min(popupSize.h || 320, winSize.h - pad * 2);

    if (!targetRect || viewTab === "opt") {
      return {
        left: Math.round((winSize.w - pw) / 2),
        top: Math.max(pad, Math.round((winSize.h - ph) / 2)),
        width: pw,
        arrow: null,
      };
    }

    const gap = 36;
    const tCx = targetRect.left + targetRect.width / 2;
    const tCy = targetRect.top + targetRect.height / 2;

    const spaceRight = winSize.w - targetRect.right - pad;
    const spaceLeft = targetRect.left - pad;
    const spaceAbove = targetRect.top - pad;
    const spaceBelow = winSize.h - targetRect.bottom - pad;

    let side = "right";
    if (spaceRight >= pw + gap) {
      side = "right";
    } else if (spaceLeft >= pw + gap) {
      side = "left";
    } else if (spaceAbove >= ph + gap) {
      side = "top";
    } else if (spaceBelow >= ph + gap) {
      side = "bottom";
    } else {
      side = spaceRight >= spaceLeft ? "right" : "left";
    }

    let left = pad;
    let top = pad;
    if (side === "right") {
      left = Math.min(winSize.w - pw - pad, targetRect.right + gap);
      top = Math.max(pad, Math.min(winSize.h - ph - pad, tCy - ph * 0.42));
    } else if (side === "left") {
      left = Math.max(pad, targetRect.left - gap - pw);
      top = Math.max(pad, Math.min(winSize.h - ph - pad, tCy - ph * 0.42));
    } else if (side === "top") {
      left = Math.max(pad, Math.min(winSize.w - pw - pad, tCx - pw / 2));
      top = Math.max(pad, targetRect.top - gap - ph);
    } else {
      left = Math.max(pad, Math.min(winSize.w - pw - pad, tCx - pw / 2));
      top = Math.min(winSize.h - ph - pad, targetRect.bottom + gap);
    }

    // Compute clean Bezier arrow from closest Popup edge to target Spotlight edge
    const pCx = left + pw / 2;
    const pCy = top + ph / 2;
    let sx = pCx;
    let sy = pCy;
    let tx = tCx;
    let ty = tCy;

    if (side === "right") {
      sx = left;
      sy = Math.max(top + 24, Math.min(top + ph - 24, tCy));
      tx = Math.min(winSize.w - 4, targetRect.right + 6);
      ty = Math.max(targetRect.top + 8, Math.min(targetRect.bottom - 8, tCy));
    } else if (side === "left") {
      sx = left + pw;
      sy = Math.max(top + 24, Math.min(top + ph - 24, tCy));
      tx = Math.max(4, targetRect.left - 6);
      ty = Math.max(targetRect.top + 8, Math.min(targetRect.bottom - 8, tCy));
    } else if (side === "top") {
      sx = Math.max(left + 24, Math.min(left + pw - 24, tCx));
      sy = top + ph;
      tx = Math.max(targetRect.left + 8, Math.min(targetRect.right - 8, tCx));
      ty = Math.max(4, targetRect.top - 6);
    } else {
      sx = Math.max(left + 24, Math.min(left + pw - 24, tCx));
      sy = top;
      tx = Math.max(targetRect.left + 8, Math.min(targetRect.right - 8, tCx));
      ty = Math.min(winSize.h - 4, targetRect.bottom + 6);
    }

    const dx = tx - sx;
    const dy = ty - sy;
    const c1x = side === "right" || side === "left" ? sx + dx * 0.45 : sx;
    const c1y = side === "right" || side === "left" ? sy : sy + dy * 0.45;
    const c2x = side === "right" || side === "left" ? sx + dx * 0.55 : tx;
    const c2y = side === "right" || side === "left" ? ty : sy + dy * 0.55;

    return {
      left: Math.round(left),
      top: Math.round(top),
      width: pw,
      arrow: {
        path: `M ${sx.toFixed(1)} ${sy.toFixed(1)} C ${c1x.toFixed(1)} ${c1y.toFixed(1)}, ${c2x.toFixed(1)} ${c2y.toFixed(1)}, ${tx.toFixed(1)} ${ty.toFixed(1)}`,
        tx,
        ty,
      },
    };
  }, [targetRect, winSize, popupSize.h, viewTab]);

  if (!enabled) return null;

  const isFirst = safeIdx === 0;
  const isLast = safeIdx === E2E_TOUR_STEPS.length - 1;

  return (
    <div
      data-tour-overlay="true"
      style={{
        position: "fixed",
        inset: 0,
        pointerEvents: "none",
        zIndex: 60,
        fontFamily: "system-ui, sans-serif",
      }}
    >
      {/* Subtle Spotlight Cutout & Animated Curved Arrow */}
      <svg
        width={winSize.w}
        height={winSize.h}
        style={{ position: "fixed", inset: 0, pointerEvents: "none" }}
      >
        <defs>
          <mask id="tramchim-tour-spotlight-mask">
            <rect x="0" y="0" width={winSize.w} height={winSize.h} fill="white" />
            {targetRect && viewTab === "guide" && (
              <rect
                x={Math.max(0, targetRect.left - 5)}
                y={Math.max(0, targetRect.top - 5)}
                width={targetRect.width + 10}
                height={targetRect.height + 10}
                rx="9"
                fill="black"
              />
            )}
          </mask>
          <marker
            id="tramchim-tour-arrowhead"
            markerWidth="10"
            markerHeight="10"
            refX="7"
            refY="3.5"
            orient="auto"
          >
            <polygon points="0 0, 9 3.5, 0 7" fill="#ea580c" />
          </marker>
        </defs>

        <rect
          x="0"
          y="0"
          width={winSize.w}
          height={winSize.h}
          fill={viewTab === "opt" ? "rgba(15, 23, 42, 0.45)" : "rgba(15, 23, 42, 0.28)"}
          mask="url(#tramchim-tour-spotlight-mask)"
        />

        {targetRect && viewTab === "guide" && (
          <rect
            x={Math.max(2, targetRect.left - 5)}
            y={Math.max(2, targetRect.top - 5)}
            width={targetRect.width + 10}
            height={targetRect.height + 10}
            rx="9"
            fill="none"
            stroke="#f97316"
            strokeWidth="2.8"
          />
        )}

        {layout.arrow && (
          <>
            <path
              d={layout.arrow.path}
              fill="none"
              stroke="#ffffff"
              strokeWidth="5.5"
              strokeLinecap="round"
              opacity="0.92"
            />
            <path
              d={layout.arrow.path}
              fill="none"
              stroke="#ea580c"
              strokeWidth="2.8"
              strokeLinecap="round"
              markerEnd="url(#tramchim-tour-arrowhead)"
            />
            <circle cx={layout.arrow.tx} cy={layout.arrow.ty} r="5" fill="#ea580c" opacity="0.25" />
          </>
        )}
      </svg>

      {/* Interactive Popup Card */}
      <div
        ref={popupRef}
        role="dialog"
        aria-label="Hướng dẫn quy trình E2E VQG Tràm Chim"
        style={{
          position: "fixed",
          left: layout.left,
          top: layout.top,
          width: layout.width,
          maxHeight: "calc(100vh - 24px)",
          overflowY: "auto",
          pointerEvents: "auto",
          background: "#ffffff",
          borderRadius: 12,
          border: "2px solid #ea580c",
          boxShadow: "0 18px 42px rgba(15, 23, 42, 0.28)",
          padding: "11px 13px",
          color: "#0f172a",
          fontSize: 12,
          lineHeight: 1.48,
        }}
      >
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, marginBottom: 8 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
            <span
              style={{
                background: "#fff7ed",
                border: "1px solid #fdba74",
                color: "#c2410c",
                fontWeight: 800,
                fontSize: 10.5,
                padding: "2px 7px",
                borderRadius: 99,
              }}
            >
              {viewTab === "guide" ? `${step.phase} · Bước ${safeIdx + 1}/${E2E_TOUR_STEPS.length}` : "Kiến trúc Web & Backend"}
            </span>
          </div>
          <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
            <button
              type="button"
              onClick={() => setViewTab((v) => (v === "guide" ? "opt" : "guide"))}
              title="Xem giải thích chi tiết lý do tối ưu chuyên sâu Web & Backend"
              style={{
                padding: "3px 7px",
                fontSize: 10.5,
                fontWeight: 700,
                borderRadius: 6,
                border: viewTab === "opt" ? "1px solid #0284c7" : "1px solid #bae6fd",
                background: viewTab === "opt" ? "#0284c7" : "#f0f9ff",
                color: viewTab === "opt" ? "#fff" : "#0369a1",
                cursor: "pointer",
              }}
            >
              {viewTab === "opt" ? "← Về bước E2E" : "⚡ Lý do tối ưu Web+BE"}
            </button>
            <button
              type="button"
              onClick={onClose}
              title="Tắt popup hướng dẫn (có thể bật lại ở nút Hướng dẫn E2E)"
              style={{
                padding: "3px 8px",
                fontSize: 10.5,
                fontWeight: 700,
                borderRadius: 6,
                border: "1px solid #fca5a5",
                background: "#fef2f2",
                color: "#b91c1c",
                cursor: "pointer",
              }}
            >
              ✕ Tắt
            </button>
          </div>
        </div>

        {viewTab === "guide" ? (
          <>
            {/* Quick jump stage pills 1..9 */}
            <div style={{ display: "flex", gap: 4, marginBottom: 8 }}>
              {E2E_TOUR_STEPS.map((st, idx) => {
                const active = idx === safeIdx;
                const done = idx < safeIdx;
                return (
                  <button
                    key={st.id}
                    type="button"
                    title={`Bước ${idx + 1}: ${st.title}`}
                    onClick={() => onStepChange?.(idx)}
                    style={{
                      flex: 1,
                      height: 20,
                      borderRadius: 5,
                      border: active ? "1.5px solid #ea580c" : "1px solid #e2e8f0",
                      background: active ? "#ea580c" : done ? "#fed7aa" : "#f8fafc",
                      color: active ? "#fff" : done ? "#9a3412" : "#64748b",
                      fontSize: 10,
                      fontWeight: 700,
                      cursor: "pointer",
                      padding: 0,
                    }}
                  >
                    {idx + 1}
                  </button>
                );
              })}
            </div>

            <div style={{ fontSize: 13.5, fontWeight: 800, color: "#1b5e20", marginBottom: 6 }}>
              {step.title}
            </div>

            <div style={{ background: "#f8fafc", border: "1px solid #e2e8f0", borderRadius: 7, padding: "7px 9px", marginBottom: 6 }}>
              <div style={{ fontSize: 10.5, fontWeight: 700, color: "#0369a1", marginBottom: 2 }}>
                👉 Thao tác cần làm:
              </div>
              <div style={{ fontSize: 11.5, color: "#1e293b" }}>{step.whatToDo}</div>
            </div>

            <div style={{ background: "#f0fdf4", border: "1px solid #bbf7d0", borderRadius: 7, padding: "7px 9px", marginBottom: 6 }}>
              <div style={{ fontSize: 10.5, fontWeight: 700, color: "#15803d", marginBottom: 2 }}>
                🔬 Cơ sở khoa học & Hệ thống:
              </div>
              <div style={{ fontSize: 11.5, color: "#14532d" }}>{step.whyMatters}</div>
            </div>

            {step.shortcut && (
              <div style={{ fontSize: 10.5, color: "#475569", marginBottom: 8, padding: "0 2px" }}>
                💡 <strong>Mẹo:</strong> {step.shortcut}
              </div>
            )}

            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, paddingTop: 6, borderTop: "1px solid #e2e8f0" }}>
              <button
                type="button"
                disabled={isFirst}
                onClick={() => onStepChange?.(Math.max(0, safeIdx - 1))}
                style={{
                  padding: "5px 10px",
                  fontSize: 11.5,
                  fontWeight: 600,
                  borderRadius: 6,
                  border: "1px solid #cbd5e1",
                  background: isFirst ? "#f1f5f9" : "#fff",
                  color: isFirst ? "#94a3b8" : "#334155",
                  cursor: isFirst ? "not-allowed" : "pointer",
                }}
              >
                ← Trước
              </button>
              <span style={{ fontSize: 10, color: "#64748b" }}>
                Phím ← / → • Esc thoát
              </span>
              {!isLast ? (
                <button
                  type="button"
                  onClick={() => onStepChange?.(safeIdx + 1)}
                  style={{
                    padding: "5px 12px",
                    fontSize: 11.5,
                    fontWeight: 700,
                    borderRadius: 6,
                    border: "none",
                    background: "#ea580c",
                    color: "#fff",
                    cursor: "pointer",
                  }}
                >
                  Tiếp theo →
                </button>
              ) : (
                <button
                  type="button"
                  onClick={onClose}
                  style={{
                    padding: "5px 12px",
                    fontSize: 11.5,
                    fontWeight: 700,
                    borderRadius: 6,
                    border: "none",
                    background: "#15803d",
                    color: "#fff",
                    cursor: "pointer",
                  }}
                >
                  ✓ Hoàn tất E2E
                </button>
              )}
            </div>
          </>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <div style={{ fontSize: 13, fontWeight: 800, color: "#0369a1" }}>
              Giải thích Lý do Tối ưu Chuyên sâu Web & Backend
            </div>
            {OPTIMIZATION_ITEMS.map((opt) => (
              <div
                key={opt.item}
                style={{
                  border: "1px solid #e2e8f0",
                  borderRadius: 7,
                  padding: "6px 8px",
                  background: "#f8fafc",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, marginBottom: 2 }}>
                  <strong style={{ fontSize: 11, color: "#0f172a" }}>
                    [{opt.layer}] {opt.item}
                  </strong>
                  <span style={{ fontSize: 10, fontWeight: 700, color: "#15803d", background: "#dcfce7", padding: "1px 6px", borderRadius: 99, whiteSpace: "nowrap" }}>
                    {opt.impact}
                  </span>
                </div>
                <div style={{ fontSize: 10.5, color: "#334155", lineHeight: 1.4 }}>{opt.reason}</div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

export default GuidedTourOverlay;
