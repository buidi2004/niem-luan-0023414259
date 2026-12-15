import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { buildPeriodRange } from "../components/imageryPeriods";

const emptySlot = (year, period, sensorMode = "auto") => ({
  year: Number(year),
  period,
  sensorMode,
  state: "idle", // "idle" | "loading" | "ready" | "failed"
  progressPct: 0,
  progressLabel: "",
  meta: null,
  error: "",
});

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const TRANSIENT_STATUSES = new Set([502, 503, 504]);

/**
 * Fetch JSON with bounded retries on transient failures (network error / 502 / 503 / 504):
 * a single gateway blip while GEE renders must not fail the whole year/season slot.
 */
async function fetchJsonRetry(url, init, attempts = 4) {
  let lastErr = null;
  for (let attempt = 0; attempt < attempts; attempt += 1) {
    try {
      const res = await fetch(url, init);
      const data = await res.json().catch(() => ({}));
      if (res.ok) return data;
      lastErr = new Error(data?.detail || `HTTP ${res.status}`);
      lastErr.status = res.status;
      if (!TRANSIENT_STATUSES.has(res.status)) throw lastErr;
    } catch (err) {
      if (err.status && !TRANSIENT_STATUSES.has(err.status)) throw err;
      lastErr = err;
    }
    if (attempt < attempts - 1) await sleep([600, 1500, 3000][attempt] || 3000);
  }
  throw lastErr || new Error("Không kết nối được tới máy chủ ảnh.");
}

async function postJson(url, body) {
  return fetchJsonRetry(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

function friendlyImageryError(err) {
  const msg = err?.message || String(err);
  if (/^HTTP 50[234]$/.test(msg) || TRANSIENT_STATUSES.has(err?.status)) {
    return "Máy chủ ảnh tạm gián đoạn. Ảnh đang dựng dở vẫn được lưu cache — bấm Thử lại để tải tiếp đúng năm/mùa này.";
  }
  if (/Failed to fetch|NetworkError/i.test(msg)) {
    return "Mất kết nối tới máy chủ ảnh. Kiểm tra backend/worker rồi bấm Thử lại.";
  }
  return msg;
}

/** Resolve true only when the image actually loads & decodes (broken URLs must not mark the slot ready). */
function preloadDecodedImage(url) {
  if (!url || typeof window === "undefined") return Promise.resolve(false);
  return new Promise((resolve) => {
    const img = new window.Image();
    img.decoding = "async";
    let settled = false;
    const done = (ok) => {
      if (settled) return;
      settled = true;
      resolve(ok);
    };
    const timer = setTimeout(() => done(false), 20000);
    img.onload = () => {
      if (typeof img.decode === "function") {
        img.decode().then(
          () => { clearTimeout(timer); done(true); },
          () => { clearTimeout(timer); done(false); }
        );
      } else {
        clearTimeout(timer);
        done(true);
      }
    };
    img.onerror = () => {
      clearTimeout(timer);
      done(false);
    };
    img.src = url;
  });
}

async function preloadVerifiedImage(url) {
  if (await preloadDecodedImage(url)) return true;
  const sep = url.includes("?") ? "&" : "?";
  return preloadDecodedImage(`${url}${sep}_rb=${Date.now()}`);
}

export function useSeasonalImagery() {
  const [enabled, setEnabled] = useState(false);
  const [slots, setSlots] = useState(() => ({
    a: emptySlot(2025, "dry", "auto"),
    b: emptySlot(2024, "flood", "auto"),
  }));
  const [colorMode, setColorMode] = useState("rgb"); // "rgb" | "false"
  const [srMode, setSrMode] = useState("off"); // "off" | "sen2sr"
  const [compareMode, setCompareMode] = useState("single"); // "single" | "split" | "fade" | "blink"
  const [splitPct, setSplitPct] = useState(50);
  const [mix, setMix] = useState(0.5);
  const [blinkShowB, setBlinkShowB] = useState(false);
  const [hideDensityWhileViewing, setHideDensityWhileViewing] = useState(true);
  const [cachedKeys, setCachedKeys] = useState(() => new Set());
  const seqRef = useRef({ a: 0, b: 0 });
  const slotsRef = useRef(slots);
  slotsRef.current = slots;
  const colorModeRef = useRef(colorMode);
  colorModeRef.current = colorMode;
  const srModeRef = useRef(srMode);
  srModeRef.current = srMode;
  const loadingKeyRef = useRef({ a: "", b: "" });

  const patchSlot = useCallback((id, patch) => {
    setSlots((prev) => ({ ...prev, [id]: { ...prev[id], ...patch } }));
  }, []);

  const refreshIndex = useCallback(async () => {
    try {
      const r = await fetch("/api/imagery/index");
      if (!r.ok) return;
      const data = await r.json();
      const next = new Set();
      (data?.items || []).forEach((it) => {
        if (it?.key && Number(it.render_ver || 1) >= 8) next.add(it.key);
      });
      setCachedKeys(next);
    } catch {
      // Non-fatal
    }
  }, []);

  const load = useCallback(
    async (id, year, period, opts = {}) => {
      const {
        force = false,
        sensorMode = slotsRef.current[id]?.sensorMode || "auto",
        sr = srModeRef.current,
        enableNow = true,
      } = opts;
      const y = Number(year);
      const slotKey = `${y}|${period}|${sensorMode}|${sr}|${force ? "force" : "cached"}`;
      // Already showing exactly this year/season/sensor: never re-download the ~7 MB PNG.
      const cur = slotsRef.current[id];
      if (
        !force &&
        cur?.state === "ready" &&
        cur.year === y &&
        cur.period === period &&
        cur.sensorMode === sensorMode &&
        (cur.meta?.sr_mode || "off") === sr &&
        cur.meta
      ) {
        if (enableNow) setEnabled(true);
        return;
      }
      if (loadingKeyRef.current[id] === slotKey) return; // identical request already in flight
      loadingKeyRef.current[id] = slotKey;
      const mySeq = (seqRef.current[id] += 1);
      // Keep previous meta visible while building/downloading so the map never flashes blank.
      patchSlot(id, {
        year: y,
        period,
        sensorMode,
        state: "loading",
        progressPct: 15,
        progressLabel: "Đang gửi yêu cầu GEE...",
        error: "",
      });
      if (enableNow) setEnabled(true);
      try {
        const reqStartedAt = performance.now();
        const range = buildPeriodRange(y, period);
        if (range.isFuture) {
          throw new Error(`Kỳ ${range.start.slice(0, 7)} chưa tới ngày hiện tại.`);
        }
        let res = await postJson("/api/imagery/build", {
          start_date: range.start,
          end_date: range.end,
          force,
          sensor_mode: sensorMode,
          sr_mode: sr,
        });
        const fromInstantCache = res.state === "ready";
        const startedAt = Date.now();
        let pollErrors = 0;
        let simPct = 35;
        while (res.state === "pending") {
          if (mySeq !== seqRef.current[id]) return;
          if (Date.now() - startedAt > 8 * 60 * 1000) throw new Error("Quá thời gian chờ dựng ảnh GEE (8 phút).");
          simPct = Math.min(82, simPct + 5);
          patchSlot(id, {
            progressPct: simPct,
            progressLabel: sr === "sen2sr" ? "Đang dựng GEE & nâng nét AI 2.5m..." : "Đang lọc mây Cloud Score+ & ghép ảnh...",
          });
          await sleep(650);
          try {
            res = await fetchJsonRetry(`/api/imagery/job/${res.job_id}`, undefined, 2);
            pollErrors = 0;
          } catch (pollErr) {
            pollErrors += 1;
            if (pollErrors > 10) throw pollErr;
          }
        }
        if (mySeq !== seqRef.current[id]) return;
        if (res.state !== "ready") throw new Error(res.detail || "Không dựng được ảnh.");
        // Stream 256x256 XYZ tiles immediately when available instead of blocking on a 7MB full-park PNG.
        const hasTiles = Boolean(colorModeRef.current === "false" ? res.false_tiles_url : res.rgb_tiles_url);
        if (!hasTiles) {
          patchSlot(id, { progressPct: 90, progressLabel: "Đang tải & giải mã ảnh lên bản đồ..." });
          const activeUrl = colorModeRef.current === "false" ? res.false_url : res.rgb_url;
          const activeOk = await preloadVerifiedImage(activeUrl);
          if (!activeOk) {
            throw new Error("Ảnh vừa dựng tải về lỗi (mạng/máy chủ). Ảnh đã có trong cache — bấm Thử lại để mở đúng năm/mùa này.");
          }
        }
        if (mySeq !== seqRef.current[id]) return;
        const loadMs = Math.round(performance.now() - reqStartedAt);
        patchSlot(id, {
          state: "ready",
          progressPct: 100,
          progressLabel: fromInstantCache ? "⚡ Tải nhanh từ bộ nhớ đệm!" : "Đã load xong bản đồ!",
          loadMs,
          fromCache: fromInstantCache || String(res.sensor || "").includes("Cache"),
          meta: res,
          error: "",
        });
        if (res.key) {
          setCachedKeys((prev) => {
            const nxt = new Set(prev);
            nxt.add(res.key);
            return nxt;
          });
        }
      } catch (err) {
        if (mySeq !== seqRef.current[id]) return;
        patchSlot(id, { state: "failed", error: friendlyImageryError(err) });
      } finally {
        if (loadingKeyRef.current[id] === slotKey) loadingKeyRef.current[id] = "";
      }
    },
    [patchSlot]
  );

  const selectSlot = useCallback(
    (id, year, period, sensorMode) => {
      const nextSensor = sensorMode ?? slotsRef.current[id]?.sensorMode ?? "auto";
      load(id, year, period, { sensorMode: nextSensor, enableNow: true });
    },
    [load]
  );

  const swapAB = useCallback(() => {
    seqRef.current = { a: seqRef.current.a + 1, b: seqRef.current.b + 1 };
    setSlots((prev) => ({ a: prev.b, b: prev.a }));
  }, []);

  const toggleCompare = useCallback(
    (on) => {
      const nextOn = typeof on === "boolean" ? on : compareMode === "single";
      if (!nextOn) {
        setCompareMode("single");
        return;
      }
      setCompareMode((prev) => (prev === "single" ? "split" : prev));
      const b = slotsRef.current.b;
      if (b.state === "idle" || !b.meta) {
        load("b", b.year, b.period, { sensorMode: b.sensorMode, enableNow: true });
      }
    },
    [compareMode, load]
  );

  const activateDefault = useCallback(() => {
    setEnabled(true);
    const a = slotsRef.current.a;
    if (a.state === "idle" || !a.meta) {
      load("a", a.year, a.period, { sensorMode: a.sensorMode, enableNow: true });
    }
  }, [load]);

  const close = useCallback(() => {
    setEnabled(false);
    setCompareMode("single");
    seqRef.current = { a: seqRef.current.a + 1, b: seqRef.current.b + 1 };
  }, []);

  useEffect(() => {
    refreshIndex();
  }, [refreshIndex]);

  useEffect(() => {
    if (!enabled || compareMode !== "blink") return undefined;
    const t = setInterval(() => setBlinkShowB((v) => !v), 1050);
    return () => clearInterval(t);
  }, [enabled, compareMode]);

  // A layer may only be shown when its meta actually matches the selected year/season/sensor.
  // Keeping the previous image under the new label (while the new period builds) misrepresents data.
  const metaMatchesSlot = useCallback((slot) => {
    if (!slot?.meta) return false;
    if (slot.state === "ready") return true;
    if (slot.state !== "loading") return false;
    const range = buildPeriodRange(slot.year, slot.period);
    const datesMatch = slot.meta.start_date === range.start && slot.meta.end_date === range.end;
    const sensorMatches =
      slot.sensorMode === "auto" || !slot.meta.sensor_mode || slot.meta.sensor_mode === slot.sensorMode;
    return datesMatch && sensorMatches;
  }, []);

  const layerA = useMemo(() => {
    if (!enabled || !metaMatchesSlot(slots.a)) return null;
    const url = colorMode === "false" ? slots.a.meta.false_url : slots.a.meta.rgb_url;
    const tilesUrl = colorMode === "false" ? slots.a.meta.false_tiles_url : slots.a.meta.rgb_tiles_url;
    const previewUrl = colorMode === "false" ? slots.a.meta.false_preview_url : slots.a.meta.rgb_preview_url;
    return url ? { id: "a", meta: slots.a.meta, url, tilesUrl, previewUrl, opacity: 1 } : null;
  }, [enabled, slots.a, colorMode, metaMatchesSlot]);

  const layerB = useMemo(() => {
    if (!enabled || compareMode === "single" || !metaMatchesSlot(slots.b)) return null;
    const url = colorMode === "false" ? slots.b.meta.false_url : slots.b.meta.rgb_url;
    const tilesUrl = colorMode === "false" ? slots.b.meta.false_tiles_url : slots.b.meta.rgb_tiles_url;
    const previewUrl = colorMode === "false" ? slots.b.meta.false_preview_url : slots.b.meta.rgb_preview_url;
    if (!url) return null;
    let opacity = 1;
    if (compareMode === "fade") opacity = mix;
    else if (compareMode === "blink") opacity = blinkShowB ? 1 : 0;
    return { id: "b", meta: slots.b.meta, url, tilesUrl, previewUrl, opacity };
  }, [enabled, compareMode, slots.b, colorMode, mix, blinkShowB, metaMatchesSlot]);

  // Only preload full PNG when XYZ tiles are unavailable (never download redundant 20MB PNGs over tiles).
  useEffect(() => {
    if (!enabled) return;
    [slots.a, slots.b].forEach((slot) => {
      if (!metaMatchesSlot(slot)) return;
      const tilesUrl = colorMode === "false" ? slot.meta.false_tiles_url : slot.meta.rgb_tiles_url;
      if (tilesUrl) return;
      const url = colorMode === "false" ? slot.meta.false_url : slot.meta.rgb_url;
      if (url) preloadVerifiedImage(url);
    });
  }, [enabled, colorMode, slots.a.meta, slots.b.meta, metaMatchesSlot]);

  return {
    enabled,
    setEnabled,
    slots,
    colorMode,
    setColorMode,
    srMode,
    setSrMode,
    compareMode,
    setCompareMode,
    splitPct,
    setSplitPct,
    mix,
    setMix,
    blinkShowB,
    hideDensityWhileViewing,
    setHideDensityWhileViewing,
    cachedKeys,
    load,
    selectSlot,
    swapAB,
    toggleCompare,
    activateDefault,
    close,
    layerA,
    layerB,
  };
}
