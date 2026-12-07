import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { buildPeriodRange } from "../components/imageryPeriods";

const emptySlot = (year, period, sensorMode = "auto") => ({
  year: Number(year),
  period,
  sensorMode,
  state: "idle", // "idle" | "loading" | "ready" | "failed"
  meta: null,
  error: "",
});

async function postJson(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data?.detail || `HTTP ${res.status}`);
  return data;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function preloadDecodedImage(url) {
  if (!url || typeof window === "undefined") return Promise.resolve();
  return new Promise((resolve) => {
    const img = new window.Image();
    img.decoding = "async";
    let settled = false;
    const done = () => {
      if (settled) return;
      settled = true;
      resolve();
    };
    const timer = setTimeout(done, 4500);
    img.onload = () => {
      if (typeof img.decode === "function") {
        img.decode().catch(() => {}).finally(() => {
          clearTimeout(timer);
          done();
        });
      } else {
        clearTimeout(timer);
        done();
      }
    };
    img.onerror = () => {
      clearTimeout(timer);
      done();
    };
    img.src = url;
  });
}

export function useSeasonalImagery() {
  const [enabled, setEnabled] = useState(false);
  const [slots, setSlots] = useState(() => ({
    a: emptySlot(2025, "dry", "auto"),
    b: emptySlot(2024, "flood", "auto"),
  }));
  const [colorMode, setColorMode] = useState("rgb"); // "rgb" | "false"
  const [compareMode, setCompareMode] = useState("single"); // "single" | "split" | "fade" | "blink"
  const [splitPct, setSplitPct] = useState(50);
  const [mix, setMix] = useState(0.5);
  const [blinkShowB, setBlinkShowB] = useState(false);
  const [hideDensityWhileViewing, setHideDensityWhileViewing] = useState(true);
  const [cachedKeys, setCachedKeys] = useState(() => new Set());
  const seqRef = useRef({ a: 0, b: 0 });
  const slotsRef = useRef(slots);
  slotsRef.current = slots;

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
        if (it?.key && Number(it.render_ver || 1) >= 2) next.add(it.key);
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
        enableNow = true,
      } = opts;
      const y = Number(year);
      const mySeq = (seqRef.current[id] += 1);
      // Keep previous meta visible while building/downloading so the map never flashes blank.
      patchSlot(id, { year: y, period, sensorMode, state: "loading", error: "" });
      if (enableNow) setEnabled(true);
      try {
        const range = buildPeriodRange(y, period);
        if (range.isFuture) {
          throw new Error(`Kỳ ${range.start.slice(0, 7)} chưa tới ngày hiện tại.`);
        }
        let res = await postJson("/api/imagery/build", {
          start_date: range.start,
          end_date: range.end,
          force,
          sensor_mode: sensorMode,
        });
        const startedAt = Date.now();
        while (res.state === "pending") {
          if (mySeq !== seqRef.current[id]) return;
          if (Date.now() - startedAt > 8 * 60 * 1000) throw new Error("Quá thời gian chờ dựng ảnh GEE.");
          await sleep(1600);
          const r = await fetch(`/api/imagery/job/${res.job_id}`);
          res = await r.json();
        }
        if (mySeq !== seqRef.current[id]) return;
        if (res.state !== "ready") throw new Error(res.detail || "Không dựng được ảnh.");
        await Promise.all([
          preloadDecodedImage(res.rgb_url),
          preloadDecodedImage(res.false_url),
        ]);
        if (mySeq !== seqRef.current[id]) return;
        patchSlot(id, { state: "ready", meta: res, error: "" });
        if (res.key) {
          setCachedKeys((prev) => {
            const nxt = new Set(prev);
            nxt.add(res.key);
            return nxt;
          });
        }
      } catch (err) {
        if (mySeq !== seqRef.current[id]) return;
        patchSlot(id, { state: "failed", error: err.message || String(err) });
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

  const layerA = useMemo(() => {
    if (!enabled || !slots.a.meta) return null;
    const url = colorMode === "false" ? slots.a.meta.false_url : slots.a.meta.rgb_url;
    return url ? { id: "a", meta: slots.a.meta, url, opacity: 1 } : null;
  }, [enabled, slots.a.meta, colorMode]);

  const layerB = useMemo(() => {
    if (!enabled || compareMode === "single" || !slots.b.meta) return null;
    const url = colorMode === "false" ? slots.b.meta.false_url : slots.b.meta.rgb_url;
    if (!url) return null;
    let opacity = 1;
    if (compareMode === "fade") opacity = mix;
    else if (compareMode === "blink") opacity = blinkShowB ? 1 : 0;
    return { id: "b", meta: slots.b.meta, url, opacity };
  }, [enabled, compareMode, slots.b.meta, colorMode, mix, blinkShowB]);

  return {
    enabled,
    setEnabled,
    slots,
    colorMode,
    setColorMode,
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
