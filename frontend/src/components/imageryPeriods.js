const LAST_YEAR = Math.max(2026, new Date().getFullYear());
export const IMAGERY_YEARS = Array.from({ length: LAST_YEAR - 2023 + 1 }, (_, i) => LAST_YEAR - i);

export const PERIOD_OPTIONS = [
  { id: "all", label: "Cả năm" },
  { id: "dry", label: "Mùa khô (T1–T3)" },
  { id: "transition", label: "Chuyển mùa (T4–T6)" },
  { id: "flood", label: "Mùa lũ (T8–T11)" },
  { id: "q1", label: "Quý 1 (T1–T3)" },
  { id: "q2", label: "Quý 2 (T4–T6)" },
  { id: "q3", label: "Quý 3 (T7–T9)" },
  { id: "q4", label: "Quý 4 (T10–T12)" },
  ...Array.from({ length: 12 }, (_, i) => ({ id: String(i + 1), label: `Tháng ${i + 1}` })),
];

const pad = (n) => String(n).padStart(2, "0");

export function buildPeriodRange(year, periodId) {
  const y = Number(year);
  const lastDay = (m) => new Date(y, m, 0).getDate();
  let m0 = 1;
  let m1 = 12;
  if (periodId === "dry" || periodId === "q1") [m0, m1] = [1, 3];
  else if (periodId === "transition" || periodId === "q2") [m0, m1] = [4, 6];
  else if (periodId === "flood") [m0, m1] = [8, 11];
  else if (periodId === "q3") [m0, m1] = [7, 9];
  else if (periodId === "q4") [m0, m1] = [10, 12];
  else if (periodId !== "all") m0 = m1 = Number(periodId);
  const start = `${y}-${pad(m0)}-01`;
  let end = `${y}-${pad(m1)}-${pad(lastDay(m1))}`;
  const today = new Date().toISOString().slice(0, 10);
  if (start > today) return { start, end: start, isFuture: true };
  if (end > today) end = today;
  return { start, end, isFuture: false };
}

export function periodLabel(year, periodId) {
  const p = PERIOD_OPTIONS.find((o) => o.id === periodId);
  return `${year} · ${p ? p.label.replace(/ \(.*\)/, "") : periodId}`;
}

/** Map an analysis date range back to the closest preset period. */
export function guessPeriod(start, end) {
  if (!start || !end) return null;
  const y = Number(start.slice(0, 4));
  const sm = Number(start.slice(5, 7));
  const em = Number(end.slice(5, 7));
  if (!Number.isFinite(y)) return null;
  if (start.slice(0, 4) !== end.slice(0, 4)) return { year: y, period: "all" };
  if (sm === 1 && em === 12) return { year: y, period: "all" };
  if (sm === 1 && em === 3) return { year: y, period: "dry" };
  if (sm === 8 && em === 11) return { year: y, period: "flood" };
  if (sm === 4 && em === 6) return { year: y, period: "q2" };
  if (sm === 7 && em === 9) return { year: y, period: "q3" };
  if (sm === 10 && em === 12) return { year: y, period: "q4" };
  if (sm === em) return { year: y, period: String(sm) };
  return { year: y, period: "all" };
}
