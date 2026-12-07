export const MIN_LABEL_AREA_M2 = 300;
export const RECOMMENDED_MIN_AREA_M2 = 400;
export const RECOMMENDED_SAMPLES_PER_CLASS = 15;
export const DEFAULT_S2_GRID_ORIGIN = [105.479115, 10.761052];

const M_PER_DEG_LAT = 110612.0;
const M_PER_DEG_LON = 111320.0 * Math.cos((10.71 * Math.PI) / 180);

export const LABEL_CLASSES = [
  {
    id: 1,
    name: "Rừng tràm",
    color: "#1b5e20",
    colorHint: "Đỏ thẫm / Nâu sậm",
    drawAction: "Khoanh vùng lõi nhám",
    s2False: { lo: "#2f140f", mid: "#40211d", hi: "#5a322c" },
    s2Rgb: { lo: "#171415", mid: "#211d1f", hi: "#332d30" },
  },
  {
    id: 2,
    name: "Cỏ / Lúa ma - Cỏ ống",
    color: "#8bc34a",
    colorHint: "Đỏ tươi chói, rất mướt",
    drawAction: "Khoanh mảng lớn",
    s2False: { lo: "#9c173b", mid: "#b72948", hi: "#d24158" },
    s2Rgb: { lo: "#1f3720", mid: "#29482b", hi: "#3b613e" },
  },
  {
    id: 3,
    name: "Đồng cỏ năng",
    color: "#cddc39",
    colorHint: "Đỏ hồng xỉn / Rêu nâu",
    drawAction: "Khoanh lõi đồng màu",
    s2False: { lo: "#35512c", mid: "#456744", hi: "#578f66" },
    s2Rgb: { lo: "#503532", mid: "#674441", hi: "#7e5753" },
  },
  {
    id: 4,
    name: "Sen / Súng / Thủy sinh",
    color: "#e91e63",
    colorHint: "Rêu thẫm xen trũng nước",
    drawAction: "Khoanh giữa ô trũng",
    s2False: { lo: "#1c3318", mid: "#2b4023", hi: "#3c4d32" },
    s2Rgb: { lo: "#2d191b", mid: "#402326", hi: "#533235" },
  },
  {
    id: 5,
    name: "Mặt nước",
    color: "#03a9f4",
    colorHint: "Đen thui / Xanh đen đặc kịt",
    drawAction: "Khoanh giữa hồ / kênh",
    s2False: { lo: "#00445f", mid: "#006d8e", hi: "#038db4" },
    s2Rgb: { lo: "#4f6c66", mid: "#6d8e87", hi: "#87a9a2" },
  },
  {
    id: 6,
    name: "Đất trống / Đất cháy",
    color: "#8d6e63",
    colorHint: "Xanh lá xỉn / Trắng đục đốm",
    drawAction: "Khoanh vùng lõi khô",
    s2False: { lo: "#044354", mid: "#286b7b", hi: "#51a0a9" },
    s2Rgb: { lo: "#546258", mid: "#6b7b6f", hi: "#849488" },
  },
  {
    id: 7,
    name: "Đê / Kênh / Công trình",
    color: "#ff9800",
    colorHint: "Vệt trắng sáng / Xanh lơ",
    drawAction: "Dùng Đường dọc vệt",
    s2False: { lo: "#535768", mid: "#6e9fa4", hi: "#87ffff" },
    s2Rgb: { lo: "#7f847f", mid: "#9fa49f", hi: "#bfc4bf" },
  },
];

export function getLabelClassMeta(classId) {
  return LABEL_CLASSES.find((c) => c.id === Number(classId)) || LABEL_CLASSES[0];
}

export function getClassSatelliteStops(classId, s2RefKind = "false") {
  const meta = getLabelClassMeta(classId);
  return s2RefKind === "rgb" ? meta.s2Rgb : meta.s2False;
}

export function getEffectiveLabelColor(classId, { s2RefKind = "false", syncSatelliteColors = true } = {}) {
  const meta = getLabelClassMeta(classId);
  if (!syncSatelliteColors || s2RefKind === "none") return meta.color;
  const stops = s2RefKind === "rgb" ? meta.s2Rgb : meta.s2False;
  return stops?.mid || meta.color;
}

export function formatAreaLabel(areaM2) {
  const val = Number(areaM2) || 0;
  if (val >= 10000) return `${(val / 10000).toFixed(2)} ha`;
  return `${Math.round(val).toLocaleString()} m²`;
}

export function roundCoord(coord) {
  return [Number(coord[0].toFixed(6)), Number(coord[1].toFixed(6))];
}

export function snapCoordToGrid(coord, gridOrigin = DEFAULT_S2_GRID_ORIGIN, stepM = 10) {
  const ox = gridOrigin?.[0] ?? DEFAULT_S2_GRID_ORIGIN[0];
  const oy = gridOrigin?.[1] ?? DEFAULT_S2_GRID_ORIGIN[1];
  const dxM = (coord[0] - ox) * M_PER_DEG_LON;
  const dyM = (coord[1] - oy) * M_PER_DEG_LAT;
  const snappedX = ox + (Math.round(dxM / stepM) * stepM) / M_PER_DEG_LON;
  const snappedY = oy + (Math.round(dyM / stepM) * stepM) / M_PER_DEG_LAT;
  return roundCoord([snappedX, snappedY]);
}

export function snapRingCoords(ring, gridOrigin = DEFAULT_S2_GRID_ORIGIN, stepM = 10) {
  if (!Array.isArray(ring) || ring.length < 4) return ring;
  const open = ring.slice(0, -1).map((pt) => snapCoordToGrid(pt, gridOrigin, stepM));
  return [...open, open[0]];
}

export function computePolygonMetrics(coords) {
  if (!Array.isArray(coords) || coords.length < 3) {
    return { areaM2: 0, widthM: 0, heightM: 0, pixels10m: 0 };
  }
  const open =
    coords.length >= 4 &&
    coords[0][0] === coords[coords.length - 1][0] &&
    coords[0][1] === coords[coords.length - 1][1]
      ? coords.slice(0, -1)
      : coords;
  if (open.length < 3) {
    return { areaM2: 0, widthM: 0, heightM: 0, pixels10m: 0 };
  }
  const origin = open[0];
  const pts = open.map((p) => [(p[0] - origin[0]) * M_PER_DEG_LON, (p[1] - origin[1]) * M_PER_DEG_LAT]);

  let area2 = 0;
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < pts.length; i += 1) {
    const [x1, y1] = pts[i];
    const [x2, y2] = pts[(i + 1) % pts.length];
    area2 += x1 * y2 - x2 * y1;
    if (x1 < minX) minX = x1;
    if (x1 > maxX) maxX = x1;
    if (y1 < minY) minY = y1;
    if (y1 > maxY) maxY = y1;
  }
  const areaM2 = Math.abs(area2) * 0.5;
  return {
    areaM2: Math.round(areaM2 * 10) / 10,
    widthM: Math.round(maxX - minX),
    heightM: Math.round(maxY - minY),
    pixels10m: Math.max(0, Math.round(areaM2 / 100)),
  };
}

export function buildSnappedRect(
  startCoord,
  endCoord,
  { autoSnap = true, minAreaM2 = MIN_LABEL_AREA_M2, gridOrigin = DEFAULT_S2_GRID_ORIGIN } = {}
) {
  const anchor = autoSnap ? snapCoordToGrid(startCoord, gridOrigin, 10) : roundCoord(startCoord);
  const rawDxM = (endCoord[0] - anchor[0]) * M_PER_DEG_LON;
  const rawDyM = (endCoord[1] - anchor[1]) * M_PER_DEG_LAT;
  const signX = rawDxM >= 0 ? 1 : -1;
  const signY = rawDyM >= 0 ? 1 : -1;

  let widthM = Math.abs(rawDxM);
  let heightM = Math.abs(rawDyM);
  let autoAdjusted = false;

  if (autoSnap) {
    widthM = Math.max(10, Math.round(widthM / 10) * 10);
    heightM = Math.max(10, Math.round(heightM / 10) * 10);
    if (widthM * heightM < minAreaM2) {
      autoAdjusted = true;
      if (Math.max(widthM, heightM) >= 30 && Math.min(widthM, heightM) >= 10) {
        // Keep elongated 10m×30m+ strips (canals/dykes) cleanly >= 300 m²
      } else {
        widthM = Math.max(20, widthM);
        heightM = Math.max(20, heightM);
      }
    }
  }

  const endLng = anchor[0] + (signX * widthM) / M_PER_DEG_LON;
  const endLat = anchor[1] + (signY * heightM) / M_PER_DEG_LAT;
  const p0 = roundCoord(anchor);
  const p1 = roundCoord([endLng, anchor[1]]);
  const p2 = roundCoord([endLng, endLat]);
  const p3 = roundCoord([anchor[0], endLat]);
  const ring = [p0, p1, p2, p3, p0];
  const metrics = computePolygonMetrics(ring);
  return {
    ring,
    widthM: Math.round(widthM),
    heightM: Math.round(heightM),
    areaM2: metrics.areaM2,
    pixels10m: metrics.pixels10m,
    autoAdjusted,
  };
}

function perpDistanceM(pt, a, b) {
  const px = (pt[0] - a[0]) * M_PER_DEG_LON;
  const py = (pt[1] - a[1]) * M_PER_DEG_LAT;
  const bx = (b[0] - a[0]) * M_PER_DEG_LON;
  const by = (b[1] - a[1]) * M_PER_DEG_LAT;
  const len2 = bx * bx + by * by;
  if (len2 <= 1e-9) return Math.hypot(px, py);
  const t = Math.max(0, Math.min(1, (px * bx + py * by) / len2));
  return Math.hypot(px - t * bx, py - t * by);
}

function rdpSimplify(pts, tolM) {
  if (pts.length <= 3) return pts;
  let maxDist = -1;
  let splitIdx = 0;
  for (let i = 1; i < pts.length - 1; i += 1) {
    const d = perpDistanceM(pts[i], pts[0], pts[pts.length - 1]);
    if (d > maxDist) {
      maxDist = d;
      splitIdx = i;
    }
  }
  if (maxDist > tolM) {
    const left = rdpSimplify(pts.slice(0, splitIdx + 1), tolM);
    const right = rdpSimplify(pts.slice(splitIdx), tolM);
    return [...left.slice(0, -1), ...right];
  }
  return [pts[0], pts[pts.length - 1]];
}

export function simplifyFreehandCoords(coords, toleranceM = 2.5) {
  if (!Array.isArray(coords) || coords.length < 4) return coords;
  const firstPart = rdpSimplify(coords, toleranceM);
  const deduped = [];
  for (let i = 0; i < firstPart.length; i += 1) {
    const c = roundCoord(firstPart[i]);
    const prev = deduped[deduped.length - 1];
    if (!prev || prev[0] !== c[0] || prev[1] !== c[1]) {
      deduped.push(c);
    }
  }
  return deduped;
}

export function pointInRing(lng, lat, ring) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = ring[i][0];
    const yi = ring[i][1];
    const xj = ring[j][0];
    const yj = ring[j][1];
    const intersect =
      yi > lat !== yj > lat && lng < ((xj - xi) * (lat - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function segmentsIntersect(a, b, c, d) {
  const cross = (p, q, r) => (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
  const onSeg = (p, q, r) =>
    Math.min(p[0], r[0]) <= q[0] &&
    q[0] <= Math.max(p[0], r[0]) &&
    Math.min(p[1], r[1]) <= q[1] &&
    q[1] <= Math.max(p[1], r[1]);

  const d1 = cross(c, d, a);
  const d2 = cross(c, d, b);
  const d3 = cross(a, b, c);
  const d4 = cross(a, b, d);

  if (((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0))) {
    return true;
  }
  return (
    (d1 === 0 && onSeg(c, a, d)) ||
    (d2 === 0 && onSeg(c, b, d)) ||
    (d3 === 0 && onSeg(a, c, b)) ||
    (d4 === 0 && onSeg(a, d, b))
  );
}

export function hasSelfIntersection(coords) {
  if (!Array.isArray(coords) || coords.length < 4) return false;
  const open =
    coords[0][0] === coords[coords.length - 1][0] &&
    coords[0][1] === coords[coords.length - 1][1]
      ? coords.slice(0, -1)
      : coords;
  const n = open.length;
  if (n < 4) return false;
  for (let i = 0; i < n; i += 1) {
    const a1 = open[i];
    const a2 = open[(i + 1) % n];
    for (let j = i + 2; j < n; j += 1) {
      if (i === 0 && j === n - 1) continue;
      const b1 = open[j];
      const b2 = open[(j + 1) % n];
      if (segmentsIntersect(a1, a2, b1, b2)) return true;
    }
  }
  return false;
}

export function computeLineLengthM(coords) {
  if (!Array.isArray(coords) || coords.length < 2) return 0;
  let total = 0;
  for (let i = 0; i < coords.length - 1; i += 1) {
    const dx = (coords[i + 1][0] - coords[i][0]) * M_PER_DEG_LON;
    const dy = (coords[i + 1][1] - coords[i][1]) * M_PER_DEG_LAT;
    total += Math.hypot(dx, dy);
  }
  return Math.round(total * 10) / 10;
}

const LINE_BUFFER_CACHE = new WeakMap();
const FEATURE_AREA_CACHE = new WeakMap();

export function computeLineBufferRing(coords, radiusM = 10) {
  if (!Array.isArray(coords) || coords.length < 2) return null;
  const r = Math.max(2.5, Math.min(50, Number(radiusM) || 10));
  const cached = LINE_BUFFER_CACHE.get(coords);
  if (cached && cached.radius === r) return cached.ring;
  const origin = coords[0];
  const mPts = coords.map((p) => [(p[0] - origin[0]) * M_PER_DEG_LON, (p[1] - origin[1]) * M_PER_DEG_LAT]);

  const normals = [];
  for (let i = 0; i < mPts.length - 1; i += 1) {
    const dx = mPts[i + 1][0] - mPts[i][0];
    const dy = mPts[i + 1][1] - mPts[i][1];
    const len = Math.hypot(dx, dy);
    if (len > 1e-6) normals.push([-dy / len, dx / len]);
  }
  if (normals.length === 0) return null;

  const leftSide = [];
  const rightSide = [];
  for (let i = 0; i < mPts.length; i += 1) {
    const nPrev = normals[Math.max(0, Math.min(normals.length - 1, i - 1))];
    const nNext = normals[Math.max(0, Math.min(normals.length - 1, i))];
    let nx = nPrev[0] + nNext[0];
    let ny = nPrev[1] + nNext[1];
    const nLen = Math.hypot(nx, ny);
    let scale = r;
    if (nLen > 1e-4) {
      nx /= nLen;
      ny /= nLen;
      const dot = Math.max(0.45, nx * nNext[0] + ny * nNext[1]);
      scale = Math.min(r * 1.8, r / dot);
    } else {
      nx = nNext[0];
      ny = nNext[1];
    }
    const [px, py] = mPts[i];
    leftSide.push([px + nx * scale, py + ny * scale]);
    rightSide.unshift([px - nx * scale, py - ny * scale]);
  }

  const ringM = [...leftSide, ...rightSide, leftSide[0]];
  const out = ringM.map(([x, y]) => roundCoord([origin[0] + x / M_PER_DEG_LON, origin[1] + y / M_PER_DEG_LAT]));
  LINE_BUFFER_CACHE.set(coords, { radius: r, ring: out });
  return out;
}

export function computeFeatureAreaM2(feat) {
  if (!feat) return 0;
  if (feat.properties?.area_m2 != null) return Number(feat.properties.area_m2) || 0;
  const cached = FEATURE_AREA_CACHE.get(feat);
  if (cached !== undefined) return cached;
  const geom = feat.geometry;
  if (!geom) return 0;
  let val = 0;
  if (geom.type === "LineString") {
    const len = computeLineLengthM(geom.coordinates);
    const radius = Number(feat.properties?.buffer_m || 10);
    val = Math.round(len * radius * 2);
  } else {
    const ring = geom.coordinates?.[0];
    val = ring ? computePolygonMetrics(ring).areaM2 : 0;
  }
  FEATURE_AREA_CACHE.set(feat, val);
  return val;
}

export function distancePointToLineM(coord, lineCoords) {
  if (!coord || !Array.isArray(lineCoords) || lineCoords.length < 2) return Infinity;
  let best = Infinity;
  for (let i = 0; i < lineCoords.length - 1; i += 1) {
    const d = perpDistanceM(coord, lineCoords[i], lineCoords[i + 1]);
    if (d < best) best = d;
  }
  return best;
}

export function findClosestLabelFeature(features, coord) {
  if (!Array.isArray(features) || features.length === 0 || !coord) return null;
  let bestFeat = null;
  let bestArea = Infinity;
  for (let i = features.length - 1; i >= 0; i -= 1) {
    const feat = features[i];
    const geom = feat?.geometry;
    if (!geom) continue;
    let hit = false;
    if (geom.type === "LineString") {
      const hitRadius = Math.max(Number(feat.properties?.buffer_m || 10), 14);
      hit = distancePointToLineM(coord, geom.coordinates) <= hitRadius;
    } else if (geom.type === "Polygon") {
      const ring = geom.coordinates?.[0];
      hit = Boolean(ring && pointInRing(coord[0], coord[1], ring));
    }
    if (hit) {
      const area = computeFeatureAreaM2(feat) || Infinity;
      if (area < bestArea) {
        bestArea = area;
        bestFeat = feat;
      }
    }
  }
  return bestFeat;
}

export function shiftCoordsByMeters(coords, dxM = 0, dyM = 0) {
  if (!Array.isArray(coords)) return coords;
  const dLng = dxM / M_PER_DEG_LON;
  const dLat = dyM / M_PER_DEG_LAT;
  return coords.map((pt) => roundCoord([pt[0] + dLng, pt[1] + dLat]));
}

export function shiftGeometryByMeters(geometry, dxM = 0, dyM = 0) {
  if (!geometry) return geometry;
  if (geometry.type === "Polygon" && Array.isArray(geometry.coordinates)) {
    return {
      ...geometry,
      coordinates: geometry.coordinates.map((ring) => shiftCoordsByMeters(ring, dxM, dyM)),
    };
  }
  if (geometry.type === "LineString" && Array.isArray(geometry.coordinates)) {
    return {
      ...geometry,
      coordinates: shiftCoordsByMeters(geometry.coordinates, dxM, dyM),
    };
  }
  return geometry;
}

export function shrinkPolygonToCore(ring, marginM = 10) {
  if (!Array.isArray(ring) || ring.length < 4) return null;
  const open = ring.slice(0, -1);
  let cx = 0;
  let cy = 0;
  for (let i = 0; i < open.length; i += 1) {
    cx += open[i][0];
    cy += open[i][1];
  }
  cx /= open.length;
  cy /= open.length;

  const shrunkOpen = open.map((pt) => {
    const dxM = (pt[0] - cx) * M_PER_DEG_LON;
    const dyM = (pt[1] - cy) * M_PER_DEG_LAT;
    const distM = Math.hypot(dxM, dyM);
    if (distM <= 1) return pt;
    const scale = Math.max(0.28, (distM - marginM) / distM);
    return roundCoord([cx + (dxM * scale) / M_PER_DEG_LON, cy + (dyM * scale) / M_PER_DEG_LAT]);
  });
  const shrunkRing = [...shrunkOpen, shrunkOpen[0]];
  const metrics = computePolygonMetrics(shrunkRing);
  if (metrics.areaM2 < RECOMMENDED_MIN_AREA_M2) return null;
  if (hasSelfIntersection(shrunkOpen)) return null;
  return { ring: shrunkRing, areaM2: metrics.areaM2 };
}

export function getFeatureCenterLngLat(feat) {
  const geom = feat?.geometry;
  if (!geom) return null;
  const coords = geom.type === "LineString" ? geom.coordinates : geom.coordinates?.[0]?.slice(0, -1);
  if (!Array.isArray(coords) || coords.length === 0) return null;
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < coords.length; i += 1) {
    sx += coords[i][0];
    sy += coords[i][1];
  }
  return [sx / coords.length, sy / coords.length];
}

function isPointOnRingBoundary(lng, lat, ring, tolM = 0.25) {
  if (!Array.isArray(ring) || ring.length < 2) return false;
  const pt = [lng, lat];
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    if (perpDistanceM(pt, ring[j], ring[i]) <= tolM) return true;
  }
  return false;
}

function pointStrictlyInPolygon(lng, lat, rings, tolM = 0.25) {
  if (!Array.isArray(rings) || rings.length === 0) return false;
  const outer = rings[0];
  if (!Array.isArray(outer) || outer.length < 3) return false;
  if (isPointOnRingBoundary(lng, lat, outer, tolM) || !pointInRing(lng, lat, outer)) {
    return false;
  }
  for (let h = 1; h < rings.length; h += 1) {
    const hole = rings[h];
    if (!Array.isArray(hole) || hole.length < 3) continue;
    if (isPointOnRingBoundary(lng, lat, hole, tolM) || pointInRing(lng, lat, hole)) {
      return false;
    }
  }
  return true;
}

function segmentsProperlyCross(a1, a2, b1, b2, tolM = 0.25) {
  const minAx = Math.min(a1[0], a2[0]);
  const maxAx = Math.max(a1[0], a2[0]);
  const minAy = Math.min(a1[1], a2[1]);
  const maxAy = Math.max(a1[1], a2[1]);
  const minBx = Math.min(b1[0], b2[0]);
  const maxBx = Math.max(b1[0], b2[0]);
  const minBy = Math.min(b1[1], b2[1]);
  const maxBy = Math.max(b1[1], b2[1]);
  if (maxAx < minBx || maxBx < minAx || maxAy < minBy || maxBy < minAy) {
    return false;
  }
  if (
    perpDistanceM(a1, b1, b2) <= tolM ||
    perpDistanceM(a2, b1, b2) <= tolM ||
    perpDistanceM(b1, a1, a2) <= tolM ||
    perpDistanceM(b2, a1, a2) <= tolM
  ) {
    return false;
  }
  const cross = (p, q, r) => (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
  const d1 = cross(b1, b2, a1);
  const d2 = cross(b1, b2, a2);
  const d3 = cross(a1, a2, b1);
  const d4 = cross(a1, a2, b2);
  return (
    ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) &&
    ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0))
  );
}

function getStrictInteriorPoint(rings, fallbackCenter, tolM = 0.25) {
  if (fallbackCenter && pointStrictlyInPolygon(fallbackCenter[0], fallbackCenter[1], rings, tolM)) {
    return fallbackCenter;
  }
  if (!Array.isArray(rings) || rings.length === 0) return null;
  const ySet = new Set();
  for (let r = 0; r < rings.length; r += 1) {
    const ring = rings[r];
    if (!Array.isArray(ring)) continue;
    for (let i = 0; i < ring.length; i += 1) {
      ySet.add(ring[i][1]);
    }
  }
  const ys = Array.from(ySet).sort((u, v) => u - v);
  if (ys.length < 2) return null;
  const step = ys.length > 80 ? Math.max(1, Math.floor(ys.length / 80)) : 1;
  let bestWidth = -1;
  let bestPt = null;
  for (let k = 0; k < ys.length - 1; k += step) {
    const yMid = (ys[k] + ys[k + 1]) / 2;
    const xs = [];
    for (let r = 0; r < rings.length; r += 1) {
      const ring = rings[r];
      if (!Array.isArray(ring) || ring.length < 3) continue;
      for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
        const y1 = ring[j][1];
        const y2 = ring[i][1];
        if ((y1 > yMid) !== (y2 > yMid)) {
          const xCross = ring[j][0] + ((yMid - y1) * (ring[i][0] - ring[j][0])) / (y2 - y1);
          xs.push(xCross);
        }
      }
    }
    xs.sort((u, v) => u - v);
    for (let m = 0; m + 1 < xs.length; m += 2) {
      const width = xs[m + 1] - xs[m];
      if (width <= bestWidth) continue;
      const xMid = (xs[m] + xs[m + 1]) / 2;
      if (pointStrictlyInPolygon(xMid, yMid, rings, tolM)) {
        bestWidth = width;
        bestPt = [xMid, yMid];
      }
    }
  }
  return bestPt;
}

function ringSamplePoints(rings) {
  const pts = [];
  if (!Array.isArray(rings)) return pts;
  for (let r = 0; r < rings.length; r += 1) {
    const ring = rings[r];
    if (!Array.isArray(ring) || ring.length < 3) continue;
    const last = ring[ring.length - 1];
    const isClosed = ring.length >= 2 && ring[0][0] === last[0] && ring[0][1] === last[1];
    const n = isClosed ? ring.length - 1 : ring.length;
    for (let i = 0; i < n; i += 1) {
      const cur = ring[i];
      const nxt = ring[(i + 1) % n];
      pts.push(cur);
      pts.push([(cur[0] + nxt[0]) / 2, (cur[1] + nxt[1]) / 2]);
    }
  }
  return pts;
}

function polygonsProperlyCross(ringsA, ringsB, tolM = 0.25) {
  for (let ra = 0; ra < ringsA.length; ra += 1) {
    const ringA = ringsA[ra];
    if (!Array.isArray(ringA) || ringA.length < 3) continue;
    for (let ia = 0, ja = ringA.length - 1; ia < ringA.length; ja = ia++) {
      const a1 = ringA[ja];
      const a2 = ringA[ia];
      if (a1[0] === a2[0] && a1[1] === a2[1]) continue;
      for (let rb = 0; rb < ringsB.length; rb += 1) {
        const ringB = ringsB[rb];
        if (!Array.isArray(ringB) || ringB.length < 3) continue;
        for (let ib = 0, jb = ringB.length - 1; ib < ringB.length; jb = ib++) {
          const b1 = ringB[jb];
          const b2 = ringB[ib];
          if (b1[0] === b2[0] && b1[1] === b2[1]) continue;
          if (segmentsProperlyCross(a1, a2, b1, b2, tolM)) return true;
        }
      }
    }
  }
  return false;
}

export function findCrossClassOverlaps(features) {
  const conflictIds = new Set();
  const pairs = [];
  if (!Array.isArray(features) || features.length < 2) {
    return { count: 0, conflictIds, pairs };
  }
  const boxes = features.map((f) => {
    const isLine = f?.geometry?.type === "LineString";
    const rings = isLine ? null : f?.geometry?.coordinates;
    const outer = isLine ? f.geometry.coordinates : rings?.[0];
    if (!Array.isArray(outer) || outer.length < 2) return null;
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < outer.length; i += 1) {
      if (outer[i][0] < minX) minX = outer[i][0];
      if (outer[i][1] < minY) minY = outer[i][1];
      if (outer[i][0] > maxX) maxX = outer[i][0];
      if (outer[i][1] > maxY) maxY = outer[i][1];
    }
    return {
      id: f.id,
      cid: Number(f.properties?.class_id || 1),
      rings: isLine ? [] : rings,
      isLine,
      interiorPt: isLine ? null : getStrictInteriorPoint(rings, getFeatureCenterLngLat(f)),
      samples: isLine ? [] : ringSamplePoints(rings),
      minX,
      minY,
      maxX,
      maxY,
    };
  });

  for (let i = 0; i < boxes.length; i += 1) {
    const a = boxes[i];
    if (!a || a.isLine) continue;
    for (let j = i + 1; j < boxes.length; j += 1) {
      const b = boxes[j];
      if (!b || b.isLine || a.cid === b.cid) continue;
      if (a.maxX < b.minX || b.maxX < a.minX || a.maxY < b.minY || b.maxY < a.minY) continue;
      const hitAtoB =
        (a.interiorPt && pointStrictlyInPolygon(a.interiorPt[0], a.interiorPt[1], b.rings)) ||
        a.samples.some((p) => pointStrictlyInPolygon(p[0], p[1], b.rings));
      const hitBtoA =
        !hitAtoB &&
        ((b.interiorPt && pointStrictlyInPolygon(b.interiorPt[0], b.interiorPt[1], a.rings)) ||
          b.samples.some((p) => pointStrictlyInPolygon(p[0], p[1], a.rings)));
      const crossHit = !hitAtoB && !hitBtoA && polygonsProperlyCross(a.rings, b.rings);
      if (hitAtoB || hitBtoA || crossHit) {
        if (a.id) conflictIds.add(a.id);
        if (b.id) conflictIds.add(b.id);
        pairs.push([i + 1, j + 1]);
      }
    }
  }
  return { count: pairs.length, conflictIds, pairs };
}

function normalizeAsciiText(val) {
  return String(val || "")
    .trim()
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/đ/g, "d");
}

export function resolveImportedClassId(props, fallbackClassId = 1) {
  const fb = Math.min(7, Math.max(1, Number(fallbackClassId) || 1));
  if (!props || typeof props !== "object") return { classId: fb, normalized: false };
  const primary = props.class_id;
  if (primary !== undefined && primary !== null && String(primary).trim() !== "") {
    const n = Number(primary);
    if (Number.isFinite(n) && n >= 1 && n <= 7) {
      return { classId: Math.round(n), normalized: false };
    }
  }
  const aliasKeys = [
    "class_id", "class", "label", "CLASS_ID", "Class_ID",
    "code", "type_id", "class_name", "name", "label_name", "loai",
  ];
  const keywords = [
    [["rung tram", "tram", "melaleuca"], 1],
    [["lua ma", "co ong", "co /", "grass"], 2],
    [["co nang", "eleocharis"], 3],
    [["sen", "sung", "thuy sinh", "lotus"], 4],
    [["mat nuoc", "nuoc", "water"], 5],
    [["dat trong", "dat chay", "chay", "bare", "soil"], 6],
    [["de", "kenh", "cong trinh", "canal", "dyke", "road"], 7],
  ];
  for (let i = 0; i < aliasKeys.length; i += 1) {
    const k = aliasKeys[i];
    const v = props[k];
    if (v === undefined || v === null || String(v).trim() === "") continue;
    const num = Number(v);
    if (Number.isFinite(num) && num >= 1 && num <= 7) {
      return { classId: Math.round(num), normalized: k !== "class_id" };
    }
    const text = normalizeAsciiText(v);
    const m = text.match(/^\s*([1-7])\b/);
    if (m) return { classId: Number(m[1]), normalized: true };
    for (let j = 0; j < keywords.length; j += 1) {
      if (keywords[j][0].some((kw) => text.includes(kw))) {
        return { classId: keywords[j][1], normalized: true };
      }
    }
  }
  return { classId: fb, normalized: false };
}

export function stripZCoords(coords) {
  if (!Array.isArray(coords)) return [];
  if (typeof coords[0] === "number") {
    const lng = Number(coords[0]);
    const lat = Number(coords[1]);
    if (!Number.isFinite(lng) || !Number.isFinite(lat)) return null;
    return [Number(lng.toFixed(6)), Number(lat.toFixed(6))];
  }
  return coords.map(stripZCoords).filter((c) => c !== null && (!Array.isArray(c) || c.length > 0));
}
