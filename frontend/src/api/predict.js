async function fetchWithTimeout(url, options = {}, timeoutMs = 25000) {
  const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
  const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : null;
  try {
    const merged = controller && !options.signal ? { ...options, signal: controller.signal } : options;
    return await fetch(url, merged);
  } catch (err) {
    if (err?.name === "AbortError") {
      throw new Error("Yêu cầu phản hồi quá thời gian chờ — vui lòng thử lại.");
    }
    throw new Error("Không kết nối được tới máy chủ Backend — vui lòng kiểm tra kết nối mạng.");
  } finally {
    if (timer) clearTimeout(timer);
  }
}

async function parseJsonOrThrow(response) {
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    let msg = `HTTP ${response.status}`;
    if (typeof err.detail === "string") {
      msg = err.detail;
    } else if (Array.isArray(err.detail)) {
      msg = err.detail
        .map((item) =>
          typeof item === "string"
            ? item
            : `${Array.isArray(item?.loc) ? item.loc.join(".") : "field"}: ${item?.msg || JSON.stringify(item)}`
        )
        .join("; ");
    } else if (err.detail && typeof err.detail === "object") {
      msg = err.detail.message || JSON.stringify(err.detail);
    }
    throw new Error(msg);
  }
  return response.json();
}

export async function submitPrediction({
  aoiGeojson,
  startDate,
  endDate,
  modelMode = "auto",
  gridSizeM = 50,
  smoothContours = true,
}) {
  const response = await fetchWithTimeout("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      aoi_geojson: aoiGeojson,
      start_date: startDate,
      end_date: endDate,
      model_mode: modelMode,
      grid_size_m: gridSizeM,
      smooth_contours: smoothContours,
    }),
  });
  return parseJsonOrThrow(response);
}

export async function cancelTask(taskId) {
  const response = await fetchWithTimeout(`/api/tasks/${taskId}/cancel`, { method: "POST" });
  return parseJsonOrThrow(response);
}

export async function fetchTaskStatus(taskId) {
  const response = await fetchWithTimeout(`/api/tasks/${taskId}`);
  return parseJsonOrThrow(response);
}

export async function fetchTaskHistory(limit = 30) {
  const response = await fetchWithTimeout(`/api/tasks?limit=${limit}`);
  return parseJsonOrThrow(response);
}

export async function deleteTask(taskId) {
  const response = await fetchWithTimeout(`/api/tasks/${taskId}`, { method: "DELETE" });
  return parseJsonOrThrow(response);
}

export async function compareTasks(baseTaskId, targetTaskId) {
  const params = new URLSearchParams({
    base_task_id: baseTaskId,
    target_task_id: targetTaskId,
  });
  const response = await fetchWithTimeout(`/api/compare?${params.toString()}`, {}, 60000);
  return parseJsonOrThrow(response);
}

export async function fetchSystemStatus() {
  const response = await fetchWithTimeout("/api/system/status");
  return parseJsonOrThrow(response);
}

export async function fetchWebLabels() {
  const response = await fetchWithTimeout("/api/labels/web");
  return parseJsonOrThrow(response);
}

export async function clearWebLabels() {
  const response = await fetchWithTimeout("/api/labels/web", { method: "DELETE" });
  return parseJsonOrThrow(response);
}

export async function rasterizeWebLabels(featureCollection) {
  const response = await fetchWithTimeout(
    "/api/labels/rasterize",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(featureCollection),
    },
    60000
  );
  return parseJsonOrThrow(response);
}

export async function sanitizeWebLabels(featureCollection) {
  const response = await fetchWithTimeout("/api/labels/sanitize", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(featureCollection),
  });
  return parseJsonOrThrow(response);
}

export async function startRetrainUnet(epochs = 15, encoderName = "resnet34") {
  const response = await fetchWithTimeout("/api/labels/train", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ epochs, encoder_name: encoderName }),
  });
  return parseJsonOrThrow(response);
}

export async function fetchRetrainStatus(jobId) {
  const response = await fetchWithTimeout(`/api/labels/train/${jobId}`);
  return parseJsonOrThrow(response);
}

export async function fetchActiveRetrainJob() {
  const response = await fetchWithTimeout("/api/labels/train/active");
  return parseJsonOrThrow(response);
}

export async function cancelRetrainUnet(jobId) {
  const response = await fetchWithTimeout(`/api/labels/train/${jobId}/cancel`, { method: "POST" });
  return parseJsonOrThrow(response);
}

export function getTrainWebSocketUrl(jobId) {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/api/ws/labels/train/${jobId}`;
}

export function getTaskWebSocketUrl(taskId) {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/api/ws/tasks/${taskId}`;
}

export function getSystemWebSocketUrl() {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/api/ws/system`;
}

export async function fetchS2ReferenceMeta() {
  const response = await fetchWithTimeout("/api/labels/reference-meta");
  return parseJsonOrThrow(response);
}

export async function prelabelViewport({ bounds, minAreaM2 = 400, targetClasses = null, maxFeatures = 45 }) {
  const response = await fetchWithTimeout(
    "/api/labels/prelabel",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        bounds,
        min_area_m2: minAreaM2,
        target_classes: targetClasses,
        max_features: maxFeatures,
      }),
    },
    60000
  );
  return parseJsonOrThrow(response);
}

export async function magicWandLabel({ lng, lat, classId = 1, tolerance = 16, minAreaM2 = 300 }) {
  const response = await fetchWithTimeout("/api/labels/magic-wand", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      lng,
      lat,
      class_id: classId,
      tolerance,
      min_area_m2: minAreaM2,
    }),
  });
  return parseJsonOrThrow(response);
}

export async function autoClusterBox({ bounds, nClusters = 5, minAreaM2 = 400, maxFeatures = 80 }) {
  const response = await fetchWithTimeout(
    "/api/labels/auto-cluster",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        bounds,
        n_clusters: nClusters,
        min_area_m2: minAreaM2,
        max_features: maxFeatures,
      }),
    },
    60000
  );
  return parseJsonOrThrow(response);
}

export async function inspectWebLabel({ geometry, bufferM = null, selectedClassId = null }) {
  const response = await fetchWithTimeout("/api/labels/inspect", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      geometry,
      buffer_m: bufferM,
      selected_class_id: selectedClassId,
    }),
  });
  return parseJsonOrThrow(response);
}

export async function fetchTrainStats() {
  const response = await fetchWithTimeout("/api/labels/train-stats");
  return parseJsonOrThrow(response);
}

export async function preflightScenes({ aoiGeojson, startDate, endDate }) {
  const response = await fetchWithTimeout(
    "/api/predict/preflight",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        aoi_geojson: aoiGeojson,
        start_date: startDate,
        end_date: endDate,
      }),
    },
    45000
  );
  return parseJsonOrThrow(response);
}

export async function generateActiveOverlay({ bounds }) {
  const response = await fetchWithTimeout(
    "/api/labels/active-overlay",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ bounds }),
    },
    60000
  );
  return parseJsonOrThrow(response);
}

export async function rollbackModelCheckpoint() {
  const response = await fetchWithTimeout("/api/labels/model/rollback", { method: "POST" });
  return parseJsonOrThrow(response);
}

export function getResultBundleUrl(taskId) {
  return taskId ? `/api/results/${taskId}/bundle.zip` : null;
}

export async function fetchLabelTimeseries(lng, lat) {
  const response = await fetchWithTimeout("/api/labels/timeseries", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ lng, lat }),
  });
  return parseJsonOrThrow(response);
}

export async function fetchVerifyKit() {
  const response = await fetchWithTimeout("/api/labels/verify-kit");
  return parseJsonOrThrow(response);
}

export async function saveVerifyKit(geojson) {
  const response = await fetchWithTimeout("/api/labels/verify-kit/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(geojson),
  });
  return parseJsonOrThrow(response);
}

export async function fetchThesisSummary() {
  const response = await fetchWithTimeout("/api/thesis/summary");
  return parseJsonOrThrow(response);
}

export async function fetchThesisReports() {
  const response = await fetchWithTimeout("/api/thesis/reports");
  return parseJsonOrThrow(response);
}

export async function fetchThesisReportDetail(reportId) {
  const response = await fetchWithTimeout(`/api/thesis/reports/${encodeURIComponent(reportId)}`);
  return parseJsonOrThrow(response);
}

export async function fetchActiveSuggestions(topK = 25) {
  const response = await fetchWithTimeout(`/api/labels/active-suggestions?top_k=${encodeURIComponent(topK)}`);
  return parseJsonOrThrow(response);
}

export async function fetchDisagreementSuperpixels(topK = 30) {
  const response = await fetchWithTimeout(`/api/labels/disagreement-superpixels?top_k=${encodeURIComponent(topK)}`);
  return parseJsonOrThrow(response);
}

export async function fetchClassSuggestions(classId, topK = 12) {
  const response = await fetchWithTimeout(`/api/labels/suggest-class/${encodeURIComponent(classId)}?top_k=${encodeURIComponent(topK)}`);
  return parseJsonOrThrow(response);
}

export async function saveManualPolygons(featureCollection) {
  const response = await fetchWithTimeout(
    "/api/labels/polygons",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(featureCollection),
    },
    60000
  );
  return parseJsonOrThrow(response);
}

export async function startFastManualTrain(epochs = 25, encoderName = "resnet34") {
  const response = await fetchWithTimeout("/api/train/fast-manual", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ epochs, encoder_name: encoderName }),
  });
  return parseJsonOrThrow(response);
}
