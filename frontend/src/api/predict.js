async function parseJsonOrThrow(response) {
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || `HTTP ${response.status}`);
  }
  return response.json();
}

export async function submitPrediction({ aoiGeojson, startDate, endDate, modelMode = "auto" }) {
  const response = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      aoi_geojson: aoiGeojson,
      start_date: startDate,
      end_date: endDate,
      model_mode: modelMode,
    }),
  });
  return parseJsonOrThrow(response);
}

export async function cancelTask(taskId) {
  const response = await fetch(`/api/tasks/${taskId}/cancel`, { method: "POST" });
  return parseJsonOrThrow(response);
}

export async function fetchTaskStatus(taskId) {
  const response = await fetch(`/api/tasks/${taskId}`);
  return parseJsonOrThrow(response);
}

export async function fetchTaskHistory(limit = 30) {
  const response = await fetch(`/api/tasks?limit=${limit}`);
  return parseJsonOrThrow(response);
}

export async function deleteTask(taskId) {
  const response = await fetch(`/api/tasks/${taskId}`, { method: "DELETE" });
  return parseJsonOrThrow(response);
}

export async function compareTasks(baseTaskId, targetTaskId) {
  const params = new URLSearchParams({
    base_task_id: baseTaskId,
    target_task_id: targetTaskId,
  });
  const response = await fetch(`/api/compare?${params.toString()}`);
  return parseJsonOrThrow(response);
}

export async function fetchSystemStatus() {
  const response = await fetch("/api/system/status");
  return parseJsonOrThrow(response);
}

export async function fetchWebLabels() {
  const response = await fetch("/api/labels/web");
  return parseJsonOrThrow(response);
}

export async function clearWebLabels() {
  const response = await fetch("/api/labels/web", { method: "DELETE" });
  return parseJsonOrThrow(response);
}

export async function rasterizeWebLabels(featureCollection) {
  const response = await fetch("/api/labels/rasterize", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(featureCollection),
  });
  return parseJsonOrThrow(response);
}

export async function sanitizeWebLabels(featureCollection) {
  const response = await fetch("/api/labels/sanitize", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(featureCollection),
  });
  return parseJsonOrThrow(response);
}

export async function startRetrainUnet(epochs = 15, encoderName = "resnet34") {
  const response = await fetch("/api/labels/train", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ epochs, encoder_name: encoderName }),
  });
  return parseJsonOrThrow(response);
}

export async function fetchRetrainStatus(jobId) {
  const response = await fetch(`/api/labels/train/${jobId}`);
  return parseJsonOrThrow(response);
}

export async function fetchActiveRetrainJob() {
  const response = await fetch("/api/labels/train/active");
  return parseJsonOrThrow(response);
}

export async function cancelRetrainUnet(jobId) {
  const response = await fetch(`/api/labels/train/${jobId}/cancel`, { method: "POST" });
  return parseJsonOrThrow(response);
}

export function getTrainWebSocketUrl(jobId) {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/api/ws/labels/train/${jobId}`;
}

export async function fetchS2ReferenceMeta() {
  const response = await fetch("/api/labels/reference-meta");
  return parseJsonOrThrow(response);
}

export async function prelabelViewport({ bounds, minAreaM2 = 400, targetClasses = null, maxFeatures = 45 }) {
  const response = await fetch("/api/labels/prelabel", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      bounds,
      min_area_m2: minAreaM2,
      target_classes: targetClasses,
      max_features: maxFeatures,
    }),
  });
  return parseJsonOrThrow(response);
}

export async function magicWandLabel({ lng, lat, classId = 1, tolerance = 16, minAreaM2 = 300 }) {
  const response = await fetch("/api/labels/magic-wand", {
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
  const response = await fetch("/api/labels/auto-cluster", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      bounds,
      n_clusters: nClusters,
      min_area_m2: minAreaM2,
      max_features: maxFeatures,
    }),
  });
  return parseJsonOrThrow(response);
}

export async function inspectWebLabel({ geometry, bufferM = null, selectedClassId = null }) {
  const response = await fetch("/api/labels/inspect", {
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
  const response = await fetch("/api/labels/train-stats");
  return parseJsonOrThrow(response);
}

export async function preflightScenes({ aoiGeojson, startDate, endDate }) {
  const response = await fetch("/api/predict/preflight", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      aoi_geojson: aoiGeojson,
      start_date: startDate,
      end_date: endDate,
    }),
  });
  return parseJsonOrThrow(response);
}

export async function generateActiveOverlay({ bounds }) {
  const response = await fetch("/api/labels/active-overlay", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ bounds }),
  });
  return parseJsonOrThrow(response);
}

export async function rollbackModelCheckpoint() {
  const response = await fetch("/api/labels/model/rollback", { method: "POST" });
  return parseJsonOrThrow(response);
}

export function getResultBundleUrl(taskId) {
  return taskId ? `/api/results/${taskId}/bundle.zip` : null;
}
