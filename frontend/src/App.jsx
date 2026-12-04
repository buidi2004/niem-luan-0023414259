import { useState } from "react";
import Map from "react-map-gl/maplibre";

const TRAM_CHIM_CENTER = {
  longitude: 105.55,
  latitude: 10.71,
  zoom: 12,
};

export default function App() {
  const [startDate, setStartDate] = useState("2025-01-01");
  const [endDate, setEndDate] = useState("2025-03-31");
  const [status, setStatus] = useState("Sẵn sàng phân tích");

  return (
    <div style={{ width: "100vw", height: "100vh", position: "relative" }}>
      <Map
        initialViewState={TRAM_CHIM_CENTER}
        mapStyle="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"
        style={{ width: "100%", height: "100%" }}
      />
      <div
        style={{
          position: "absolute",
          top: 16,
          left: 16,
          background: "rgba(255, 255, 255, 0.95)",
          padding: 16,
          borderRadius: 8,
          boxShadow: "0 2px 10px rgba(0,0,0,0.15)",
          maxWidth: 320,
          fontFamily: "system-ui, sans-serif",
        }}
      >
        <h3 style={{ margin: "0 0 8px" }}>NLCNPM23CS-28 — VQG Tràm Chim</h3>
        <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <label>
            Từ ngày:
            <input
              type="date"
              value={startDate}
              onChange={(e) => setStartDate(e.target.value)}
              style={{ width: "100%" }}
            />
          </label>
          <label>
            Đến ngày:
            <input
              type="date"
              value={endDate}
              onChange={(e) => setEndDate(e.target.value)}
              style={{ width: "100%" }}
            />
          </label>
          <button
            type="button"
            onClick={() => setStatus("Đã sẵn sàng kết nối POST /api/predict")}
            style={{
              padding: "8px 12px",
              background: "#1b5e20",
              color: "#fff",
              border: "none",
              borderRadius: 4,
              cursor: "pointer",
            }}
          >
            Phân tích
          </button>
          <small>{status}</small>
        </div>
      </div>
    </div>
  );
}
