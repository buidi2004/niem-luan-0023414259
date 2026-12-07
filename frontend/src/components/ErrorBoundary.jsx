import React from "react";

export default class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, message: "" };
  }

  static getDerivedStateFromError(error) {
    return {
      hasError: true,
      message: error?.message || "Lỗi hiển thị giao diện",
    };
  }

  componentDidCatch(error, info) {
    console.error("WebGIS ErrorBoundary caught:", error, info);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div
          style={{
            width: "100%",
            height: "100%",
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "center",
            background: "#f1f5f9",
            color: "#1e293b",
            fontFamily: "system-ui, sans-serif",
            padding: 24,
            textAlign: "center",
            boxSizing: "border-box",
          }}
        >
          <div style={{ fontWeight: 700, fontSize: 16, marginBottom: 8 }}>
            {this.props.title || "Không thể khởi tạo lớp bản đồ WebGL"}
          </div>
          <div style={{ fontSize: 13, color: "#475569", marginBottom: 14, maxWidth: 420 }}>
            {this.state.message}
          </div>
          <button
            type="button"
            onClick={() => {
              this.setState({ hasError: false, message: "" });
              this.props.onReset?.();
            }}
            style={{
              padding: "8px 14px",
              borderRadius: 6,
              border: "none",
              background: "#1b5e20",
              color: "#fff",
              cursor: "pointer",
              fontWeight: 600,
            }}
          >
            Thử tải lại
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
