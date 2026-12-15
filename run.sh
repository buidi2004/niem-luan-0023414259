#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

WEBGIS_URL="${WEBGIS_URL:-http://localhost:5173}"
API_URL="${API_URL:-http://localhost:8001}"

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

info()  { echo -e "${CYAN}[INFO]${NC} $*"; }
ok()    { echo -e "${GREEN}[OK]${NC} $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
err()   { echo -e "${RED}[ERR]${NC} $*" >&2; }

ensure_prereqs() {
  if ! command -v docker >/dev/null 2>&1; then
    err "Chưa cài đặt Docker. Vui lòng cài Docker Engine & Docker Compose trước."
    exit 1
  fi
  if ! docker compose version >/dev/null 2>&1; then
    err "Cần 'docker compose' plugin (Docker Compose v2)."
    exit 1
  fi
  if [ ! -f .env ]; then
    if [ -f .env.example ]; then
      cp .env.example .env
      warn "Chưa thấy file .env — đã tự sao chép từ .env.example. Hãy điền GEE nếu cần chạy phân tích GEE."
    else
      err "Không tìm thấy .env hoặc .env.example."
      exit 1
    fi
  fi
  mkdir -p data/raw data/processed data/models data/outputs data/train/images data/train/masks secrets
  if [ ! -f secrets/gee-key.json ]; then
    warn "Chưa có secrets/gee-key.json (GEE sẽ ở chế độ chưa cấu hình cho tới khi bổ sung key)."
  fi
}

wait_for_api() {
  local tries="${1:-30}"
  info "Đang chờ hệ thống sẵn sàng tại ${WEBGIS_URL}..."
  for ((i = 1; i <= tries; i++)); do
    if curl -sf "${API_URL}/api/system/status" >/dev/null 2>&1 && curl -sf "${WEBGIS_URL}" >/dev/null 2>&1; then
      ok "Hệ thống WebGIS & API đã sẵn sàng!"
      return 0
    fi
    sleep 1
  done
  warn "API hoặc WebGIS chưa phản hồi sau ${tries}s — kiểm tra bằng: ./run.sh logs"
  return 1
}

cmd_up() {
  ensure_prereqs
  if command -v nvidia-smi >/dev/null 2>&1; then
    local gpu_line
    gpu_line="$(nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader 2>/dev/null | head -n 1 || true)"
    [ -n "$gpu_line" ] && info "GPU phát hiện: ${gpu_line}"
  else
    warn "Không thấy nvidia-smi trên host — Worker sẽ chạy CPU nếu thiếu NVIDIA Container Toolkit."
  fi
  if [ "${1:-}" = "--build" ]; then
    info "Build & khởi động 5 container (PostGIS, Redis, FastAPI, Celery AI Worker, Frontend)..."
    docker compose up -d --build --remove-orphans
  else
    info "Khởi động nhanh 5 container (PostGIS, Redis, FastAPI, Celery AI Worker, Frontend)..."
    docker compose up -d --remove-orphans
  fi
  wait_for_api 35 || true
  echo ""
  echo -e "${BOLD}Truy cập ngay:${NC}"
  echo -e "  • WebGIS & Mini QGIS : ${GREEN}${WEBGIS_URL}${NC}"
  echo -e "  • FastAPI Swagger    : ${CYAN}${API_URL}/docs${NC}"
  echo -e "  • Hướng dẫn nhanh    : ${ROOT_DIR}/HUONG_DAN_HUAN_LUYEN.md"
}

cmd_down() {
  info "Đang dừng toàn bộ container..."
  docker compose down
  ok "Đã dừng hệ thống an toàn (dữ liệu trong ./data và PostgreSQL volume vẫn giữ nguyên)."
}

cmd_restart() {
  local svc="${1:-}"
  if [ -n "$svc" ]; then
    if [ "${2:-}" = "--build" ]; then
      info "Build & khởi động lại service: ${svc}..."
      docker compose up -d --build "$svc"
    else
      info "Khởi động lại nhanh service: ${svc} (thêm --build nếu đổi Dockerfile/requirements)..."
      docker compose restart "$svc"
    fi
  else
    info "Khởi động lại toàn bộ stack..."
    docker compose restart
  fi
  wait_for_api 25 || true
}

cmd_logs() {
  local svc="${1:-}"
  if [ -n "$svc" ]; then
    docker compose logs -f --tail=80 "$svc"
  else
    docker compose logs -f --tail=60
  fi
}

cmd_status() {
  ensure_prereqs
  echo -e "${BOLD}=== Trạng thái Container ===${NC}"
  docker compose ps
  echo ""
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo -e "${BOLD}=== GPU / VRAM ===${NC}"
    nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu --format=csv,noheader || true
    echo ""
  fi
  echo -e "${BOLD}=== API & Model Health ===${NC}"
  local sys_json
  if sys_json="$(curl -sf "${API_URL}/api/system/status" 2>/dev/null)"; then
    printf '%s' "$sys_json" | python3 -c '
import json, sys
d = json.load(sys.stdin)
gee_s = "Sẵn sàng" if d.get("gee_configured") else "Chưa có"
wrk_s = "Online" if d.get("worker_online") else "Offline"
print("  GEE Key        :", gee_s)
print("  Worker Celery  :", wrk_s)
print("  Model chạy     :", d.get("active_model"), "(Weights ready:", d.get("weights_ready"), ")")
mm = d.get("model_metrics") or {}
if mm:
    miou_p = round(float(mm.get("best_val_miou") or 0) * 100, 1)
    f1_p = round(float(mm.get("best_val_f1") or 0) * 100, 1)
    patches_s = mm.get("patches", "?")
    print(f"  Best Val mIoU  : {miou_p}% | F1: {f1_p}% | Patches: {patches_s}")
if d.get("can_rollback"):
    bm = d.get("backup_metrics") or {}
    old_pct = round(float(bm.get("best_val_miou") or 0) * 100, 1) if bm else "?"
    print("  Backup (.bak)  : Có thể hoàn nguyên (mIoU cũ:", str(old_pct) + "%)")
'
  else
    warn "Backend chưa chạy tại ${API_URL}. Chạy: ./run.sh up"
  fi
}

cmd_download() {
  ensure_prereqs
  info "Tải ảnh tham chiếu Sentinel-2 2025 & lớp phủ nền cho Mini QGIS..."
  docker compose exec celery_worker python3 -m training.prepare_data download
  ok "Hoàn tất chuẩn bị ảnh nền Sentinel-2."
}

cmd_train() {
  ensure_prereqs
  local encoder="resnet34"
  local epochs="15"
  while [ $# -gt 0 ]; do
    case "$1" in
      --encoder) encoder="${2:-resnet34}"; shift 2 ;;
      --epochs)  epochs="${2:-15}"; shift 2 ;;
      *) err "Tham số không hợp lệ: $1 (dùng --encoder resnet34|efficientnet-b0 --epochs 15)"; exit 1 ;;
    esac
  done
  info "Kiểm tra cân bằng pixel mẫu trước khi train (${encoder}, ${epochs} epochs)..."
  docker compose exec -T celery_worker python3 - <<PY
import os, json, shutil, torch
from pathlib import Path
from training.dataset import collect_paired_tiffs
from training.train_unet import train_unet
from worker.geo_utils import compute_train_dataset_stats
from worker.tasks import _chown_host_safe

data_dir = Path(os.getenv("DATA_DIR", "/app/data"))
stats = compute_train_dataset_stats(
    str(data_dir / "train" / "images"),
    str(data_dir / "train" / "masks"),
    out_cache_path=str(data_dir / "processed" / "train_stats_cache.json"),
)
_chown_host_safe(data_dir / "processed" / "train_stats_cache.json")
print(f"Patches: {stats['patches']} (web: {stats['web_patches']}) | Imbalanced: {stats['imbalanced']}")
for w in stats.get("warnings", []):
    print("WARN:", w)

imgs, msks = collect_paired_tiffs(str(data_dir / "train" / "images"), str(data_dir / "train" / "masks"))
if not imgs:
    raise SystemExit("Chưa có cặp dữ liệu train nào trong data/train/. Hãy vẽ mẫu trên WebGIS & bấm Lưu & Ép Mask AI trước!")

weights_path = os.getenv("MODEL_WEIGHTS_PATH") or "/app/data/models/unet_resnet34.pt"
onnx_path = str(Path(weights_path).with_suffix(".onnx"))
metrics_path = str(Path(weights_path).with_suffix(".metrics.json"))
has_match = False
if os.path.isfile(weights_path):
    for f in (Path(weights_path), Path(onnx_path), Path(metrics_path)):
        if f.is_file():
            bak = f.with_name(f.name + ".bak")
            shutil.copy2(f, bak)
            _chown_host_safe(bak)
    try:
        ck = torch.load(weights_path, map_location="cpu", weights_only=True)
        has_match = (ck.get("encoder_name", "resnet34") if isinstance(ck, dict) else "resnet34") == "${encoder}"
    except Exception:
        has_match = False

summary = train_unet(
    image_paths=imgs,
    mask_paths=msks,
    out_weights=weights_path,
    encoder_name="${encoder}",
    epochs=int(${epochs}),
    batch_size=4,
    accum_steps=2,
    amp_mode="auto",
    lr=4e-4 if has_match else 1.5e-3,
    export_onnx_path=onnx_path,
    init_weights_path=weights_path if has_match else None,
)
for p in (Path(weights_path), Path(onnx_path), Path(metrics_path)):
    if p.is_file():
        _chown_host_safe(p)
print(json.dumps({
    "best_val_miou": summary.get("best_val_miou"),
    "best_epoch": summary.get("best_epoch"),
    "per_class_iou": summary.get("per_class_iou"),
    "onnx_path": summary.get("onnx_path"),
}, ensure_ascii=False, indent=2))
PY
  ok "Huấn luyện xong & đã xuất ONNX! Worker sẽ tự nạp trọng số mới ở lần chạy kế tiếp."
}

cmd_rollback() {
  info "Khôi phục model U-Net + ONNX từ bản sao lưu (.bak)..."
  if curl -sf -X POST "${API_URL}/api/labels/model/rollback"; then
    echo ""
    ok "Đã hoàn nguyên model thành công qua API."
  else
    warn "API chưa bật — thử hoàn nguyên trực tiếp trên ./data/models/..."
    local wp="${MODEL_WEIGHTS_PATH:-data/models/unet_resnet34.pt}"
    if [ ! -f "${wp}.bak" ]; then
      err "Không tìm thấy bản sao lưu ${wp}.bak"
      exit 1
    fi
    cp -p "${wp}.bak" "${wp}"
    [ -f "${wp%.pt}.onnx.bak" ] && cp -p "${wp%.pt}.onnx.bak" "${wp%.pt}.onnx"
    [ -f "${wp%.pt}.metrics.json.bak" ] && cp -p "${wp%.pt}.metrics.json.bak" "${wp%.pt}.metrics.json"
    ok "Đã khôi phục file .bak thành công."
  fi
}

cmd_test() {
  ensure_prereqs
  info "1/3 Running Backend unit tests..."
  docker compose exec -T fastapi_app python -m unittest discover -s tests -v
  info "2/3 Running AI Worker unit tests..."
  docker compose exec -T celery_worker python -m unittest discover -s tests -v
  if [ -d frontend/node_modules ]; then
    info "3/3 Running Frontend Vite build check..."
    npm --prefix frontend run build
  else
    info "3/3 Skipping local npm build (frontend/node_modules not on host; checked during Docker build)."
  fi
  ok "Toàn bộ kiểm thử đều ĐẠT!"
}

cmd_open() {
  info "Mở WebGIS tại ${WEBGIS_URL}..."
  if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "${WEBGIS_URL}" >/dev/null 2>&1 &
  else
    echo "Hãy mở trình duyệt tại: ${WEBGIS_URL}"
  fi
}

show_help() {
  printf '%b\n' "${BOLD}NLCNPM23CS-28 — Trợ lý CLI & Khởi chạy nhanh VQG Tràm Chim (./run.sh)${NC}"
  cat <<EOF

Cách dùng:
  ./run.sh                  Mở menu tương tác dễ dùng (cho người mới)
  ./run.sh up               Khởi động toàn bộ WebGIS + AI Worker (Docker + GPU)
  ./run.sh down             Dừng toàn bộ hệ thống
  ./run.sh restart [svc]    Build/khởi động lại tất cả hoặc 1 service (fastapi_app|celery_worker|frontend)
  ./run.sh status           Kiểm tra Docker, GPU VRAM, GEE, Worker & độ chính xác Model
  ./run.sh download         Tải ảnh tham chiếu Sentinel-2 2025 cho Mini QGIS
  ./run.sh train [--encoder resnet34|efficientnet-b0] [--epochs 15]
                            Sao lưu .bak + huấn luyện U-Net trên GPU + xuất ONNX
  ./run.sh rollback         Hoàn nguyên trọng số U-Net về bản .bak trước đó
  ./run.sh test             Chạy toàn bộ unit test Backend, AI Worker & build Frontend
  ./run.sh logs [svc]       Xem log trực tiếp
  ./run.sh open             Mở trình duyệt vào WebGIS (${WEBGIS_URL})
EOF
}

interactive_menu() {
  while true; do
    echo ""
    echo -e "${BOLD}${GREEN}=== TRỢ LÝ VẬN HÀNH VQG TRÀM CHIM (NLCNPM23CS-28) ===${NC}"
    echo "  1) Khởi động toàn bộ hệ thống (Build + Up) & in link WebGIS"
    echo "  2) Kiểm tra trạng thái GPU / Worker / Model hiện tại (Status)"
    echo "  3) Mở WebGIS trên trình duyệt (${WEBGIS_URL})"
    echo "  4) Tải / làm mới ảnh nền Sentinel-2 2025 cho Mini QGIS"
    echo "  5) Huấn luyện U-Net khuyến nghị cho người mới (ResNet34 • 15 epochs)"
    echo "  6) Huấn luyện kỹ hơn (ResNet34 • 30 epochs) hoặc đổi Backbone"
    echo "  7) Hoàn nguyên model cũ (.bak) nếu kết quả chưa ưng ý"
    echo "  8) Chạy toàn bộ kiểm thử hệ thống (Backend + AI Worker + Frontend)"
    echo "  9) Xem log trực tiếp (Ctrl+C để thoát log)"
    echo " 10) Dừng toàn bộ hệ thống (Down)"
    echo "  0) Thoát"
    read -rp "Chọn thao tác [0-10]: " choice
    case "${choice:-}" in
      1) cmd_up ;;
      2) cmd_status ;;
      3) cmd_open ;;
      4) cmd_download ;;
      5) cmd_train --encoder resnet34 --epochs 15 ;;
      6)
         read -rp "Backbone [resnet34 / efficientnet-b0] (mặc định resnet34): " enc
         read -rp "Số epochs [10 / 15 / 30] (mặc định 30): " ep
         cmd_train --encoder "${enc:-resnet34}" --epochs "${ep:-30}"
         ;;
      7) cmd_rollback ;;
      8) cmd_test ;;
      9) cmd_logs ;;
      10) cmd_down ;;
      0) exit 0 ;;
      *) warn "Vui lòng chọn số từ 0 đến 10." ;;
    esac
  done
}

cmd="${1:-}"
if [ -z "$cmd" ]; then
  if [ -t 0 ]; then
    interactive_menu
  else
    show_help
  fi
  exit 0
fi
shift || true

case "$cmd" in
  up|start)    cmd_up "$@" ;;
  down|stop)   cmd_down "$@" ;;
  restart)     cmd_restart "$@" ;;
  status|health|doctor) cmd_status "$@" ;;
  download)    cmd_download "$@" ;;
  train)       cmd_train "$@" ;;
  rollback)    cmd_rollback "$@" ;;
  test|check)  cmd_test "$@" ;;
  logs)        cmd_logs "$@" ;;
  open)        cmd_open "$@" ;;
  help|-h|--help) show_help ;;
  *) err "Lệnh không rõ: $cmd"; show_help; exit 1 ;;
esac
