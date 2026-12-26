#!/bin/bash
# ============================================================
# 模型一键下载/就位脚本（在小车上运行）
#   cd ~/agilex_ws/src/limo_home_guard
#   bash scripts/download_models.sh
# 作用：下载官方 yolov8n.pt(家居) 与 yolov8n-pose.pt(摔倒姿态)；
#       火灾模型为自训练权重，脚本会提示你手动复制到 models/fire/best.pt。
# ============================================================
set -e

# CRLF 自愈
if grep -q $'\r' "$0" 2>/dev/null; then sed -i 's/\r$//' "$0" && exec bash "$0" "$@"; fi

PKG_DIR="$(cd "$(dirname "$0")/.." && pwd)"
COCO_DIR="$PKG_DIR/models/coco"
FALL_DIR="$PKG_DIR/models/fall"
FIRE_DIR="$PKG_DIR/models/fire"
mkdir -p "$COCO_DIR" "$FALL_DIR" "$FIRE_DIR"

BASE_URL="https://github.com/ultralytics/assets/releases/download/v8.3.0"

download() {
  local url="$1"; local out="$2"
  if [ -f "$out" ]; then echo "[已存在] $out"; return 0; fi
  echo "[下载] $url"
  if command -v wget >/dev/null 2>&1; then
    wget -L -O "$out" "$url"
  elif command -v curl >/dev/null 2>&1; then
    curl -L -o "$out" "$url"
  else
    echo "[错误] 需要 wget 或 curl"; return 1
  fi
}

echo "============================================================"
echo " 1/3 家居检测模型 yolov8n.pt"
echo "============================================================"
download "$BASE_URL/yolov8n.pt" "$COCO_DIR/yolov8n.pt" || echo "[警告] 下载失败，可手动下载后放入 $COCO_DIR"

echo "============================================================"
echo " 2/3 摔倒姿态模型 yolov8n-pose.pt"
echo "============================================================"
download "$BASE_URL/yolov8n-pose.pt" "$FALL_DIR/yolov8n-pose.pt" || echo "[警告] 下载失败，可手动下载后放入 $FALL_DIR"

echo "============================================================"
echo " 3/3 火灾模型（自训练，需手动放置）"
echo "============================================================"
if [ -f "$FIRE_DIR/best.pt" ]; then
  echo "[已存在] $FIRE_DIR/best.pt"
else
  echo "[提示] 未找到火灾模型。请把你训练好的火焰/烟雾权重复制为："
  echo "       $FIRE_DIR/best.pt"
  echo "       例如： cp /home/agilex/agilex/models/best.pt $FIRE_DIR/best.pt"
fi

echo ""
echo "当前模型目录："
ls -lh "$COCO_DIR" "$FALL_DIR" "$FIRE_DIR" 2>/dev/null | sed 's/^/  /'
echo "完成。缺失的模型在运行时会被自动跳过，不影响其它功能。"
