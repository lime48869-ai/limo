#!/bin/bash
# ============================================================
# 安装“居家监护机器人”桌面图标（在小车上运行一次即可）
#   bash scripts/install_desktop.sh
# 安装后：双击桌面图标 -> 自动开终端 -> 进入 APP 待命桥并显示小车 IP，
#         关闭该终端窗口即停止全部服务。
# ============================================================
if grep -q $'\r' "$0" 2>/dev/null; then sed -i 's/\r$//' "$0" && exec bash "$0" "$@"; fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PKG_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
START_SH="$SCRIPT_DIR/start_home_guard.sh"
chmod +x "$START_SH" "$SCRIPT_DIR"/*.sh 2>/dev/null

NAME_ZH="居家监护机器人"
DESKTOP_FILE_NAME="limo-home-guard.desktop"

# 先确保 gnome-terminal 存在（Ubuntu 默认带；若没有则回退 xterm）
TERM_CMD="gnome-terminal"
if ! command -v gnome-terminal >/dev/null 2>&1; then
  if command -v xterm >/dev/null 2>&1; then
    TERM_CMD="xterm -e"
  else
    TERM_CMD="x-terminal-emulator -e"
  fi
fi

mkdir -p "$HOME/Desktop" "$HOME/.local/share/applications"

write_desktop() {
  local target="$1"
  # 关键：用 bash 显式解释启动脚本，即使从 Windows 覆盖后脚本丢失可执行权限(+x)也能正常启动
  local inner="bash '${START_SH}' bridge; echo ''; echo '服务已退出，按回车关闭窗口'; read _"
  local term_exec
  if echo "$TERM_CMD" | grep -q "xterm"; then
    term_exec="${TERM_CMD} bash -lc \"${inner}\""    # xterm -e bash -lc "..."
  else
    term_exec="${TERM_CMD} -- bash -lc \"${inner}\"" # gnome-terminal -- bash -lc "..."
  fi
  cat > "$target" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=${NAME_ZH}
Name[zh_CN]=${NAME_ZH}
Comment=一键启动居家健康监护机器人（手机 APP 待命桥）
Exec=${term_exec}
Icon=utilities-terminal
Terminal=false
Categories=Utility;Robotics;
StartupNotify=true
EOF
  chmod +x "$target"
  # GNOME/Ubuntu 需要把桌面图标标记为“可信(Allow Launching)”
  command -v gio >/dev/null 2>&1 && gio set "$target" metadata::trusted true 2>/dev/null
  echo "已生成: $target"
}

write_desktop "$HOME/Desktop/$DESKTOP_FILE_NAME"
write_desktop "$HOME/.local/share/applications/$DESKTOP_FILE_NAME"

echo ""
echo "============================================================"
echo " 安装完成！桌面上已出现“${NAME_ZH}”图标。"
echo " 双击图标即可启动；手机连同一 WiFi，在 APP 里填写小车 IP（启动时会显示）。"
echo " 若桌面图标双击无反应：右键图标 -> Allow Launching / 允许运行，再双击。"
echo "============================================================"
