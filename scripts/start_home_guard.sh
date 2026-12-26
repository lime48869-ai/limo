#!/bin/bash
# 居家监护机器人 v10.8.27：bridge 为默认入口；map/patrol 是独立调试栈。
# SLAM=cartographer|rtabmap|karto|gmapping EXPLORER=self|lite
# LOCALIZATION=amcl|cartographer NAV_MODE=visual_first|map_only
# 本脚本不修改源码、不清杀未知进程；Ctrl+C 仅退出本次启动的 roslaunch 进程组。
set -o pipefail
set +m

ROS_BASE="/opt/ros/melodic/setup.bash"
ROS_WS="$HOME/agilex_ws/devel/setup.bash"
CONDA_SH="$HOME/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV="client-py38"
PKG="limo_home_guard"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)" || exit 1
PKG_DIR="$(cd "$SCRIPT_DIR/.." && pwd)" || exit 1
LOG_DIR="$PKG_DIR/logs"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"

SLAM="${SLAM:-cartographer}"
EXPLORER="${EXPLORER:-self}"
LOCALIZATION="${LOCALIZATION:-amcl}"
NAV_MODE="${NAV_MODE:-visual_first}"
case "$SLAM" in
  rtabmap|cartographer|karto|gmapping) ;;
  *) echo "[错误] SLAM 必须为 cartographer|rtabmap|karto|gmapping"; exit 2 ;;
esac
case "$EXPLORER" in
  self|lite) ;;
  *) echo "[错误] EXPLORER 必须为 self|lite"; exit 2 ;;
esac
case "$LOCALIZATION" in
  amcl|cartographer) ;;
  *) echo "[错误] LOCALIZATION 必须为 amcl|cartographer"; exit 2 ;;
esac
case "$NAV_MODE" in
  visual_first|map_only) ;;
  *) echo "[错误] NAV_MODE 必须为 visual_first|map_only"; exit 2 ;;
esac
if [ "$EXPLORER" = lite ] && [ "$SLAM" != cartographer ]; then
  echo "[错误] explore_lite 备选 launch 仅支持 SLAM=cartographer"; exit 2
fi
case "${1:-}" in
  ""|bridge|app|1|map|build|2|patrol|3) ;;
  *) echo "用法：$0 [bridge|map|patrol]"; exit 2 ;;
esac

info() { echo "[信息] $*"; }
warn() { echo "[警告] $*"; }
err() { echo "[错误] $*"; }
BUILD_LABEL="v10.8.27 (revision unavailable)"
if [ -r "$PKG_DIR/BUILD_REVISION.txt" ]; then
  IFS= read -r BUILD_LABEL < "$PKG_DIR/BUILD_REVISION.txt"
fi
info "居家监护机器人 $BUILD_LABEL | SLAM=$SLAM | EXPLORER=$EXPLORER | LOCALIZATION=$LOCALIZATION | NAV_MODE=$NAV_MODE"
[ -f "$ROS_BASE" ] || { err "缺少 ROS 环境：$ROS_BASE"; exit 1; }
[ -f "$ROS_WS" ] || { err "缺少工作空间：$ROS_WS，请先在小车构建工作空间"; exit 1; }
source "$ROS_BASE" || exit 1
source "$ROS_WS" || exit 1
if [ -f "$CONDA_SH" ]; then
  source "$CONDA_SH" || exit 1
  conda activate "$CONDA_ENV" || { err "无法激活检测环境 $CONDA_ENV"; exit 1; }
else
  warn "未找到 conda，使用当前 Python 环境，请确认检测依赖可用"
fi
command -v setsid >/dev/null || { err "缺少 setsid，不能隔离本次启动的进程组"; exit 1; }
command -v roslaunch >/dev/null || { err "找不到 roslaunch"; exit 1; }
mkdir -p "$LOG_DIR" || exit 1

check_models() {
  local model
  for model in coco/yolov8n.pt fire/best.pt fall/yolov8n-pose.pt; do
    [ -f "$PKG_DIR/models/$model" ] || warn "缺少模型 models/$model，相应检测不可用"
  done
}
check_models

# Cartographer 的官方基础 lua 必须与小车已安装版本匹配；不覆盖定制配置。
sync_cartographer_lua() {
  local pkg dir src_dir="" lf
  for pkg in cartographer cartographer_ros; do
    dir="$(rospack find "$pkg" 2>/dev/null)" || continue
    if [ -f "$dir/configuration_files/map_builder.lua" ]; then
      src_dir="$dir/configuration_files"; break
    fi
  done
  if [ -z "$src_dir" ]; then
    err "缺少 Cartographer 官方 configuration_files，请先在小车安装匹配依赖"
    return 1
  fi
  for lf in map_builder.lua pose_graph.lua trajectory_builder.lua trajectory_builder_2d.lua trajectory_builder_3d.lua; do
    [ -f "$PKG_DIR/config/$lf" ] && continue
    [ -f "$src_dir/$lf" ] || { err "缺少官方配置 $src_dir/$lf"; return 1; }
    cp "$src_dir/$lf" "$PKG_DIR/config/$lf" || return 1
  done
}

# 只记录本脚本启动的 PID；未登记的旧进程由使用者确认后自行关闭。
LAUNCH_PID=""
TEE_PID=""
LOG_FD=""
stop_owned_launch() {
  local signal="${1:-INT}"
  # 若信号恰好发生在日志管道建立期间，先关父进程写端，避免等待 tee 时死锁。
  if [ -n "$LOG_FD" ]; then
    exec {LOG_FD}>&-
    LOG_FD=""
  fi
  if [ -n "$LAUNCH_PID" ]; then
    kill -s "$signal" -- "-$LAUNCH_PID" 2>/dev/null || true
    wait "$LAUNCH_PID" 2>/dev/null || true
    LAUNCH_PID=""
  fi
  if [ -n "$TEE_PID" ]; then
    wait "$TEE_PID" 2>/dev/null || true
    TEE_PID=""
  fi
}
on_signal() {
  trap '' INT TERM
  warn "正在退出本次启动的 roslaunch 进程组"
  stop_owned_launch "$1"
  exit "$2"
}
trap 'on_signal INT 130' INT
trap 'on_signal TERM 143' TERM
trap 'stop_owned_launch TERM' EXIT

check_bridge_ports() {
  # 仅探测端口，不向未知机器人发送控制数据，也不杀死占用者。
  python3 - <<'PY'
import socket
import sys
for port in (8888, 8889, 8890):
    with socket.socket() as sock:
        try:
            sock.bind(('0.0.0.0', port))
        except OSError as exc:
            print('[错误] 端口 %d 不可用：%s；请确认并自行关闭旧实例，不自动清杀' % (port, exc))
            sys.exit(1)
PY
}

run_launch() {
  local file="$1"; shift
  local args=() use_cartographer=false use_explore_lite=false
  # 各入口只接收自己实际声明的参数，不能把桥的四个参数盲传给历史 launch。
  case "$file" in
    00_bridge.launch)
      args=(slam_type:="$SLAM" explorer:="$EXPLORER" localization:="$LOCALIZATION" nav_mode:="$NAV_MODE")
      ;;
    01_auto_explore.launch)
      case "$SLAM" in
        cartographer) use_cartographer=true ;;
        gmapping) ;;
        *) err "01 调试入口仅支持 cartographer/gmapping；其他栈请使用 bridge"; return 2 ;;
      esac
      [ "$EXPLORER" = lite ] && use_explore_lite=true
      args=(use_cartographer:="$use_cartographer" use_explore_lite:="$use_explore_lite")
      ;;
    02_patrol_base.launch)
      [ "$LOCALIZATION" = amcl ] || { err "02 调试入口仅支持 AMCL；纯定位请使用 bridge"; return 2; }
      ;;
    *) err "不支持的启动入口 $file"; return 2 ;;
  esac
  if [ "$file" = 00_bridge.launch ] || [ "$use_cartographer" = true ]; then
    if [ "$SLAM" = cartographer ] || [ "$LOCALIZATION" = cartographer ]; then
      sync_cartographer_lua || return 1
    fi
  fi
  check_bridge_ports || return 1
  export LIMO_RUN_ID="${RUN_STAMP}_$$"
  local main_log="$LOG_DIR/${file%.launch}_${LIMO_RUN_ID}.log" rc tee_rc
  info "小车 IP：$(hostname -I 2>/dev/null)；仅 bridge 入口提供 APP 控制端口 8889"
  info "启动 roslaunch $PKG $file ${args[*]} $*；日志 $main_log"
  export PYTHONUNBUFFERED=1
  # tee 单独登记并等待；返回 roslaunch 真正的退出码，日志失败也不得报成功。
  exec {LOG_FD}> >(tee -a "$main_log") || return 1
  TEE_PID=$!
  printf '[LIMO_RUN] run_id=%s build="%s" launch=%s SLAM=%s EXPLORER=%s LOCALIZATION=%s NAV_MODE=%s\n' \
    "$LIMO_RUN_ID" "$BUILD_LABEL" "$file" "$SLAM" "$EXPLORER" "$LOCALIZATION" "$NAV_MODE" >&"$LOG_FD" || return 1
  setsid roslaunch "$PKG" "$file" "${args[@]}" "$@" >&"$LOG_FD" 2>&1 &
  LAUNCH_PID=$!
  exec {LOG_FD}>&-
  LOG_FD=""
  wait "$LAUNCH_PID"; rc=$?
  # 主进程退出后清理同组残余子进程，不触碰其他 launch。
  kill -s TERM -- "-$LAUNCH_PID" 2>/dev/null || true
  LAUNCH_PID=""
  wait "$TEE_PID"; tee_rc=$?
  TEE_PID=""
  [ "$rc" -eq 0 ] || return "$rc"
  return "$tee_rc"
}
mode_bridge() { run_launch 00_bridge.launch; }
mode_map() { run_launch 01_auto_explore.launch; }
mode_patrol() { run_launch 02_patrol_base.launch; }

# 指定命令执行结束即退出；不再掉回菜单自动启动第二个实例。
case "${1:-}" in
  bridge|app|1) mode_bridge; exit $? ;;
  map|build|2) mode_map; exit $? ;;
  patrol|3) mode_patrol; exit $? ;;
esac
info "请选择：1) APP 待命桥（默认） 2) 独立建图 3) 独立导航 q) 退出"
read -r -t 5 -p "输入序号 [1]：" choice || true
case "${choice:-1}" in
  1|bridge) mode_bridge; exit $? ;;
  2|map) mode_map; exit $? ;;
  3|patrol) mode_patrol; exit $? ;;
  q|Q) exit 0 ;;
  *) err "无效选择"; exit 2 ;;
esac
