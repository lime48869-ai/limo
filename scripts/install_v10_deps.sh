#!/bin/bash
# ============================================================
# v10.0 依赖一键安装脚本（limo_home_guard / Jetson Nano）
# 用法：
#   bash scripts/install_v10_deps.sh
#
# 作用：
#   - 校验 Ubuntu 18.04 + ROS Melodic 环境
#   - apt 安装 Cartographer / slam_karto / TEB 局部规划器 / gmapping(应急回滚)
#   - 检查 robot_pose_ekf 是否已装（已装则跳过）
#   - 联网检查（ping packages.ros.org 或 apt update）
#   - arm64(aarch64) 架构检查（Jetson Nano 是 aarch64）
#   - 安装后用 rospack find 验证关键包
#
# 同 start_home_guard.sh 一样自带 CRLF 自愈：从 Windows 拷过来也能跑。
# ============================================================

# ---- CRLF 自愈：若被 Windows 改成 \r\n 换行，自动转回 LF 后重启自身 ----
if grep -q $'\r' "$0" 2>/dev/null; then
  echo "[install_v10] 检测到 Windows 换行符(CRLF)，自动转换为 LF ..."
  sed -i 's/\r$//' "$0" && exec bash "$0" "$@"
fi

# ---- 彩色输出 ----
G="\033[32m"; Y="\033[33m"; R="\033[31m"; B="\033[36m"; N="\033[0m"
ok()   { echo -e "${G}[正常]${N} $1"; }
info() { echo -e "${B}[信息]${N} $1"; }
warn() { echo -e "${Y}[警告]${N} $1"; }
err()  { echo -e "${R}[错误]${N} $1"; }

echo -e "${G}=================================================="
echo "  limo_home_guard v10.4 依赖安装（RTAB-Map + Cartographer）"
echo -e "==================================================${N}"

# ---------- 1. 环境检查 ----------
info "[1/6] 检查操作系统与 ROS 版本 ..."
. /etc/os-release 2>/dev/null
if [ "$UBUNTU_CODENAME" != "bionic" ] && [ "$VERSION_CODENAME" != "bionic" ]; then
  warn "当前系统疑似不是 Ubuntu 18.04(bionic)，而是: ${UBUNTU_CODENAME:-未知}"
  warn "本脚本按 ROS Melodic(bionic) 写就，其它版本请对照包名手动安装。"
else
  ok "Ubuntu 18.04 (bionic) 符合预期"
fi

if [ ! -f /opt/ros/melodic/setup.bash ]; then
  err "未找到 /opt/ros/melodic/setup.bash：ROS Melodic 未安装或未 source。"
  err "请先完成 ROS Melodic 安装（参考 PHASE0_SETUP.md），再运行本脚本。"
  exit 1
fi
# shellcheck disable=SC1091
. /opt/ros/melodic/setup.bash
ok "ROS Melodic 已加载: $ROS_DISTRO"

# ---------- 2. 架构检查 ----------
info "[2/6] 检查 CPU 架构 ..."
ARCH="$(uname -m)"
if [ "$ARCH" = "aarch64" ]; then
  ok "架构 aarch64（Jetson Nano / Xavier 等 ARM 平台），apt 源使用 ROS arm64 二进制"
elif [ "$ARCH" = "x86_64" ]; then
  info "架构 x86_64（x86 主机/虚拟机），apt 源使用 ROS amd64 二进制"
else
  warn "未知架构: $ARCH，若 apt 装不上请确认 ROS 源架构配置"
fi

# ---------- 3. 联网检查 ----------
info "[3/6] 检查网络与 ROS 软件源 ..."
NET_OK=0
if ping -c 1 -W 3 packages.ros.org >/dev/null 2>&1; then
  ok "可连通 packages.ros.org"
  NET_OK=1
else
  warn "ping packages.ros.org 失败，尝试 apt update 兜底 ..."
  if apt-get update >/dev/null 2>&1; then
    ok "apt-get update 成功，软件源可达"
    NET_OK=1
  else
    err "网络/软件源不可达：apt-get update 失败。"
    err "请检查：① 小车是否联网 ② /etc/apt/sources.list.d/ros-latest.list 是否配置 ROS 源"
    err "临时可用国内镜像（如清华 TUNA）替换 ROS 源后重试。"
    exit 1
  fi
fi

# ---------- 4. 安装依赖（已装则 apt 自动跳过） ----------
info "[4/6] 安装 v10.4 依赖（RTAB-Map / Cartographer / TEB）..."
PKGS=(
  # v10.4：RTAB-Map 真语义 SLAM（默认后端）
  ros-melodic-rtabmap-ros
  # Cartographer（备选后端）
  ros-melodic-cartographer
  ros-melodic-cartographer-ros
  ros-melodic-cartographer-rviz
  ros-melodic-slam-karto
  ros-melodic-teb-local-planner
  # v10.4.1：卡住脱困恢复（原地旋转；短后退由 frontier 自研，无需插件）
  ros-melodic-rotate-recovery
  # gmapping 应急回滚栈（SLAM=gmapping）所需
  ros-melodic-gmapping
)
# robot-pose-ekf：已装则跳过，避免重复
if rospack find robot_pose_ekf >/dev/null 2>&1; then
  ok "robot_pose_ekf 已安装，跳过"
else
  info "robot_pose_ekf 未安装，加入安装列表"
  PKGS+=(ros-melodic-robot-pose-ekf)
fi

info "apt 安装包: ${PKGS[*]}"
if ! sudo apt-get install -y "${PKGS[@]}"; then
  err "apt 安装失败。常见原因："
  err "  - 网络问题：检查 WiFi/网线，换国内 ROS 镜像源"
  err "  - 源未配置：缺少 /etc/apt/sources.list.d/ros-latest.list 或公钥未导入"
  err "  - 架构不匹配：arm64 上误用了 amd64 源"
  exit 1
fi
ok "apt 安装完成"

# ---------- 4.5 可执行位兜底（Windows 压缩/scp 后 .py/.sh 可能丢 +x） ----------
PKG_DIR="$(cd "$(dirname "$0")/.." && pwd)"
if chmod +x "$PKG_DIR/scripts/"*.sh "$PKG_DIR/src/"*.py 2>/dev/null; then
  ok "已确保 scripts/*.sh 与 src/*.py 具备可执行权限"
else
  warn "自动 chmod 未成功，若 roslaunch 报 Permission denied，请手动执行："
  warn "  chmod +x $PKG_DIR/scripts/*.sh $PKG_DIR/src/*.py"
fi

# ---------- 4.6 同步 Cartographer 官方基础 lua（必须与 apt 版本严格匹配） ----------
# 定制 cartographer_2d.lua 会 include map_builder / trajectory_builder / pose_graph 等官方文件；
# 缺文件或用错版本，cartographer_node 会启动即退出（required=true 拖垮整栈，子进程 code=0 秒退）。
# Melodic apt 镜像中这 5 个文件可能在核心包 cartographer 或封装包 cartographer_ros 的
# configuration_files 下，故按候选包 + find /opt/ros 全盘兜底定位，再拷入本包 config。
CART_LUA_CNT=0
CART_SRC_DIR=""
for cand in \
    "$(rospack find cartographer 2>/dev/null)/configuration_files" \
    "$(rospack find cartographer_ros 2>/dev/null)/configuration_files"; do
  if [ -n "$cand" ] && [ -f "$cand/map_builder.lua" ]; then CART_SRC_DIR="$cand"; break; fi
done
if [ -z "$CART_SRC_DIR" ]; then
  _mb="$(find /opt/ros -type f -name map_builder.lua 2>/dev/null | head -n1)"
  if [ -n "$_mb" ]; then CART_SRC_DIR="$(dirname "$_mb")"; fi
fi
if [ -n "$CART_SRC_DIR" ]; then
  for lf in map_builder.lua pose_graph.lua trajectory_builder.lua trajectory_builder_2d.lua trajectory_builder_3d.lua; do
    if [ -f "$CART_SRC_DIR/$lf" ]; then cp -f "$CART_SRC_DIR/$lf" "$PKG_DIR/config/$lf"; CART_LUA_CNT=$((CART_LUA_CNT+1)); fi
  done
  ok "已同步 Cartographer 官方基础 lua 到 config/（$CART_LUA_CNT/5，来源 $CART_SRC_DIR）"
  if [ "$CART_LUA_CNT" -lt 5 ]; then
    warn "仅同步 $CART_LUA_CNT/5 个 lua，请执行 ls \"$CART_SRC_DIR\" 与 find /opt/ros -name map_builder.lua 检查"
  fi
else
  warn "未找到 Cartographer 官方 lua 目录；请确认 ros-melodic-cartographer(-ros) 已安装，或执行 find /opt/ros -name map_builder.lua"
fi


# ---------- 5. 安装后验证 ----------
info "[5/6] 验证关键包是否可被 rospack 找到 ..."
MISS=0
for pkg in rtabmap_ros cartographer_ros teb_local_planner slam_karto gmapping robot_pose_ekf; do
  if rospack find "$pkg" >/dev/null 2>&1; then
    ok "rospack find $pkg -> $(rospack find $pkg)"
  else
    err "rospack 找不到 $pkg，安装可能不完整"
    MISS=1
  fi
done

# cartographer 版本
if command -v cartographer_node >/dev/null 2>&1; then
  info "cartographer_node 路径: $(command -v cartographer_node)"
fi

# ---------- 6. 汇总 ----------
info "[6/6] 完成。"
if [ "$MISS" -eq 0 ]; then
  echo -e "${G}=================================================="
  echo "  v10.4 依赖安装成功！下一步："
  echo "    bash scripts/install_v10_deps.sh   # 已完成"
  echo "    ./scripts/start_home_guard.sh bridge    # 默认 RTAB-Map"
  echo "    # 备选：SLAM=cartographer ./scripts/start_home_guard.sh bridge"
  echo -e "==================================================${N}"
else
  err "有包未验证通过，请根据上方错误信息排查后重跑本脚本。"
  exit 1
fi
