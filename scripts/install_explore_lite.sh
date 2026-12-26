#!/bin/bash
# ============================================================================
# install_explore_lite.sh   limo_home_guard v10.2 #41
# 一键安装第三方成熟前沿探索栈 explore_lite（ROS Melodic 二进制优先，源码兜底）。
# 用法：  bash scripts/install_explore_lite.sh
# 启用：  EXPLORER=lite ./scripts/start_home_guard.sh bridge
# 切回自研加固栈（默认）：  ./scripts/start_home_guard.sh bridge   （即 EXPLORER=self）
# ============================================================================
set -e
set -o pipefail
PKG_DIR="$(cd "$(dirname "$0")/.." && pwd)"
source /opt/ros/melodic/setup.bash
if [ -f "$HOME/agilex_ws/devel/setup.bash" ]; then
  source "$HOME/agilex_ws/devel/setup.bash"
fi

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; N='\033[0m'
ok()   { echo -e "${GREEN}[正常]${N} $*"; }
info() { echo -e "${YELLOW}[信息]${N} $*"; }
err()  { echo -e "${RED}[错误]${N} $*"; }

echo "=================================================="
echo "  explore_lite 备选探索栈安装（ROS Melodic / Jetson）"
echo "=================================================="

# 1. 优先 apt 二进制（Jetson arm64 官方源已提供 ros-melodic-explore-lite）
info "尝试 apt 安装 ros-melodic-explore-lite ..."
if sudo apt-get update && sudo apt-get install -y ros-melodic-explore-lite; then
  if rospack find explore_lite >/dev/null 2>&1; then
    ok "apt 安装成功：$(rospack find explore_lite)"
  else
    err "apt 提示完成但 rospack 找不到 explore_lite，尝试源码安装 ..."
  fi
else
  err "apt 安装失败（可能未联网或源中无包），尝试源码安装 ..."
fi

# 2. 源码兜底：编译进当前 catkin 工作空间（~/agilex_ws）
if ! rospack find explore_lite >/dev/null 2>&1; then
  WS_SRC="${HOME}/agilex_ws/src"
  mkdir -p "$WS_SRC"
  TARGET="$WS_SRC/explore_lite"
  # 使用随包携带的已审查源码，不克隆不确定的仓库/分支，也不自动更新已有目录。
  if [ ! -e "$TARGET" ] && [ ! -L "$TARGET" ]; then
    [ -f "$PKG_DIR/third_party/explore_lite/package.xml" ] || {
      err "随包 explore_lite 源码缺失"; exit 1;
    }
    ln -s "$PKG_DIR/third_party/explore_lite" "$TARGET"
  elif [ ! -f "$TARGET/package.xml" ]; then
    err "$TARGET 已存在但不是有效包，请确认路径后重试"; exit 1
  fi
  info "catkin_make 编译 explore_lite ..."
  # 白名单被 CMake 缓存，成功后也必须显式清空；失败的全量兜底同样清空。
  if ( cd "${HOME}/agilex_ws" && catkin_make -DCATKIN_WHITELIST_PACKAGES="explore_lite" ); then
    ( cd "${HOME}/agilex_ws" && catkin_make -DCATKIN_WHITELIST_PACKAGES="" --cmake-only ) || exit 1
  else
    ( cd "${HOME}/agilex_ws" && catkin_make -DCATKIN_WHITELIST_PACKAGES="" ) || exit 1
  fi
  # shellcheck disable=SC1090
  source "${HOME}/agilex_ws/devel/setup.bash"
fi

# 3. 最终校验
if rospack find explore_lite >/dev/null 2>&1; then
  ok "explore_lite 就绪：$(rospack find explore_lite)"
  echo "--------------------------------------------------"
  echo "  启用备选探索栈："
  echo "    EXPLORER=lite ./scripts/start_home_guard.sh bridge"
  echo "  切回默认自研加固栈："
  echo "    ./scripts/start_home_guard.sh bridge"
  echo "=================================================="
  exit 0
else
  err "explore_lite 仍不可用，请把上方日志发回排查。"
  exit 1
fi
