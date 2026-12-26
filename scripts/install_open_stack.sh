#!/bin/bash
# ============================================================
# install_open_stack.sh  limo_home_guard v10.5
# 一键安装"成熟开源探索栈 + 可选航点巡检"依赖：
#   * explore_lite   (hrnr/m-explore v2.1.4,  备选探索栈 EXPLORER=lite)
#   * follow_waypoints (公有领域 Unlicense,  可选固定航点 demo)
# 策略：apt 优先；apt 没有的包，用本包 third_party/ 源码软链进 ~/agilex_ws/src 再 catkin_make。
# 旧栈完全不受影响：不装这些也能照常跑（默认 EXPLORER=self / LOCALIZATION=amcl）。
#
# 一键回滚（恢复纯自研旧栈）：
#   不设环境变量直接 ./scripts/start_home_guard.sh bridge 即可（默认 self/amcl，与 v10.4.3 一致）；
#   想彻底卸载本脚本装的东西：
#     rm -f ~/agilex_ws/src/explore_lite ~/agilex_ws/src/follow_waypoints
#     (cd ~/agilex_ws && catkin_make)
#   （apt 装的 ros-melodic-explore-lite 可 sudo apt remove ros-melodic-explore-lite，非必须）
# ============================================================

# ---- 自愈：Windows CRLF/BOM 自动转 LF 后重启自身 ----
if grep -q $'\r' "$0" 2>/dev/null; then
  echo "检测到 Windows 换行符(CRLF)，自动转换为 LF ..."
  sed -i 's/\r$//' "$0" && exec bash "$0" "$@"
fi
if head -c3 "$0" | grep -q $'\xEF\xBB\xBF'; then
  echo "检测到 BOM，自动去除 ..."
  sed -i '1s/^\xEF\xBB\xBF//' "$0" && exec bash "$0" "$@"
fi

set -e
set -o pipefail
PKG_DIR="$(cd "$(dirname "$0")/.." && pwd)"
WS_SRC="$HOME/agilex_ws/src"
THIRD="$PKG_DIR/third_party"

echo "==> [1/5] sudo apt-get update（仅首次需要联网）"
sudo apt-get update || echo "[警告] apt-get update 失败，继续尝试已配置的源"

echo "==> [2/5] apt 优先安装 explore_lite"
# melodic rosdistro 已核实存在 ros-melodic-explore-lite=2.1.4-1
if ! rospack find explore_lite >/dev/null 2>&1; then
  sudo apt-get install -y ros-melodic-explore-lite || echo "[提示] apt 装 explore_lite 失败，稍后用 third_party 源码兜底"
else
  echo "    explore_lite 已可用（rospack find 命中）"
fi

echo "==> [3/5] follow_waypoints：apt 没有 melodic 包，直接用 third_party 源码软链"
# follow_waypoints 不在 melodic 官方 rosdistro，一律走源码（软链进工作空间即可）
mkdir -p "$WS_SRC"
link_pkg() {
  local name="$1" src="$2"
  if [ ! -d "$src" ]; then echo "[警告] 源码目录缺失: $src"; return 1; fi
  if rospack find "$name" >/dev/null 2>&1; then
    echo "    $name 已可被 rospack 找到，跳过链接"
    return 0
  fi
  if [ -e "$WS_SRC/$name" ] || [ -L "$WS_SRC/$name" ]; then
    echo "[错误] $WS_SRC/$name 已存在但包不可用，请确认路径后重试（不覆盖未知目录）"
    return 1
  fi
  ln -s "$src" "$WS_SRC/$name" && echo "    已软链 $name -> $src"
}
# source 环境后再 rospack find（首次装完 apt 包需要 source）
# shellcheck disable=SC1090
[ -f /opt/ros/melodic/setup.bash ] && source /opt/ros/melodic/setup.bash
# shellcheck disable=SC1090
[ -f "$HOME/agilex_ws/devel/setup.bash" ] && source "$HOME/agilex_ws/devel/setup.bash"

link_pkg explore_lite   "$THIRD/explore_lite"
link_pkg follow_waypoints "$THIRD/follow_waypoints"

echo "==> [4/5] 给 third_party 内脚本赋可执行权限"
chmod +x "$THIRD"/*/nodes/* "$THIRD"/*/scripts/* 2>/dev/null || true
find "$THIRD" -name '*.py' -exec chmod +x {} \; 2>/dev/null || true
find "$THIRD" -name '*.sh' -exec chmod +x {} \; 2>/dev/null || true

echo "==> [5/5] catkin_make（白名单构建后显式清配置）"
cd "$HOME/agilex_ws" || { echo "[错误] 找不到 ~/agilex_ws"; exit 1; }
if catkin_make -DCATKIN_WHITELIST_PACKAGES="explore_lite;follow_waypoints"; then
  catkin_make -DCATKIN_WHITELIST_PACKAGES="" --cmake-only || exit 1
else
  catkin_make -DCATKIN_WHITELIST_PACKAGES="" || exit 1
fi
source devel/setup.bash || exit 1

echo ""
echo "==> 校验：逐个 rospack find"
failed=0
rospack find explore_lite && echo "    [OK] explore_lite 可用" || { echo "    [FAIL] explore_lite 仍不可用"; failed=1; }
rospack find follow_waypoints && echo "    [OK] follow_waypoints 可用" || { echo "    [FAIL] follow_waypoints 仍不可用"; failed=1; }
[ "$failed" -eq 0 ] || exit 1

echo ""
echo "============================================================"
echo " 启用方式："
echo "   探索备选栈：EXPLORER=lite ./scripts/start_home_guard.sh bridge"
echo "   航点demo：  roslaunch limo_home_guard follow_waypoints_demo.launch"
echo " 一键回滚旧栈：不设环境变量直接 ./scripts/start_home_guard.sh bridge"
echo "   （默认 EXPLORER=self / LOCALIZATION=amcl，与 v10.4.3 完全一致）"
echo "============================================================"
