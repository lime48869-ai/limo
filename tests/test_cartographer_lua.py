# -*- coding: utf-8 -*-
"""v10.1 单测：Cartographer lua 依赖链必须就位（离线静态检查，不需要 ROS）。

背景：config/cartographer_2d.lua 用 include 引入 Cartographer 官方基础 lua
（map_builder / trajectory_builder / pose_graph / trajectory_builder_2d/3d）。
这些官方文件不能随仓库随便给一份（字段必须与小车 apt 安装的 cartographer 版本
严格匹配，否则会因“未知选项”启动即退出），因此由 start_home_guard.sh 与
install_v10_deps.sh 在小车上从 cartographer_ros/configuration_files 同步进 config/。

曾出现的故障：config/ 里只有定制 cartographer_2d.lua、缺 5 个官方 lua，
cartographer_node 启动即因 include 找不到文件退出，而它 required=true，
拖垮整个建图栈，子进程十几秒 code=0 秒退。本测试用于锁死该问题不复发。
"""
import os
import re
import sys
import xml.etree.ElementTree as ET

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.join(_HERE, "..")
_CONFIG_DIR = os.path.join(_PKG, "config")
_SCRIPTS_DIR = os.path.join(_PKG, "scripts")

passed = 0
total = 0


def chk(name, cond):
    global passed, total
    total += 1
    print("[%s] %s" % ("PASS" if cond else "FAIL", name))
    if cond:
        passed += 1


def read_text(path):
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


main_lua = read_text(os.path.join(_CONFIG_DIR, "cartographer_2d.lua"))
start_sh = read_text(os.path.join(_SCRIPTS_DIR, "start_home_guard.sh"))
install_sh = read_text(os.path.join(_SCRIPTS_DIR, "install_v10_deps.sh"))

# cartographer 2D 固定的官方基础 lua 闭包：
#   cartographer_2d -> map_builder, trajectory_builder
#   map_builder     -> pose_graph
#   trajectory_builder -> trajectory_builder_2d, trajectory_builder_3d
REQUIRED_OFFICIAL = [
    "map_builder.lua",
    "pose_graph.lua",
    "trajectory_builder.lua",
    "trajectory_builder_2d.lua",
    "trajectory_builder_3d.lua",
]

# 1) 主 lua 确实 include 了两个入口文件
inc = set(re.findall(r'include\s+"([^"]+\.lua)"', main_lua))
chk("主 lua include map_builder.lua", "map_builder.lua" in inc)
chk("主 lua include trajectory_builder.lua", "trajectory_builder.lua" in inc)

# 2) 启动/安装脚本都具备同步 lua 的机制，且：
#    a. 同时尝试核心包 cartographer 与封装包 cartographer_ros（实测基础 lua 多在核心包）；
#    b. 含 find /opt/ros 全盘兜底（apt 镜像布局不固定，写死单一目录曾同步 0/5）。
def has_sync_mechanism(s):
    return ("configuration_files" in s
            and "rospack find cartographer " in s
            and "rospack find cartographer_ros" in s
            and "find /opt/ros" in s
            and "map_builder.lua" in s)
chk("start 从已安装核心包/封装包同步匹配的官方lua",
    has_sync_mechanism(start_sh) or (
        "for pkg in cartographer cartographer_ros; do" in start_sh
        and 'rospack find "$pkg"' in start_sh
        and "configuration_files/map_builder.lua" in start_sh
        and "sync_cartographer_lua || return 1" in start_sh))
chk("install 脚本含核心包+封装包候选与 find 兜底同步", has_sync_mechanism(install_sh))

# 3) 每个官方 lua：要么已在 config/（小车上同步过），要么被两个脚本的同步列表覆盖
for f in REQUIRED_OFFICIAL:
    on_disk = os.path.isfile(os.path.join(_CONFIG_DIR, f))
    in_start = f in start_sh
    in_install = f in install_sh
    chk("官方 lua 依赖就位: %s (磁盘=%s 启动脚本=%s 安装脚本=%s)"
        % (f, on_disk, in_start, in_install),
        on_disk or (in_start and in_install))

# 4) 建图 launch 中 cartographer_node 为 required（配置缺失时显性失败而非静默）
bm_path = os.path.join(_PKG, "launch", "bridge_mapping.launch")
root = ET.parse(bm_path).getroot()
cart_nodes = [n for n in root.iter("node") if n.get("pkg") == "cartographer_ros"]
chk("bridge_mapping 含 cartographer_ros 节点", len(cart_nodes) >= 1)


def node_by_type(t):
    return next((n for n in cart_nodes if n.get("type") == t), None)


cart_node = node_by_type("cartographer_node")
chk("cartographer_node required=true（缺配置时显性失败）",
    cart_node is not None and cart_node.get("required") == "true")

# 5) 【v10.1.2 真正根因】cartographer_node / occupancy_grid_node 是 gflags 程序，
#    只认命令行 args（-configuration_directory/-configuration_basename/-resolution/...），
#    完全不读 ROS 参数服务器。曾误用 <rosparam param=...>/<param name=...> 传参，导致：
#      F node_main.cc Check failed: !FLAGS_configuration_directory.empty()
#    cartographer_node abort(exit -6)、required 拖垮整栈，建图子进程 9~22s code=0 秒退。
args_cn = (cart_node.get("args") if cart_node is not None else "") or ""
chk("cartographer_node 用 args 传 -configuration_directory",
    "-configuration_directory" in args_cn and "$(find limo_home_guard)/config" in args_cn)
chk("cartographer_node 用 args 传 -configuration_basename",
    "-configuration_basename cartographer_2d.lua" in args_cn)
bad_cn_rosparam = [c for c in cart_node.iter()
                   if c.tag == "rosparam"
                   and c.get("param") in ("configuration_directory", "configuration_basename")] \
    if cart_node is not None else []
chk("cartographer_node 不得用 rosparam 传 gflags（必须走 args）", not bad_cn_rosparam)

occ_node = node_by_type("cartographer_occupancy_grid_node")
args_occ = (occ_node.get("args") if occ_node is not None else "") or ""
chk("occupancy_grid_node 用 args 传 -resolution 与 -publish_period_sec",
    occ_node is not None
    and "-resolution" in args_occ
    and "-publish_period_sec" in args_occ)
bad_occ_param = [c for c in occ_node.iter()
                 if c.tag == "param" and c.get("name") in ("resolution", "publish_period_sec")] \
    if occ_node is not None else []
chk("occupancy_grid_node 不得用 <param> 传 gflags（必须走 args）", not bad_occ_param)

# 6) 【v10.1.2 第二隐患】建图子进程在 conda py3.8 激活下由 roslaunch 拉起，自研节点必须
#    统一 python3；若某节点 shebang 是 python(=Melodic py2)，会经 PYTHONPATH 加载到 py3.8
#    的 numpy，py2 导入 py3 numpy 失败。semantic_mapper 曾误写 #!/usr/bin/env python。
for rel in ("frontier_explorer_v10.py", "semantic_mapper.py", "explore_monitor.py"):
    p = os.path.join(_PKG, "src", rel)
    with open(p, "r", encoding="utf-8") as fh:
        first = fh.readline().strip()
    chk("建图自研节点 shebang 为 python3: %s（实际: %s）" % (rel, first),
        first.startswith("#!") and "python3" in first and "python2" not in first)

# Stationary bootstrap: bounded insertion interval and explicit measured free rays.
with open(os.path.join(_PKG,'config','cartographer_2d.lua'),encoding='utf-8') as fh:
    bootstrap=fh.read()
chk('静止扫描最大插入间隔0.5s', 'max_time_seconds = 0.5,' in bootstrap)
chk('明确使用实测射线更新自由空间', 'probability_grid_range_data_inserter.insert_free_space = true' in bootstrap)
chk('自由射线miss概率0.45', 'probability_grid_range_data_inserter.miss_probability = 0.45' in bootstrap)
print("\n==== %d/%d 通过 ====" % (passed, total))
sys.exit(0 if passed == total else 1)
