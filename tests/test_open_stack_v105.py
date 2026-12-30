# -*- coding: utf-8 -*-
"""v10.5 单测：成熟开源定位/探索/航点栈离线静态断言（不需要 ROS、不连硬件）。

覆盖：
  1) 所有 launch/*.launch（含新增 follow_waypoints_demo.launch）合法 XML；
  2) start 脚本 LOCALIZATION=amcl|cartographer 切换 + 横幅 v10.5 + EXPLORER 仍 self|lite；
  3) 00_bridge 传 localization arg/param；
  4) tcp_control_server：BRIDGE_VERSION v10.5、读 ~localization、导航命令带 localization、
     pbstream 写盘(finish_trajectory/write_state)与缺失自检、cartographer 分支不发
     /initialpose 也不调 /global_localization；
  5) bridge_nav：amcl 组含 map_server+amcl；cartographer 组含 cartographer_node
     (load_state_filename + cartographer_2d_localization.lua) 与 occupancy_grid_node，
     且该组文本不含 map_server/amcl；move_base 两种方式都 remap 到 /cmd_vel_nav；
  6) cartographer_2d_localization.lua：pure_localization + 单激光/用里程/不发odom；
  7) third_party 两个包各有 package.xml，且无 .pyc/__pycache__/.git；
  8) install_open_stack.sh 含 apt/rospack/third_party 且无 CRLF/BOM；
  9) follow_waypoints_demo.launch 与 waypoints_sample.csv 存在。
"""
import glob
import os
import re
import sys
import xml.etree.ElementTree as ET

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.join(_HERE, "..")
_LAUNCH_DIR = os.path.join(_PKG, "launch")
_CONFIG_DIR = os.path.join(_PKG, "config")
_SRC_DIR = os.path.join(_PKG, "src")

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


# ================================================================
# 1) 所有 launch/*.launch 合法 XML
# ================================================================
launch_files = sorted(glob.glob(os.path.join(_LAUNCH_DIR, "*.launch")))
parsed = {}
for lf in launch_files:
    name = os.path.basename(lf)
    try:
        parsed[name] = ET.parse(lf).getroot()
        chk("XML 合法: %s" % name, True)
    except Exception as e:
        chk("XML 合法: %s (%s)" % (name, e), False)

# ================================================================
# 2) start 脚本：LOCALIZATION 切换 + 横幅 v10.5 + EXPLORER 仍 self|lite
# ================================================================
st = read_text(os.path.join(_PKG, "scripts", "start_home_guard.sh"))
chk("start 含 LOCALIZATION=\"${LOCALIZATION:-amcl}\"",
    'LOCALIZATION="${LOCALIZATION:-amcl}"' in st)
chk("start roslaunch 传 localization:=$LOCALIZATION",
    'localization:="$LOCALIZATION"' in st)
chk("start LOCALIZATION case 仅允许 amcl|cartographer",
    "amcl|cartographer" in st)
chk("start 横幅 v10.8.27", "v10.8.27" in st)
chk("start EXPLORER 仍 self|lite",
    'EXPLORER="${EXPLORER:-self}"' in st and "self|lite" in st)
chk("start 保留 SLAM 传参", 'slam_type:="$SLAM"' in st)

# ================================================================
# 3) 00_bridge：localization arg 默认 amcl + 向 tcp 传 param
# ================================================================
b0 = read_text(os.path.join(_LAUNCH_DIR, "00_bridge.launch"))
chk("00_bridge 声明 localization arg 默认 amcl",
    'arg name="localization" default="amcl"' in b0)
chk("00_bridge 向 tcp_control_server 传 localization param",
    '<param name="localization" value="$(arg localization)" />' in b0)

# ================================================================
# 4) tcp_control_server
# ================================================================
tcp = read_text(os.path.join(_SRC_DIR, "tcp_control_server.py"))
# v10.6.1：版本号可带补丁号（v10.6 / v10.6.1 …），断言接受 v10.6 系列
chk("tcp BRIDGE_VERSION 与 v10.8.27 部署协议一致",
    re.search(r'BRIDGE_VERSION\s*=\s*"v10\.8\.27"', tcp) is not None)
chk("tcp 读取 ~localization 参数", "rospy.get_param('~localization'" in tcp)
chk("tcp 校验 localization 仅 amcl|cartographer",
    "'amcl', 'cartographer'" in tcp)
chk("tcp 导航 roslaunch 含 localization 参数",
    "localization:=%s room_profile:=%s\" % (" in tcp)
# pbstream 写盘
chk("tcp 调 /finish_trajectory", "rospy.ServiceProxy('/finish_trajectory'" in tcp)
chk("tcp 调 /write_state", "rospy.ServiceProxy('/write_state'" in tcp)
chk("tcp pbstream 绝对路径 maps/home_map.pbstream",
    "self.grid_map_prefix + '.pbstream'" in tcp)
chk("tcp carto 模式 pbstream 缺失自检文案",
    "未找到 home_map.pbstream，请用 v10.5 重新建图" in tcp)
# cartographer 分支：不发 /initialpose、不调 /global_localization
chk("tcp 存在 cartographer 纯定位重定位分支",
    "if self.localization == 'cartographer':" in tcp
    and "return self._relocalize_spin_carto()" in tcp)
m = re.search(r"def _relocalize_spin_carto\(self\):(.*?)\n    def ", tcp, re.S)
carto_body = m.group(1) if m else ""
chk("_relocalize_spin_carto 内不发 initialpose 先验(无 _publish_initial_pose 调用)",
    "_publish_initial_pose(" not in carto_body)
chk("_relocalize_spin_carto 内不调 amcl 全局定位(无 _request_global_localization 调用)",
    "_request_global_localization(" not in carto_body
    and "ServiceProxy('/global_localization'" not in carto_body)
chk("_relocalize_spin_carto 用 TF 校验漂移(0.5)与跳变(0.3)",
    "carto_drift_tol" in carto_body and "carto_jump_tol" in carto_body)

# ================================================================
# 5) bridge_nav 条件定位组
# ================================================================
bn = read_text(os.path.join(_LAUNCH_DIR, "bridge_nav.launch"))
chk("bridge_nav 声明 localization arg 默认 amcl",
    'arg name="localization" default="amcl"' in bn)

def extract_group(text, key):
    i = text.find(key)
    if i < 0:
        return ""
    j = text.find("</group>", i)
    return text[i:j] if j > i else ""

amcl_grp = extract_group(bn, "localization=='amcl'")
carto_grp = extract_group(bn, "localization=='cartographer'")
chk("amcl 组含 map_server", "map_server" in amcl_grp)
chk("amcl 组含 amcl 节点", 'name="amcl"' in amcl_grp)
chk("cartographer 组含 cartographer_node", "cartographer_node" in carto_grp)
chk("cartographer 组含 load_state_filename", "load_state_filename" in carto_grp)
chk("cartographer 组加载 cartographer_2d_localization.lua",
    "cartographer_2d_localization.lua" in carto_grp)
chk("cartographer 组含 occupancy_grid_node",
    "cartographer_occupancy_grid_node" in carto_grp)
chk("cartographer 组不含 map_server", "map_server" not in carto_grp)
chk("cartographer 组不含 amcl", "amcl" not in carto_grp)
chk("bridge_nav move_base remap cmd_vel->/cmd_vel_nav(过安全闸)",
    'from="cmd_vel" to="/cmd_vel_nav"' in bn)

# ================================================================
# 6) cartographer_2d_localization.lua
# ================================================================
lua_path = os.path.join(_CONFIG_DIR, "cartographer_2d_localization.lua")
chk("存在 cartographer_2d_localization.lua", os.path.exists(lua_path))
if os.path.exists(lua_path):
    lua = read_text(lua_path)
    chk("localization lua 开启 pure_localization", "pure_localization = true" in lua)
    chk("localization lua num_laser_scans = 1", "num_laser_scans = 1" in lua)
    chk("localization lua use_odometry = true", "use_odometry = true" in lua)
    chk("localization lua provide_odom_frame = false", "provide_odom_frame = false" in lua)
    chk("localization lua optimize_every_n_nodes = 20",
        "POSE_GRAPH.optimize_every_n_nodes = 20" in lua)

# ================================================================
# 7) third_party 副本
# ================================================================
tp = os.path.join(_PKG, "third_party")
chk("third_party/explore_lite/package.xml 存在",
    os.path.exists(os.path.join(tp, "explore_lite", "package.xml")))
chk("third_party/follow_waypoints/package.xml 存在",
    os.path.exists(os.path.join(tp, "follow_waypoints", "package.xml")))
bad = []
for root, dirs, files in os.walk(tp):
    for d in dirs:
        if d in (".git", "__pycache__"):
            bad.append(os.path.join(root, d))
    for f in files:
        if f.endswith(".pyc") or f == ".gitignore":
            bad.append(os.path.join(root, f))
chk("third_party 无 .git/__pycache__/.pyc/.gitignore", len(bad) == 0)

# ================================================================
# 8) install_open_stack.sh
# ================================================================
inst = os.path.join(_PKG, "scripts", "install_open_stack.sh")
chk("存在 install_open_stack.sh", os.path.exists(inst))
if os.path.exists(inst):
    it = read_text(inst)
    chk("install 脚本 apt 装 ros-melodic-explore-lite",
        "ros-melodic-explore-lite" in it)
    chk("install 脚本 rospack find 校验", "rospack find" in it)
    chk("install 脚本链接 third_party", "third_party" in it)
    chk("install 脚本 catkin_make", "catkin_make" in it)
    raw = open(inst, "rb").read()
    chk("install 脚本无 CRLF", b"\r\n" not in raw)
    chk("install 脚本无 BOM", not raw.startswith(b"\xef\xbb\xbf"))

# ================================================================
# 9) 可选航点 demo
# ================================================================
chk("存在 follow_waypoints_demo.launch",
    os.path.exists(os.path.join(_LAUNCH_DIR, "follow_waypoints_demo.launch")))
chk("存在 waypoints_sample.csv",
    os.path.exists(os.path.join(_CONFIG_DIR, "waypoints_sample.csv")))
if os.path.exists(os.path.join(_CONFIG_DIR, "waypoints_sample.csv")):
    csv = read_text(os.path.join(_CONFIG_DIR, "waypoints_sample.csv")).strip()
    rows = [r for r in csv.splitlines() if r.strip()]
    ok_cols = all(len(r.split(",")) == 7 for r in rows)
    chk("waypoints_sample.csv 每行 7 列(x,y,z,qx,qy,qz,qw)",
        len(rows) >= 2 and ok_cols)

# 测试入口自身的回归：不执行部署脚本，子进程用 mock 完整核验。
import importlib.util
import types
from unittest import mock

spec = importlib.util.spec_from_file_location("home_guard_runner", os.path.join(_HERE, "run_tests.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
for text, expected in (
    ("==== 2/2 通过 ====", (2, 2)),
    ("==== 1/2 通过 ====", (1, 2)),
    ("==== 0/0 通过 ====", (0, 0)),
    ("==== 2/1 通过 ====", (0, 0)),
    ("[PASS] 没有分母", (0, 0)),
    ("正常退出", (0, 0)),
    ("Ran 3 tests in 0.001s\n\nOK\n", (3, 3)),
    ("Ran 3 tests in 0.001s\n\nFAILED (failures=1)\n", (0, 3)),
    ("Ran 0 tests in 0.001s\n\nOK\n", (0, 0)),
    ("Ran 2 tests in 0.001s\n\nOK (skipped=2)\n", (0, 0)),
):
    chk("runner 有效计数 %r" % text, runner.check_counts(text) == expected)

captured = []
parent_env = {key: os.environ.get(key) for key in ("TMPDIR", "TEMP", "TMP", "PYTHONDONTWRITEBYTECODE")}

def fake_run(command, **kwargs):
    env = kwargs["env"]
    captured.append(env["TMPDIR"])
    chk("runner 子进程显式 -B", command[0] == sys.executable and command[1] == "-B")
    chk("runner 子进程禁止字节码", env.get("PYTHONDONTWRITEBYTECODE") == "1")
    chk("runner 三种临时变量一致且目录存在",
        env["TMPDIR"] == env["TEMP"] == env["TMP"] and os.path.isdir(env["TMPDIR"]))
    chk("runner 子进程临时目录不同于父测试目录", env["TMPDIR"] != os.environ.get("TMPDIR"))
    chk("runner 阻断真实 ROS master", env.get("ROS_MASTER_URI") == "http://127.0.0.1:1")
    _captured_io = bool(kwargs.get("capture_output")) or (
        kwargs.get("stdout") == runner.subprocess.PIPE and kwargs.get("stderr") == runner.subprocess.PIPE
    )
    chk("runner 子进程启用捕获与超时", _captured_io and kwargs["timeout"] > 0)
    return types.SimpleNamespace(returncode=0, stdout="==== 2/2 通过 ====\n", stderr="")

with mock.patch.object(runner.subprocess, "run", side_effect=fake_run):
    first = runner.run_file(__file__)
    second = runner.run_file(__file__)
chk("runner 有检查且正常退出才 PASS", first[1] and first[2:4] == (2, 2))
chk("runner 每个文件单独分配临时目录", len(set(captured)) == 2)
chk("runner 临时目录退出后自动清理", all(not os.path.exists(path) for path in captured))
chk("runner 未修改父环境", parent_env == {key: os.environ.get(key) for key in parent_env})
for output, returncode, expected in (
    ("", 0, False),
    ("==== 0/0 通过 ====", 0, False),
    ("==== 1/2 通过 ====", 0, False),
    ("==== 2/2 通过 ====", 1, False),
    ("Ran 2 tests in 0.001s\nOK\n", 0, True),
):
    with mock.patch.object(runner.subprocess, "run", return_value=types.SimpleNamespace(
            returncode=returncode, stdout=output, stderr="")):
        chk("runner PASS 判定 %r/exit=%d" % (output, returncode),
            runner.run_file(__file__)[1] == expected)

for script_name in ("install_open_stack.sh", "install_explore_lite.sh"):
    script = read_text(os.path.join(_PKG, "scripts", script_name))
    chk("%s 成功构建后清白名单" % script_name,
        'catkin_make -DCATKIN_WHITELIST_PACKAGES="" --cmake-only' in script)
    chk("%s 全量兜底显式空白名单且失败非零" % script_name,
        'catkin_make -DCATKIN_WHITELIST_PACKAGES=""' in script and '|| exit 1' in script)
    chk("%s 开启 pipefail" % script_name, "set -o pipefail" in script)

print("\n==== %d/%d 通过 ====" % (passed, total))
sys.exit(0 if passed == total else 1)
