# -*- coding: utf-8 -*-
"""v10.1 单测：巡检物体点必须做视觉+激光双确认（堵巡检假到达），gmapping 应急栈自包含。

离线（无 roscore/硬件）桩模块实例化 TcpControlServer，驱动 _patrol_worker：
  P1 每个巡检点 move_base 成功且视觉+激光确认通过 -> state=scanning（停留检测），无 point_failed
  P2 视觉+激光确认未通过 -> state=point_failed 且不出现 scanning（绝不假装停留），整轮仍 completed
  P3 坐标粗筛未通过 -> 不调用视觉确认、不 scanning、判 point_failed
  P4 源码静态断言：_patrol_worker 内调用 _vision_laser_arrival_verify
  P5 bridge_mapping_gmapping.launch 存在/XML 合法/含 slam_gmapping/TEB/frontier_v10，
     且物理自包含（无 amcl/limo_base/ydlidar/detection_server）
"""
import sys
import types
import os
import time
import threading
import importlib.util
import xml.etree.ElementTree as ET

time.sleep = lambda *a, **k: None


class _Any(object):
    def __init__(self, *a, **k):
        pass

    def __getattr__(self, name):
        return lambda *a, **k: None


class _Pub(object):
    def __init__(self, *a, **k):
        self.msgs = []

    def publish(self, m):
        self.msgs.append(m)


class Twist(object):
    def __init__(self):
        self.linear = types.SimpleNamespace(x=0.0)
        self.angular = types.SimpleNamespace(z=0.0)


class PoseWithCovarianceStamped(object):
    def __init__(self):
        self.header = types.SimpleNamespace(frame_id='', stamp=None)
        self.pose = types.SimpleNamespace(
            pose=types.SimpleNamespace(
                position=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
                orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)),
            covariance=[0.0] * 36)


rospy = types.ModuleType("rospy")
rospy.init_node = lambda *a, **k: None
rospy.Publisher = lambda *a, **k: _Pub()
rospy.Subscriber = lambda *a, **k: None


class _Rate(object):
    def sleep(self):
        pass


rospy.Rate = lambda hz: _Rate()
rospy.Timer = lambda *a, **k: None
rospy.on_shutdown = lambda *a, **k: None
rospy.get_param = lambda n, d=None: d


class _Stamp(object):
    def __init__(self, t=0.0):
        self.t = float(t)

    def to_sec(self):
        return self.t

    @staticmethod
    def now():
        return _Stamp(0.0)


rospy.Time = _Stamp
rospy.Duration = lambda d: d
for _n in ["loginfo", "logwarn", "logerr", "loginfo_throttle", "logwarn_throttle",
           "is_shutdown", "wait_for_service", "ServiceProxy"]:
    setattr(rospy, _n, lambda *a, **k: None)
sys.modules["rospy"] = rospy

actionlib = types.ModuleType("actionlib")
actionlib.SimpleActionClient = _Any
sys.modules["actionlib"] = actionlib


def _pkg(full, **attrs):
    m = types.ModuleType(full)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[full] = m
    return m


_pkg("geometry_msgs")
_pkg("geometry_msgs.msg", Twist=Twist, PoseWithCovarianceStamped=PoseWithCovarianceStamped)
_pkg("move_base_msgs")
_pkg("move_base_msgs.msg", MoveBaseAction=_Any, MoveBaseGoal=_Any)
_pkg("actionlib_msgs")
_pkg("actionlib_msgs.msg", GoalStatus=_Any)
_pkg("std_msgs")
_pkg("std_msgs.msg", String=_Any, Float32=_Any)
_pkg("std_srvs")
_pkg("std_srvs.srv", Empty=_Any)
_pkg("sensor_msgs")
_pkg("sensor_msgs.msg", LaserScan=_Any)
_pkg("nav_msgs")   # v10.8.10: 桥新增 OccupancyGrid 订阅
_pkg("nav_msgs.msg", OccupancyGrid=_Any)
lhg = _pkg("limo_home_guard")
lhg.msg = _pkg("limo_home_guard.msg", PatrolStatus=_Any, AlertEvent=_Any)
lhg.srv = _pkg("limo_home_guard.srv")
_pkg("visualization_msgs")
_pkg("visualization_msgs.msg", Marker=_Any, MarkerArray=_Any)

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "tcpcs_p", os.path.join(_HERE, "..", "src", "tcp_control_server.py"))
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)
T = mod.TcpControlServer

passed = 0
total = 0


def chk(name, cond):
    global passed, total
    total += 1
    print("[%s] %s" % ("PASS" if cond else "FAIL", name))
    if cond:
        passed += 1


srv = T()
# v10.6 起巡检按 dock_mode 分派：本用例验证“被动视觉+激光双确认”旧栈，显式锁定 map 路径；
# 视觉主导(dock_mode='vision')路径由 tests/test_nav_vision_first_v106.py 覆盖。
srv.dock_mode = 'map'
# 真实锁/事件，桩掉所有外部交互
srv.nav_lock = threading.Lock()
srv.patrol_stop_event = threading.Event()
srv.patrol_dwell = 0.0
srv._start_nav = lambda: True
srv._cancel_goals = lambda: None
srv._build_patrol_points = lambda: [
    {'label': 'refrigerator', 'x': 1.5, 'y': 0.0},
    {'label': 'chair', 'x': 0.5, 'y': 1.0},
]
srv._approach_pose = lambda x, y, entry=None: (x - 0.3, y, 0.0)
srv._send_goal_and_wait = lambda *a, **k: (True, "arrived")
srv._verify_object_arrival = lambda x, y: (True, "coarse-ok")
srv._request_nomotion_update = lambda times=4: None

logs = []
srv._push_json = lambda d: logs.append(d)


def run_patrol():
    del logs[:]
    srv.patrol_active = True
    srv.patrol_stop_event.clear()
    srv._patrol_worker('semantic')
    return [m.get("state") for m in logs]


# P1: 视觉+激光确认通过 -> scanning，无 point_failed，整轮 completed
srv._vision_laser_arrival_verify = lambda *a, **k: (True, "视觉+激光双确认到达(d=0.30m)", False)
states = run_patrol()
chk("P1 视觉确认通过：出现 scanning(停留检测)", states.count("scanning") == 2)
chk("P1 视觉确认通过：无 point_failed", "point_failed" not in states)
chk("P1 整轮巡检 completed", states[-1] == "completed")

# P2: 视觉+激光确认失败 -> point_failed、不 scanning，整轮仍 completed（跳过继续）
srv._vision_laser_arrival_verify = lambda *a, **k: (False, "到达失败：终点未看到refrigerator，未谎报到达", False)
states = run_patrol()
chk("P2 视觉确认失败：两点均 point_failed", states.count("point_failed") == 2)
chk("P2 视觉确认失败：绝不 scanning/假停留", "scanning" not in states)
chk("P2 跳过失败点后整轮仍 completed", states[-1] == "completed")
chk("P2 point_failed 文案含'未确认到达'",
    any("未确认到达" in m.get("message", "") for m in logs if m.get("state") == "point_failed"))

# P3: 坐标粗筛失败 -> 不调用视觉确认、不 scanning、point_failed
vision_called = {"n": 0}
def _vision_count(*a, **k):
    vision_called["n"] += 1
    return True, "x", False
srv._verify_object_arrival = lambda x, y: (False, "coarse-fail")
srv._vision_laser_arrival_verify = _vision_count
states = run_patrol()
chk("P3 粗筛失败时不调用视觉确认", vision_called["n"] == 0)
chk("P3 粗筛失败：不 scanning", "scanning" not in states)
chk("P3 粗筛失败：判 point_failed", states.count("point_failed") == 2)

# P4: 源码静态断言——_patrol_worker 内调用视觉+激光双确认
with open(os.path.join(_HERE, "..", "src", "tcp_control_server.py"), "r", encoding="utf-8") as fh:
    _src = fh.read()
_pstart = _src.find("def _patrol_worker")
_pend = _src.find("def handle_command", _pstart)
_pbody = _src[_pstart:_pend]
chk("P4 _patrol_worker 调用 _vision_laser_arrival_verify", "_vision_laser_arrival_verify" in _pbody)
chk("P4 巡检 scanning 受 point_arrived 保护（不谎报停留）", "if point_arrived:" in _pbody)

# P5: gmapping 应急栈存在、合法、自包含
_gmap = os.path.join(_HERE, "..", "launch", "bridge_mapping_gmapping.launch")
chk("P5 bridge_mapping_gmapping.launch 存在", os.path.exists(_gmap))
if os.path.exists(_gmap):
    tree = ET.parse(_gmap)
    root = tree.getroot()
    nodes = [(n.get("pkg", ""), n.get("type", "")) for n in root.iter("node")]
    pkgs = {p for p, _ in nodes}
    types = {t for _, t in nodes}
    chk("P5 含 slam_gmapping 节点", any(t == "slam_gmapping" for p, t in nodes))
    chk("P5 含 move_base(TEB)", "move_base" in types)
    chk("P5 含 frontier_explorer_v10.py", "frontier_explorer_v10.py" in types)
    chk("P5 含 robot_pose_ekf(odom->base_link)", any(t == "robot_pose_ekf" for p, t in nodes))
    chk("P5 自包含：无 amcl", not any("amcl" in t for p, t in nodes))
    chk("P5 自包含：无 limo_base 节点", "limo_base" not in pkgs)
    chk("P5 自包含：无 ydlidar 节点", not any("ydlidar" in t for p, t in nodes))
    chk("P5 自包含：无 detection_server", "detection_server.py" not in types)
    _raw = open(_gmap, "r", encoding="utf-8").read()
    chk("P5 引用 TEB 参数", "teb_local_planner_params.yaml" in _raw)
    chk("P5 gmapping 分辨率 0.05", '"delta" value="0.05"' in _raw)

print("\n==== %d/%d 通过 ====" % (passed, total))
sys.exit(0 if passed == total else 1)
