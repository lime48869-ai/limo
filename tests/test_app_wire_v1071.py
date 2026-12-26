# -*- coding: utf-8 -*-
"""v10.7.1 实车联调回归（2026-10-27 两台实车现象）：

1) APP 连上却"一直显示连接不上/没有状态"：
   心跳里的 scan_age / det_age 在还没有雷达帧/检测帧时是 inf，
   json.dumps 默认写成裸 Infinity，Dart 的 jsonDecode 直接抛
   FormatException，于是每条心跳都被丢弃。这里要求发出的每一帧都是
   合法 JSON（不允许 Infinity/NaN）。

2) APP 连上却"发指令没反应"：
   · 安全节点要求"每条激光都有回波"才健康，真实雷达每帧必有若干 inf
     -> health 恒 INVALID -> 安全闸拒绝一切运动（见 test_laser_safety_stop）。
   · 桥把手动速度上限卡在 0.20，而 APP 滑杆允许到 0.5
     -> 用户把滑杆拉过 0.2 后每条指令都被判非法。

全程离线：桩掉 rospy/actionlib/消息包，不连硬件、不开端口。
"""
import importlib.util
import json
import math
import os
import struct
import sys
import threading
import types

# ---------------- 桩 ROS ----------------
rospy = types.ModuleType("rospy")
rospy.init_node = lambda *a, **k: None


class _Pub(object):
    def __init__(self, *a, **k):
        self.msgs = []

    def publish(self, m):
        self.msgs.append(m)


rospy.Publisher = lambda *a, **k: _Pub()
rospy.Subscriber = lambda *a, **k: None
rospy.get_param = lambda n, d=None: d
rospy.Rate = lambda hz: types.SimpleNamespace(sleep=lambda: None)
rospy.Duration = lambda x: x
rospy.Timer = lambda *a, **k: None
rospy.on_shutdown = lambda f: None
rospy.is_shutdown = lambda: False
for _n in ("loginfo", "logwarn", "logerr", "logdebug",
           "loginfo_throttle", "logwarn_throttle"):
    setattr(rospy, _n, lambda *a, **k: None)


class _Time(object):
    def __init__(self, t=0.0):
        self.t = float(t)

    def to_sec(self):
        return self.t

    @staticmethod
    def now():
        return _Time(0.0)


rospy.Time = _Time


class _ROSIE(Exception):
    pass


rospy.ROSInterruptException = _ROSIE
sys.modules["rospy"] = rospy

actionlib = types.ModuleType("actionlib")
actionlib.SimpleActionClient = lambda *a, **k: types.SimpleNamespace()
sys.modules["actionlib"] = actionlib


def _mod(name):
    m = types.ModuleType(name)
    sys.modules[name] = m
    return m


_gm = _mod("geometry_msgs")
_gmmsg = _mod("geometry_msgs.msg")


class Twist(object):
    def __init__(self):
        self.linear = types.SimpleNamespace(x=0.0, y=0.0, z=0.0)
        self.angular = types.SimpleNamespace(x=0.0, y=0.0, z=0.0)


_gmmsg.Twist = Twist
_gmmsg.PoseWithCovarianceStamped = type("PoseWithCovarianceStamped", (), {})

_mb = _mod("move_base")
_mbmsg = _mod("move_base_msgs.msg")
_mbmsg.MoveBaseAction = type("MoveBaseAction", (), {})


class MoveBaseGoal(object):
    def __init__(self):
        self.target_pose = types.SimpleNamespace(
            header=types.SimpleNamespace(),
            pose=types.SimpleNamespace(
                position=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
                orientation=types.SimpleNamespace()))


_mbmsg.MoveBaseGoal = MoveBaseGoal

_al = _mod("actionlib_msgs")
_almsg = _mod("actionlib_msgs.msg")


class GoalStatus(object):
    PENDING, ACTIVE, PREEMPTED, SUCCEEDED = 0, 1, 2, 3
    ABORTED, REJECTED, PREEMPTING, RECALLING, RECALLED, LOST = 4, 5, 6, 7, 8, 9


_almsg.GoalStatus = GoalStatus

_sm = _mod("std_msgs")
_smmsg = _mod("std_msgs.msg")


class String(object):
    def __init__(self, data=""):
        self.data = data


class Float32(object):
    def __init__(self, data=0.0):
        self.data = data


_smmsg.String = String
_smmsg.Float32 = Float32

_sn = _mod("sensor_msgs")
_snmsg = _mod("sensor_msgs.msg")
_snmsg.LaserScan = type("LaserScan", (), {})

_nm = _mod("nav_msgs")
_nmmsg = _mod("nav_msgs.msg")
_nmmsg.OccupancyGrid = type("OccupancyGrid", (), {})

# ---------------- 被测节点 ----------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_SPEC = importlib.util.spec_from_file_location(
    "tcp_wire_v1071", os.path.join(_HERE, "..", "src", "tcp_control_server.py"))
tcp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tcp)

passed = 0
total = 0


def chk(name, cond, extra=""):
    global passed, total
    total += 1
    if cond:
        passed += 1
        print("[PASS] %s %s" % (name, extra))
    else:
        print("[FAIL] %s %s" % (name, extra))


class _CaptureSock(object):
    def __init__(self):
        self.frames = []

    def sendall(self, blob):
        self.frames.append(blob)


def _strict_loads(payload):
    """模拟 Dart jsonDecode：Infinity/NaN 视为非法。"""
    def _bad(token):
        raise ValueError("非法 JSON 常量: %s" % token)
    return json.loads(payload.decode("utf-8"), parse_constant=_bad)


# ================================================================
# 1) 发出的每一帧都必须是合法 JSON
# ================================================================
node = tcp.TcpControlServer()
sock = _CaptureSock()
node.client_socket = sock

node._push_json({"type": "status", "mode": "idle", "battery": -1.0,
                 "scan_age": float("inf"), "det_age": float("inf"),
                 "pose": {"x": 0.0, "y": 0.0}})
ok_json, detail = True, ""
try:
    parsed = _strict_loads(sock.frames[-1][4:])
except Exception as exc:                      # noqa: BLE001
    ok_json, detail = False, str(exc)
    parsed = {}
chk("心跳含 inf 时仍是合法 JSON（APP 不会解析失败）", ok_json, detail)
chk("无穷大被转成 null 而不是 Infinity",
    ok_json and parsed.get("scan_age") is None and parsed.get("det_age") is None)
chk("正常字段原样保留", ok_json and parsed.get("mode") == "idle")

# NaN 与 -inf 同样不能泄漏
node._push_json({"type": "nav", "x": float("nan"), "y": float("-inf"), "z": 1.5})
ok_nan, detail_nan = True, ""
try:
    parsed_nan = _strict_loads(sock.frames[-1][4:])
except Exception as exc:                      # noqa: BLE001
    ok_nan, detail_nan = False, str(exc)
    parsed_nan = {}
chk("NaN / -inf 不会写进报文", ok_nan, detail_nan)
chk("NaN 转 null、有限值保留",
    ok_nan and parsed_nan.get("x") is None and parsed_nan.get("y") is None
    and parsed_nan.get("z") == 1.5)

# 长度前缀与实际字节数一致（APP 的拆帧依赖它）
blob = sock.frames[-1]
chk("4 字节大端长度前缀与实际载荷一致",
    struct.unpack("!I", blob[:4])[0] == len(blob) - 4)

# 真实触发路径：没有雷达/检测帧时 _scan_age()/_frame_age() 返回 inf，
# 心跳必须仍然可解析
node.client_socket = sock
node._push_json({"type": "status", "scan_age": node._scan_age(),
                 "det_age": node._frame_age(0.0) if not node._yolo_history else 0.0})
ok_age, detail_age = True, ""
try:
    parsed_age = _strict_loads(sock.frames[-1][4:])
except Exception as exc:                      # noqa: BLE001
    ok_age, detail_age = False, str(exc)
    parsed_age = {}
chk("真实 _scan_age()=inf 时心跳仍可解析", ok_age, detail_age)
chk("_scan_age 无数据时为 inf（用于判定过期，而非发给 APP）",
    math.isinf(node._scan_age()))
chk("发给 APP 的 scan_age 是 null", ok_age and parsed_age.get("scan_age") is None)


# ================================================================
# 2) 手动指令量程必须覆盖 APP 滑杆（0.1~0.5 m/s、0.1~10m）
# ================================================================
class _MotionSpy(object):
    def __init__(self):
        self.calls = []

    def __call__(self, linear, angular, duration, source='nav'):
        self.calls.append((linear, angular, duration, source))
        return True


spy = _MotionSpy()
node.start_motion = spy
node._push_json = lambda d: None          # 静默，避免测试噪声
node._cancel_goals = lambda: None
node.stop_motion = lambda: None


def _motion(action, **kw):
    cmd = {"type": "motion", "action": action}
    cmd.update(kw)
    node.handle_command(cmd)
    return spy.calls[-1] if spy.calls else None


spy.calls.clear()
call = _motion("forward", distance=0.5, speed=0.2)
chk("默认速度 0.2 正常受理", call is not None and call[3] == 'manual')
chk("0.5m@0.2m/s 时长=2.5s", call is not None and abs(call[2] - 2.5) < 1e-6,
    "" if call is None else "%.3f" % call[2])

spy.calls.clear()
call = _motion("forward", distance=0.5, speed=0.5)
chk("APP 滑杆最大 0.5 m/s 不被判非法", call is not None,
    "被拒绝" if call is None else "ok")
chk("0.5m 在 0.5m/s 指令下仍按实际 0.2m/s 算时长=2.5s",
    call is not None and abs(call[2] - 2.5) < 1e-6,
    "" if call is None else "%.3f" % call[2])

spy.calls.clear()
call = _motion("backward", distance=0.3, speed=0.4)
chk("后退同样受理且限速后时长正确",
    call is not None and call[0] < 0 and abs(call[2] - 1.5) < 1e-6)

spy.calls.clear()
call = _motion("forward", distance=10.0, speed=0.2)
chk("10m（APP 上限）不被判非法", call is not None)
chk("10m@0.2m/s 时长=50s 且不被 10s 截断",
    call is not None and abs(call[2] - 50.0) < 1e-6,
    "" if call is None else "%.1f" % call[2])
chk("max_manual_duration 上限已放宽到 60s", node.max_manual_duration >= 60.0)

spy.calls.clear()
_motion("forward", distance=0.5, speed=0.6)
chk("超过 APP 量程(0.6) 仍拒绝", not spy.calls)
spy.calls.clear()
_motion("forward", distance=11.0, speed=0.2)
chk("超过 APP 距离上限(11m) 仍拒绝", not spy.calls)
spy.calls.clear()
_motion("forward", distance=0.5, speed=0.0)
chk("零速被拒绝（防除零/无限运动）", not spy.calls)

spy.calls.clear()
call = _motion("left", angle=90)
chk("左转 90° 正常受理", call is not None and call[1] > 0)
spy.calls.clear()
call = _motion("right", angle=90)
chk("右转 90° 正常受理", call is not None and call[1] < 0)
spy.calls.clear()
_motion("left", angle=0)
chk("零角度被拒绝", not spy.calls)

print("\n==== %d/%d 通过 ====" % (passed, total))
sys.exit(0 if passed == total else 1)
