# -*- coding: utf-8 -*-
"""v10.0 单测：tcp_control_server 视觉+激光到达四象限、起点先验定位一致性、安全断言。

离线运行（无 roscore / 无硬件）：用桩模块顶替 rospy/actionlib/各消息包，实例化
TcpControlServer（__init__ 中所有 ROS 调用均 no-op），直接驱动其方法验证：
  视觉+激光到达四象限：
    1) 看到居中目标 + 激光0.3m -> arrived
    2) 看不到目标 -> failed（need_retry=False）
    3) 看到目标但激光0.8m -> 前进微调（_forward_inch 被调用，linear.x>0）
    4) 坐标自洽但视觉看不到 -> 必须 failed（不谎报到达）
    5) 看到目标但 bbox 不居中 -> 原地对正（_recenter_toward_target 被调用）
  起点先验定位一致性：
    6) 车在起点(0.05,0.02) 协方差低 -> True
    7) 车不在起点(2.0,1.0) -> False 且错误信息含"起点/定位"
    8) 协方差 xx=0.5 过高 -> False
    9) _publish_initial_pose 协方差 xx=0.05 yy=0.05 aa=0.02（v10 小协方差）
  安全断言：
    10) _forward_inch 传入负速度仍 linear.x=abs(speed)>=0（不盲退）
    11) backup_recovery=False 时 _backup_escape 立即返回不发任何速度
    12) goto 失败分支不推送 state="arrived"（源码受 if arrived: 保护）
"""
import sys
import types
import os
import math
import json
import time
import importlib.util

# 全局把 time.sleep 置空，让含 time.sleep 的逻辑在单测里瞬时跑完（不影响 time.time 真实计时，
# 但我们把 speed 调得极高，循环 duration 极小，无需 patch time.time）
time.sleep = lambda *a, **k: None


class _Any(object):
    def __init__(self, *a, **k):
        pass

    def __getattr__(self, name):
        return lambda *a, **k: None


class _Pub(object):
    """捕获发布消息的 Publisher 桩。"""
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


# ---- 桩 rospy ----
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

    def __sub__(self, o):
        return _Stamp(self.t - o.t)

    def __gt__(self, o):
        return self.t > (o.t if isinstance(o, _Stamp) else o)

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
# v10 视觉+激光到达确认：/scan 订阅
_pkg("sensor_msgs")
_pkg("sensor_msgs.msg", LaserScan=_Any)
_pkg("nav_msgs")   # v10.8.10: 桥新增 OccupancyGrid 订阅
_pkg("nav_msgs.msg", OccupancyGrid=_Any)
# 自定义消息（PatrolStatus/AlertEvent 用于巡检状态订阅）
lhg = _pkg("limo_home_guard")
lhg.msg = _pkg("limo_home_guard.msg", PatrolStatus=_Any, AlertEvent=_Any)
lhg.srv = _pkg("limo_home_guard.srv")
# visualization_msgs（部分方法可能引用 Marker）
_pkg("visualization_msgs")
_pkg("visualization_msgs.msg", Marker=_Any, MarkerArray=_Any)
# 故意不桩 apriltag_ros -> 让模块走 use_apriltag=False 的容错分支

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "tcpcs", os.path.join(_HERE, "..", "src", "tcp_control_server.py"))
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


# ================================================================
# 实例化（stub 下 __init__ 全 no-op），调快所有时间相关参数让逻辑瞬时跑完
# ================================================================
srv = T()
srv.arrival_model_switch_wait = 0.0
srv.arrival_scan_speed = 100.0      # 极高转速 -> _spin_angle 循环瞬时
srv.arrival_forward_speed = 100.0   # 极高前速 -> _forward_inch 循环瞬时
srv.arrival_retry = 0               # 单轮，不进重试
srv.backup_recovery = False
srv._request_nomotion_update = lambda times=4: None   # no-op


def yolo_msg(label="refrigerator", centered=True, fw=640.0):
    if centered:
        bbox = [270.0, 200.0, 370.0, 400.0]   # cx=320=帧中心
    else:
        bbox = [50.0, 200.0, 150.0, 400.0]    # cx=100，偏左
    data = {"detections": [{"label": label, "confidence": 0.9, "bbox": bbox}],
            "frame_width": fw}
    return types.SimpleNamespace(data=json.dumps(data))


def empty_yolo_msg():
    data = {"detections": [], "frame_width": 640.0}
    return types.SimpleNamespace(data=json.dumps(data))


def scan_msg(dist=0.3):
    angle_min = -math.pi / 2
    angle_max = math.pi / 2
    inc = math.radians(1.0)
    n = int((angle_max - angle_min) / inc) + 1
    return types.SimpleNamespace(angle_min=angle_min, angle_max=angle_max,
                                  angle_increment=inc, ranges=[dist] * n)


def inject_centered(cats):
    for _ in range(3):
        srv._yolo_detections_cb(yolo_msg("refrigerator", centered=True))


def inject_offcenter(cats):
    for _ in range(3):
        srv._yolo_detections_cb(yolo_msg("refrigerator", centered=False))


def inject_none(cats):
    for _ in range(3):
        srv._yolo_detections_cb(empty_yolo_msg())


# ================================================================
# 到达终判接线（v10.7.0）
# ----------------------------------------------------------------
# 旧的 map_only 到达状态机（_scan_for_target/_forward_inch/_recenter）
# 已不再作为终判：它仅凭“bbox 居中 + 激光 0.3m”就宣布到达，正是
# “停在白色抽屉柜前却报已到达冰箱”的那条路径。现在
# _vision_laser_arrival_verify 只把终判交给视觉伺服核心
# （同一次真实新帧 + 连续确认 + 目标证据），本组只验证这条接线。
# 四象限的行为语义由 test_servo_reliability_v107.py 在核心层覆盖。
# ================================================================
_dock_calls = []


def _stub_dock(result, detail):
    def _f(label, cats):
        _dock_calls.append((label, tuple(cats or ())))
        return result, detail
    return _f


# T1: 伺服核心判定成功 -> arrived
srv._visual_servo_dock = _stub_dock(True, "视觉伺服对接成功：居中且0.30m")
ok, detail, retry = srv._vision_laser_arrival_verify("refrigerator", 1.0, 0.5)
chk("伺服判定成功 -> arrived", ok and ("成功" in detail or "到达" in detail))
chk("到达后不需要额外重试", retry is False)
chk("终判确实调用了视觉伺服(不再只看激光)",
    bool(_dock_calls) and _dock_calls[-1][0] == "refrigerator")

# T2: 伺服判定失败 -> failed，绝不因激光 0.3m 就报到达
_dock_calls.clear()
srv._visual_servo_dock = _stub_dock(False, "视觉对接失败：目标连续丢失")
ok2, detail2, retry2 = srv._vision_laser_arrival_verify("refrigerator", 1.0, 0.5)
chk("伺服判定失败 -> failed(不谎报到达)", not ok2)
chk("失败详情含失败原因", "失败" in detail2 or "丢失" in detail2)

# T3: 视觉证据被禁用 -> 直接失败，不允许退回纯激光判到达
srv.arrival_vision_enabled = False
ok3, detail3, retry3 = srv._vision_laser_arrival_verify("refrigerator", 1.0, 0.5)
chk("禁用视觉证据 -> 拒绝宣布到达", not ok3)
srv.arrival_vision_enabled = True

# T4: 终判期间切到 COCO 模型集，结束后恢复 patrol
_model_sets = []
srv._switch_detection_model = lambda m: _model_sets.append(m)
srv._visual_servo_dock = _stub_dock(True, "ok")
srv._vision_laser_arrival_verify("refrigerator", 1.0, 0.5)
chk("终判期间使用 mapping(COCO) 模型集", "mapping" in _model_sets)
chk("终判结束恢复 patrol 模型集", bool(_model_sets) and _model_sets[-1] == "patrol")

# T5: 目标类别按查询解析后传入，不是空列表
_dock_calls.clear()
srv._visual_servo_dock = _stub_dock(True, "ok")
srv._vision_laser_arrival_verify("冰箱", 1.0, 0.5)
chk("中文查询能解析成目标类别再交给伺服",
    bool(_dock_calls) and "refrigerator" in _dock_calls[-1][1])

# ================================================================
# 起点先验定位一致性校验
# ================================================================
# T6: 车在起点(0.05,0.02) 协方差低 -> 通过
srv.robot_pose = {"x": 0.05, "y": 0.02, "yaw": 0.0}
srv.pose_cov = {"xx": 0.05, "yy": 0.05, "aa": 0.05}
ok6, detail6 = srv._check_localization_consistency()
chk("车在起点(0.05,0.02)协方差低 -> 定位一致", ok6)

# T7: 车不在起点(2.0,1.0) -> 诚实 failed
srv.robot_pose = {"x": 2.0, "y": 1.0, "yaw": 0.0}
srv.pose_cov = {"xx": 0.05, "yy": 0.05, "aa": 0.05}
ok7, detail7 = srv._check_localization_consistency()
chk("车偏离起点2.24m -> 定位一致性 False", not ok7)
chk("偏离起点错误信息含'起点'或'定位'", "起点" in detail7 or "定位" in detail7)

# T8: 位姿在起点但协方差 xx=0.5 过高 -> failed
srv.robot_pose = {"x": 0.05, "y": 0.02, "yaw": 0.0}
srv.pose_cov = {"xx": 0.5, "yy": 0.05, "aa": 0.05}
ok8, detail8 = srv._check_localization_consistency()
chk("协方差xx=0.5(>0.15) -> 定位不一致", not ok8)
chk("协方差错误信息含'协方差'", "协方差" in detail8)

# T9: _publish_initial_pose 小协方差 v10(0.05/0.05/0.02)
srv.initialpose_pub.msgs = []
srv._publish_initial_pose()
chk("initialpose 发布了消息", len(srv.initialpose_pub.msgs) >= 1)
_init_msg = srv.initialpose_pub.msgs[-1]
chk("initialpose 协方差 xx=0.05", abs(_init_msg.pose.covariance[0] - 0.05) < 1e-9)
chk("initialpose 协方差 yy=0.05", abs(_init_msg.pose.covariance[7] - 0.05) < 1e-9)
chk("initialpose 协方差 aa=0.02", abs(_init_msg.pose.covariance[35] - 0.02) < 1e-9)
chk("initialpose 不是 v9.1 的 0.25 大协方差", abs(_init_msg.pose.covariance[0] - 0.25) > 1e-6)

# ================================================================
# 安全断言
# ================================================================
# T10: _forward_inch 传入负速度 -> twist.linear.x=abs(speed)>=0（无盲退）
srv.cmd_vel_pub.msgs = []
srv._forward_inch(-0.05, 0.001)   # 负速度 + 极小步长，循环瞬时
_lin_xs = [m.linear.x for m in srv.cmd_vel_pub.msgs]
chk("_forward_inch 负速度仍 linear.x>=0（绝不后退）", len(_lin_xs) > 0 and all(x >= 0 for x in _lin_xs))

# T11: backup_recovery=False -> _backup_escape 立即返回不发任何速度
srv.backup_recovery = False
srv.cmd_vel_pub.msgs = []
srv._backup_escape()
chk("backup_recovery=False 时 _backup_escape 不发任何 cmd_vel", len(srv.cmd_vel_pub.msgs) == 0)

# T12: goto 失败分支不谎报 arrived（源码受 if arrived: 保护）
with open(os.path.join(_HERE, "..", "src", "tcp_control_server.py"),
          "r", encoding="utf-8") as fh:
    _src = fh.read()
_idx = _src.find('"state": "arrived"')
chk("goto 流程存在 arrived 推送分支", _idx > 0)
chk("arrived 推送受 if arrived: 保护（失败分支走 failed）",
    "if arrived:" in _src[max(0, _idx - 400):_idx])
chk("源码中 failed 分支推送 state=failed", '"state": "failed"' in _src)

print("\n==== %d/%d 通过 ====" % (passed, total))
sys.exit(0 if passed == total else 1)
