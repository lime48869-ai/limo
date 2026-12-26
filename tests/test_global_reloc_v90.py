# -*- coding: utf-8 -*-
"""v9.0 单测：AMCL 全局重定位（全图撒粒子+转圈+协方差收敛判据）与物体前 30cm 停靠几何。

离线运行（无 roscore / 无硬件）：用桩模块顶替 rospy、各 ROS 消息与服务，直接加载
../src/tcp_control_server.py，只验证不依赖 ROS 运行时的纯逻辑：
  1) std_srvs.Empty 成功导入（/global_localization、/request_nomotion_update 可调）；
  2) _reloc_converged 按 /amcl_pose 协方差阈值正确判定收敛（严格小于）；
  3) _amcl_pose_cb 正确解析位置与协方差对角线 [0]/[7]/[35]；
  4) _approach_pose 在物体前 0.3m 给出停靠点、朝向对准物体；车已贴近时回退原点方向不崩。
"""
import sys
import types
import os
import math
import importlib.util


class _Any(object):
    def __init__(self, *a, **k):
        pass


# ---- 桩 rospy（模块导入阶段不真正调用，方法内调用时也给安全空实现）----
rospy = types.ModuleType("rospy")
for _n in ["init_node", "Publisher", "Subscriber", "Rate", "Timer", "on_shutdown",
           "wait_for_service", "ServiceProxy", "loginfo", "logwarn", "logerr",
           "loginfo_throttle", "logwarn_throttle", "is_shutdown"]:
    setattr(rospy, _n, lambda *a, **k: None)


class _Stamp(object):
    def __init__(self, t=0.0):
        self.t = float(t)

    def to_sec(self):
        return self.t

    def __sub__(self, o):
        return _Stamp(self.t - o.t)

    @staticmethod
    def now():
        return _Stamp()


rospy.Time = _Stamp
rospy.Duration = lambda d: d
rospy.get_param = lambda n, d=None: d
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


gm = _pkg("geometry_msgs")
gm.msg = _pkg("geometry_msgs.msg", Twist=_Any, PoseWithCovarianceStamped=_Any)
mb = _pkg("move_base_msgs")
mb.msg = _pkg("move_base_msgs.msg", MoveBaseAction=_Any, MoveBaseGoal=_Any)
ab = _pkg("actionlib_msgs")
ab.msg = _pkg("actionlib_msgs.msg", GoalStatus=_Any)
sm = _pkg("std_msgs")
sm.msg = _pkg("std_msgs.msg", String=_Any, Float32=_Any)
ss = _pkg("std_srvs")
ss.srv = _pkg("std_srvs.srv", Empty=_Any)
# v10.0 tcp_control_server 新增 from sensor_msgs.msg import LaserScan（/scan 订阅），必须桩
sens = _pkg("sensor_msgs")
sens.msg = _pkg("sensor_msgs.msg", LaserScan=_Any)
_pkg("nav_msgs")   # v10.8.10: 桥新增 OccupancyGrid 订阅
_pkg("nav_msgs.msg", OccupancyGrid=_Any)
# 注意：故意不桩 limo_home_guard.msg，强制模块走“自定义消息缺失”的容错分支


_HERE = os.path.dirname(os.path.abspath(__file__))
_TCP = os.path.join(_HERE, "..", "src", "tcp_control_server.py")
_spec = importlib.util.spec_from_file_location("tcpcs", _TCP)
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


class Fake(object):
    pass


# T1 std_srvs.Empty 可用 -> 全局定位/静止更新服务调用路径成立
chk("std_srvs.Empty 已导入（全局定位服务可用）", mod._SrvEmpty is not None)

# T2 协方差收敛判据
f = Fake()
f.reloc_cov_xy = 0.15
f.reloc_cov_a = 0.12
f.pose_cov = {"xx": 9.0, "yy": 9.0, "aa": 9.0}
chk("初始大协方差判为未收敛", not T._reloc_converged(f))
f.pose_cov = {"xx": 0.10, "yy": 0.10, "aa": 0.50}
chk("位置收敛但朝向未收敛 -> False", not T._reloc_converged(f))
f.pose_cov = {"xx": 0.10, "yy": 0.12, "aa": 0.10}
chk("三向协方差都低于阈值 -> 收敛", T._reloc_converged(f))
f.pose_cov = {"xx": 0.15, "yy": 0.10, "aa": 0.10}
chk("位置方差恰等于阈值（严格 <）不算收敛", not T._reloc_converged(f))
f.pose_cov = {"xx": 0.14, "yy": 0.14, "aa": 0.12}
chk("朝向方差恰等于阈值（严格 <）不算收敛", not T._reloc_converged(f))

# T3 /amcl_pose 回调解析位置与协方差
f2 = Fake()
f2.robot_pose = {}
f2._ros_seconds = lambda: 100.
pos = types.SimpleNamespace(x=1.2346, y=-0.561)
cov = [0.0] * 36
cov[0] = 0.11
cov[7] = 0.22
cov[35] = 0.33
inner = types.SimpleNamespace(position=pos,
                              orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0))
msg = types.SimpleNamespace(header=types.SimpleNamespace(frame_id='map', stamp=_Stamp(100.)), pose=types.SimpleNamespace(pose=inner, covariance=cov))
T._amcl_pose_cb(f2, msg)
chk("位姿回调解析 x/y（保留原精度）",
    f2.robot_pose["x"] == 1.2346 and f2.robot_pose["y"] == -0.561)
chk("位姿回调解析 yaw（单位四元数 w=1 -> yaw=0）",
    abs(f2.robot_pose.get("yaw", -999) - 0.0) < 1e-9)
chk("位姿回调解析协方差 xx/yy/aa",
    abs(f2.pose_cov["xx"] - 0.11) < 1e-9 and
    abs(f2.pose_cov["yy"] - 0.22) < 1e-9 and
    abs(f2.pose_cov["aa"] - 0.33) < 1e-9)

# T4 物体前 30cm 停靠几何（车在原点，冰箱在 (1.178,-0.662)，对齐本次实车语义图）
f3 = Fake()
f3.robot_pose = {"x": 0.0, "y": 0.0}
f3.object_stop_dist = 0.3
f3.nav_origin = {"x": 0.0, "y": 0.0, "yaw": 0.0}
ox, oy = 1.178, -0.662
gx, gy, yaw = T._approach_pose(f3, ox, oy)
d_stop = math.hypot(ox - gx, oy - gy)
d0 = math.hypot(ox, oy)
ux, uy = ox / d0, oy / d0
chk("停靠点距物体恰为 0.3m", abs(d_stop - 0.3) < 1e-6)
chk("停靠点比物体更靠近车（原点）", math.hypot(gx, gy) < d0)
chk("停靠点落在 车->物体 连线上",
    abs(gx - (ox - 0.3 * ux)) < 1e-6 and abs(gy - (oy - 0.3 * uy)) < 1e-6)
chk("停靠朝向对准物体（atan2）", abs(yaw - math.atan2(uy, ux)) < 1e-9)
chk("冰箱场景停靠朝向约 -29.4 度", abs(math.degrees(yaw) - (-29.36)) < 0.5)

# T5 车已贴近物体（<0.35m）时回退原点方向，仍给出合法停靠点、不崩
f4 = Fake()
f4.robot_pose = {"x": ox - 0.05, "y": oy}
f4.object_stop_dist = 0.3
f4.nav_origin = {"x": 0.0, "y": 0.0, "yaw": 0.0}
gx2, gy2, yaw2 = T._approach_pose(f4, ox, oy)
d2 = math.hypot(ox - gx2, oy - gy2)
chk("贴近物体时停靠点仍距物体 0.3m", abs(d2 - 0.3) < 1e-6)
chk("贴近时停靠点落在物体靠原点一侧（引导先后退）", math.hypot(gx2, gy2) < d0)

print("\n==== %d/%d 通过 ====" % (passed, total))
sys.exit(0 if passed == total else 1)
