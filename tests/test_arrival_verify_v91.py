# -*- coding: utf-8 -*-
"""v9.1 单测：到达二次确认、后退恢复、重定位质量标记、语义建图聚类合并。

离线运行（无 roscore / 无硬件）：用桩模块顶替 rospy、各 ROS 消息与服务，直接加载
../src/tcp_control_server.py 和 ../src/semantic_mapper.py，只验证不依赖 ROS 运行时的纯逻辑：
  1) _verify_object_arrival 按距离阈值+协方差飙升正确判定假到达；
  2) _pose_dist_to 正确计算当前位姿到目标的欧氏距离；
  3) 重定位质量标记 reloc_quality 在收敛/不收敛/复位时正确切换；
  4) semantic_mapper._consolidate_clusters 正确合并近距离同类条目（加权平均、obs_count累加）；
  5) 聚类合并不影响远距离条目，且不合并双单次误检组。
"""
import sys
import types
import os
import math
import importlib.util


class _Any(object):
    def __init__(self, *a, **k):
        pass


# ---- 桩 rospy ----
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
gm.msg = _pkg("geometry_msgs.msg", Twist=_Any, PoseWithCovarianceStamped=_Any, Point=_Any, Quaternion=_Any)
mb = _pkg("move_base_msgs")
mb.msg = _pkg("move_base_msgs.msg", MoveBaseAction=_Any, MoveBaseGoal=_Any)
ab = _pkg("actionlib_msgs")
ab.msg = _pkg("actionlib_msgs.msg", GoalStatus=_Any)
sm = _pkg("std_msgs")
sm.msg = _pkg("std_msgs.msg", String=_Any, Float32=_Any)
ss = _pkg("std_srvs")
ss.srv = _pkg("std_srvs.srv", Empty=_Any)

# limo_home_guard msg/srv stubs for semantic_mapper
lhg = _pkg("limo_home_guard")
lhg.msg = _pkg("limo_home_guard.msg", SemanticObject=_Any)
lhg.srv = _pkg("limo_home_guard.srv")

# visualization_msgs for Marker/MarkerArray
vm = _pkg("visualization_msgs")
vm.msg = _pkg("visualization_msgs.msg", Marker=_Any, MarkerArray=_Any)

# sensor_msgs for LaserScan
sens = _pkg("sensor_msgs")
sens.msg = _pkg("sensor_msgs.msg", LaserScan=_Any)

# nav_msgs for OccupancyGrid
navm = _pkg("nav_msgs")
navm.msg = _pkg("nav_msgs.msg", OccupancyGrid=_Any, Odometry=_Any)

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, "..", relpath))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tcp = _load("tcpcs", "src/tcp_control_server.py")
T = tcp.TcpControlServer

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


# ================================================================
# T1: _pose_dist_to 距离计算
# ================================================================
f = Fake()
f.robot_pose = {"x": 1.0, "y": 0.0}
chk("_pose_dist_to 水平距离3m", abs(T._pose_dist_to(f, 4.0, 0.0) - 3.0) < 1e-9)
chk("_pose_dist_to 对角距离5m(3-4-5)", abs(T._pose_dist_to(f, 4.0, 4.0) - 5.0) < 1e-9)
f.robot_pose = {"x": 0.0, "y": 0.0}
chk("_pose_dist_to 原点到(1.178,-0.662)", abs(T._pose_dist_to(f, 1.178, -0.662) - math.hypot(1.178, 0.662)) < 1e-9)

# ================================================================
# T2: _verify_object_arrival 距离判定
# ================================================================
f2 = Fake()
f2.arrival_verify = True
f2.arrival_dist_tol = 0.5
f2.object_stop_dist = 0.3
f2.reloc_cov_xy = 0.15
f2.reloc_cov_a = 0.12
f2.reloc_quality = "good"
f2.robot_pose = {"x": 1.0, "y": 0.0}
f2.pose_cov = {"xx": 0.05, "yy": 0.05, "aa": 0.05}
# 桩 nomotion_update（不实际调用ROS）
f2._request_nomotion_update = lambda times=4: None
# 物体在(1.3, 0.0)，车在(1.0,0.0)，距离0.3m = object_stop_dist，应通过
ok, detail = T._verify_object_arrival(f2, 1.3, 0.0)
chk("到达确认：车距物体0.3m(=停靠距) -> 通过", ok)
# 物体在(2.0, 0.0)，车在(1.0,0.0)，距离1.0m > 0.3+0.5=0.8，应失败
ok2, detail2 = T._verify_object_arrival(f2, 2.0, 0.0)
chk("到达确认：车距物体1.0m(超阈值0.8m) -> 假到达", not ok2)
chk("假到达详情含距离信息", "1.00" in detail2 or "超阈值" in detail2)

# ================================================================
# T3: _verify_object_arrival 协方差飙升判定
# ================================================================
f3 = Fake()
f3.arrival_verify = True
f3.arrival_dist_tol = 0.5
f3.object_stop_dist = 0.3
f3.reloc_cov_xy = 0.15
f3.reloc_cov_a = 0.12
f3.reloc_quality = "poor"
f3.robot_pose = {"x": 1.2, "y": 0.0}  # 距物体(1.3,0)仅0.1m，距离通过
f3.pose_cov = {"xx": 1.0, "yy": 0.8, "aa": 0.5}  # 但协方差远超阈值3倍
f3._request_nomotion_update = lambda times=4: None
ok3, detail3 = T._verify_object_arrival(f3, 1.3, 0.0)
chk("到达确认：距离近但协方差飙升 -> 定位丢失判假到达", not ok3)
chk("定位丢失详情含协方差信息", "协方差" in detail3 or "丢失" in detail3)

# ================================================================
# T4: arrival_verify=False 时直接通过
# ================================================================
f4 = Fake()
f4.arrival_verify = False
f4.robot_pose = {"x": 0.0, "y": 0.0}
ok4, detail4 = T._verify_object_arrival(f4, 10.0, 10.0)
chk("到达确认关闭时直接通过(verify_disabled)", ok4 and detail4 == "verify_disabled")

# ================================================================
# T5: 重定位质量标记
# ================================================================
f5 = Fake()
f5.reloc_cov_xy = 0.15
f5.reloc_cov_a = 0.12
f5.pose_cov = {"xx": 0.10, "yy": 0.10, "aa": 0.10}
chk("协方差全低于阈值 -> 收敛", T._reloc_converged(f5))
f5.pose_cov = {"xx": 0.5, "yy": 0.5, "aa": 0.5}
chk("协方差全高于阈值 -> 未收敛", not T._reloc_converged(f5))

# ================================================================
# T6: semantic_mapper 聚类合并
# ================================================================
sem = _load("semmap", "src/semantic_mapper.py")
SM = sem.SemanticMapper
Entry = sem.SemanticObjectEntry


def _mk_mapper_stub(consolidate_dist=1.2):
    """v10.6.3：_consolidate_threshold 现在是实例方法（按物体尺寸自适应放宽门限），
    轻量桩对象没有它，这里把真实方法绑上去，保持"只测聚类逻辑"的原意。"""
    f = Fake()
    f.consolidate_enabled = True
    f.consolidate_dist = consolidate_dist
    f.consolidate_use_object_size = False   # 与旧行为一致：只用固定门限
    f.merge_loc_margin = 0.25
    f.semantic_map = {}
    # v10.6.5：聚类还需要区域/一致性判据，绑真实实现
    for _n in ("_consolidate_threshold", "is_consistent", "_region_cap",
               "_effective_merge_radius", "_entry_centroid",
               "_bearing_from_centroid", "_merge_radius",
               "_consolidate_clusters"):
        _fn = getattr(SM, _n)
        setattr(f, _n, _fn.__get__(f, type(f)))
    f._ang_diff = SM._ang_diff   # staticmethod
    return f


f6 = _mk_mapper_stub(1.2)
# 模拟4个冰箱坐标（来自实测 semantic_map.json）
f6.semantic_map["refrigerator"] = [
    Entry("refrigerator", -0.347, -0.492, 0.72, 0),    # 单次，远
    Entry("refrigerator", 3.382, -0.115, 0.55, 0),     # 单次，远
    Entry("refrigerator", 1.178, -0.662, 0.80, 0),     # 2次观测
    Entry("refrigerator", 1.555, -1.176, 0.73, 0),     # 2次观测
]
# 手动设置obs_count（构造函数默认1）
f6.semantic_map["refrigerator"][2].obs_count = 2
f6.semantic_map["refrigerator"][3].obs_count = 2
f6.semantic_map["refrigerator"][2].persistence = 0.4
f6.semantic_map["refrigerator"][3].persistence = 0.4

# (1.178,-0.662)到(1.555,-1.176)的距离
d_close = math.hypot(1.178 - 1.555, -0.662 - (-1.176))
chk("两个2次观测冰箱距离%.2fm" % d_close, d_close < 1.2)

# v10.7.0 契约收紧：二次聚类门限 = min(固定门限, 在线有效合并半径, 类别区域上限)，
# 冰箱类约 0.60m。这一对相距 0.64m，已超出在线空间闸 -> 保守不合并。
# 理由：旧实现按固定 1.2m 合并，会把两个真实物体并到中间点；现在宁可多留一条
# 候选区域，由导航逐个尝试 + 视觉伺服做身份终判。
merged_count = SM._consolidate_clusters(f6)
entries_after = f6.semantic_map["refrigerator"]
chk("聚类不做过宽合并（相距>在线空间闸的条目不并）", merged_count == 0)
chk("分散条目原样保留为多个候选(%d 条)" % len(entries_after), len(entries_after) == 4)
# 关键安全属性：相距 3m 的两条绝不能被并成一条
_far = [e for e in entries_after if e.x < 0 or e.x > 3.0]
chk("相距3m的远端误检未被并到近处条目", len(_far) == 2)
# 没有任何条目被拉到"两个物体中间"（旧缺陷）
chk("没有条目落在错误中点(1.37,-0.92)附近",
    all(math.hypot(e.x - 1.3665, e.y - (-0.919)) > 0.05 for e in entries_after))

# ================================================================
# T7: 聚类合并不合并双单次误检组
# ================================================================
f7 = _mk_mapper_stub(1.2)
# 两个都是单次观测、距离近的误检（不应合并，因为都<2次）
f7.semantic_map["chair"] = [
    Entry("chair", 0.5, 0.5, 0.3, 0),
    Entry("chair", 0.6, 0.5, 0.25, 0),
]
merged7 = SM._consolidate_clusters(f7)
chk("双单次误检组不合并(obs_count都<2)", merged7 == 0)
chk("双单次误检组保持2条", len(f7.semantic_map["chair"]) == 2)

# ================================================================
# T8: 聚类合并不影响远距离条目
# ================================================================
f8 = _mk_mapper_stub(1.2)
f8.semantic_map["couch"] = [
    Entry("couch", 0.0, 0.0, 0.9, 0),
    Entry("couch", 5.0, 5.0, 0.85, 0),
]
f8.semantic_map["couch"][0].obs_count = 3
f8.semantic_map["couch"][1].obs_count = 3
merged8 = SM._consolidate_clusters(f8)
chk("远距离条目(7.07m)不合并", merged8 == 0)
chk("远距离条目保持2条", len(f8.semantic_map["couch"]) == 2)

# ================================================================
# T9: 安全门控——前向180°雷达后方盲区，“盲退”默认关闭，关闭时不得发任何运动指令
# ================================================================
class _RecPub(object):
    def __init__(self):
        self.msgs = []

    def publish(self, m):
        self.msgs.append(m)


f9 = Fake()
f9.backup_recovery = False
f9.cmd_vel_pub = _RecPub()
T._backup_escape(f9)
chk("backup_recovery=False 时后退函数不发任何运动指令", len(f9.cmd_vel_pub.msgs) == 0)

_pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(_pkg_root, "src", "tcp_control_server.py"), "r", encoding="utf-8") as _fh:
    _src = _fh.read()
chk("源码中 backup_recovery 默认 False（后方盲区不盲退）", "~backup_recovery', False" in _src)
with open(os.path.join(_pkg_root, "launch", "00_bridge.launch"), "r", encoding="utf-8") as _fh:
    _launch = _fh.read()
chk("launch 中 backup_recovery 显式 false", 'name="backup_recovery" value="false"' in _launch)

print("\n==== %d/%d 通过 ====" % (passed, total))
sys.exit(0 if passed == total else 1)
