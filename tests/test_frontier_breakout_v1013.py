# -*- coding: utf-8 -*-
"""v10.1.3 单测：破局自救 / flood 种子容错 / 簇可达回退 / 最小位移完成门槛。

离线运行（无 roscore / 无硬件），桩模块顶替 rospy/actionlib/消息包，直接加载
../src/frontier_explorer_v10.py，验证根治“原地转一圈就判定完成”的四块新逻辑：
  B1 nearest_free_seed     : 车栅格被误标障碍时，就近找 free 作 flood 种子；
  B2 cluster_reachable_goal: 标准内缩点不可达时回退到簇内可达 free，不轻易丢簇；
  B3 breakout_target       : 自由域被墙封死（无标准前沿）时仍给出近距破局点；
  B4 窄开口(门洞)          : 墙上一道可通过的缝必须被识别为可达前沿；
  B5 最小位移完成门槛      : 车没走出去(位移<2m)绝不因无前沿判完成，max 时间兜底；
  B6 种子容错端到端        : 车位姿落在噪点障碍上，_select_frontier 仍能选出前沿；
  B7 安全                  : 新增环视代码不产生负线速度（不后退）。
"""
import sys
import types
import os
import math
import importlib.util

import numpy as np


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


class GoalStatus(object):
    PENDING, ACTIVE, PREEMPTED, SUCCEEDED, ABORTED = 0, 1, 2, 3, 4
    REJECTED, PREEMPTING, RECALLING, RECALLED, LOST = 5, 6, 7, 8, 9

    @staticmethod
    def to_string(s):
        return str(s)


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


rospy = types.ModuleType("rospy")
rospy.init_node = lambda *a, **k: None
rospy.Publisher = lambda *a, **k: _Pub()
rospy.Subscriber = lambda *a, **k: None


class _Rate(object):
    def sleep(self):
        pass


rospy.Rate = lambda hz: _Rate()
rospy.Time = _Stamp
rospy.Duration = lambda d: d
rospy.get_param = lambda n, d=None: d
for _n in ["loginfo", "logwarn", "logerr", "loginfo_throttle", "logwarn_throttle",
           "logerr_throttle", "is_shutdown", "on_shutdown", "wait_for_service",
           "ServiceProxy", "Timer"]:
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
_pkg("geometry_msgs.msg", Twist=Twist)
_pkg("move_base_msgs")
_pkg("move_base_msgs.msg", MoveBaseAction=_Any, MoveBaseGoal=_Any)
_pkg("actionlib_msgs")
_pkg("actionlib_msgs.msg", GoalStatus=GoalStatus)
_pkg("std_msgs")
_pkg("std_msgs.msg", String=_Any, Float32=_Any)
_pkg("nav_msgs")
_pkg("nav_msgs.msg", OccupancyGrid=_Any, Odometry=_Any)
_pkg("sensor_msgs")
_pkg("sensor_msgs.msg", LaserScan=_Any)

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "fev1013", os.path.join(_HERE, "..", "src", "frontier_explorer_v10.py"))
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)
FE = mod.FrontierExplorerV10

passed = 0
total = 0


def chk(name, cond):
    global passed, total
    total += 1
    print("[%s] %s" % ("PASS" if cond else "FAIL", name))
    if cond:
        passed += 1


def make_fe(grid, res=0.05):
    """构造一个桩探索器并挂上图与选点所需属性（__init__ 在桩下为 no-op）。"""
    fe = FE()
    h, w = grid.shape
    fe.map = grid
    fe.map_info = types.SimpleNamespace(
        resolution=res,
        origin=types.SimpleNamespace(position=types.SimpleNamespace(x=0.0, y=0.0)),
        width=w, height=h)
    fe.reachability_check = True
    fe.frontier_min_size = 5
    fe.goal_inset = 0.45
    fe.seed_search_radius_m = 0.4
    fe.breakout_min_dist = 0.5
    fe.breakout_max_dist = 1.3
    fe.visited_radius = 0.8
    fe.visited_cells = set()
    fe.failed_frontiers = []
    fe.consecutive_fail = 0
    fe.cooldown_radius = 1.2
    fe.cooldown_base = 45.0
    fe.cooldown_max = 300.0
    fe.w_info_gain = 1.0
    fe.w_path_cost = 0.8
    fe.w_novelty = 1.5
    fe.pose_source = 'tf'
    fe.max_displacement = 0.0
    fe.total_path = 0.0
    fe.breakout_count = 0
    fe.breakout_max_attempts = 6
    fe.rescan_done = False
    fe.last_select_diag = {}
    fe.last_diag_time = None
    return fe


# ================================================================
# B1: nearest_free_seed 种子就近容错
# ================================================================
W, H = 20, 20
g1 = np.zeros((H, W), dtype=np.int8)
# 中心格本身 free -> 原样返回，moved=False
sx, sy, moved = FE.nearest_free_seed(g1, 10, 10, W, H, 8)
chk("B1a 车栅格本身 free 直接作种子", (sx, sy, moved) == (10, 10, False))
# 中心被误标障碍，四邻 free -> 就近找到 free，moved=True
g1[10, 10] = 100
sx, sy, moved = FE.nearest_free_seed(g1, 10, 10, W, H, 8)
chk("B1b 车栅格为障碍时就近找到 free 种子", sx is not None and g1[sy, sx] == 0 and moved)
chk("B1c 就近种子距离仅 1 格", sx is not None and abs(sx - 10) + abs(sy - 10) == 1)
# 半径 0 不容错
chk("B1d 容错半径=0 时不找种子", FE.nearest_free_seed(g1, 10, 10, W, H, 0)[0] is None)
# 大片障碍、半径内无 free -> None
gwall = np.full((H, W), 100, dtype=np.int8)
chk("B1e 半径内全是障碍返回 None", FE.nearest_free_seed(gwall, 10, 10, W, H, 4)[0] is None)

# ================================================================
# B2: cluster_reachable_goal 内缩点不可达回退
# ================================================================
W, H = 30, 20
g2 = np.zeros((H, W), dtype=np.int8)
g2[:, 15:] = -1                       # 右侧 unknown，前沿列 col=14
cells2 = [(14, y) for y in range(H)]
reach2, dist2 = FE.flood_fill_reachable(g2, 2, 10, W, H)
goal2 = FE.cluster_reachable_goal(g2, cells2, reach2, dist2, 0.05, 0.45)
chk("B2a 开阔图回退函数返回可达内缩点", goal2 is not None and goal2 in reach2)
# 人为把标准内缩点从可达域剔除（模拟内缩点落洞），应回退到簇内其它可达 free
inset2 = FE.inset_goal_cell(g2, cells2, 0.05, 0.45)
reach2b = set(reach2)
dist2b = dict(dist2)
if inset2 is not None:
    reach2b.discard(inset2)
    dist2b.pop(inset2, None)
goal2b = FE.cluster_reachable_goal(g2, cells2, reach2b, dist2b, 0.05, 0.45)
chk("B2b 内缩点不可达时回退到簇内可达点(不等于内缩点)",
    goal2b is not None and goal2b in reach2b and goal2b != inset2)
# 一道整墙把簇与车完全分隔 -> 该簇确实不可达，返回 None（不得伪造可达）
g2c = np.zeros((H, W), dtype=np.int8)
g2c[:, 10] = 100                     # 竖墙
g2c[:, 15:] = -1
reach2c, dist2c = FE.flood_fill_reachable(g2c, 2, 10, W, H)
cells2c = [(14, y) for y in range(H)]
chk("B2c 墙完全分隔时回退函数诚实地返回 None",
    FE.cluster_reachable_goal(g2c, cells2c, reach2c, dist2c, 0.05, 0.45) is None)

# ================================================================
# B3: breakout_target 封闭自由域（墙外围死、无标准前沿）仍给近距破局点
# ================================================================
W = H = 40
g3 = np.full((H, W), -1, dtype=np.int8)
cy = cx = 20
for y in range(H):
    for x in range(W):
        r = math.hypot(x - cx, y - cy)
        if r <= 18:
            g3[y, x] = 0          # 车所在自由圆盘 0.9m
        elif r <= 22:
            g3[y, x] = 100       # 厚 4 格墙，把 free 与 unknown 隔开
        else:
            g3[y, x] = -1        # 墙外未知
reach3, dist3 = FE.flood_fill_reachable(g3, cx, cy, W, H)
clusters3 = FE.detect_frontiers(g3, W, H, min_size=5)
chk("B3a 墙厚封死时无标准前沿簇", len(clusters3) == 0)
bt = FE.breakout_target(g3, reach3, dist3, W, H, 0.05, 0.5, 1.3)
chk("B3b 封闭自由域仍给出破局点", bt is not None)
if bt is not None:
    bx, by = bt
    dm = dist3.get((bx, by), 0) * 0.05
    chk("B3c 破局点是 free 且可达", g3[by, bx] == 0 and (bx, by) in reach3)
    chk("B3d 破局点距车 0.5~1.3m（主动贴近开口方向）", 0.5 <= dm <= 1.3)
# 自由域极小（连 0.2m 都不到）-> 无破局点
gtiny = np.full((H, W), -1, dtype=np.int8)
gtiny[cy, cx] = 0
reach_t, dist_t = FE.flood_fill_reachable(gtiny, cx, cy, W, H)
chk("B3e 自由域仅 1 格时无破局点",
    FE.breakout_target(gtiny, reach_t, dist_t, W, H, 0.05, 0.5, 1.3) is None)

# ================================================================
# B4: 墙上一道可通过的窄缝（门洞）必须被选为可达前沿
# ================================================================
W, H = 60, 40
g4 = np.full((H, W), -1, dtype=np.int8)
g4[:, :15] = 0              # 左室 free
g4[:, 15] = 100            # col=15 整面墙
g4[17:23, 15] = 0          # row17..22 留 6 格高 free 门洞（>=min_size=5）
# col16+ 保持 unknown
fe4 = make_fe(g4)
pose4 = (2.5 * 0.05, 20.0 * 0.05, 0.0)   # 栅格约 (2,20)，左室中部
cand4 = fe4._select_frontier(pose4)
chk("B4 窄门洞被识别为可达前沿并选出目标", cand4 is not None)
if cand4 is not None:
    gx, gy = fe4.world_to_grid(cand4['wx'], cand4['wy'])
    chk("B4b 门洞目标在 flood 可达域内（几何可达，不是幽灵前沿）",
        (gx, gy) in FE.flood_fill_reachable(g4, 2, 20, W, H)[0])

# ================================================================
# B5: 最小位移完成门槛
# ================================================================
def completion_once(complete, deferred=False, end=165.):
    fe = FE()
    fe.explore_start_time = _Stamp(0.0)
    fe.complete_no_frontier_time = 60.0
    fe.min_explore_time = 90.0
    fe.max_explore_time = 1200.0
    fe.max_displacement = .1
    fe._coverage = types.SimpleNamespace(stats=lambda: {'complete': complete})
    fe.no_frontier_since = None
    fe._update_completion_tracking(deferred, _Stamp(100.0))
    return fe._update_completion_tracking(deferred, _Stamp(end))

chk("B5a 小房间未覆盖完不得完成", completion_once(False) is None)
chk("B5b 小房间两遍覆盖且稳定65秒可完成", completion_once(True) == FE.FINISH_COMPLETE)
chk("B5c 冷却前沿仍待处理", completion_once(True, True) is None)
chk("B5d 稳定不足60秒不得完成", completion_once(True, end=150.) is None)
chk("B5e 超时覆盖不足报告失败", completion_once(False, end=1300.) == FE.FINISH_FAILED_TIMEOUT)
chk("B5f 超时仍有冷却前沿报告失败", completion_once(True, True, 1300.) == FE.FINISH_FAILED_TIMEOUT)

# ================================================================
# B6: 车位姿落在噪点障碍上，种子容错后端到端仍能选出前沿
# ================================================================
W, H = 60, 40
g6 = np.zeros((H, W), dtype=np.int8)
g6[:, 29:] = -1
g6[2, 2] = 100            # 车位姿栅格被误标障碍（车自身点/噪点）
fe6 = make_fe(g6)
pose6 = (2.5 * 0.05, 2.5 * 0.05, 0.0)    # 栅格 (2,2)
cand6 = fe6._select_frontier(pose6)
chk("B6a 车栅格为噪点障碍时仍选出前沿", cand6 is not None)
chk("B6b 诊断记录种子被就近移动", fe6.last_select_diag.get('seed_moved') is True)

# ================================================================
# B7: 安全——后退必须受控（v10.4.1：卡住允许短后退，但慢速/短距/有门控/次数封顶）
# ================================================================
with open(os.path.join(_HERE, "..", "src", "frontier_explorer_v10.py"),
          "r", encoding="utf-8") as fh:
    src = fh.read()
chk("B7a 含受控短后退 _back_up", "def _back_up(" in src)
chk("B7b 后退速度取负且慢速", "t.linear.x = -abs(speed)" in src)
chk("B7c 后退有 backup_decision 门控", "def backup_decision(" in src)
chk("B7d 后退距离0.20m、速度0.10 参数",
    "'~backup_dist', 0.20" in src and "'~backup_speed', 0.10" in src)

# ================================================================
# B8: backup_decision 纯逻辑（破局不退、封顶不退、标准前沿失败才退）
# ================================================================
chk("B8a 标准前沿首次失败(连续1) -> 后退",
    FE.backup_decision('frontier', 1, 0, 4) is True)
chk("B8b 破局点失败 -> 不后退",
    FE.backup_decision('breakout', 1, 0, 4) is False)
chk("B8c 后退次数已封顶 -> 不后退",
    FE.backup_decision('frontier', 2, 4, 4) is False)
chk("B8d 连续失败0 -> 不后退",
    FE.backup_decision('frontier', 0, 0, 4) is False)
chk("B8e 未封顶且连续失败3 -> 后退",
    FE.backup_decision('frontier', 3, 2, 4) is True)

print("\n==== %d/%d 通过 ====" % (passed, total))
sys.exit(0 if passed == total else 1)
