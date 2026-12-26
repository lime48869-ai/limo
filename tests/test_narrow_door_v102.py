# -*- coding: utf-8 -*-
"""v10.2 #39 单测：车体腐蚀可达性 + 三档窄门检测（frontier_explorer_v10）。

离线运行（无 roscore / 无硬件）：桩顶替 rospy/actionlib/消息包，直接加载
../src/frontier_explorer_v10.py，验证：
  1) build_safe_mask：开阔中心 safe、图边界按障碍非 safe、erode=0 退化为 free；
  2) 一道带口的墙，腐蚀半径 4 格(0.20m@0.05)下：
       净宽 0.30m(6格) 两侧 safe 域不连通（车进不去）；
       净宽 0.50m(10格) 连通（窄门可过）；
       净宽 0.70m(14格) 连通（正常）；
  3) 不加 safe 掩码（裸 free）时 0.30m 口也连通——证明"腐蚀"才是与车宽一致的判据；
  4) classify_opening 三档边界；
  5) estimate_opening_width 在门洞处给出门宽（取两轴较小）；
  6) _classify_unreachable_cluster：0.30m 口墙后簇 -> 记录 too_small；
     完全封死（无口厚墙）-> 不记录（不是窄门问题）；
  7) _record_opening 按 0.6m 去重；
  8) inset/seed/cluster 传 safe 掩码不崩且目标落在 safe 内。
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
           "is_shutdown", "on_shutdown", "wait_for_service", "ServiceProxy", "Timer"]:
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
_pkg("actionlib_msgs.msg", GoalStatus=_Any)
_pkg("std_msgs")
_pkg("std_msgs.msg", String=_Any, Float32=_Any)
_pkg("nav_msgs")
_pkg("nav_msgs.msg", OccupancyGrid=_Any, Odometry=_Any)
_pkg("sensor_msgs")
_pkg("sensor_msgs.msg", LaserScan=_Any)

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "fev10_door", os.path.join(_HERE, "..", "src", "frontier_explorer_v10.py"))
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


RES = 0.05
R = 4  # ceil((0.125+0.03)/0.05)=4 格 = 0.20m


def wall_map(W, H, wy, gap_cells, gap0=None):
    """全 free，中间一道横墙(行 wy=100)，墙上开 gap_cells 格宽的口（居中）。"""
    g = np.zeros((H, W), dtype=np.int8)
    g[wy, :] = 100
    if gap_cells > 0:
        if gap0 is None:
            gap0 = (W - gap_cells) // 2
        g[wy, gap0:gap0 + gap_cells] = 0
    return g, gap0


def safe_reach(g, W, H, sx, sy):
    safe = FE.build_safe_mask(g, W, H, R)
    reach, dist = FE.flood_fill_reachable(g, sx, sy, W, H, safe)
    return safe, reach, dist


# T1 build_safe_mask 基本性质
W, H, wy = 31, 31, 15
open_g, _ = wall_map(W, H, wy, W)          # 墙也全开口 => 全 free
safe0 = FE.build_safe_mask(open_g, W, H, R)
chk("全 free 开阔中心格 safe", bool(safe0[H // 2, W // 2]))
chk("图边界格按障碍处理为非 safe（边缘保守）", not bool(safe0[0, W // 2]))
free_only = FE.build_safe_mask(open_g, W, H, 0)
chk("erode_cells=0 退化为 free 掩码", bool(np.array_equal(free_only, (open_g == 0))))

# T2 三档开口连通性（车起点在墙上方中央，目标看墙下方中央是否可达）
sx, sy = W // 2, 6
target = (W // 2, H - 6)
res_cases = [
    (6, False, "0.30m 窄口(<0.40) 腐蚀后不可达"),     # 0.30m 太窄
    (10, True, "0.50m 窄门(0.40~0.68) 腐蚀后可达"),   # 0.50m 可过
    (14, True, "0.70m 正常门(>=0.68) 腐蚀后可达"),    # 0.70m 正常
]
for gap_cells, expect, name in res_cases:
    g, gap0 = wall_map(W, H, wy, gap_cells)
    safe, reach, _ = safe_reach(g, W, H, sx, sy)
    chk(name, (target in reach) == expect)

# T3 裸 free（不加腐蚀掩码）0.30m 口也连通，证明腐蚀是车宽一致判据的关键
g6, _ = wall_map(W, H, wy, 6)
reach_raw, _ = FE.flood_fill_reachable(g6, sx, sy, W, H)
chk("裸 free flood 0.30m 口也连通（旧逻辑会误判可达 -> 车在门口徘徊）", target in reach_raw)
safe6, reach6, _ = safe_reach(g6, W, H, sx, sy)
chk("加车体腐蚀后 0.30m 口不连通（与 move_base footprint 一致）", target not in reach6)

# T4 classify_opening 三档边界
chk("0.29 -> too_small", FE.classify_opening(0.29) == 'too_small')
chk("0.40 边界 -> narrow", FE.classify_opening(0.40) == 'narrow')
chk("0.49 -> narrow", FE.classify_opening(0.49) == 'narrow')
chk("0.499 -> narrow", FE.classify_opening(0.499) == 'narrow')
chk("0.50 边界 -> narrow", FE.classify_opening(0.50) == 'narrow')
chk("0.90 -> normal", FE.classify_opening(0.90) == 'normal')

# T5 estimate_opening_width 在墙行开口处给出门宽（沿墙 x 方向被夹）
for gap_cells, expect_m in [(6, 0.30), (10, 0.50), (14, 0.70)]:
    g, gap0 = wall_map(W, H, wy, gap_cells)
    cx = gap0 + gap_cells // 2
    w = FE.estimate_opening_width(g, cx, wy, RES)
    chk("门宽估计 净宽%.2fm（格口中央）" % expect_m, abs(w - expect_m) < 1e-6)

# ---- 裸实例（不跑 __init__/ROS），用于实例方法 ----
fe = object.__new__(FE)
fe.door_enter_min = 0.40
fe.door_narrow_max = 0.68
fe.unentered_openings = []
fe.map_info = types.SimpleNamespace(
    resolution=RES,
    origin=types.SimpleNamespace(position=types.SimpleNamespace(x=0.0, y=0.0)))


fe.grid_to_world = lambda gx, gy: ((gx + 0.5) * RES, (gy + 0.5) * RES)

# T6 _classify_unreachable_cluster：0.30m 口，墙后簇应判 too_small 并记录
g6, gap0_6 = wall_map(W, H, wy, 6)
safe6, reach_up, _ = safe_reach(g6, W, H, sx, sy)
# 墙后（下方）口内列的前沿 free 格
cx6 = gap0_6 + 3
cells_behind = [(cx6, wy + 2), (cx6 - 1, wy + 2), (cx6 + 1, wy + 2)]
diag = {'n_too_small': 0, 'n_narrow': 0}
fe._classify_unreachable_cluster(g6, cells_behind, reach_up, RES, diag)
chk("0.30m 口墙后簇判为 too_small", diag['n_too_small'] == 1)
chk("0.30m 口记录 1 处未进入门口", len(fe.unentered_openings) == 1)
if fe.unentered_openings:
    rec = fe.unentered_openings[0]
    chk("记录门宽≈0.30m、档位 too_small",
        abs(rec['width'] - 0.30) < 1e-6 and rec['cls'] == 'too_small')

# T6b 完全封死（无口厚墙）：裸 free 也到不了 reachable -> 不记录
g_sealed, _ = wall_map(W, H, wy, 0)
safe_s, reach_s, _ = safe_reach(g_sealed, W, H, sx, sy)
before = len(fe.unentered_openings)
diag2 = {'n_too_small': 0, 'n_narrow': 0}
fe._classify_unreachable_cluster(g_sealed, [(sx, wy + 2)], reach_s, RES, diag2)
chk("封死厚墙后簇不记录为窄门（裸free也不连通）",
    len(fe.unentered_openings) == before and diag2['n_too_small'] == 0)

# T6c 0.50m 口：墙后簇本就 safe 可达，不应出现在不可达分支（用不可达簇分类时
#      若人为把墙后簇+可达域传入，瓶颈 0.50 应判 narrow 而非 too_small）
g10, gap0_10 = wall_map(W, H, wy, 10)
safe10, reach10, _ = safe_reach(g10, W, H, sx, sy)
chk("0.50m 口墙下方中央已 safe 可达（窄门可穿越）", target in reach10)

# T7 _record_opening 0.6m 去重
fe.unentered_openings = []
fe._record_opening(1.0, 1.0, 0.30, 'too_small')
fe._record_opening(1.2, 1.05, 0.31, 'too_small')   # 距首点 ~0.21m，应去重
fe._record_opening(3.0, 3.0, 0.30, 'too_small')    # 远处，应新增
chk("窄门记录按 0.6m 去重（3 次报点 -> 2 处）", len(fe.unentered_openings) == 2)

# T8 inset/seed/cluster 传 safe 掩码：开阔地目标落在 safe 内
g_big = np.full((21, 21), -1, dtype=np.int8)
g_big[2:19, 2:19] = 0          # 大块 free 房间，四周 unknown
safe_big = FE.build_safe_mask(g_big, 21, 21, R)
seed_x, seed_y, moved = FE.nearest_free_seed(g_big, 10, 10, 21, 21, 6, safe_big)
chk("safe 种子就近找到且本身 safe",
    seed_x is not None and bool(safe_big[seed_y, seed_x]))
reach_b, dist_b = FE.flood_fill_reachable(g_big, seed_x, seed_y, 21, 21, safe_big)
clusters = FE.detect_frontiers(g_big, 21, 21, min_size=3)
got_safe_goal = False
if clusters:
    cells = max(clusters, key=lambda c: c['size'])['cells']
    goal = FE.cluster_reachable_goal(g_big, cells, reach_b, dist_b, RES, 0.45)
    got_safe_goal = goal is not None and goal in reach_b and bool(safe_big[goal[1], goal[0]])
chk("内缩/回退选点在传 safe 掩码后落在 safe 可达域", got_safe_goal)

print("\n==== %d/%d 通过 ====" % (passed, total))
sys.exit(0 if passed == total else 1)
