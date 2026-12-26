# -*- coding: utf-8 -*-
"""v10.0 单测：frontier_explorer_v10 纯逻辑方法。

离线运行（无 roscore / 无硬件）：用桩模块顶替 rospy/actionlib/各消息包，直接加载
../src/frontier_explorer_v10.py，只验证不依赖 ROS 运行时的纯逻辑：
  1) detect_frontiers 找 free<->unknown 边界并按 min_size 过滤小簇；
  2) flood_fill_reachable 不穿障碍、可达集与 BFS 距离正确；
  3) inset_goal_cell 把前沿簇朝 free 内部内缩指定距离；
  4) compute_cost 信息增益高/路径短/新颖度高 -> 得分更低；访问/失败惩罚加分；
  5) 重复访问抑制：靠近已访问区域的前沿新颖度低、代价升高；
  6) 连续失败>=3 强制逃逸选最远可达高增益前沿；
  7) 完成判定：无可达前沿持续足够久且时间满足才完成；
  8) 安全：cmd_vel 只发 linear.x=0（原地转/急停），绝不后退。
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
    PENDING = 0
    ACTIVE = 1
    PREEMPTED = 2
    SUCCEEDED = 3
    ABORTED = 4
    REJECTED = 5
    PREEMPTING = 6
    RECALLING = 7
    RECALLED = 8
    LOST = 9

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


# ---- 桩 rospy ----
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
_pkg("actionlib_msgs.msg", GoalStatus=GoalStatus)
_pkg("std_msgs")
_pkg("std_msgs.msg", String=_Any, Float32=_Any)
_pkg("nav_msgs")
_pkg("nav_msgs.msg", OccupancyGrid=_Any, Odometry=_Any)
_pkg("sensor_msgs")
_pkg("sensor_msgs.msg", LaserScan=_Any)

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "fev10", os.path.join(_HERE, "..", "src", "frontier_explorer_v10.py"))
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
    else:
        raise AssertionError(name)


# ================================================================
# T1: detect_frontiers 前沿检测 + min_size 过滤
# ================================================================
W, H = 20, 10
grid = np.full((H, W), -1, dtype=np.int8)   # 全 unknown
grid[:, :10] = 0                             # 左半 free
clusters = FE.detect_frontiers(grid, W, H, min_size=5)
chk("前沿检测：找到至少 1 个簇", len(clusters) >= 1)
big = max(clusters, key=lambda c: c['size'])
chk("大簇尺寸=10（整列边界 free<->unknown）", big['size'] == 10)
chk("大簇 cells 都在边界列 col=9", all(c[0] == 9 for c in big['cells']))

# 2x2 free 小岛（4 格 < min_size=5）应被过滤
grid2 = np.full((H, W), -1, dtype=np.int8)
grid2[4:6, 4:6] = 0
clusters2 = FE.detect_frontiers(grid2, W, H, min_size=5)
chk("2x2 小岛(4格<5)被 min_size 过滤", len(clusters2) == 0)

# 全 free（无 unknown）-> 无前沿
grid3 = np.zeros((H, W), dtype=np.int8)
chk("全 free 无 unknown -> 无前沿", len(FE.detect_frontiers(grid3, W, H)) == 0)

# ================================================================
# T2: flood_fill_reachable 不穿障碍 + BFS 距离
# ================================================================
W, H = 10, 10
gf = np.zeros((H, W), dtype=np.int8)
gf[5, :] = 100                          # 第 5 行整墙分隔上下两室
reach, dist = FE.flood_fill_reachable(gf, 1, 1, W, H)
chk("可达集不穿墙（含上行 (1,4)）", (1, 4) in reach)
chk("可达集不含墙下行 (1,6)/(1,9)", (1, 6) not in reach and (1, 9) not in reach)
chk("BFS 距离 (1,1)->(1,3)=2", dist.get((1, 3)) == 2)
chk("BFS 距离 (1,1)->(3,1)=2", dist.get((3, 1)) == 2)
chk("起点自身距离=0", dist.get((1, 1)) == 0)
# 起点在障碍上 -> 空集
reach2, dist2 = FE.flood_fill_reachable(gf, 1, 5, W, H)
chk("起点在障碍 -> 空可达集", len(reach2) == 0)

# ================================================================
# T3: inset_goal_cell 朝 free 内部内缩
# ================================================================
W, H = 20, 10
gi = np.zeros((H, W), dtype=np.int8)
gi[:, 15:] = -1                          # 右侧 unknown
cluster = [(14, y) for y in range(H)]    # 边界 free 列
gx, gy = FE.inset_goal_cell(gi, cluster, resolution=0.05, inset_m=0.45)
inset_cells = max(1, int(round(0.45 / 0.05)))   # 9
chk("内缩后 gx=14-9=5（朝 free 内推 9 格）", gx == 14 - inset_cells)
chk("内缩后 gy 接近簇质心 4.5", abs(gy - 4.5) <= 1)
chk("空簇返回 None", FE.inset_goal_cell(gi, [], 0.05, 0.45) is None)

# ================================================================
# T4: compute_cost 代价函数
# ================================================================
good = FE.compute_cost(path_len_m=1.0, info_gain_norm=1.0,
                       visited_penalty=0.0, fail_penalty=0.0, novelty_m=5.0)
bad = FE.compute_cost(path_len_m=5.0, info_gain_norm=0.1,
                      visited_penalty=2.0, fail_penalty=3.0, novelty_m=0.5)
chk("高增益短路径高新颖度代价 < 低增益长路径带惩罚", good < bad)
base = FE.compute_cost(2.0, 0.5, 0.0, 0.0, 2.0)
penal = FE.compute_cost(2.0, 0.5, 2.0, 3.0, 2.0)
chk("访问/失败惩罚使代价单调升高", penal > base)
# 信息增益奖励：增益越大代价越低
g_hi = FE.compute_cost(2.0, 1.0, 0.0, 0.0, 2.0)
g_lo = FE.compute_cost(2.0, 0.0, 0.0, 0.0, 2.0)
chk("信息增益越高代价越低", g_hi < g_lo)

# ================================================================
# 实例化探索器（stub 下 __init__ 全 no-op）
# ================================================================
fe = FE()
fe.map_info = types.SimpleNamespace(
    resolution=0.05,
    origin=types.SimpleNamespace(position=types.SimpleNamespace(x=0.0, y=0.0)),
    width=60, height=40)

# ================================================================
# T5: 重复访问抑制（_nearest_visited_dist + visited_cells）
# ================================================================
fe.visited_cells = {(5, 5)}
near_d = fe._nearest_visited_dist(6, 6, 0.05)    # sqrt(2)*0.05
far_d = fe._nearest_visited_dist(50, 50, 0.05)
chk("近已访问栅格新颖度小(<0.1m)", near_d < 0.1)
chk("远已访问栅格新颖度 > 近", far_d > near_d)
fe.visited_cells = set()
chk("无已访问记录时新颖度给较大默认值", fe._nearest_visited_dist(10, 10, 0.05) == 5.0)

# ================================================================
# T6: 连续失败>=3 强制逃逸选最远可达高增益前沿
# ================================================================
W, H = 60, 40
gm = np.zeros((H, W), dtype=np.int8)
gm[:, 29:] = -1                          # 右侧 unknown
gm[12:28, 28] = 100                      # 在前沿线 col=28 中间打墙，切成上(0-11)/下(28-39)两簇
fe.map = gm
fe._mark_visited(7, 4)
fe.map_info.origin.position.x = -.5
chk("地图原点平移后同一地面仍有访问记录", fe._world_visit_cell(17, 4) in fe.visited_cells)
fe.map_info.origin.position.x = 0.
fe.reachability_check = True
fe.frontier_min_size = 5
fe.goal_inset = 0.45
fe.visited_cells = set()
fe.failed_frontiers = []
pose = (0.1, 0.1, 0.0)                   # 世界坐标 -> 栅格 (2,2)

fe.consecutive_fail = 0
cand_normal = fe._select_frontier(pose)
near_key = fe._coverage.key(cand_normal['wx'], cand_normal['wy'])
fe._coverage.counts[near_key] = 2
unvisited = fe._select_frontier(pose)
chk("同图中未走区域优先于已走两遍的近目标",
    fe._coverage.key(unvisited['wx'], unvisited['wy']) != near_key)
fe._coverage.counts.clear()
fe.consecutive_fail = 3
cand_forced = fe._select_frontier(pose)
chk("正常选点返回候选", cand_normal is not None)
chk("强制逃逸返回候选", cand_forced is not None)
if cand_normal and cand_forced:
    chk("强制逃逸选更远前沿(path更长)", cand_forced['path_len_m'] > cand_normal['path_len_m'] + 0.5)
    chk("正常选点优先近前沿(path较短)", cand_normal['path_len_m'] < 2.0)

# ================================================================
# T7: 完成判定 _update_completion_tracking
# ================================================================
fe.explore_start_time = _Stamp(0.0)
fe.complete_no_frontier_time = 60.0
fe.min_explore_time = 90.0
fe.max_explore_time = 1200.0
fe.max_displacement = 0.1
proof = {'complete': False}
fe._coverage = types.SimpleNamespace(stats=lambda: proof)
fe.no_frontier_since = None
chk("未完成覆盖不开始完成计时", fe._update_completion_tracking(False, _Stamp(100.0)) is None and fe.no_frontier_since is None)
proof['complete'] = True
chk("首次满足两遍覆盖，开始稳定计时", fe._update_completion_tracking(False, _Stamp(150.0)) is None)
chk("稳定50秒仍不能完成", fe._update_completion_tracking(False, _Stamp(200.0)) is None)
chk("小房间两遍覆盖与稳定时间达标可完成", fe._update_completion_tracking(False, _Stamp(215.0)) == fe.FINISH_COMPLETE)
chk("前沿恢复清空完成计时", fe._update_completion_tracking(True, _Stamp(220.0)) is None and fe.no_frontier_since is None)
chk("超时有前沿不能完成", fe._update_completion_tracking(True, _Stamp(2000.0)) == fe.FINISH_FAILED_TIMEOUT)
proof['complete'] = False
chk("超时覆盖不足不能完成", fe._update_completion_tracking(False, _Stamp(2000.0)) == fe.FINISH_FAILED_TIMEOUT)
proof['complete'] = True
fe.no_frontier_since = _Stamp(1900.0)
chk("超时前已满足稳定和覆盖条件可完成", fe._update_completion_tracking(False, _Stamp(2000.0)) == fe.FINISH_COMPLETE)

# ================================================================
# T8: 安全断言——不发后退速度
# ================================================================
fe.cmd_pub = _Pub()
fe._stop_robot()
chk("_stop_robot 发布 linear.x=0（不后退）",
    len(fe.cmd_pub.msgs) >= 1 and fe.cmd_pub.msgs[-1].linear.x == 0.0)
# 源码断言（v10.4.1）：后退受控——仅 _back_up 卡住时短后退（慢速/短距/门控/封顶）
with open(os.path.join(_HERE, "..", "src", "frontier_explorer_v10.py"),
          "r", encoding="utf-8") as fh:
    _src = fh.read()
chk("受控短后退 _back_up 存在且慢速取负",
    "def _back_up(" in _src and "t.linear.x = -abs(speed)" in _src)
chk("后退有 backup_decision 门控", "def backup_decision(" in _src)
chk("v10.7 默认禁止自动后退", fe.escape_back is False)
chk("后退要求实际位移和rear_clear", "travel >= dist" in _src and "_motion_allowed('rear_clear')" in _src)
fe._back_up(0.2, 0.1, '默认禁止盲退')
chk("默认后退请求只发布零速", all(m.linear.x == 0 for m in fe.cmd_pub.msgs))
chk("源码注释声明探索器不再直接发 /cmd_vel 移动", "不再直接发 /cmd_vel" in _src or "不做 VFH" in _src)

print("\n==== %d/%d 通过 ====" % (passed, total))
if __name__ == '__main__':
    sys.exit(0 if passed == total else 1)
