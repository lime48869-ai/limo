# -*- coding: utf-8 -*-
"""v8.6 单测：自主完成判据 = 运行足够久 + 地图长期停滞 + 全局无"有效可达开口"。
关键回归：车被困在桌椅阵时会停滞+连续目标失败，但只要仍有具规模的可达开口，
就是"被困"而非"建完"，绝不允许收尾（v8.4 曾因此误停）。"""
import sys, types
import numpy as np

# ---- 可控假时钟 ----
NOW = [0.0]
class Stamp:
    def __init__(s, t=None): s.t = NOW[0] if t is None else float(t)
    def to_sec(s): return s.t
    def __sub__(s, o): return Stamp(s.t - o.t)
    @staticmethod
    def now(): return Stamp()

rospy = types.ModuleType("rospy")
class _Any:
    def __init__(s, *a, **k): pass
rospy.init_node = lambda *a, **k: None
rospy.Publisher = lambda *a, **k: types.SimpleNamespace(publish=lambda t: None)
rospy.Subscriber = lambda *a, **k: None
rospy.Rate = lambda h: types.SimpleNamespace(sleep=lambda: None)
rospy.Time = Stamp
rospy.get_param = lambda n, d=None: d
rospy.loginfo = rospy.logwarn = rospy.logerr = lambda *a, **k: None
rospy.loginfo_throttle = rospy.logwarn_throttle = lambda *a, **k: None
sys.modules["rospy"] = rospy
for mod in ["nav_msgs", "nav_msgs.msg", "sensor_msgs", "sensor_msgs.msg",
            "geometry_msgs", "geometry_msgs.msg", "std_msgs", "std_msgs.msg"]:
    sys.modules[mod] = types.ModuleType(mod)
sys.modules["nav_msgs.msg"].OccupancyGrid = _Any
sys.modules["nav_msgs.msg"].Odometry = _Any
sys.modules["sensor_msgs.msg"].LaserScan = _Any
sys.modules["geometry_msgs.msg"].Twist = _Any
class _Msg:
    def __init__(s, data=None): s.data = data
sys.modules["std_msgs.msg"].String = _Msg
sys.modules["std_msgs.msg"].Float32 = _Msg

import importlib.util, os
_FE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "frontier_explorer.py")
spec = importlib.util.spec_from_file_location("fe", _FE)
fe = importlib.util.module_from_spec(spec); spec.loader.exec_module(fe)

passed = 0; total = 0
def chk(n, c, e=""):
    global passed, total; total += 1
    if c: passed += 1; print(f"[PASS] {n} {e}")
    else: print(f"[FAIL] {n} {e}")

def robot():
    buf = {'status': []}
    def mkpub(topic, cls, **k):
        if topic == '/exploration_status':
            return types.SimpleNamespace(publish=lambda m: buf['status'].append(m.data))
        return types.SimpleNamespace(publish=lambda m: None)
    fe.rospy.Publisher = mkpub
    r = fe.FrontierExplorerV7()
    r.status = buf['status']
    r._stop = lambda: None
    return r

def set_map(r, known):
    g = np.full((40, 40), -1, dtype=np.int8)
    g.reshape(-1)[:known] = 0
    r.map = g
    r.map_info = types.SimpleNamespace(resolution=0.05, height=40, width=40,
                                      origin=types.SimpleNamespace(position=types.SimpleNamespace(x=0., y=0.)))

def setup_fronts(r, fronts, free_ratio=0.9):
    """fronts: [{'size': 栅格数, 'reach': 是否可达}]；分辨率0.05下有效开口需 size≥16(0.8m)。"""
    r._update_reachability = lambda *a: None
    r._travel_point = lambda f: (f.get('x', 0.0), f.get('y', 0.0))
    r._free_ratio = lambda x, y: free_ratio
    r._frontier_reachable = lambda f: bool(f.get('reach', True))
    r._detect_frontiers = lambda: [dict(f) for f in fronts]

def tick(r, t, known=None):
    NOW[0] = float(t)
    if known is not None: set_map(r, known)
    sampled = r._update_map_growth()
    r._check_stall_complete()
    return sampled

BIG = 40   # 2.0m 连续边界 = 有效开口
SMALL = 5  # 0.25m 碎边 = 无效

# T1 运行不足 min_explore_time(90s)：即使停滞+连续失败也不完成（防开局误判）
NOW[0] = 0.0; r = robot(); setup_fronts(r, [])
tick(r, 5, known=500)
for _ in range(3): r._record_goal_outcome(False)
tick(r, 80, known=500)
chk("运行不足90s不因停滞完成", not r.finished)

# T2 地图持续显著增长：last_growth_time 不断刷新，不完成
NOW[0] = 0.0; r = robot(); setup_fronts(r, [{'size': BIG}])
tick(r, 5, known=500)
for k, t in zip(range(520, 1400, 220), [10, 15, 20, 25]):
    tick(r, t, known=k)
for _ in range(3): r._record_goal_outcome(False)
tick(r, 100, known=1400)
chk("地图持续增长时不完成", not r.finished)

# T3【核心回归】停滞70s + 连续3目标失败，但仍有2个大尺寸可达开口 -> 必须不完成（v8.4误停场景）
NOW[0] = 0.0; r = robot(); setup_fronts(r, [{'size': BIG}, {'size': BIG}])
tick(r, 5, known=1200)
tick(r, 50, known=1200)
for _ in range(3): r._record_goal_outcome(False)
tick(r, 95, known=1200)
tick(r, 120, known=1205)   # 停滞>60s、连续3失败，但有效开口还在
chk("被困(停滞+连败)但仍有有效开口->不完成", not r.finished)

# T4 停滞 + 连续失败，只剩碎边(size<0.8m) -> 真建完，完成
NOW[0] = 0.0; r = robot(); setup_fronts(r, [{'size': SMALL}, {'size': 8}])
tick(r, 5, known=1200); tick(r, 50, known=1200)
for _ in range(3): r._record_goal_outcome(False)
tick(r, 95, known=1200); tick(r, 120, known=1205)
chk("停滞且仅剩碎边->完成", r.finished and r.state == 'COMPLETE' and 'COMPLETE' in r.status)

# T5 停滞 + 大开口但导航点邻域进不去(free_ratio低,桌底/贴墙) -> 不算有效开口，完成
NOW[0] = 0.0; r = robot(); setup_fronts(r, [{'size': BIG}], free_ratio=0.1)
tick(r, 5, known=1200); tick(r, 50, known=1200)
for _ in range(3): r._record_goal_outcome(False)
tick(r, 95, known=1200); tick(r, 120, known=1205)
chk("大边界但无法站人(桌底/贴墙)->完成", r.finished and r.state == 'COMPLETE')

# T6 停滞 + 大开口但不可达(障碍背后封闭未知区) -> 完成
NOW[0] = 0.0; r = robot(); setup_fronts(r, [{'size': BIG, 'reach': False}])
tick(r, 5, known=1200); tick(r, 50, known=1200)
tick(r, 95, known=1200); tick(r, 120, known=1205)
chk("大边界但不可达->完成", r.finished and r.state == 'COMPLETE')

# T7 停滞但近期有成功到达 且 有有效开口 -> 不完成，给新区域机会
NOW[0] = 0.0; r = robot(); setup_fronts(r, [{'size': BIG}])
tick(r, 5, known=800)
r._record_goal_outcome(False); r._record_goal_outcome(False); r._record_goal_outcome(True)
tick(r, 95, known=800); tick(r, 170, known=800)
chk("停滞但有有效开口->不完成", not r.finished)

# T8 增量阈值：小增量(原地打转)不刷新增长时刻；大增量(进入新区域)刷新
NOW[0] = 0.0; r = robot(); setup_fronts(r, [])
tick(r, 5, known=1000)
NOW[0] = 10; set_map(r, 1005)   # +5格：<200且<1% -> 不算增长
r._update_map_growth()
chk("小增量不刷新增长时刻(原地打转不算探索)", r.last_growth_time.to_sec() == 0.0)
NOW[0] = 15; set_map(r, 1300)   # +295格>200 -> 算增长
r._update_map_growth()
chk("大增量刷新增长时刻(进入新区域)", r.last_growth_time.to_sec() == 15.0)

# T9 被困但未达最大探索时长 -> 不完成（继续脱困/换区）
NOW[0] = 0.0; r = robot(); setup_fronts(r, [{'size': BIG}]); r.max_explore_time = 1200.0
tick(r, 5, known=1200)
for _ in range(4): r._record_goal_outcome(False)
tick(r, 200, known=1205)        # 停滞~195s，但 t_run200<1200
chk("被困且未达最大时长->继续不完成", not r.finished)

# T10 兜底：达最大探索时长且持续2倍停滞仍打不开(幽灵前沿/彻底困死) -> 收尾(标注可能未完整)
NOW[0] = 0.0; r = robot(); setup_fronts(r, [{'size': BIG}]); r.max_explore_time = 120.0
tick(r, 5, known=1200)
for _ in range(6): r._record_goal_outcome(False)
tick(r, 200, known=1205)        # t_run200≥120 且 stall≈195≥120
chk("达最大时长且长期停滞->兜底收尾", r.finished and r.state == 'COMPLETE')

# T11 完成幂等：完成后再调判定不重复收尾
nstatus = len(r.status)
r._check_stall_complete()
chk("完成判定幂等", len(r.status) == nstatus)

print(f"\n==== {passed}/{total} 通过 ====")
sys.exit(0 if passed == total else 1)
