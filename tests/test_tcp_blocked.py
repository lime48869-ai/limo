# -*- coding: utf-8 -*-
"""v10.4.3 单测：tcp_control_server 订阅急停 BLOCKED —— 导航/巡检无限循环的根治闭环。

覆盖：
  _safety_status_cb：仅导航/巡检期间 BLOCKED 才置位并 cancel；建图态/非BLOCKED 不介入。
  _send_goal_and_wait：BLOCKED 快速返回、成功、超时三种结果（fake move_base，无 roscore/硬件）。
"""
import sys, types, importlib.util, os

# ---------- mock rospy / actionlib ----------
rospy = types.ModuleType("rospy")
rospy.init_node = lambda *a, **k: None
class _Pub:
    def publish(self, *a, **k): return None
rospy.Publisher = lambda *a, **k: _Pub()
rospy.Subscriber = lambda *a, **k: None
rospy.get_param = lambda n, d=None: d
rospy.Rate = lambda hz: types.SimpleNamespace(sleep=lambda: None)
rospy.Duration = lambda x: x
class _Time:
    def __init__(self, t=0.0): self.t = t
    @staticmethod
    def now(): return _Time(0.0)
rospy.Time = _Time
for _l in ("loginfo", "logwarn", "logerr", "logdebug"):
    setattr(rospy, _l, lambda *a, **k: None)
rospy.is_shutdown = lambda: False
rospy.Timer = lambda *a, **k: None
rospy.on_shutdown = lambda f: None
class _ROSIE(Exception): pass
rospy.ROSInterruptException = _ROSIE
sys.modules["rospy"] = rospy

actionlib = types.ModuleType("actionlib")
actionlib.SimpleActionClient = lambda *a, **k: types.SimpleNamespace()
sys.modules["actionlib"] = actionlib

def _mod(name):
    m = types.ModuleType(name); sys.modules[name] = m; return m

_gm = _mod("geometry_msgs"); _gmmsg = _mod("geometry_msgs.msg")
class Twist:
    def __init__(self):
        self.linear = types.SimpleNamespace(x=0.0); self.angular = types.SimpleNamespace(z=0.0)
class PoseWithCovarianceStamped: pass
_gmmsg.Twist = Twist; _gmmsg.PoseWithCovarianceStamped = PoseWithCovarianceStamped

_mb = _mod("move_base"); _mbmsg = _mod("move_base_msgs.msg")
class MoveBaseAction: pass
class MoveBaseGoal:
    def __init__(self):
        self.target_pose = types.SimpleNamespace(
            header=types.SimpleNamespace(),
            pose=types.SimpleNamespace(position=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
                                      orientation=types.SimpleNamespace()))
_mbmsg.MoveBaseAction = MoveBaseAction; _mbmsg.MoveBaseGoal = MoveBaseGoal

_al = _mod("actionlib_msgs"); _almsg = _mod("actionlib_msgs.msg")
class GoalStatus:
    PENDING = 0; ACTIVE = 1; PREEMPTED = 2; SUCCEEDED = 3; ABORTED = 4
    REJECTED = 5; PREEMPTING = 6; RECALLING = 7; RECALLED = 8; LOST = 9
_almsg.GoalStatus = GoalStatus

_sm = _mod("std_msgs"); _smmsg = _mod("std_msgs.msg")
class String:
    def __init__(self, data=""): self.data = data
class Float32:
    def __init__(self, data=0.0): self.data = data
_smmsg.String = String; _smmsg.Float32 = Float32

_sn = _mod("sensor_msgs"); _snmsg = _mod("sensor_msgs.msg")
class LaserScan: pass
_snmsg.LaserScan = LaserScan
# v10.8.10: 桥新增 from nav_msgs.msg import OccupancyGrid（激光 vs 地图一致性校验）
_nm = _mod("nav_msgs"); _nmmsg = _mod("nav_msgs.msg")
class OccupancyGrid: pass
_nmmsg.OccupancyGrid = OccupancyGrid
# apriltag_ros / std_srvs / limo_base / limo_home_guard 刻意不 mock -> import 走 except 降级

# ---------- 导入被测节点 ----------
_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "tcp_control_server.py")
_spec = importlib.util.spec_from_file_location("tcp_control_server", _SRC)
tcp = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(tcp)

node = tcp.TcpControlServer()
# Healthy live pose is assumed here; loss is independently tested in v108.
node._pose_fresh = lambda: True
node._health_ok = lambda: True
node._recover_obstacle = lambda: False

# ---------- fakes ----------
class FakeMB:
    def __init__(self, mode="succeed", set_blocked_at=None):
        self.mode = mode; self.set_blocked_at = set_blocked_at
        self.waits = 0; self.cancel_one = 0; self.cancel_all = 0; self.sent = 0
    def send_goal(self, g): self.sent += 1
    def wait_for_result(self, dur):
        self.waits += 1
        if self.set_blocked_at is not None and self.waits >= self.set_blocked_at:
            node._nav_blocked.set()
        return self.mode == "succeed"
    def cancel_goal(self): self.cancel_one += 1
    def cancel_all_goals(self): self.cancel_all += 1
    def get_state(self): return GoalStatus.SUCCEEDED

passed = 0; total = 0
def chk(name, cond, extra=""):
    global passed, total; total += 1
    if cond: passed += 1; print("[PASS] %s %s" % (name, extra))
    else: print("[FAIL] %s %s" % (name, extra))

def msg(data): return types.SimpleNamespace(data=data)


def fresh_task():
    """v10.7.0：模拟 admission 已为该任务清过停止锁存。

    旧测试只清 _nav_blocked，但 v10.7.0 的 _cancelled() 还看 stop_event /
    patrol_stop_event（stop_motion 会置位）。不重置就等于"用户已停止"，
    任何导航都应立刻返回取消 —— 那正是新契约要保证的行为。
    """
    node._nav_blocked.clear()
    node._obstacle_blocked = False
    node.stop_event.clear()
    node.patrol_stop_event.clear()

# ---- 回调：建图态不介入 ----
node.nav_busy = False; node.patrol_active = False; node._nav_blocked.clear()
node.move_base_client = FakeMB("never")
node._safety_status_cb(msg("BLOCKED: 同方向脱困失败"))
chk("建图态 BLOCKED 不置位(由frontier处理)", not node._nav_blocked.is_set())
chk("建图态 BLOCKED 不 cancel", node.move_base_client.cancel_all == 0)

# ---- 回调：非 BLOCKED 不介入 ----
fresh_task()
node._safety_status_cb(msg("OK"))
chk("非BLOCKED 消息不置位", not node._nav_blocked.is_set())

# ---- 回调：导航态 BLOCKED 置位+cancel ----
node.nav_busy = True; fresh_task()
node.move_base_client = FakeMB("never")
node._safety_status_cb(msg("BLOCKED"))
chk("导航态 BLOCKED 可恢复且不取消任务", node._obstacle_blocked and not node._nav_blocked.is_set())
chk("导航态 BLOCKED cancel_all_goals", node.move_base_client.cancel_all == 1)

# ---- 回调：巡检态 BLOCKED 置位+cancel ----
node.nav_busy = False; node.patrol_active = True; fresh_task()
node.move_base_client = FakeMB("never")
node._safety_status_cb(msg("BLOCKED"))
chk("巡检态 BLOCKED 可恢复且不取消任务", node._obstacle_blocked and not node._nav_blocked.is_set())
chk("巡检态 BLOCKED cancel_all_goals", node.move_base_client.cancel_all == 1)
node.patrol_active = False

# ---- 停止锁存：不得再发任何目标 ----
fresh_task()
node.stop_event.set()
node.move_base_client = FakeMB("succeed")
ok, m = node._send_goal_and_wait(1.0, 0.0, 0.0)
chk("停止锁存后不发目标", (not ok) and node.move_base_client.sent == 0, m)

# ---- 等待：成功 ----
fresh_task()
node.move_base_client = FakeMB("succeed")
ok, m = node._send_goal_and_wait(1.0, 0.0, 0.0)
chk("goal 成功返回 arrived", ok and m == "arrived")

# ---- 等待：BLOCKED 中断（第2次 wait 时置位）----
fresh_task()
node.move_base_client = FakeMB("never", set_blocked_at=2)
ok, m = node._send_goal_and_wait(1.0, 0.0, 0.0, timeout=30)
chk("BLOCKED 快速返回(不等到超时)", not ok and m == "BLOCKED", "waits=%d" % node.move_base_client.waits)
chk("BLOCKED 时 cancel_goal", node.move_base_client.cancel_one >= 1)

# ---- 等待：超时 ----
fresh_task()
node.move_base_client = FakeMB("never")
ok, m = node._send_goal_and_wait(1.0, 0.0, 0.0, timeout=2)
chk("超时返回 导航超时", not ok and "导航超时" in m)
chk("超时 cancel_goal", node.move_base_client.cancel_one >= 1)

print("\n==== %d/%d 通过 ====" % (passed, total))
sys.exit(0 if passed == total else 1)
