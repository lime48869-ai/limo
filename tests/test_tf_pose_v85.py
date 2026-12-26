# -*- coding: utf-8 -*-
"""v8.5 单测：位姿优先 map->base_link TF，异常/无TF时回退 odom（坐标系一致性）"""
import sys, types, math, os
import importlib.util

class Stamp:
    def __init__(s, t=0.0): s.t = float(t)
    def to_sec(s): return s.t
    def __sub__(s, o): return Stamp(s.t-o.t)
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
rospy.Duration = lambda d: d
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

_FE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "frontier_explorer.py")
spec = importlib.util.spec_from_file_location("fe", _FE)
fe = importlib.util.module_from_spec(spec); spec.loader.exec_module(fe)

# 开发机通常无 ROS tf：无论是否导入成功，统一用可控的四元数解算，便于校验 yaw
def quat_to_yaw(q):
    x, y, z, w = q
    return math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
fe.euler_from_quaternion = lambda q: (0.0, 0.0, quat_to_yaw(q))

passed = 0; total = 0
def chk(n, c):
    global passed, total; total += 1
    print(f"[{'PASS' if c else 'FAIL'}] {n}")
    if c: passed += 1

def odom(x, y):
    q = (0.0, 0.0, 0.0, 1.0)  # yaw=0
    pos = types.SimpleNamespace(x=x, y=y)
    pose = types.SimpleNamespace(position=pos, orientation=types.SimpleNamespace(x=0,y=0,z=0,w=1))
    return types.SimpleNamespace(pose=types.SimpleNamespace(pose=pose))

class FakeTF:
    def __init__(s, trans, rot, raise_exc=False):
        s.trans, s.rot, s.raise_exc = trans, rot, raise_exc
    def lookupTransform(s, mapf, basef, t):
        if s.raise_exc: raise Exception("tf extrapolation")
        return s.trans, s.rot

r = fe.FrontierExplorerV7()
r._stop = lambda: None
r.odom = odom(1.0, 2.0)

# T1 无 TF 监听器（离线/use_map_tf=false）：回退 odom
r.tf_listener = None
x, y, yaw = r._pose()
chk("无TF时回退odom坐标", abs(x-1.0) < 1e-6 and abs(y-2.0) < 1e-6)

# T2 有 TF：优先返回 map->base_link（与 odom 明显不同，验证确实用了TF）
yaw_t = math.pi/2
qz = math.sin(yaw_t/2); qw = math.cos(yaw_t/2)
r.tf_listener = FakeTF((5.0, 6.0, 0.0), (0.0, 0.0, qz, qw))
x, y, yaw = r._pose()
chk("有TF时优先用map->base_link坐标", abs(x-5.0) < 1e-6 and abs(y-6.0) < 1e-6)
chk("TF姿态角正确解算", abs(yaw-yaw_t) < 1e-6)

# T3 TF 瞬时异常（gmapping未起/丢帧）：不抛错、回退 odom
r.tf_listener = FakeTF(None, None, raise_exc=True)
x, y, yaw = r._pose()
chk("TF异常时安全回退odom", abs(x-1.0) < 1e-6 and abs(y-2.0) < 1e-6)

# T4 odom 也缺失且无TF：返回 (0,0,0) 不崩溃
r.tf_listener = None; r.odom = None
x, y, yaw = r._pose()
chk("无TF无odom返回零位姿", (x, y, yaw) == (0, 0, 0))

print(f"\n==== {passed}/{total} 通过 ====")
sys.exit(0 if passed == total else 1)
