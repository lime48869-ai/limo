# -*- coding: utf-8 -*-
"""v10.4 单测：semantic_mapper 3D 物体层 + 严格去幻影三重门限 + 坐标归算。
离线（桩 rospy/tf2_ros/消息），不连硬件。取代 test_semantic_mapper_v102.py。
"""
import sys
import types
import os
import math
import json
import tempfile
import importlib.util
from contextlib import ExitStack
import atexit

_TEMP_DIRS = ExitStack()
atexit.register(_TEMP_DIRS.close)

# ---------------- 桩 rospy ----------------
rospy = types.ModuleType("rospy")
rospy.init_node = lambda *a, **k: None
for _n in ("loginfo", "logwarn", "logerr", "logdebug"):
    setattr(rospy, _n, lambda *a, **k: None)
    setattr(rospy, _n + "_throttle", lambda *a, **k: None)
rospy.spin = lambda: None


class _Time(object):
    def __init__(self, t=0.0):
        self.t = float(t)

    @staticmethod
    def now():
        return _Time(1000.0)

    def to_sec(self):
        return self.t


rospy.Time = _Time
rospy.Duration = lambda x: float(x)
_PARAMS = {}
rospy.get_param = lambda n, d=None: _PARAMS.get(n, d)


class _Pub(object):
    def __init__(self, *a, **k):
        self.msgs = []

    def publish(self, m):
        self.msgs.append(m)


rospy.Publisher = lambda *a, **k: _Pub()
rospy.Subscriber = lambda *a, **k: None
sys.modules["rospy"] = rospy

# ---------------- 桩 tf2_ros ----------------
tf2_ros = types.ModuleType("tf2_ros")


class FakeBuffer(object):
    def __init__(self):
        self.pose = (0.0, 0.0, 0.0)
        self.available = True

    def lookup_transform(self, target, source, t, dur=None):
        if not self.available:
            raise RuntimeError("TF unavailable")
        x, y, yaw = self.pose
        q = types.SimpleNamespace(x=0.0, y=0.0, z=math.sin(yaw / 2.0),
                                  w=math.cos(yaw / 2.0))
        trans = types.SimpleNamespace(translation=types.SimpleNamespace(x=x, y=y, z=0.0),
                                      rotation=q)
        return types.SimpleNamespace(transform=trans,
                                     header=types.SimpleNamespace(stamp=_Time.now()))


tf2_ros.Buffer = FakeBuffer
tf2_ros.TransformListener = lambda buf: None
sys.modules["tf2_ros"] = tf2_ros

# ---------------- 桩消息 ----------------
for modname in ("sensor_msgs", "sensor_msgs.msg", "nav_msgs", "nav_msgs.msg",
                "std_msgs", "std_msgs.msg", "visualization_msgs",
                "visualization_msgs.msg", "geometry_msgs", "geometry_msgs.msg",
                "limo_home_guard", "limo_home_guard.msg"):
    sys.modules.setdefault(modname, types.ModuleType(modname))


class LaserScan(object):
    def __init__(self):
        self.angle_min = -math.pi / 2
        self.angle_max = math.pi / 2
        n = 41
        self.ranges = [8.0] * n
        self.angle_increment = math.pi / (n - 1)
        self.range_min = 0.05
        self.range_max = 10.0


sys.modules["sensor_msgs.msg"].LaserScan = LaserScan
sys.modules["nav_msgs.msg"].Odometry = type("Odometry", (), {})
sys.modules["std_msgs.msg"].String = type("String", (), {})


class _Marker(object):
    ADD = 0
    CUBE = 1
    CYLINDER = 3
    TEXT_VIEW_FACING = 9

    def __init__(self):
        self.header = types.SimpleNamespace(frame_id="", stamp=None)
        self.ns = ""
        self.id = 0
        self.type = 0
        self.action = 0
        self.pose = types.SimpleNamespace(
            position=types.SimpleNamespace(x=0, y=0, z=0),
            orientation=types.SimpleNamespace(x=0, y=0, z=0, w=1))
        self.scale = types.SimpleNamespace(x=0, y=0, z=0)
        self.color = types.SimpleNamespace(r=0, g=0, b=0, a=1)
        self.text = ""


sys.modules["visualization_msgs.msg"].Marker = _Marker
sys.modules["visualization_msgs.msg"].MarkerArray = type(
    "MarkerArray", (), {"__init__": lambda self: setattr(self, "markers", [])})
sys.modules["geometry_msgs.msg"].Quaternion = lambda *a, **k: types.SimpleNamespace(
    x=0, y=0, z=0, w=1)
sys.modules["limo_home_guard.msg"].SemanticObject = type("SemanticObject", (), {})

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "semantic_mapper", os.path.join(_HERE, "..", "src", "semantic_mapper.py"))
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

passed = 0
total = 0


def chk(name, cond):
    global passed, total
    total += 1
    print("[%s] %s" % ("PASS" if cond else "FAIL", name))
    if cond:
        passed += 1


def make_mapper():
    _PARAMS.clear()
    tmp = _TEMP_DIRS.enter_context(tempfile.TemporaryDirectory())
    _PARAMS["~save_path"] = os.path.join(tmp, 'semantic_map.json')
    m = mod.SemanticMapper()
    m.scan = LaserScan()
    # 递增时钟：每次 merge 间隔 1s（满足 span>=3s）
    clock = {'t': 1000.0}

    def tick():
        clock['t'] += 1.0
        return clock['t']

    m._now = tick
    return m


def set_planar_depth(m, depth, hot_idx=None, hot_val=None):
    n = len(m.scan.ranges)
    m.scan.ranges = [8.0] * n
    for i in range(20 - 3, 20 + 4):
        m.scan.ranges[i] = depth
    if hot_idx is not None:
        m.scan.ranges[hot_idx] = hot_val


def det_center():
    return {"label": "refrigerator", "confidence": 0.9,
            "bbox": [270.0, 100.0, 370.0, 400.0]}


# ============ A. 投影 / 原点归算 ============
m = make_mapper()
m.origin_received = True
m.tf_buffer.pose = (1.0, 0.0, 0.0)
set_planar_depth(m, 2.0)
r = m._project_detection(det_center(), 640, 480)
chk("原点零: 车(1,0)前2m -> S系(3,0)", r and abs(r[0] - 3.0) < 0.05 and abs(r[1]) < 0.05)
chk("返回含 obj_yaw", r and len(r) == 6)

m = make_mapper()
m.origin_received = True
m.origin.update({"x": 0.0, "y": 0.0, "yaw": math.pi / 2})
set_planar_depth(m, 2.0)
r = m._project_detection(det_center(), 640, 480)
chk("原点 yaw90: (2,0) -> (0,-2)", r and abs(r[0]) < 0.05 and abs(r[1] + 2.0) < 0.05)

m = make_mapper()
m.origin_received = True
m.tf_buffer.available = False
set_planar_depth(m, 2.0)
chk("TF 不可用 不投影", m._project_detection(det_center(), 640, 480) is None)

m = make_mapper()
m.origin_received = False
set_planar_depth(m, 2.0)
chk("未收原点 不投影", m._project_detection(det_center(), 640, 480) is None)

set_planar_depth(m, 2.0, hot_idx=21, hot_val=0.2)
d = m._laser_distance_at_angle(0.0)
chk("激光中位数抗椅腿(得2.0)", d is not None and abs(d - 2.0) < 0.05)

# ============ B. 3D 物体层 ============
m = make_mapper()
pose0 = {"x": 0.0, "y": 0.0, "yaw": 0.0}
m._merge_or_add("refrigerator", 3.0, 0.0, 0.9, pose0, approach_bearing=0.0)
e = m.semantic_map["refrigerator"][0]
chk("冰箱 3D 尺寸 0.7x0.7x1.8",
    abs(e.w - 0.7) < 1e-6 and abs(e.d - 0.7) < 1e-6 and abs(e.h - 1.8) < 1e-6)
chk("冰箱中心高度 z=0.9", abs(e.z - 0.9) < 1e-6)

# ============ C. 去重 ============
for _ in range(4):
    m._merge_or_add("refrigerator", 3.02, 0.01, 0.9, pose0, approach_bearing=0.05)
entries = m.semantic_map["refrigerator"]
chk("同位置多次观测合并 1 条", len(entries) == 1)
chk("合并后 obs=5", entries[0].obs_count == 5)
m._merge_or_add("refrigerator", 5.0, 0.0, 0.9, pose0, approach_bearing=0.0)
chk("区域外(>0.6m)新增第2条", len(m.semantic_map["refrigerator"]) == 2)

# ============ D. 去幻影三重门限 ============
def build_entry(obs, span, samples):
    e = mod.SemanticObjectEntry('refrigerator', samples[0][0], samples[0][1],
                                0.9, 1000.0 + span)
    e.obs_count = obs
    e.first_seen = 1000.0
    e.timestamp = 1000.0 + span
    e._obs_xy = list(samples)
    e._observation_keys = {('v104', 1, i) for i in range(obs)}
    e._recompute_std()
    return e

small_samples = [(3.0, 0.0), (3.01, 0.01), (2.99, -0.01),
                 (3.0, 0.02), (3.0, -0.02)]
wide_samples = [(3.0, 0.0), (4.0, 0.0), (3.0, 1.0), (4.0, 1.0), (3.5, 0.5)]

# 稳定：obs5 span4 std小 -> keep
e_ok = build_entry(5, 4.0, small_samples)
chk("稳定冰箱 std<0.2", e_ok.position_std < 0.2)
chk("门限: 稳定(obs5/span4/std小) 保留",
    m._entry_should_keep('refrigerator', e_ok) is True)

# 偶发误检：obs1 -> drop
e_obs = build_entry(1, 0.0, small_samples[:1])
chk("门限: 偶发(obs1) 剔除",
    m._entry_should_keep('refrigerator', e_obs) is False)

# 发散：std>=0.2 -> drop
e_wide = build_entry(5, 4.0, wide_samples)
chk("发散冰箱 std>=0.2", e_wide.position_std >= 0.2)
chk("门限: 发散(std大) 剔除",
    m._entry_should_keep('refrigerator', e_wide) is False)

# 时间跨度不足严格验证，但可作为粗导航候选保留
e_span = build_entry(5, 1.0, small_samples)
chk("跨度1秒保留粗候选但不冒充验证",
    m._entry_should_keep('refrigerator', e_span) and not m._entry_verified(e_span))

# ============ E. 落盘格式 ============
m2 = make_mapper()
e_ok.last_seen_pose = {'x': 1.23, 'y': -.4, 'yaw': .7}
m2.semantic_map['refrigerator'] = [e_ok]
m2._save_map()
with open(m2.save_path, "r", encoding="utf-8") as f:
    disk = json.load(f)
chk("落盘 _meta.version=v10.7.0(时间一致性版)",
    disk["_meta"]["version"] == "v10.7.0")
chk("落盘 _meta map_type=layered_topometric",
    disk["_meta"]["map_type"] == "layered_topometric")
item = disk["refrigerator"][0]
chk("落盘 verified=true", item["verified"] is True)
chk("落盘含 3D size{w,d,h}",
    all(k in item["size"] for k in ("w", "d", "h")))
chk("落盘含 z/yaw", "z" in item and "yaw" in item)

m2.semantic_map.clear()
m2.fresh_start = False
m2._load_map()
chk("续读语义地图保留观察侧", m2.semantic_map['refrigerator'][0].last_seen_pose == e_ok.last_seen_pose)

# 幻影落盘被整体剔除
m3 = make_mapper()
m3.semantic_map['refrigerator'] = [e_obs, e_wide, e_span]
m3._save_map()
with open(m3.save_path, "r", encoding="utf-8") as f:
    disk3 = json.load(f)
chk("单次/发散剔除，仅稳定短跨度候选落盘",
    len(disk3.get("refrigerator", [])) == 1 and
    disk3["refrigerator"][0]["candidate"] and not disk3["refrigerator"][0]["verified"])

print("\n==== %d/%d 通过 ====" % (passed, total))
sys.exit(0 if passed == total else 1)
