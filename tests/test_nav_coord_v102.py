# -*- coding: utf-8 -*-
"""v10.2 #38 单测：导航坐标闭环（语义 S 系 -> map 逆变换 + 统一原点）、观测方向停靠、
目标 bearing 激光中位数、视觉 bearing、模型裁剪相关静态逻辑、state=4 分型。
全程离线（桩 rospy/actionlib/ROS 消息），不连硬件。"""
import sys
import types
import os
import math
import json
import time
import tempfile
import importlib.util

time.sleep = lambda *a, **k: None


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


class PoseWithCovarianceStamped(object):
    def __init__(self):
        self.header = types.SimpleNamespace(frame_id='', stamp=None)
        self.pose = types.SimpleNamespace(
            pose=types.SimpleNamespace(
                position=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
                orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)),
            covariance=[0.0] * 36)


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

    @staticmethod
    def now():
        # v10.7.0：桥会校验采集 stamp 与年龄，桩时钟必须跟真实时间一致，
        # 否则所有 scan/检测都会被判为"过期"（那是生产行为，不是测试想要的场景）。
        return _Stamp(time.time())


rospy.Time = _Stamp
rospy.Duration = lambda d: d
for _n in ["loginfo", "logwarn", "logerr", "logdebug", "loginfo_throttle",
           "logwarn_throttle", "is_shutdown", "wait_for_service", "ServiceProxy"]:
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
_pkg("sensor_msgs")
_pkg("sensor_msgs.msg", LaserScan=_Any)
_pkg("nav_msgs")   # v10.8.10: 桥新增 OccupancyGrid 订阅
_pkg("nav_msgs.msg", OccupancyGrid=_Any)
lhg = _pkg("limo_home_guard")
lhg.msg = _pkg("limo_home_guard.msg", PatrolStatus=_Any, AlertEvent=_Any)
lhg.srv = _pkg("limo_home_guard.srv")
_pkg("visualization_msgs")
_pkg("visualization_msgs.msg", Marker=_Any, MarkerArray=_Any)

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "tcpcs2", os.path.join(_HERE, "..", "src", "tcp_control_server.py"))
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


srv = T()
srv.arrival_model_switch_wait = 0.0
srv.arrival_scan_speed = 100.0
srv.arrival_forward_speed = 100.0
srv.arrival_retry = 0
srv.backup_recovery = False
srv._request_nomotion_update = lambda times=4: None

# ---------- 1) S 系 -> map 逆变换（与 semantic_mapper 正变换互逆，含 yaw=90°）----------
# O=(1,1,90°)；物体 map=(3,2) 对应 S=(1,-2)
srv.nav_origin = {'x': 1.0, 'y': 1.0, 'yaw': math.pi / 2}
mx, my = srv._semantic_to_map(1.0, -2.0)
chk("逆变换 yaw=90°: S(1,-2)->map(3,2)", abs(mx - 3.0) < 1e-6 and abs(my - 2.0) < 1e-6)
# 原点为零时恒等
srv.nav_origin = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
mx0, my0 = srv._semantic_to_map(2.5, -1.0)
chk("原点为零时逆变换恒等", abs(mx0 - 2.5) < 1e-9 and abs(my0 + 1.0) < 1e-9)

# ---------- 2) _find_object 返回 map 系坐标（端到端读临时语义图）----------
tmpdir = tempfile.mkdtemp()
semap_path = os.path.join(tmpdir, "semantic_map.json")
origin_path = os.path.join(tmpdir, "mapping_origin.json")
oy = math.pi / 2
semap = {
    "_meta": {"version": "v10.2", "projection_version": "v10.7.0",
              "origin_offset": {"x": 1.0, "y": 1.0, "yaw": oy}},
    "refrigerator": [{
        "x": 1.0, "y": -2.0, "confidence": 0.9, "obs_count": 3, "radius": 0.35,
        "last_seen_pose": {"x": 3.0, "y": -2.0, "yaw": 1.5708},
        "position_std": 0.02, "approach_bearing": 0.0}],
}
with open(semap_path, "w", encoding="utf-8") as f:
    json.dump(semap, f)
with open(origin_path, "w", encoding="utf-8") as f:
    json.dump({"x": 1.0, "y": 1.0, "yaw": oy}, f)
srv.semantic_map_path = semap_path
srv.mapping_origin_path = origin_path
found = srv._find_object("导航到冰箱")
chk("_find_object 能解析“导航到冰箱”", found is not None)
if found:
    fx, fy, label, entry = found
    chk("_find_object 返回 map 系(3,2) 而非 S 系(1,-2)",
        abs(fx - 3.0) < 0.02 and abs(fy - 2.0) < 0.02 and label == "refrigerator")
    chk("_find_object 原样返回 entry(含 last_seen_pose)", "last_seen_pose" in entry)

# ---------- 3) _build_patrol_points 输出 map 系并带 last_seen_pose ----------
mod.PATROL_CATEGORIES = ["refrigerator"]
pts = srv._build_patrol_points()
chk("巡检点生成 1 个", len(pts) == 1)
if pts:
    p = pts[0]
    chk("巡检点坐标为 map 系(3,2)", abs(p["x"] - 3.0) < 0.02 and abs(p["y"] - 2.0) < 0.02)
    chk("巡检点带 last_seen_pose 供观测方向停靠", p.get("last_seen_pose") is not None)

# ---------- 4) 激光按目标方位取中位数，抗椅腿近点 ----------
def make_scan():
    amax = math.pi / 2
    amin = -math.pi / 2
    inc = math.radians(1.0)
    n = int(round((amax - amin) / inc)) + 1
    return types.SimpleNamespace(
        header=types.SimpleNamespace(stamp=_Stamp(time.time()), seq=1, frame_id='laser'),
        angle_min=amin, angle_max=amax, angle_increment=inc,
        range_min=0.05, range_max=10.0, ranges=[8.0] * n)


scan = make_scan()
# bearing=0 邻域 idx85..95 多数 0.30，其中一个椅腿近点 0.10
for i in range(85, 96):
    scan.ranges[i] = 0.30
scan.ranges[90] = 0.10
d0 = T._scan_median_at_bearing(scan, 0.0, math.radians(5.0))
chk("正前方中位数不被椅腿污染(0.30 而非 0.10)", d0 is not None and abs(d0 - 0.30) < 1e-6)
# bearing=30°（idx120）邻域设 0.5
for i in range(115, 126):
    scan.ranges[i] = 0.5
d30 = T._scan_median_at_bearing(scan, math.radians(30.0), math.radians(5.0))
chk("30°方位取到该方向距离(0.50)", d30 is not None and abs(d30 - 0.50) < 1e-6)
# 超出前向 180° 雷达范围 -> None
chk("超出雷达角范围返回 None", T._scan_median_at_bearing(scan, math.radians(100.0),
                                                    math.radians(5.0)) is None)
chk("空 scan 返回 None", T._scan_median_at_bearing(None, 0.0, 0.1) is None)

# ---------- 5) _arrival_laser_distance：bearing 可靠按 bearing，超差回退正前方 ----------
# v10.7.0：必须走真实 _scan_cb，桥会校验采集 stamp/年龄；直接赋值 _latest_scan
# 没有 _scan_meta，会被当成"没有新鲜激光"而返回 None。
srv._scan_cb(scan)
srv._latest_front_dist = 0.31
dA, bA = srv._arrival_laser_distance({"bearing": 0.0})
chk("bearing≈0 时按目标方位取激光(0.30)", dA is not None and abs(dA - 0.30) < 1e-6)
dB, bB = srv._arrival_laser_distance({"bearing": math.radians(20.0)})
chk("bearing 超 5° 容差回退正前方(0.31)", dB is not None and abs(dB - 0.31) < 1e-6)
dC, bC = srv._arrival_laser_distance({"bearing": None})
chk("无 bearing 回退正前方", dC is not None and abs(dC - 0.31) < 1e-6)

# ---------- 6) _visual_status 输出 bearing ----------
_frame_seq = [0]
_capture_start = time.time() - 0.1


def yolo(label="refrigerator", cx=320.0, fw=640.0):
    # v10.7.0：桥要求采集元数据，旧格式(无 frame_id/capture_stamp)会被拒绝，
    # 因为"检测节点还活着但相机冻结"正是要防的失效模式。
    _frame_seq[0] += 1
    data = {"detections": [{"label": label, "confidence": 0.9,
                            "bbox": [cx - 50.0, 200.0, cx + 50.0, 400.0]}],
            "frame_width": fw, "frame_height": 480,
            "frame_id": _frame_seq[0], "capture_stamp": _capture_start + _frame_seq[0] * 0.0001,
            "capture_age_sec": 0.0, "model_generation": 1,
            "publisher_session": "test-session",
            "coco_loaded": True, "coco_inference_ok": True}
    return types.SimpleNamespace(data=json.dumps(data))


srv.arrival_min_frames = 3
srv.arrival_camera_hfov = 70.0
srv.arrival_bbox_center_tol = 0.2
cats = {"refrigerator"}
for _ in range(3):
    srv._yolo_detections_cb(yolo(cx=320.0))
vis_c = srv._visual_status(cats)
chk("居中目标 bearing≈0 且居中帧=3", vis_c["bearing"] is not None and
    abs(vis_c["bearing"]) < math.radians(3.0) and vis_c["centered_streak"] == 3)
srv._yolo_history = []
for _ in range(3):
    srv._yolo_detections_cb(yolo(cx=100.0))   # 明显偏左
vis_l = srv._visual_status(cats)
# v10.6.3：统一 bearing 口径为"左正右负"（与 visual_servo_core 的 wz=kp*bearing 一致）。
# 目标在图像左侧 = 车头左侧 -> bearing 应为【正】，这样视觉/激光取距才指向真正的目标。
chk("偏左目标 bearing 为正且非零", vis_l["bearing"] is not None and vis_l["bearing"] > math.radians(10.0))

# ---------- 7) _approach_pose 用最后观测车位姿决定停靠侧 ----------
srv.nav_origin = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
srv.robot_pose = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
srv.object_stop_dist = 0.3
# 物体 map(3,0)，建图时车在物体正南侧 (3,-2) 向北看到它 -> 应停靠在 (3,-0.3)、车头朝北
entry = {"last_seen_pose": {"x": 3.0, "y": -2.0, "yaw": math.pi / 2}}
gx, gy, gyaw = srv._approach_pose(3.0, 0.0, entry)
chk("观测方向停靠: 停靠点(3,-0.3)", abs(gx - 3.0) < 0.02 and abs(gy + 0.3) < 0.02)
chk("观测方向停靠: 车头朝北 yaw≈90°", abs(gyaw - math.pi / 2) < 0.02)
# 无 entry 时回退当前车位姿方向（车在原点，物体(3,0) -> 停靠 (2.7,0) 朝东）
gx2, gy2, gyaw2 = srv._approach_pose(3.0, 0.0, None)
chk("无观测位姿回退当前车位姿: 停靠(2.7,0)朝东",
    abs(gx2 - 2.7) < 0.02 and abs(gy2) < 0.02 and abs(gyaw2) < 0.02)

# ---------- 8) move_base state=4 中文分型 ----------
r4 = T._goal_state_reason(4)
chk("state=4 给出规划中止可操作原因", ("ABORTED" in r4 or "规划" in r4))
chk("state=9 给出目标丢失提示", "LOST" in T._goal_state_reason(9))

# ---------- 9) 初始位姿用建图原点 O（非硬编码 0）----------
srv.nav_origin = {'x': 1.0, 'y': 0.5, 'yaw': math.pi / 2}
srv.initialpose_pub = _Pub()
srv._publish_initial_pose()
m = srv.initialpose_pub.msgs[-1]
chk("AMCL 初始位姿=O 的 x/y", abs(m.pose.pose.position.x - 1.0) < 1e-6 and
    abs(m.pose.pose.position.y - 0.5) < 1e-6)
chk("AMCL 初始位姿朝向=oyaw(z=sin45≈0.707)", abs(m.pose.pose.orientation.z - math.sin(math.pi / 4)) < 1e-6)

# ---------- 10) 起点一致性校验相对 O ----------
srv.nav_origin = {'x': 1.0, 'y': 0.5, 'yaw': 0.0}
srv.reloc_origin_tol = 0.5
srv.reloc_yaw_tol = 0.5
srv.reloc_pose_stable_samples = 1
srv.pose_cov = {"xx": 0.05, "yy": 0.05, "aa": 0.03}
srv.robot_pose = {'x': 1.1, 'y': 0.55, 'yaw': 0.05}
ok_near, _ = srv._check_localization_consistency()
chk("车贴近 O(偏差0.11) 一致性通过", ok_near)
srv.robot_pose = {'x': 3.0, 'y': 0.5, 'yaw': 0.0}
ok_far, detail_far = srv._check_localization_consistency()
chk("车远离 O(偏差2.0) 一致性失败且不谎报", not ok_far and ("偏离" in detail_far))

print("\n==== %d/%d 通过 ====" % (passed, total))
sys.exit(0 if passed == total else 1)
