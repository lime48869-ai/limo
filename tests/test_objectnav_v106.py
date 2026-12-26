# -*- coding: utf-8 -*-
"""v10.6 单测：视觉优先 ObjectNav 状态机（SPEC §7 全部 9 条）。

离线运行（无 roscore / 无硬件）：桩 rospy/actionlib/各消息包后 importlib 加载
tcp_control_server.py，实例化 TcpControlServer 并桩掉重 ROS 交互方法，只验证
状态机接线与诚实失败语义：
  1) 默认 visual_first；起点环视看到目标 -> 不发 move_base、直接进程内视觉对接；
  2) goto 立即切模型集 'mapping'(仅 COCO)（不是 patrol、含 coco）——回归 v10.5 根因，
     且 Nano 最省算力；detection_server 另保留 'nav' 三模型能力但默认在线流程不选用；
  3) 起点没看到 -> 粗导航停靠用 coarse_standoff(≈1.0~1.2m) 而非 0.3m 精确停靠；
  4) 粗导航途中看到目标(HANDOFF) -> 转视觉对接；
  5) 视觉对接成功才推 arrived；对接失败绝不推 arrived；
  6) 丢失 -> 有界环视再对接 -> 仍失败 -> 诚实 failed（“未在预期位置看到目标…”，不谎报）；
  7) 巡检 patrol 复用同一套粗导航->视觉对接->停留；
  8) map_only 走旧路径 _goto_worker_legacy（旧栈 _vision_laser_arrival_verify 保留可回滚）；
  9) detection_server 保留 'nav' 三模型能力（_want_for('nav') 同时含 coco/fire/fall），
     但默认在线流程走 mapping 仅 COCO；mapping/patrol 语义不回归。
"""
import sys
import types
import os
import io
import json
import math
import time
import importlib.util

time.sleep = lambda *a, **k: None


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

    @staticmethod
    def now():
        return _Stamp(0.0)


rospy.Time = _Stamp
rospy.Duration = lambda d: d
for _n in ["loginfo", "logwarn", "logerr", "loginfo_throttle", "logwarn_throttle",
           "is_shutdown", "wait_for_service", "ServiceProxy"]:
    setattr(rospy, _n, lambda *a, **k: None)
sys.modules["rospy"] = rospy


class _Any(object):
    def __init__(self, *a, **k):
        pass

    def __getattr__(self, name):
        return lambda *a, **k: None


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
_pkg("geometry_msgs.msg", Twist=Twist, PoseWithCovarianceStamped=PoseWithCovarianceStamped,
     PoseStamped=_Any, Point=_Any, Quaternion=_Any)
_pkg("move_base_msgs")
_pkg("move_base_msgs.msg", MoveBaseAction=_Any, MoveBaseGoal=_Any)
_pkg("actionlib_msgs")
_pkg("actionlib_msgs.msg", GoalStatus=_Any)
_pkg("std_msgs")
_pkg("std_msgs.msg", String=types.SimpleNamespace, Float32=_Any)
_pkg("sensor_msgs")
_pkg("sensor_msgs.msg", LaserScan=_Any, Image=_Any, CompressedImage=_Any,
     PointCloud2=_Any, CameraInfo=_Any)
# v10.8.10：桥新增 nav_msgs/OccupancyGrid（激光 vs 地图一致性校验）
_pkg("nav_msgs")
_pkg("nav_msgs.msg", OccupancyGrid=_Any, Odometry=_Any, Path=_Any)
lhg = _pkg("limo_home_guard")
lhg.msg = _pkg("limo_home_guard.msg", PatrolStatus=_Any, AlertEvent=_Any)
lhg.srv = _pkg("limo_home_guard.srv")

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "tcpcs_objnav", os.path.join(_HERE, "..", "src", "tcp_control_server.py"))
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


def fresh_server():
    """构造一个干净实例，并桩掉所有重型 ROS 交互方法。

    v10.7.0：本文件测的是导航编排接线，注入检测时用"无采集元数据"的旧格式
    更简洁，因此显式关闭 require_detection_metadata。生产默认是 True，
    "缺元数据必须拒绝"由 test_perception_reliability_v107.py / test_tcp_* 覆盖。
    """
    s = T()
    s._pose_fresh = lambda: True
    s._health_ok = lambda: True
    s.require_detection_metadata = False
    s._find_object = lambda q: (0.09, -0.51, 'refrigerator', {})
    s._resolve_query_categories = lambda q: (['refrigerator'], None)
    s._switch_detection_model = lambda m: EV['model'].append(m)
    s._set_detection_runtime = lambda a: None
    s._push_json = lambda d: EV['push'].append(d)
    # v10.6.10：定位已提前到阶段0，且"定位旋转圈内顺带看到的方位"由
    # _reloc_seen_bearing 携带。测试用 _stub_reloc_seen 模拟"这一圈看到了目标"。
    s._stub_reloc_seen = None
    s._stationary_target_check = lambda cats: (s._stub_reloc_seen is not None, s._stub_reloc_seen)

    def _stub_start_nav():
        if getattr(s, '_stub_reloc_seen', None) is not None:
            s._reloc_seen_bearing = s._stub_reloc_seen
        return True
    s._start_nav = _stub_start_nav
    s._bounded_visual_search = lambda cats: (False, None)
    # move_base send_goal 间谍：统计是否真的发了 move_base 目标
    s.move_base_client.send_goal = lambda g: EV['send_goal'].append(g)
    s._approach_pose_for_standoff = lambda x, y, entry=None, standoff=None: (
        EV['standoff'].append(standoff or s.coarse_standoff) or (x - s.coarse_standoff, y, 0.0))
    s._object_approach_goals = lambda x, y, entry: [s._approach_pose_for_standoff(x, y, entry)]
    return s


EV = {}


def reset_ev():
    EV.clear()
    EV.update(model=[], push=[], send_goal=[], dock=[], coarse=[], standoff=[])


def states(srv):
    return [d.get('state') for d in EV['push']]


# ================================================================
# 1+2) 默认 visual_first；起点环视看到目标 -> 不发 move_base、直接 dock；切 'mapping'(仅COCO)
# ================================================================
srv = T()
chk("默认 nav_mode=visual_first（dock_mode=='vision'）", srv.dock_mode == 'vision')
chk("粗导航停靠间距默认≈1.0~1.2m", abs(srv.coarse_standoff - 1.0) < 1e-9)
chk("coarse_nav_radius 默认1.2", abs(srv.coarse_nav_radius - 1.2) < 1e-9)
chk("vision_confirm_frames 默认2", srv.vision_confirm_frames == 2)

reset_ev()
srv = fresh_server()
srv._stub_reloc_seen = 0.05                                  # 定位旋转圈内即看到
srv._visual_servo_dock = lambda label, cats: (EV['dock'].append(label) or (True, 'ok'))
srv._goto_worker('冰箱')
chk("1) 起点即见目标 -> move_base 从未发送目标", len(EV['send_goal']) == 0)
chk("1) 起点即见目标 -> 直接进程内视觉对接", len(EV['dock']) == 1)
chk("1) dock 成功 -> 推 arrived", 'arrived' in states(srv))
chk("2) goto 立即切模型集 'mapping'(仅 COCO、不是 patrol)", 'mapping' in EV['model'])
chk("2) 全程不切 patrol 关 COCO", 'patrol' not in EV['model'])

# ================================================================
# 3) 起点没看到 -> 粗导航用 coarse_standoff（~1.0m），而非 0.3m 精确停靠
# ================================================================
reset_ev()
srv = fresh_server()
srv._start_360_visual_search = lambda cats: (False, None)    # 起点没看到
srv._send_coarse_goal_and_wait = lambda x, y, yaw, cats, timeout=None: (
    EV['coarse'].append((x, y)) or ("ARRIVED", "arrived"))
srv._visual_servo_dock = lambda label, cats: (True, 'ok')
srv._goto_worker('冰箱')
chk("3) 起点没看到 -> 发了粗导航目标", len(EV['coarse']) == 1)
# 粗导航点距物体(0.09,-0.51)应为 standoff≈1.0m，而不是 0.3m
if EV['coarse']:
    gx, gy = EV['coarse'][0]
    d = math.hypot(gx - 0.09, gy - (-0.51))
    chk("3) 粗导航点距物体≈standoff(1.0m)，非0.3m", abs(d - srv.coarse_standoff) < 0.05)
else:
    chk("3) 粗导航点距物体≈standoff(1.0m)，非0.3m", False)
chk("3) 粗导航到达后仍走视觉对接并 arrived", 'arrived' in states(srv))

# ================================================================
# 4) 粗导航途中看到目标(HANDOFF) -> 转 dock（不等 move_base 到点）
# ================================================================
reset_ev()
srv = fresh_server()
srv._start_360_visual_search = lambda cats: (False, None)
srv._send_coarse_goal_and_wait = lambda *a, **k: ("HANDOFF", "途中看到目标")
srv._visual_servo_dock = lambda label, cats: (EV['dock'].append(label) or (True, 'ok'))
srv._goto_worker('冰箱')
chk("4) 途中 HANDOFF -> 视觉对接", len(EV['dock']) == 1)
chk("4) HANDOFF -> arrived", 'arrived' in states(srv))

# ================================================================
# 5) dock 成功才 arrived；dock 失败绝不 arrived
# ================================================================
reset_ev()
srv = fresh_server()
srv._start_360_visual_search = lambda cats: (False, None)
srv._send_coarse_goal_and_wait = lambda *a, **k: ("ARRIVED", "arrived")
srv._visual_servo_dock = lambda label, cats: (False, "ABORT(lost)")   # 对接失败
srv._goto_worker('冰箱')
chk("5) dock 失败 -> 绝不推 arrived", 'arrived' not in states(srv))
chk("5) dock 失败 -> 推 failed", 'failed' in states(srv))

# ================================================================
# 6) 丢失 -> 有界环视 -> 再对接；仍失败 -> 诚实 failed 文案
# ================================================================
# 6a) 首次失败 -> 有界环视找到 -> 再对接成功 -> arrived
reset_ev()
srv = fresh_server()
srv._start_360_visual_search = lambda cats: (False, None)
srv._send_coarse_goal_and_wait = lambda *a, **k: ("ARRIVED", "arrived")
srv._bounded_visual_search = lambda cats: (True, 0.1)          # 有界环视找到
_dock_seq = [False, True]                                      # 首次对接失败，二次成功
srv._visual_servo_dock = lambda label, cats: (
    EV['dock'].append(label) or (_dock_seq.pop(0), 'ok'))
srv._goto_worker('冰箱')
chk("6a) 首次对接失败但有界环视找到 -> 二次对接 -> arrived",
    'arrived' in states(srv) and len(EV['dock']) == 2)

# 6b) 有界环视仍找不到 -> 诚实 failed，文案明确“未在预期位置看到目标”
reset_ev()
srv = fresh_server()
srv._start_360_visual_search = lambda cats: (False, None)
srv._send_coarse_goal_and_wait = lambda *a, **k: ("ARRIVED", "arrived")
srv._bounded_visual_search = lambda cats: (False, None)        # 仍找不到
srv._visual_servo_dock = lambda label, cats: (False, "ABORT(lost)")
srv._goto_worker('冰箱')
chk("6b) 有界环视仍找不到 -> failed 且不谎报 arrived",
    'failed' in states(srv) and 'arrived' not in states(srv))
honest = any('未在预期位置看到目标' in (d.get('message') or '') for d in EV['push'])
chk("6b) failed 文案明确“未在预期位置看到目标…”", honest)

# ================================================================
# 7) patrol 复用同一套：粗导航 -> 视觉对接 -> 成功才 scanning
# ================================================================
reset_ev()
srv = fresh_server()
srv.patrol_dwell = 0.0
srv._send_coarse_goal_and_wait = lambda *a, **k: ("ARRIVED", "arrived")
srv._visual_servo_dock = lambda label, cats: (EV['dock'].append(label) or (True, 'ok'))
srv._pose_dist_to = lambda x, y: 0.5
srv._patrol_points_vision([{'label': 'refrigerator', 'x': 1.0, 'y': 0.0}], 1)
chk("7) 巡检每点走视觉对接", len(EV['dock']) >= 1)
chk("7) 对接成功才推 scanning", 'scanning' in states(srv))

# ================================================================
# 8) map_only -> 旧路径 _goto_worker_legacy；旧方法 _vision_laser_arrival_verify 保留
# ================================================================
reset_ev()
EV['legacy'] = []
EV['vision'] = []
srv = fresh_server()
srv.dock_mode = 'map'
srv._goto_worker_legacy = lambda query, found: EV['legacy'].append(query) or None
srv._goto_worker_vision = lambda query, found: EV['vision'].append(query) or None
srv._goto_worker('冰箱')
chk("8) map_only 走旧路径 _goto_worker_legacy", len(EV.get('legacy', [])) == 1)
chk("8) map_only 不走视觉新路径", len(EV.get('vision', [])) == 0)
with open(os.path.join(_HERE, "..", "src", "tcp_control_server.py"), "r", encoding="utf-8") as fh:
    _src = fh.read()
chk("8) 旧方法 _vision_laser_arrival_verify 仍在（可一键回滚）",
    "def _vision_laser_arrival_verify" in _src)
chk("8) 进程内视觉对接方法 _visual_servo_dock 存在",
    "def _visual_servo_dock" in _src)

# ================================================================
# 纯函数：模型纪律 / handoff / 粗靠近 / runtime
# ================================================================
chk("model_for_stage('search','vision')=='mapping'(仅COCO,最省算力)", mod.model_for_stage('search', 'vision') == 'mapping')
chk("model_for_stage('dwell','vision')=='patrol'(停留火灾/摔倒)",
    mod.model_for_stage('dwell', 'vision') == 'patrol')
chk("model_for_stage('search','map')=='mapping'(旧栈不经过)",
    mod.model_for_stage('search', 'map') == 'mapping')
chk("coarse_close_enough 成功即到位", mod.coarse_close_enough(True, 9.9))
chk("coarse_close_enough 距物体1.0m<=1.2 够近", mod.coarse_close_enough(False, 1.0))

# ================================================================
# 9) detection_server._want_for('nav') 同时含 coco/fire/fall
# ================================================================
_ds_spec = importlib.util.spec_from_file_location(
    "detect_server_objnav", os.path.join(_HERE, "..", "src", "detection_server.py"))
_ds = importlib.util.module_from_spec(_ds_spec)
# detection_server 顶部 import cv2；桩掉避免依赖
sys.modules.setdefault("cv2", types.ModuleType("cv2"))
try:
    _ds_spec.loader.exec_module(_ds)
    w, _ = _ds.DetectionServer._want_for('nav')
    chk("9) _want_for('nav') 同时含 coco/fire/fall",
        w['coco'] and w['fire'] and w['fall'])
    wm, _ = _ds.DetectionServer._want_for('mapping')
    chk("9) mapping 仅 coco（不回归）", wm['coco'] and not wm['fire'] and not wm['fall'])
    wp, _ = _ds.DetectionServer._want_for('patrol')
    chk("9) patrol 仅 fire+fall（不回归）", not wp['coco'] and wp['fire'] and wp['fall'])
except Exception as e:
    chk("9) detection_server 导入并断言 nav 模型集 (%s)" % e, False)

# ================================================================
# 10) 视觉伺服核心在 tcp 进程内必须真实可用（回归：曾漏 import sys 导致 bootstrap
#     静默失效、_VISUAL_SERVO_AVAILABLE=False，实车对接永远失败）；并验证
#     _parse_latest_frame 正确产出 fill_x（曾误传检测 dict 致 fill_x 恒 0）。
# ================================================================
chk("10) 视觉伺服核心在 tcp 进程内成功导入(_VISUAL_SERVO_AVAILABLE=True)",
    getattr(mod, "_VISUAL_SERVO_AVAILABLE", False) is True)
chk("10) bbox_fill_ratio 已在 tcp 命名空间可用", getattr(mod, "bbox_fill_ratio", None) is not None)
srv = fresh_server()
_hf = math.radians(70.0)
# v10.7.0：_parse_latest_frame 现在会校验帧年龄，桩必须用"当前时间"作戳，
# 否则会被正确判为过期（那正是要修的缺陷，不是本用例要测的路径）。
srv._yolo_history = [(time.time(), [{'label': 'refrigerator', 'confidence': 0.9,
                                     'bbox': [250, 100, 390, 400]}], 640)]
seen, bearing, fill_x, _st = srv._parse_latest_frame(['refrigerator', 'fridge'], _hf)
chk("10) 解析帧看到目标", seen is True and bearing is not None)
chk("10) fill_x 为框宽/帧宽(140/640≈0.219)，非 0", fill_x is not None and abs(fill_x - 140.0/640.0) < 1e-6)
# 近距大目标：框宽 560/640=0.875 ≥ 0.8，应能触发近距视觉记忆
srv._yolo_history = [(time.time(), [{'label': 'refrigerator', 'confidence': 0.9,
                                     'bbox': [40, 10, 600, 470]}], 640)]
_s, _b, fill_big, _st2 = srv._parse_latest_frame(['refrigerator', 'fridge'], _hf)
chk("10) 近距满宽框 fill_x≈0.875≥0.8（近距视觉记忆可触发）", fill_big is not None and fill_big >= 0.8)
# 空帧 / 未检出
srv._yolo_history = [(time.time(), [{'label': 'chair', 'confidence': 0.9, 'bbox': [1, 1, 2, 2]}], 640)]
chk("10) 无目标帧 -> (False,None,None)",
    srv._parse_latest_frame(['refrigerator', 'fridge'], _hf) == (False, None, None, False))
srv._yolo_history = []
# v10.7.0：完全没有帧时第 4 位为 True（"没有可用观测"），不能当成新鲜空帧。
_no_frames = srv._parse_latest_frame(['refrigerator', 'fridge'], _hf)
chk("10) 无帧 -> 不可用且标记 stale",
    _no_frames[0] is False and _no_frames[1] is None and _no_frames[3] is True)
# 过期帧（10s 前）-> 必须判为不可用，并标记 stale
srv._yolo_history = [(time.time() - 10.0, [{'label': 'refrigerator', 'confidence': 0.9,
                                            'bbox': [250, 100, 390, 400]}], 640)]
_expired = srv._parse_latest_frame(['refrigerator', 'fridge'], _hf)
chk("10) 过期帧不再当成当前观测", _expired[0] is False and _expired[3] is True)

# ================================================================
# 11) 端到端：驱动 tcp 进程内【真实】_visual_servo_dock（不桩核心），脚本化画面+激光
#     模拟"目标在面前、距离由远收敛到0.3m"，验证真的只发 /cmd_vel_nav 前进并 DOCKED。
#     这是用户第一目标场景：把车放冰箱面前、发导航，应直接视觉伺服成功。
# ================================================================
class _SimPub(object):
    """记录发布速度，并按发布速度推进模拟世界（10Hz 近似）。"""
    def __init__(self, st):
        self.msgs = []
        self.st = st

    def publish(self, t):
        self.msgs.append(t)
        vx = max(0.0, float(getattr(t.linear, 'x', 0.0)))
        wz = float(getattr(t.angular, 'z', 0.0))
        # 模拟原地转向：bearing 随 wz 向 0 收敛
        self.st['bearing'] -= wz * 0.1
        if abs(self.st['bearing']) < 0.02:
            self.st['bearing'] = 0.0
        # 仅在大致对正后才"前进缩短距离"（模拟伺服：先转向、后趋近）
        if abs(self.st['bearing']) < math.radians(12):
            self.st['dist'] = max(0.30, self.st['dist'] - vx * 0.1)


def run_dock_sim(bearing0, dist0):
    srv = fresh_server()
    for ev in ('stop_event', '_nav_blocked', 'patrol_stop_event'):
        getattr(srv, ev).clear()
    st = {'bearing': bearing0, 'dist': dist0, 'seq': 0, 'scan': 0}
    srv.cmd_vel_pub = _SimPub(st)
    # v10.7.0：_visual_servo_dock 会校验"检测/激光是否新鲜且同源"。
    # 仿真必须提供：递增的观测 ID、递增的 scan ID、零年龄与健康许可，
    # 否则会被正确判为"数据过期"而不动（这条失效路径由 v107 回归覆盖）。
    srv._health_ok = lambda: True
    srv._scan_age = lambda: 0.0

    def _parse(cats, hf):
        st['seq'] += 1
        stamp = time.time()
        srv._parsed_observation = {'id': ('sim', st['seq']), 'capture': stamp,
                                   'det_age': 0.0, 'target_id': 1}
        # 观测与激光必须时间对齐：把同一时刻的 scan 放进 ring 供同步校验匹配。
        scan = types.SimpleNamespace(angle_min=-math.pi, angle_increment=math.pi/180,
                                     ranges=[st['dist']]*361)
        meta = {'id': ('scan', st['seq']), 'stamp': stamp, 'received': time.monotonic(), 'age': 0.}
        srv._latest_scan, srv._scan_meta = scan, meta
        srv._ros_seconds = lambda: stamp
        srv._scan_ring = [(scan, meta)]
        return True, st['bearing'], 0.2, False

    srv._parse_latest_frame = _parse
    srv._wait_cancel = lambda s: False       # 仿真由发布次数推进，不需要真等
    ok, detail = srv._visual_servo_dock('refrigerator', ['refrigerator', 'fridge'])
    moves = srv.cmd_vel_pub.msgs
    return ok, detail, st, moves

# 11a) 目标正前方 1.0m（用户第一场景）
ok11a, det11a, st11a, mv11a = run_dock_sim(0.0, 1.0)
chk("11a) 目标在正前方1.0m -> 真实对接成功 DOCKED", ok11a is True)
chk("11a) 期间确实向前开过(vx>0)", any(float(t.linear.x) > 0 for t in mv11a))
chk("11a) 全程只前进不后退(vx>=0)", all(float(t.linear.x) >= -1e-9 for t in mv11a))
chk("11a) 转向速度不越红线(|wz|<=0.6)", all(abs(float(t.angular.z)) <= 0.60 + 1e-9 for t in mv11a))
chk("11a) 冰箱从远处进入首个可确认停靠区", .65 <= st11a['dist'] <= .70)
chk("11a) 终态补发零速(最后一帧 vx=wz=0)",
    abs(float(mv11a[-1].linear.x)) < 1e-9 and abs(float(mv11a[-1].angular.z)) < 1e-9)

# 11b) 目标先偏左 0.35rad(约20°)、距1.2m：先 P 转向对正，再趋近到 0.3m
ok11b, det11b, st11b, mv11b = run_dock_sim(0.35, 1.2)
chk("11b) 偏置20° -> 先转向后趋近，最终 DOCKED",
    ok11b is True and .65 <= st11b['dist'] <= .70)
chk("11b) 初期确有转向(wz>0)", any(float(t.angular.z) > 0 for t in mv11b))
chk("11b) 对正后最终 bearing≈0", abs(st11b['bearing']) < math.radians(8))

# ================================================================
# 12) v10.6.1 回归：_goto_worker 起手式必须清掉"停止类"标志
#     实车缺陷：原实现只 set(patrol_stop_event) 从不 clear()，而 _visual_servo_dock
#     (L1534) 把该标志当急停条件 -> goto 一进视觉伺服就返回"视觉对接被用户停止"，
#     实车 13~41ms 必死、小车一步未动（8/8 次复现，两份日志）。
#     注：原有用例 L384 手工 clear 了该标志才调真实 _visual_servo_dock，
#         恰好抹掉了实车唯一的触发条件，因此本组用例专门从 _goto_worker 入口验。
# ================================================================
def _goto_after_leftover_stop():
    """模拟'上一次巡检/手动遥控遗留停止标志'后从 goto 入口进入，返回握手结果。"""
    reset_ev()
    s = fresh_server()
    s.patrol_stop_event.set()       # 遗留：上一次巡检/手动遥控/建图收尾留下的
    s.stop_event.set()              # 遗留：上一次急停留下的
    s._stub_reloc_seen = 0.05                              # 定位旋转圈内即看到目标
    # 起点即见时本不该发粗导航；此桩仅为让"修复前"也能走到 dock 断言（而非半路 IOException）
    s._send_coarse_goal_and_wait = lambda x, y, yaw, cats, timeout=None: ("ARRIVED", "arrived")
    handshake = {}

    def _dock(label, cats):
        # 进入视觉伺服这一刻，真实的 _visual_servo_dock 会先检查这两个标志
        handshake['patrol'] = s.patrol_stop_event.is_set()
        handshake['stop'] = s.stop_event.is_set()
        if handshake['patrol'] or handshake['stop']:
            return False, "视觉对接被用户停止"
        return True, "ok"
    s._visual_servo_dock = _dock
    s._goto_worker('冰箱')
    return s, handshake


srv, hs = _goto_after_leftover_stop()
chk("12a) goto 起手式后 patrol_stop_event 已清除（实车 13ms 必死根因）",
    hs.get('patrol') is False)
chk("12b) goto 起手式后 stop_event 已清除", hs.get('stop') is False)
chk("12c) 遗留停止标志下仍能真实完成视觉对接（不再'被用户停止'）",
    'arrived' in states(srv))
chk("12d) 视觉伺服看到的理由是成功而非'被用户停止'",
    all('被用户停止' not in (d.get('message') or '') for d in EV['push']))

# 12e) 语义不得回退：goto 起手式必须先停巡检（patrol_active 归零、巡检不再活跃）
reset_ev()
srv = fresh_server()
srv.patrol_active = True
srv._stub_reloc_seen = 0.05
srv._visual_servo_dock = lambda label, cats: (True, 'ok')
srv._goto_worker('冰箱')
chk("12e) goto 起手式仍正确停止巡检（patrol_active=False）", srv.patrol_active is False)

# 12f) v10.7.0 源码纪律：清除停止标志只允许发生在同步准入(_reserve_task)，
#      worker 内不得无条件 clear（否则用户在线程启动前发的 stop 会被抹掉）。
_gw_src = _src[_src.index("def _goto_worker(self, query):"):]
_gw_src = _gw_src[:_gw_src.index("def _goto_worker_legacy")]
_rv_src = _src[_src.index("def _reserve_task(self, kind):"):]
_rv_src = _rv_src[:_rv_src.index("def _resume_task")]
chk("12f) 准入 _reserve_task 内同时清除 stop_event 与 patrol_stop_event",
    "self.stop_event.clear()" in _rv_src and "self.patrol_stop_event.clear()" in _rv_src)
chk("12f) worker 内不再无条件 clear 停止标志",
    "self.patrol_stop_event.clear()\n            self.stop_event.clear()" not in _gw_src)

# 12g) 取消语义不受影响：任务进行中 nav/stop 仍能重新置位并打断
reset_ev()
srv = fresh_server()
srv.patrol_stop_event.clear()
srv.handle_command({"type": "nav", "action": "stop"})
chk("12g) nav/stop 仍能置位停止标志（取消语义未回退）",
    srv.patrol_stop_event.is_set())

# ================================================================
# 13) v10.6.2 回归：起点 360° 环视必须先等新帧再判定
#     实车缺陷：_start_360_visual_search 先 _yolo_history=[]，紧接着 _seen_streak_ok
#     在空历史上必然返回 (False,None) -> 循环第一步就 return，一步都没转。
#     实车 8/8 次日志均为"起点环视未看到目标"，起点即见场景永远进不去。
# ================================================================
class _FakeRate(object):
    def __init__(self, *a, **k):
        pass

    def sleep(self):
        pass


def _spin_search_server(frames):
    """构造脚本化"检测线程帧源"的 server，并记录环视是否真的原地转过。

    建模方式：检测线程是独立持续发布帧的（生产环境 _yolo_detections_cb 由检测线程
    10~15Hz 调用）。这里用 _advance(n) 模拟"这段时间检测线程又发布了 n 帧"，
    再挂到 _wait_fresh_frames 上——生产代码调用等待时，帧源就推进。
    """
    reset_ev()
    s = fresh_server()
    s.patrol_stop_event.clear()
    s.stop_event.clear()
    s._yolo_history = []
    _src_q = list(frames)

    def _advance(n=3):
        """检测线程发布 n 帧新检测（并维持历史上限）。

        v10.7.0：_seen_streak_ok 会校验帧间隔（0 < Δt <= 1.2s）。真实检测线程
        10~15Hz，而测试这里是瞬时 append，时间戳几乎相同；因此显式给出 0.1s
        的等间隔戳，模拟真实发布节奏而不是造出"零间隔重复帧"。
        """
        for i in range(max(1, int(n))):
            if _src_q:
                stamp = time.time() - (max(1, int(n)) - 1 - i) * 0.1
                s._yolo_history.append((stamp, _src_q.pop(0), 640.0))
            if len(s._yolo_history) > s._yolo_history_max:
                s._yolo_history.pop(0)
        return len(s._yolo_history)

    s._wait_fresh_frames = lambda want=None, timeout=None: _advance(3)
    spins = []
    s._spin_angle = lambda ang, sp=None: spins.append(ang)
    # 记录"第一次视觉判定时历史里有多少帧"：这正是实车缺陷的判别量——
    # 修复前为 0（空历史秒退），修复后 >= vision_confirm_frames。
    s.first_check_len = None
    _orig_streak = s._seen_streak_ok

    def _streak_spy(cats):
        if s.first_check_len is None:
            s.first_check_len = len(s._yolo_history)
        return _orig_streak(cats)
    s._seen_streak_ok = _streak_spy
    _saved_rate = rospy.Rate
    rospy.Rate = lambda hz: _FakeRate()
    try:
        ok, bearing = s._start_360_visual_search(['refrigerator', 'fridge'])
    finally:
        rospy.Rate = _saved_rate
    return s, ok, bearing, spins


# 13a) 冰箱始终不在画面：环形搜索必须真的转完一圈（>10 次原地转动），而不是秒退。
#      另有一条硬断言：第一次视觉判定时历史必须已有新帧（实车缺陷的判别量）。
_s13a, _ok13a, _b13a, _spins13a = _spin_search_server(
    [[{"label": "person", "bbox": [10, 10, 100, 200]}] for _ in range(400)])
chk("13a) 目标始终不可见 -> 环视确实转过（>10 次原地转动）", len(_spins13a) > 10)
chk("13a) 目标始终不可见 -> 诚实返回 False", _ok13a is False)
chk("13a) 首次视觉判定时历史已攒到 >= vision_confirm_frames 帧（非空历史秒退）",
    _s13a.first_check_len is not None and _s13a.first_check_len >= _s13a.vision_confirm_frames)

# 13b) 冰箱在画面中：环视应看到并返回 True
_frames13b = [[{"label": "refrigerator", "confidence": 0.9,
                "bbox": [200, 100, 400, 400]}] for _ in range(400)]
_s13b, _ok13b, _b13b, _spins13b = _spin_search_server(_frames13b)
chk("13b) 目标在画面 -> 环视看到并返回 True", _ok13b is True)
chk("13b) 看到目标即立刻停止转动（不再空转整圈）", len(_spins13b) <= 1)

# 13c) 源码纪律：清空历史后必须紧跟 _wait_fresh_frames（防再退化成空历史秒退）
_src_search = _src[_src.index("def _start_360_visual_search"):]
_src_search = _src_search[:_src_search.index("def _bounded_visual_search")]
chk("13c) 源码清空 _yolo_history 后调用 _wait_fresh_frames",
    "_yolo_history = []" in _src_search and "_wait_fresh_frames(" in _src_search)
chk("13c) 清空历史的位置早于 _wait_fresh_frames",
    _src_search.index("_yolo_history = []") < _src_search.index("_wait_fresh_frames("))

# 13d) v10.7.0 伺服诊断日志：结构化 NAV107（task_id/各数据年龄/ID/速度/原因）
chk("13d) 伺服循环输出结构化 NAV107 诊断日志",
    "NAV107" in _src and "det_age" in _src and "scan_age" in _src
    and "capture_sync_delta" in _src)

# ================================================================
# 14) v10.6.3：bearing 口径必须【全链路唯一】= 左正右负
#     实车缺陷：_visual_status / _latest_target_observation 写成 off*hfov，比伺服
#     bbox_offset_to_bearing 少了负号 -> "到达视觉+激光双确认"与握手取距按【反方向】
#     采激光，读数在 2.35m / 0.82m 之间乱跳（见 00_bridge_20261015_154316.log）。
# ================================================================
def _yolo_msg(cx, fw=640.0, label="refrigerator"):
    return types.SimpleNamespace(data=json.dumps({
        "detections": [{"label": label, "confidence": 0.9,
                        "bbox": [cx - 50.0, 200.0, cx + 50.0, 400.0]}],
        "frame_width": fw}))


# 14a) 目标在图像左侧(cx=100) -> 三处口径都必须是【正】bearings
reset_ev()
srv = fresh_server()
srv.arrival_min_frames = 3
srv.arrival_camera_hfov = 70.0
srv.arrival_bbox_center_tol = 0.2
srv._yolo_history = []
for _ in range(3):
    srv._yolo_detections_cb(_yolo_msg(cx=100.0))
_vis = srv._visual_status({'refrigerator'})
_brg_latest, _ = srv._latest_target_observation(['refrigerator'])
_vsc_spec = importlib.util.spec_from_file_location(
    "vsc_objnav", os.path.join(_HERE, "..", "src", "visual_servo_core.py"))
_vsc = importlib.util.module_from_spec(_vsc_spec)
_vsc_spec.loader.exec_module(_vsc)
_brg_servo = _vsc.bbox_offset_to_bearing((100.0 / 640.0) - 0.5, math.radians(70.0))
chk("14a) 目标在图像左侧 -> _visual_status bearing 为正",
    _vis["bearing"] is not None and _vis["bearing"] > math.radians(10.0))
chk("14a) 目标在图像左侧 -> _latest_target_observation bearing 为正",
    _brg_latest is not None and _brg_latest > math.radians(10.0))
chk("14a) 三处 bearing 口径一致(同号同值)",
    _vis["bearing"] is not None and _brg_latest is not None and
    abs(_vis["bearing"] - _brg_latest) < 1e-9 and
    abs(_vis["bearing"] - _brg_servo) < 1e-9)

# 14b) 目标在图像右侧(cx=540) -> 必须是【负】bearing（与左侧相反）
srv._yolo_history = []
for _ in range(3):
    srv._yolo_detections_cb(_yolo_msg(cx=540.0))
_vis_r = srv._visual_status({'refrigerator'})
_brg_r, _ = srv._latest_target_observation(['refrigerator'])
chk("14b) 目标在图像右侧 -> 两处 bearing 均为负",
    _vis_r["bearing"] is not None and _vis_r["bearing"] < -math.radians(10.0) and
    _brg_r is not None and _brg_r < -math.radians(10.0))

# 14c) 源码纪律：这两个函数不得再出现无负号的 off*hfov 口径
chk("14c) 源码 _visual_status 内使用 -off * hfov（左正右负）",
    "-off * hfov" in _src or "- off * hfov" in _src)
chk("14c) 交接使用连续识别框的最新方位",
    abs(srv._handoff_track(['refrigerator'])[1] - _brg_r) < 1e-9)

# ================================================================
# 15) v10.6.3：同类出现多份矛盾坐标时，选"离车近"的那条
#     实车现场：两条 refrigerator 相距 3.01m，旧逻辑按 static score 选中了远处那条
#     (score 1.840，离真冰箱约1.4m)，而近处那条离车仅约0.36m。
#     两条都为稳定观测(obs>=patrol_min_obs=2)，仅靠 static score 无法区分。
# ================================================================
def _refr(id_, x, y, obs, conf, std=0.02):
    return {"id": id_, "x": x, "y": y, "obs_count": obs, "confidence": conf,
            "position_std": std, "verified": True, "radius": 0.35}


# 远的那条 static score 略高(conf 高)，近的那条离车近
# v10.7.0：物体导航只接受当前投影版本的语义图，夹具必须带 _meta.projection_version。
_NEAR_META = {"_meta": {"projection_version": "v10.7.0",
                        "origin_offset": {"x": 0.0, "y": 0.0, "yaw": 0.0}}}
_NEAR_MAP = dict(_NEAR_META, refrigerator=[
    _refr("far", -2.362, 0.758, 2, 0.92),
    _refr("near", 0.512, -0.144, 2, 0.80)])


def _pick_from(table, near_weight):
    s = fresh_server()
    # fresh_server 把 _find_object 桩成了常量 lambda，这里要测【真实选点逻辑】，先摘掉
    del s._find_object
    s._read_semantic_map = lambda: table
    s.nav_origin = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
    s.semantic_near_weight = near_weight
    s._resolve_query_categories = lambda q: (['refrigerator'], None)
    s._load_nav_origin = lambda: s.nav_origin
    return s._find_object('冰箱')


_far_only = _pick_from(_NEAR_MAP, 0.0)
_near_pref = _pick_from(_NEAR_MAP, 0.5)
chk("15a) near_weight=0 -> 退回纯 static score，选中 static 更高的远处那条(旧行为)",
    _far_only is not None and abs(_far_only[0] - (-2.362)) < 1e-6)
chk("15b) near_weight=0.5 -> 改选离车近的那条(0.512)",
    _near_pref is not None and abs(_near_pref[0] - 0.512) < 1e-6)

# 15c) 只有一条候选时，near_weight 不得把结果改坏
_single = dict(_NEAR_META, refrigerator=[_refr("only", -2.362, 0.758, 2, 0.92)])
_p1 = _pick_from(_single, 0.5)
chk("15c) 单候选时仍能正确返回", _p1 is not None and abs(_p1[0] - (-2.362)) < 1e-6)

# 15d) 实车关键回归：近处那条只有 obs=1 时，旧代码根本不会把它纳入比较
#      (先只在 obs>=patrol_min_obs 里挑，挑了就直接返回) -> 车被派去 1.4m 外。
_mixed = dict(_NEAR_META, refrigerator=[
    _refr("far", -2.362, 0.758, 2, 0.92),
    _refr("near", 0.512, -0.144, 1, 0.80, 0.0)])
_pm = _pick_from(_mixed, 0.5)
chk("15d) 有稳定条目时优先稳定条目（保持旧安全语义）",
    _pm is not None and abs(_pm[0] - (-2.362)) < 1e-6)
# v10.7.0：只有 obs=1 的条目时不再导航 —— 单次观测无法证明物体身份，
# 把车派过去只会重演"到柜子前报到达冰箱"。这里要求诚实返回 None。
_only_unstable = dict(_NEAR_META, refrigerator=[
    _refr("near", 0.512, -0.144, 1, 0.80, 0.0)])
_pu = _pick_from(_only_unstable, 0.5)
chk("15e) 只有 obs=1 的条目 -> 拒绝导航(不再把单次观测当目标)",
    _pu is None)

# ================================================================
# 16) semantic_mapper "单次观测落盘" 参数纪律
#     v10.6.3 曾把 launch 里的 single_obs_static_conf 抬到 1.1（=禁用单次落盘），
#     实车后果（00_bridge_20261015_161745.log + limo_mapping.log）：
#       整趟建图 17 条 "新物体"，但每次都是 "保存物体层: 0 个已验证物体"
#       -> semantic_map.json 只剩 _meta -> _find_object 返回 None -> 导航直接失败。
#     原因：检测落点分散，_merge_or_add 的 0.60m 合并半径内合不出 obs>=4 的条目，
#     唯一能兜底的"单次高置信"通道又被 1.1 关死。v10.6.4 已回退。
#     本组用例锁死"兜底必须可用"，防止再次踩同一个坑。
# ================================================================
_sm_path = os.path.join(_HERE, "..", "src", "semantic_mapper.py")
_sm_src = io.open(_sm_path, encoding="utf-8").read()
chk("16a) semantic_mapper 保留了'单次高置信落盘'兜底分支",
    "single_obs_static_conf" in _sm_src and "NAVIGABLE_FURNITURE" in _sm_src)
chk("16b) semantic_mapper 支持 fresh_start 清旧图",
    "fresh_start" in _sm_src and "忽略旧 semantic_map.json" in _sm_src)
chk("16c) semantic_mapper 聚类门限按物体尺寸自适应",
    "_consolidate_threshold" in _sm_src and "consolidate_use_object_size" in _sm_src)

# 16d) 关键纪律：真正会跑建图的 launch 必须把兜底门限设在可触达范围（<=0.8），
#      绝不能是 1.1（置信度上限 1.0，等于永久关闭）。
_LAUNCH_VALUES = {
    "bridge_mapping.launch": 0.75,
    "bridge_mapping_karto.launch": 0.55,
    "bridge_mapping_rtab.launch": 0.75,
    "bridge_mapping_gmapping.launch": 0.55,
    "bridge_mapping_explorelite.launch": 0.55,
}
for _lf, _want in _LAUNCH_VALUES.items():
    _lp = os.path.join(_HERE, "..", "launch", _lf)
    if not os.path.isfile(_lp):
        continue
    _lt = io.open(_lp, encoding="utf-8").read()
    if 'type="semantic_mapper.py"' not in _lt:
        continue
    import re as _re
    _m = _re.search(r'name="single_obs_static_conf"\s+value="([0-9.]+)"', _lt)
    chk("16d) %s single_obs_static_conf=%.2f（兜底可用，非 1.1）" % (_lf, _want),
        _m is not None and abs(float(_m.group(1)) - _want) < 1e-9)

# v10.7.0：独立建图也允许单次 candidate，但 verified 仍至少要求两次观测。
_lt_auto = io.open(os.path.join(_HERE, "..", "launch", "01_auto_explore.launch"),
                   encoding="utf-8").read()
import xml.etree.ElementTree as _ET
_auto_semantic = next(n for n in _ET.fromstring(_lt_auto).iter("node")
                      if n.get("type") == "semantic_mapper.py")
_auto_params = {p.get("name"): p.get("value") for p in _auto_semantic.findall("param")}
chk("16d2) 01_auto_explore 保留高置信candidate，verified需多次",
    0 <= float(_auto_params.get("single_obs_static_conf", "2")) <= 1
    and int(_auto_params.get("min_persist_obs", "0")) >= 2)

# 16e) 行为测试：聚类门限必须随物体尺寸自适应放宽（反建图冰箱被拆成两条的直接对策）
# semantic_mapper 依赖 nav_msgs/visualization_msgs 等消息包，本文件此前未桩，补齐后导入
for _mn in ("nav_msgs", "nav_msgs.msg", "visualization_msgs", "visualization_msgs.msg"):
    if _mn not in sys.modules:
        sys.modules[_mn] = types.ModuleType(_mn)
sys.modules["nav_msgs.msg"].Odometry = type("Odometry", (), {})
sys.modules["visualization_msgs.msg"].Marker = _Any
sys.modules["visualization_msgs.msg"].MarkerArray = _Any
lhg.msg.SemanticObject = type("SemanticObject", (), {})
_sm_spec = importlib.util.spec_from_file_location(
    "semmap_objnav", os.path.join(_HERE, "..", "src", "semantic_mapper.py"))
_sm = importlib.util.module_from_spec(_sm_spec)
_sm_spec.loader.exec_module(_sm)
_SMEntry = _sm.SemanticObjectEntry


def _set_obs(entry, n):
    """v10.7.0：同时设置 obs_count 与"唯一采集帧"集合。

    生产里 obs_count 只在新采集帧上增长，而 verified 用的是 unique_obs_count
    （= _observation_keys 的大小）。直接写 obs_count 的夹具必须同步补 key，
    否则会被正确判为"未验证"。
    """
    entry.obs_count = int(n)
    _set_obs.counter += 1
    entry._observation_keys = {("test", _set_obs.counter, i) for i in range(int(n))}
    return entry


_set_obs.counter = 0


class _SMStub(object):
    """只提供聚类所需属性的桩（真实闸门逻辑用 SemanticMapper 的未绑定方法）。"""
    pass


def _sm_stub(consolidate_dist=2.5, use_size=True):
    st = _SMStub()
    st.consolidate_enabled = True
    st.consolidate_dist = consolidate_dist
    st.consolidate_use_object_size = use_size
    st.merge_loc_margin = 0.25
    # v10.7.0：_consolidate_threshold 现在取 min(consolidate_dist, 在线合并半径, region_cap)，
    # 而 _merge_radius 会读 merge_dist / OBJECT_RADIUS，桩必须与真实 __init__ 保持同名字段。
    st.merge_dist = 0.8
    # _consolidate_clusters 的"先模拟 std 再提交"会读这些验证门限
    st.max_position_std = 0.20
    # v10.7.0：合并准入用独立阈值（默认 0.35），与落盘验证的 0.20 分开
    st.merge_max_position_std = 0.35
    st.min_persist_obs = 2
    st.min_obs_span_sec = 3.0
    st.single_obs_static_conf = 1.1
    st.semantic_map = {}
    # v10.6.5：区域化聚类还需要这些属性/方法，绑真实实现
    st.merge_bearing_tol_deg = 40.0
    st.merge_position_alpha = 0.5
    for _n in ("_region_cap", "_effective_merge_radius", "is_consistent",
               "_entry_centroid", "_bearing_from_centroid", "_entry_verified",
               "_merge_std_limit", "_merge_radius", "_consolidate_threshold",
               "_consolidate_clusters"):
        _f = getattr(_sm.SemanticMapper, _n)
        setattr(st, _n, _f.__get__(st, type(st)))
    st._ang_diff = _sm.SemanticMapper._ang_diff   # staticmethod
    return st


# v10.7.0：二次聚类门限 = min(consolidate_dist, 在线合并半径, region_cap)，
# 即"离线合并绝不能比在线空间闸更宽松"（旧实现取 max 放宽到 1.65m，
# 反而把 2m 外两个独立大件并到中间点）。
def _thr(st, a, b):
    return _sm.SemanticMapper._consolidate_threshold(st, a, b)


_ea = _SMEntry("refrigerator", 0.0, 0.0, 0.9, 0, radius=0.35)
_eb = _SMEntry("refrigerator", 2.0, 0.0, 0.9, 0, radius=0.35)
_e_s1 = _SMEntry("cup", 0.0, 0.0, 0.9, 0, radius=0.05)
_e_s2 = _SMEntry("cup", 1.5, 0.0, 0.9, 0, radius=0.05)

_st_big = _sm_stub(2.5, True)
_thr_big = _thr(_st_big, _ea, _eb)
chk("16e) 大件门限不超过在线合并半径/区域上限",
    _thr_big <= _st_big.merge_dist + 1e-9 and _thr_big <= _st_big._region_cap("refrigerator") + 1e-9)
chk("16e) 大件门限不超过固定 consolidate_dist", _thr_big <= 2.5 + 1e-9)

# 小物体(radius=0.05) -> 不会因为尺寸而放宽到超过在线闸
_st_s = _sm_stub(1.0, True)
_thr_s = _thr(_st_s, _e_s1, _e_s2)
chk("16e) 小件门限同样受在线闸约束",
    _thr_s <= _st_s.merge_dist + 1e-9 and _thr_s <= 1.0 + 1e-9)

# 关掉自适应 -> 语义不变（门限仍由同一组上界决定，可回滚）
_st_off = _sm_stub(1.0, False)
_thr_off = _thr(_st_off, _ea, _eb)
chk("16e) consolidate_use_object_size=false 不影响门限上界",
    _thr_off <= _st_off.merge_dist + 1e-9 and _thr_off <= 1.0 + 1e-9)

# 行为验证：v10.6.5 用【区域上限】约束聚类，不允许把两个独立物体并成一条
_real = _sm_stub(2.5, True)


def _mk_pair(cls, x1, x2, r=0.35):
    a = _SMEntry(cls, x1, 0.0, 0.9, 0, radius=r)
    b = _SMEntry(cls, x2, 0.0, 0.9, 0, radius=r)
    _set_obs(a, 2)
    _set_obs(b, 2)
    return a, b


# (1) 两条零内部散布、中心相距 0.4m 的条目 -> 属于同一物体的正常投影散布，
#     应被并成一条区域（合并准入阈值 merge_max_position_std=0.35）。
_a1, _a2 = _mk_pair("refrigerator", 0.0, 0.4)
_real.semantic_map = {"refrigerator": [_a1, _a2]}
_merged = _sm.SemanticMapper._consolidate_clusters(_real)
chk("16e) 同物体散布0.4m -> 合并成1条区域",
    _merged >= 1 and len(_real.semantic_map["refrigerator"]) == 1)
# 合并后区域半径有界（不超过该类别上限 0.80）
_after = _real.semantic_map["refrigerator"][0]
chk("16e) 合并后 region_radius 不超过类别上限 0.80",
    abs(getattr(_after, 'region_radius', 0.0)) <= 0.80 + 1e-9)

# (2) 相距 2.0m 的同名大件 -> 超出区域上限之和，不再被并成一条
#     （旧实现会用 2.5m 门限并掉，导致中心点被拉到两个物体中间而失真）
_b1, _b2 = _mk_pair("refrigerator", 0.0, 2.0)
_real.semantic_map = {"refrigerator": [_b1, _b2]}
_merged2 = _sm.SemanticMapper._consolidate_clusters(_real)
chk("16e) 相距2.0m 超过区域上限 -> 保持2条(不被并到中间点)", _merged2 == 0 and
    len(_real.semantic_map["refrigerator"]) == 2)

# (3) 多把椅子：0.8m 间距不得并成一把
_c1, _c2 = _mk_pair("chair", 0.0, 0.8, r=0.20)
_real.semantic_map = {"chair": [_c1, _c2]}
_mergedc = _sm.SemanticMapper._consolidate_clusters(_real)
chk("16e) 多把椅子: 相距0.8m 不会被并成一把（保留2把）", _mergedc == 0 and
    len(_real.semantic_map["chair"]) == 2)

# (4) 同一把椅子的抖动(0.2m)应被吸收
_d1, _d2 = _mk_pair("chair", 0.0, 0.2, r=0.20)
_real.semantic_map = {"chair": [_d1, _d2]}
_mergedd = _sm.SemanticMapper._consolidate_clusters(_real)
chk("16e) 同一把椅子抖动0.2m -> 合并成1条", _mergedd >= 1 and
    len(_real.semantic_map["chair"]) == 1)

# 17) v10.6.3：近距视觉记忆 latch 放宽到 align_forward_tol(12°)
#     实车：目标在 7~28° 摆动时 latch 一直不触发 -> 每次丢框都走普通 SEARCH 摆动
#     -> 左右摇摆、越摇越偏。安全不变：仍只在激光进停驻窗口才 DOCKED。
_cfg17 = _vsc.ServoConfig()
_vs17 = _vsc.VisualServoCore(_cfg17)
_vs17.reset(now=0.0)
# 偏 10°（>bearing_center_tol=6°，<align_forward_tol=12°）且激光已近 -> 应建立近距记忆
_vs17.observe(True, math.radians(10.0), 0.55, now=0.0, fill_x=0.4)
chk("17a) 偏10°但激光0.55m -> 已建立近距视觉记忆(修复前不会)",
    _vs17._near_memory is True)

# 偏 20°（>align_forward_tol）-> 还没到"允许前进"的阶段，不该 latch
_vs17b = _vsc.VisualServoCore(_cfg17)
_vs17b.reset(now=0.0)
_vs17b.observe(True, math.radians(20.0), 0.55, now=0.0, fill_x=0.4)
chk("17b) 偏20°(超出12°可前进角) -> 不建立近距记忆，先对正", _vs17b._near_memory is False)

# 近距记忆下丢框且激光仍在近距 -> 不转不搜索（这正是消除摇摆的关键）
_d17 = _vs17.observe(False, None, 0.50, now=0.1)
chk("17c) 近距记忆下丢框 -> 不转向(不摆动搜索)", abs(_d17.wz) < 1e-9)
chk("17d) 近距记忆下丢框 -> 仍以激光锚定继续逼近/等待", _d17.state == _vsc.STATE_APPROACH)

# 安全不变式（v10.7.0 收紧）：近距记忆只允许"短暂零速等待"，不得凭激光距离
# 单独宣布到达 —— 那正是"到柜子前报到达冰箱"的成因。丢框持续后必须诚实失败。
_vs17c = _vsc.VisualServoCore(_cfg17)
_vs17c.reset(now=0.0)
_vs17c.observe(True, math.radians(10.0), 0.55, now=0.0, fill_x=0.4)   # 建立记忆
_done = None
_any_success = False
for _k in range(1, 40):
    _done = _vs17c.observe(False, None, 0.30, now=_k * 0.1)          # 丢框但激光0.30m
    _any_success = _any_success or bool(_done.success)
    if _done.done:
        break
chk("17e) 近距记忆丢框 + 激光0.30m -> 绝不凭激光宣布成功", _any_success is False)
chk("17e) 近距记忆丢框持续 -> 在等待窗口内诚实失败(ABORT)",
    _done is not None and _done.done and _done.state == _vsc.STATE_ABORT)
# 反向：激光一直很远(2m)时，近距记忆不得宣布到达；连续丢失后应诚实 ABORT
_vs17d = _vsc.VisualServoCore(_cfg17)
_vs17d.reset(now=0.0)
_vs17d.observe(True, math.radians(10.0), 0.55, now=0.0, fill_x=0.4)
_never_docked = True
_aborted = False
for _k in range(1, 40):
    _dd = _vs17d.observe(False, None, 2.0, now=_k * 0.1)
    if _dd.done:
        if _dd.success:
            _never_docked = False
        else:
            _aborted = True
        break
chk("17f) 近距记忆 + 激光2.0m -> 绝不宣布到达(不谎报)", _never_docked)
chk("17f) 近距记忆 + 激光一直远 -> 连续丢失后诚实 ABORT", _aborted)

# 16f) 行为测试（这一组直接锁定实车那次"空语义图"）：
#      三重门限下，obs=1 但置信度够高的真实大件必须能被保留，
#      否则 semantic_map.json 会被清成空的。
def _keep_stub(persist=4, single=0.75):
    st = _SMStub()
    st.min_persist_obs = persist
    st.max_position_std = 0.20
    st.min_obs_span_sec = 3.0
    st.single_obs_static_conf = single
    # v10.7.0：保留判定拆成 _entry_should_keep -> _entry_verified，桩要绑真实实现
    st._entry_verified = _sm.SemanticMapper._entry_verified.__get__(st, type(st))
    return st


_keep = _sm.SemanticMapper._entry_should_keep
_single_fridge = _SMEntry("refrigerator", -1.0, 0.0, 0.80, 0, radius=0.35)
chk("16f) obs=1 conf=0.80 的冰箱在 0.75 门限下被保留（实车需要的兜底）",
    _keep(_keep_stub(4, 0.75), "refrigerator", _single_fridge) is True)
chk("16f) 同一前提下门限若被抬到 1.1(=v10.6.3 的错) 则被滤除 -> 整图会变空",
    _keep(_keep_stub(4, 1.1), "refrigerator", _single_fridge) is False)

# 多观测且稳定的条目走第一条门限，不受 single_obs_static_conf 影响
_multi = _SMEntry("refrigerator", -1.0, 0.0, 0.80, 0, radius=0.35)
_set_obs(_multi, 4)
_multi.first_seen = 0.0
_multi.timestamp = 5.0          # obs_span() = timestamp - first_seen = 5s >= min_obs_span_sec
_multi._obs_xy = [(-1.0, 0.0)] * 4
_multi._recompute_std()
chk("16f) obs=4 且 span=5s 的条目在 1.1 下仍保留（第一条门限生效）",
    _keep(_keep_stub(4, 1.1), "refrigerator", _multi) is True)

# 复刻实车：5 个冰箱落点全是 obs=1；门限 0.75 应至少留下一些，1.1 则一个不留
_real_dets = [(-2.10, -1.33), (-1.89, -0.29), (-3.61, -0.44),
              (-0.92, -0.39), (-2.81, 0.36)]
for _thr, _expect_any in ((0.75, True), (1.1, False)):
    _st = _keep_stub(4, _thr)
    _kept = 0
    for _x, _y in _real_dets:
        _e = _SMEntry("refrigerator", _x, _y, 0.80, 0, radius=0.35)
        if _keep(_st, "refrigerator", _e):
            _kept += 1
    if _expect_any:
        chk("16f) 实车5个落点在 0.75 门限下保留 %d 条(>0，图不为空)" % _kept, _kept > 0)
    else:
        chk("16f) 实车5个落点在 1.1 门限下保留 %d 条(=0，即实车空图复现)" % _kept,
            _kept == 0)

# ================================================================
# 18) v10.6.5 核心需求：区域化建图 —— "同一物体吸收散布" + "多个物体各自成条"
#     用户明确要求：只需要一个大概方位/半径区域，到达后再精准识别导航；
#     但一个家里肯定不止一把椅子，绝不能把多把椅子并成一把。
# ================================================================
def _merge_stub():
    st = _sm_stub(2.5, True)
    st.keep = True
    # 走真实 _merge_or_add 路径还需要这些
    st._now = (lambda: time.time())
    _fn = getattr(_sm.SemanticMapper, '_merge_or_add')
    setattr(st, '_merge_or_add', _fn.__get__(st, type(st)))
    return st


def _observe(st, cls, x, y, conf=0.9, pose=None):
    """按真实 _merge_or_add 路径喂一次观测。

    pose 是"观测时车在 map 系的位姿"。v10.7.0 的方位一致性闸会用
    last_seen_pose 把"当时车在哪"算进去；若固定成 (0,0,0) 而物体坐标差 0.6m，
    等价于"车没动却看到物体瞬移"，被闸门拒绝才是正确行为。
    """
    pose = pose or {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
    _sm.SemanticMapper._merge_or_add(st, cls, x, y, conf, pose)


# 18a) 同一台冰箱、车绕它移动、投影有 0.6m 散布 -> 应合成 1 条区域
_st = _merge_stub()
# 车在物体周围 1.2~1.5m 处、始终朝向物体；投影点因测距/方位误差散布 0.6m。
_VIEWS = (((0.0, 0.0), (1.2, 0.0, math.pi)),
          ((0.3, 0.1), (1.3, 0.6, math.pi * 1.15)),
          ((-0.2, 0.25), (1.0, -0.7, math.pi * 0.85)),
          ((0.15, -0.2), (1.5, -0.1, math.pi * 1.05)))
for (_dx, _dy), (_px, _py, _pyaw) in _VIEWS:
    _observe(_st, "refrigerator", _dx, _dy,
             pose={'x': _px, 'y': _py, 'yaw': _pyaw})
_ents = _st.semantic_map["refrigerator"]
chk("18a) 同一台冰箱(车绕行观测,散布0.6m) -> 合成1条区域（不是4条）", len(_ents) == 1)
chk("18a) 区域半径有界(<=0.80m 类别上限)",
    len(_ents) == 1 and float(_ents[0].region_radius) <= 0.80 + 1e-9)

# 18b) 【用户核心场景】一个房间 3 把椅子，两两相距 0.8m -> 必须是 3 条，不能并成 1 把
_st2 = _merge_stub()
for _cx in (-0.8, 0.0, 0.8):
    _observe(_st2, "chair", _cx, 1.5)
_ce = _st2.semantic_map["chair"]
chk("18b) 3把椅子(间距0.8m) -> 保留3条，绝不并成一把", len(_ce) == 3)

# 18c) 同一把椅子的抖动 0.15m -> 仍只 1 条
_st3 = _merge_stub()
for _dx in (0.0, 0.08, -0.07, 0.05):
    _observe(_st3, "chair", _dx, 1.5)
chk("18c) 同一把椅子抖动0.15m -> 合成1条", len(_st3.semantic_map["chair"]) == 1)

# 18d) 两把椅子相距 0.5m（小于冰箱类上限，但大于椅子类上限 0.55*? ）-> 仍应分开
#      chairs 区域上限 0.55 -> 两条区域半径之和 1.10；务必不因门限放宽而误并
_st4 = _merge_stub()
_observe(_st4, "chair", 0.0, 1.5)
_observe(_st4, "chair", 0.5, 1.5)
chk("18d) 两把椅子相距0.5m -> 保持2条（不因放宽门限而误并）",
    len(_st4.semantic_map["chair"]) == 2)

# 18e) 落盘必须带 region_radius（导航需要它判断"到达哪个区域"）
_st5 = _merge_stub()
_observe(_st5, "refrigerator", -1.0, 0.0)
_e5 = _st5.semantic_map["refrigerator"][0]
chk("18e) 条目带 region_radius 字段供导航使用",
    hasattr(_e5, 'region_radius') and float(_e5.region_radius) > 0.0)

# ================================================================
# 19) v10.6.5 导航侧：同类多区域 -> 返回多个候选，逐个尝试
# ================================================================
_MULTI_META = {"_meta": {"projection_version": "v10.7.0",
                        "origin_offset": {"x": 0.0, "y": 0.0, "yaw": 0.0}}}
_MULTI_MAP = dict(_MULTI_META, chair=[
    {"id": "chair_1", "x": 2.0, "y": 0.0, "obs_count": 3, "confidence": 0.9,
     "position_std": 0.02, "verified": True, "radius": 0.20, "region_radius": 0.30},
    {"id": "chair_2", "x": 0.5, "y": 0.0, "obs_count": 3, "confidence": 0.9,
     "position_std": 0.02, "verified": True, "radius": 0.20, "region_radius": 0.30},
    {"id": "chair_3", "x": -2.0, "y": 0.0, "obs_count": 3, "confidence": 0.9,
     "position_std": 0.02, "verified": True, "radius": 0.20, "region_radius": 0.30},
])


def _cands_server(table):
    s = fresh_server()
    del s._find_object
    s._read_semantic_map = lambda: table
    s.nav_origin = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
    s._load_nav_origin = lambda: s.nav_origin
    s._resolve_query_categories = lambda q: (['chair'], None)
    return s


_cs = _cands_server(_MULTI_MAP)
_cs.semantic_near_weight = 0.5
_cands = _cs._find_object_candidates('椅子')
chk("19a) 3把椅子 -> 返回3个候选区域", isinstance(_cands, list) and len(_cands) == 3)
chk("19b) 候选按综合分降序（近的优先）",
    len(_cands) == 3 and _cands[0]['sx'] == 0.5)
chk("19c) 每个候选都带 map 系坐标与区域半径",
    all(('mx' in c and 'my' in c and 'region_radius' in c) for c in _cands))
chk("19d) _find_object 仍返回单选最高分(旧契约不破坏)",
    _cs._find_object('椅子') is not None and abs(_cs._find_object('椅子')[0] - 0.5) < 1e-6)

# 19e) 第一个候选对接失败 -> 应换第二个候选继续尝试，而不是直接整体失败
reset_ev()
srv = _cands_server(_MULTI_MAP)
srv.semantic_near_weight = 0.5
srv._start_360_visual_search = lambda cats: (False, None)
srv._start_nav = lambda: True
srv._approach_pose_for_standoff = lambda x, y, e=None, standoff=None: (x, y, 0.0)
_coarse_calls = []


def _coarse(x, y, yaw, cats, timeout=None):
    _coarse_calls.append((x, y))
    return ("ARRIVED", "arrived")
srv._send_coarse_goal_and_wait = _coarse
_dock_calls = []


def _dock(label, cats):
    _dock_calls.append(label)
    # 前两次对接失败，第三次成功
    return (len(_dock_calls) >= 3), ("ok" if len(_dock_calls) >= 3 else "ABORT(lost)")
srv._visual_servo_dock = _dock
srv._bounded_visual_search = lambda cats: (False, None)
srv._goto_worker_vision('椅子', (0.5, 0.0, 'chair', _MULTI_MAP['chair'][1]))
chk("19e) 多候选逐个尝试：对接了3次(前2个区域失败后换第3个)", len(_dock_calls) == 3)
chk("19e) 粗导航也去了3个区域", len(_coarse_calls) == 3)
chk("19e) 最终成功 -> 推 arrived", 'arrived' in states(srv))

# 19f) 所有候选都失败 -> 诚实 failed，且说明尝试了几个区域
reset_ev()
srv2 = _cands_server(_MULTI_MAP)
srv2.semantic_near_weight = 0.5
srv2._start_360_visual_search = lambda cats: (False, None)
srv2._start_nav = lambda: True
srv2._approach_pose_for_standoff = lambda x, y, e=None, standoff=None: (x, y, 0.0)
srv2._send_coarse_goal_and_wait = lambda x, y, yaw, cats, timeout=None: ("ARRIVED", "arrived")
srv2._visual_servo_dock = lambda label, cats: (False, "ABORT(lost)")
srv2._bounded_visual_search = lambda cats: (False, None)
srv2._goto_worker_vision('椅子', (0.5, 0.0, 'chair', _MULTI_MAP['chair'][1]))
chk("19f) 全部候选失败 -> 推 failed（不谎报到达）", 'failed' in states(srv2))
chk("19f) 全部候选失败 -> 绝不推 arrived", 'arrived' not in states(srv2))
chk("19f) 失败文案说明尝试了3个区域",
    any('3' in str(d.get('message', '')) and '候选区域' in str(d.get('message', ''))
        for d in EV['push']))

# ================================================================
# 20) v10.8.10：激光 vs 地图 一致性校验闸
#     实车 16:52 那趟的根因：地图说起点前方 1.35m 畅通，实车激光却报前向 0.18m 被挡。
#     move_base 据此规划出穿过真实障碍的路径 -> 激光急停×3 -> 振荡中止 -> 车一步没走对。
#     这里用合成地图精确复刻该场景，验证闸门能拦住。
# ================================================================
class _FakeScan(object):
    def __init__(self, n=180, r=1.0, rmin=0.08, rmax=8.0):
        self.ranges = [r] * n
        self.angle_min = -math.pi / 2.0
        self.angle_increment = math.pi / (n - 1)
        self.range_min = rmin
        self.range_max = rmax


class _FakeGrid(object):
    """构造：世界 (0,0) 附近一条沿 y 轴的墙在 x = wall_x，其余 free。"""

    def __init__(self, wall_x, res=0.05, half=6.0):
        self.res, self.half = res, half
        self.W = int(2 * half / res)
        self.H = self.W
        self.ox, self.oy = -half, -half
        self.wall_x = wall_x
        data = bytearray(self.W * self.H)   # 0 = free
        for py in range(self.H):
            wy = self.oy + (py + 0.5) * res
            for px in range(self.W):
                wx = self.ox + (px + 0.5) * res
                if wx >= wall_x:
                    data[py * self.W + px] = 100
        self.data = list(data)
        self.grid = (self.W, self.H, self.res, self.ox, self.oy, self.data)


def _scan_from_map(g, n=180, rmin=0.08, rmax=8.0, bias=0.0):
    """按地图射线投射生成【与该地图自洽】的激光帧。

    bias=0   -> 完全一致（激光测到地图上第一个障碍的真实距离）
    bias>0   -> 模拟"车以为自己在 pose0，其实偏了 bias 米"：
                激光实测比地图在该方向的距离近 bias 米
    """
    W, H, res, ox, oy, data = g.grid
    ranges = []
    for i in range(n):
        ang = -math.pi / 2.0 + math.pi * i / (n - 1.0)
        d = 0.15
        found = rmax
        while d <= rmax:
            px = int((d * math.cos(ang) - ox) / res)
            py = int((d * math.sin(ang) - oy) / res)
            v = data[py * W + px] if (0 <= px < W and 0 <= py < H) else -1
            if v >= 65:
                found = d
                break
            d += max(res * 0.5, 0.05)
        r = found - bias
        if r < rmin:
            r = rmin
        ranges.append(r)
    sc = _FakeScan(n=n, r=1.0, rmin=rmin, rmax=rmax)
    sc.ranges = ranges
    sc.angle_min = -math.pi / 2.0
    sc.angle_increment = math.pi / (n - 1.0)
    return sc


def _nav_gate_stub(wall_x, bias=0.0, scan_r=None):
    s = fresh_server()
    g = _FakeGrid(wall_x)
    s._latest_grid = g.grid
    s._latest_scan = (sc if False else
                      (_scan_from_map(g, bias=bias) if scan_r is None else _FakeScan(r=scan_r)))
    s.robot_pose = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
    s._latest_scan.header = types.SimpleNamespace(frame_id='base_link')
    s._scan_age = lambda: 0.
    s._pose_fresh = lambda: True
    s.scan_map_check_enabled = True
    s.scan_map_mismatch_tol = 0.15
    s.scan_map_mismatch_tol_m = 0.50
    return s, g


# (a) 激光与地图自洽 -> mismatch≈0，放行
_s_a, _g_a = _nav_gate_stub(wall_x=1.35, bias=0.0)
_r_a, _d_a = _s_a.scan_map_mismatch()
chk("20a) 激光与地图自洽 -> mismatch≈0", _r_a is not None and _r_a < 0.05)
chk("20a) 自洽时闸门放行", _s_a._scan_map_gate()[0] is True)

# (b) 【复刻实车根因】车以为自己在 pose0，实际偏了 1.0m：
#     激光处处比地图近 1.0m >> 容差 0.5m -> mismatch 高 -> 必须拦住
_s_b, _g_b = _nav_gate_stub(wall_x=1.35, bias=1.0)
_r_b, _d_b = _s_b.scan_map_mismatch()
chk("20b) 定位偏1.0m(激光处处比地图近) -> mismatch 很高",
    _r_b is not None and _r_b > 0.5)
_ok_b, _msg_b = _s_b._scan_map_gate()
chk("20b) 该场景闸门必须拒绝导航（实车根因）", _ok_b is False)
chk("20b) 拒绝文案说明【定位与地图不一致】",
    _ok_b is False and "endpoint match" in _msg_b)

# (b2) 小偏差 0.3m（< 容差 0.5m）不应误拦
_s_b2, _g_b2 = _nav_gate_stub(wall_x=1.35, bias=0.3)
_r_b2, _ = _s_b2.scan_map_mismatch()
chk("20b2) 偏差0.3m(<容差0.5m) -> 不误拦", _s_b2._scan_map_gate()[0] is True)

# (c) 关掉闸门时（可回滚）不拦
_s_c, _g_c = _nav_gate_stub(wall_x=1.35, scan_r=0.18)
_s_c.scan_map_check_enabled = False
chk("20c) scan_map_check_enabled=false 时放行（可回滚）",
    _s_c._scan_map_gate()[0] is True)

# (d) 缺帧时不误拦（返回 None -> 放行并告警）
_s_d = fresh_server()
_s_d._latest_grid = None
_s_d._latest_scan = _FakeScan(r=1.0)
_s_d.robot_pose = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
chk("20d) 无 /map 帧 -> 不误拦", _s_d.scan_map_mismatch()[0] is None)
_s_d.scan_map_check_enabled = True
_s_d.scan_map_mismatch_tol = 0.15
chk("20d) 无 /map 帧 -> 拒绝且不崩", _s_d._scan_map_gate()[0] is False)

# (e) 订阅与默认参数存在
_bridge_src = io.open(os.path.join(_HERE, "..", "src", "tcp_control_server.py"),
                      encoding="utf-8").read()
chk("20e) 已订阅 /map(OccupancyGrid)",
    "Subscriber('/map', OccupancyGrid" in _bridge_src)
chk("20e) 一致性校验默认开启且阈值可配",
    "scan_map_check_enabled', True" in _bridge_src and
    "scan_map_mismatch_tol', 0.15" in _bridge_src)
chk("20e) 闸门已接入 _start_nav（重定位通过后）",
    "_scan_map_gate()" in _bridge_src)

# ================================================================
# 21) v10.8.10：到达带内不再前进 + 急停通道放开有界转向
#     实车根因（00_bridge_20261016_163438.log）：
#       t=5.1s 距冰箱 0.43m、bearing=-10°(>6° 未对正) -> _approach_command 仍给
#              vx=0.07 继续蹭 -> 激光急停巡检到"前向0.18m" -> EMERGENCY 接管
#       t=6.2~13.7s EMERGENCY 期间 wz 被压成 0（旧实现）-> 车不能转向重捕 ->
#              连续丢框 loss=10 -> ABORT。车其实已经开到了冰箱跟前。
# ================================================================
_cfg21 = _vsc.ServoConfig()
_vs21 = _vsc.VisualServoCore(_cfg21)
_vs21.reset(now=0.0)
_d40 = _vs21.observe(True, math.radians(10.0), 0.40, now=0.0, fill_x=0.17)
chk("21a) 到达带内且未对正 -> vx 必须为 0（不再蹭前进触发急停）", _d40.vx == 0.0)
chk("21a) 到达带内且未对正 -> 仍允许转向重新对正", abs(_d40.wz) > 0.0)

_vs22 = _vsc.VisualServoCore(_cfg21)
_vs22.reset(now=0.0)
# 已对正且在 0.35~0.42 蠕动带：应极慢蠕动靠到停驻窗口，而不是原地不动
_d42 = _vs22.observe(True, math.radians(4.0), 0.40, now=0.0, fill_x=0.17)
chk("21b) 对正+到蠕动带(0.40) -> 极慢蠕动(fine_vx)靠向 0.30",
    0.0 < _d42.vx <= _cfg21.fine_vx + 1e-9)
# 进入停驻窗口 0.30±0.05 -> 连续 confirm_frames 帧后 DOCKED
_done22 = None
for _k in range(1, 12):
    _done22 = _vs22.observe(True, math.radians(4.0), 0.32, now=_k * 0.1, fill_x=0.17)
    if _done22.done:
        break
chk("21b) 停驻窗口+对正 -> 连续确认后 DOCKED(主动停在自己的停驻位)",
    _done22 is not None and _done22.success)
chk("21b) DOCKED 时不再前进(不越过 hard_stop 冲撞)",
    _done22 is not None and _done22.vx == 0.0)

_vs23 = _vsc.VisualServoCore(_cfg21)
_vs23.reset(now=0.0)
_d23 = _vs23.observe(True, math.radians(3.0), 1.50, now=0.0, fill_x=0.10)
chk("21c) 远处(1.5m)仍正常前进(未把对接功能改废)", _d23.vx > 0.0)

# v10.7.0：安全闸已重写（许可锁存 + 健康分轴），不再按旧源码字符串断言，
# 改为直接驱动真实 _make_out 验证 emergency 通道的行为契约。
_gate_mod = None
try:
    _g_spec = importlib.util.spec_from_file_location(
        "gate_objnav", os.path.join(_HERE, "..", "src", "cmd_vel_safety_gate.py"))
    _gate_mod = importlib.util.module_from_spec(_g_spec)
    _g_spec.loader.exec_module(_gate_mod)
except Exception:
    _gate_mod = None


class _GateStub(object):
    max_linear = 0.20
    manual_back = 0.15
    auto_back = 0.0
    emergency_back = 0.0
    manual_angular = 0.80
    auto_angular = 0.60
    cnt_back_cut = cnt_fwd_cut = cnt_ang_cut = 0
    require_safety_health = False
    health = None
    health_stamp = None
    _limits = _gate_mod.CmdVelSafetyGate._limits
    clamp_twist = _gate_mod.CmdVelSafetyGate.clamp_twist
    _make_out = _gate_mod.CmdVelSafetyGate._make_out
    _valid_twist = staticmethod(_gate_mod.CmdVelSafetyGate._valid_twist)
    _health_ok = lambda self, now=None: True


_gs = _GateStub()
_em = Twist()
_em.linear.x = 0.15          # 越界前进
_em.angular.z = 0.9          # 越界转向
_em_out, _ = _gs._make_out('emergency', _em)
chk("21d) emergency 通道允许有界转向(clamp 到 auto_angular)",
    abs(_em_out.angular.z - 0.60) < 1e-9)
chk("21d) emergency 通道仍绝不前进(vx<=0)", _em_out.linear.x <= 0.0)
_em2 = Twist()
_em2.linear.x = -0.5
_em2.angular.z = -0.9
_em_out2, _ = _gs._make_out('emergency', _em2)
chk("21d) emergency 后退受 emergency_back 限制(默认0=禁自动后退)",
    _em_out2.linear.x == 0.0)

# ================================================================
# 22) v10.8.10：检测"时间窗持久化" —— 修 YOLO 间歇漏检被误判为"目标丢失"
#     实车 00_bridge_20261018_203534.log / 201619.log 形态：
#       t=0.7s seen=True -> t=0.8s seen=False(loss=1) -> t=1.6s loss=9 -> ABORT
#     冰箱明明在正前方(bearing=-0°/-14°)，只因 YOLO 那一帧没检出就整段判丢失。
#     YOLO 在 Jetson 上约 3Hz，伺服 10Hz —— 一次漏检 = 连续 3 帧 SEARCH。
# ================================================================
import json as _json
_BOX = [200, 100, 440, 400]     # 640 宽画面里的冰箱框


def _yolo_pub(srv, dist, dets):
    """把一帧检测结果塞进 _yolo_history（模拟 /yolo_detections 回调）。"""
    srv._yolo_lock.acquire()
    try:
        srv._yolo_history.append((time.time() - dist, dets, 640.0))
        while len(srv._yolo_history) > srv._yolo_history_max:
            srv._yolo_history.pop(0)
    finally:
        srv._yolo_lock.release()


def _mk_det_srv(persist):
    s = fresh_server()
    s._yolo_history = []
    s.detect_persist_sec = persist
    s.servo_hfov = 70.0
    return s


_FRIDGE = [{"label": "refrigerator", "confidence": 0.8, "bbox": _BOX}]
_cats22 = ('refrigerator',)

# 22a) 最新帧无目标，但 0.4s 前刚检出 -> 持久化生效，仍算 seen
_s22 = _mk_det_srv(1.0)
_yolo_pub(_s22, 0.4, _FRIDGE)          # 0.4s 前的检出
_yolo_pub(_s22, 0.0, [])               # 最新帧没检出
_seen22, _bear22, _fill22, _stale22 = _s22._parse_latest_frame(_cats22, math.radians(70.0))
chk("22a) 最新帧漏检但窗内有检出 -> 仍判seen(不再误报丢失)", _seen22 is True)
chk("22a) 持久化帧也带出方位与fill_x", _bear22 is not None and _fill22 is not None)
chk("22a) 持久化帧必须标记 stale（否则会拿冻结方位全速转过头）", _stale22 is True)

# 22b) 超出时间窗 -> 不持久化，必须判未看到（不能无限拖）
_s22b = _mk_det_srv(1.0)
_yolo_pub(_s22b, 5.0, _FRIDGE)         # 5s 前的检出，超出 1s 窗
_yolo_pub(_s22b, 0.0, [])
chk("22b) 超出detect_persist_sec -> 不持久化(判未看到)",
    _s22b._parse_latest_frame(_cats22, math.radians(70.0))[0] is False)

# 22c) persist=0 关闭时退回严格单帧语义（可回滚）
_s22c = _mk_det_srv(0.0)
_yolo_pub(_s22c, 0.4, _FRIDGE)
_yolo_pub(_s22c, 0.0, [])
chk("22c) detect_persist_sec=0 -> 严格单帧(退回旧语义)",
    _s22c._parse_latest_frame(_cats22, math.radians(70.0))[0] is False)

# 22d) 最新帧有目标时照常返回（持久化不影响正常路径）
_s22d = _mk_det_srv(1.0)
_yolo_pub(_s22d, 0.0, _FRIDGE)
chk("22d) 最新帧正常检出 -> seen且不依赖持久化",
    _s22d._parse_latest_frame(_cats22, math.radians(70.0))[0] is True)

# 22e) 桥内已接线：参数存在并注入 ServoConfig
chk("22e) 桥暴露 detect_persist_sec 参数(v10.8.10 收紧到0.5s)",
    "detect_persist_sec', 0.5" in _bridge_src)
chk("22e) 丢框耐性已注入 ServoConfig",
    "cfg.loss_frames_patience = self.servo_loss_frames_patience" in _bridge_src)

# ================================================================
# 23) v10.6.10：定位必须【先于】任何旋转搜索（用户直接指出的问题）
#     实车 00_bridge_20261018_214656.log：
#       L193 起点环视热调（原地转 23s）
#       L198 才发 amcl 起点先验 "车在原点"
#       L207 第1圈后 aa=1.551 协方差爆掉 -> 未通过
#       L209 被迫再转第2圈
#     "车还在建图起点"是重定位的前提，先转一圈就破坏了这个前提。
#     修法：有坐标时先启动导航栈+定位，定位要转的 360° 顺便做视觉搜索（合并）。
# ================================================================
reset_ev()
srv23 = fresh_server()
_src23 = io.open(os.path.join(_HERE, "..", "src", "tcp_control_server.py"),
                 encoding="utf-8").read()
# 23a) 源码契约：_goto_worker_vision 里 _start_nav 出现在 _start_360_visual_search 之前
_seg23 = _src23[_src23.index("def _goto_worker_vision"):]
_seg23 = _seg23[:_seg23.index("def _start_patrol") if "def _start_patrol" in _seg23 else len(_seg23)]
_i_nav = _seg23.find("self._start_nav()")
_i_scan = _seg23.find("self._start_360_visual_search(target_cats)")
chk("23a) 有坐标时 _start_nav(定位) 先于 _start_360_visual_search(环视)",
    _i_nav != -1 and (_i_scan == -1 or _i_nav < _i_scan))

# 23b) 行为：定位旋转圈内看到目标 -> 直接视觉对接，不发 move_base、不额外环视
srv23._stub_reloc_seen = 0.05
srv23._start_360_visual_search = lambda cats: (EV['model'].append('__extra_scan__') or (False, None))
srv23._visual_servo_dock = lambda label, cats: (EV['dock'].append(label) or (True, 'ok'))
srv23._goto_worker('冰箱')
chk("23b) 定位圈内见到目标 -> 直接视觉对接", len(EV['dock']) == 1)
chk("23b) 定位圈内见到目标 -> 没有额外再做一次环视", '__extra_scan__' not in EV['model'])
chk("23b) 定位圈内见到目标 -> 未发 move_base 目标", len(EV['send_goal']) == 0)
chk("23b) 定位圈内见到目标 -> 推 arrived", 'arrived' in states(srv23))

# 23c) 定位圈内没看到 -> 才走粗导航（不额外环视）
reset_ev()
srv23c = fresh_server()
srv23c._stub_reloc_seen = None
srv23c._start_360_visual_search = lambda cats: (EV['model'].append('__extra_scan__') or (False, None))
srv23c._send_coarse_goal_and_wait = lambda x, y, yaw, cats, timeout=None: (
    EV['coarse'].append((x, y)) or ("ARRIVED", "arrived"))
srv23c._visual_servo_dock = lambda label, cats: (False, 'ABORT')
srv23c._goto_worker('冰箱')
chk("23c) 定位圈内没看到 -> 走粗导航", len(EV['coarse']) >= 1)
chk("23c) 定位圈内没看到 -> 仍不做额外环视", '__extra_scan__' not in EV['model'])

# 23d) 定位旋转确实带 watch（_spin_once 支持 watch_cats 并回传方位）
chk("23d) _spin_once 支持 watch_cats 并返回检出方位",
    "def _spin_once(self, watch_cats=None)" in _src23 and
    "return found" in _src23)
chk("23d) _relocalize_spin 用 watch_cats 驱动 _spin_once",
    "_spin_once(watch_cats=_watch)" in _src23)

# ================================================================
# 24) v10.6.10：跨类幻影过滤 —— 修"开到柜子却说已到达冰箱"
#     实车 00_bridge_20261018_214656.log + 错误.jpg：
#       semantic_map 里 refrigerator@(0.842,0.341) obs=1
#       与 chair@(0.719,0.353) obs=5 相距仅 0.124m（同一台白色抽屉柜被误识别），
#       车开到柜子前，视觉伺服把柜子当冰箱对接成功，APP 谎报"已到达导航到冰箱"。
# ================================================================
_PHANTOM_MAP = dict(_MULTI_META, **{
    "chair": [{"x": 0.719, "y": 0.353, "obs_count": 5, "confidence": 0.75,
               "radius": 0.2, "region_radius": 0.39, "verified": True}],
    "bed": [{"x": -0.418, "y": 0.197, "obs_count": 2, "confidence": 0.84,
             "radius": 0.55, "region_radius": 0.55, "verified": True}],
    "refrigerator": [{"x": 0.842, "y": 0.341, "obs_count": 1, "confidence": 0.75,
                      "radius": 0.35, "region_radius": 0.35, "verified": True}],
})


def _phantom_server(table):
    s = fresh_server()
    del s._find_object
    s._read_semantic_map = lambda: table
    s.nav_origin = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
    s._load_nav_origin = lambda: s.nav_origin
    s._resolve_query_categories = lambda q: (['refrigerator'], None)
    s.semantic_near_weight = 0.5
    s.phantom_conflict_radius = 0.6
    return s


_ps = _phantom_server(_PHANTOM_MAP)
chk("24a) 冰箱(obs=1)与椅子(obs=5)相距0.12m -> 冰箱候选被判幻影排除",
    _ps._find_object_candidates('冰箱') == [])
chk("24a) _find_object 同步返回 None（不再把车带去柜子）",
    _ps._find_object('冰箱') is None)

# 24b) 真实冰箱（远离其它类）必须保留，不能被误杀
_ok_map = dict(_MULTI_META, **{
    "chair": [{"x": 5.0, "y": 5.0, "obs_count": 5, "confidence": 0.75,
               "radius": 0.2, "region_radius": 0.39, "verified": True}],
    "refrigerator": [{"x": -2.0, "y": 0.5, "obs_count": 4, "confidence": 0.9,
                      "radius": 0.35, "region_radius": 0.35, "verified": True}],
})
_ps2 = _phantom_server(_ok_map)
_c2 = _ps2._find_object_candidates('冰箱')
chk("24b) 孤立且多观测的冰箱 -> 正常保留为候选", len(_c2) == 1)

# 24c) 观测足够强的冰箱不被弱椅子误杀
_ok_map2 = dict(_MULTI_META, **{
    "chair": [{"x": 0.72, "y": 0.35, "obs_count": 3, "confidence": 0.7,
               "radius": 0.2, "region_radius": 0.39, "verified": True}],
    "refrigerator": [{"x": 0.84, "y": 0.34, "obs_count": 4, "confidence": 0.9,
                      "radius": 0.35, "region_radius": 0.35, "verified": True}],
})
_ps3 = _phantom_server(_ok_map2)
chk("24c) 冰箱 obs=4 强于椅子 obs=3 -> 不判幻影，保留",
    len(_ps3._find_object_candidates('冰箱')) == 1)

# 24d) 参数与接线
chk("24d) 桥暴露 phantom_conflict_radius 参数",
    "phantom_conflict_radius', 0.6" in _src23)

print("\n==== %d/%d 通过 ====" % (passed, total))
sys.exit(0 if passed == total else 1)
