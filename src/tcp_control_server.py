#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TCP 控制服务端（端口 8889，常驻桥核心）
=========================================
小车上电后由一键脚本启动 00_bridge.launch（底盘+雷达+本服务），之后手机 APP
全部通过 8889 连接控制，无需再开终端。本服务按需拉起/关闭建图栈与导航栈：

  常驻：底盘 + 雷达 + 检测/视频(8888/8890) + 8889（本服务）
  建图：APP 发 mapping/start -> 子进程 bridge_mapping.launch
        （只含 gmapping+frontier+语义建图+存图监控，物理上不含底盘/检测，绝不与常驻桥重名）
        完成自动存栅格+语义图（监控节点未存时桥兜底 map_saver），推 mapping/completed，关子进程回待命
  导航：APP 发 nav/goto(冰箱等家具名) -> 子进程 bridge_nav.launch
        （只含 map_server+amcl+move_base；火灾/摔倒由常驻检测热切换）-> 读 semantic_map.json
        选最稳定实例 -> move_base
  巡检：APP 发 patrol/start -> 确保导航栈 -> 读语义图大件家具自动生成巡检点，
        逐点 move_base 导航 + 停留检测，火灾/摔倒告警经 /alert_events 转发 APP

建图栈与导航栈互斥（同一时刻只跑一个）。帧格式：4字节大端长度前缀(!I)+JSON。

手机 -> 小车：
  {"type":"system","action":"start"/"stop"}
  {"type":"motion","action":"forward/backward/left/right/stop","distance"/"angle"/"speed"}
  {"type":"mapping"(或explore),"action":"start/stop/finish/save/status"}
  {"type":"nav","action":"goto","target":"冰箱"} / {"type":"nav","action":"stop"}
  {"type":"patrol","action":"start/stop/status"}
小车 -> 手机：
  {"type":"status",...} 1Hz 心跳；{"type":"mapping","state":...}；
  {"type":"nav","state":starting/navigating/arrived/failed/not_found,...}；
  {"type":"patrol","state":starting/navigating/scanning/completed/stopped/no_points/error,...}；
  {"type":"alert","alert_name":fall/fire/smoke/...}
"""

import json
import math
import os
import re
import signal
import socket
import struct
import subprocess
import tempfile
import sys
import threading
import time

import rospy
import actionlib

from geometry_msgs.msg import Twist, PoseWithCovarianceStamped
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from actionlib_msgs.msg import GoalStatus
from std_msgs.msg import String, Float32
from sensor_msgs.msg import LaserScan

# v10.8.9：激光 vs 地图一致性校验需要 OccupancyGrid。
# 必须容错导入 —— 模块级硬导入一旦失败会让【整个控制桥】起不来
# （连手动控制/建图都不可用），这比少一个校验闸严重得多。
try:
    from nav_msgs.msg import OccupancyGrid
except Exception:       # nav_msgs 缺失时仍可启动，一致性闸自动跳过
    OccupancyGrid = None

try:
    from nav_msgs.msg import Odometry
except ImportError:
    Odometry = None

try:
    from apriltag_ros.msg import AprilTagDetectionArray
except Exception:       # apriltag_ros 未安装时仍可启动（use_apriltag 默认 false）
    AprilTagDetectionArray = None

try:
    from std_srvs.srv import Empty as _SrvEmpty   # AMCL 全局定位 / 静止更新服务
except Exception:       # std_srvs 缺失时仍可启动（重定位会回退到初始位姿）
    _SrvEmpty = None

try:
    from cartographer_ros_msgs.srv import FinishTrajectory as _FinishTraj, WriteState as _WriteState
except Exception:       # cartographer_ros_msgs 缺失(非 carto 建图/纯定位)时桥仍可启动
    _FinishTraj = None
    _WriteState = None

try:
    from tf2_msgs.msg import TFMessage
except Exception:       # tf2_msgs 缺失时 cartographer 纯定位 TF 校验会诚实失败
    TFMessage = None

try:
    from limo_home_guard.msg import PatrolStatus, AlertEvent
except Exception:       # 极端情况下自定义消息未编译，仍保证桥能启动
    PatrolStatus = None
    from std_msgs.msg import String as AlertEvent  # noqa  (仅占位，订阅会失败)


# ============================================================
# v10.6 视觉优先 ObjectNav：导入冻结的视觉伺服纯逻辑核心 visual_servo_core
# ------------------------------------------------------------
# 该核心不依赖 rospy/numpy，只用标准库 math。开发态它在同目录 src/ 下；
# catkin 安装后由 CMakeLists 放进 devel/lib/limo_home_guard/，与本脚本同目录。
# 这里按候选目录做 sys.path 引导，保证两种部署位置都能 import。
# ============================================================
def _bootstrap_visual_servo_path():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        here,                                            # dev: <pkg>/src/
        os.path.join(here, '..', 'src'),
        os.path.expanduser('~/agilex_ws/src/limo_home_guard/src'),
        os.path.expanduser('~/agilex_ws/devel/lib/limo_home_guard'),
    ]
    for d in candidates:
        try:
            if d and os.path.isfile(os.path.join(d, 'visual_servo_core.py')):
                if d not in sys.path:
                    sys.path.insert(0, d)
                return
        except Exception:
            pass


_bootstrap_visual_servo_path()
try:
    from visual_servo_core import (VisualServoCore, ServoConfig,
                                    laser_distance_at_bearing,
                                    read_camera_alignment, optical_to_laser_bearing,
                                    target_bearing_from_detections,
                                    bbox_fill_ratio,
                                    adaptive_furniture_view_max,
                                    furniture_map_distance_tolerance)
    _VISUAL_SERVO_AVAILABLE = True
except Exception:       # 核心缺失时优雅降级到旧视觉+激光双确认
    VisualServoCore = ServoConfig = None
    laser_distance_at_bearing = None
    target_bearing_from_detections = None
    adaptive_furniture_view_max = None
    furniture_map_distance_tolerance = None
    _VISUAL_SERVO_AVAILABLE = False


# 桥版本号：每次发布递增，启动时会打印到终端，便于确认小车上跑的是不是最新代码
# v10.6.1：修复 _goto_worker 起手式未清 patrol_stop_event，导致视觉伺服第一圈即返回
#          "视觉对接被用户停止"（实车 13~41ms 必死、小车一步未动）。
# v10.6.2：修复 _start_360_visual_search 清空历史后立刻判定 -> 起点环视秒退、一步不转；
#          新增 [视觉-v10.6][伺服] 现场诊断日志（seen/bearing/激光/速度/loss）。
# v10.6.3：修复 bearing 符号取反（伺服转向与目标方位相反 -> 左右摇摆、近距丢框）；
#          选点叠加"离车远近"惩罚，同类多份矛盾坐标时优先选视图内那个；
#          semantic_mapper 聚类门限放宽 + 按物体尺寸自适应 + fresh_start 清旧图。
# v10.6.4：回退 v10.6.3 误改的 single_obs_static_conf（1.1 关死了"单次高置信落盘"兜底，
#          实车后果是整趟建图产出 0 个物体、semantic_map.json 只剩 _meta、导航直接失败）；
#          并新增"语义图里没有该物体"的显式告警，避免这类失败再被误读成伺服问题。
# v10.6.5：语义建图【区域化】——只求"粗方位 + 半径区域"，最终靠视觉伺服精确对正；
#          合并半径按物体尺寸/观测散布/测距不确定度自适应，并加方位一致性闸，
#          使"同一物体的散布"被吸收而"多个真实物体(多把椅子)"仍各自成条；
#          导航侧新增多候选区域：逐个区域尝试，全部失败才诚实 failed。
# v10.8.9：新增【激光 vs 地图】一致性闸（导航启动前）。实车 16:52 那趟的根因是
#          地图说起点前方 1.35m 畅通、实车激光却报前向 0.18m 被挡 —— 地图/定位不一致，
#          move_base 据此规划出穿过真实障碍的路径，触发激光急停×3 -> 反复脱困 ->
#          oscillation_timeout 中止，车一步没走对。现在不一致就诚实拒绝导航。
# v10.8.9：修"车已开到冰箱跟前却 ABORT"。实车 00_bridge_20261016_163438.log：
#          视觉伺服把车开到 0.43m、bearing=-10°（未对正）时仍给 vx=0.07 继续蹭 ->
#          激光急停巡检到"前向0.18m" -> EMERGENCY 通道接管；而旧实现 emergency
#          把 wz 压成 0，车连转向重捕都不允许 -> 连续丢框 loss=10 -> ABORT。
#          两处修复：到达带内未对正时不再前进（只转不进）+ 急停通道放开有界转向。
# v10.8.9：修"冰箱就在正前方却报丢失失败"。两个根因：
#          ① 丢框后搜索【固定先向左】(bearing 在右时正好背离目标) -> 改为朝最后
#             看到目标的那一侧转；
#          ② 只看最新一帧检测 -> YOLO 在 Jetson 上约 3Hz 且间歇漏检，伺服 10Hz，
#             一次漏检就被读成连续多帧丢失，10 帧(≈1s)就 ABORT
#             -> 新增 detect_persist_sec 时间窗持久化 + loss_frames_patience 耐性。
# v10.8.9：修 v10.8.9 引入的回归"车原地转圈把目标转过去"。持久化沿用旧帧时
#          bearing 是【冻结值】（车在转、方位不更新），却仍按 kp*bearing 全速转：
#          实车 210346 那趟 bearing 恒 32°、wz 恒 0.60，1 秒转过 34°，把目标转到
#          视野外 -> 彻底丢失 -> ABORT。现在持久化窗口 1.0s->0.5s，且过期帧标记
#          stale：不前进、转向按 stale_wz_scale 降额，连续过久即当作真丢失。
# v10.6.10：两处（用户直接指出）：
#          ① 顺序错误——旧流程【先起点环视热调转一圈】再发 amcl 起点先验做定位，
#             而"车还在建图起点"正是重定位的前提，先转就把前提破坏了
#             （实车 214656 第1圈 aa=1.551 爆掉、被迫转第2圈）。现在先定位，
#             且定位要转的 360° 顺便做视觉搜索（_spin_once(watch_cats=...)），
#             一次旋转同时完成"确定自己在哪"和"找目标"。
#          ② 跨类幻影——语义图里 refrigerator(obs=1) 与 chair(obs=5) 相距仅 0.12m，
#             是同一台白色抽屉柜被误识别；车开到柜子前、视觉伺服把它当冰箱对接，
#             APP 谎报"已到达导航到冰箱"。新增幻影过滤：同位置若有他类条目且
#             观测次数 >= max(3, 2×本类)，判本类为幻影并排除，宁可诚实说没有。
class ForwardLockError(RuntimeError):
    """Automatic forward travel remained inhibited after a bounded recovery."""


BRIDGE_VERSION = "v10.8.27"
ALGO_RELEASE = "v10.14.0"
# Projection schema is independent of the software release; existing verified
# v10.7 maps remain compatible. Do not invalidate coordinates on a version bump.
SEMANTIC_PROJECTION_VERSION = "v10.7.0"

# Canonical competing furniture/appliance labels unified with semantic_mapper.INDOOR_WHITELIST (v10.14.0 M6).
_COMPETING_FURNITURE_LABELS = frozenset([
    'chair', 'couch', 'sofa', 'bed', 'bench',
    'dining table', 'table', 'desk',
    'refrigerator', 'fridge', 'tv', 'tvmonitor',
    'oven', 'microwave', 'toaster', 'stove', 'sink', 'toilet', 'bathtub',
    'cabinet', 'wardrobe', 'bookshelf', 'shelf', 'washing machine',
    'potted plant', 'plant', 'vase', 'door', 'clock',
])

# 包根目录（本文件位于 <pkg>/src/ 下）与默认日志目录（可被 launch 参数覆盖）
PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LOG_DIR = os.path.join(PKG_ROOT, "logs")


# 固定导航区域（兼容旧协议；语义家具导航优先读 semantic_map.json）
DEFAULT_NAV_POINTS = {}   # 区域必须显式配置；start 使用建图原点

# 中文区域名 -> 区域 id
AREA_NAME_TO_ID = {
    u"起点": "start", u"客厅": "living_room", u"卧室": "bedroom",
    u"卫生间": "bathroom", u"洗手间": "bathroom", u"厕所": "bathroom",
    u"厨房": "kitchen",
}

# 中文家具名 / 别名 -> COCO 英文类别候选（按优先级）
OBJECT_ALIASES = {
    "冰箱": ["refrigerator", "fridge"],
    "冰柜": ["refrigerator", "fridge"],
    "沙发": ["couch", "sofa"],
    "床": ["bed"],
    "餐桌": ["dining table", "table", "desk"],
    "桌子": ["dining table", "table", "desk"],
    "书桌": ["desk", "table"],
    "椅子": ["chair"],
    "凳子": ["bench", "chair"],
    "长椅": ["bench"],
    "马桶": ["toilet"],
    "电视": ["tv", "tvmonitor"],
    "微波炉": ["microwave"],
    "烤箱": ["oven"],
    "水槽": ["sink"],
    "洗手台": ["sink"],
    "洗手池": ["sink"],
    "盆栽": ["potted plant", "plant"],
    "绿植": ["potted plant", "plant"],
    "花": ["potted plant", "vase"],
    "花瓶": ["vase"],
    "门": ["door"],
    "门口": ["door"],
    "时钟": ["clock"],
    "钟表": ["clock"],
}

# 自动巡检选用的大件家具类别（覆盖各房间、稳定、可导航）
PATROL_CATEGORIES = [
    "refrigerator", "fridge", "couch", "sofa", "bed",
    "dining table", "table", "desk", "tv", "tvmonitor",
    "toilet", "sink", "microwave", "potted plant", "plant", "door",
]


def yaw_to_quaternion(yaw):
    half = yaw * 0.5
    return {"x": 0.0, "y": 0.0, "z": math.sin(half), "w": math.cos(half)}


# ================================================================
# v10.6 视觉主导导航：可单测的纯判定函数（不依赖 self / rospy）
# ================================================================
def midroute_clearance_ok(health, min_front=0.65, min_all=0.36):
    """Clearance gate for mid-route visual handoff (SemSafeNav v10.8.28).

    Prevents abandoning move_base global obstacle avoidance while traversing a
    doorway jamb or cautious narrow passage. Returns True when health is absent
    (for unit-test mocks without live safety health payloads).
    """
    if not isinstance(health, dict):
        return True
    if str(health.get('mode', '')).strip().lower() == 'cautious':
        return False
    level = str(health.get('motion_level', '')).strip().upper()
    if level and level != 'CLEAR':
        return False
    for key, limit in (('front_min', float(min_front)), ('min', float(min_all))):
        val = health.get(key)
        if val is None:
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fval) and fval < limit:
            return False
    return True


def should_handoff_to_dock(seen, frames_seen, bearing_rad, distance,
                           bearing_tol=math.radians(35.0), max_dist=2.5, need_frames=2):
    """粗导航途中是否应立即终止地图导航、切视觉伺服对接。

    条件（全部满足）：本窗口确实连续看到目标(seen)、连续帧数>=need_frames、
    目标在车头 ±bearing_tol 内、激光在该方位距离 <=max_dist（近到伺服能闭环）。
    任一不满足返回 False（继续走地图）。
    """
    if not seen:
        return False
    if frames_seen is None or frames_seen < need_frames:
        return False
    if distance is None or distance > max_dist:
        return False
    if bearing_rad is None or abs(bearing_rad) > bearing_tol:
        return False
    return True


def coarse_close_enough(nav_ok, robot_obj_dist, reached_radius=1.2):
    """粗导航阶段是否已足够靠近物体、可以转视觉伺服。

    move_base 报成功(nav_ok=True)即认为到位；否则用车位姿到物体的距离粗判
    （<=reached_radius 即算靠近，即便 move_base ABORTED 也不浪费一次对接机会）。
    """
    if nav_ok:
        return True
    if robot_obj_dist is None:
        return False
    return robot_obj_dist <= reached_radius


def runtime_tuning_payload(aggressive):
    """/detection/runtime 下发参数：搜索/对接期每帧更新(detect_interval=1、阈值0.40)，结束恢复(每15帧、0.50)。"""
    if aggressive:
        return {"detect_interval": 1, "conf_coco": 0.40}
    return {"detect_interval": 15, "conf_coco": 0.50}


def model_for_stage(stage, dock_mode='vision'):
    """视觉模式模型纪律（v10.6 根因修复）：search/coarse/dock/nav 全程固定 'mapping'
    （仅 COCO 家居目标类）——Nano 上最省算力、关键对接路径上 coco 帧率最高，且全程不
    中途切模型，杜绝 v10.5"导航/到达时 patrol(无 coco) 覆盖、看不到目标、模型反复加载"的根因。
    仅 dwell(巡检点停留检测) 才切 'patrol'(fire+fall)，停留结束立即切回 mapping（车已停稳，
    此时加载不影响对接）。
    detection_server 另保留 'nav'/'objectnav' 三模型全加载能力（供算力充足时可选），
    但默认在线流程不选用，避免拖慢冰箱等目标类的实时识别。
    map 旧栈不经过本函数，由到达状态机自己调度 mapping/patrol。"""
    if stage == 'dwell' and dock_mode == 'vision':
        return 'patrol'
    if dock_mode == 'vision':
        return 'mapping'
    return 'mapping'


class TcpControlServer(object):
    def __init__(self):
        rospy.init_node('tcp_control_server', anonymous=False)

        _pkg_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        # ---- 通用参数 ----
        self.host = rospy.get_param('~host', '0.0.0.0')
        self.port = int(rospy.get_param('~port', 8889))
        self.linear_speed = float(rospy.get_param('~linear_speed', 0.2))  # v10.2 红线<=0.2
        self.angular_speed = float(rospy.get_param('~angular_speed', 1.0))
        self.nav_points = rospy.get_param('~nav_points', DEFAULT_NAV_POINTS)
        self.enable_status_push = rospy.get_param('~enable_status_push', True)

        # ---- 建图栈参数 ----
        # 默认使用桥接专用 launch（物理上不含底盘/雷达/检测，绝不会与常驻桥重名冲突）
        self.mapping_launch_file = rospy.get_param('~mapping_launch', 'bridge_mapping.launch')
        self.conda_env = rospy.get_param('~conda_env', 'client-py38')
        self.save_wait = float(rospy.get_param('~save_wait', 10.0))
        self._session_log_id = os.environ.get('LIMO_RUN_ID', time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid()))
        self.mapping_log = rospy.get_param('~mapping_log', os.path.join(DEFAULT_LOG_DIR, 'limo_mapping.log'))
        # 栅格地图落盘前缀（正常由 explore_monitor 存；桥在其未存时兜底补存）
        self.grid_map_prefix = rospy.get_param(
            '~grid_map_prefix', os.path.join(_pkg_dir, 'maps', 'home_map'))
        self._grid_before_save = (None, None)
        self._other_map_files_at_start = None
        # v10.0 SLAM 选型（cartographer/karto/gmapping），决定拉起哪个 mapping launch
        self.slam_type = str(rospy.get_param('~slam_type', 'cartographer')).lower()
        # v10.5 导航期定位方式 amcl(默认，成熟旧栈) | cartographer(纯定位，加载 home_map.pbstream)
        self.localization = str(rospy.get_param('~localization', 'amcl')).lower()
        if self.localization not in ('amcl', 'cartographer'):
            rospy.logwarn("[8889桥] 未知 LOCALIZATION=%s，合法值 amcl|cartographer，回退 amcl",
                          self.localization)
            self.localization = 'amcl'
        # v10.5 cartographer 纯定位的 TF 漂移门限（贴近起点0,0,0）
        self.carto_drift_tol = 0.5    # 位置相对起点漂移上限(m)
        self.carto_jump_tol = 0.3     # 单步采样跳变上限(m)
        self._wheel_heading = None
        self._heading_samples = ()
        self._dock_map_target = None
        self._dock_map_uid = None
        self._tf_cache = {}           # child_frame_id -> {parent,t,q,stamp}

        # ---- 导航栈参数 ----
        self.nav_launch_file = rospy.get_param('~nav_launch', 'bridge_nav.launch')
        self.nav_room_profile = rospy.get_param('~nav_room_profile', 'small_room')
        if self.nav_room_profile not in ('standard', 'small_room'):
            raise ValueError('nav_room_profile 只支持 standard/small_room')
        self.nav_log = rospy.get_param('~nav_log', os.path.join(DEFAULT_LOG_DIR, 'limo_nav.log'))
        self.mapping_log = os.path.splitext(self.mapping_log)[0]+'_'+self._session_log_id+'.log'
        self.nav_log = os.path.splitext(self.nav_log)[0]+'_'+self._session_log_id+'.log'
        self.semantic_map_path = rospy.get_param(
            '~semantic_map', os.path.join(_pkg_dir, 'maps', 'semantic_map.json'))
        self.nav_server_wait = float(rospy.get_param('~nav_server_wait', 90.0))
        self.nav_goal_timeout = float(rospy.get_param('~nav_goal_timeout', 180.0))
        self.patrol_min_obs = int(rospy.get_param('~patrol_min_obs', 2))
        self.patrol_max_points = int(rospy.get_param('~patrol_max_points', 8))
        self.patrol_dwell = float(rospy.get_param('~patrol_dwell', 5.0))
        # ---- v10.0 定位：起点先验 + 一致性校验（根治假定位/假到达）----
        self.reloc_spin_enabled = bool(rospy.get_param('~reloc_spin', True))
        # v10.0 默认 origin（起点先验）：车必须停在充电点(0,0,0)，发小协方差先验后转一圈并校验一致性；
        # global 仅作非默认高级兜底（APP 不暴露），前向180°雷达下全图撒粒子会自信收敛到错位姿，故不再默认
        self.reloc_mode = str(rospy.get_param('~reloc_mode', 'global')).lower()
        # v10.13.0 (P0-B / R1-M5 / R2-M1 / R3-M2): Decouple local seed, trusted origin prior,
        # and global SemCSM seed. Arbitrary placement defaults local_seed_enabled=False and
        # origin_prior_trusted=False while keeping global_seed_enabled=True.
        self.local_seed_enabled = bool(rospy.get_param('~local_seed_enabled', False))
        self.origin_prior_trusted = bool(rospy.get_param('~origin_prior_trusted', False))
        self.global_seed_enabled = bool(rospy.get_param('~global_seed_enabled', True))
        self.reloc_spin_rate = float(rospy.get_param('~reloc_spin_rate', 0.35))
        self.reloc_spin_angle = float(rospy.get_param('~reloc_spin_angle', 2.0 * math.pi))
        self.reloc_max_peeks = max(0, int(rospy.get_param('~reloc_max_peeks', 1)))
        self.reloc_peek_policy = str(rospy.get_param('~reloc_peek_policy', 'recommended')).lower()
        self.reloc_peek_seed = int(rospy.get_param('~reloc_peek_seed', 0))
        self.reloc_use_neg_vis = bool(rospy.get_param('~reloc_use_neg_vis', True))
        self.reloc_use_bearing_bins = bool(rospy.get_param('~reloc_use_bearing_bins', True))
        self.reloc_settle = float(rospy.get_param('~reloc_settle', 2.5))
        self.reloc_max_attempts = int(rospy.get_param('~reloc_max_attempts', 2))
        self.reloc_cov_xy = float(rospy.get_param('~reloc_cov_xy', 0.15))
        self.reloc_cov_a = float(rospy.get_param('~reloc_cov_a', 0.12))
        # v10.0 起点先验初始协方差（比 v9.1 的 0.25/0.25/0.07 更小，因已知车在起点）
        self.reloc_init_cov_xy = float(rospy.get_param('~reloc_init_cov_xy', 0.05))
        self.reloc_init_cov_a = float(rospy.get_param('~reloc_init_cov_a', 0.02))
        # v10.0 起点先验一致性校验容差
        self.reloc_origin_tol = float(rospy.get_param('~reloc_origin_tol', 0.5))
        self.reloc_yaw_tol = float(rospy.get_param('~reloc_yaw_tol', 0.5))
        self.reloc_pose_stable_samples = int(rospy.get_param('~reloc_pose_stable_samples', 3))
        # ---- 物体导航停靠距离 ----
        self.object_stop_dist = float(rospy.get_param('~object_stop_distance', 0.3))
        self.reloc_done = False
        self.pose_cov = {"xx": 9.0, "yy": 9.0, "aa": 9.0}
        # ---- v9.1 坐标距离粗筛（v10.0 降级为前置粗筛，不再是到达终判）----
        self.arrival_verify = bool(rospy.get_param('~arrival_verify', True))
        self.arrival_dist_tol = float(rospy.get_param('~arrival_dist_tol', 0.5))
        self.arrival_retry_old = bool(rospy.get_param('~arrival_retry', True))
        # ---- v10.0 视觉+激光双确认到达状态机 ----
        self.arrival_vision_enabled = bool(rospy.get_param('~arrival_vision_enabled', True))
        self.arrival_scan_angle = float(rospy.get_param('~arrival_scan_angle', 2.094))   # 120°
        self.arrival_scan_speed = float(rospy.get_param('~arrival_scan_speed', 0.3))     # rad/s
        self.arrival_min_frames = int(rospy.get_param('~arrival_min_frames', 3))
        self.arrival_bbox_center_tol = float(rospy.get_param('~arrival_bbox_center_tol', 0.2))
        self.arrival_laser_min = float(rospy.get_param('~arrival_laser_min', 0.25))
        self.arrival_laser_max = float(rospy.get_param('~arrival_laser_max', 0.45))
        self.arrival_forward_speed = float(rospy.get_param('~arrival_forward_speed', 0.08))
        self.arrival_forward_step = float(rospy.get_param('~arrival_forward_step', 0.1))
        self.arrival_forward_max = float(rospy.get_param('~arrival_forward_max', 0.5))
        self.arrival_retry = int(rospy.get_param('~arrival_retry', 1))
        self.arrival_model_switch_wait = float(rospy.get_param('~arrival_model_switch_wait', 2.0))
        # v10.2：激光按“目标观测方位”取中位数（而非固定正前方取最小），避免旁边近物/椅腿污染
        self.arrival_camera_hfov = float(rospy.get_param('~arrival_camera_hfov', 70.0))   # 度
        self.arrival_bearing_tol = float(rospy.get_param('~arrival_bearing_tol',
                                              math.radians(5.0)))                       # 目标方位容差 rad
        self.arrival_laser_halfwin = float(rospy.get_param('~arrival_laser_halfwin', 5.0))  # 激光方位半窗 度
        self._yolo_history_max = 10
        # ---- v10.6 视觉主导 ObjectNav 开关 ----
        # ~nav_mode(主, SPEC §5.1): visual_first(默认)=地图只做粗导航 + 全程在线视觉 +
        #   进程内视觉伺服对接；map_only = v10.5 纯地图+到达后被动视觉/激光双确认旧栈（一键回滚）。
        # 兼容旧 ~dock_mode(vision|map) 命名：visual_first~vision、map_only~map。
        _nm = str(rospy.get_param('~nav_mode', rospy.get_param('~dock_mode', 'vision'))).lower()
        if _nm in ('visual_first', 'vision'):
            self.dock_mode = 'vision'
        elif _nm in ('map_only', 'map'):
            self.dock_mode = 'map'
        else:
            rospy.logwarn("[8889桥] 未知 NAV_MODE=%s，合法值 visual_first|map_only，回退 visual_first",
                          _nm)
            self.dock_mode = 'vision'
        # 粗导航停靠间距：视觉模式只把车送到物体大致区域(约1.0~1.2m)，最终靠视觉伺服闭环到0.3m
        self.coarse_standoff = float(rospy.get_param('~coarse_standoff', 1.0))
        self.coarse_nav_radius = float(rospy.get_param('~coarse_nav_radius', 1.2))
        # 粗导航到达判定半径：放宽到1.2m，视觉模式不做过严协方差门控误杀
        self.coarse_reached_radius = float(rospy.get_param('~coarse_reached_radius', self.coarse_nav_radius))
        # 途中看到目标即切伺服的阈值
        self.handoff_bearing_tol = float(rospy.get_param('~handoff_bearing_tol',
                                                          math.radians(35.0)))
        self.handoff_max_dist = float(rospy.get_param('~handoff_max_dist', 2.5))
        self.handoff_need_frames = int(rospy.get_param('~handoff_need_frames', 2))
        # 粗导航/环视时"看到目标"所需连续帧（末端对接的 M 帧由 core.confirm_frames 决定）
        self.vision_confirm_frames = int(rospy.get_param('~vision_confirm_frames', 2))
        # 起点 360° 环视
        self.start_scan_angle = float(rospy.get_param('~start_scan_angle', 2.0 * math.pi))
        self.start_scan_speed = float(rospy.get_param('~start_scan_speed', 0.4))
        # 粗导航后补充有界环视(±120°)
        self.bounded_search_angle = float(rospy.get_param('~bounded_search_angle', math.radians(120.0)))
        # 视觉伺服参数 -> visual_servo_core.ServoConfig
        self.servo_stop_distance = float(rospy.get_param('~servo_stop_distance', 0.3))
        self.servo_hfov = float(rospy.get_param('~servo_hfov', 70.0))
        self._camera_alignment = (False, 0., 0.)
        self.servo_kp_angular = float(rospy.get_param('~servo_kp_angular', 2.2))
        self.servo_max_wz = float(rospy.get_param('~servo_max_wz', 0.6))
        self.servo_approach_vx = float(rospy.get_param('~servo_approach_vx', 0.12))
        self.servo_confirm_frames = int(rospy.get_param('~servo_confirm_frames', 3))
        self.servo_loss_frames = int(rospy.get_param('~servo_loss_frames', 10))
        self.servo_max_seconds = float(rospy.get_param('~servo_max_seconds', 90.0))
        # v10.8.9：检测"时间窗持久化"。YOLO 在 Jetson 上约 3Hz 且会间歇漏检，
        # 而伺服 10Hz —— 旧实现只看最新一帧，一次漏检就被读成连续多帧丢失。
        # 这里允许在最近 detect_persist_sec 秒内沿用上一次检出，把"检测抖动"
        # 与"目标真消失"区分开。设 0 可关闭（退回严格单帧语义）。
        # v10.8.9：默认从 1.0s 收到 0.5s。1.0s 允许多达 3 个 YOLO 推理周期都沿用
        # 冻结方位，实车因此把目标"转过去"（210346 那趟 bearing 恒 32°、wz 恒 0.60）。
        # 0.5s 只够桥接"单次漏检"，且 stale 帧本身已降额转向（见 visual_servo_core）。
        self.detect_persist_sec = float(rospy.get_param('~detect_persist_sec', 0.5))
        # v10.8.9：伺服丢框耐性（帧）。真正 ABORT 用这个，而不是 servo_loss_frames。
        self.servo_loss_frames_patience = int(
            rospy.get_param('~servo_loss_frames_patience', 40))
        # v10.6.10：重定位旋转期间顺带做视觉搜索的目标类别 / 检出结果。
        # 目的：把"定位要转的 360°"与"起点环视要转的 360°"合并为同一次旋转，
        # 避免先热调转一圈破坏起始位姿、再去做定位（实车 214656 那趟第 1 圈
        # AMCL 给出 aa=1.551 爆掉协方差、被迫转第 2 圈）。
        self._reloc_watch_cats = None
        self._reloc_seen_bearing = None
        # v10.6.10：跨类幻影判定半径。语义图里"冰箱"与"椅子"相距仅 0.12m、
        # 而椅子 obs=5 / 冰箱 obs=1 -> 判冰箱为幻影，避免开到柜子前谎报到达。
        self.phantom_conflict_radius = float(
            rospy.get_param('~phantom_conflict_radius', 0.6))
        # v10.6.3：选点"离车远近"惩罚权重（同类多份矛盾坐标时优先选视图内那个）。
        # 语义图可靠时可设 0.0 退回纯 static score；置负值无意义。
        self.semantic_near_weight = float(rospy.get_param('~semantic_near_weight', 0.5))
        # detection_server 运行期调参：搜索/对接期激进，任务结束恢复
        self.detection_runtime_topic = rospy.get_param('~detection_runtime_topic',
                                                        '/detection/runtime')
        # ---- v9.1 失败后“盲区盲退”恢复（默认关闭）----
        # 安全警示：本车 YDLIDAR 为前向 180°，车直行后退时雷达朝向与后退方向相反，看不到
        # 后方障碍，自动后退可能撞上后方家具/人员/悬空或低矮物体（历史实测“盲退”即死路）。
        # 故默认关闭：导航失败/假到达只做“清代价地图 + 原地旋转重定位”这类不平移的安全恢复。
        # 仅当已确认后方空旷、或加装后向传感器时，才由实施者在 launch 显式置 true 开启。
        self.backup_recovery = bool(rospy.get_param('~backup_recovery', False))
        self.backup_dist = float(rospy.get_param('~backup_dist', 0.2))
        self.backup_speed = float(rospy.get_param('~backup_speed', 0.08))
        # ---- v9.1 重定位收敛质量标记 ----
        self.reloc_quality = "unknown"   # "good" / "poor" / "unknown"
        # ---- v10.0 视觉/激光/AprilTag 缓存 ----
        self._yolo_history = []
        self._yolo_lock = threading.Lock()
        self._scan_lock = threading.Lock()
        self._latest_front_dist = None
        self._latest_scan = None          # v10.2：缓存最新整帧 /scan，供按目标方位取激光中位数
        # v10.8.9：缓存最新 /map(OccupancyGrid)，用于"激光 vs 地图"一致性校验。
        # 实车 16:52 那趟的根本问题就是：地图说起点前方 1.35m 畅通，实车激光却报
        # 前向 0.18m 被挡 —— 地图/定位不一致，move_base 规划出的路径与真实障碍冲突，
        # 触发激光急停 -> 反复脱困 -> 振荡中止，车一步没走对。
        self._latest_grid = None          # (W, H, resolution, origin_x, origin_y, data)
        self._grid_lock = threading.Lock()
        self.scan_map_check_enabled = bool(
            rospy.get_param('~scan_map_check_enabled', True))
        # 允许的不一致比例（地图说占据、激光说畅通 的 beam 占比）
        self.scan_map_mismatch_tol = float(
            rospy.get_param('~scan_map_mismatch_tol', 0.15))
        # 单条 beam 的"激光距离 vs 地图障碍距离"容差（米）。0.50m 既能容忍地图栅格化
        # 误差与激光噪声，又能抓住实车那种 1m 量级错位（0.18m vs 1.35m 差 1.17m）。
        self.scan_map_mismatch_tol_m = float(
            rospy.get_param('~scan_map_mismatch_tol_m', 0.50))
        self.nav_origin = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}  # v10.2：建图起点在 map 系位姿（统一坐标基准）
        self._latest_tags = []

        # 许可与任务预留共用锁，stop 不能被晚到的 worker resume 覆盖。
        self._task_lock = threading.RLock()
        self._lifecycle_lock = threading.RLock()
        self._task_local = threading.local()
        self._task_active = None
        self._task_generation = 0
        self._permit_epoch = int(time.time_ns() if hasattr(time, 'time_ns') else time.time() * 1e9)
        self._permit_stopped = True
        self._health = None
        self._health_received = None
        self.health_timeout = 0.30
        self.manual_command_timeout = float(rospy.get_param('~manual_command_timeout', 0.75))
        # v10.7.1：APP 单次位移可设到 10m，按 0.2m/s 需要 50s；旧上限 10s 会把
        # 10m 命令截成 2m（用户以为"指令没生效"）。放宽到 60s，障碍保护仍由
        # 安全闸/激光节点负责，不靠这个时长兜底。
        self.max_manual_duration = float(rospy.get_param('~max_manual_duration', 60.0))
        self.require_detection_metadata = bool(rospy.get_param('~require_detection_metadata', True))
        self.require_current_semantic_projection = bool(rospy.get_param('~require_current_semantic_projection', True))
        self.target_confidence = float(rospy.get_param('~target_confidence', 0.5))
        self.servo_sync_tolerance = float(rospy.get_param('~servo_sync_tolerance', 0.5))
        # v10.8.28 SemSafeNav ablation-controllable modules (all enabled by default;
        # toggleable via ROS params for controlled scientific ablation experiments).
        self.global_seed_mode = str(rospy.get_param('~global_seed_mode', 'semantic')).strip().lower()
        self.adaptive_dock_band = bool(rospy.get_param('~adaptive_dock_band', True))
        self.track_hysteresis_enabled = bool(rospy.get_param('~track_hysteresis_enabled', True))
        self.reloc_handoff_guard = bool(rospy.get_param('~reloc_handoff_guard', True))
        self.midroute_handoff_enabled = bool(rospy.get_param('~midroute_handoff_enabled', True))
        self.midroute_handoff_clearance_gate = bool(rospy.get_param('~midroute_handoff_clearance_gate', True))
        self.midroute_handoff_min_front_m = float(rospy.get_param('~midroute_handoff_min_front_m', 0.65))
        self.midroute_handoff_min_all_m = float(rospy.get_param('~midroute_handoff_min_all_m', 0.36))
        for value in (self.manual_command_timeout, self.max_manual_duration, self.servo_sync_tolerance):
            if not math.isfinite(value) or value <= 0:
                raise ValueError('超时及同步参数必须为有限正数')
        self.manual_command_timeout = min(self.manual_command_timeout, 0.75)
        self.max_manual_duration = min(self.max_manual_duration, 60.0)
        self._yolo_meta = {}
        self._vision_fault_gen = 0
        self._fault_frame_floor = {}
        self._last_scan_gate_metrics = None
        self._last_confirm_frames = None
        self._last_global_seed_ambiguity = None
        self._external_task_id = None
        self._build_sha = self._load_build_revision()
        self._detection_session = None
        self._retired_sessions = set()
        self._detection_order = None
        self._legacy_frame_seq = 0
        self._scan_ring = []
        self._scan_meta = None
        self._pose_received = None
        self._target_binding = None
        self._target_serial = 0
        self._parsed_observation = {}
        self._data_reason = ''
        self._range_reason = ''
        self._blocked_reason = ''
        self._semantic_reason = ''

        # ---- 运动控制状态 ----
        self.motion_thread = None
        self.stop_event = threading.Event()
        self.motion_lock = threading.Lock()

        # ---- 连接状态 ----
        self.client_socket = None
        self.client_addr = None
        self.send_lock = threading.RLock()
        self._task_snapshots = {}

        # ---- 总体状态缓存（心跳用）----
        self.battery = -1.0
        self.robot_pose = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        self.nav_busy = False
        self.patrol_active = False
        # v10.4.3：急停 BLOCKED 信号。仅导航/巡检任务期间由 /safety_status 置位，
        # 用于立即打断 _send_goal_and_wait 的阻塞等待并取消目标（建图由 frontier 自行处理）。
        self._nav_blocked = threading.Event()

        # ---- ROS 发布/订阅 ----
        # v10.3：自动运动(导航重定位/到达微调)发 /cmd_vel_nav；手动遥控发 /cmd_vel_manual，
        # 两者都经 cmd_vel_safety_gate 三通道仲裁后才到 /cmd_vel。
        self.recovery_pub = rospy.Publisher('/cmd_vel_recovery', Twist, queue_size=1)
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel_nav', Twist, queue_size=10)
        self.manual_vel_pub = rospy.Publisher('/cmd_vel_manual', Twist, queue_size=10)
        self.motion_permit_pub = rospy.Publisher('/motion_permit', String, queue_size=20, latch=True)
        self._publish_permit_locked('stop')
        from task_progress import RetreatAdvice
        self._retreat_advice = RetreatAdvice()
        rospy.Subscriber('/safety/retreat', String,
            lambda msg: self._retreat_advice.receive(msg.data, time.monotonic()), queue_size=1)
        rospy.Subscriber('/safety/health', String, self._safety_health_cb, queue_size=1)
        self.explore_cmd_pub = rospy.Publisher('/explore_command', String, queue_size=1, latch=True)
        # 常驻检测节点(detection_server)模型集热切换：mapping=家居(待命/建图)，patrol=火灾+摔倒(导航/巡检)
        # latch 保证检测节点即便稍后启动也能收到当前期望集；视频 8890/检测 8888 全程不中断
        self.model_set_pub = rospy.Publisher('/detection/model_set', String, queue_size=1, latch=True)
        self.model_set_pub.publish(String(data='mapping'))
        rospy.Subscriber('/exploration_status', String, self._exploration_status_cb)
        rospy.Subscriber('/exploration_progress', Float32, self._exploration_progress_cb)
        rospy.Subscriber('/amcl_pose', PoseWithCovarianceStamped, self._amcl_pose_cb)
        # v10.5：cartographer 纯定位无 /amcl_pose，订阅 /tf 自行组合 map->base_link
        if Odometry is not None:
            rospy.Subscriber('/odom', Odometry, self._wheel_heading_cb, queue_size=1)
        if TFMessage is not None:
            rospy.Subscriber('/tf', TFMessage, self._tf_cb)
            rospy.Subscriber('/tf_static', TFMessage, lambda msg: self._tf_cb(msg, static=True))
            rospy.loginfo("[8889桥] 所有定位模式订阅 /tf、/tf_static，维持当前位姿与雷达外参")
        # v10.0 视觉+激光双确认到达：订阅 YOLO 检测结果(滑动窗口)与雷达正前方距离
        rospy.Subscriber('/yolo_detections', String, self._yolo_detections_cb)
        rospy.Subscriber('/scan', LaserScan, self._scan_cb)
        # v10.8.9：订阅 /map 用于"激光 vs 地图"一致性校验（amcl 模式=map_server latched 发布；
        # cartographer 模式=cartographer_occupancy_grid_node latched 发布，两者都可用）
        if OccupancyGrid is not None:
            rospy.Subscriber('/map', OccupancyGrid, self._grid_cb, queue_size=1)
        else:
            rospy.logwarn("[8889桥] nav_msgs/OccupancyGrid 不可用，激光/地图一致性闸将跳过")
        # v10.4.3：订阅急停状态。导航/巡检期间 BLOCKED（同方向连续脱困仍走不通）时
        # 立即取消 move_base 目标，打破"前进急停→后退→又前进"无限循环；建图由 frontier 自行处理。
        rospy.Subscriber('/safety_status', String, self._safety_status_cb)
        # v10.6 视觉伺服对接在【本进程内】直接 import visual_servo_core 跑闭环，发 /cmd_vel_nav；
        # 不跨进程发外部 dock 命令、不轮询外部 dock 状态（唯一大脑是 visual_servo_core）。
        # detection_server 运行期调参：搜索/对接期激进(2帧/0.40)，任务结束恢复(15帧/0.50)
        self.detection_runtime_pub = rospy.Publisher(self.detection_runtime_topic, String,
                                                      queue_size=1, latch=False)
        # v10.0 建图起点先验：frontier_explorer_v10 在建图完成时发布实际起点位姿
        self.mapping_origin_path = rospy.get_param(
            '~mapping_origin_path', os.path.join(_pkg_dir, 'maps', 'mapping_origin.json'))
        rospy.Subscriber('/mapping_origin', String, self._mapping_origin_cb)
        # v10.0 AprilTag 预留接口：默认关闭；仅 use_apriltag=true 时才订阅，避免空跑开销
        self.use_apriltag = bool(rospy.get_param('~use_apriltag', False))
        self.apriltag_map = dict(rospy.get_param(
            '~apriltag_map', {"0": "refrigerator", "1": "couch"}))
        if self.use_apriltag and AprilTagDetectionArray is not None:
            rospy.Subscriber('/tag_detections', AprilTagDetectionArray, self._tag_detections_cb)
            rospy.loginfo("[8889桥] AprilTag 到达确认已启用，映射表: %s", self.apriltag_map)
        elif self.use_apriltag:
            rospy.logwarn("[8889桥] use_apriltag=true 但 apriltag_ros 消息未编译，已退化为视觉+激光")
        # 导航栈 amcl 初始位姿（每次新拉起导航栈后发布一次 0,0,0；前提：导航前把车摆回建图起点同朝向）
        self.initialpose_pub = rospy.Publisher('/initialpose', PoseWithCovarianceStamped,
                                               queue_size=1, latch=True)
        if PatrolStatus is not None:
            rospy.Subscriber('/patrol_status', PatrolStatus, self._status_cb)
            rospy.Subscriber('/alert_events', AlertEvent, self._alert_cb)
        # 底盘电量（话题名随驱动版本，做容错订阅）
        try:
            from limo_base.msg import LimoStatus
            for _t in ('/limo_status', '/limo_base/status', '/mobile_base/status'):
                try:
                    rospy.Subscriber(_t, LimoStatus, self._limo_status_cb)
                except Exception:
                    pass
        except Exception:
            pass

        # ---- move_base 客户端（懒连接：常驻桥启动时 move_base 尚未起）----
        self.move_base_client = actionlib.SimpleActionClient('move_base', MoveBaseAction)
        self.nav_lock = threading.Lock()

        # ---- 建图子进程 ----
        self._mapping_logf = None
        self.mapping_proc = None
        self.mapping_lock = threading.Lock()
        self._mapping_cleanup_pending = None
        self._mapping_done = threading.Event()
        self._mapping_done.set()
        self.mapping_state = 'idle'
        self.mapping_progress = 0.0
        self._last_progress_push = 0.0
        # 收尾去重：手动 stop 与 frontier 广播 COMPLETE 可能同时触发，只允许收尾一次
        self._finish_gate_lock = threading.Lock()
        self.mapping_finishing = False

        # ---- 导航栈子进程 ----
        self._nav_logf = None
        self.nav_proc = None
        self.nav_lock_proc = threading.Lock()
        self.nav_ready = threading.Event()

        # ---- 语义巡检线程 & 定时巡检调度器 (v10.8.29) ----
        self.patrol_thread = None
        self.patrol_stop_event = threading.Event()
        self._patrol_alert_count = 0
        self._last_alert_mono = 0.0
        self.patrol_active_scan = bool(rospy.get_param('~patrol_active_scan', True))
        self.patrol_vis_range_m = float(rospy.get_param('~patrol_vis_range_m', 2.6))
        self.patrol_target_coverage = float(rospy.get_param('~patrol_target_coverage', 0.90))
        self.patrol_route_max_points = int(rospy.get_param('~patrol_route_max_points', 12))
        self.patrol_scheduler = None
        try:
            from patrol_scheduler import PatrolScheduler
            sched_path = os.path.join(
                os.path.dirname(self.semantic_map_path) or DEFAULT_LOG_DIR,
                'patrol_schedule.json')
            self.patrol_scheduler = PatrolScheduler(persist_path=sched_path)
        except Exception as exc:
            rospy.logwarn("[8889桥] 定时巡检调度器初始化失败: %s", str(exc))

        rospy.Timer(rospy.Duration(1.0), self._heartbeat)
        rospy.on_shutdown(self._cleanup_all)
        rospy.loginfo("[8889桥] === 控制桥版本 %s | SLAM=%s | LOCALIZATION=%s | planner=TEB | dock=%s ==="
                      " 常驻服务初始化完成，等待 APP 连接",
                      BRIDGE_VERSION, self.slam_type, self.localization, self.dock_mode)
        # 联调热修标记：日志里看到 hotfix v10.7.1 才说明跑的是修过 JSON/手动量程的代码
        rospy.loginfo("[8889桥] hotfix v10.7.1 已生效：心跳 JSON 过滤 NaN/Inf、"
                      "手动速度<=0.50m/s、距离<=10m、收帧 deadline 按帧独立")
        rospy.loginfo("[8889桥1080] 已包含1072修复；默认空地巡航，支持semantic巡检；"
                      "导航profile=%s；语义投影schema=%s", self.nav_room_profile,
                      SEMANTIC_PROJECTION_VERSION)
        rospy.loginfo("[8889桥] 建图日志: %s", self.mapping_log)
        rospy.loginfo("[8889桥] 导航日志: %s", self.nav_log)

    @staticmethod
    def _enable_keepalive(sock):
        """开启 TCP keepalive：维持 NAT 映射，并更快发现手机切后台/锁屏导致的半开连接。"""
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            if hasattr(socket, 'TCP_KEEPIDLE'):
                # 约 2 分钟（60s 空闲起探 + 每 15s × 4），避免导航等待/手机短暂省电被误踢
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 60)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 15)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 4)
        except Exception:
            pass

    # ================================================================
    # TCP 帧读取
    # ================================================================
    def recv_exact(self, sock, size, deadline=None):
        """读满 size 字节；返回 None 表示对端关闭。

        v10.7.1：不再把 deadline 存到 self 上。旧实现把上一帧的截止时间
        记在实例属性里供下一帧使用，跨连接/跨帧都会拿到已经过期的时刻，
        表现为"第二条指令读不出来"或半帧直接超时。
        """
        data = bytearray()
        while len(data) < size and not rospy.is_shutdown():
            now = time.monotonic()
            if deadline is not None:
                if now >= deadline:
                    raise socket.timeout('半帧超过 3 秒完整帧期限')
                sock.settimeout(max(0.001, min(2.0, deadline - now)))
            try:
                chunk = sock.recv(size - len(data))
            except socket.timeout:
                continue
            if not chunk:
                return None
            data.extend(chunk)
            if deadline is None:
                deadline = time.monotonic() + 3.0
        return bytes(data) if len(data) == size else None

    def _receive_command(self, sock):
        sock.settimeout(2.0)
        header = self.recv_exact(sock, 4)
        if header is None:
            return None
        size = struct.unpack('!I', header)[0]
        if not 0 < size <= 65536:
            raise ValueError('非法消息长度（最大 64KiB）')
        # 载荷的 3 秒期限从"头部读完"开始算，且只在本次调用内有效。
        payload = self.recv_exact(sock, size, time.monotonic() + 3.0)
        if payload is None:
            return None
        command = json.loads(payload.decode('utf-8'), parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)))
        if not isinstance(command, dict):
            raise ValueError('JSON 指令必须为对象')
        return command

    def _publish_permit_locked(self, cmd):
        with self._task_lock:
            self._permit_stopped = cmd == 'stop'
            self.motion_permit_pub.publish(String(data=json.dumps({'cmd': cmd, 'epoch': self._permit_epoch})))

    def _safety_health_cb(self, msg):
        age = 0.0
        try:
            health = json.loads(msg.data)
            if not isinstance(health, dict) or any(type(health.get(k)) is not bool for k in
                    ('healthy', 'front_clear', 'rear_clear', 'spin_clear')):
                raise ValueError('健康字段必须为 bool')
            if 'age' in health and health['age'] is not None:
                if type(health['age']) not in (int, float):
                    raise ValueError('健康龄期类型非法')
                age = float(health['age'])
                if not math.isfinite(age) or not 0.0 <= age <= self.health_timeout:
                    raise ValueError('健康数据过期')
            if 'scan_stamp' in health and health['scan_stamp'] is not None:
                if type(health['scan_stamp']) not in (int, float):
                    raise ValueError('健康扫描时间戳类型非法')
                stamp = float(health['scan_stamp'])
                if not math.isfinite(stamp) or stamp <= 0.0:
                    raise ValueError('健康扫描时间戳无效')
                ros_age = self._ros_seconds() - stamp
                if not math.isfinite(ros_age) or ros_age < 0.0 or ros_age > self.health_timeout:
                    raise ValueError('健康扫描时间超前或过期')
                age = max(age, ros_age)
        except (TypeError, ValueError, OverflowError):
            health = None
            age = 0.0
        with self._task_lock:
            self._health = health
            self._health_received = (time.monotonic() - age) if health is not None else None

    def _health_ok(self):
        with self._task_lock:
            return (self._health is not None and self._health.get('healthy') is True
                    and self._health_received is not None
                    and 0 <= time.monotonic() - self._health_received <= self.health_timeout)

    def _health_failure_reason(self):
        with self._task_lock:
            health = self._health or {}
            if not health:
                return '未收到可用安全健康报文（需检查 /scan 与激光安全节点）'
            if self._health_received is None or time.monotonic() - self._health_received > self.health_timeout:
                return '安全健康报文停流/过期'
            return '%s: %s' % (health.get('status', 'INVALID'), health.get('reason') or
                              '尚未累积足够连续有效扫描')

    def _current_task(self):
        return getattr(self._task_local, 'owner', None)

    def _cancelled(self):
        owner = self._current_task()
        return (self.stop_event.is_set() or self.patrol_stop_event.is_set()
                or self._nav_blocked.is_set() or
                (owner is not None and (owner is not self._task_active or owner['cancel'].is_set())))

    def _wait_cancel(self, seconds):
        owner = self._current_task()
        event = owner['cancel'] if owner else self.stop_event
        return event.wait(max(0.0, seconds)) or self._cancelled()

    def _reserve_task(self, kind):
        with self._task_lock:
            if self._task_active is not None:
                self._push_json({'type': kind, 'state': 'busy', 'message': '已有任务运行，请先 stop 后重试'})
                return None
            self._task_generation += 1
            owner = {'id': '%s-%d' % (kind, self._task_generation), 'kind': kind,
                     'cancel': threading.Event(), 'lease': time.monotonic() + self.manual_command_timeout}
            self._task_active = owner
            # 只有同步 admission 可以清除上一任务的停止标志。
            self.stop_event.clear()
            self.patrol_stop_event.clear()
            self._nav_blocked.clear()
            self._blocked_reason = ''
            return owner

    def _resume_task(self, owner):
        deadline = time.monotonic() + 3.0
        while not owner['cancel'].is_set() and not rospy.is_shutdown():
            with self._task_lock:
                if owner is not self._task_active or self._cancelled():
                    return False
                # Mapping acquisition must start even while motion is inhibited.
                # The laser + velocity gate independently hold zero until healthy.
                if owner['kind'] in ('mapping','nav','patrol') or self._health_ok():
                    self._permit_epoch += 1
                    self._publish_permit_locked('resume')
                    return True
            if time.monotonic() >= deadline:
                detail = self._health_failure_reason()
                rospy.logerr('[联调1072] %s 未放行: %s', owner['id'], detail)
                self._push_json({'type': owner['kind'], 'state': 'failed',
                                 'task_id': owner['id'], 'reason': detail,
                                 'message': '指令已收到，但安全检查未通过：' + detail})
                return False
            owner['cancel'].wait(0.05)
        return False

    def _release_task(self, owner):
        with self._task_lock:
            if owner is not self._task_active:
                return
            self.stop_motion()
            self.nav_busy = False
            self.patrol_active = False
            self._task_active = None

    def _run_reserved(self, owner, worker, args=()):
        self._task_local.owner = owner
        try:
            if not self._resume_task(owner):
                return
            # v10.7.0：_resume_task 可能为等健康数据花掉几秒，若不在放行后刷新
            # lease，手动"连续"指令会一启动就发现租约已过期（车不动但日志正常）。
            owner['lease'] = time.monotonic() + self.manual_command_timeout
            worker(*args)
        except ForwardLockError as exc:
            state = 'stopped' if self.stop_event.is_set() or self.patrol_stop_event.is_set() else 'failed'
            self._push_json({'type': owner['kind'], 'state': state, 'message': str(exc)})
        except Exception as exc:
            rospy.logerr('[NAV107] 任务异常: %s', exc)
            self._push_json({'type': owner['kind'], 'state': 'failed', 'message': str(exc)})
        finally:
            self._release_task(owner)
            self._task_local.owner = None

    def _admit_task(self, kind, worker, args=()):
        owner = self._reserve_task(kind)
        if owner is None:
            return False
        try:
            threading.Thread(target=self._run_reserved, args=(owner, worker, args), daemon=True).start()
        except Exception:
            self._release_task(owner)
            raise
        return True

    # ================================================================
    # 底层速度控制（时间控制）
    # ================================================================
    def publish_velocity(self, linear, angular, duration, source='nav', cancel_event=None):
        cancel_event = cancel_event or (self._current_task() or {}).get('cancel') or self.stop_event
        # v10.3：手动(source=manual)允许低速后退；自动(nav)仅留极小后退脱困。最终由安全闸硬裁。
        if source == 'manual':
            vx_lo, vx_hi, wz_lim = -0.15, 0.20, 0.8
            pub = self.manual_vel_pub
        else:
            vx_lo, vx_hi, wz_lim = -0.11, 0.20, 0.6
            pub = self.cmd_vel_pub
        twist = Twist()
        twist.linear.x = max(vx_lo, min(float(linear), vx_hi))
        twist.angular.z = max(-wz_lim, min(float(angular), wz_lim))
        start = time.monotonic()
        owner = self._current_task()
        unlimited = duration <= 0
        duration = min(duration, self.max_manual_duration) if source == 'manual' else duration
        try:
            while not rospy.is_shutdown() and not cancel_event.is_set() and not self._cancelled():
                now = time.monotonic()
                if unlimited and now >= (owner['lease'] if owner else start + self.manual_command_timeout):
                    break
                if not unlimited and now - start >= duration:
                    break
                if not self._health_ok():
                    break
                with self._task_lock:
                    if self._cancelled() or self._permit_stopped:
                        break
                    pub.publish(twist)
                cancel_event.wait(0.05)
        finally:
            with self._task_lock:
                if owner is None or owner is self._task_active:
                    pub.publish(Twist())

    def start_motion(self, linear, angular, duration, source='nav'):
        with self.motion_lock:
            with self._task_lock:
                old = self._task_active
                if old is not None and old['kind'] != 'motion':
                    self.stop_motion()
                    self._cancel_goals()
                    self._push_json({'type': 'motion', 'state': 'busy', 'message': '自动任务正在退出，请重试手动命令'})
                    return False
                if old is not None:
                    self.stop_motion()
            thread = self.motion_thread
            if thread is not None and thread.is_alive():
                thread.join(timeout=0.25)
                if thread.is_alive():
                    self._push_json({'type': 'motion', 'state': 'busy', 'message': '上一运动尚未退出，请重试'})
                    return False
            owner = self._reserve_task('motion')
            if owner is None:
                return False
            self.motion_thread = threading.Thread(target=self._run_reserved,
                args=(owner, self.publish_velocity, (linear, angular, duration, source, owner['cancel'])), daemon=True)
            try:
                self.motion_thread.start()
            except Exception:
                self._release_task(owner)
                raise
            return True

    def stop_motion(self):
        with self._task_lock:
            owner = self._current_task()
            if owner is not None and owner is not self._task_active:
                return
            self.stop_event.set()
            self.patrol_stop_event.set()
            if self._task_active is not None:
                self._task_active['cancel'].set()
            self._publish_permit_locked('stop')
            self.cmd_vel_pub.publish(Twist())
            self.manual_vel_pub.publish(Twist())

    # ================================================================
    # 语义地图读取 / 物体选择
    # ================================================================
    def _semantic_projection_ok(self, semap):
        self._semantic_reason = ''
        if not isinstance(semap, dict):
            return False
        if (self.require_current_semantic_projection and
                (not isinstance(semap.get('_meta'), dict) or
                 semap['_meta'].get('projection_version') != SEMANTIC_PROJECTION_VERSION)):
            self._semantic_reason = '语义地图投影版本不兼容：需要%s，请核对地图来源' % SEMANTIC_PROJECTION_VERSION
            return False
        return True

    def _semantic_entry_reason(self, entry, label=None):
        """Empty means usable as a coarse hint, never proof of visual arrival."""
        if not isinstance(entry, dict):
            return '记录不是对象'
        try:
            if not all(math.isfinite(float(entry[k])) for k in ('x', 'y', 'confidence')):
                return '坐标或置信度不是有限数值'
            confidence = float(entry['confidence'])
            if not self.target_confidence <= confidence <= 1.:
                return '置信度低于门限或超过1'
            obs = int(entry.get('obs_count', 0))
            unique = int(entry.get('unique_obs_count', obs))
            if obs < 1 or unique < 1 or unique > obs:
                return '观测次数无效'
            for key, default in (('position_std', 0.), ('region_radius', entry.get('radius', .35))):
                value = float(entry.get(key, default))
                if not math.isfinite(value) or value < 0.:
                    return key + '无效'
            if min(obs, unique) >= 2:
                return ''
            # v18 mapper explicitly exports these single-frame fixed-furniture
            # hints. Keep the evidence markers; do not admit old unmarked obs=1.
            fixed = {'refrigerator', 'fridge', 'couch', 'sofa', 'bed',
                     'dining table', 'table', 'desk', 'tv', 'tvmonitor',
                     'toilet', 'sink', 'door', 'washing machine', 'cabinet'}
            if (str(label).strip().lower() in fixed and obs == unique == 1
                    and confidence >= max(.75, self.target_confidence)
                    and entry.get('candidate') is True and entry.get('verified') is False
                    and entry.get('layer') == 2 and entry.get('mobility') == 'stable'
                    and entry.get('requires_visual_confirmation') is True
                    and 'unique_obs_count' in entry and 'position_std' in entry
                    and float(entry['position_std']) < .20):
                return ''
            return '单帧记录缺少固定家具高置信候选证据（需置信度>=0.75及候选标记）'
        except (KeyError, ValueError, TypeError, OverflowError):
            return '坐标、置信度或观测字段缺失/格式错误'

    def _semantic_entry_ok(self, entry, label=None):
        return not self._semantic_entry_reason(entry, label)

    def _semantic_failure_hint(self, query):
        diag = getattr(self, '_semantic_lookup', {})
        if diag.get('query') != query:
            self._find_object_candidates(query)
            diag = getattr(self, '_semantic_lookup', {})
        status = diag.get('status')
        if status == 'unreadable':
            return '语义地图读取失败，请检查文件路径和JSON格式'
        if status == 'projection':
            return self._semantic_reason
        if status == 'empty':
            return '语义地图为空：本轮没有保存任何物体坐标，请检查语义采集诊断'
        if status == 'missing':
            return '语义地图没有目标类别；现有类别：%s' % ', '.join(diag.get('categories', []))
        if status == 'rejected':
            return '目标类别存在，但没有可用坐标：%s' % '; '.join(diag.get('rejected', []))
        return '本次未取得可用目标坐标，请查看[语义查询10819]诊断'

    def _saved_map_metadata(self):
        try:
            with open(self.grid_map_prefix + '.meta.json', encoding='utf-8') as stream:
                meta = json.load(stream)
                if not isinstance(meta, dict):
                    raise ValueError('地图元数据格式错误')
                for flag in ('grid_ready', 'semantic_ready', 'pbstream_ready'):
                    if flag in meta and type(meta[flag]) is not bool:
                        raise ValueError('地图就绪字段 %s 必须为布尔值' % flag)
                return meta
        except FileNotFoundError:
            return {}  # Map sets from earlier releases may omit this file.
        except (OSError, ValueError) as exc:
            rospy.logwarn('读取地图元数据失败: %s', exc)
            return {'grid_ready': False, 'semantic_ready': False, 'pbstream_ready': False}

    def _write_map_metadata(self, metadata):
        with tempfile.TemporaryDirectory(dir=os.path.dirname(self.grid_map_prefix) or '.') as tmp:
            staged = os.path.join(tmp, 'meta.json')
            with open(staged, 'w', encoding='utf-8') as stream:
                json.dump(metadata, stream, ensure_ascii=False, indent=2)
            os.replace(staged, self.grid_map_prefix + '.meta.json')

    def _read_semantic_map(self):
        try:
            with open(self.semantic_map_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            rospy.logwarn("读取语义地图失败: %s (%s)", self.semantic_map_path, str(e))
            return None

    def _load_nav_origin(self):
        '''v10.2 统一坐标基准：读建图起点在 map 系位姿 O（frontier 落盘的 mapping_origin.json），
        缺失时回退语义图 _meta.origin_offset，再缺则 (0,0,0)。AMCL 初始位姿、起点一致性校验、
        语义坐标(S系)->map 逆变换全部用同一 O，彻底消除坐标系不一致导致的乱导航。'''
        origin = None
        try:
            if os.path.exists(self.mapping_origin_path):
                with open(self.mapping_origin_path, 'r') as f:
                    d = json.load(f)
                origin = tuple(float(d[k]) for k in ('x','y','yaw'))
                if not all(math.isfinite(v) for v in origin):
                    origin = None
        except Exception:
            origin = None
        if origin is None and self._saved_map_metadata().get('semantic_ready') is not False:
            try:
                semap = self._read_semantic_map()
                o = (semap or {}).get('_meta', {}).get('origin_offset', None)
                if o:
                    origin = tuple(float(o[k]) for k in ('x','y','yaw'))
                    if not all(math.isfinite(v) for v in origin):
                        origin = None
            except Exception:
                origin = None
        if origin is None:
            origin = (0.0, 0.0, 0.0)
        self.nav_origin = {'x': origin[0], 'y': origin[1], 'yaw': origin[2]}
        rospy.loginfo('[导航-v10.2] 统一建图原点 O(map系)=(%.2f,%.2f,%.0f°)',
                      origin[0], origin[1], math.degrees(origin[2]))
        return self.nav_origin

    def _semantic_to_map(self, sx, sy, origin=None):
        '''v10.2 语义图 S 系(以建图起点为原点、起点朝向为x轴) -> map 系：
        P_map = R(oyaw)·P_s + O（与 semantic_mapper 的 P_s=R(-oyaw)(P_map-O) 互逆）。'''
        origin = self.nav_origin if origin is None else origin
        ox, oy, oyaw = origin['x'], origin['y'], origin['yaw']
        c, s = math.cos(oyaw), math.sin(oyaw)
        return c * sx - s * sy + ox, s * sx + c * sy + oy

    @staticmethod
    def _scan_median_at_bearing(scan, bearing_rad, halfwin_rad):
        '''v10.2 在一帧 LaserScan 上取 bearing±halfwin 邻域有效 beam 的中位数距离。
        按目标方位取中位数不被旁边近物/椅腿污染；超出雷达角范围或无有效点返回 None。'''
        if scan is None:
            return None
        n = len(scan.ranges)
        span = (n - 1) * scan.angle_increment
        if not n or not scan.angle_increment or not all(math.isfinite(v) for v in
                (span, scan.angle_min, bearing_rad, halfwin_rad)):
            return None
        # Compare the bearing to the middle of the measured arc on a circle.
        # A right-hand target may be -10 degrees in base and 350 in a scan.
        middle = scan.angle_min + span * .5
        offset = math.atan2(math.sin(bearing_rad-middle), math.cos(bearing_rad-middle))
        if abs(offset) > abs(span)*.5 + max(.02, abs(scan.angle_increment)*.5):
            return None
        lower = max(.05, getattr(scan, 'range_min', .05))
        upper = min(10., getattr(scan, 'range_max', 10.))
        vals = []
        for i in range(n):
            a = scan.angle_min + i * scan.angle_increment
            da = abs(((a - bearing_rad) + math.pi) % (2.0 * math.pi) - math.pi)
            if da <= halfwin_rad:
                r = scan.ranges[i]
                try:
                    rv = float(r)
                except Exception:
                    continue
                if lower < rv < upper:
                    vals.append(rv)
        if not vals:
            return None
        vals.sort()
        mid = len(vals) // 2
        return vals[mid] if len(vals) % 2 == 1 else 0.5 * (vals[mid - 1] + vals[mid])

    def _scan_distance_at_bearing(self, bearing_rad, halfwin_rad=None):
        self._scan_lock.acquire()
        try:
            scan = self._latest_scan
        finally:
            self._scan_lock.release()
        if self._scan_age() > 0.6:
            return None
        hw = halfwin_rad if halfwin_rad is not None else math.radians(self.arrival_laser_halfwin)
        return self._scan_median_at_bearing(scan, bearing_rad, hw)

    @staticmethod
    def _entry_score(entry):
        # 观测次数(稳定) + 置信度 - 离散度惩罚(幻影 std 大) + verified 奖励
        score = min(12., max(0., float(entry.get('obs_count', 1)))) * 0.25 \
            + float(entry.get('confidence', 0.0)) \
            - 2.0 * float(entry.get('position_std', 0.0))
        if entry.get('verified', False):
            score += 0.5
        return score

    def _resolve_query_categories(self, query):
        q = (query or '').strip().lower()
        if not q:
            return [], None
        # 1) 精确匹配优先
        if q in AREA_NAME_TO_ID:
            return None, AREA_NAME_TO_ID[q]      # 区域导航
        if q in self.nav_points:
            return None, q
        if q in OBJECT_ALIASES:
            return OBJECT_ALIASES[q], None
        # 2) 子串匹配：兼容 APP 传入整句，如“导航到冰箱”“去沙发那边”“带我去卧室”
        #    区域名优先（避免“卫生间/洗手间”等与物体歧义），别名按长度从长到短，命中最具体者
        for area_name in sorted(AREA_NAME_TO_ID, key=len, reverse=True):
            if area_name in q:
                return None, AREA_NAME_TO_ID[area_name]
        for alias in sorted(OBJECT_ALIASES, key=len, reverse=True):
            if alias in q:
                return OBJECT_ALIASES[alias], None
        # 3) 英文类别子串（如直接给 refrigerator / dining table）
        for cat in sorted(PATROL_CATEGORIES, key=len, reverse=True):
            if cat in q:
                return [cat], None
        # 4) 兜底：原样当作英文类别
        return [q], None

    def _entry_score_near(self, entry, sx, sy, origin=None, map_xy=None):
        """Rank coordinate hints using confidence, mobility age, and current map pose.

        Explicit origin is an S-frame reference. Without current localization,
        distance is measured from S origin only; callers rerank after localization.
        Euclidean distance is a preference, not a proof of shortest path.
        """
        base = self._entry_score(entry)
        if entry.get('candidate'):
            base -= .25
        if entry.get('mobility') == 'movable':
            try:
                stamp = float(entry['timestamp'])
                if not math.isfinite(stamp):
                    raise ValueError('nonfinite timestamp')
                age = max(0., time.time() - stamp)
                base -= min(2., age / 86400.)
            except (KeyError, ValueError, TypeError):
                base -= 1.
        if self.semantic_near_weight <= 0.0:
            return base
        if origin is not None:  # explicit S-frame reference retained for callers
            d = math.hypot(sx-origin['x'], sy-origin['y'])
        elif self._pose_fresh():
            mx, my = map_xy if map_xy is not None else self._semantic_to_map(sx, sy)
            d = math.hypot(mx-self.robot_pose['x'], my-self.robot_pose['y'])
        else:
            # No current localization: do not mix S coordinates with map origin.
            d = math.hypot(sx, sy)
        return base-self.semantic_near_weight*d

    def _find_object_candidates(self, query, limit=None):
        """v10.6.5：返回同类【多个候选区域】，按综合分从优到劣排序。

        为什么需要"多个"：语义图是区域级的（一个条目 = 大致方位 + 半径），
        同一类别可能真的存在多个物体（一个家里肯定不止一把椅子；也可能因为
        测量噪声，同一台冰箱留下两条各自都合理的区域）。导航的正确做法是
        【逐个区域试】：先把车送到最优区域做视觉伺服，失败就换下一个区域，
        而不是只认一个坐标、错了就整体失败。

        返回列表，元素为 dict：
            {sx, sy, mx, my, label, entry, score, region_radius, obs_count}
        （sx/sy 为语义图 S 系；mx/my 为 map 系，可直接发 move_base。）
        """
        cats, area_id = self._resolve_query_categories(query)
        if area_id is not None:
            return []
        semap = self._read_semantic_map()
        diag = {'query': query, 'status': 'unreadable', 'categories': [], 'rejected': []}
        self._semantic_lookup = diag
        self._semantic_reason = ''
        if not isinstance(semap, dict):
            return []
        if self._saved_map_metadata().get('semantic_ready') is False:
            diag['status'] = 'projection'
            self._semantic_reason = '本轮保存未确认有效家具坐标，已跳过磁盘残留的语义目标'
            return []
        diag['categories'] = sorted(k for k in semap if not k.startswith('_'))
        if not self._semantic_projection_ok(semap):
            diag['status'] = 'projection'
            rospy.logwarn('[语义查询10819] %s', self._semantic_reason)
            return []
        if not diag['categories']:
            diag['status'] = 'empty'
            return []
        self._load_nav_origin()
        meta = semap.get('_meta', {})
        if not isinstance(meta, dict):
            diag['status'] = 'projection'
            self._semantic_reason = '语义地图坐标元数据不是对象'
            return []
        frame = meta.get('coordinate_frame')
        map_frame = meta.get('map_frame', 'map')
        if isinstance(frame, str):
            frame = frame.lstrip('/')
        uses_origin = meta.get('origin_offset_enabled', frame != 'map')
        if not isinstance(map_frame, str) or map_frame.lstrip('/') != 'map':
            diag['status'] = 'projection'
            self._semantic_reason = '语义地图参考系与导航目标 map 不一致：%s' % map_frame
            return []
        expected_frame = 'S' if uses_origin else 'map'
        try:
            if type(uses_origin) is not bool or frame not in (None, expected_frame):
                raise ValueError('坐标系与原点开关冲突')
            ref = meta.get('origin_offset', self.nav_origin) if uses_origin else dict(x=0., y=0., yaw=0.)
            ref = {k: float(ref[k]) for k in ('x', 'y', 'yaw')}
            if not all(math.isfinite(v) for v in ref.values()):
                raise ValueError('原点数值无效')
        except (TypeError, KeyError, ValueError) as exc:
            diag['status'] = 'projection'
            self._semantic_reason = '语义坐标元数据无效：' + str(exc)
            return []
        matched = False
        cands = []
        for key, entries in semap.items():
            if key.lower().strip() not in (cats or []):
                continue
            matched = True
            if not isinstance(entries, list):
                diag['rejected'].append('%s: 类别记录不是列表' % key)
                continue
            if not entries:
                diag['rejected'].append('%s: 类别列表为空' % key)
            for index, e in enumerate(entries):
                reason = self._semantic_entry_reason(e, key)
                if reason:
                    fields = ({k: e.get(k) for k in ('obs_count', 'unique_obs_count',
                              'confidence', 'candidate', 'verified', 'layer', 'mobility')}
                              if isinstance(e, dict) else {})
                    detail = '%s[%d]: %s %s' % (key, index, reason, fields)
                    diag['rejected'].append(detail)
                    continue
                sx, sy = float(e['x']), float(e['y'])
                mx, my = self._semantic_to_map(sx, sy, ref)
                entry = dict(e)
                entry.pop('observer_map_xy', None)
                observer = entry.get('last_seen_pose')
                if isinstance(observer, dict):
                    try:
                        xy = self._semantic_to_map(float(observer['x']), float(observer['y']), ref)
                        if all(math.isfinite(v) for v in xy):
                            entry['observer_map_xy'] = xy
                    except (TypeError, KeyError, ValueError):
                        pass
                cands.append({'sx': sx, 'sy': sy, 'mx': mx, 'my': my, 'label': key, 'entry': entry,
                              'score': self._entry_score_near(e, sx, sy, map_xy=(mx, my)),
                              'region_radius': float(e.get('region_radius', e.get('radius', .35)) or .35),
                              'obs_count': int(e['obs_count'])})
        diag['status'] = 'available' if cands else ('rejected' if matched else 'missing')
        rospy.loginfo('[语义查询10819] target=%s status=%s accepted=%d rejected=%s',
                      query, diag['status'], len(cands), diag['rejected'])
        if not cands:
            return []
        # Nearby furniture can be real (e.g. chair beside refrigerator).
        # Penalize ambiguity, never delete a multi-observation target solely by proximity.
        for c in cands:
            for okey, entries in semap.items():
                if okey.startswith('_') or okey in cats or not isinstance(entries, list):
                    continue
                conflict = any(self._semantic_entry_ok(e) and
                    math.hypot(float(e['x'])-c['sx'], float(e['y'])-c['sy']) <= self.phantom_conflict_radius and
                    int(e.get('obs_count', 0)) >= max(3, 2*c['obs_count']) for e in entries)
                if conflict:
                    c['score'] -= .75
                    c['semantic_conflict'] = True
                    break
        # v10.9.0: Map-clearance approachability bonus (deprioritize under-table/dead-corner instances)
        with self._grid_lock:
            _grid = self._latest_grid
        if _grid is not None and len(cands) > 1:
            try:
                gw, gh, gres, gox, goy, gdata = _grid
                for c in cands:
                    open_cnt = 0
                    for r_ring in (0.65, 1.05):
                        for k_ang in range(8):
                            ang = k_ang * (math.pi / 4.0)
                            px = c['mx'] + r_ring * math.cos(ang)
                            py = c['my'] + r_ring * math.sin(ang)
                            ix = int(math.floor((px - gox) / gres))
                            iy = int(math.floor((py - goy) / gres))
                            if 2 <= ix < gw - 2 and 2 <= iy < gh - 2:
                                ok_patch = True
                                for dy in (-2, 0, 2):
                                    for dx in (-2, 0, 2):
                                        v = gdata[(iy + dy) * gw + (ix + dx)]
                                        if v < 0 or v > 25:
                                            ok_patch = False
                                            break
                                    if not ok_patch:
                                        break
                                if ok_patch:
                                    open_cnt += 1
                    c['open_views'] = open_cnt
                    if open_cnt == 0:
                        c['score'] -= 1.8
                    else:
                        c['score'] += min(0.6, 0.08 * open_cnt)
            except Exception:
                pass
        # Preserve every eligible alternate; rank verified / high-evidence fixtures ahead of
        # low-observation single-glimpse phantoms while keeping full multi-candidate fallback.
        def _cand_rank(c):
            e = c.get('entry') or {}
            verified_high = bool(e.get('verified')) or (
                not e.get('candidate') and c['obs_count'] >= max(5, self.patrol_min_obs))
            return (verified_high, c['obs_count'] >= self.patrol_min_obs, c['score'])
        cands.sort(key=_cand_rank, reverse=True)
        for c in cands:
            if c['obs_count'] < self.patrol_min_obs:
                rospy.logwarn('[导航-v10.6.5] 候选 "%s" 仅被观测 %d 次(<patrol_min_obs=%d)，'
                              '区域半径 %.2fm；将按优劣逐个尝试',
                              c['label'], c['obs_count'], self.patrol_min_obs,
                              c['region_radius'])
        if limit is not None:
            cands = cands[:max(1, int(limit))]
        return cands

    def _find_object(self, query):
        """返回 (x,y,英文类别,entry)；找不到返回 None。

        v10.6.5：改为委托 _find_object_candidates，取综合分最高的区域
        （保持旧的单返回值契约，老调用方不受影响）。"""
        cats, area_id = self._resolve_query_categories(query)
        if area_id is not None:
            self._load_nav_origin()
            if area_id == 'start':
                o = self.nav_origin
                return o['x'], o['y'], area_id, {'area': True, 'yaw': o['yaw']}
            point = self.nav_points.get(area_id)
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                return None
            if not all(math.isfinite(float(v)) for v in point):
                return None
            return point[0], point[1], area_id, {'area': True, 'yaw': point[2] if len(point) > 2 else 0.0}
        cands = self._find_object_candidates(query, limit=1)
        if not cands:
            return None
        c = cands[0]
        return c['mx'], c['my'], c['label'], c['entry']

    def _build_patrol_points(self):
        """Use the same semantic eligibility as goto; nearest-neighbour from current pose."""
        self._load_nav_origin()
        chosen = []
        seen = set()
        for cat in PATROL_CATEGORIES:
            for c in self._find_object_candidates(cat):
                key = c['entry'].get('instance_uid') or (c['label'], c['mx'], c['my'])
                if key in seen:
                    continue
                seen.add(key)
                chosen.append({'label': c['label'], 'x': c['mx'], 'y': c['my'],
                               'entry': c['entry'], 'last_seen_pose': c['entry'].get('last_seen_pose')})
        rx, ry = self.robot_pose['x'], self.robot_pose['y']
        out = []
        while chosen and len(out) < self.patrol_max_points:
            i = min(range(len(chosen)), key=lambda j: math.hypot(chosen[j]['x']-rx, chosen[j]['y']-ry))
            q = chosen.pop(i)
            out.append(q)
            rx, ry = q['x'], q['y']
        return out

    # ================================================================
    # move_base 目标
    # ================================================================
    def _recover_obstacle(self):
        self._recovery_calls = getattr(self, '_recovery_calls', 0)+1
        from task_progress import recover
        last_stamp = last_wall = last_pose = None
        def pose():
            nonlocal last_stamp, last_wall, last_pose
            edge = self._tf_cache.get('base_link')
            if not edge or edge.get('static') or edge.get('parent') != 'odom':
                return None
            try:
                stamp, received = edge['stamp'], edge['received']
                now = time.monotonic()
                age = self._ros_seconds()-stamp
                x, y, _ = edge['t']
                q = edge['q']
                if (not math.isfinite(stamp) or stamp <= 0. or not -.05 <= age <= .30
                        or not 0 <= now-received <= .30 or len(q) != 4
                        or not all(math.isfinite(v) for v in (x, y) + tuple(q))):
                    return None
                norm = math.sqrt(sum(v*v for v in q))
                if abs(norm-1.) > .05 or not self._pose_fresh():
                    return None
                measured = (x, y, self._quat_to_yaw(tuple(v/norm for v in q)))
                if last_stamp is not None and stamp <= last_stamp:
                    if stamp != last_stamp or measured != last_pose or now-last_wall > .30:
                        return None
                else:
                    last_stamp, last_wall, last_pose = stamp, min(received, now-max(0., age)), measured
                return measured
            except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
                return None
        def publish(v,w):
            msg=Twist();msg.linear.x=v;msg.angular.z=w
            with self._task_lock:
                if v or w:
                    if self._cancelled() or self._permit_stopped:return
                self.recovery_pub.publish(msg)
        self._cancel_goals()
        self._push_json({'type':'patrol' if self.patrol_active else 'nav',
                         'state':'recovering','message':'通道受阻，短退/转向后重新规划'})
        return recover(self._cancelled,
            lambda: self._retreat_advice.merge(self._health, time.monotonic()) if self._health_ok() else {},
            pose,publish,self._wait_cancel,
            report=lambda stage, distance, spin: rospy.logwarn(
                '[恢复10816] %s 实测进展=%.3f(m或rad) 转向允许=%s', stage, distance, spin),
            turn_sign=1 if self._recovery_calls % 2 else -1)

    def _release_forward_lock(self, reason):
        self._publish_zero_vel()
        rospy.logwarn('[防推物10827] 导航收到持续前进锁 %s，取消目标并受控恢复', reason)
        if reason == 'bumper_unavailable':
            raise ForwardLockError('保险杠信号缺失，自动前进已停止')
        self._recover_obstacle()
        # Wait for positive, current clearance from the gate after recovery.
        ended = time.monotonic()
        while not self._cancelled() and time.monotonic()-ended < .8:
            if self._retreat_advice.forward_lock(time.monotonic(), since=ended) == '':
                return
            self._wait_cancel(.05)
        if self.stop_event.is_set() or self.patrol_stop_event.is_set():
            raise ForwardLockError('用户已停止任务')
        raise ForwardLockError('受控恢复后未确认前进锁解除（%s），已停车' % reason)

    def _send_goal_and_wait(self, x, y, yaw=0.0, timeout=None):
        end = time.monotonic()+float(timeout or self.nav_goal_timeout)
        for attempt in range(3):
            if time.monotonic() >= end:
                return False, '导航时限耗尽'
            self._obstacle_blocked = False
            ok, detail = self._send_goal_once(x,y,yaw,max(.01,end-time.monotonic()))
            if ok or self._cancelled() or not self._health_ok() or not self._pose_fresh():
                return ok, detail
            if time.monotonic()>=end:return False, detail+'；导航时限耗尽'
            lock = self._retreat_advice.forward_lock(time.monotonic())
            if lock:
                self._release_forward_lock(lock)
                if attempt == 2:
                    return False, '前进锁已解除，当前目标重试次数耗尽'
            elif attempt < 2:
                self._recover_obstacle()
            if attempt < 2:
                self._clear_costmaps()
        return False, detail + '；恢复重试预算耗尽'

    def _send_goal_once(self, x, y, yaw=0.0, timeout=None):
        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = 'map'
        goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.pose.position.x = x
        goal.target_pose.pose.position.y = y
        q = yaw_to_quaternion(yaw)
        goal.target_pose.pose.orientation.x = q['x']
        goal.target_pose.pose.orientation.y = q['y']
        goal.target_pose.pose.orientation.z = q['z']
        goal.target_pose.pose.orientation.w = q['w']
        with self._task_lock:
            if self._cancelled():
                return False, self._blocked_reason or '导航已取消'
            if not self._pose_fresh() or not self._health_ok():
                return False, '定位或激光健康失效，未发送目标'
            self.move_base_client.send_goal(goal)
        # v10.4.3：分段等待，以便在急停 BLOCKED 时（回调已 cancel_all_goals）最迟约1s中断，
        # 不再阻塞到180s超时，根治"前进急停→后退→又前进"无限循环。
        deadline = float(timeout or self.nav_goal_timeout)
        step = 1.0
        waited = 0.0
        from task_progress import GoalProgress
        progress = GoalProgress((x, y, yaw))
        ok = False
        while waited < deadline:
            if self._cancelled() and not self._nav_blocked.is_set():
                self.move_base_client.cancel_goal()
                return False, '导航已取消'
            if (getattr(self,'_obstacle_blocked',False)
                    or self._retreat_advice.blocked('nav', time.monotonic())):
                self.move_base_client.cancel_goal()
                return False, 'OBSTACLE'
            if self._nav_blocked.is_set():
                self.move_base_client.cancel_goal()
                return False, "BLOCKED"
            if not self._health_ok():
                self.move_base_client.cancel_goal()
                self.cmd_vel_pub.publish(Twist())
                rospy.logwarn('[导航10832] 激光安全健康失效，取消目标: %s', self._health_failure_reason())
                return False, '定位或激光健康失效，已取消目标'
            if not self._pose_fresh():
                # Guard against 1-tick AMCL TF/covariance jitter while laser health is OK
                self._wait_cancel(0.25)
                if not self._pose_fresh() or not self._health_ok():
                    self.move_base_client.cancel_goal()
                    self.cmd_vel_pub.publish(Twist())
                    rospy.logwarn('[导航10832] 定位失效，取消目标: %s cov=%s',
                                  self._localization_diagnostic(), self.pose_cov)
                    return False, '定位或激光健康失效，已取消目标'
            if progress.stalled(tuple(self.robot_pose[k] for k in ('x','y','yaw')), time.monotonic()):
                self.move_base_client.cancel_goal()
                return False, '连续20秒无实际运动，转入恢复重规划'
            if getattr(self,'_coverage',None) is not None:
                self._coverage.observe(self.robot_pose['x'],self.robot_pose['y'])
            ok = self.move_base_client.wait_for_result(rospy.Duration(step))
            if ok:
                break
            waited += step
        if self._nav_blocked.is_set():
            return False, "BLOCKED"
        if not ok:
            self.move_base_client.cancel_goal()
            return False, "导航超时"
        state = self.move_base_client.get_state()
        if self._cancelled() or not self._pose_fresh() or not self._health_ok():
            self.move_base_client.cancel_goal()
            return False, '到达时定位、健康或任务许可失效'
        if state == GoalStatus.SUCCEEDED:
            return True, "arrived"
        reason = self._goal_state_reason(state)
        rospy.logerr('[导航-v10.2] move_base 未成功 goal=(%.2f,%.2f,%.0f°) state=%s：%s',
                     x, y, math.degrees(yaw), state, reason)
        return False, "导航失败(state=%s)：%s" % (state, reason)

    @staticmethod
    def _goal_state_reason(state):
        '''actionlib GoalStatus 码 -> 中文可操作原因（重点 state=4 ABORTED）。'''
        table = {
            0: '目标排队中(PENDING)',
            1: '目标执行中(ACTIVE)',
            2: '被抢占(PREEMPTED，可能有新目标覆盖)',
            4: '规划中止(ABORTED)：多为全局规划找不到路——目标落在膨胀障碍/未知区、定位与地图错位、'
               '或目标点不可达；请核对建图质量与当前定位，并让目标远离墙体',
            5: '目标被拒绝(REJECTED)：目标非法或落在代价地图障碍内',
            6: '正在抢占(PREEMPTING)',
            7: '正在召回(RECALLING)',
            8: '已召回(RECALLED)',
            9: '目标丢失(LOST)，建议清代价地图后重试',
        }
        try:
            return table.get(int(state), '未知状态(%s)' % state)
        except Exception:
            return '未知状态(%s)' % state

    def _cancel_goals(self):
        try:
            self.move_base_client.cancel_all_goals()
        except Exception:
            pass

    def _safety_status_cb(self, msg):
        """v10.4.3：急停状态回调。导航/巡检期间同方向连续脱困失败(BLOCKED)时，立即取消全部
        move_base 目标，让 _send_goal_and_wait 快速返回，由上层诚实失败(goto)/跳过(patrol)。
        建图时 nav_busy/patrol_active 均 False，由 frontier 自行处理，本回调不介入。"""
        try:
            data = msg.data or ""
        except Exception:
            return
        if 'BLOCKED' in data:
            if not (self.nav_busy or self.patrol_active): return
            self._obstacle_blocked = True
            self._cancel_goals()
            return
        reason = next((s for s in ('SCAN_STALE', 'INVALID', 'BLOCKED') if s in data), None)
        if reason is None:
            return
        with self._task_lock:
            owner = self._task_active
            if not (self.nav_busy or self.patrol_active or (owner and owner['kind'] in ('nav', 'patrol'))):
                return   # 启动时 INVALID 不污染以后任务
            self._blocked_reason = reason
            self._nav_blocked.set()
            self.stop_motion()
            self._cancel_goals()
            self._push_json({'type': owner['kind'] if owner else 'nav', 'state': 'failed',
                             'reason': reason, 'message': '安全监控取消导航：' + reason})

    # ================================================================
    # 导航栈子进程管理
    # ================================================================
    def _ros_bash_prefix(self):
        bash = "source /opt/ros/melodic/setup.bash; "
        bash += "source $HOME/agilex_ws/devel/setup.bash; "
        if self.conda_env:
            bash += ("source $HOME/miniconda3/etc/profile.d/conda.sh && "
                     "conda activate %s && " % self.conda_env)
        return bash

    def _publish_initial_pose(self):
        """v10.2 向 amcl 发布初始位姿=建图起点 O(map系)。导航/巡检前必须把车摆回建图起点、朝向一致。"""
        try:
            ox, oy, oyaw = self.nav_origin['x'], self.nav_origin['y'], self.nav_origin['yaw']
            msg = PoseWithCovarianceStamped()
            msg.header.frame_id = 'map'
            msg.header.stamp = rospy.Time.now()
            msg.pose.pose.position.x = ox
            msg.pose.pose.position.y = oy
            msg.pose.pose.orientation.z = math.sin(oyaw / 2.0)
            msg.pose.pose.orientation.w = math.cos(oyaw / 2.0)
            # 起点先验：已知车在 O，用小协方差把粒子紧紧锁在起点附近，避免被前向180°雷达错误收敛到错位姿
            msg.pose.covariance[0] = self.reloc_init_cov_xy
            msg.pose.covariance[7] = self.reloc_init_cov_xy
            msg.pose.covariance[35] = self.reloc_init_cov_a
            self.initialpose_pub.publish(msg)
            rospy.loginfo('[导航-v10.2] 已发布 amcl 起点先验 O=(%.2f,%.2f,%.0f°) 小协方差(%.3f/%.3f/%.3f)；请确认车已摆回建图起点',
                          ox, oy, math.degrees(oyaw),
                          self.reloc_init_cov_xy, self.reloc_init_cov_xy, self.reloc_init_cov_a)
        except Exception as e:
            rospy.logwarn("[导航] 发布初始位姿失败: %s", str(e))

    def _request_global_localization(self):
        """调用 amcl /global_localization：在整张地图均匀撒粒子，用于车位置未知时的全局定位。

        与发 initialpose(0,0,0) 的区别：后者把粒子锁在建图原点，车若不在原点会定位到错误位置；
        全局撒粒子后原地转一圈，amcl 用激光在整张地图里匹配出真实车位姿。
        """
        if _SrvEmpty is None:
            return False
        try:
            rospy.wait_for_service('/global_localization', timeout=3.0)
            # Wait for map availability, not an AMCL pose that may be latched
            # before move_base readiness and then cleared by the startup code.
            deadline = time.monotonic() + 8.
            while self._latest_grid is None and time.monotonic() < deadline:
                if self._cancelled():
                    return False
                self._wait_cancel(.1)
            if self._latest_grid is None:
                rospy.logwarn('[导航10812] 未收到地图，未请求全局定位')
                return False
            rospy.ServiceProxy('/global_localization', _SrvEmpty)()
            rospy.loginfo("[导航] 已请求 AMCL 全局定位（全图均匀撒粒子）")
            return True
        except Exception as e:
            rospy.logwarn("[导航] 全局定位服务调用失败: %s", str(e))
            return False

    def _request_nomotion_update(self, times=4):
        """静止时让 amcl 再执行若干次粒子更新（不运动也更新），帮助转圈结束后快速收敛。"""
        if _SrvEmpty is None:
            return
        try:
            rospy.wait_for_service('/request_nomotion_update', timeout=1.0)
            cli = rospy.ServiceProxy('/request_nomotion_update', _SrvEmpty)
            for _ in range(times):
                try:
                    cli()
                except Exception:
                    pass
                time.sleep(0.25)
        except Exception:
            pass

    def _spin_once(self, watch_cats=None):
        """原地慢转指定角度（差速车只转不平移），返回前确保停转。

        v10.6.10：新增 `watch_cats` —— 转这一圈的同时**顺便做视觉搜索**。
        这样"重定位要转的 360°"与"起点环视要转的 360°"合成同一次旋转，
        既省时间，又避免"先转一圈把起始位姿破坏掉、再去做定位"这个错误顺序
        （实车 00_bridge_20261018_214656.log：起点环视热调了 23s 之后才发
        amcl 起点先验，AMCL 第 1 圈就给出 aa=1.551 的爆掉协方差、被迫转第 2 圈）。

        v10.7.0：改用 monotonic + 逐周期取消检查。旧实现用 ROS Rate，
        一旦 /clock 异常或用户 stop，这一圈仍会转完（最长约 18s）。
        """
        found = None
        next_poll = 0.
        def check_target():
            nonlocal found, next_poll
            if watch_cats and found is None and time.monotonic() >= next_poll:
                next_poll = time.monotonic() + .2
                seen, bearing = self._seen_streak_ok(watch_cats)
                if seen:
                    found = bearing or 0.
        self._reloc_sensor_failure = self._turn_measured(
            self.reloc_spin_angle, self.reloc_spin_rate, check_target)
        return found

    def _reloc_converged(self):
        """根据 /amcl_pose 协方差判断定位是否已收敛（位置/朝向方差都低于阈值）。"""
        c = self.pose_cov
        return (c.get("xx", 9.0) < self.reloc_cov_xy and
                c.get("yy", 9.0) < self.reloc_cov_xy and
                c.get("aa", 9.0) < self.reloc_cov_a)

    def _check_localization_consistency(self):
        """v10.0 起点先验定位一致性校验（根治假定位的关键）。
        转完一圈后 AMCL 位姿必须仍贴近 (0,0,0)：
          - 平面偏差 < reloc_origin_tol(0.5m)
          - 朝向偏差 < reloc_yaw_tol(0.5rad)
          - 协方差对角线 < 阈值(xx<0.15, yy<0.15, aa<0.12)
          - 连续 reloc_pose_stable_samples 次采样位姿变化 < 0.1m（粒子稳定）
        返回 (ok: bool, detail: str)。不满足即诚实 failed，绝不发导航目标。
        """
        ox, oy, oyaw = self.nav_origin['x'], self.nav_origin['y'], self.nav_origin['yaw']
        rx = float(self.robot_pose.get('x', 0.0))
        ry = float(self.robot_pose.get('y', 0.0))
        ryaw = float(self.robot_pose.get('yaw', 0.0))
        cov = self.pose_cov
        dev_xy = math.hypot(rx - ox, ry - oy)
        if dev_xy >= self.reloc_origin_tol:
            return False, "定位偏离起点%.2fm(>%.2fm)，车未在充电点" % (dev_xy, self.reloc_origin_tol)
        dev_yaw = abs(((ryaw - oyaw + math.pi) % (2.0 * math.pi)) - math.pi)
        if dev_yaw >= self.reloc_yaw_tol:
            return False, "定位朝向偏差%.2frad(>%.2frad)" % (dev_yaw, self.reloc_yaw_tol)
        if (cov.get("xx", 9.0) > 0.15 or cov.get("yy", 9.0) > 0.15 or
                cov.get("aa", 9.0) > 0.12):
            return False, "定位协方差偏大(xx=%.3f yy=%.3f aa=%.3f)" % (
                cov.get("xx", 9.0), cov.get("yy", 9.0), cov.get("aa", 9.0))
        samples = []
        for _ in range(max(1, self.reloc_pose_stable_samples)):
            samples.append((float(self.robot_pose.get('x', 0.0)),
                            float(self.robot_pose.get('y', 0.0))))
            time.sleep(0.3)
        max_move = 0.0
        for i in range(len(samples)):
            for j in range(i + 1, len(samples)):
                d = math.hypot(samples[i][0] - samples[j][0],
                               samples[i][1] - samples[j][1])
                max_move = max(max_move, d)
        if max_move >= 0.1:
            return False, "定位粒子未稳定(采样间漂移%.2fm)" % max_move
        return True, "定位一致(偏差%.2fm,协方差OK,粒子稳定)" % dev_xy

    def _try_local_pose_seed(self):
        """Verify a bounded origin-neighbourhood proposal before global sampling."""
        try:
            from local_pose_seed import propose
        except ImportError as exc:
            rospy.logwarn('[定位10817] 局部候选依赖缺失: %s', str(exc))
            return False
        # New map-server data and live scans must be available before proposing.
        deadline = time.monotonic()+3.
        while time.monotonic() < deadline:
            if self._cancelled():return False
            if self._latest_grid is not None and self._scan_age() <= .6:break
            self._wait_cancel(.1)
        if self._latest_grid is None or self._scan_age() > .6:return False
        with self._scan_lock:
            scan = self._latest_scan
        laser = self._laser_pose_in_base(scan)
        if laser is None:return False
        with self._grid_lock:
            grid = self._latest_grid
        try:
            proposal, detail = propose(grid, scan, laser, self.nav_origin, self._cancelled)
        except (ValueError, TypeError, AttributeError, IndexError, KeyError) as exc:
            rospy.logwarn('[定位10816] 局部候选数据无效: %s', str(exc))
            return False
        rospy.loginfo('[定位10816] 起点附近匹配候选: %s', detail)
        if proposal is None or self._cancelled():return False
        # Reset before publish; no pre-initialization pose can certify this seed.
        self._pose_received = None
        self.pose_cov = {'xx': 9., 'yy': 9., 'aa': 9.}
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = rospy.Time.now()
        msg.pose.pose.position.x = proposal['x']
        msg.pose.pose.position.y = proposal['y']
        msg.pose.pose.orientation.z = math.sin(proposal['yaw']/2.)
        msg.pose.pose.orientation.w = math.cos(proposal['yaw']/2.)
        msg.pose.covariance[0] = msg.pose.covariance[7] = .04
        msg.pose.covariance[35] = .03
        self.initialpose_pub.publish(msg)
        rospy.loginfo('[定位10816] 激光候选初始化AMCL (%.2f,%.2f,%.1f度)，等待新帧确认',
                      proposal['x'], proposal['y'], math.degrees(proposal['yaw']))
        for _ in range(3):
            if self._cancelled():return False
            self._request_nomotion_update(times=2)
            self._wait_cancel(.25)
            if not self._reloc_converged() or not self._pose_fresh():continue
            ok, detail = self._confirm_scan_alignment()
            if ok and self._reloc_converged() and self._pose_fresh():
                self.reloc_quality = 'good'
                rospy.loginfo('[定位10816] 局部候选经AMCL及三帧验证通过: %s', detail)
                return True
        rospy.logwarn('[定位10816] 局部候选未通过新帧验证，转全局定位')
        return False

    @staticmethod
    def _load_build_revision():
        try:
            sha_path = os.path.join(PKG_ROOT, 'BUILD_SHA.txt')
            if os.path.isfile(sha_path):
                with open(sha_path, 'r', encoding='utf-8', errors='ignore') as f:
                    line = f.readline().strip()
                    if line:
                        return line
            git_head = os.path.join(PKG_ROOT, '.git', 'HEAD')
            if os.path.isfile(git_head):
                with open(git_head, 'r', encoding='utf-8', errors='ignore') as f:
                    head = f.readline().strip()
                if head.startswith('ref:'):
                    ref_rel = head.split(':', 1)[1].strip()
                    ref_path = os.path.join(PKG_ROOT, '.git', *ref_rel.split('/'))
                    if os.path.isfile(ref_path):
                        with open(ref_path, 'r', encoding='utf-8', errors='ignore') as rf:
                            sha = rf.readline().strip()
                            if len(sha) == 40:
                                return sha
                elif len(head) == 40:
                    return head
            rev_path = os.path.join(PKG_ROOT, 'BUILD_REVISION.txt')
            if os.path.isfile(rev_path):
                with open(rev_path, 'r', encoding='utf-8', errors='ignore') as f:
                    line = f.readline().strip()
                    if line:
                        return line
        except Exception:
            pass
        return ALGO_RELEASE

    @staticmethod
    def _valid_det_item(det_item, fw=None, fh=None):
        """Strict item-level validation for /yolo_detections entries (v10.14.0 M2/R1-M3/R2-M7).
        Rejects booleans, strings, overflowing/non-finite coordinates, and out-of-image boxes."""
        if not isinstance(det_item, dict):
            return False
        raw_lbl = det_item['label'] if 'label' in det_item else det_item.get('class_name')
        if not isinstance(raw_lbl, str) or not raw_lbl.strip():
            return False
        if 'confidence' not in det_item:
            return False
        raw_c = det_item.get('confidence')
        if isinstance(raw_c, bool) or not isinstance(raw_c, (int, float)):
            return False
        try:
            conf = float(raw_c)
        except (TypeError, ValueError, OverflowError):
            return False
        if not math.isfinite(conf) or conf < 0.0 or conf > 1.0:
            return False
        bb = det_item.get('bbox')
        if not isinstance(bb, (list, tuple)) or len(bb) != 4:
            return False
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in bb):
            return False
        try:
            x1, y1, x2, y2 = [float(v) for v in bb]
        except (TypeError, ValueError, OverflowError):
            return False
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return False
        if x2 <= x1 or y2 <= y1 or y1 < 0.0 or x1 < 0.0:
            return False
        if fw is not None:
            try:
                fw_f = float(fw)
            except (TypeError, ValueError, OverflowError):
                return False
            if math.isfinite(fw_f) and fw_f > 1.0 and x2 > fw_f + 1e-6:
                return False
        if fh is not None:
            try:
                fh_f = float(fh)
            except (TypeError, ValueError, OverflowError):
                return False
            if math.isfinite(fh_f) and fh_f > 1.0 and y2 > fh_f + 1e-6:
                return False
        return True

    def _frame_invalid_reason(self, meta):
        """Return non-None fault reason if a cached YOLO frame cannot be trusted (v10.11.1 R1-M1/M5)."""
        if not isinstance(meta, dict):
            return None
        if meta.get('frame_invalid') or meta.get('degraded'):
            return 'degraded_or_invalid'
        if meta.get('malformed_detections'):
            return 'malformed_detections'
        cl = meta.get('coco_loaded', None)
        ci = meta.get('coco_inference_ok', None)
        # Reject explicit non-True values (False, 0, empty string, etc.)
        if 'coco_loaded' in meta and cl is not None and not (type(cl) is bool and cl is True):
            return 'coco_not_ready'
        if 'coco_inference_ok' in meta and ci is not None and not (type(ci) is bool and ci is True):
            return 'coco_not_ready'
        # Under production metadata contract, require explicit boolean True on both flags.
        if getattr(self, 'require_detection_metadata', True) and meta.get('metadata_present'):
            if not (type(cl) is bool and cl is True and type(ci) is bool and ci is True):
                return 'coco_not_ready'
        return None

    @staticmethod
    def _scan_stamp_sec(scan):
        if scan is None:
            return None
        try:
            hdr = getattr(scan, 'header', None)
            st = getattr(hdr, 'stamp', None) if hdr is not None else None
            if st is None:
                return None
            val = float(st.to_sec())
            return val if math.isfinite(val) else None
        except Exception:
            return None

    def _wait_fresh_scan(self, min_stamp=None, max_age=0.6, timeout=1.5):
        """Wait for a fresh /scan (and stamped >= min_stamp after a turn). Never return stale/pre-turn scans."""
        end = time.monotonic() + max(0.0, float(timeout))
        max_iters = max(2, int(max(0.0, float(timeout)) / 0.05) + 4)
        last_stamp = None
        last_age = float('inf')
        self._last_fresh_scan_meta = None
        for _ in range(max_iters):
            if self._cancelled():
                return None, last_stamp, last_age
            with self._scan_lock:
                scan = self._latest_scan
                smeta = dict(self._scan_meta) if isinstance(self._scan_meta, dict) else None
            age = self._scan_age()
            stamp = self._scan_stamp_sec(scan)
            last_stamp, last_age = stamp, age
            stamp_ok = (min_stamp is None) or (stamp is not None and stamp >= float(min_stamp))
            if scan is not None and math.isfinite(age) and age <= max_age and stamp_ok:
                self._last_fresh_scan_meta = smeta
                return scan, stamp, age
            if time.monotonic() >= end:
                break
            self._wait_cancel(0.05)
        return None, last_stamp, last_age

    def _collect_live_semantic_bundle(self, min_capture=None, scan_stamp=None, require_scan_sync=True):
        """Extract fresh live YOLO furniture observations plus explicit visual frame validity.

        Returns (observations, frame_valid, frame_meta).
        v10.10.1 (R1-M1/M2): Strictly separates missing/stale/pre-turn/skewed/degraded/
        coco-unloaded/malformed/subthreshold/unsynced frames (frame_valid=False -> negative
        visibility absence penalty forbidden) from verified fresh post-turn camera frames.
        Never falls back past a newer degraded/invalid frame to an older frame.
        """
        self._yolo_lock.acquire()
        try:
            frames = list(self._yolo_history)
            meta_map = dict(self._yolo_meta)
        finally:
            self._yolo_lock.release()
        if not frames:
            return [], False, {'frame_valid': False, 'reason': 'no_stream', 'capture_stamp': None}
        hfov = math.radians(self.servo_hfov)
        last_reason = None
        newest_checked = False
        for stamp, dets, fw in reversed(frames[-5:]):
            age = self._frame_age(stamp)
            if not math.isfinite(age) or age > 1.5:
                if last_reason is None:
                    last_reason = 'stale'
                continue
            meta = meta_map.get(stamp, {})
            capture = meta.get('capture')
            if min_capture is not None:
                if capture is None or not math.isfinite(capture) or capture < min_capture:
                    if last_reason is None:
                        last_reason = 'pre_turn'
                    continue
            inv_reason = self._frame_invalid_reason(meta)
            if not fw or fw <= 0:
                inv_reason = inv_reason or 'degraded_or_invalid'
            if inv_reason is not None:
                if not newest_checked:
                    return [], False, {
                        'frame_valid': False, 'reason': inv_reason, 'capture_stamp': None,
                    }
                if last_reason is None:
                    last_reason = inv_reason
                continue
            newest_checked = True
            scan_dt = None
            if scan_stamp is not None:
                try:
                    sc_val = float(scan_stamp)
                except (ValueError, TypeError):
                    sc_val = float('nan')
                if not math.isfinite(sc_val):
                    return [], False, {
                        'frame_valid': False, 'reason': 'invalid_scan_stamp', 'capture_stamp': None,
                    }
                if capture is not None:
                    scan_dt = abs(float(capture) - sc_val)
                    if scan_dt > 0.85:
                        if last_reason is None:
                            last_reason = 'scan_time_skew'
                        continue
            elif require_scan_sync and capture is not None:
                return [], False, {
                    'frame_valid': False, 'reason': 'invalid_scan_stamp', 'capture_stamp': None,
                }
            out = []
            suppressed_neg = set()
            has_weighted_landmark = False
            try:
                from global_pose_seed import canonical_label as _gps_canon, STATIC_TIER_WEIGHT as _gps_static_w
            except Exception:
                _gps_canon = lambda x: str(x or '').strip().lower()
                _gps_static_w = {}
            fh_meta = meta.get('frame_height')
            for det in dets or []:
                if not self._valid_det_item(det, fw, fh_meta):
                    return [], False, {
                        'frame_valid': False, 'reason': 'malformed_detections',
                        'capture_stamp': capture, 'frame_id': meta.get('id'),
                    }
                lbl = (det['label'] if 'label' in det else det['class_name']).strip().lower()
                conf = float(det['confidence'])
                canon_lbl = _gps_canon(lbl)
                if conf < 0.45:
                    if conf >= 0.20:
                        suppressed_neg.add(canon_lbl or lbl)
                    continue
                seen, opt_b, _ = target_bearing_from_detections([det], [lbl], fw, hfov)
                if not seen or opt_b is None or not math.isfinite(opt_b):
                    return [], False, {
                        'frame_valid': False, 'reason': 'malformed_detections',
                        'capture_stamp': capture, 'frame_id': meta.get('id'),
                    }
                base_b = self._camera_to_base_bearing(opt_b)
                rng = None
                if capture is not None:
                    d_cap, _, d_cur, _, _ = self._paired_target_ranges(capture, base_b)
                    rng = d_cap if d_cap is not None else d_cur
                if canon_lbl in _gps_static_w:
                    has_weighted_landmark = True
                out.append({'label': lbl, 'bearing': base_b, 'confidence': conf, 'range': rng})
            if suppressed_neg and not has_weighted_landmark:
                return [], False, {
                    'frame_valid': False,
                    'reason': 'uncertain_subthreshold',
                    'capture_stamp': capture,
                    'frame_id': meta.get('id'),
                    'suppressed_neg_labels': sorted(suppressed_neg),
                    'frame_age_sec': round(age, 3),
                    'scan_dt_sec': round(scan_dt, 3) if scan_dt is not None else None,
                    'n_raw_dets': len(dets or ()),
                    'n_valid_obs': len(out),
                }
            return out, True, {
                'frame_valid': True,
                'reason': 'ok',
                'capture_stamp': capture,
                'frame_id': meta.get('id'),
                'suppressed_neg_labels': sorted(suppressed_neg),
                'frame_age_sec': round(age, 3),
                'scan_dt_sec': round(scan_dt, 3) if scan_dt is not None else None,
                'n_raw_dets': len(dets or ()),
                'n_valid_obs': len(out),
            }
        return [], False, {'frame_valid': False, 'reason': last_reason, 'capture_stamp': None}

    def _collect_live_semantic_observations(self, min_capture=None):
        """Backward-compatible wrapper returning only the observation list."""
        obs, _, _ = self._collect_live_semantic_bundle(min_capture=min_capture)
        return obs

    def _try_global_pose_seed(self):
        """SemCSM-AMCL: Global multi-resolution correlative scan matching + monocular
        semantic landmark disambiguation, still certified by AMCL + 3-frame ScanAlignment."""
        self._last_global_seed_ambiguous_top_frac = 0.0
        self._last_global_seed_ambiguous_num_den = (0, 1)
        mode = getattr(self, 'global_seed_mode', 'off')
        if mode not in ('geo', 'semantic', 'semantic_naive', 'semantic_pos_only', 'hsmcl'):
            return False
        use_sem = mode in ('semantic', 'semantic_naive', 'semantic_pos_only', 'hsmcl')
        try:
            from global_pose_seed import propose_global, extract_semantic_landmarks
        except ImportError as exc:
            rospy.logwarn('[全局定位10828] 依赖缺失: %s', str(exc))
            return False
        # Wait briefly for initial /map and fresh /scan before giving up (bounded loop, safe under mocked clocks)
        for _ in range(15):
            if self._cancelled() or (self._latest_grid is not None and self._scan_age() <= 0.6):
                break
            self._wait_cancel(0.1)
        if self._latest_grid is None or self._scan_age() > 0.6:
            return False
        with self._grid_lock:
            grid = self._latest_grid
        landmarks = []
        if use_sem:
            semap = self._read_semantic_map()
            if semap:
                if mode == 'semantic_naive':
                    landmarks = extract_semantic_landmarks(
                        semap, self.nav_origin, include_movable=True, use_idf=False)
                elif mode == 'hsmcl':
                    landmarks = extract_semantic_landmarks(
                        semap, self.nav_origin, include_movable=False, use_idf=False)
                else:
                    landmarks = extract_semantic_landmarks(semap, self.nav_origin)
        t_start = time.monotonic()
        proposal = None
        status = 'weak'
        detail = ''
        diag = {}
        peeks = 0
        peek_traces = []
        step_summaries = []
        max_ambiguous_top_frac = 0.0
        max_ambiguous_num_den = (0, 1)
        self._last_global_seed_ambiguity = None
        min_capture = None
        peek_policy = str(getattr(self, 'reloc_peek_policy', 'recommended')).lower()
        max_peeks = 0 if peek_policy == 'none' else max(0, int(getattr(self, 'reloc_max_peeks', 1)))
        peek_seed = int(getattr(self, 'reloc_peek_seed', 0))
        use_neg_cfg = bool(getattr(self, 'reloc_use_neg_vis', True)) and (mode in ('semantic', 'hsmcl'))
        use_bins = bool(getattr(self, 'reloc_use_bearing_bins', True))
        carried_pair = None
        for step_idx in range(max_peeks + 1):
            if self._cancelled():
                return False
            scan = scan_stamp = scan_meta = None
            live_obs = []
            frame_valid = False
            frame_meta = {'frame_valid': False, 'reason': 'geo_only'}
            reused_carried = False
            if carried_pair is not None:
                c_scan, c_stamp, c_smeta, c_obs, c_valid, c_meta = carried_pair
                carried_pair = None
                c_ros_age = (self._ros_seconds() - float(c_stamp)) if c_stamp is not None else float('inf')
                c_mono_age = ((c_smeta['age'] + (time.monotonic() - c_smeta['received']))
                              if isinstance(c_smeta, dict) and 'age' in c_smeta and 'received' in c_smeta else 0.0)
                c_min_ok = (min_capture is None) or (c_stamp is not None and float(c_stamp) >= float(min_capture))
                if (c_scan is not None and math.isfinite(c_ros_age) and 0.0 <= c_ros_age <= 0.6
                        and math.isfinite(c_mono_age) and c_mono_age <= 0.6
                        and self._scan_age() <= 0.6 and c_min_ok):
                    scan, scan_stamp, scan_meta = c_scan, c_stamp, c_smeta
                    live_obs, frame_valid, frame_meta = c_obs, c_valid, c_meta
                    reused_carried = True
            if not reused_carried:
                scan, scan_stamp, scan_age = self._wait_fresh_scan(
                    min_stamp=min_capture, max_age=0.6, timeout=1.5)
                scan_meta = getattr(self, '_last_fresh_scan_meta', None)
                if scan is None:
                    rospy.logwarn('[全局定位10828] step=%d 缺少新鲜/转后激光扫描(min_stamp=%s, scan_stamp=%s, age=%.3f)，中止匹配',
                                  step_idx, min_capture, scan_stamp, scan_age if math.isfinite(scan_age) else -1.0)
                    if step_idx == 0:
                        return False
                    break
                if use_sem:
                    live_obs, frame_valid, frame_meta = self._collect_live_semantic_bundle(
                        min_capture=min_capture, scan_stamp=scan_stamp)
                    if step_idx == 0 and landmarks and not frame_valid:
                        for _ in range(5):
                            if self._cancelled():
                                return False
                            self._wait_cancel(0.12)
                            scan2, scan_stamp2, _ = self._wait_fresh_scan(
                                min_stamp=min_capture, max_age=0.6, timeout=0.2)
                            if scan2 is not None:
                                scan, scan_stamp = scan2, scan_stamp2
                                scan_meta = getattr(self, '_last_fresh_scan_meta', None)
                            live_obs, frame_valid, frame_meta = self._collect_live_semantic_bundle(
                                min_capture=min_capture, scan_stamp=scan_stamp)
                            if frame_valid:
                                break

            def _scan_entry_ages(sc_stamp, sc_meta):
                if sc_stamp is not None:
                    r_age = self._ros_seconds() - float(sc_stamp)
                elif min_capture is None:
                    r_age = self._scan_age()
                else:
                    r_age = float('inf')
                m_age = ((sc_meta['age'] + (time.monotonic() - sc_meta['received']))
                         if isinstance(sc_meta, dict) and 'age' in sc_meta and 'received' in sc_meta else 0.0)
                ok = (math.isfinite(r_age) and 0.0 <= r_age <= 0.6
                      and math.isfinite(m_age) and m_age <= 0.6
                      and max(r_age, m_age) <= 0.6
                      and (min_capture is None or (sc_stamp is not None and float(sc_stamp) >= float(min_capture))))
                return ok, r_age, m_age

            # R1-M2 & R1-M7: Resolve TF extrinsics, then re-verify exact dual-clock scan
            # freshness IMMEDIATELY BEFORE propose_global (catches 0.590s + 25ms preemption!).
            laser = self._laser_pose_in_base(scan) if scan is not None else None
            entry_ok, entry_ros_age, entry_mono_age = _scan_entry_ages(scan_stamp, scan_meta)
            if not entry_ok or scan is None or laser is None:
                min_newer = float(scan_stamp) + 1e-6 if scan_stamp is not None else min_capture
                if min_capture is not None and (min_newer is None or float(min_capture) > min_newer):
                    min_newer = float(min_capture)
                scan_ref, stamp_ref, age_ref = self._wait_fresh_scan(
                    min_stamp=min_newer, max_age=0.6, timeout=0.05)
                meta_ref = getattr(self, '_last_fresh_scan_meta', None)
                if scan_ref is None:
                    rospy.logwarn('[全局定位10828] step=%d 匹配入口前激光过期或TF缺失(stamp=%s, ros_age=%.3f, mono_age=%.3f, scan_age=%.3f)，中止匹配',
                                  step_idx, scan_stamp,
                                  entry_ros_age if math.isfinite(entry_ros_age) else -1.0,
                                  entry_mono_age if math.isfinite(entry_mono_age) else -1.0,
                                  age_ref if math.isfinite(age_ref) else -1.0)
                    if step_idx == 0:
                        return False
                    break
                scan, scan_stamp, scan_meta = scan_ref, stamp_ref, meta_ref
                if use_sem:
                    live_obs, frame_valid, frame_meta = self._collect_live_semantic_bundle(
                        min_capture=min_capture, scan_stamp=scan_stamp)
                laser = self._laser_pose_in_base(scan) if scan is not None else None
                entry_ok, entry_ros_age, entry_mono_age = _scan_entry_ages(scan_stamp, scan_meta)
                if not entry_ok or scan is None or laser is None:
                    rospy.logwarn('[全局定位10828] step=%d 重采后匹配入口前激光仍超0.60s(ros_age=%.3f, mono_age=%.3f)，中止匹配',
                                  step_idx,
                                  entry_ros_age if math.isfinite(entry_ros_age) else -1.0,
                                  entry_mono_age if math.isfinite(entry_mono_age) else -1.0)
                    if step_idx == 0:
                        return False
                    break
            used_scan_seq = getattr(getattr(scan, 'header', None), 'seq', None)
            _pg_kw = {
                'semantic_landmarks': landmarks,
                'live_observations': live_obs,
                'mode': mode,
                'cancelled': self._cancelled,
                'diagnostics': diag,
                'visual_frame_valid': frame_valid,
                'use_neg_vis': use_neg_cfg,
                'peek_policy': peek_policy,
                'peek_seed': peek_seed + step_idx,
                'use_bearing_bins': use_bins,
                'suppressed_neg_labels': frame_meta.get('suppressed_neg_labels'),
            }
            if getattr(propose_global, '_accepts_scan_age_guard', False):
                _pg_kw['scan_max_age_sec'] = 0.60
                _pg_kw['scan_ros_now'] = self._ros_seconds
                _pg_kw['scan_mono_now'] = time.monotonic
                if isinstance(scan_meta, dict) and 'received' in scan_meta and 'age' in scan_meta:
                    _pg_kw['scan_received_mono'] = float(scan_meta['received']) - float(scan_meta['age'])
            try:
                proposal, status, detail = propose_global(grid, scan, laser, **_pg_kw)
            except (ValueError, TypeError, AttributeError, IndexError, KeyError) as exc:
                # v10.14.0 (M4 / R2-M2): NEVER erase earlier unresolved high-match ambiguity on step error!
                self._last_global_seed_ambiguous_top_frac = max_ambiguous_top_frac
                self._last_global_seed_ambiguous_num_den = max_ambiguous_num_den
                rospy.logwarn('[全局定位10828] 匹配异常(保留已记录最高歧义峰=%.4f): %s',
                              max_ambiguous_top_frac, str(exc))
                return False
            diag['frame_meta'] = frame_meta
            diag['used_scan_stamp'] = scan_stamp
            diag['used_scan_seq'] = used_scan_seq
            diag['used_frame_id'] = frame_meta.get('frame_id')
            diag['used_capture_stamp'] = frame_meta.get('capture_stamp')
            diag['entry_scan_ros_age_sec'] = round(entry_ros_age, 4) if math.isfinite(entry_ros_age) else None
            diag['entry_scan_mono_age_sec'] = round(entry_mono_age, 4) if math.isfinite(entry_mono_age) else None
            step_tf = None
            step_nd = None
            _tm = diag.get('top_matched')
            _tc = diag.get('top_checked')
            if type(_tm) is int and type(_tc) is int and _tc > 0 and _tm >= 0:
                step_nd = (_tm, _tc)
                step_tf = _tm / float(_tc)
            else:
                try:
                    _tf_val = float(diag.get('top_frac', 0.0))
                    if math.isfinite(_tf_val) and _tf_val >= 0.0:
                        step_tf = _tf_val
                        from fractions import Fraction as _Frac
                        _fr = _Frac(str(_tf_val)).limit_denominator(1000000)
                        step_nd = (_fr.numerator, _fr.denominator)
                except (TypeError, ValueError):
                    step_tf = None
            step_summaries.append({
                'step': step_idx, 'status': status, 'top_frac': step_tf,
                'top_matched': step_nd[0] if step_nd else None,
                'top_checked': step_nd[1] if step_nd else None,
                'top_geo': diag.get('top_geo'), 'single_mode_only': diag.get('single_mode_only'),
            })
            if status == 'ambiguous' and step_nd is not None:
                if step_nd[0] * max_ambiguous_num_den[1] > max_ambiguous_num_den[0] * step_nd[1]:
                    max_ambiguous_num_den = step_nd
                if step_tf is not None:
                    max_ambiguous_top_frac = max(max_ambiguous_top_frac, step_tf)
                # Persist IMMEDIATELY after each ambiguous step so any subsequent failure/cancel keeps it!
                self._last_global_seed_ambiguous_top_frac = max_ambiguous_top_frac
                self._last_global_seed_ambiguous_num_den = max_ambiguous_num_den
            if step_idx > 0 and peek_traces:
                peek_traces[-1]['matched_scan_stamp'] = scan_stamp
                peek_traces[-1]['matched_scan_seq'] = used_scan_seq
                peek_traces[-1]['matched_frame_id'] = frame_meta.get('frame_id')
                peek_traces[-1]['matched_capture_stamp'] = frame_meta.get('capture_stamp')
                peek_traces[-1]['reused_captured_pair'] = bool(reused_carried)
            rospy.loginfo('[全局定位10828] step=%d mode=%s status=%s obs=%d vf=%s(%s) lms=%d %s',
                          step_idx, mode, status, len(live_obs), frame_valid,
                          frame_meta.get('reason', ''), len(landmarks), detail)
            if proposal is not None or status != 'ambiguous' or not use_sem or not landmarks:
                break
            if step_idx >= max_peeks:
                break
            # Active semantic peek (v10.10.0, P0-A): signed angle, magnitude-only speed!
            peek_rad = float(diag.get('recommended_peek_rad', math.radians(120.0)))
            if not math.isfinite(peek_rad) or abs(peek_rad) < math.radians(30.0):
                peek_rad = math.radians(120.0)
            peeks += 1
            self._push_json({'type': 'nav', 'state': 'starting',
                             'message': '全局语义辅助定位主动消歧转向 %+.0f° (%d/%d)…' % (
                                 math.degrees(peek_rad), peeks, max_peeks)})
            turn_trace = {}
            ok_turn = self._spin_angle(peek_rad, abs(self.reloc_spin_rate), trace=turn_trace)
            turn_end_ros = turn_trace.get('turn_end_ros_sec')
            if turn_end_ros is None:
                turn_end_ros = self._ros_seconds()
            min_capture = float(turn_end_ros)
            if not ok_turn:
                peek_traces.append({
                    'peek_index': peeks, 'policy': peek_policy,
                    'recommended_rad': round(peek_rad, 4),
                    'recommended_deg': round(math.degrees(peek_rad), 2),
                    'turn_ok': False, 'turn_trace': turn_trace,
                    'post_turn_frame_valid': False, 'post_turn_frame_stamp': None,
                })
                rospy.logwarn('ACTIVE_PEEK_TRACE %s', json.dumps(peek_traces[-1], ensure_ascii=False))
                break
            self._wait_cancel(0.35)
            post_scan, post_scan_stamp, _ = self._wait_fresh_scan(
                min_stamp=min_capture, max_age=0.6, timeout=1.2)
            post_scan_meta = getattr(self, '_last_fresh_scan_meta', None)
            wait_end = time.monotonic() + 1.4
            post_obs = []
            post_valid = False
            post_meta = {}
            while time.monotonic() < wait_end and not self._cancelled():
                if post_scan is None:
                    post_scan, post_scan_stamp, _ = self._wait_fresh_scan(
                        min_stamp=min_capture, max_age=0.6, timeout=0.1)
                    post_scan_meta = getattr(self, '_last_fresh_scan_meta', None)
                post_obs, post_valid, post_meta = self._collect_live_semantic_bundle(
                    min_capture=min_capture, scan_stamp=post_scan_stamp)
                if post_valid and post_scan is not None:
                    break
                self._wait_cancel(0.1)
            if post_scan is not None:
                carried_pair = (post_scan, post_scan_stamp, post_scan_meta, post_obs, post_valid, post_meta)
            peek_traces.append({
                'peek_index': peeks, 'policy': peek_policy,
                'recommended_rad': round(peek_rad, 4),
                'recommended_deg': round(math.degrees(peek_rad), 2),
                'turn_ok': True, 'turn_trace': turn_trace,
                'post_turn_scan_valid': bool(post_scan is not None),
                'post_turn_scan_stamp': post_scan_stamp,
                'post_turn_scan_seq': getattr(getattr(post_scan, 'header', None), 'seq', None) if post_scan is not None else None,
                'post_turn_frame_valid': bool(post_valid),
                'post_turn_frame_id': post_meta.get('frame_id'),
                'post_turn_frame_stamp': post_meta.get('capture_stamp'),
                'post_turn_frame_reason': post_meta.get('reason'),
            })
            rospy.loginfo('ACTIVE_PEEK_TRACE %s', json.dumps(peek_traces[-1], ensure_ascii=False))
        diag['peek_traces'] = peek_traces
        diag['step_summaries'] = step_summaries
        if proposal is None or self._cancelled():
            # v10.14.0 (M4 / R2-M2): Preserve exact integer (num, den) of highest unresolved ambiguous peak.
            self._last_global_seed_ambiguous_top_frac = max_ambiguous_top_frac
            self._last_global_seed_ambiguous_num_den = max_ambiguous_num_den
            self._last_global_seed_ambiguity = {
                'unresolved': bool(max_ambiguous_num_den[0] > 0),
                'max_top_frac': max_ambiguous_top_frac,
                'max_top_matched': max_ambiguous_num_den[0],
                'max_top_checked': max_ambiguous_num_den[1],
                'final_status': status,
                'steps': step_summaries,
                'scoring_spec': {'max_beams': 120, 'endpoint_tol_m': 0.25},
            }
            rospy.loginfo('RELOC10828 %s', json.dumps({
                'mode': mode, 'status': status, 'confirmed': False, 'peeks': peeks,
                'max_ambiguous_top_frac': max_ambiguous_top_frac,
                'elapsed_sec': round(time.monotonic() - t_start, 3), 'diag': diag,
            }, ensure_ascii=False))
            return False
        # Seed AMCL with the SemCSM proposal and enforce unmodified 3-frame ScanAlignment check
        self._pose_received = None
        self.pose_cov = {'xx': 9., 'yy': 9., 'aa': 9.}
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = rospy.Time.now()
        msg.pose.pose.position.x = proposal['x']
        msg.pose.pose.position.y = proposal['y']
        msg.pose.pose.orientation.z = math.sin(proposal['yaw'] / 2.0)
        msg.pose.pose.orientation.w = math.cos(proposal['yaw'] / 2.0)
        msg.pose.covariance[0] = msg.pose.covariance[7] = 0.04
        msg.pose.covariance[35] = 0.03
        self.initialpose_pub.publish(msg)
        rospy.loginfo('[全局定位10828] 候选初始化AMCL (%.2f,%.2f,%.1f度)，等待三帧扫描验证',
                      proposal['x'], proposal['y'], math.degrees(proposal['yaw']))
        for _ in range(3):
            if self._cancelled():
                return False
            self._request_nomotion_update(times=2)
            self._wait_cancel(0.25)
            if not self._reloc_converged() or not self._pose_fresh():
                continue
            ok, align_detail = self._confirm_scan_alignment()
            if ok and self._reloc_converged() and self._pose_fresh():
                self.reloc_quality = 'good'
                self._last_global_seed_ambiguous_top_frac = 0.0
                self._last_global_seed_ambiguity = {
                    'unresolved': False, 'resolved_by': status, 'steps': step_summaries,
                }
                rospy.loginfo('[全局定位10828] 全局候选经AMCL及三帧验证通过: %s', align_detail)
                rospy.loginfo('RELOC10828 %s', json.dumps({
                    'mode': mode, 'status': status, 'confirmed': True, 'peeks': peeks,
                    'elapsed_sec': round(time.monotonic() - t_start, 3),
                    'proposal': proposal, 'align': align_detail, 'diag': diag,
                }, ensure_ascii=False))
                return True
        if max_ambiguous_top_frac > 0.0:
            self._last_global_seed_ambiguous_top_frac = max_ambiguous_top_frac
            self._last_global_seed_ambiguity = {
                'unresolved': True, 'max_top_frac': max_ambiguous_top_frac,
                'final_status': status + '_unconfirmed', 'steps': step_summaries,
            }
        rospy.logwarn('[全局定位10828] 全局候选未通过新帧验证，回退标准AMCL全局定位')
        rospy.loginfo('RELOC10828 %s', json.dumps({
            'mode': mode, 'status': status + '_unconfirmed', 'confirmed': False, 'peeks': peeks,
            'elapsed_sec': round(time.monotonic() - t_start, 3), 'proposal': proposal, 'diag': diag,
        }, ensure_ascii=False))
        return False

    def _relocalize_spin(self):
        """导航前重定位（每个导航会话只做一次，goto 与 patrol 共用）。
        返回 (ok: bool, msg: str)。
        v10.8.11 默认 global：未知当前位置由AMCL全图定位，不要求返回建图起点。
        origin仅为明确选择的旧模式。全局定位未收敛不能返回成功。
        连续导航复用有效定位；新会话完成有界旋转后停稳验证，不在旋转中使用不同步的扫描/位姿拒绝定位。
        """
        if not self.reloc_spin_enabled:
            return True, "reloc_disabled"
        # v10.5：cartographer 纯定位走 TF 校验路线，不发 amcl initialpose / 不调 global_localization
        if self.localization == 'cartographer':
            return self._relocalize_spin_carto()
        self._cancel_goals()
        self._load_nav_origin()   # v10.2：AMCL先验/一致性校验/语义逆变换统一用建图原点 O
        self._last_global_seed_ambiguous_top_frac = 0.0
        self._last_global_seed_ambiguous_num_den = (0, 1)
        self._last_global_seed_ambiguity = None
        mode = self.reloc_mode if self.reloc_mode in ('global', 'origin') else 'global'
        if mode == 'global':
            # v10.13.0 (P0-B): Local origin-neighborhood direct accept requires BOTH explicit
            # local_seed_enabled AND explicit trusted origin prior (origin_prior_trusted=True).
            # Global SemCSM proposal runs independently regardless of local_seed_enabled.
            if getattr(self, 'local_seed_enabled', False) and getattr(self, 'origin_prior_trusted', False):
                if self._try_local_pose_seed():
                    return True, '激光候选初始化及AMCL多帧定位确认通过'
                if self._cancelled():
                    return False, '定位已取消'
            if (getattr(self, 'global_seed_enabled', True)
                    and getattr(self, 'global_seed_mode', 'semantic') != 'off'):
                if self._try_global_pose_seed():
                    return True, '全局语义辅助匹配初始化及AMCL多帧定位确认通过'
                if self._cancelled():
                    return False, '定位已取消'
        if mode == 'origin':
            self._publish_initial_pose()
            time.sleep(1.0)
        else:
            if not self._request_global_localization():
                return False, "AMCL全局定位服务不可用，未假定车辆位于建图起点"
            # A pre-reset covariance must not certify the new localization.
            self._pose_received = None
            self.pose_cov = {'xx': 9., 'yy': 9., 'aa': 9.}
            self._request_nomotion_update(times=1)
        last_reason = 'AMCL位姿未收敛或数据未刷新'
        attempts = max(1, self.reloc_max_attempts)
        total_deg = math.degrees(self.reloc_spin_angle)
        reset_particles = False
        for attempt in range(1, attempts + 1):
            if self._cancelled():
                return False, self._blocked_reason or "导航已取消"
            if mode == 'global' and attempt > 1 and reset_particles:
                if not self._request_global_localization():
                    return False, '全局定位重试请求失败'
                self._pose_received = None
                self.pose_cov = {'xx': 9., 'yy': 9., 'aa': 9.}
                self._request_nomotion_update(times=1)
            elif mode == 'global' and attempt > 1:
                rospy.loginfo('[定位10825] 上圈未获确认，保留粒子继续积累观测')
            reset_particles = False
            rospy.loginfo("[导航-v10] 重定位第 %d/%d 圈：原地慢转 %.0f°（%.2f rad/s）…",
                          attempt, attempts, total_deg, self.reloc_spin_rate)
            self._push_json({"type": "nav", "state": "starting",
                             "message": "正在原地旋转定位(%d/%d)…" % (attempt, attempts)})
            # v10.6.10：这一圈顺带做视觉搜索（若有待找目标），
            # 首个检出记到 self._reloc_seen_bearing 供上层直接切视觉对接。
            _watch = getattr(self, '_reloc_watch_cats', None)
            self._localizing_global = mode == 'global'
            try:
                _found = self._spin_once(watch_cats=_watch)
            finally:
                self._localizing_global = False
            if _found is not None and getattr(self, '_reloc_seen_bearing', None) is None:
                self._reloc_seen_bearing = _found
                rospy.loginfo("[视觉-v10.6.10] 定位旋转圈内看到目标(bearing=%.0f°)，"
                              "本次环视与定位合并完成，不再额外转一圈",
                              math.degrees(_found))
            if self._cancelled():
                return False, self._blocked_reason or "导航已取消"
            if getattr(self, '_reloc_sensor_failure', None):
                return False, self._reloc_sensor_failure
            self._wait_cancel(self.reloc_settle)
            self._request_nomotion_update()
            self._wait_cancel(0.8)
            rp = self.robot_pose
            c = self.pose_cov
            rospy.loginfo("[导航-v10] 第 %d 圈后估计位姿(%.2f,%.2f,yaw=%.2f)协方差xx=%.3f yy=%.3f aa=%.3f",
                          attempt, rp.get('x', 0.0), rp.get('y', 0.0), rp.get('yaw', 0.0),
                          c.get('xx', 9.0), c.get('yy', 9.0), c.get('aa', 9.0))
            if mode == 'origin':
                ok, detail = self._check_localization_consistency()
                if ok:
                    self.reloc_quality = "good"
                    rospy.loginfo("[导航-v10] 起点先验一致性校验通过：%s", detail)
                    return True, detail
                rospy.logwarn("[导航-v10] 第%d圈后一致性校验未通过：%s，继续旋转…", attempt, detail)
            else:
                if self._reloc_converged() and self._pose_fresh():
                    self._last_confirm_frames = None
                    aligned, detail = self._confirm_scan_alignment()
                    # v10.14.0 (M4 / R2-M2): Exact unrounded integer cross-multiplication
                    # 3-frame verification against unresolved global ambiguous peak (p_num / p_den).
                    # Never compare against display-rounded float top_frac!
                    amb_peak = float(getattr(self, '_last_global_seed_ambiguous_top_frac', 0.0) or 0.0)
                    amb_nd = getattr(self, '_last_global_seed_ambiguous_num_den', None)
                    if (isinstance(amb_nd, (tuple, list)) and len(amb_nd) == 2
                            and type(amb_nd[0]) is int and type(amb_nd[1]) is int
                            and amb_nd[1] > 0 and amb_nd[0] > 0):
                        p_num, p_den = amb_nd[0], amb_nd[1]
                        # If a test directly mutated _last_global_seed_ambiguous_top_frac higher, respect exact Decimal/Fraction
                        if abs(amb_peak - (p_num / float(p_den))) > 1e-4 and amb_peak > 0.0:
                            from fractions import Fraction as _Frac
                            _fr = _Frac(str(amb_peak)).limit_denominator(1000000)
                            p_num, p_den = _fr.numerator, _fr.denominator
                    elif amb_peak > 0.0:
                        from fractions import Fraction as _Frac
                        _fr = _Frac(str(amb_peak)).limit_denominator(1000000)
                        p_num, p_den = _fr.numerator, _fr.denominator
                    else:
                        p_num, p_den = 0, 1
                    amb_exact = p_num / float(p_den) if p_den > 0 else 0.0
                    if aligned and p_den > 0 and 100 * p_num >= 85 * p_den:
                        min_req = amb_exact - 0.07
                        frames = getattr(self, '_last_confirm_frames', None)
                        if isinstance(frames, list):
                            if len(frames) < 3 or any(
                                    not isinstance(f, dict)
                                    or not f.get('valid_metrics')
                                    or type(f.get('matched')) is not int
                                    or type(f.get('checked')) is not int
                                    or f['checked'] <= 0
                                    for f in frames):
                                aligned = False
                                detail = ('endpoint match structured metrics missing below global ambiguous peak %.2f%% (%s)'
                                          % (amb_exact * 100.0, detail))
                                rospy.logwarn('[定位10836] AMCL三帧结构化指标缺失，拒绝伪收敛：%s', detail)
                            else:
                                # Exact integer cross-multiplication: m/c < p_num/p_den - 7/100
                                # <=> 100 * m * p_den < (100 * p_num - 7 * p_den) * c
                                failed_frames = [
                                    (f['matched'] / float(f['checked']), f['matched'], f['checked'])
                                    for f in frames
                                    if 100 * f['matched'] * p_den < (100 * p_num - 7 * p_den) * f['checked']
                                ]
                                if failed_frames:
                                    worst_ratio, wm, wc = min(failed_frames, key=lambda item: item[0])
                                    aligned = False
                                    detail = ('endpoint match %.2f%% (%d/%d) below global ambiguous peak %d/%d (%.4f%%) - 7.00%% = %.4f%% (%s)'
                                              % (worst_ratio * 100.0, wm, wc, p_num, p_den,
                                                 amb_exact * 100.0, min_req * 100.0, detail))
                                    rospy.logwarn('[定位10836] AMCL候选精确三帧匹配率低于全局几何峰值保护门槛，拒绝伪收敛：%s', detail)
                        else:
                            m_cnt = re.search(r'\((\d+)\s*/\s*(\d+)', str(detail))
                            if not m_cnt or int(m_cnt.group(2)) <= 0:
                                aligned = False
                                detail = ('endpoint match exact counts missing below global ambiguous peak %.2f%% (%s)'
                                          % (amb_exact * 100.0, detail))
                                rospy.logwarn('[定位10836] AMCL详情缺精确分子分母，拒绝伪收敛：%s', detail)
                            else:
                                mc, cc = int(m_cnt.group(1)), int(m_cnt.group(2))
                                if 100 * mc * p_den < (100 * p_num - 7 * p_den) * cc:
                                    ratio = mc / float(cc)
                                    aligned = False
                                    detail = ('endpoint match %.2f%% (%d/%d) below global ambiguous peak %d/%d (%.4f%%) - 7.00%% = %.4f%% (%s)'
                                              % (ratio * 100.0, mc, cc, p_num, p_den,
                                                 amb_exact * 100.0, min_req * 100.0, detail))
                                    rospy.logwarn('[定位10836] AMCL候选精确匹配率低于全局几何峰值，拒绝伪收敛：%s', detail)
                    last_reason = detail
                    if aligned and self._reloc_converged() and self._pose_fresh():
                        self.reloc_quality = "good"
                        rospy.loginfo("[导航10813] 全局定位收敛且停稳多帧匹配通过：%s", detail)
                        return True, "全局定位收敛：" + detail
                    reset_particles = not aligned and detail.startswith((
                        'endpoint match ', 'estimated robot centre ', 'estimated robot footprint '))
                    rospy.logwarn('[定位10825] 第%d圈位姿未获确认：%s；粒子处理=%s',
                                  attempt, detail, '重置' if reset_particles else '保留')
                else:
                    last_reason = 'AMCL位姿未收敛或数据未刷新'
                    rospy.logwarn('[定位10825] 第%d圈后%s', attempt, last_reason)
        if mode == 'origin':
            self.reloc_quality = "poor"
            msg = "定位失败：请确认小车已放回建图起点(充电点)后重试"
            rospy.logerr("[导航-v10] %s", msg)
            return False, msg
        self.reloc_quality = "poor"
        return False, "全局定位未确认（已尝试%d次）：%s" % (attempts, last_reason)

    # ------------------------------------------------------------------
    # v10.5 Cartographer 纯定位：TF 缓存 / map->base_link 组合 / 原地慢转+TF校验
    # ------------------------------------------------------------------
    @staticmethod
    def _quat_to_yaw(q):
        x, y, z, w = q
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        return math.atan2(siny_cosp, cosy_cosp)

    def _tf_cb(self, msg, static=False):
        """/tf 回调：缓存最新 map->odom 与 odom->base_link；cartographer 模式据此更新 robot_pose。

        v10.7.0：同时记录采集时间与接收单调时间。旧实现只存数值，
        TF 发布者停更后仍会返回旧位姿并被当成新鲜定位。
        """
        try:
            received = time.monotonic()
            for tr in msg.transforms:
                try:
                    stamp = float(tr.header.stamp.to_sec())
                except (AttributeError, TypeError, ValueError):
                    stamp = 0.0
                self._tf_cache[tr.child_frame_id.lstrip('/')] = {
                    'parent': tr.header.frame_id.lstrip('/'),
                    't': (tr.transform.translation.x,
                          tr.transform.translation.y,
                          tr.transform.translation.z),
                    'q': (tr.transform.rotation.x,
                          tr.transform.rotation.y,
                          tr.transform.rotation.z,
                          tr.transform.rotation.w),
                    'stamp': stamp,
                    'received': received,
                    'static': static,
                }
        except Exception:
            pass
        if self.localization == 'cartographer':
            pose = self._compose_map_base()
            if pose is not None:
                self.robot_pose = {"x": round(pose[0], 2),
                                   "y": round(pose[1], 2),
                                   "yaw": round(pose[2], 3)}

    def _compose_map_base(self, max_age=1.0):
        """组合 map->odom(cartographer) 与 odom->base_link(ekf)，返回 map 系下 base_link(x,y,yaw) 或 None。

        v10.7.0：任一边超过 max_age（默认 1.0s）即视为定位失效，返回 None；
        不接受"图连通但已停更"的旧变换。
        """
        mo = self._tf_cache.get('odom')        # parent=map
        bo = self._tf_cache.get('base_link')   # parent=odom
        if not mo or not bo:
            return None
        if mo.get('parent') != 'map' or bo.get('parent') != 'odom':
            return None
        now = time.monotonic()
        for edge in (mo, bo):
            received = edge.get('received')
            if received is None or not 0.0 <= now - received <= max_age:
                return None
            stamp = edge.get('stamp', 0.)
            if (not math.isfinite(stamp) or stamp <= 0. or
                    not -1.25 <= self._ros_seconds()-stamp <= max_age):
                return None
        yaw = self._quat_to_yaw(mo['q'])
        tx, ty = mo['t'][0], mo['t'][1]
        bx, by = bo['t'][0], bo['t'][1]
        x = tx + math.cos(yaw) * bx - math.sin(yaw) * by
        y = ty + math.sin(yaw) * bx + math.cos(yaw) * by
        yaw_base = yaw + self._quat_to_yaw(bo['q'])
        if not all(math.isfinite(v) for v in (x, y, yaw_base)):
            return None
        return (x, y, yaw_base)

    def _relocalize_spin_carto(self):
        """v10.5 Cartographer 纯定位重定位：不发 /initialpose、不调 /global_localization。
        等 map->base_link TF 出现后原地慢转，全程用 TF 校验位姿始终贴近起点(0,0,0)：
        位置漂移 >0.5m 或单步跳变 >0.3m 即诚实 failed，绝不发导航目标。
        定位质量按"TF 稳定"处理；后续"假到达"仍以视觉+激光双确认为准。"""
        self._cancel_goals()
        self._load_nav_origin()
        # 1) 等待 map->base_link TF（cartographer_node 加载 pbstream + ekf 都起来）
        t0 = time.time()
        origin = None
        while not rospy.is_shutdown() and time.time() - t0 < 20.0:
            pose = self._compose_map_base()
            if pose is not None:
                origin = pose
                break
            time.sleep(0.2)
        if origin is None:
            msg = ("Cartographer 纯定位：等待 map->base_link TF 超时"
                   "（请确认 cartographer_node 加载 pbstream 与 robot_pose_ekf 正常）")
            rospy.logerr("[导航-v10.5] %s", msg)
            return False, msg
        rospy.loginfo("[导航-v10.5] Cartographer 纯定位：初始 TF 位姿(%.2f,%.2f,yaw=%.2f)，原地慢转校验…",
                      origin[0], origin[1], origin[2])
        # 2) 原地慢转（复用 _spin_once 的速度/角度），边转边用 TF 校验
        self._push_json({"type": "nav", "state": "starting",
                         "message": "Cartographer 纯定位原地旋转校验…"})
        twist = Twist()
        twist.angular.z = self.reloc_spin_rate
        duration = self.reloc_spin_angle / max(self.reloc_spin_rate, 1e-3)
        prev = origin
        failed = None
        t_spin = time.monotonic()
        try:
            while (not rospy.is_shutdown() and time.monotonic() - t_spin < duration
                   and not self._cancelled()):
                with self._task_lock:
                    if self._cancelled() or self._permit_stopped:
                        failed = "Cartographer 纯定位：旋转被取消"
                        break
                    self.cmd_vel_pub.publish(twist)
                self._wait_cancel(0.05)
                pose = self._compose_map_base()
                if pose is None:
                    failed = "Cartographer 纯定位：旋转中 map->base_link TF 丢失或过期"
                    break
                drift = math.hypot(pose[0] - origin[0], pose[1] - origin[1])
                if drift > self.carto_drift_tol:
                    failed = ("Cartographer 纯定位：位置漂移 %.2fm>%.2fm（定位发散/车不在起点）"
                              % (drift, self.carto_drift_tol))
                    break
                jump = math.hypot(pose[0] - prev[0], pose[1] - prev[1])
                if jump > self.carto_jump_tol:
                    failed = ("Cartographer 纯定位：单步跳变 %.2fm>%.2fm（定位跳变）"
                              % (jump, self.carto_jump_tol))
                    break
                prev = pose
        finally:
            self.cmd_vel_pub.publish(Twist())
        if failed:
            self.reloc_quality = "poor"
            rospy.logerr("[导航-v10.5] %s", failed)
            return False, failed
        time.sleep(self.reloc_settle)
        # 3) 收尾再校验一次
        pose = self._compose_map_base()
        if pose is None:
            msg = "Cartographer 纯定位：收尾时 map->base_link TF 丢失"
            rospy.logerr("[导航-v10.5] %s", msg)
            return False, msg
        drift = math.hypot(pose[0] - origin[0], pose[1] - origin[1])
        if drift > self.carto_drift_tol:
            self.reloc_quality = "poor"
            msg = "Cartographer 纯定位：收尾位置漂移 %.2fm>%.2fm" % (drift, self.carto_drift_tol)
            rospy.logerr("[导航-v10.5] %s", msg)
            return False, msg
        self.robot_pose = {"x": round(pose[0], 2), "y": round(pose[1], 2), "yaw": round(pose[2], 3)}
        # cartographer 模式无 amcl_pose：协方差按"TF 稳定"置 0，定位质量 good
        self.pose_cov = {"xx": 0.0, "yy": 0.0, "aa": 0.0}
        self.reloc_quality = "good"
        rospy.loginfo("[导航-v10.5] Cartographer 纯定位 TF 稳定通过：起点(%.2f,%.2f)，漂移%.2fm",
                      origin[0], origin[1], drift)
        return True, "Cartographer 纯定位稳定(TF贴合起点)"

    # ================================================================
    # v10.0 视觉+激光双确认到达 / AprilTag 预留
    # ================================================================
    def _record_fault_floor_locked(self, session, generation, frame):
        """Record both per-(session,gen) frame floor AND cross-generation session watermark (v10.14.0 M2)."""
        if (isinstance(session, str) and session
                and type(generation) is int and type(frame) is int
                and generation >= 0 and frame >= 0):
            floors = getattr(self, '_fault_frame_floor', None)
            if floors is None:
                floors = {}
                self._fault_frame_floor = floors
            key = (session, generation)
            floors[key] = max(floors.get(key, -1), frame)
            watermarks = getattr(self, '_fault_gen_watermark', None)
            if watermarks is None:
                watermarks = {}
                self._fault_gen_watermark = watermarks
            prev_wm = watermarks.get(session)
            cur_wm = (generation, frame)
            if prev_wm is None or cur_wm > prev_wm:
                watermarks[session] = cur_wm

    def _is_below_fault_watermark_locked(self, session, generation, frame):
        floor_id = getattr(self, '_fault_frame_floor', {}).get((session, generation))
        if floor_id is not None and frame <= floor_id:
            return True
        wm = getattr(self, '_fault_gen_watermark', {}).get(session)
        if wm is not None:
            fg, ff = wm
            if generation < fg or (generation == fg and frame <= ff):
                return True
        return False

    def _clear_vision_fault_barrier_locked(self, reason, session=None, generation=None, frame=None):
        """Clear stale visual votes/binding and advance monotonic fault generation (v10.14.0 M1/M2)."""
        self._vision_fault_gen = getattr(self, '_vision_fault_gen', 0) + 1
        self._record_fault_floor_locked(session, generation, frame)
        self._yolo_history = []
        self._yolo_meta.clear()
        self._target_binding = None
        self._data_reason = str(reason)
        self._vision_fault_source = {
            'reason': str(reason),
            'fault_gen': self._vision_fault_gen,
            'session': session if isinstance(session, str) else None,
            'generation': generation if type(generation) is int else None,
            'frame_id': frame if type(frame) is int else None,
            'received': time.monotonic(),
        }

    def _yolo_detections_cb(self, msg):
        """订阅 detection_server 发布的 /yolo_detections (std_msgs/String JSON)。
        v10.14.0 (M1/M2): 单调故障代次 + 跨模型代次会话水位线；捕获 OverflowError；
        生产契约强制 frame_width 与 frame_height 同时存在且有限。
        """
        try:
            data = json.loads(msg.data)
        except Exception:
            with self._yolo_lock:
                self._clear_vision_fault_barrier_locked('检测JSON解析失败')
            return
        if not isinstance(data, dict):
            with self._yolo_lock:
                self._clear_vision_fault_barrier_locked('检测格式错误')
            return
        session, generation, frame = (data.get(k) for k in ('publisher_session', 'model_generation', 'frame_id'))
        has_order = (isinstance(session, str) and bool(session)
                     and type(generation) is int and type(frame) is int
                     and generation >= 0 and frame >= 0)
        cap_raw = None
        cap_overflow = False
        if ('capture_stamp' in data
                and not isinstance(data.get('capture_stamp'), bool)
                and isinstance(data.get('capture_stamp'), (int, float))):
            try:
                _cv = float(data['capture_stamp'])
                if math.isfinite(_cv) and _cv > 0.0:
                    cap_raw = _cv
            except (TypeError, ValueError, OverflowError):
                cap_overflow = True
        now = time.monotonic()

        with self._yolo_lock:
            if has_order:
                if session in self._retired_sessions:
                    return
                if self._is_below_fault_watermark_locked(session, generation, frame):
                    return
                prev_ord = self._detection_order
                if prev_ord is not None:
                    old_gen, old_frame, old_capture = prev_ord
                    if session == self._detection_session:
                        if generation < old_gen or (generation == old_gen and frame <= old_frame):
                            return
                        if cap_overflow:
                            self._clear_vision_fault_barrier_locked(
                                '检测采集时间戳溢出',
                                session=session, generation=generation, frame=frame)
                            return
                        if cap_raw is not None and cap_raw <= old_capture:
                            self._clear_vision_fault_barrier_locked(
                                '帧序号或模型代次与采集戳冲突',
                                session=session, generation=generation, frame=frame)
                            return
                    elif cap_raw is not None and cap_raw <= old_capture:
                        return
            if cap_overflow:
                self._clear_vision_fault_barrier_locked(
                    '检测采集时间戳溢出',
                    session=session, generation=generation, frame=frame)
                return

        try:
            metadata = all(k in data for k in ('publisher_session', 'model_generation', 'frame_id', 'capture_stamp', 'capture_age_sec'))
            if not metadata and self.require_detection_metadata:
                raise ValueError('缺检测采集元数据，新旧检测节点不可混用')
            if metadata:
                if (isinstance(data['capture_stamp'], bool)
                        or isinstance(data['capture_age_sec'], bool)
                        or not isinstance(data['capture_stamp'], (int, float))
                        or not isinstance(data['capture_age_sec'], (int, float))):
                    raise ValueError('无效或过期检测元数据')
                capture, age = float(data['capture_stamp']), float(data['capture_age_sec'])
                ros_age = self._ros_seconds() - capture
                if (not has_order
                        or not all(math.isfinite(v) for v in (capture, age, ros_age))
                        or capture <= 0 or age < 0 or ros_age < 0 or max(age, ros_age) > 1.5):
                    raise ValueError('无效或过期检测元数据')
                age = max(age, ros_age, 0.0)
            else:
                capture, age = None, 0.0

            raw_dets = data.get('detections')
            dets_is_list = isinstance(raw_dets, list)
            if 'frame_width' in data:
                raw_fw = data.get('frame_width')
                if isinstance(raw_fw, bool) or not isinstance(raw_fw, (int, float)):
                    fw, fw_ok = 0.0, False
                else:
                    fw = float(raw_fw)
                    fw_ok = math.isfinite(fw) and fw > 1.0
            else:
                if bool(getattr(self, 'require_detection_metadata', True)):
                    fw, fw_ok = 0.0, False
                else:
                    fw, fw_ok = 640.0, True
            if 'frame_height' in data:
                raw_fh = data.get('frame_height')
                if isinstance(raw_fh, bool) or not isinstance(raw_fh, (int, float)):
                    fh, fh_ok = None, False
                else:
                    fh = float(raw_fh)
                    fh_ok = math.isfinite(fh) and fh > 1.0
            else:
                fh = None
                fh_ok = not bool(getattr(self, 'require_detection_metadata', True))

            with self._yolo_lock:
                if metadata:
                    if session in self._retired_sessions:
                        return
                    if self._is_below_fault_watermark_locked(session, generation, frame):
                        return
                    previous = self._detection_order
                    if previous is not None:
                        old_gen, old_frame, old_capture = previous
                        if session == self._detection_session:
                            if generation < old_gen or (generation == old_gen and frame <= old_frame):
                                return
                            if capture <= old_capture:
                                self._clear_vision_fault_barrier_locked(
                                    '帧序号或模型代次与采集戳冲突',
                                    session=session, generation=generation, frame=frame)
                                return
                        elif capture <= old_capture:
                            return
                    if self._detection_session is not None and session != self._detection_session:
                        self._retired_sessions.add(self._detection_session)
                    if previous is not None and (session != self._detection_session or generation != old_gen):
                        self._yolo_history = []
                        self._yolo_meta.clear()
                        self._target_binding = None
                    self._detection_session = session
                    self._detection_order = (generation, frame, capture)
                    oid = (session, generation, frame)
                else:
                    self._legacy_frame_seq += 1
                    oid = ('legacy', self._legacy_frame_seq)
                stamp = time.time()
                if self._yolo_history and stamp <= self._yolo_history[-1][0]:
                    stamp = self._yolo_history[-1][0] + max(1e-6, abs(stamp) * 2.**-51)

                malformed_dets = (not dets_is_list) or (not fw_ok) or (not fh_ok)
                dets_store = []
                if dets_is_list and fw_ok and fh_ok:
                    for det_item in raw_dets:
                        if not self._valid_det_item(det_item, fw, fh):
                            malformed_dets = True
                            dets_store = []
                            break
                        norm_item = dict(det_item)
                        norm_item['confidence'] = float(det_item['confidence'])
                        norm_item['bbox'] = [float(v) for v in det_item['bbox']]
                        dets_store.append(norm_item)
                meta_entry = {
                    'id': oid, 'capture': capture, 'age': age, 'received': now,
                    'frame_height': fh if (fh_ok and fh is not None) else None,
                    'metadata_present': bool(metadata),
                    'degraded': bool(data.get('degraded', False)),
                    'frame_invalid': bool(data.get('frame_invalid', False)) or malformed_dets,
                    'malformed_detections': bool(malformed_dets),
                }
                if 'coco_loaded' in data:
                    meta_entry['coco_loaded'] = data.get('coco_loaded')
                if 'coco_inference_ok' in data:
                    meta_entry['coco_inference_ok'] = data.get('coco_inference_ok')
                inv_reason = self._frame_invalid_reason(meta_entry)
                if inv_reason is not None:
                    self._vision_fault_gen = getattr(self, '_vision_fault_gen', 0) + 1
                    self._target_binding = None
                    self._record_fault_floor_locked(session, generation, frame)
                self._yolo_history.append((stamp, dets_store, fw if fw_ok else 0.0))
                self._yolo_meta[stamp] = meta_entry
                while len(self._yolo_history) > self._yolo_history_max:
                    self._yolo_meta.pop(self._yolo_history.pop(0)[0], None)
                if malformed_dets:
                    self._data_reason = ('检测格式错误' if not dets_is_list
                                         else ('无效画面尺寸' if (not fw_ok or not fh_ok) else '检测项畸形'))
                elif inv_reason is not None:
                    self._data_reason = '检测帧降质或无效(%s)' % inv_reason
                else:
                    self._data_reason = ''
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            with self._yolo_lock:
                self._clear_vision_fault_barrier_locked(exc, session=session, generation=generation, frame=frame)

    @staticmethod
    def _ros_seconds():
        return float(rospy.Time.now().to_sec())

    def _frame_age(self, stamp):
        meta = self._yolo_meta.get(stamp)
        if meta is None:
            return max(0.0, time.time() - stamp) if not self.require_detection_metadata else float('inf')
        age = meta['age'] + time.monotonic() - meta['received']
        if meta['capture'] is not None:
            ros_age = self._ros_seconds() - meta['capture']
            if not math.isfinite(ros_age) or ros_age < 0:
                return float('inf')
            age = max(age, ros_age)
        return age if age >= 0 else float('inf')

    def _scan_age(self):
        meta = self._scan_meta
        if meta is None:
            return float('inf')
        ros_age = self._ros_seconds() - meta['stamp']
        if not math.isfinite(ros_age) or ros_age < 0:
            return float('inf')
        return max(meta['age'] + time.monotonic() - meta['received'], ros_age)

    def _valid_detections(self, dets, cats, fw, min_conf=None, fh=None):
        threshold = self.target_confidence if min_conf is None else float(min_conf)
        valid = []
        competing = []
        # Collect valid competing indoor furniture boxes in the same frame for
        # cross-class overlapping identity conflict protection (v10.13.0 R1-M1).
        for det in dets:
            if not isinstance(det, dict):
                continue
            raw_lbl = det.get('label', det.get('class_name', ''))
            if not isinstance(raw_lbl, str) or not raw_lbl.strip():
                continue
            raw_c = det.get('confidence', None)
            if isinstance(raw_c, bool) or not isinstance(raw_c, (int, float)):
                continue
            conf = float(raw_c)
            bb = det.get('bbox')
            if (not math.isfinite(conf) or conf < 0.0 or conf > 1.0
                    or not isinstance(bb, (list, tuple)) or len(bb) != 4
                    or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in bb)):
                continue
            x1, y1, x2, y2 = [float(v) for v in bb]
            if (not all(math.isfinite(v) for v in (x1, y1, x2, y2))
                    or not 0 <= x1 < x2 <= fw or not 0 <= y1 < y2):
                continue
            if fh is not None and math.isfinite(float(fh)) and float(fh) > 1.0 and y2 > float(fh) + 1e-6:
                continue
            lbl_l = raw_lbl.lower().strip()
            if not self._match_target(det, cats):
                if lbl_l in _COMPETING_FURNITURE_LABELS:
                    competing.append((lbl_l, conf, (x1, y1, x2, y2)))
                continue
            if conf < threshold:
                continue
            norm_det = dict(det)
            norm_det['confidence'] = conf
            norm_det['bbox'] = [x1, y1, x2, y2]
            valid.append((conf, (x1, y1, x2, y2), norm_det))
        if not competing:
            return [item[2] for item in valid]
        out = []
        for conf, b1, norm_det in valid:
            suppressed = False
            for _olbl, oconf, b2 in competing:
                if oconf <= conf:
                    continue
                ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
                ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter <= 0.0:
                    continue
                a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
                a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
                union = a1 + a2 - inter
                if union > 0.0 and (inter / union) >= 0.65:
                    suppressed = True
                    break
            if not suppressed:
                out.append(norm_det)
        return out

    @staticmethod
    def _bbox_continuity(a, b, fw):
        ax1, ay1, ax2, ay2 = map(float, a['bbox'])
        bx1, by1, bx2, by2 = map(float, b['bbox'])
        intersection = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
        union = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - intersection
        iou = intersection / union if union else 0.0
        center_delta = math.hypot((ax1+ax2-bx1-bx2)/2, (ay1+ay2-by1-by2)/2) / fw
        same = (a.get('label', a.get('class_name')) == b.get('label', b.get('class_name'))
                and a.get('track_id') == b.get('track_id'))
        return same and (iou >= 0.2 or center_delta <= 0.12), iou - center_delta

    def _select_target(self, dets, cats, fw, hfov, observation_id):
        previous = self._target_binding
        if (previous is not None and len(observation_id) == 3 and
                previous['observation_id'][:2] != observation_id[:2]):
            previous = None
        valid = self._valid_detections(dets, cats, fw)
        now = time.monotonic()
        hysteresis = False
        if valid:
            matches = ([(self._bbox_continuity(previous['det'], d, fw)[1], d)
                        for d in valid if self._bbox_continuity(previous['det'], d, fw)[0]]
                       if previous is not None else [])
            if matches:
                chosen = max(matches, key=lambda item: item[0])[1]
            else:
                chosen = min(valid, key=lambda d: abs((d['bbox'][0] + d['bbox'][2])/2/fw - 0.5))
                self._target_serial += 1
        elif (getattr(self, 'track_hysteresis_enabled', True)
              and previous is not None and now - previous.get('t', now) <= 2.0):
            # Maintain an already-locked track across mid-range confidence dips down to
            # the aggressive runtime threshold (conf_coco=0.40) when spatially continuous;
            # initial acquisition and arrival confirmation still require target_confidence.
            track_conf = min(self.target_confidence, float(runtime_tuning_payload(True)['conf_coco']))
            relaxed = self._valid_detections(dets, cats, fw, min_conf=track_conf)
            matches = [(self._bbox_continuity(previous['det'], d, fw)[1], d)
                       for d in relaxed if self._bbox_continuity(previous['det'], d, fw)[0]]
            if not matches:
                return False, None, None
            chosen = max(matches, key=lambda item: item[0])[1]
            hysteresis = True
        else:
            return False, None, None
        self._target_binding = {'det': chosen, 'id': self._target_serial,
                                'observation_id': observation_id, 't': now, 'hysteresis': hysteresis}
        seen, bearing, _ = target_bearing_from_detections([chosen], cats, fw, hfov)
        return seen, self._camera_to_base_bearing(bearing), chosen

    def _camera_to_base_bearing(self, optical):
        if optical is None:
            return None
        mirrored, camera_yaw, laser_yaw = self._camera_alignment
        angle = optical_to_laser_bearing(optical, mirrored, camera_yaw) + laser_yaw
        return math.atan2(math.sin(angle), math.cos(angle))

    def _prepare_visual_alignment(self, task, target=None):
        # Mapping launch may have loaded these parameters after bridge startup.
        try:
            self._camera_alignment = read_camera_alignment(rospy.get_param, '/semantic_mapper/')
            return True
        except (NameError, ValueError, TypeError, OverflowError) as exc:
            self._publish_zero_vel()
            message = {'type': task, 'state': 'failed' if task == 'nav' else 'error',
                       'message': '视觉安装参数不可用：%s' % exc}
            if target is not None:
                message['target'] = target
            self._push_json(message)
            return False

    def _scan_cb(self, msg):
        """订阅 /scan：缓存整帧(v10.2 供按目标方位取中位数)，并预计算正前方 ±15° 最小距离(回退用)。"""
        try:
            stamp = float(msg.header.stamp.to_sec())
            age = self._ros_seconds() - stamp
            if (not math.isfinite(stamp) or stamp <= 0 or not 0. <= age <= 0.6
                    or not math.isfinite(msg.angle_min) or not math.isfinite(msg.angle_increment)
                    or msg.angle_increment <= 0):
                return
        except (AttributeError, ValueError, TypeError):
            return
        front_tol = math.radians(15.0)
        best = None
        n = len(msg.ranges)
        for i in range(n):
            r = msg.ranges[i]
            if not isinstance(r, (float, int)) or not math.isfinite(r) or r <= 0.05 or r >= 10.0:
                continue
            a = msg.angle_min + i * msg.angle_increment
            da = ((a - 0.0) + math.pi) % (2.0 * math.pi) - math.pi
            if abs(da) <= front_tol:
                if best is None or r < best:
                    best = float(r)
        self._scan_lock.acquire()
        try:
            if self._scan_meta is not None and stamp <= self._scan_meta['stamp']:
                return
            received = time.monotonic()
            meta = {'stamp': stamp, 'received': received, 'age': max(0.0, age),
                    'id': (stamp, getattr(msg.header, 'seq', 0))}
            self._latest_front_dist = best
            self._latest_scan = msg
            self._scan_meta = meta
            self._scan_ring.append((msg, meta))
            self._scan_ring = [(s, m) for s, m in self._scan_ring if received - m['received'] <= 1.5]
        finally:
            self._scan_lock.release()

    def _scan_front_distance(self):
        self._scan_lock.acquire()
        try:
            return self._latest_front_dist if self._scan_age() <= 0.6 else None
        finally:
            self._scan_lock.release()

    # ---------------- v10.8.9：激光 vs 地图 一致性校验 ----------------
    def _grid_cb(self, msg):
        try:
            info = msg.info
            if (msg.header.frame_id.lstrip('/') != 'map'
                    or info.width <= 0 or info.height <= 0
                    or len(msg.data) != info.width * info.height
                    or not all(math.isfinite(v) for v in (info.resolution,
                        info.origin.position.x, info.origin.position.y))
                    or info.resolution <= 0
                    or any(v < -1 or v > 100 for v in msg.data)):
                raise ValueError('地图元数据或 OccupancyGrid 值域错误')
            q = info.origin.orientation
            if (not all(math.isfinite(v) for v in (q.x, q.y, q.z, q.w))
                    or abs(q.x) + abs(q.y) + abs(q.z) > 1e-6 or abs(abs(q.w)-1) > 1e-6):
                raise ValueError('当前导航只支持轴对齐地图，地图原点含旋转')
            self._grid_lock.acquire()
            try:
                self._latest_grid = (int(info.width), int(info.height),
                                     float(info.resolution),
                                     float(info.origin.position.x),
                                     float(info.origin.position.y),
                                     msg.data)
            finally:
                self._grid_lock.release()
        except Exception as exc:
            with self._grid_lock:
                self._latest_grid = None
            rospy.logwarn_throttle(3.0, '[地图1080] 拒绝地图: %s', exc)

    @staticmethod
    def _grid_scale(data):
        """判定 /map 的占据值量程：OccupancyGrid 规范是 0~100(未知=-1)，
        但个别 PGM/map_saver 路径会给 0~255。返回 100 或 255。"""
        hi = 0
        n = len(data)
        step = max(1, n // 4000)
        for i in range(0, n, step):
            v = data[i]
            if v > hi:
                hi = v
        return 255 if hi > 100 else 100

    @staticmethod
    def _grid_cell(grid, px, py, flip=False, scale=None):
        """栅格取值，返回"占据程度"0~100（>=65 视为障碍，<0 未知）。

        v10.8.10：/map 的行序在不同来源下容易搞反（PGM 图像行序 vs OccupancyGrid
        数据行序）。搞反的后果是"起点明明在空地却被判成未知/障碍"，闸门就会恒拦。
        这里不猜——由 scan_map_mismatch 同时按两种行序各算一次，取更一致的那个。
        同时把 0~255 量程归一化到 0~100，避免把 205(≈80% 白) 误判成障碍。
        """
        W, H, res, ox, oy, data = grid
        if px < 0 or px >= W or py < 0 or py >= H:
            return -1
        row = (H - 1 - py) if flip else py
        if row < 0 or row >= H:
            return -1
        i = row * W + px
        if i < 0 or i >= len(data):
            return -1
        v = data[i]
        if v < 0:
            return -1                      # OccupancyGrid 未知
        sc = 255 if (scale is None and v > 100) else (scale or 100)
        if sc == 255:
            return int(round(100.0 * (1.0 - min(v, 255) / 255.0)))
        return min(int(v), 100)

    def scan_map_mismatch(self):
        """返回 (mismatch_ratio, detail)。

        仅保留旧版离线诊断，10.8.27导航不再用它放行/拒绝。
        v10.8.10 新增：把当前整帧激光按【当前 believed 位姿】投到地图上，逐 beam 比较
        "地图在该方向第一个障碍的距离" 与 "激光实测距离"：
          · 激光比地图【近】超过 tol  -> 车看到了地图上没有的东西
             → 这只能提示定位偏差、动态物体、外参或时间不同步，不能单独证明错位
                （实车 16:52：地图说起点前方 1.35m 才有障碍，激光报前向 0.18m）；
          · 激光比地图【远】很多      -> 地图上的障碍其实不存在（环境变了/动态物体）。
        任一方向超差都计入 mismatch。tol 默认 0.50m：既容忍地图栅格化误差与激光噪声，
        也能抓住实车那种 1m 量级的错位（0.18m vs 1.35m 差 1.17m）。

        v10.8：OccupancyGrid 使用 ROS 固定行序，禁止翻图挑选较小误差。
        """
        self._scan_lock.acquire()
        try:
            scan = self._latest_scan
        finally:
            self._scan_lock.release()
        self._grid_lock.acquire()
        try:
            grid = self._latest_grid
        finally:
            self._grid_lock.release()
        if scan is None:
            return None, "无激光帧"
        if grid is None:
            return None, "无 /map 帧"
        rp = getattr(self, 'robot_pose', None) or {}
        if 'yaw' not in rp:
            return None, "无位姿"
        best = None
        for flip in (False,):  # OccupancyGrid row order is fixed by ROS.
            r = self._mismatch_for(scan, grid, rp, flip)
            if r is None:
                continue
            if best is None or r[0] < best[0]:
                best = r
        if best is None:
            return None, "有效 beam 太少"
        ratio, checked, bad, flip_used, detail = best
        return ratio, ("%s（行序%s）" % (detail, "flipped" if flip_used else "raw"))

    def _mismatch_for(self, scan, grid, rp, flip):
        rx = float(rp.get('x', 0.0))
        ry = float(rp.get('y', 0.0))
        ryaw = float(rp.get('yaw', 0.0))
        W, H, res, ox, oy, data = grid
        n = len(scan.ranges)
        if n == 0 or res <= 0:
            return None
        a0 = scan.angle_min
        ai = scan.angle_increment
        rmax = min(float(scan.range_max), 8.0)
        # 先判定占据值量程（0~100 还是 0~255），归一化后再比较
        grid_scale = 100
        lo, hi = int(n / 6), int(n * 5 / 6)
        step = max(1, int((hi - lo) / 160.0))
        tol = self.scan_map_mismatch_tol_m
        checked = bad = 0
        details = []
        for i in range(lo, hi, step):
            r = scan.ranges[i]
            if r is None or not math.isfinite(r):
                continue
            if r <= scan.range_min + 1e-3:
                continue
            laser_valid = r < rmax - 1e-3
            ang = ryaw + a0 + ai * i
            map_d = 0.0
            d = 0.15
            while d <= rmax:
                px = int(math.floor((rx + d * math.cos(ang) - ox) / res))
                py = int(math.floor((ry + d * math.sin(ang) - oy) / res))
                v = self._grid_cell(grid, px, py, flip, grid_scale)
                if v >= 65:
                    map_d = d
                    break
                if v < 0:
                    map_d = -1.0
                    break
                d += max(res * 0.5, 0.05)
            if map_d < 0:
                continue
            checked += 1
            if laser_valid and map_d > 0.0 and abs(map_d - r) > tol:
                bad += 1
                if len(details) < 3:
                    details.append("该方向激光%.2fm/地图%.2fm" % (r, map_d))
            elif laser_valid and map_d == 0.0 and (rmax - r) > tol:
                bad += 1
                if len(details) < 3:
                    details.append("该方向激光%.2fm/地图%.2fm内无物" % (r, rmax))
        if checked < 10:
            return None
        ratio = bad / float(checked)
        detail = ("地图/激光不一致 %.0f%%（%d/%d；容差 %.2fm；阈值 %.0f%%）%s"
                  % (ratio * 100.0, bad, checked, tol,
                     self.scan_map_mismatch_tol * 100.0,
                     ("；例：" + "，".join(details)) if details else ""))
        return (ratio, checked, bad, flip, detail)

    def _laser_pose_in_base(self, scan):
        """Resolve actual laser extrinsics; no implicit zero-offset fallback."""
        from simple_tf import TFGraph, LookupException
        frame = str(scan.header.frame_id).lstrip('/')
        if not frame:
            return None
        graph = TFGraph()
        for child, edge in self._tf_cache.copy().items():
            if not edge.get('static') and not 0 <= time.monotonic()-edge['received'] <= 1.:
                continue
            if not all(math.isfinite(v) for v in tuple(edge['q'])+tuple(edge['t'])):
                continue
            norm = math.sqrt(sum(v*v for v in edge['q']))
            if not .5 <= norm <= 1.5:
                continue
            graph.set_edge(edge['parent'].lstrip('/'), child.lstrip('/'),
                           edge['t'], tuple(v/norm for v in edge['q']))
        try:
            t, q = graph.lookup('base_link', frame)
            return t[0], t[1], self._quat_to_yaw(q)
        except LookupException:
            return None

    def _localization_diagnostic(self):
        now = time.monotonic()
        parts = ['amcl_age=%s' % ('none' if self._pose_received is None else
                                '%.2fs' % (now-self._pose_received))]
        for name in ('odom', 'base_link'):
            e = self._tf_cache.get(name)
            parts.append('%s=%s' % (name, 'missing' if e is None else
                '%s recv_age=%.2f stamp_age=%.2f' % (e['parent'],
                    now-e['received'], self._ros_seconds()-e['stamp'])))
        return '; '.join(parts)

    def _snapshot_scan_age(self, meta):
        """Strict dual-clock scan age check (v10.14.0 M3): rejects NaN/Inf and ANY clock rewind < 0.0."""
        if not isinstance(meta, dict):
            return self._scan_age()
        stamp = meta.get('stamp')
        if stamp is None:
            return self._scan_age()
        try:
            ros_now = float(self._ros_seconds())
            ros_age = ros_now - float(stamp)
            mono_age = float(meta.get('age', 0.0)) + (time.monotonic() - float(meta.get('received', time.monotonic())))
        except (TypeError, ValueError, OverflowError):
            return float('inf')
        if (not math.isfinite(ros_age) or ros_age < 0.0
                or not math.isfinite(mono_age) or mono_age < 0.0):
            return float('inf')
        return max(ros_age, mono_age)

    def _scan_map_gate(self, scan_snapshot=None):
        """Occupied endpoint distance-field check, only after the car settles."""
        if not self.scan_map_check_enabled:
            return True, "scan_map_check_disabled"
        try:
            from scan_alignment import ScanAlignment
        except ImportError as exc:
            return False, '定位校验依赖缺失: '+str(exc)
        if scan_snapshot is None:
            with self._scan_lock:
                scan = self._latest_scan
                meta = dict(self._scan_meta) if isinstance(self._scan_meta, dict) else None
        else:
            scan, meta = scan_snapshot
        scan_age = self._snapshot_scan_age(meta)
        with self._grid_lock:
            grid = self._latest_grid
        if scan is None or grid is None:
            return False, '等待新鲜激光和已保存地图'
        if not math.isfinite(scan_age) or scan_age > .6:
            return False, '扫描过期 age=%.3fs' % scan_age
        if not self._pose_fresh():
            return False, '当前位置证据不足：' + self._localization_diagnostic()
        try:
            laser_pose = self._laser_pose_in_base(scan)
            if laser_pose is None:
                self._last_scan_gate_metrics = {'valid_metrics': False}
                return False, '缺少base_link到激光帧的TF，无法投影激光端点'
            # v10.14.0 (M3 / R2-M1): Re-verify exact dual-clock scan age AFTER TF lookup
            # and IMMEDIATELY BEFORE invoking ScanAlignment.check_detailed (catches 0.590s + 25ms!).
            entry_age = self._snapshot_scan_age(meta)
            if not math.isfinite(entry_age) or entry_age > .6:
                self._last_scan_gate_metrics = {'valid_metrics': False}
                return False, '扫描过期 age=%.3fs' % entry_age
            if not hasattr(self, '_alignment'):
                self._alignment = ScanAlignment()
            if hasattr(self._alignment, 'check_detailed'):
                _cd_fn = self._alignment.check_detailed
                if getattr(_cd_fn, '_accepts_scan_age_guard', False):
                    _cd_kw = {
                        'scan_max_age_sec': 0.60,
                        'scan_ros_now': self._ros_seconds,
                        'scan_mono_now': time.monotonic,
                    }
                    if isinstance(meta, dict) and 'received' in meta and 'age' in meta:
                        _cd_kw['scan_received_mono'] = float(meta['received']) - float(meta['age'])
                    ok, detail, metrics = _cd_fn(grid, scan, self.robot_pose, laser_pose, **_cd_kw)
                else:
                    ok, detail, metrics = _cd_fn(grid, scan, self.robot_pose, laser_pose)
                self._last_scan_gate_metrics = metrics
            else:
                ok, detail = self._alignment.check(grid, scan, self.robot_pose, laser_pose)
                self._last_scan_gate_metrics = None
        except (ValueError, TypeError, AttributeError, IndexError, KeyError) as exc:
            self._last_scan_gate_metrics = {'valid_metrics': False}
            return False, '定位投影数据无效：' + str(exc)
        rospy.loginfo('[定位10813] %s：%s', '匹配通过' if ok else '待重定位', detail)
        return ok, detail

    def _confirm_scan_alignment(self):
        """Three consecutive distinct, post-stop scans; records structured per-frame metrics (v10.13.0)."""
        last_id = None
        consecutive = 0
        last_pose = None
        frame_metrics = []
        self._last_confirm_frames = []
        detail = '等待停稳后的不同扫描帧'
        for _ in range(24):
            if self._cancelled():
                return False, '定位已取消'
            with self._scan_lock:
                meta = dict(self._scan_meta or {})
                scan = self._latest_scan
            scan_id = meta.get('id')
            if scan_id is not None and scan_id != last_id:
                last_id = scan_id
                self._last_scan_gate_metrics = None
                ok, detail = self._scan_map_gate(scan_snapshot=(scan, meta))
                gm = getattr(self, '_last_scan_gate_metrics', None)
                if isinstance(gm, dict):
                    rec = dict(gm)
                else:
                    # Fallback only when _scan_map_gate is mocked in tests: extract exact (m/c), never rounded %.
                    m_cnt = re.search(r'\((\d+)\s*/\s*(\d+)', str(detail))
                    if m_cnt and int(m_cnt.group(2)) > 0:
                        mc, cc = int(m_cnt.group(1)), int(m_cnt.group(2))
                        rec = {'matched': mc, 'checked': cc, 'fraction': mc / float(cc), 'valid_metrics': True}
                    else:
                        rec = {'matched': None, 'checked': None, 'fraction': None, 'valid_metrics': False}
                p = tuple(float(self.robot_pose.get(k, 0.)) for k in ('x', 'y', 'yaw'))
                rec.update({'scan_id': scan_id, 'scan_stamp': meta.get('stamp'), 'pose': p})
                if ok and last_pose is not None:
                    da = abs(math.atan2(math.sin(p[2]-last_pose[2]), math.cos(p[2]-last_pose[2])))
                    if math.hypot(p[0]-last_pose[0], p[1]-last_pose[1]) > .15 or da > .20:
                        consecutive = 0
                        frame_metrics = []
                        detail = '停稳后定位仍在跳变，重新累计匹配帧'
                if ok:
                    consecutive += 1
                    frame_metrics.append(rec)
                    last_pose = p
                else:
                    consecutive = 0
                    frame_metrics = []
                    last_pose = None
                if consecutive >= 3:
                    self._last_confirm_frames = list(frame_metrics[-3:])
                    return True, detail
            self._wait_cancel(.15)
        if consecutive:
            detail = '扫描匹配通过 %d/3 帧，等待后续稳定帧' % consecutive
        return False, detail

    def _mapping_origin_cb(self, msg):
        """frontier_explorer_v10 发布建图起点位姿(JSON x/y/yaw)，落盘到 maps/mapping_origin.json。"""
        try:
            data = json.loads(msg.data)
            out_dir = os.path.dirname(self.mapping_origin_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(self.mapping_origin_path, 'w') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            rospy.loginfo("[建图-v10] 已记录建图起点位姿 -> %s", self.mapping_origin_path)
        except Exception as e:
            rospy.logwarn("[建图-v10] 记录建图起点失败: %s", str(e))

    def _tag_detections_cb(self, msg):
        """AprilTag 预留回调（仅 use_apriltag=true 时订阅）。"""
        ids = []
        for det in getattr(msg, 'detections', []):
            try:
                raw = det.id
                ids.append(str(raw[0] if isinstance(raw, (list, tuple)) else raw))
            except Exception:
                pass
        self._latest_tags = ids

    def _check_apriltag_arrival(self, obj_category):
        """看到 apriltag_map 中映射到 obj_category 的 tag id 即判定到达。"""
        want = {str(k) for k, v in self.apriltag_map.items()
                if str(v).lower().strip() == str(obj_category).lower().strip()}
        if not want:
            return False
        for tid in self._latest_tags:
            if str(tid) in want:
                rospy.loginfo("[导航-v10] AprilTag 命中 id=%s -> %s", tid, obj_category)
                return True
        return False

    @staticmethod
    def _match_target(det, target_cats):
        label = str(det.get('label', det.get('class_name', ''))).lower().strip()
        return label in target_cats

    def _target_categories(self, obj_category):
        """把中文/英文目标类别展开成候选英文类别集合。"""
        cats = set()
        c = (obj_category or '').lower().strip()
        if c:
            cats.add(c)
        for _cn, aliases in OBJECT_ALIASES.items():
            if _cn in (obj_category or ''):
                for a in aliases:
                    cats.add(a.lower())
        return cats

    def _visual_status(self, target_cats):
        """分析最近窗口内 YOLO 帧：返回 {seen, centered_streak, enough}。
        centered_streak=最近 min_frames 帧中同时检出目标且 bbox 水平居中的帧数。"""
        self._yolo_lock.acquire()
        try:
            frames = list(self._yolo_history)
        finally:
            self._yolo_lock.release()
        n = self.arrival_min_frames
        recent = frames[-n:] if len(frames) >= n else frames
        seen = False
        centered = 0
        latest_bearing = None
        hfov = math.radians(self.arrival_camera_hfov)
        for _t, dets, fw in recent:
            if self._frame_invalid_reason(self._yolo_meta.get(_t, {})) is not None:
                continue
            frame_seen = False
            frame_centered = False
            frame_bearing = None
            for d in dets:
                if not self._match_target(d, target_cats):
                    continue
                frame_seen = True
                bb = d.get('bbox', [0, 0, 0, 0])
                if len(bb) >= 4 and fw > 1:
                    cx = (bb[0] + bb[2]) / 2.0
                    off = (cx / fw) - 0.5
                    # v10.6.3：统一到 visual_servo_core.bbox_offset_to_bearing 的口径
                    #（bearing 左正右负）。原来写成 off*hfov，少了负号，与伺服恰好相反：
                    #  目标在车头左侧 -> 伺服算 +θ 去左转对正；这里却算 -θ，
                    #  于是"到达视觉/激光双确认"会拿【反方向】的激光去测距，读数乱跳。
                    frame_bearing = self._camera_to_base_bearing(-off * hfov)
                    if abs(frame_bearing) <= self.arrival_bbox_center_tol * hfov:
                        frame_centered = True
                else:
                    frame_centered = True
            if frame_seen:
                seen = True
                if frame_bearing is not None:
                    latest_bearing = frame_bearing
            if frame_centered:
                centered += 1
        return {"seen": seen, "centered_streak": centered, "enough": len(frames) >= n,
                "bearing": latest_bearing}

    def _arrival_laser_distance(self, vis):
        '''v10.2：优先按视觉目标方位取激光中位数(要求目标在正前方 bearing 容差内)；
        视觉未给出可靠方位时回退正前方 ±15° 最小距离(旧逻辑)。返回 (距离, bearing)。'''
        bearing = vis.get('bearing') if isinstance(vis, dict) else None
        if bearing is not None and abs(bearing) <= self.arrival_bearing_tol:
            d = self._scan_distance_at_bearing(bearing - self._camera_alignment[2])
            if d is not None:
                return d, bearing
        return self._scan_front_distance(), bearing

    def _wheel_heading_cb(self, msg):
        q = msg.pose.pose.orientation
        quat = (q.x, q.y, q.z, q.w)
        stamp = msg.header.stamp.to_sec()
        if (stamp > 0. and abs(sum(v*v for v in quat)-1.) <= .10 and
                0. <= self._ros_seconds()-stamp <= .6):
            history = self._heading_samples
            if not history or stamp > history[-1][0]:
                self._wheel_heading = dict(q=quat, parent='odom', received=time.monotonic(), stamp=stamp)
                self._heading_samples = (history + ((stamp, self._quat_to_yaw(quat)),))[-180:]

    def _heading_change(self, capture, end_stamp=None, missing=0.):
        samples = self._heading_samples
        if capture is None:
            return missing
        if end_stamp is not None and capture == end_stamp:
            return 0.
        if not samples:
            return missing
        if end_stamp is None:
            if not -.05 <= self._ros_seconds()-samples[-1][0] <= .30:
                return missing
            end_stamp = samples[-1][0]
        stamp, yaw = min(samples, key=lambda sample: abs(sample[0]-capture))
        end, end_yaw = min(samples, key=lambda sample: abs(sample[0]-end_stamp))
        if abs(stamp-capture) > .12 or abs(end-end_stamp) > .12:
            return missing
        return math.atan2(math.sin(end_yaw-yaw), math.cos(end_yaw-yaw))

    def _map_target_bearing(self):
        if self._dock_map_target is None or not self._pose_fresh():
            return None
        x, y = self._dock_map_target
        p = self.robot_pose
        angle = math.atan2(y-p['y'], x-p['x'])-p['yaw']
        return math.atan2(math.sin(angle), math.cos(angle))


    def _turn_measured(self, angle, speed, on_tick=None, trace=None):
        """Accumulate signed odom yaw across wraparound. Return an interruption reason.
        Target angle carries rotation direction (+ CCW / left, - CW / right); speed is magnitude."""
        direction = 1. if angle >= 0 else -1.
        twist = Twist()
        twist.angular.z = direction * abs(speed)
        start = last_progress = time.monotonic()
        deadline = start + 3. + 2.*abs(angle)/max(.01, abs(speed))
        turned = checkpoint = 0.
        previous = None
        source = None
        reason = '环视已取消'
        first_nonzero_wz = None
        completed = False
        try:
            while not rospy.is_shutdown() and not self._cancelled() and not self._permit_stopped:
                now = time.monotonic()
                if source is None:
                    wheel = self._wheel_heading
                    if wheel and 0 <= now-wheel['received'] <= .6:
                        source = 'wheel'
                    elif self._tf_cache.get('base_link', {}).get('parent') == 'odom':
                        source = 'tf'
                edge = self._wheel_heading if source == 'wheel' else self._tf_cache.get('base_link')
                health = self._health or {}
                usable = (edge and edge['parent'] == 'odom' and
                          0 <= now-edge['received'] <= .6 and
                          -.05 <= self._ros_seconds()-edge['stamp'] <= .6)
                if health.get('healthy') is False or not usable:
                    self.cmd_vel_pub.publish(Twist())
                    if now-last_progress >= 2.:
                        reason = health.get('reason') or '环视缺少新鲜里程计'
                        break
                    self._wait_cancel(.05)
                    continue
                yaw = self._quat_to_yaw(edge['q'])
                if previous is not None:
                    delta = math.atan2(math.sin(yaw-previous), math.cos(yaw-previous))
                    if not math.isfinite(delta) or abs(delta) > .5:
                        reason = '里程计航向跳变'
                        break
                    turned += direction*delta
                previous = yaw
                if turned >= abs(angle)-.001:
                    completed = True
                    reason = None
                    return None
                if turned-checkpoint >= .025:
                    checkpoint, last_progress = turned, now
                if now >= deadline or now-last_progress >= 2.:
                    reason = '未测得足够转角'
                    break
                with self._task_lock:
                    if self._cancelled() or self._permit_stopped:
                        if self._permit_stopped:
                            reason = '急停或许可停止'
                        break
                    if first_nonzero_wz is None and abs(twist.angular.z) > 1e-9:
                        first_nonzero_wz = float(twist.angular.z)
                    self.cmd_vel_pub.publish(twist)
                if on_tick:
                    on_tick()
                self._wait_cancel(.05)
        finally:
            self.cmd_vel_pub.publish(Twist())
            if trace is not None:
                trace.update({
                    'target_angle_rad': round(float(angle), 4),
                    'target_angle_deg': round(math.degrees(float(angle)), 2),
                    'direction': int(1 if direction >= 0 else -1),
                    'first_nonzero_wz': round(first_nonzero_wz, 4) if first_nonzero_wz is not None else None,
                    'measured_signed_rad': round(float(direction * turned), 4),
                    'measured_signed_deg': round(math.degrees(float(direction * turned)), 2),
                    'interrupted_reason': None if completed else reason,
                    'zero_vel_published': True,
                    'turn_end_ros_sec': round(float(self._ros_seconds()), 4),
                })
        rospy.logwarn('[环视10825] %s，实测 %+.1f° / 目标 %+.1f°', reason,
                      math.degrees(direction * turned), math.degrees(angle))
        return reason

    def _spin_angle(self, angle_rad, speed=None, trace=None):
        if abs(angle_rad) < 1e-3:
            self.cmd_vel_pub.publish(Twist())
            if trace is not None:
                trace.update({'target_angle_rad': 0.0, 'direction': 1, 'first_nonzero_wz': 0.0,
                              'measured_signed_rad': 0.0, 'interrupted_reason': None,
                              'zero_vel_published': True, 'turn_end_ros_sec': round(float(self._ros_seconds()), 4)})
            return True
        reason = self._turn_measured(angle_rad, abs(speed) if speed else abs(self.arrival_scan_speed), trace=trace)
        self._wait_cancel(.2)
        return reason is None

    def _forward_inch(self, speed, step_m):
        """仅前进微调（linear.x>=0 硬约束，绝不后退），前进 step_m 米后停车。

        v10.7.0：同样逐周期检查取消；任何情况下 finally 发零速。
        """
        if step_m <= 0:
            return
        duration = step_m / max(abs(speed), 1e-3)
        twist = Twist()
        twist.linear.x = abs(speed)   # 安全：强制非负，绝不后退
        t0 = time.monotonic()
        try:
            while (not rospy.is_shutdown() and time.monotonic() - t0 < duration
                   and not self._cancelled()):
                with self._task_lock:
                    if self._cancelled() or self._permit_stopped:
                        break
                    self.cmd_vel_pub.publish(twist)
                self._wait_cancel(0.05)
        finally:
            self.cmd_vel_pub.publish(Twist())
        self._wait_cancel(0.15)

    def _scan_for_target(self, target_cats):
        """原地左右各扫 60°（总 120°），期间持续积累 YOLO 帧。"""
        half = self.arrival_scan_angle / 2.0
        rospy.loginfo("[导航-v10] 视觉到达扫描：原地左右各扫 %.0f°（%.2frad/s）",
                      math.degrees(half), self.arrival_scan_speed)
        self._spin_angle(half, self.arrival_scan_speed)        # 向左半
        time.sleep(0.3)
        self._spin_angle(-half * 2.0, self.arrival_scan_speed)  # 到右半
        time.sleep(0.3)
        self._spin_angle(half, self.arrival_scan_speed)        # 回到中位

    def _recenter_toward_target(self, target_cats):
        """根据最近一帧 bbox 偏向左/右，原地小角度(±10°)对正。"""
        self._yolo_lock.acquire()
        try:
            frames = list(self._yolo_history)
        finally:
            self._yolo_lock.release()
        if not frames:
            return
        if self._frame_invalid_reason(self._yolo_meta.get(frames[-1][0], {})) is not None:
            return
        dets, fw = frames[-1][1], frames[-1][2]
        target = None
        for d in dets:
            if self._match_target(d, target_cats):
                target = d
                break
        if target is None or fw <= 1:
            return
        bb = target.get('bbox', [0, 0, 0, 0])
        if len(bb) < 4:
            return
        ratio = ((bb[0] + bb[2]) / 2.0) / fw - 0.5   # 负=目标在左侧
        step = math.radians(10.0)
        self._spin_angle(step if ratio < 0 else -step, self.arrival_scan_speed)

    def _switch_detection_model(self, model):
        try:
            self.model_set_pub.publish(String(data=model))
            rospy.loginfo("[导航-v10] 检测模型集切换到: %s", model)
        except Exception as e:
            rospy.logwarn("[导航-v10] 切换检测模型失败: %s", str(e))

    # ----------------------------------------------------------------
    # v10.6 视觉主导对接：视觉伺服节点接线 + 途中切伺服判定
    # ----------------------------------------------------------------
    # ------------------------------------------------------------------
    # v10.6 进程内视觉伺服对接（唯一大脑 visual_servo_core，不跨进程握手）
    # ------------------------------------------------------------------
    def _build_servo_config(self, target_cats=()):
        """从 ROS 参数构造冻结的 ServoConfig（视觉伺服纯逻辑核心配置）。"""
        cfg = ServoConfig()
        cfg.stop_distance = self.servo_stop_distance
        cfg.hfov_deg = self.servo_hfov
        cfg.kp_angular = self.servo_kp_angular
        cfg.max_wz = self.servo_max_wz
        cfg.approach_vx = self.servo_approach_vx
        cfg.confirm_frames = self.servo_confirm_frames
        cfg.loss_frames = self.servo_loss_frames
        cfg.loss_frames_patience = self.servo_loss_frames_patience
        cfg.max_seconds = self.servo_max_seconds
        if getattr(self, 'adaptive_dock_band', True) and adaptive_furniture_view_max is not None:
            view_max = adaptive_furniture_view_max(target_cats, self.servo_hfov)
            if view_max > 0.0:
                cfg.furniture_view_max = view_max
                cfg.bearing_center_tol_deg = 8.
        elif {'refrigerator', 'fridge'}.intersection(target_cats):
            cfg.furniture_view_max = .70
            cfg.bearing_center_tol_deg = 8.
        return cfg

    def _publish_zero_vel(self):
        """向 /cmd_vel_nav 发一帧零速（终止态必须零速）。"""
        try:
            self.cmd_vel_pub.publish(Twist())
        except Exception:
            pass

    def _parse_latest_frame(self, target_cats, hfov):
        """从最近一帧 /yolo_detections 解析目标 -> (seen, bearing, fill_x, stale)。

        v10.8.10：YOLO 在 Jetson 上实际推理只有 ~3Hz、且会间歇漏检；视觉伺服 10Hz。
        旧实现【只看最后一帧】，于是"一次漏检"被读成连续 3 帧 SEARCH，
        几次抖动凑满 loss_frames=10 → 1 秒就 ABORT（实车 203534/201619 那两趟）。
        改为【时间窗内持久化】：最新帧没检出时，回看 detect_persist_sec 内是否有
        该目标的检出，有则沿用其方位 —— 把"检测器抖动"与"目标真消失"区分开。

        v10.8.10 关键补充（修 v10.8.10 引入的回归）：
        沿用旧帧时**必须同时返回 stale=True**。因为那一刻 bearing 是【冻结值】：
        车在转，但相机方位不再更新。实车 210346 那趟第二次导航就是：
            t=0.0s bearing=32° laser=0.80  wz=+0.60
            t=0.4s bearing=32° laser=0.91  wz=+0.60
            t=0.7s bearing=32° laser=1.08  wz=+0.60   <- bearing 三帧不变，车已转过 24°
            t=1.0s SEARCH loss=1                        <- 把目标转过去了
        旧持久化窗口 1.0s 太长，冻结 bearing 持续驱动 ±0.60 rad/s，1 秒转过 34°，
        直接转过头。上层据此降速/停转，等新鲜帧再决定方向。
        """
        # v10.14.0 (M1 binding race): hold _yolo_lock across frame snapshot, target
        # selection, and binding read so a concurrent fault clearing _target_binding
        # can never cause None['id'] TypeError.
        with self._yolo_lock:
            frames = list(self._yolo_history)
            self._parsed_observation = {}
            if not frames:
                return False, None, None, True
            stamp, dets, fw = frames[-1]
            age = self._frame_age(stamp)
            meta = dict(self._yolo_meta.get(stamp, {'id': ('legacy', stamp), 'capture': None}))
            inv_reason = self._frame_invalid_reason(meta)
            self._parsed_observation = dict(meta, det_age=age)
            if age > 1.5 or inv_reason is not None:
                if inv_reason is not None:
                    self._parsed_observation['invalid_reason'] = inv_reason
                return False, None, None, True
            seen, bearing, det = self._select_target(dets, target_cats, fw, hfov, meta['id'])
            if seen:
                binding = self._target_binding
                if not isinstance(binding, dict):
                    return False, None, None, True
                self._parsed_observation.update(det=det, target_id=binding['id'],
                                                hysteresis=bool(binding.get('hysteresis')))
                return True, bearing, bbox_fill_ratio(det.get('bbox'), fw), False
            persist = float(getattr(self, 'detect_persist_sec', 0.5))
            for old_stamp, old_dets, old_fw in reversed(frames[:-1]):
                if self._frame_age(old_stamp) > persist:
                    break
                old_meta = dict(self._yolo_meta.get(old_stamp, {'id': ('legacy', old_stamp), 'capture': None}))
                if self._frame_invalid_reason(old_meta) is not None:
                    # Never peer backward past a fault/degraded frame to resurrect pre-fault votes.
                    break
                seen, bearing, det = self._select_target(old_dets, target_cats, old_fw, hfov, old_meta['id'])
                if seen:
                    binding = self._target_binding
                    if not isinstance(binding, dict):
                        return False, None, None, True
                    self._parsed_observation = dict(old_meta, det_age=self._frame_age(old_stamp),
                        det=det, target_id=binding['id'])
                    return True, bearing, bbox_fill_ratio(det.get('bbox'), old_fw), True
            return False, None, None, False

    def _seen_streak_ok(self, target_cats, since_capture=None):
        """最近 vision_confirm_frames 帧是否每帧都看到目标；返回 (ok, bearing)。
        最新帧必须新鲜；较早帧仅作短时连续观测证据，不用于运动控制。"""
        self._yolo_lock.acquire()
        try:
            frames = list(self._yolo_history)
        finally:
            self._yolo_lock.release()
        k = max(1, int(self.vision_confirm_frames))
        if len(frames) < k:
            return False, None
        tail = frames[-k:]
        hfov = math.radians(self.servo_hfov)
        bearing, previous, previous_stamp = None, None, None
        if self._frame_age(tail[-1][0]) > 1.5:
            return False, None
        scope = tuple(self._yolo_meta.get(tail[-1][0], {}).get('id', ()))[:2]
        for stamp, dets, fw in tail:
            meta = self._yolo_meta.get(stamp, {})
            if self._frame_invalid_reason(meta) is not None:
                return False, None
            capture = meta.get('capture')
            if since_capture is not None:
                if capture is None or capture < since_capture:
                    return False, None
            if self.require_detection_metadata and tuple(self._yolo_meta.get(stamp, {}).get('id', ()))[:2] != scope:
                return False, None
            observed = capture if capture is not None else stamp
            if self._frame_age(stamp) > 5.0 or (previous_stamp is not None and not 0 < observed - previous_stamp <= 2.5):
                return False, None
            valid = self._valid_detections(dets, target_cats, fw)
            if previous is not None:
                valid = [d for d in valid if self._bbox_continuity(previous, d, fw)[0]]
            s, bearing, det = target_bearing_from_detections(valid, target_cats, fw, hfov)
            if not s:
                return False, None
            previous, previous_stamp = det, observed
        return True, self._camera_to_base_bearing(bearing)

    def _stationary_target_check(self, target_cats, timeout=4.5, since_capture=None):
        """Check live vision after localization even when no localization spin ran.

        No motion is commanded here. Old frames are only continuity evidence;
        the most recent frame must still satisfy the 1.5s capture-age limit.
        """
        end = time.monotonic()+timeout
        after_spin = (self._ros_seconds() if self._reloc_seen_bearing is not None
                      and self.require_detection_metadata else None)
        while not rospy.is_shutdown() and not self._cancelled():
            self._publish_zero_vel()
            if not self._health_ok():
                return False, None
            seen, bearing = self._seen_streak_ok(target_cats, since_capture if since_capture is not None else after_spin)
            if seen:
                rospy.loginfo('[视觉10823] 定位后静止确认当前目标，进入视觉对接')
                return True, bearing
            if time.monotonic() >= end:
                break
            self._wait_cancel(.1)
        rospy.loginfo('[视觉10823] 定位后静止确认未获得连续新鲜目标帧')
        return False, None

    def _wait_fresh_frames(self, want=None, timeout=None):
        """v10.6.2：等待 _yolo_history 重新攒到 want 帧新检测后返回。

        来历（实车根因 2）：_start_360_visual_search 先 self._yolo_history=[] 清空，
        紧接着就调 _seen_streak_ok 判定——此刻历史必为空，必然返回 (False,None)，
        于是循环第一步就判"没看到"并 return，"起点 360° 环视"一步都没转。
        实车 8/8 次日志都是"起点环视未看到目标"，起点即见场景永远无法成立。
        修复：清空后必须等检测线程重新发布足够新帧再判定。未安装 rospy.Rate 时退化为
        有界自旋等待。返回实际攒到的帧数。"""
        want = max(1, int(want if want is not None else self.vision_confirm_frames))
        timeout = float(timeout if timeout is not None else self.arrival_model_switch_wait + 2.0)
        t0 = time.time()
        rate = rospy.Rate(20)
        while (time.time() - t0) < timeout:
            if self.stop_event.is_set() or self.patrol_stop_event.is_set():
                break
            self._yolo_lock.acquire()
            try:
                n = len(self._yolo_history)
            finally:
                self._yolo_lock.release()
            if n >= want:
                return n
            try:
                rate.sleep()
            except Exception:
                time.sleep(0.05)
        self._yolo_lock.acquire()
        try:
            return len(self._yolo_history)
        finally:
            self._yolo_lock.release()

    def _start_360_visual_search(self, target_cats):
        """起点原地 360° 视觉搜索：以小步原地转完 start_scan_angle，每步解析最近帧；
        一旦连续 vision_confirm_frames 帧看到目标 -> 返回 (True, bearing)；
        转完一圈仍看不到 -> (False, None)。受 _nav_blocked/stop 打断立即返回。

        v10.6.2 修复：清空历史后必须先等新帧到达（_wait_fresh_frames），否则第一步
        就在空历史上判定，环视被秒退，起点即见目标也永远进不了视觉伺服。"""
        self._yolo_lock.acquire()
        try:
            self._yolo_history = []
        finally:
            self._yolo_lock.release()
        # 修复点：等检测线程攒到 vision_confirm_frames 帧新数据，再开始判定/旋转
        self._wait_fresh_frames(self.vision_confirm_frames)
        total = abs(self.start_scan_angle)
        if total < 1e-3:
            ok, b = self._seen_streak_ok(target_cats)
            return ok, b
        step_deg = 15.0
        step = math.radians(step_deg)
        n_steps = max(1, int(total / step))
        actual = total / n_steps
        for i in range(n_steps + 1):
            if self._nav_blocked.is_set() or self.stop_event.is_set() or self.patrol_stop_event.is_set():
                return False, None
            ok, bearing = self._seen_streak_ok(target_cats)
            if ok:
                rospy.loginfo("[视觉-v10.6] 起点环视第%d步看到目标(bearing=%.0f°)，直接视觉对接",
                              i, math.degrees(bearing or 0.0))
                return True, bearing
            if i < n_steps:
                if self._spin_angle(actual, self.start_scan_speed) is False:
                    return False, None
        return False, None

    def _bounded_visual_search(self, target_cats):
        """粗导航到点后的有界环视(±bounded_search_angle≈120°)找目标。
        连续 vision_confirm_frames 帧看到 -> (True, bearing)；否则 (False, None)。
        v10.6.2：先等新帧再判定（与 _start_360_visual_search 同理，避免空历史上秒退）。"""
        if self._dock_map_target is not None:
            angle = self._map_target_bearing()
            if angle is None or self._cancelled() or not self._health_ok():
                return False, None
            if abs(angle) > .12 and not self._spin_angle(angle, self.start_scan_speed):
                return False, None
            return self._stationary_target_check(target_cats, since_capture=self._ros_seconds())
        total = abs(self.bounded_search_angle)
        if total < 1e-3:
            ok, b = self._seen_streak_ok(target_cats)
            return ok, b
        self._wait_fresh_frames(self.vision_confirm_frames)
        half = total / 2.0
        for ang in (-half, +total, -total):   # 左右各扫一遍
            if self._nav_blocked.is_set() or self.stop_event.is_set() or self.patrol_stop_event.is_set():
                return False, None
            self._spin_angle(ang, self.start_scan_speed)
            ok, bearing = self._seen_streak_ok(target_cats)
            if ok:
                rospy.loginfo("[视觉-v10.6] 有界环视找到目标(bearing=%.0f°)", math.degrees(bearing or 0.0))
                return True, bearing
        return False, None

    def _paired_target_ranges(self, capture, bearing):
        """Return capture-time range/scan ID and an independent current clearance."""
        self._range_reason = ''
        with self._scan_lock:
            latest, meta = self._latest_scan, self._scan_meta
            ring = tuple(self._scan_ring)
        if not meta or not ring or capture is None:
            return None, None, None, None, float('inf')
        now_ros = self._ros_seconds()
        ros_age = now_ros-meta['stamp']
        age = max(ros_age, meta['age']+time.monotonic()-meta['received'])
        if not math.isfinite(ros_age) or ros_age < 0. or age > .6:
            return None, None, None, None, age
        scan, paired = min(ring, key=lambda item: abs(item[1]['stamp']-capture))
        delta = abs(paired['stamp']-capture)
        window = math.radians(self.arrival_laser_halfwin)
        laser_bearing = bearing - self._camera_alignment[2]
        live_turn = self._heading_change(capture, meta['stamp'], missing=None)
        current = None
        if live_turn is not None and self._heading_change(capture, now_ros, missing=None) is not None:
            current = self._scan_median_at_bearing(latest, laser_bearing - live_turn, window)
        else:
            self._range_reason = '缺少图像、当前激光或控制时刻附近的轮向样本'
        if delta > self.servo_sync_tolerance:
            return None, None, current, delta, age
        paired_turn = self._heading_change(capture, paired['stamp'], missing=None)
        if paired_turn is None:
            self._range_reason = '缺少采集图像与配对激光时刻附近的轮向样本'
            return None, None, current, delta, age
        distance = self._scan_median_at_bearing(scan, laser_bearing - paired_turn, window)
        return distance, paired['id'], current, delta, age

    def _visual_servo_dock(self, label, target_cats):
        """进程内视觉伺服对接（SPEC §5.3，唯一大脑 VisualServoCore）。
        约 10Hz 循环：每帧从最近 yolo 帧解析 (seen,bearing,fill_x)，并【按当前 bearing 现算】
        该方向激光距离喂核心（没看到目标则喂正前方 bearing=0 激光；该方向无回波喂 None；
        绝不沿用上一帧旧距离）。决策发 /cmd_vel_nav（只前进不盲退），尊重 _nav_blocked 急停。
        core DOCKED(success) -> (True,detail)；ABORT(lost/timeout/too_close)/BLOCKED -> 诚实失败。"""
        if not _VISUAL_SERVO_AVAILABLE:
            return False, "视觉伺服核心不可用，无法进程内对接"
        cfg = self._build_servo_config(target_cats)
        core = VisualServoCore(cfg)
        core.reset(now=time.monotonic())
        hfov = math.radians(cfg.hfov_deg)
        diag = {'t': -9.0, 'state': None}
        self._target_binding = None
        self._parsed_observation = {}
        # Keep the fresh packet that triggered handoff. Capture-age checks and
        # unique observation IDs still prevent stale/replayed arrival evidence.
        missing_since = None
        first_data_seen = False
        recovered_contact = False
        capture_after = None
        _ylock = getattr(self, '_yolo_lock', None)
        if _ylock is not None:
            with _ylock:
                last_fault_gen = getattr(self, '_vision_fault_gen', 0)
        else:
            last_fault_gen = getattr(self, '_vision_fault_gen', 0)
        try:
            while not rospy.is_shutdown():
                now = time.monotonic()
                if self._cancelled():
                    return False, '视觉对接取消：' + (self._blocked_reason or '用户停止')
                lock = self._retreat_advice.forward_lock(now)
                if lock:
                    if recovered_contact:
                        raise ForwardLockError('恢复后再次触发前进锁（%s），已停车' % lock)
                    self._release_forward_lock(lock)
                    recovered_contact = True
                    capture_after = self._ros_seconds()
                    self._target_binding = None
                    core.reset(now=time.monotonic())
                    first_data_seen = False
                    missing_since = None
                    continue
                if self._retreat_advice.blocked('nav', now):
                    self._publish_zero_vel()
                    self._recover_obstacle()
                    return False, '视觉对接受阻：速度闸持续拦截，已执行有界恢复'
                # v10.13.0 (R1-M2): Detect any perception fault that arrived between ticks
                # (even if a newer healthy frame arrived right after it!) and invalidate old votes.
                if _ylock is not None:
                    with _ylock:
                        tick_fault_gen = getattr(self, '_vision_fault_gen', 0)
                else:
                    tick_fault_gen = getattr(self, '_vision_fault_gen', 0)
                if tick_fault_gen != last_fault_gen:
                    core.reset(now=now)
                    self._target_binding = None
                    last_fault_gen = tick_fault_gen
                    first_data_seen = False
                seen, bearing, fill_x, stale = self._parse_latest_frame(target_cats, hfov)
                observation = self._parsed_observation
                laser_d, scan_id, current_d, sync_delta, scan_age = self._paired_target_ranges(
                    observation.get('capture'), bearing if bearing is not None else 0.)
                # v10.13.0 (R1-M2): Synchronously re-check fault generation AFTER range pairing
                # and BEFORE core.observe / cmd_vel publish / DOCKED commit!
                if _ylock is not None:
                    with _ylock:
                        post_pair_fault_gen = getattr(self, '_vision_fault_gen', 0)
                else:
                    post_pair_fault_gen = getattr(self, '_vision_fault_gen', 0)
                if post_pair_fault_gen != tick_fault_gen:
                    core.reset(now=time.monotonic())
                    self._target_binding = None
                    last_fault_gen = post_pair_fault_gen
                    first_data_seen = False
                    self._publish_zero_vel()
                    self._nav107_log(label, 'FAULT_RESET', observation, scan_age, sync_delta,
                                     False, True, bearing, laser_d, core, 0.0, 0.0,
                                     '配距期间收到更新感知故障，已清空旧票并零速', scan_id, current_d)
                    self._wait_cancel(0.1)
                    continue
                # Require both scans to agree on the docking band before using
                # the older measurement for motion or arrival confirmation.
                if bearing is not None:
                    bearing -= self._heading_change(observation.get('capture'))
                lo, hi = core.arrival_band()
                smooth_outer_entry = (laser_d is not None and current_d is not None and
                                      laser_d > hi and lo <= current_d <= hi and
                                      abs(current_d - laser_d) <= .10)
                ranges_ok = (laser_d is not None and current_d is not None and
                             current_d >= cfg.arrive_min and
                             ((lo <= laser_d <= hi) == (lo <= current_d <= hi) or smooth_outer_entry) and
                             (laser_d < lo) == (current_d < lo))
                if ranges_ok and cfg.furniture_view_max and lo <= laser_d <= hi:
                    ranges_ok = abs(current_d-laser_d) <= .10
                    # A closer chair on the same camera bearing may supply the scan.
                    # Verify wider standoff against the mapped furniture when available.
                    if self._dock_map_target is not None and laser_d > cfg.stop_distance+cfg.settle_tol:
                        map_tol = (furniture_map_distance_tolerance(target_cats)
                                   if (getattr(self, 'adaptive_dock_band', True)
                                       and furniture_map_distance_tolerance is not None)
                                   else .35)
                        ranges_ok = (ranges_ok and self._pose_fresh() and
                                     abs(self._pose_dist_to(*self._dock_map_target)-current_d) <= map_tol)

                inv_obs = self._frame_invalid_reason(observation)
                data_fresh = (inv_obs is None
                              and observation.get('det_age', float('inf')) <= 1.5
                              and (capture_after is None or (observation.get('capture') or 0.) > capture_after)
                              and ranges_ok and self._health_ok())
                if (seen and laser_d is not None and lo <= laser_d <= hi
                        and core.confirm_count == 0
                        and (observation.get('hysteresis')
                             or ('confidence' in (observation.get('det') or {})
                                 and float(observation['det']['confidence']) < self.target_confidence))):
                    # Require >= target_confidence inside the docking band before a continuous
                    # hysteresis track may sustain confirmation across minor confidence wobble.
                    stale = True
                # v10.13.0 (P0-D / R1-M6 / R3-M3): On smooth outer-band crossing (laser_d > hi,
                # current_d in [lo, hi]), keep tracking alive (no spurious mismatch abort) but
                # NEVER advance forward (vx=0) and NEVER increment confirmation votes until the
                # next fresh consistent in-band pair passes full map/pose/identity verification.
                fresh = data_fresh and (not stale) and (not smooth_outer_entry)
                if data_fresh and not first_data_seen:
                    core.reset(now=now)
                    first_data_seen = True
                reason = ''
                if not data_fresh or laser_d is None:
                    reason = (self._data_reason or self._range_reason or
                              ('检测帧降质或无效(%s)' % inv_obs if inv_obs is not None else
                              '安全健康过期' if not self._health_ok() else
                              '采集时与当前激光距离不一致' if laser_d is not None and current_d is not None and not ranges_ok else
                              '检测/激光过期、缺测或采集不同步' if not data_fresh else '目标方位无有效激光'))
                    self._publish_zero_vel()
                    if missing_since is None:
                        missing_since = now
                    # 首次数据允许更长等待（模型热切换/检测线程刚起），
                    # 但已经流过数据后再断流，3s 就必须诚实失败。
                    grace = 3.0 if first_data_seen else 8.0
                    if now - missing_since >= grace:
                        self._nav107_log(label, 'ABORT', observation, scan_age, sync_delta,
                                         seen, True, bearing, laser_d, core, 0.0, 0.0, reason, scan_id, current_d)
                        return False, '视觉对接失败：' + reason
                    if not first_data_seen:
                        self._wait_cancel(.1)
                        continue
                else:
                    missing_since = None
                d = core.observe(seen, bearing, laser_d, now=now, fill_x=fill_x,
                                 stale=(stale or smooth_outer_entry),
                                 observation_id=observation.get('id', ('missing',)),
                                 scan_id=scan_id if scan_id is not None else ('missing',),
                                 observation_fresh=fresh, target_id=observation.get('target_id'))
                vx = 0.0 if smooth_outer_entry else (max(0.0, float(d.vx)) if data_fresh else 0.0)
                wz = max(-cfg.max_wz, min(cfg.max_wz, float(d.wz))) if data_fresh else 0.0
                if data_fresh and not d.done:
                    if seen and bearing is not None:
                        # Limit turns on delayed images to the remaining angular error.
                        limit = abs(bearing) / max(.35, observation['det_age']+.25)
                        wz = max(-limit, min(limit, wz))
                    elif d.state == 'SEARCH':
                        # v10.14.0 (M5 / R1-M4): Apply SEARCH 3-condition guard unconditionally
                        # across ALL entries (mapped AND unmapped visual-only!). Missing map
                        # target bearing (angle is None), stale pose, or spin_clear=False -> zero!
                        angle = self._map_target_bearing() if self._dock_map_target is not None else None
                        with self._task_lock:
                            _h = getattr(self, '_health', None)
                            spin_clear = bool(_h.get('spin_clear', True)) if isinstance(_h, dict) else True
                        if d.loss_count < 3 or not wz or not self._pose_fresh() or angle is None or not spin_clear:
                            wz = 0.
                        elif abs(angle) > .14 and d.loss_count < 12:
                            wz = max(-.18, min(.18, angle))
                        elif d.loss_count >= 6:
                            wz = max(-.22, min(.22, wz))
                        else:
                            wz = 0.
                        vx = 0.
                # v10.14.0 (M1): Single serialized commit point under _task_lock + _yolo_lock.
                # Velocity publication AND DOCKED commitment happen atomically while holding
                # _yolo_lock; NAV107 is logged ONLY AFTER commit (never logs DOCKED if revoked).
                revoked = False
                committed_done = False
                committed_success = False
                committed_vx, committed_wz = vx, wz
                with self._task_lock:
                    if self._cancelled():
                        return False, '视觉对接被用户停止'
                    if _ylock is not None:
                        _ylock.acquire()
                    try:
                        commit_fault_gen = getattr(self, '_vision_fault_gen', 0)
                        if commit_fault_gen != tick_fault_gen:
                            core.reset(now=time.monotonic())
                            self._target_binding = None
                            last_fault_gen = commit_fault_gen
                            first_data_seen = False
                            self.cmd_vel_pub.publish(Twist())
                            revoked = True
                        else:
                            if d.done and d.success and smooth_outer_entry:
                                committed_vx, committed_wz = 0.0, 0.0
                                committed_done = False
                                committed_success = False
                            else:
                                committed_done = bool(d.done)
                                committed_success = bool(d.success)
                            twist = Twist()
                            twist.linear.x, twist.angular.z = committed_vx, committed_wz
                            self.cmd_vel_pub.publish(twist)
                    finally:
                        if _ylock is not None:
                            _ylock.release()
                if revoked:
                    diag.update(t=now, state='FAULT_RESET')
                    self._nav107_log(label, 'FAULT_RESET', observation, scan_age, sync_delta,
                                     False, True, bearing, laser_d, core, 0.0, 0.0,
                                     '发令/提交前收到更新感知故障，已撤销旧票并零速', scan_id, current_d)
                    self._wait_cancel(0.1)
                    continue
                if d.state != diag['state'] or now - diag['t'] >= 0.5 or committed_done:
                    diag.update(t=now, state=d.state)
                    self._nav107_log(label, d.state, observation, scan_age, sync_delta,
                                     seen, stale, bearing, laser_d, core, committed_vx, committed_wz,
                                     reason or d.reason, scan_id, current_d)
                if committed_done:
                    return committed_success, ('视觉伺服对接成功：' if committed_success else '视觉对接失败：') + (reason or d.reason)
                self._wait_cancel(0.1)
            return False, '视觉对接被关闭'
        finally:
            self._publish_zero_vel()

    def _nav107_log(self, label, state, observation, scan_age, sync_delta,
                    seen, stale, bearing, distance, core, vx, wz, reason, scan_id, current_d):
        owner = self._current_task() or self._task_active or {}
        task_id = owner.get('id') or getattr(self, '_external_task_id', None) or getattr(self, '_session_log_id', None)
        det = observation.get('det') or {}
        payload = {'version': BRIDGE_VERSION, 'algo_release': ALGO_RELEASE,
                   'build_sha': getattr(self, '_build_sha', ALGO_RELEASE),
                   'task_id': task_id, 'state': state,
                   'target': observation.get('target_id'), 'label': label, 'bbox': det.get('bbox'),
                   'det_age': observation.get('det_age'), 'scan_age': scan_age,
                   'capture_sync_delta': sync_delta, 'observation_id': observation.get('id'),
                   'scan_id': scan_id, 'current_distance': current_d,
                   'seen': seen, 'stale': stale, 'bearing': bearing, 'distance': distance,
                   'confirm_count': core.confirm_count, 'confirmation_duration': core.confirmation_duration,
                   'vx': vx, 'wz': wz, 'health': self._health, 'reason': reason,
                   'visual_track_id': observation.get('target_id'),
                   'map_instance_uid': getattr(self, '_dock_map_uid', None),
                   'vision_fault_gen': getattr(self, '_vision_fault_gen', 0),
                   'forward_lock': self._retreat_advice.forward_lock(time.monotonic())}
        for key in ('det_age', 'scan_age'):
            if payload[key] is not None and not math.isfinite(payload[key]):
                payload[key] = None
        rospy.loginfo('NAV107 %s', json.dumps(payload, ensure_ascii=False, allow_nan=False))

    def _set_detection_runtime(self, aggressive):
        """搜索/对接期把检测调激进(每2帧、阈值0.40)，任务结束恢复(每15帧、0.50)。"""
        try:
            payload = runtime_tuning_payload(aggressive)
            self.detection_runtime_pub.publish(String(data=json.dumps(payload)))
            rospy.loginfo("[视觉-v10.6] /detection/runtime=%s（%s）",
                          payload, "激进搜索/对接" if aggressive else "恢复常规")
        except Exception as e:
            rospy.logwarn("[视觉-v10.6] 下发 detection runtime 失败: %s", str(e))

    def _handoff_track(self, target_cats):
        """最近 YOLO 窗口内，从最新帧往回数连续检出目标的帧数。"""
        self._yolo_lock.acquire()
        try:
            frames = list(self._yolo_history)
            capture = self._yolo_meta.get(frames[-1][0], {}).get('capture') if frames else None
        finally:
            self._yolo_lock.release()
        if not frames or self._frame_age(frames[-1][0]) > 1.5:
            return 0, None, None
        scope = tuple(self._yolo_meta.get(frames[-1][0], {}).get('id', ()))[:2]
        streak, previous, previous_stamp = 0, None, None
        latest_bearing = None
        for stamp, dets, fw in reversed(frames):
            meta = self._yolo_meta.get(stamp, {})
            if self._frame_invalid_reason(meta) is not None:
                break
            if self.require_detection_metadata and tuple(meta.get('id', ()))[:2] != scope:
                break
            observed = meta.get('capture') if meta.get('capture') is not None else stamp
            if self._frame_age(stamp) > 5.0 or (previous_stamp is not None and not 0 < previous_stamp - observed <= 2.5):
                break
            valid = self._valid_detections(dets, target_cats, fw)
            if previous is not None:
                valid = [d for d in valid if self._bbox_continuity(previous, d, fw)[0]]
            seen, bearing, det = target_bearing_from_detections(valid, target_cats, fw, math.radians(self.servo_hfov))
            if not seen:
                break
            if streak == 0:
                latest_bearing = self._camera_to_base_bearing(bearing)
            streak += 1
            previous, previous_stamp = det, observed
        return streak, latest_bearing, capture

    def _frames_target_seen(self, target_cats):
        return self._handoff_track(target_cats)[0]

    def _latest_target_observation(self, target_cats):
        _, bearing, capture = self._handoff_track(target_cats)
        if bearing is None:
            return None, None
        distance, _, _, _, _ = self._paired_target_ranges(capture, bearing)
        return bearing, distance

    def _should_handoff_now(self, target_cats):
        if getattr(self, 'midroute_handoff_clearance_gate', True):
            with self._task_lock:
                health = dict(self._health) if isinstance(self._health, dict) else None
            if not midroute_clearance_ok(
                    health,
                    min_front=getattr(self, 'midroute_handoff_min_front_m', 0.65),
                    min_all=getattr(self, 'midroute_handoff_min_all_m', 0.36)):
                return False
        streak, bearing, capture = self._handoff_track(target_cats)
        if streak < self.handoff_need_frames or bearing is None:
            return False
        distance, _, current, _, _ = self._paired_target_ranges(capture, bearing)
        eff_max_dist = self.handoff_max_dist
        if getattr(self, 'adaptive_dock_band', True) and adaptive_furniture_view_max is not None and target_cats:
            vm = adaptive_furniture_view_max(target_cats, self.servo_hfov)
            if vm > 0.70:
                eff_max_dist = max(eff_max_dist, vm + 1.0)
        if distance is None or current is None or current > eff_max_dist:
            return False
        btol = (min(self.handoff_bearing_tol, math.radians(28.0))
                if getattr(self, 'midroute_handoff_clearance_gate', True)
                else self.handoff_bearing_tol)
        return should_handoff_to_dock(True, streak, bearing, distance,
            bearing_tol=btol, max_dist=eff_max_dist,
            need_frames=self.handoff_need_frames)

    def _approach_pose_for_standoff(self, x, y, entry=None, standoff=None):
        """v10.6 粗导航停靠点：复用 _approach_pose 的方向逻辑，但停靠距离用
        coarse_standoff(默认1.0m)——只把车送到物体大致区域，最终靠视觉伺服闭环到0.3m。"""
        saved = self.object_stop_dist
        try:
            self.object_stop_dist = float(standoff if standoff is not None else self.coarse_standoff)
            return self._approach_pose(x, y, entry)
        finally:
            self.object_stop_dist = saved

    def _object_approach_goals(self, x, y, entry=None, preferred=None, exclude=None):
        from object_approach import approach_goals
        self._approach_diagnostic = {'reason': 'pose_not_fresh'}
        if not self._pose_fresh() and getattr(self, 'localization', 'amcl') == 'amcl':
            self._request_nomotion_update(times=2)
        if not self._pose_fresh():
            return []
        with self._grid_lock:
            grid = self._latest_grid
        diag = {}
        standoff = float(preferred) if preferred is not None else self.coarse_standoff
        kw = {'diagnostics': diag, 'observer': (entry or {}).get('observer_map_xy')}
        if exclude:
            kw['exclude'] = exclude
        goals = approach_goals(grid, dict(self.robot_pose), (x, y), standoff, **kw)
        self._approach_diagnostic = diag
        rospy.loginfo('[观察点10821] %s', json.dumps(diag, ensure_ascii=False))
        return goals

    def _try_midtask_relocalize(self, context_tag='nav'):
        """v10.8.35: Bounded in-place global self-relocalization when AMCL diverges
        or live scan-map consistency breaks mid-task (e.g. unmapped hazard bin or
        kidnapped robot), provided laser safety health remains OK."""
        if (self._cancelled() or not self._health_ok()
                or not getattr(self, 'reloc_spin_enabled', True)
                or getattr(self, 'localization', 'amcl') != 'amcl'
                or getattr(self, 'reloc_mode', 'origin') == 'origin'):
            return False, '当前模式不支持任务中自动重定位'
        rospy.logwarn('[自恢复10835] %s 中途定位失效或激光-地图错位，触发原地重定位自恢复…', context_tag)
        self._cancel_goals()
        self._publish_zero_vel()
        self._clear_costmaps()
        self.reloc_quality = 'poor'
        ok, msg = self._relocalize_spin()
        if ok and self._pose_fresh():
            self._clear_costmaps()
            rospy.loginfo('[自恢复10835] %s 原地重定位恢复成功，继续任务 (%s)', context_tag, msg)
            return True, msg
        rospy.logerr('[自恢复10835] %s 原地重定位恢复失败: %s', context_tag, msg)
        return False, msg

    def _navigate_object_region(self, x, y, entry, target_cats):
        self._last_object_view = None
        pref = self.coarse_standoff
        if getattr(self, 'adaptive_dock_band', True) and adaptive_furniture_view_max is not None and target_cats:
            vm = adaptive_furniture_view_max(target_cats, self.servo_hfov)
            if vm > 0.70:
                pref = max(pref, vm + 0.25)
        end = time.monotonic() + self.nav_goal_timeout
        result = ('FAILED', '目标区域不可达')
        mid_reloc_used = 0
        max_mid_reloc = 2
        while not self._cancelled() and time.monotonic() < end:
            goals = (self._object_approach_goals(x, y, entry, preferred=pref)
                     if pref != self.coarse_standoff else self._object_approach_goals(x, y, entry))
            if not goals:
                if (mid_reloc_used < max_mid_reloc and not self._pose_fresh()
                        and self._health_ok()):
                    mid_reloc_used += 1
                    rok, _ = self._try_midtask_relocalize('nav')
                    if rok:
                        continue
                return 'FAILED', '目标附近没有已知可达的观察位置：%s' % getattr(self, '_approach_diagnostic', {}).get('reason', 'pose_not_fresh')
            prev_attempts = getattr(self, '_region_goal_attempts', None)
            self._region_goal_attempts = 2 if len(goals) > 1 else 3
            replan = False
            try:
                for i, (gx, gy, yaw) in enumerate(goals):
                    if self._cancelled() or time.monotonic() >= end:
                        break
                    budget = max(.01, (end-time.monotonic()) / (len(goals)-i))
                    self._last_object_view = (gx, gy, yaw)
                    result = self._send_coarse_goal_and_wait(gx, gy, yaw, target_cats, timeout=budget)
                    if result[0] in ('ARRIVED', 'HANDOFF') or self._cancelled():
                        return result
                    if result[0] == 'RELOC_NEEDED' and mid_reloc_used < max_mid_reloc and self._health_ok():
                        mid_reloc_used += 1
                        rok, rmsg = self._try_midtask_relocalize('nav')
                        if rok:
                            replan = True
                            break
                        return 'FAILED', '中途重定位恢复失败：%s' % rmsg
            finally:
                self._region_goal_attempts = prev_attempts
            if not replan:
                return result
        return result

    def _retry_object_views(self, x, y, entry, label, target_cats):
        """After failed docking, try at most two different known reachable views.

        Recompute from current pose after every motion; never turn a coarse
        move_base success into object arrival. User cancellation ends the loop.
        """
        tried = []
        previous = getattr(self, '_last_object_view', None)
        if previous is not None:
            tried.append(previous)
        detail = '其他观察点未能确认目标'
        pref = self.coarse_standoff
        if getattr(self, 'adaptive_dock_band', True) and adaptive_furniture_view_max is not None and target_cats:
            vm = adaptive_furniture_view_max(target_cats, self.servo_hfov)
            if vm > 0.70:
                pref = max(pref, vm + 0.25)
        for attempt in range(2):
            if not self._pose_fresh() and getattr(self, 'localization', 'amcl') == 'amcl':
                self._request_nomotion_update(times=2)
            if self._cancelled() or not self._pose_fresh() or not self._health_ok():
                return False, '换位观察已取消或定位/激光失效'
            goals = (self._object_approach_goals(x, y, entry, preferred=pref)
                     if pref != self.coarse_standoff else self._object_approach_goals(x, y, entry))
            choices = [g for g in goals
                       if math.hypot(g[0]-self.robot_pose['x'], g[1]-self.robot_pose['y']) >= .30
                       and all(math.hypot(g[0]-q[0], g[1]-q[1]) >= .45 for q in tried)]
            if not choices:
                return False, detail + '；没有更多已知可达观察点'
            gx, gy, yaw = choices[0]
            tried.append((gx, gy, yaw))
            rospy.loginfo('[换位10820] %s 观察点%d/2 (%.2f,%.2f)，重新导航后视觉确认',
                          label, attempt+1, gx, gy)
            self._handoff_block_origin = ((self.robot_pose['x'], self.robot_pose['y'])
                                          if getattr(self, 'reloc_handoff_guard', True) else None)
            try:
                status, detail = self._send_coarse_goal_and_wait(
                    gx, gy, yaw, target_cats, timeout=min(35., self.nav_goal_timeout), attempts=1)
            finally:
                self._handoff_block_origin = None
            if self._cancelled():
                return False, '换位观察已取消'
            if status not in ('ARRIVED', 'HANDOFF'):
                continue
            ok, detail = self._visual_servo_dock(label, target_cats)
            if ok:
                return True, detail
        return False, detail

    def _send_coarse_goal_and_wait(self, x, y, yaw, target_cats, timeout=None, attempts=None):
        if attempts is None:
            attempts = getattr(self, '_region_goal_attempts', None) or 3
        end = time.monotonic()+float(timeout or self.nav_goal_timeout)
        for attempt in range(attempts):
            if time.monotonic() >= end:
                return 'TIMEOUT', '粗导航时限耗尽'
            self._obstacle_blocked = False
            status, detail = self._send_coarse_goal_once(x,y,yaw,target_cats,max(.01,end-time.monotonic()))
            if status in ('ARRIVED','HANDOFF','RELOC_NEEDED') or self._cancelled() or not self._health_ok() or not self._pose_fresh():
                return status, detail
            if time.monotonic()>=end:return 'TIMEOUT',detail
            lock = self._retreat_advice.forward_lock(time.monotonic())
            if lock:
                self._release_forward_lock(lock)
                continue
            if attempt+1 < attempts or status == 'OBSTACLE':
                self._recover_obstacle()
                self._clear_costmaps()
                if not self._pose_fresh() and getattr(self, 'localization', 'amcl') == 'amcl':
                    self._request_nomotion_update(times=2)
        return status, detail+'；恢复重试预算耗尽'

    def _send_coarse_goal_once(self, x, y, yaw, target_cats, timeout=None):
        """视觉模式粗导航：发目标并分段等待；等待期间周期性看目标，
        一旦 should_handoff_to_dock 命中立即 cancel 并返回 'HANDOFF'（看到即终止地图导航）。
        完整保留既有 BLOCKED 取消逻辑。返回 (status, msg)：
        status ∈ ARRIVED|HANDOFF|BLOCKED|TIMEOUT|FAILED。"""
        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = 'map'
        goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.pose.position.x = x
        goal.target_pose.pose.position.y = y
        q = yaw_to_quaternion(yaw)
        goal.target_pose.pose.orientation.x = q['x']
        goal.target_pose.pose.orientation.y = q['y']
        goal.target_pose.pose.orientation.z = q['z']
        goal.target_pose.pose.orientation.w = q['w']
        if not self._pose_fresh() and getattr(self, 'localization', 'amcl') == 'amcl':
            self._request_nomotion_update(times=2)
        with self._task_lock:
            if self._cancelled():
                return 'BLOCKED', self._blocked_reason or '导航已取消'
            if not self._pose_fresh() or not self._health_ok():
                return 'FAILED', '定位或激光健康失效，未发送粗导航目标'
            self.move_base_client.send_goal(goal)
        deadline = float(timeout or self.nav_goal_timeout)
        step = 1.0
        waited = 0.0
        from task_progress import GoalProgress
        progress = GoalProgress((x, y, yaw))
        ok = False
        last_sm_check = time.monotonic()
        sm_mismatch_streak = 0
        while waited < deadline:
            if self._cancelled() and not self._nav_blocked.is_set():
                self.move_base_client.cancel_goal()
                return 'BLOCKED', '导航已取消'
            if (getattr(self,'_obstacle_blocked',False)
                    or self._retreat_advice.blocked('nav', time.monotonic())):
                self.move_base_client.cancel_goal()
                return 'OBSTACLE', '通道暂时受阻'
            if self._nav_blocked.is_set():
                self.move_base_client.cancel_goal()
                return "BLOCKED", self._blocked_reason or "BLOCKED"
            if not self._health_ok():
                self.move_base_client.cancel_goal()
                self.cmd_vel_pub.publish(Twist())
                return 'FAILED', '定位或激光健康失效，已取消粗导航目标'
            if not self._pose_fresh():
                self.move_base_client.cancel_goal()
                self.cmd_vel_pub.publish(Twist())
                if (getattr(self, 'localization', 'amcl') == 'amcl'
                        and getattr(self, 'reloc_mode', 'origin') != 'origin'
                        and getattr(self, 'reloc_spin_enabled', True)):
                    return 'RELOC_NEEDED', '定位协方差发散，需原地重定位恢复'
                return 'FAILED', '定位或激光健康失效，已取消粗导航目标'
            # v10.8.35: Lightweight periodic scan-map kidnap monitor (2 consecutive misses)
            now_m = time.monotonic()
            if (now_m - last_sm_check >= 2.5
                    and getattr(self, 'scan_map_check_enabled', True)
                    and getattr(self, 'localization', 'amcl') == 'amcl'
                    and getattr(self, 'reloc_mode', 'origin') != 'origin'
                    and getattr(self, 'reloc_spin_enabled', True)
                    and getattr(self, '_latest_scan', None) is not None
                    and getattr(self, '_latest_grid', None) is not None):
                last_sm_check = now_m
                sm_ok, sm_detail = self._scan_map_gate()
                if sm_ok:
                    sm_mismatch_streak = 0
                elif '扫描过期' not in sm_detail and '等待新鲜' not in sm_detail:
                    sm_mismatch_streak += 1
                    if sm_mismatch_streak >= 2:
                        self.move_base_client.cancel_goal()
                        self.cmd_vel_pub.publish(Twist())
                        rospy.logwarn('[自恢复10835] 粗导航中途连续2次激光-地图失配(%s)，判定疑似绑架', sm_detail)
                        return 'RELOC_NEEDED', '激光与地图连续失配，触发重定位恢复'
            # 途中看到目标即切伺服（每 1s 轮询一次，不破坏 BLOCKED 响应）；
            # 换位重试期须先离开刚失败的位置 >=0.45m，避免原地瞬切回同一点死循环。
            origin = getattr(self, '_handoff_block_origin', None)
            moved_from_failed = (origin is None or
                                 math.hypot(self.robot_pose['x'] - origin[0],
                                            self.robot_pose['y'] - origin[1]) >= 0.45)
            if (target_cats and getattr(self, 'midroute_handoff_enabled', True)
                    and moved_from_failed and self._should_handoff_now(target_cats)):
                self._cancel_goals()
                rospy.loginfo("[视觉-v10.6] 粗导航途中连续%d帧看到目标，立即切视觉伺服、终止地图导航",
                              self._frames_target_seen(target_cats))
                return "HANDOFF", "途中看到目标，切视觉伺服"
            if progress.stalled(tuple(self.robot_pose[k] for k in ('x','y','yaw')), time.monotonic()):
                self.move_base_client.cancel_goal()
                return 'FAILED', '连续20秒无实际运动，转入恢复重规划'
            if getattr(self,'_coverage',None) is not None:
                self._coverage.observe(self.robot_pose['x'],self.robot_pose['y'])
            ok = self.move_base_client.wait_for_result(rospy.Duration(step))
            if ok:
                break
            waited += step
        if self._nav_blocked.is_set():
            return "BLOCKED", "BLOCKED"
        if not ok:
            self.move_base_client.cancel_goal()
            return "TIMEOUT", "导航超时"
        state = self.move_base_client.get_state()
        if state == GoalStatus.SUCCEEDED:
            if self._cancelled() or not self._pose_fresh() or not self._health_ok():
                self.move_base_client.cancel_goal()
                return 'FAILED', '到达时定位、健康或任务许可失效'
            return "ARRIVED", "arrived"
        reason = self._goal_state_reason(state)
        rospy.logerr('[视觉-v10.6] 粗导航 move_base 未成功 goal=(%.2f,%.2f) state=%s：%s',
                     x, y, state, reason)
        return "FAILED", "导航失败(state=%s)：%s" % (state, reason)


    def _vision_laser_arrival_verify(self, obj_category, obj_x, obj_y, entry=None):
        """v10.0 视觉+激光双确认到达状态机。
        返回 (arrived: bool, detail: str, need_retry: bool)。
        硬约束：任何失败分支不得返回 arrived；任何恢复动作只前进不平移后退。
        """
        if not self.arrival_vision_enabled:
            return False, '物体到达不能禁用视觉证据确认', False
        self._switch_detection_model('mapping')
        self._set_detection_runtime(True)
        try:
            self._dock_map_target = (obj_x, obj_y)
            self._dock_map_uid = (entry or {}).get('instance_uid')
            arrived, detail = self._visual_servo_dock(obj_category, self._target_categories(obj_category))
            return arrived, detail, False
        finally:
            self._dock_map_target = self._dock_map_uid = None
            self._set_detection_runtime(False)
            self._switch_detection_model('patrol')

    def _approach_pose(self, x, y, entry=None):
        '''v10.2 计算“物体前 object_stop_dist 米”停靠点与朝向（车头对准物体），坐标均为 map 系。
        接近方向优先级：
          1) 建图时最后一次观测到该物体的车位姿(last_seen_pose, S系)->物体：即物体被看到的那一面，最可靠；
          2) 当前车位姿(map系)->物体（重定位已收敛时）；
          3) 建图原点 O->物体（兜底）。
        返回 (goal_x, goal_y, goal_yaw)。'''
        ux = uy = None
        lsp = (entry or {}).get('last_seen_pose') if isinstance(entry, dict) else None
        if lsp:
            try:
                rsx, rsy = float(lsp.get('x', 0.0)), float(lsp.get('y', 0.0))
                rmx, rmy = entry.get('observer_map_xy') or self._semantic_to_map(rsx, rsy)
                dx, dy = x - rmx, y - rmy
                d = math.hypot(dx, dy)
                if d > 0.05:   # 观测车位姿与物体几乎重合时方向不可靠，落到下一级
                    ux, uy = dx / d, dy / d
            except Exception:
                ux = uy = None
        if ux is None:
            rx = float(self.robot_pose.get('x', 0.0))
            ry = float(self.robot_pose.get('y', 0.0))
            dx, dy = x - rx, y - ry
            d = math.hypot(dx, dy)
            if d > self.object_stop_dist + 0.05:
                ux, uy = dx / d, dy / d
        if ux is None:
            ox, oy = self.nav_origin['x'], self.nav_origin['y']
            dx, dy = x - ox, y - oy
            d = math.hypot(dx, dy)
            if d > 1e-3:
                ux, uy = dx / d, dy / d
            else:
                ux, uy = 1.0, 0.0
        gx = x - ux * self.object_stop_dist
        gy = y - uy * self.object_stop_dist
        yaw = math.atan2(uy, ux)
        return gx, gy, yaw

    # ================================================================
    # v9.1 到达二次确认 / 后退恢复 / 清代价地图
    # ================================================================
    def _pose_dist_to(self, x, y):
        """当前 AMCL 位姿到目标点 (x,y) 的欧氏距离（米）。"""
        rx = float(self.robot_pose.get('x', 0.0))
        ry = float(self.robot_pose.get('y', 0.0))
        return math.hypot(rx - x, ry - y)

    def _verify_object_arrival(self, obj_x, obj_y):
        """move_base 报 SUCCEEDED 后二次确认车是否真的在物体附近。

        原理：先请求 amcl /request_nomotion_update 让粒子滤波器用当前激光帧重新评估
        （若之前重定位锁错位置，静止更新可能暴露协方差飙升），再读 /amcl_pose 计算
        车到物体的距离。正常停靠应在 object_stop_dist(0.3m) + arrival_dist_tol(0.5m)
        以内；超出则判定为假到达。

        返回 (ok: bool, detail: str)。
        """
        if not self.arrival_verify:
            return True, "verify_disabled"
        # 1) 静止更新：让 amcl 用当前激光重新评估位姿（不移动，安全）
        self._request_nomotion_update(times=6)
        time.sleep(0.6)
        # 2) 读当前位姿与协方差
        rx = float(self.robot_pose.get('x', 0.0))
        ry = float(self.robot_pose.get('y', 0.0))
        cov = self.pose_cov
        dist = math.hypot(rx - obj_x, ry - obj_y)
        max_allowed = self.object_stop_dist + self.arrival_dist_tol
        # 3) 协方差飙升判断：重定位后若协方差突然变大（超过收敛阈值的3倍），说明定位丢失
        cov_lost = (cov.get("xx", 9.0) > self.reloc_cov_xy * 3.0 or
                     cov.get("yy", 9.0) > self.reloc_cov_xy * 3.0 or
                     cov.get("aa", 9.0) > self.reloc_cov_a * 3.0)
        rospy.loginfo("[导航-v9.1] 到达二次确认：车位姿(%.2f,%.2f) 物体(%.2f,%.2f) 距离=%.2fm "
                      "(允许≤%.2fm) 协方差xx=%.3f yy=%.3f aa=%.3f 重定位质量=%s",
                      rx, ry, obj_x, obj_y, dist, max_allowed,
                      cov.get("xx", 9), cov.get("yy", 9), cov.get("aa", 9),
                      self.reloc_quality)
        if cov_lost:
            return False, "定位丢失(协方差飙升)，疑似假到达"
        if dist > max_allowed:
            return False, "车距物体%.2fm(超阈值%.2fm)，疑似假到达" % (dist, max_allowed)
        return True, "到位确认(距离%.2fm)" % dist

    def _backup_escape(self):
        """低速后退脱离卡住位置（默认禁用，见 backup_recovery 安全说明）。

        安全警示：本车雷达为前向 180°，车直行后退时前向雷达朝向与后退方向相反，
        发现不了后方障碍，本动作属于“盲区盲退”，有撞物/撞人风险。因此：
          - backup_recovery 默认 False，本函数立即返回、不发任何运动指令；
          - 仅在确认后方空旷、或加装后向传感器并由实施者显式置 true 时才会执行；
          - 开启后以 backup_speed(0.08m/s) 后退不超过 backup_dist(默认0.2m)，20Hz，结束必停车。
        """
        if not self.backup_recovery:
            return
        duration = self.backup_dist / max(self.backup_speed, 1e-3)
        twist = Twist()
        twist.linear.x = -self.backup_speed
        t0 = time.monotonic()
        rospy.loginfo("[导航-v9.1] 后退恢复：以%.2fm/s后退%.1fm(约%.1fs)…",
                      self.backup_speed, self.backup_dist, duration)
        try:
            while (not rospy.is_shutdown() and time.monotonic() - t0 < duration
                   and not self._cancelled()):
                self.cmd_vel_pub.publish(twist)
                self._wait_cancel(0.05)
        finally:
            self.cmd_vel_pub.publish(Twist())
        self._wait_cancel(0.3)

    def _clear_costmaps(self):
        """调用 move_base /move_base/clear_costmaps 服务清除全局+局部代价地图（恢复行为辅助）。"""
        if _SrvEmpty is None:
            return
        try:
            rospy.wait_for_service('/move_base/clear_costmaps', timeout=2.0)
            rospy.ServiceProxy('/move_base/clear_costmaps', _SrvEmpty)()
            rospy.loginfo("[导航-v9.1] 已清除 move_base 代价地图")
        except Exception:
            pass

    def _navigate_with_recovery(self, gx, gy, gyaw, obj_x=None, obj_y=None, is_object=False):
        """带恢复与二次确认的导航封装（v9.1 核心增强）。

        流程：
          1) 发送目标，等待 move_base 结果；
          2) 若失败(非超时)：清代价地图；仅当显式开启 backup_recovery 才低速后退（默认关，
             因前向雷达看不到后方），随后重试一次，仍失败则返回失败；
          3) 若成功且是物体导航：到达二次确认（nomotion_update+距离+协方差）；
             确认失败且 arrival_retry：原地半圈重定位(不平移)→重新计算停靠点→重试一次；
          4) 返回 (ok, message)。
        """
        ok, msg = self._send_goal_and_wait(gx, gy, gyaw)
        # ---- 失败恢复：清图+后退+重试一次 ----
        if not ok and self.backup_recovery and "超时" not in msg:
            rospy.logwarn("[导航-v9.1] 首次导航失败(%s)，执行清图+后退恢复后重试…", msg)
            self._clear_costmaps()
            self._backup_escape()
            ok2, msg2 = self._send_goal_and_wait(gx, gy, gyaw)
            if ok2:
                ok, msg = True, "arrived(恢复后重试成功)"
            else:
                msg = "%s；恢复重试仍失败(%s)" % (msg, msg2)
        # ---- 物体导航到达二次确认 ----
        if ok and is_object and obj_x is not None and obj_y is not None:
            verify_ok, verify_detail = self._verify_object_arrival(obj_x, obj_y)
            if not verify_ok:
                rospy.logerr("[导航-v9.1] 到达二次确认失败：%s", verify_detail)
                if self.arrival_retry:
                    rospy.loginfo("[导航-v9.1] 假到达恢复：原地半圈重定位→重新停靠→重试（默认不盲退）…")
                    self._backup_escape()
                    # 快速重定位：半圈(180°)即可，给 amcl 新视角激光数据
                    saved_angle = self.reloc_spin_angle
                    self.reloc_spin_angle = math.pi  # 临时半圈
                    try:
                        self._request_global_localization()
                        self._spin_once()
                        time.sleep(self.reloc_settle)
                        self._request_nomotion_update()
                        time.sleep(0.5)
                    finally:
                        self.reloc_spin_angle = saved_angle
                    # 重定位后重新计算停靠点（车位姿可能已修正）
                    gx2, gy2, gyaw2 = self._approach_pose(obj_x, obj_y)
                    rospy.loginfo("[导航-v9.1] 重定位后新停靠点(%.2f,%.2f)朝向%.0f°，重试导航…",
                                  gx2, gy2, math.degrees(gyaw2))
                    ok3, msg3 = self._send_goal_and_wait(gx2, gy2, gyaw2)
                    if ok3:
                        verify_ok2, verify_detail2 = self._verify_object_arrival(obj_x, obj_y)
                        if verify_ok2:
                            return True, "到达(假到达恢复后确认到位)"
                        return False, "重试后仍未通过到达确认(%s)" % verify_detail2
                    return False, "假到达恢复重试失败(%s)" % msg3
                return False, "到达确认失败(%s)，未启用重试" % verify_detail
            rospy.loginfo("[导航-v9.1] %s", verify_detail)
        return ok, msg

    def _read_log_tail(self, path, n=30):
        """读取子进程日志文件最后 n 行（导航/建图失败时直接回传，免去手动翻文件）。"""
        try:
            with open(path, 'r', errors='ignore') as f:
                lines = f.readlines()
            return ''.join(lines[-n:]).strip()
        except Exception:
            return ''

    def _start_nav(self):
        with self._lifecycle_lock:
            return self._start_nav_locked()

    def _pose_fresh(self):
        if self.localization == 'cartographer':
            return self._compose_map_base() is not None
        cov = self.pose_cov
        tf_pose = self._compose_map_base()
        if tf_pose is not None:
            self.robot_pose = dict(zip(('x', 'y', 'yaw'), tf_pose))
        return (self._pose_received is not None
                and (tf_pose is not None or 0 <= time.monotonic() - self._pose_received <= 1.5)
                and all(math.isfinite(float(self.robot_pose.get(k, float('nan'))))
                        for k in ('x', 'y', 'yaw'))
                and all(math.isfinite(cov.get(k, float('nan'))) and 0 <= cov[k] <= limit
                        for k, limit in (('xx', self.reloc_cov_xy * 3),
                                         ('yy', self.reloc_cov_xy * 3),
                                         ('aa', self.reloc_cov_a * 3))))

    def _start_nav_locked(self):
        if self._cancelled():
            return False
        with self.nav_lock_proc:
            if self.nav_proc is not None and self.nav_proc.poll() is None:
                if not self.nav_ready.is_set() or not self._health_ok():
                    self._push_json({'type': 'nav', 'state': 'failed', 'message':
                        '导航栈或传感器未就绪'})
                    return False
                ok, message = self._scan_map_gate()
                converged_ok = (self.localization == 'cartographer') or self._reloc_converged()
                if (not self._pose_fresh()
                        or not converged_ok
                        or getattr(self, 'reloc_quality', 'unknown') != 'good'
                        or not ok):
                    rospy.logwarn('[导航10813] 当前定位不可复用(quality=%s, converged=%s)，自动重新全图定位：%s',
                                  getattr(self, 'reloc_quality', 'unknown'), converged_ok, message)
                    self.reloc_quality = 'poor'
                    if not self.reloc_spin_enabled:
                        ok, message = False, '当前位置需要重定位，但自动重定位被配置为关闭'
                    else:
                        ok, message = self._relocalize_spin()
                        if ok and (self.localization != 'amcl' or self.reloc_mode == 'origin'):
                            ok, message = self._scan_map_gate()
                    if not ok or not self._pose_fresh():
                        self._push_json({'type': 'nav', 'state': 'failed', 'message': message})
                        return False
                return True
            # 建图/导航互斥：建图中先收尾保存（统一去重入口），并等其真正退出，避免两栈短暂并存
            if self.mapping_proc is not None and self.mapping_proc.poll() is None:
                rospy.loginfo("[导航] 建图仍在运行，先收尾保存再切换到导航")
                self._request_finish_mapping()
                _t0 = time.time()
                while self.mapping_proc is not None and time.time() - _t0 < 60.0:
                    if self._cancelled():
                        return False
                    time.sleep(0.5)
                if self.mapping_proc is not None:
                    # v10.7.0：旧实现超时后仍继续起导航，结果双 move_base/双 TF 发布者并存。
                    msg = "建图栈在 60s 内未退出，已拒绝启动导航（避免双栈并存）"
                    rospy.logerr("[导航] %s", msg)
                    self._push_json({"type": "nav", "state": "failed", "message": msg})
                    return False
            if self._cancelled():
                return False
            # 导航前置自检：栅格地图必须存在，否则 map_server/move_base 起不来，不必白等 90s
            map_yaml = self.grid_map_prefix + '.yaml'
            map_pgm = self.grid_map_prefix + '.pgm'
            if not (os.path.exists(map_yaml) and os.path.exists(map_pgm)):
                msg = "尚未找到栅格地图 maps/home_map.yaml/.pgm，请先完成一次建图并保存后再导航"
                rospy.logerr("[导航] %s", msg)
                self._push_json({"type": "nav", "state": "failed", "message": msg})
                return False
            saved_meta = self._saved_map_metadata()
            if saved_meta.get('grid_ready') is False:
                self._push_json({'type':'nav', 'state':'failed', 'message':'栅格地图文件未成对写入，请恢复同次地图或重新保存'})
                return False
            # v10.5：cartographer 纯定位还需要建图结束自动保存的 home_map.pbstream
            if self.localization == 'cartographer':
                pbstream = self.grid_map_prefix + '.pbstream'
                if saved_meta.get('pbstream_ready') is False:
                    self._push_json({'type':'nav', 'state':'failed',
                                     'message':'本轮地图没有有效 Cartographer 状态，可用 AMCL 栅格定位'})
                    return False
                if not os.path.isfile(pbstream) or not os.path.getsize(pbstream):
                    msg = ("未找到 home_map.pbstream，请用 v10.5 重新建图"
                           "（建图结束会自动保存 Cartographer 状态）")
                    rospy.logerr("[导航] %s", msg)
                    self._push_json({"type": "nav", "state": "failed", "message": msg})
                    return False
            # v10.6：视觉模式全程固定 'mapping'(仅 COCO)——目标类检测全程在线、Nano 最省算力，
            #       严禁中途切 patrol 造成模型反复加载卡顿漏检（v10.5 实车根因）；
            #       map 旧栈维持原逻辑切 patrol(火灾+摔倒)，停留检测后由到达状态机切回。
            try:
                _nav_model = 'mapping' if self.dock_mode == 'vision' else 'patrol'
                self.model_set_pub.publish(String(data=_nav_model))
            except Exception:
                pass
            bash = self._ros_bash_prefix()
            # bridge_nav 物理上只含 map_server/amcl/move_base，底盘/检测/8889桥全部复用常驻桥
            with self._grid_lock:
                self._latest_grid = None
            bash += "exec roslaunch limo_home_guard %s localization:=%s room_profile:=%s" % (
                self.nav_launch_file, self.localization, self.nav_room_profile)
            rospy.loginfo("[导航] 拉起导航栈子进程")
            try:
                try:
                    log_dir = os.path.dirname(self.nav_log)
                    if log_dir:
                        os.makedirs(log_dir, exist_ok=True)
                    self._nav_logf = open(self.nav_log, 'a')
                    self._nav_logf.write("\n========== 新导航会话 %s ==========\n"
                                         % time.strftime("%Y-%m-%d %H:%M:%S"))
                    out = self._nav_logf
                except Exception:
                    out = subprocess.DEVNULL
                self.nav_ready.clear()
                self.reloc_done = False
                self.nav_proc = subprocess.Popen(
                    ['/bin/bash', '-lc', bash], preexec_fn=os.setsid,
                    stdout=out, stderr=subprocess.STDOUT)
            except Exception as e:
                rospy.logerr("拉起导航栈失败: %s", str(e))
                return False
        threading.Thread(target=self._watch_nav, daemon=True).start()
        rospy.loginfo("[导航] 等待 move_base 上线（最长 %.0fs）…", self.nav_server_wait)
        if self.move_base_client.wait_for_server(rospy.Duration(self.nav_server_wait)):
            # 再确认进程没崩（如地图不存在导致 map_server 退出）
            if self.nav_proc is not None and self.nav_proc.poll() is None:
                self.nav_ready.set()
                rospy.loginfo("[导航] move_base 已就绪")
                # 新栈 amcl 尚未发布位姿，先把协方差缓存置为“未定位”，供重定位收敛判定
                self.pose_cov = {"xx": 9.0, "yy": 9.0, "aa": 9.0}
                self.reloc_quality = "unknown"
                self._pose_received = None
                self._amcl_stamp = 0.
                if not self.reloc_done:
                    # v10.0：origin 起点先验+一致性校验；失败则诚实 failed，绝不发导航目标
                    reloc_ok, reloc_msg = self._relocalize_spin()
                    self.reloc_done = True
                    if not reloc_ok:
                        rospy.logerr("[导航-v10] 导航定位失败：%s", reloc_msg)
                        self._push_json({"type": "nav", "state": "failed",
                                         "message": reloc_msg})
                        self._stop_nav()
                        return False
                    # v10.8.9：重定位"自认为通过"也可能是在错误位姿上过度自信
                    # （实车协方差 0.000 却与真实环境差 1m+）。这里用【激光 vs 地图】
                    # 做客观交叉验证，不一致就诚实拒绝，绝不让车按错位姿去撞。
                    # Global AMCL already passed three fresh stationary frames
                    # inside its retry loop. Legacy modes still need this check.
                    gate_ok, gate_msg = (True, reloc_msg) if (
                        self.localization == 'amcl' and self.reloc_mode != 'origin'
                        and self.reloc_spin_enabled) else self._scan_map_gate()
                    if not gate_ok:
                        self._push_json({"type": "nav", "state": "failed",
                                         "message": gate_msg})
                        self._stop_nav()
                        return False
                return True
        # 失败：地图文件已存在却仍未就绪，通常是导航节点启动失败（缺导航包/TF 断链/costmap 配置错）
        tail = self._read_log_tail(self.nav_log, 35)
        rospy.logerr("[导航] move_base 在 %.0fs 内未就绪（地图文件存在）。常见原因：未安装 "
                     "ros-melodic-navigation(amcl/move_base/map_server)、odom→base_link TF 断链、"
                     "costmap 配置错误。", self.nav_server_wait)
        if tail:
            rospy.logerr("[导航] %s 末尾：\n%s", self.nav_log, tail)
        fail_msg = "导航启动失败：move_base 未就绪，详情见小车终端或 ~/.ros/limo_nav.log"
        self._push_json({"type": "nav", "state": "failed", "message": fail_msg})
        self._stop_nav()
        return False

    def _watch_nav(self):
        proc = self.nav_proc
        if proc is None:
            return
        rc = proc.wait()
        rospy.logwarn("[导航] 导航栈子进程退出 code=%s", rc)
        self.nav_ready.clear()
        with self.nav_lock_proc:
            if self.nav_proc is proc:
                self.nav_proc = None
        if self._nav_logf:
            try:
                self._nav_logf.close()
            except Exception:
                pass
            self._nav_logf = None
        # 导航栈意外退出时中止巡检/导航
        self.patrol_stop_event.set()
        if self.patrol_active:
            self.patrol_active = False
            self._push_json({"type": "patrol", "state": "error",
                             "message": "导航栈已退出，请确认已完成建图"})
        if self.nav_busy:
            self.nav_busy = False
            self._push_json({"type": "nav", "state": "failed",
                             "message": "导航栈已退出，请确认已完成建图"})

    def _stop_nav(self):
        with self.nav_lock_proc:
            proc = self.nav_proc
            if proc is None:
                self.nav_ready.clear()
                return
            rospy.loginfo("[导航] 关闭导航栈子进程…")
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGINT)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
        try:
            proc.wait(timeout=10)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
        with self.nav_lock_proc:
            if self.nav_proc is proc:
                self.nav_proc = None
        if self._nav_logf:
            try:
                self._nav_logf.close()
            except Exception:
                pass
            self._nav_logf = None
        self.nav_ready.clear()
        rospy.loginfo("[导航] 导航栈已关闭")
        # 回到家居模型（更省内存）；常驻检测节点与视频 8890 始终在线
        try:
            self.model_set_pub.publish(String(data='mapping'))
        except Exception:
            pass

    # ================================================================
    # 物体导航（线程化，避免阻塞 socket）
    # ================================================================
    def _record_target_evidence(self, query, found, stage='selected'):
        if found is None:
            return
        run_id = getattr(self, '_session_log_id', None)
        task_id = uid = None

        def write_evidence():
            try:
                default_root = os.environ.get('LIMO_EVIDENCE_DIR',
                                              os.path.join(PKG_ROOT, 'logs', 'recognition_evidence'))
                root = rospy.get_param('~evidence_dir', default_root)
                page = record_selection(root, query, found, stage, run_id=run_id, task_id=task_id)
                rospy.loginfo('[目标证据10822] run_id=%s task_id=%s stage=%s %s instance=%s page=%s',
                              run_id, task_id, stage, query, uid, page)
            except Exception as exc:
                rospy.logwarn('[目标证据10822] run_id=%s task_id=%s stage=%s instance=%s 保存失败: %s',
                              run_id, task_id, stage, uid, exc)

        try:
            from copy import deepcopy
            from recognition_evidence import record_selection, submit_selection
            owner = self._current_task() or {}
            task_id = owner.get('id')
            found = deepcopy(found)  # Only the chosen map entry, never images or a full map.
            uid = (found[3] or {}).get('instance_uid')
            rospy.loginfo('[目标证据10822] run_id=%s task_id=%s stage=%s instance=%s 请求归档',
                          run_id, task_id, stage, uid)
            if not submit_selection(write_evidence):
                rospy.logwarn('[目标证据10822] run_id=%s task_id=%s stage=%s instance=%s 写入队列已满',
                              run_id, task_id, stage, uid)
        except Exception as exc:
            rospy.logwarn('[目标证据10822] run_id=%s task_id=%s stage=%s instance=%s 无法排队: %s',
                          run_id, task_id, stage, uid, exc)

    def goto_target(self, query):
        """v10.7.0：先做有界任务预留再起 worker。

        旧实现每次请求都无条件新建线程，多次点击会在 nav_lock 上无限排队，
        而且排队任务启动时还会清掉用户刚发出的停止标志。现在忙时直接回 busy，
        由用户先 stop；预留成功后 _reserve_task 负责清理上一轮停止标志。
        """
        return self._admit_task('nav', self._goto_worker, (query,))

    def _goto_worker(self, query):
        """单点导航 worker。

        v10.7.0：停止标志只允许同步 admission(_reserve_task) 清除，worker 自己
        不再 clear —— 否则用户在线程启动前发出的 stop 会被 worker 抹掉。
        为兼容旧测试/直接调用（没有 active owner 的场景），仅在无 owner 时清理。"""
        with self.nav_lock:
            if self._task_active is None:
                # 直接调用路径（离线测试/兼容旧代码），无 admission 负责清理。
                self.patrol_stop_event.clear()
                self.stop_event.clear()
                self.patrol_active = False
            self._cancel_goals()
            self.nav_busy = True
            self._nav_blocked.clear()
            self._push_json({"type": "nav", "state": "starting", "target": query,
                             "message": "正在准备导航…"})
            found = self._find_object(query)
            self._record_target_evidence(query, found)
            # 区域点：坐标到达即成功，不做视觉确认（两种 dock_mode 一致）
            if found is not None and (found[3] or {}).get('area'):
                self._goto_area_point(found)
                self.nav_busy = False
                return
            # 物体目标：按 dock_mode 分派视觉主导 / v10.5 旧栈
            if not self._prepare_visual_alignment('nav', query):
                self.nav_busy = False
                return
            if self.dock_mode == 'vision':
                self._goto_worker_vision(query, found)
            else:
                self._goto_worker_legacy(query, found)

    def _goto_worker_legacy(self, query, found):
        """v10.5 旧栈（dock_mode=='map' 一键回滚路径）：纯地图 move_base + 到达后
        被动视觉/激光双确认。与 v10.5 行为完全一致，可回滚。"""
        # v10.0：_start_nav 内含起点先验定位+一致性校验；失败时它已推送 failed，这里直接返回
        if not self._start_nav():
            self.nav_busy = False
            return
        if found is None:
            self.nav_busy = False
            self._push_json({"type": "nav", "state": "not_found", "target": query,
                             "message": self._semantic_failure_hint(query)})
            return
        x, y, label, entry = found
        gx, gy, gyaw = self._approach_pose(float(x), float(y), entry)
        rospy.loginfo("[导航-v10] 前往 %s @(%.2f,%.2f) 停靠@(%.2f,%.2f) 朝向%.0f°",
                      label, x, y, gx, gy, math.degrees(gyaw))
        self._push_json({"type": "nav", "state": "navigating", "target": query,
                         "label": label, "x": round(gx, 2), "y": round(gy, 2),
                         "message": "正在前往%s" % query})
        ok, msg = self._send_goal_and_wait(gx, gy, gyaw)
        if not ok and msg == "BLOCKED":
            msg = ("通往“%s”的通道被堵：小车已多次自动后退脱困仍无法通过。"
                   "请把车摆到更开阔的起点、清理通道后重试。" % query)
        arrived = False
        if ok:
            # v10.0 第一步：v9.1 纯坐标距离降级为前置粗筛（非终判）
            coarse_ok, coarse_detail = self._verify_object_arrival(float(x), float(y))
            if not coarse_ok:
                rospy.logerr("[导航-v10] 坐标粗筛未通过：%s", coarse_detail)
                msg = "到达粗筛未通过：%s" % coarse_detail
            else:
                # v10.0 第二步：视觉+激光双确认到达状态机
                arrived, msg, need_retry = self._vision_laser_arrival_verify(
                    label, float(x), float(y), entry)
                if not arrived and need_retry:
                    # 重试一次：轻定位+重算停靠点+重导航+再确认（绝不盲退）
                    rospy.logwarn("[导航-v10] 触发到达重试一次…")
                    self._request_nomotion_update(times=4)
                    gx2, gy2, gyaw2 = self._approach_pose(float(x), float(y), entry)
                    ok2, msg2 = self._send_goal_and_wait(gx2, gy2, gyaw2)
                    if ok2:
                        arrived, msg, _ = self._vision_laser_arrival_verify(
                            label, float(x), float(y), entry)
                        if not arrived:
                            msg = "重试后仍未通过视觉+激光确认：%s" % msg
                    else:
                        if msg2 == "BLOCKED":
                            msg = "到达微调时通道被堵，多次脱困仍无法靠近，请换开阔起点重试"
                        else:
                            msg = "到达重试导航失败：%s" % msg2
        else:
            msg = msg or "导航失败"
        self.nav_busy = False
        # 安全断言：任何失败分支绝不推送 arrived
        if arrived:
            self._push_json({"type": "nav", "state": "arrived", "target": query,
                             "label": label, "message": "已到达%s" % query})
        else:
            rospy.logerr("[导航-v10] 最终判定 failed：%s", msg)
            self._push_json({"type": "nav", "state": "failed", "target": query,
                             "label": label, "message": msg})

    def _goto_area_point(self, found):
        """区域点导航：起导航栈，坐标到达即成功（不做视觉确认）。"""
        if not self._start_nav():
            return
        x, y, label, entry = found
        gx, gy, gyaw = float(x), float(y), float((entry or {}).get('yaw', 0.0))
        self._push_json({"type": "nav", "state": "navigating", "target": label,
                         "label": label, "x": round(gx, 2), "y": round(gy, 2),
                         "message": "正在前往%s" % label})
        ok, msg = self._send_goal_and_wait(gx, gy, gyaw)
        if ok:
            self._push_json({"type": "nav", "state": "arrived", "target": label,
                             "label": label, "message": "已到达%s" % label})
        else:
            if msg == "BLOCKED":
                msg = "通往“%s”的通道被堵：小车已多次自动后退脱困仍无法通过。" % label
            self._push_json({"type": "nav", "state": "failed", "target": label,
                             "label": label, "message": msg or "导航失败"})

    def _goto_worker_vision(self, query, found):
        """v10.6 视觉主导 goto（SPEC §5.3，进程内 visual_servo_core，唯一大脑）：
        1) 切 'mapping' 模型集(仅 COCO 目标类)并全程保持；起点原地 360° 视觉搜索：
           看到目标(连续K帧) -> 不发 move_base，直接进程内视觉伺服对接；
        2) 没看到且语义图有坐标 -> 粗导航送到大致区域(coarse_standoff≈1.0~1.2m)，
           途中连续K帧看到目标即 cancel move_base 切对接；
        3) 粗导航到点/途中抢占/虽失败但已在半径内 -> 进程内视觉伺服对接；
           若对接因丢失失败，做一次有界环视(±120°)再对接一次；仍失败 -> 诚实 failed，绝不假到达。"""
        cats, area_id = self._resolve_query_categories(query)
        has_coords = bool(found is not None and not (found[3] or {}).get('area'))
        if has_coords:
            x, y, label, entry = found
        else:
            # 未建图/语义图无该物：也不立即失败，用 query 推类别允许纯视觉
            x = y = None
            label = (cats[0] if cats else query)
            entry = {}
        target_cats = self._target_categories(label)

        # v10.6 根因修复：导航全程固定 'mapping'(仅 COCO)，目标类检测在线，不再用 patrol 关 COCO
        self._switch_detection_model(model_for_stage('search', self.dock_mode))
        self._set_detection_runtime(True)
        try:
            # ================================================================
            # v10.6.10 关键顺序修复（用户直接指出的问题）：
            # 旧顺序是【先起点环视热调转 23s】->【再发 amcl 起点先验做定位】。
            # 但重定位的前提就是"车还在建图起点位姿"；先转一圈已经把这个前提破坏了，
            # 于是 AMCL 第 1 圈必然收敛不好（实车 214656：aa=1.551 爆掉 -> 被迫转第 2 圈）。
            # 现在改为：
            #   · 有语义坐标 -> 【先启动导航栈并定位】，定位要转的 360° 顺便做视觉搜索
            #     （_spin_once(watch_cats=...)），一次旋转同时完成"确定自己在哪"和"找目标"；
            #   · 无语义坐标 -> 纯视觉，不需要地图位姿，直接环视即可。
            # ================================================================
            if has_coords:
                self._push_json({"type": "nav", "state": "navigating", "target": query,
                                 "label": label,
                                 "message": "先原地旋转定位，同时寻找%s" % query})
                self._reloc_watch_cats = tuple(target_cats or ())
                self._reloc_seen_bearing = None
                if not self._start_nav():
                    # _start_nav 失败已自行推送 failed
                    self.nav_busy = False
                    return
                # The chassis kept turning after the first sighting. Confirm
                # the current view before allowing direct visual docking.
                self._dock_map_uid = (entry or {}).get('instance_uid')
                self._dock_map_target = (x, y)
                seen0, _b0 = self._stationary_target_check(target_cats)
                if not seen0:
                    rospy.loginfo('[导航10825] 定位后当前视角未确认目标，按语义地图选观察点')
            else:
                self._push_json({"type": "nav", "state": "navigating", "target": query,
                                 "label": label,
                                 "message": "视觉主导：原地环视并主动对接%s" % query})
                seen0, _b0 = self._start_360_visual_search(target_cats)
                if not seen0:
                    rospy.loginfo("[视觉-v10.6] 起点环视未看到目标，进入粗导航")

            # ---- 看到即直接视觉对接（不依赖地图坐标）----
            if seen0:
                ok, detail = self._visual_servo_dock(label, target_cats)
                if ok:
                    self.nav_busy = False
                    self._push_json({"type": "nav", "state": "arrived", "target": query,
                                     "label": label,
                                     "message": "视觉伺服已对接%s（起点即见，不依赖地图）" % query})
                    return
                rospy.logwarn("[视觉-v10.6] 起点见到目标但对接未竟：%s", detail)

            # ---- 阶段2：仅当语义图有坐标，才粗导航到大致区域 ----
            if not has_coords:
                self.nav_busy = False
                _hint = self._semantic_failure_hint(query)
                rospy.logerr('[语义查询10819] 无可用粗导航目标 %s：%s', label, _hint)
                self._push_json({"type": "nav", "state": "not_found", "target": query,
                                 "label": label,
                                 "message": "环视未看到“%s”，且%s" % (query, _hint)})
                return
            # v10.6.10：has_coords 时导航栈/定位已在阶段0启动完成，这里不再重复 _start_nav()
            # （重复调用虽幂等，但会掩盖"定位已完成"这个事实，且旧顺序正是问题根源）。
            # v10.6.5：语义图是【区域级】的。同类可能有多个真实物体（一个家不止一把椅子），
            # 也可能同一物体留下多条都合理的区域。按综合分从优到劣逐个区域尝试：
            # 送到该区域附近 -> 视觉伺服对接；失败就换下一个，全部失败才诚实 failed。
            cands = self._find_object_candidates(query)
            if not cands:
                cands = [{'mx': float(x), 'my': float(y), 'sx': float(x), 'sy': float(y),
                          'label': label, 'entry': entry,
                          'region_radius': float((entry or {}).get('region_radius', 0.35) or 0.35),
                          'obs_count': int((entry or {}).get('obs_count', 1))}]
            if len(cands) > 1:
                rospy.loginfo("[视觉-v10.6.5] 语义图给出 %d 个同类候选区域，逐个尝试：%s",
                              len(cands),
                              ", ".join("(%.2f,%.2f) r=%.2f obs=%d"
                                        % (c['mx'], c['my'], c['region_radius'], c['obs_count'])
                                        for c in cands))
            last_detail = "无候选区域"
            for idx, c in enumerate(cands, 1):
                if self._nav_blocked.is_set() or self.stop_event.is_set() \
                        or self.patrol_stop_event.is_set():
                    self.nav_busy = False
                    self._push_json({"type": "nav", "state": "stopped", "target": query,
                                     "message": "导航已取消"})
                    return
                cx, cy, c_label, c_entry = (float(c['mx']), float(c['my']),
                                            c['label'], c.get('entry', {}))
                rospy.loginfo("[视觉-v10.6.5] 尝试候选区域 %d/%d：%s @(%.2f,%.2f) 半径%.2fm obs=%d",
                              idx, len(cands), c_label, cx, cy,
                              float(c.get('region_radius', 0.35)), int(c.get('obs_count', 1)))
                self._push_json({"type": "nav", "state": "navigating", "target": query,
                                 "label": c_label, "message": "按地图前往%s附近可达观察点" % query})
                self._record_target_evidence(query, (cx, cy, c_label, c_entry), 'attempt')
                if not self._pose_fresh() and getattr(self, 'localization', 'amcl') == 'amcl':
                    self._request_nomotion_update(times=2)
                status, msg = self._navigate_object_region(cx, cy, c_entry, target_cats)
                near_rad = self.coarse_reached_radius
                if getattr(self, 'adaptive_dock_band', True) and adaptive_furniture_view_max is not None and target_cats:
                    vm = adaptive_furniture_view_max(target_cats, self.servo_hfov)
                    if vm > 0.70:
                        near_rad = max(near_rad, vm + 0.35)
                if status == "BLOCKED":
                    d_now = self._pose_dist_to(cx, cy)
                    rospy.logwarn("[视觉-v10.6] 粗导航 BLOCKED，当前距该区域 %.2fm", d_now)
                    if not coarse_close_enough(False, d_now, near_rad):
                        last_detail = "通道被堵且未靠近到%.1fm内" % near_rad
                        continue   # 换下一个候选区域
                    rospy.logwarn("[视觉-v10.6] 虽被堵但已在%.1fm内，仍尝试视觉对接",
                                  near_rad)
                # ---- 阶段3：到达/途中抢占/已在半径内或目标已在视野 -> 进程内视觉伺服 ----
                if not self._pose_fresh() and getattr(self, 'localization', 'amcl') == 'amcl':
                    self._request_nomotion_update(times=2)
                near = (status in ("ARRIVED", "HANDOFF") or
                        (not self._cancelled() and self._pose_fresh() and self._health_ok() and
                         (self._pose_dist_to(cx, cy) <= near_rad
                          or self._frames_target_seen(target_cats) >= 1)))
                if not near:
                    last_detail = "粗导航未能靠近：%s" % msg
                    rospy.logwarn("[视觉-v10.6.5] 候选区域 %d/%d 未靠近(%s)，换下一个",
                                  idx, len(cands), msg)
                    continue
                self._dock_map_uid = (c_entry or {}).get('instance_uid')
                self._dock_map_target = (cx, cy)
                ok2, detail2 = self._visual_servo_dock(c_label, target_cats)
                if not ok2:
                    # §5.4：对接因丢失失败 -> 做一次有界环视(±120°)再找一次
                    rospy.logwarn("[视觉-v10.6] 首次对接未竟(%s)，做一次有界环视再对接", detail2)
                    found_b, _ = self._bounded_visual_search(target_cats)
                    if found_b:
                        ok2, detail2 = self._visual_servo_dock(c_label, target_cats)
                if not ok2 and not self._cancelled():
                    ok2, detail2 = self._retry_object_views(cx, cy, c_entry, c_label, target_cats)
                if ok2:
                    self.nav_busy = False
                    _extra = ("（第%d/%d个候选区域）" % (idx, len(cands))) if len(cands) > 1 else ""
                    self._push_json({"type": "nav", "state": "arrived", "target": query,
                                     "label": c_label,
                                     "message": "粗导航+视觉伺服对接%s成功%s" % (query, _extra)})
                    return
                last_detail = detail2
                rospy.logwarn("[视觉-v10.6.5] 候选区域 %d/%d 对接失败(%s)，换下一个",
                              idx, len(cands), detail2)
            rospy.logerr("[视觉-v10.6.5] %d 个候选区域全部失败，最后原因：%s",
                         len(cands), last_detail)
            self.nav_busy = False
            self._push_json({"type": "nav", "state": "failed", "target": query,
                             "label": label,
                             "message": "已尝试%d个候选区域均未成功；未在预期位置看到目标，"
                                        "可能语义地图坐标错误/被遮挡，未谎报到达（%s）。"
                             % (len(cands), last_detail)})
        except ForwardLockError as exc:
            self.nav_busy = False
            self._publish_zero_vel()
            self._push_json({'type':'nav', 'state':'stopped' if self.stop_event.is_set() or self.patrol_stop_event.is_set() else 'failed', 'target':query, 'message':str(exc)})
            rospy.logwarn('[导航10827] %s', exc)
        finally:
            self._dock_map_uid = None
            self._dock_map_target = None
            # 恢复检测常规参数；任务结束切回 mapping 待命（map_only 由到达状态机自管模型）
            self._set_detection_runtime(False)
            try:
                self.model_set_pub.publish(String(data='mapping'))
            except Exception:
                pass

    # ================================================================
    # 语义巡检
    # ================================================================
    def start_patrol(self, mode=None):
        """v10.7.0：巡检同样走有界准入，忙时回 busy 而不是无限排队。"""
        mode = mode or rospy.get_param('~patrol_mode', 'cruise')
        if mode not in ('cruise', 'semantic', 'auto', 'risk_patrol'):
            self._push_json({'type': 'patrol', 'state': 'error', 'message': '未知巡检模式'})
            return False
        return self._admit_task('patrol', lambda: self._patrol_worker(mode))

    def stop_patrol(self):
        """取消当前任务（巡检/导航/建图）并锁存停止许可。"""
        with self._task_lock:
            if self._task_active is not None:
                self._task_active['cancel'].set()
        self.patrol_stop_event.set()
        self.patrol_active = False
        self.nav_busy = False
        self._cancel_goals()
        self.stop_motion()
        self._push_json({"type": "patrol", "state": "stopped", "message": "巡检已停止"})

    def _patrol_worker(self, mode='cruise'):
        self.patrol_active = True
        try:
            with self.nav_lock:
                self._cancel_goals()
                self._push_json({"type": "patrol", "state": "starting", "message": "正在启动巡检…"})
                if mode == 'semantic' and not self._prepare_visual_alignment('patrol'):
                    return
                if not self._start_nav():
                    self._push_json({"type": "patrol", "state": "error",
                                     "message": "导航栈启动失败，请先完成建图"})
                    return
                if mode == 'risk_patrol':
                    self._risk_patrol_points()
                    return
                points = self._build_patrol_points() if mode != 'cruise' else []
                if mode == 'cruise' or (mode == 'auto' and not points):
                    self._cruise_points()
                    return
                if not points:
                    self._push_json({"type": "patrol", "state": "no_points",
                                     "message": "语义地图中没有可巡检的家具，请先完整建图"})
                    return
                if mode == 'auto' and not self._prepare_visual_alignment('patrol'):
                    return
                total = len(points)
                self._push_json({"type": "patrol", "state": "ready", "total": total,
                                 "message": "共 %d 个巡检点" % total})
                if self.dock_mode == 'vision':
                    self._patrol_points_vision(points, total)
                else:
                    self._patrol_points_legacy(points, total)
        except ForwardLockError as exc:
            state = 'stopped' if self.patrol_stop_event.is_set() or self.stop_event.is_set() else 'error'
            self._push_json({'type':'patrol', 'state':state, 'message':str(exc)})
        except Exception as exc:
            rospy.logerr("[巡检-v10.7] worker 异常: %s", exc)
            self._push_json({"type": "patrol", "state": "error", "message": str(exc)})
        finally:
            # 无论正常/异常/取消都回到唯一终态，避免 patrol_active 永久残留。
            self._coverage = None
            self._cancel_goals()
            self.cmd_vel_pub.publish(Twist())
            self._set_detection_runtime(False)
            self.model_set_pub.publish(String(data='mapping'))
            self.patrol_active = False

    def _patrol_active_scan(self, dwell_sec, deadline, spin_safe=True):
        """Active safe panoramic hazard scan at a reached patrol vantage point.

        When spin_clear is healthy and spin_safe is True, sweeps 4 viewing
        sectors (+90 deg increments) with stationary observation pauses for
        blur-free YOLO fire/fall inference. Immediately holds steady if an
        alert fires so TCP 8888 streams crisp evidence paired with TCP 8889.
        """
        dwell = max(0.0, float(dwell_sec))
        if dwell <= 0.0:
            return
        scan_start = time.monotonic()
        end_t = min(deadline, scan_start + dwell)
        use_spin = (bool(getattr(self, 'patrol_active_scan', True))
                    and bool(spin_safe) and dwell >= 2.5)
        if not use_spin:
            while time.monotonic() < end_t and not self._cancelled():
                self._wait_cancel(0.1)
            return

        # Divide dwell across up to 4 sectors: brief stationary hold + 90 deg turn
        sectors = 4 if dwell >= 6.0 else 2
        turn_wz = 0.45
        step_angle = (2.0 * math.pi) / float(sectors)
        turn_sec = min(step_angle / turn_wz, max(0.8, dwell / float(sectors * 2)))
        hold_sec = max(0.6, (dwell / float(sectors)) - turn_sec)

        for s_idx in range(sectors):
            if self._cancelled() or time.monotonic() >= end_t:
                break
            # Stationary blur-free observation hold
            self.cmd_vel_pub.publish(Twist())
            h_end = min(end_t, time.monotonic() + hold_sec)
            while time.monotonic() < h_end and not self._cancelled():
                if getattr(self, '_last_alert_mono', 0.0) > scan_start:
                    # Alert-hold lock: freeze camera on hazard for crisp 8888 snapshot
                    a_end = min(deadline, time.monotonic() + 2.0)
                    while time.monotonic() < a_end and not self._cancelled():
                        self.cmd_vel_pub.publish(Twist())
                        self._wait_cancel(0.1)
                    return
                self._wait_cancel(0.1)

            if s_idx == sectors - 1 or self._cancelled() or time.monotonic() >= end_t:
                break
            # Verify live spin clearance before rotating to next viewing sector
            with self._task_lock:
                h_snap = dict(self._health or {})
            if not (self._health_ok() and h_snap.get('spin_clear', False)):
                continue
            t_end = min(end_t, time.monotonic() + turn_sec)
            while time.monotonic() < t_end and not self._cancelled():
                if getattr(self, '_last_alert_mono', 0.0) > scan_start:
                    self.cmd_vel_pub.publish(Twist())
                    break
                with self._task_lock:
                    h_cur = dict(self._health or {})
                if not (self._health_ok() and h_cur.get('spin_clear', False)):
                    self.cmd_vel_pub.publish(Twist())
                    break
                tw = Twist()
                tw.angular.z = turn_wz
                self.cmd_vel_pub.publish(tw)
                self._wait_cancel(0.1)
            self.cmd_vel_pub.publish(Twist())

    def _collect_semantic_anchors_map(self):
        """Return semantic objects in map frame for PatrolRoutePlanner risk weighting.

        Supports both production semantic_mapper.py schema ({category: [entry, ...]})
        and flat dict entries ({key: {'class': ..., 'x': ..., 'y': ...}}).
        """
        out = []
        try:
            self._load_nav_origin()
            reader = getattr(self, '_read_semantic_map', None) or getattr(self, '_load_semantic_map', None)
            smap = reader() if reader is not None else None
            if not isinstance(smap, dict):
                return out
            meta = smap.get('_meta', {})
            uses_origin = True
            ref = None
            if isinstance(meta, dict):
                frame = meta.get('coordinate_frame')
                if isinstance(frame, str):
                    frame = frame.lstrip('/')
                uses_origin = meta.get('origin_offset_enabled', frame != 'map')
                if uses_origin and isinstance(meta.get('origin_offset'), dict):
                    ref = meta['origin_offset']
                elif not uses_origin:
                    ref = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
            min_obs = max(1, int(getattr(self, 'patrol_min_obs', 2)))
            for k, val in smap.items():
                if k.startswith('_'):
                    continue
                entries = val if isinstance(val, list) else ([val] if isinstance(val, dict) else [])
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    cls = str(entry.get('class', entry.get('label', k))).lower().strip()
                    if not cls or 'x' not in entry or 'y' not in entry:
                        continue
                    obs_n = int(entry.get('obs_count', entry.get('obs', 1)) or 1)
                    if obs_n < min_obs and not entry.get('verified', False):
                        continue
                    sx, sy = float(entry['x']), float(entry['y'])
                    if not (math.isfinite(sx) and math.isfinite(sy)):
                        continue
                    mx, my = self._semantic_to_map(sx, sy, ref)
                    if not (math.isfinite(mx) and math.isfinite(my)):
                        continue
                    out.append({'class': cls, 'x': mx, 'y': my, 'obs': obs_n})
            rospy.loginfo('[巡航10829] 语义锚点加载: %d 个 (%s)',
                          len(out), sorted(set(a['class'] for a in out)))
        except Exception as exc:
            rospy.logwarn('[巡航10829] 语义锚点加载失败: %s', str(exc))
        return out

    def _wait_patrol_pose_and_health(self, deadline, max_wait=2.5):
        """Confirm fresh localization & laser health, giving AMCL a brief
        nomotion settle after in-place panoramic scans before aborting patrol."""
        if self._pose_fresh() and self._health_ok():
            return True
        settle_end = min(deadline, time.monotonic() + float(max_wait))
        nomotion_tried = False
        while time.monotonic() < settle_end and not self._cancelled():
            pf = self._pose_fresh()
            ho = self._health_ok()
            if pf and ho:
                return True
            if (not nomotion_tried) and (not pf) and ho:
                nomotion_tried = True
                try:
                    self._request_nomotion_update(times=2)
                except Exception:
                    pass
            self._wait_cancel(0.15)
        return bool(self._pose_fresh() and self._health_ok())

    def _risk_patrol_points(self):
        """v10.8.29: Risk-aware visibility set-cover + 2-opt TSP autonomous patrol.

        Computes minimal-travel vantage points achieving >=90% visibility coverage
        weighted by domestic hazard semantics, executes move_base legs with full
        safety gating, and performs active panoramic fire/fall scanning at each
        vantage point with real-time Flutter App status & alert reporting.
        """
        from patrol_route_planner import PatrolRoutePlanner
        budget = float(rospy.get_param('~cruise_max_seconds', 600.0))
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError('cruise_max_seconds 必须为有限正数')
        deadline = time.monotonic() + min(budget, 1800.0)
        if not self._wait_patrol_pose_and_health(deadline, max_wait=2.5):
            raise RuntimeError('巡航定位或激光健康失效，已停止')
        with self._grid_lock:
            grid = self._latest_grid
        if grid is None:
            raise RuntimeError('未收到有效 /map，无法巡航')

        pose = dict(self.robot_pose)
        sem_anchors = self._collect_semantic_anchors_map()
        planner = PatrolRoutePlanner(
            vis_range_m=getattr(self, 'patrol_vis_range_m', 2.6),
            target_coverage=getattr(self, 'patrol_target_coverage', 0.90),
            max_points=min(getattr(self, 'patrol_route_max_points', 12),
                           max(1, int(self.patrol_max_points))),
            strategy=str(rospy.get_param('~patrol_strategy', 'submodular_risk')),
            seed=int(rospy.get_param('~patrol_seed', 0)),
        )
        route, meta, reason = planner.plan_route(grid, pose, sem_anchors)
        if not route:
            rospy.logwarn('[巡航10829] 风险可视集覆盖规划无路线(%s)，回退基础空地巡航', reason)
            self._cruise_points()
            return

        total = len(route)
        self._patrol_alert_count = 0
        self._switch_detection_model('patrol')
        self._push_json({
            'type': 'patrol', 'state': 'ready', 'mode': 'risk_patrol',
            'total': total, 'index': 0,
            'coverage_pct': meta.get('coverage_pct', 0.0),
            'risk_coverage_pct': meta.get('risk_coverage_pct', 0.0),
            'route_length_m': meta.get('route_length_m', 0.0),
            'message': '风险感知巡航已规划 %d 个观测点（覆盖 %.0f%%，总长 %.1fm）' % (
                total, meta.get('coverage_pct', 0.0), meta.get('route_length_m', 0.0)),
        })
        rospy.loginfo('[巡航10829] 规划完成: %d 点, 可视覆盖=%.1f%%, 风险覆盖=%.1f%%, 路线=%.2fm',
                      total, meta.get('coverage_pct', 0.0),
                      meta.get('risk_coverage_pct', 0.0), meta.get('route_length_m', 0.0))

        reached = 0
        reached_wps = []
        failed = 0
        patrol_reloc_used = 0
        for idx, wp in enumerate(route):
            if self._cancelled():
                break
            if time.monotonic() >= deadline:
                break
            if not self._wait_patrol_pose_and_health(deadline, max_wait=2.5):
                if (patrol_reloc_used < 2 and self._health_ok()
                        and not self._pose_fresh()):
                    patrol_reloc_used += 1
                    rok, _ = self._try_midtask_relocalize('patrol')
                    if rok and self._wait_patrol_pose_and_health(deadline, max_wait=2.0):
                        pass
                    else:
                        rospy.logerr('[巡航10832] 巡航中止诊断: health=%s pose_fresh=%s diag=%s cov=%s',
                                     self._health_ok(), self._pose_fresh(),
                                     self._localization_diagnostic(), self.pose_cov)
                        raise RuntimeError('巡航定位或激光健康失效，已停止')
                else:
                    rospy.logerr('[巡航10832] 巡航中止诊断: health=%s pose_fresh=%s diag=%s cov=%s',
                                 self._health_ok(), self._pose_fresh(),
                                 self._localization_diagnostic(), self.pose_cov)
                    raise RuntimeError('巡航定位或激光健康失效，已停止')
            label = wp.get('label', '巡航点%d' % (idx + 1))
            self._push_json({
                'type': 'patrol', 'state': 'navigating', 'mode': 'risk_patrol',
                'index': idx + 1, 'total': total, 'target': label,
                'x': wp['x'], 'y': wp['y'],
                'message': '前往「%s」（%d/%d）' % (label, idx + 1, total),
            })
            ok, detail = self._send_goal_and_wait(
                wp['x'], wp['y'], wp['yaw'],
                timeout=min(self.nav_goal_timeout, max(0.01, deadline - time.monotonic())))
            if (not ok and not self._cancelled() and patrol_reloc_used < 2
                    and self._health_ok() and not self._pose_fresh()):
                patrol_reloc_used += 1
                rok, _ = self._try_midtask_relocalize('patrol')
                if rok and not self._cancelled() and time.monotonic() < deadline:
                    ok, detail = self._send_goal_and_wait(
                        wp['x'], wp['y'], wp['yaw'],
                        timeout=min(self.nav_goal_timeout, max(0.01, deadline - time.monotonic())))
            if self._cancelled():
                break
            if ok and (not self._pose_fresh() or self._pose_dist_to(wp['x'], wp['y']) > 0.45):
                ok, detail = False, '定位证据未确认到达观测点'
            if ok:
                reached += 1
                reached_wps.append(wp)
                self.cmd_vel_pub.publish(Twist())
                self._push_json({
                    'type': 'patrol', 'state': 'scanning', 'mode': 'risk_patrol',
                    'index': idx + 1, 'total': total, 'target': label,
                    'message': '在「%s」全景安防检测（火灾/烟雾/跌倒）' % label,
                })
                self._patrol_active_scan(self.patrol_dwell, deadline,
                                         spin_safe=wp.get('spin_safe', True))
            else:
                failed += 1
                self._push_json({
                    'type': 'patrol', 'state': 'point_failed', 'mode': 'risk_patrol',
                    'index': idx + 1, 'total': total, 'target': label,
                    'message': '跳过「%s」：%s' % (label, detail),
                })

        unattempted = max(0, total - reached - failed)
        exec_cov = planner.evaluate_route_coverage(grid, pose, reached_wps, semantic_objects=sem_anchors)
        if self._cancelled():
            state = 'error' if self._nav_blocked.is_set() else 'stopped'
            msg = self._blocked_reason or '巡航已停止'
        elif reached == total and total > 0:
            state = 'completed'
            msg = '本轮巡航全部完成：到达 %d/%d 点，告警 %d 次' % (
                reached, total, self._patrol_alert_count)
        elif reached > 0:
            state = 'partial'
            msg = '本轮巡航部分完成：到达 %d/%d 点（失败 %d，未尝试 %d），告警 %d 次' % (
                reached, total, failed, unattempted, self._patrol_alert_count)
        else:
            state = 'error'
            msg = '巡航未成功到达任何观测点（失败 %d/%d，未尝试 %d）' % (failed, total, unattempted)
        self._push_json({
            'type': 'patrol', 'state': state, 'mode': 'risk_patrol',
            'index': reached + failed, 'total': total,
            'reached': reached, 'failed': failed, 'unattempted': unattempted,
            'full_route_completed': bool(reached == total and total > 0),
            'alerts_detected': int(self._patrol_alert_count),
            'planned_coverage_pct': meta.get('coverage_pct', 0.0),
            'planned_risk_coverage_pct': meta.get('risk_coverage_pct', 0.0),
            'executed_coverage_pct': exec_cov.get('executed_coverage_pct', 0.0),
            'executed_risk_coverage_pct': exec_cov.get('executed_risk_coverage_pct', 0.0),
            'executed_coverage_basis': 'reached_waypoints_360_los_theoretical',
            'coverage_pct': exec_cov.get('executed_coverage_pct', 0.0),
            'route_length_m': meta.get('route_length_m', 0.0),
            'message': msg,
        })

    def _cruise_points(self):
        """v10.8: autonomous map patrol; no semantic objects are required."""
        from cruise_planner import CruisePlanner
        from task_progress import Coverage
        planner = CruisePlanner()
        self._coverage = Coverage()
        excluded = []
        reached = failed = 0
        # Bounded parameters prevent malformed configuration creating endless runs.
        limit = max(1, min(256, int(self.patrol_max_points)))
        budget = float(rospy.get_param('~cruise_max_seconds', 600.0))
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError('cruise_max_seconds 必须为有限正数')
        deadline = time.monotonic() + min(budget, 1800.0)
        self._switch_detection_model('patrol')
        self._push_json({'type': 'patrol', 'state': 'ready', 'mode': 'cruise',
                         'total': limit, 'message': '开始空地自主巡航，最多 %d 点' % limit})
        reason = '达到本轮点位上限'
        while reached+failed < limit:
            index = reached+failed
            if self._cancelled():
                break
            if time.monotonic() >= deadline:
                reason = '达到本轮巡航时限'
                break
            if not self._pose_fresh() or not self._health_ok():
                raise RuntimeError('巡航定位或激光健康失效，已停止')
            with self._grid_lock:
                grid = self._latest_grid
            if grid is None:
                raise RuntimeError('未收到有效 /map，无法巡航')
            pose = dict(self.robot_pose)
            self._coverage.observe(pose['x'],pose['y'])
            # Failed points cool down; successful points remain eligible for lap 2.
            excluded = [p for p in excluded if p.get('retry_after',0)>time.monotonic()]
            point, reason = planner.next_point(grid, pose, excluded, coverage=self._coverage)
            if point is None:
                if excluded and not self._coverage.stats()['complete']:
                    self._wait_cancel(.5)
                    continue
                if index == 0:
                    self._push_json({'type': 'patrol', 'state': 'no_points', 'message': reason})
                    return
                break
            excluded.append(point)
            self._push_json({'type': 'patrol', 'state': 'navigating', 'mode': 'cruise',
                             'index': index+1, 'total': limit, 'target': '空地巡航点%d' % (index+1),
                             'x': point['x'], 'y': point['y'],
                             'message': '前往空地巡航点%d' % (index+1)})
            ok, detail = self._send_goal_and_wait(point['x'], point['y'], point['yaw'],
                timeout=min(self.nav_goal_timeout, max(.01, deadline-time.monotonic())))
            if self._cancelled():
                break
            if ok and (not self._pose_fresh() or self._pose_dist_to(point['x'], point['y']) > .30):
                ok, detail = False, '定位证据未确认到达巡航点'
            if ok:
                reached += 1
                self._coverage.observe(self.robot_pose['x'],self.robot_pose['y'])
                if point in excluded: excluded.remove(point)
                self.cmd_vel_pub.publish(Twist())
                self._push_json({'type': 'patrol', 'state': 'scanning', 'index': index+1,
                                 'total': limit, 'message': '到达空地巡航点，停留检测'})
                dwell_end = min(deadline, time.monotonic() + self.patrol_dwell)
                while time.monotonic() < dwell_end and not self._cancelled():
                    self._wait_cancel(.1)
            else:
                failed += 1
                point['retry_after'] = time.monotonic()+20.
                self._push_json({'type': 'patrol', 'state': 'point_failed', 'index': index+1,
                                 'total': limit, 'message': '跳过巡航点：' + detail})
            reason = '达到本轮点位上限'
        if self._cancelled():
            state = 'error' if self._nav_blocked.is_set() else 'stopped'
            reason = self._blocked_reason or '巡航已停止'
        else:
            state = 'completed' if self._coverage.stats()['complete'] else 'error'
            if state != 'completed': reason = '两遍覆盖不足：'+str(self._coverage.stats())
        self._push_json({'type': 'patrol', 'state': state, 'mode': 'cruise',
                         'total': reached+failed, 'reached': reached, 'failed': failed,
                         'coverage': self._coverage.stats(),
                         'message': '巡航结束：到达%d，失败%d；%s' % (reached, failed, reason)})

    def _patrol_points_legacy(self, points, total):
        """v10.5 旧栈巡检（dock_mode=='map'）：每点 move_base 到物体前0.3m + 被动视觉/激光双确认。"""
        for i, p in enumerate(points):
            if self.patrol_stop_event.is_set():
                break
            self._nav_blocked.clear()
            self._push_json({"type": "patrol", "state": "navigating",
                             "index": i + 1, "total": total, "target": p['label'],
                             "x": round(p['x'], 2), "y": round(p['y'], 2),
                             "message": "前往 %s（%d/%d）" % (p['label'], i + 1, total)})
            # 巡检点均为家具物体：统一在物体前 30cm 停靠、朝向对准物体
            plabel = p['label']
            px, py = float(p['x']), float(p['y'])
            pentry = p.get('entry') or {'last_seen_pose': p.get('last_seen_pose')}
            gx, gy, gyaw = self._approach_pose(px, py, pentry)
            ok, msg = self._send_goal_and_wait(gx, gy, gyaw)
            if self.patrol_stop_event.is_set():
                break
            # v10.1：巡检物体点与单次导航一样必须通过视觉+激光双确认，否则不谎报到达
            point_arrived = False
            if not ok and msg == "BLOCKED":
                msg = "通道被堵，多次自动脱困仍无法通过"
            detail = msg or "导航失败"
            if ok:
                # 第一步：坐标粗筛仅作前置（非终判）
                coarse_ok, coarse_detail = self._verify_object_arrival(px, py)
                if not coarse_ok:
                    rospy.logerr("[巡检-v10] %s 坐标粗筛未通过：%s", plabel, coarse_detail)
                    detail = coarse_detail
                else:
                    # 第二步：视觉+激光双确认状态机（看不到该物体绝不谎报到达）
                    point_arrived, vmsg, need_retry = self._vision_laser_arrival_verify(
                        plabel, px, py, pentry)
                    detail = vmsg
                    if (not point_arrived) and need_retry and not self.patrol_stop_event.is_set():
                        # 一次轻量重试：刷新定位->重算停靠点->重导航->再确认（不盲退、不整圈重定位）
                        rospy.logwarn("[巡检-v10] %s 视觉确认未过，刷新后重试一次…", plabel)
                        self._request_nomotion_update(times=4)
                        gx2, gy2, gyaw2 = self._approach_pose(px, py, pentry)
                        ok2, m2 = self._send_goal_and_wait(gx2, gy2, gyaw2)
                        if ok2 and not self.patrol_stop_event.is_set():
                            point_arrived, vmsg2, _ = self._vision_laser_arrival_verify(
                                plabel, px, py, pentry)
                            detail = vmsg2 if point_arrived else ("重试仍未确认：%s" % vmsg2)
                        else:
                            detail = ("通道被堵，多次脱困仍无法靠近" if m2 == "BLOCKED"
                                      else "重试导航失败：%s" % m2)
            if self.patrol_stop_event.is_set():
                break
            if point_arrived:
                # 双确认通过才停留；_vision_laser_arrival_verify 退出时已把检测模型切回 patrol
                self._push_json({"type": "patrol", "state": "scanning",
                                 "index": i + 1, "total": total, "target": plabel,
                                 "message": "到达 %s，停留检测中" % plabel})
                dwell_end = time.time() + self.patrol_dwell
                while time.time() < dwell_end:
                    if self.patrol_stop_event.is_set():
                        break
                    time.sleep(0.1)
            else:
                rospy.logerr("[巡检-v10] %s 未通过视觉+激光确认，跳过：%s", plabel, detail)
                self._push_json({"type": "patrol", "state": "point_failed",
                                 "index": i + 1, "total": total, "target": plabel,
                                 "message": "%s 未确认到达，跳过（%s）" % (plabel, detail)})
        self.patrol_active = False
        if self.patrol_stop_event.is_set():
            self._push_json({"type": "patrol", "state": "stopped"})
        else:
            self._push_json({"type": "patrol", "state": "completed", "total": total,
                             "message": "本轮巡检完成，共 %d 个点位" % total})

    def _patrol_points_vision(self, points, total):
        """v10.6 视觉主导巡检：每点 粗到附近(途中看到随时切伺服)->dock 对接->
        成功才停留检测(切 patrol 火灾/摔倒)->恢复 mapping 去下一点；失败点跳过继续，最后汇总。"""
        ok_cnt = 0
        for i, p in enumerate(points):
            if self.patrol_stop_event.is_set():
                break
            self._nav_blocked.clear()
            plabel = p['label']
            px, py = float(p['x']), float(p['y'])
            pentry = p.get('entry') or {'last_seen_pose': p.get('last_seen_pose')}
            target_cats = self._target_categories(plabel)
            self._push_json({"type": "patrol", "state": "navigating",
                             "index": i + 1, "total": total, "target": plabel,
                             "x": round(px, 2), "y": round(py, 2),
                             "message": "粗导航靠近 %s（%d/%d），途中看到即对接"
                                         % (plabel, i + 1, total)})
            # 该点搜索/对接全程 'mapping'(仅 COCO) + 激进检测（模型纪律：search/coarse/dock 恒 mapping）
            self._switch_detection_model(model_for_stage('search', self.dock_mode))
            self._set_detection_runtime(True)
            docked = False
            detail = ""
            try:
                self._dock_map_target = (px, py)
                self._dock_map_uid = pentry.get('instance_uid')
                status, msg = self._navigate_object_region(px, py, pentry, target_cats)
                if status == "BLOCKED":
                    d_now = self._pose_dist_to(px, py)
                    if not coarse_close_enough(False, d_now, self.coarse_reached_radius):
                        status = "FAILED"
                        detail = "通道被堵且未靠近到%.1fm内" % self.coarse_reached_radius
                near = (status in ("ARRIVED", "HANDOFF") or
                        (not self._cancelled() and self._pose_fresh() and self._health_ok() and
                         self._pose_dist_to(px, py) <= self.coarse_reached_radius))
                if near:
                    docked, detail = self._visual_servo_dock(plabel, target_cats)
                    if not docked:
                        # 丢失 -> 有界环视再对接一次（SPEC §5.4）
                        found_b, _ = self._bounded_visual_search(target_cats)
                        if found_b:
                            docked, detail = self._visual_servo_dock(plabel, target_cats)
                else:
                    detail = msg or "粗导航未靠近目标"
            finally:
                self._dock_map_target = self._dock_map_uid = None
                self._set_detection_runtime(False)
            if self.patrol_stop_event.is_set():
                break
            if docked:
                ok_cnt += 1
                # 停留检测阶段才切 patrol（火灾+摔倒）；停留结束立刻回 mapping 去下一点
                self._switch_detection_model(model_for_stage('dwell', self.dock_mode))
                self._push_json({"type": "patrol", "state": "scanning",
                                 "index": i + 1, "total": total, "target": plabel,
                                 "message": "视觉对接 %s 成功，停留检测(火灾/摔倒)中" % plabel})
                dwell_end = time.time() + self.patrol_dwell
                while time.time() < dwell_end:
                    if self.patrol_stop_event.is_set():
                        break
                    time.sleep(0.1)
                self._switch_detection_model(model_for_stage('search', self.dock_mode))
            else:
                rospy.logerr("[巡检-v10.6] %s 视觉对接失败，跳过：%s", plabel, detail)
                self._push_json({"type": "patrol", "state": "point_failed",
                                 "index": i + 1, "total": total, "target": plabel,
                                 "message": "%s 粗导航/视觉对接失败，跳过（%s）" % (plabel, detail)})
        self.patrol_active = False
        if self.patrol_stop_event.is_set():
            self._push_json({"type": "patrol", "state": "stopped"})
        else:
            self._push_json({"type": "patrol", "state": "completed", "total": total,
                             "message": "本轮巡检完成：成功对接 %d/%d 个点位" % (ok_cnt, total)})

    # ================================================================
    # 指令分发
    # ================================================================
    def handle_command(self, cmd):
        rospy.loginfo("收到指令: %s", json.dumps(cmd, ensure_ascii=False))
        cmd_type = cmd.get('type', '')
        action = cmd.get('action', '')

        # ---------- 物体/区域导航 ----------
        if cmd_type == 'nav':
            if action == 'goto':
                target = cmd.get('target_id', cmd.get('target', ''))
                if target:
                    self.goto_target(unicode_safe(target))
            elif action == 'stop':
                self.stop_patrol()
                self._push_json({"type": "nav", "state": "stopped", "message": "导航已取消"})
            elif action == 'status':
                self._push_task_snapshot('nav')
            return

        # ---------- 语义巡检 ----------
        if cmd_type == 'patrol':
            if action == 'start':
                self.start_patrol(cmd.get('mode'))
            elif action == 'stop':
                self.stop_patrol()
            elif action == 'status':
                self._push_task_snapshot('patrol')
            return

        # ---------- 定时巡检调度 (v10.8.29 车端持久化定时巡检) ----------
        if cmd_type == 'schedule':
            sched = getattr(self, 'patrol_scheduler', None)
            if sched is None:
                self._push_json({'type': 'schedule', 'state': 'error',
                                 'message': '定时巡检模块不可用'})
                return
            if action in ('set', 'start', 'enable'):
                try:
                    snap = sched.configure(
                        enabled=bool(cmd.get('enabled', True)),
                        interval_sec=float(cmd.get('interval_sec', 0.0) or 0.0),
                        interval_hours=float(cmd.get('interval_hours', 0.0) or 0.0),
                        times=cmd.get('times'),
                        mode=cmd.get('mode', 'risk_patrol'),
                    )
                    self._push_json(dict({'type': 'schedule', 'message': '定时巡检已设置'}, **snap))
                except (TypeError, ValueError) as exc:
                    self._push_json({'type': 'schedule', 'state': 'error', 'message': str(exc)})
            elif action in ('clear', 'disable', 'stop'):
                snap = sched.disable()
                self._push_json(dict({'type': 'schedule', 'message': '定时巡检已关闭'}, **snap))
            elif action == 'status':
                snap = sched.snapshot()
                self._push_json(dict({'type': 'schedule'}, **snap))
            else:
                self._push_json({'type': 'schedule', 'state': 'error',
                                 'message': '未知 schedule 动作: %s' % action})
            return

        # ---------- 手动遥控（接管优先：取消自动导航/巡检）----------
        if cmd_type == 'motion':
            if action == 'stop':
                self.stop_motion()
                return
            try:
                distance = float(cmd.get('distance', 0.5))
                speed = float(cmd.get('speed', self.linear_speed))
                angle = float(cmd.get('angle', 90))
            except (TypeError, ValueError, OverflowError):
                self.stop_motion()
                self._push_json({"type": "motion", "state": "rejected",
                                 "message": "运动参数必须是有限数值"})
                return
            if not all(math.isfinite(v) for v in (distance, speed, angle)):
                self.stop_motion()
                self._push_json({"type": "motion", "state": "rejected",
                                 "message": "运动参数含 NaN/Inf，已拒绝"})
                return
            # v10.7.0：零速会除零，负速度配正距离会产生负时长（旧实现直接变成无限运动）。
            # v10.7.1：APP 速度滑杆上限是 0.5 m/s（AppSettings.maxSpeed），
            # 旧校验却只接受 <=0.20，用户把滑杆拉到 0.3 就每条手动指令都被拒——
            # 表现正是"APP 连上了但发指令没反应"。这里放宽到 APP 量程，实际速度
            # 仍由 publish_velocity 与安全闸双重裁到 0.20 m/s。
            if speed <= 0.0 or speed > 0.50:
                self.stop_motion()
                self._push_json({"type": "motion", "state": "rejected",
                                 "message": "速度必须在 (0, 0.50] m/s（实际执行会被限到 0.20）"})
                return
            if action in ('left', 'right') and not (0.0 < abs(angle) <= 360.0):
                self.stop_motion()
                self._push_json({"type": "motion", "state": "rejected",
                                 "message": "转角必须在 (0, 360] 度"})
                return
            # APP 距离输入范围 0.1~10m；超过 10m 视为非法，不再用 5m 卡死用户设置。
            if action in ('forward', 'backward') and abs(distance) > 10.0:
                self.stop_motion()
                self._push_json({"type": "motion", "state": "rejected",
                                 "message": "单次手动位移不得超过 10m"})
                return
            self.patrol_stop_event.set()
            self.patrol_active = False
            self._cancel_goals()
            if action in ('forward', 'backward'):
                # distance<=0 表示"连续"：由 lease(manual_command_timeout) 兜底，必须有新指令续期。
                # v10.7.1：按"实际生效速度"算时长。APP 允许 0.5 m/s，但执行被限到
                # 0.20；若仍用 0.5 算时长，命令 1m 只会走 0.4m，用户会以为"指令没生效"。
                effective = min(max(speed, 0.01), 0.20)
                duration = 0 if distance <= 0 else abs(distance) / effective
                if action == 'forward':
                    self.start_motion(speed, 0.0, duration, source='manual')
                else:
                    rospy.loginfo("[手动控制] 后退 %.2fm @%.2f（安全闸限速0.15）", abs(distance), speed)
                    self.start_motion(-abs(speed), 0.0, duration, source='manual')
            elif action == 'left':
                self.start_motion(0.0, self.angular_speed,
                                  math.radians(abs(angle)) / self.angular_speed, source='manual')
            elif action == 'right':
                self.start_motion(0.0, -self.angular_speed,
                                  math.radians(abs(angle)) / self.angular_speed, source='manual')
            else:
                rospy.logwarn("未知运动动作: %s", action)
            return

        # ---------- 自动建图（start 走有界准入；stop/finish 都丢后台线程收尾）----------
        if cmd_type == 'explore' or cmd_type == 'mapping':
            if action == 'start':
                self._admit_task('mapping', self._mapping_task_worker)
            elif action in ('stop', 'finish', 'save'):
                proc = self.mapping_proc
                if proc is None:
                    self._push_task_snapshot('mapping')
                else:
                    threading.Thread(target=self._request_finish_mapping, args=(None, proc), daemon=True).start()
            elif action == 'status':
                self._push_task_snapshot('mapping')
            return

        # ---------- 系统级 ----------
        if cmd_type == 'system':
            if action == 'start':
                # 兼容旧 APP：系统启动 = 开始自动巡检
                self.start_patrol()
            elif action == 'stop':
                rospy.loginfo("系统停止：急停并结束巡检/导航")
                self.stop_patrol()
                self.stop_motion()
            return

        rospy.logwarn("不支持的指令: %s", cmd)

    # ================================================================
    # 推送 / 状态回调
    # ================================================================
    @staticmethod
    def _json_safe(value):
        """把 NaN/Inf 转成 null，保证发出去的永远是合法 JSON。

        v10.7.1 修正（实车 2026-10-27 APP 收不到状态）：
        心跳里的 scan_age / det_age 在"还没有雷达帧/检测帧"时是 inf，
        而 json.dumps 默认会写成裸 `Infinity`。Dart 的 jsonDecode 遇到
        Infinity 直接抛 FormatException，APP 端每条心跳都解析失败，
        于是界面永远停在"未连接/无状态"，指令也拿不到任何反馈。
        """
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        if isinstance(value, dict):
            return {k: TcpControlServer._json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [TcpControlServer._json_safe(v) for v in value]
        return value

    def _push_json(self, data):
        # Store task state even offline; reconnect must not invent idle/completed.
        with self.send_lock:
            kind = data.get('type')
            if kind in ('mapping', 'nav', 'patrol') and data.get('state') not in ('busy', 'rejected'):
                self._task_snapshots[kind] = self._json_safe(dict(data))
            if not self.client_socket:
                return
            try:
                payload = json.dumps(self._json_safe(data), ensure_ascii=False,
                                     allow_nan=False).encode('utf-8')
                self.client_socket.sendall(struct.pack('!I', len(payload)) + payload)
            except Exception as e:
                rospy.logwarn_throttle(5, "推送失败: %s", str(e))

    def _push_task_snapshot(self, kind):
        with self.send_lock:
            snapshot = dict(self._task_snapshots.get(kind, {'type': kind, 'state': 'idle'}))
            self._push_json(snapshot)

    def _control_disconnected(self):
        # Autonomous tasks belong to the robot, not to a TCP session.
        # A lost manual-control session must still revoke its renewable velocity lease.
        with self._task_lock:
            owner = self._task_active
            autonomous = (owner is not None and owner['kind'] in ('mapping', 'nav', 'patrol')
                          and not owner['cancel'].is_set() and not self._permit_stopped)
            if autonomous:
                rospy.logwarn('[任务1088] APP断线，保留自主任务 %s；车端避障和停止指令仍有效', owner['id'])
                return
            self.stop_motion()

    def _amcl_pose_cb(self, msg):
        try:
            stamp = float(msg.header.stamp.to_sec())
            age = self._ros_seconds() - stamp
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            cov = msg.pose.covariance
            vals = (p.x, p.y, q.x, q.y, q.z, q.w, cov[0], cov[7], cov[35])
            if (msg.header.frame_id.lstrip('/') != 'map' or stamp <= 0 or
                    not -.05 <= age <= 1.5 or not all(math.isfinite(v) for v in vals) or
                    any(cov[i] < 0 for i in (0, 7, 35))):
                return
            norm = math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w)
            if abs(norm-1.) > .05:
                return
            if stamp <= getattr(self, '_amcl_stamp', 0.):
                return  # replayed packets must not renew freshness
            yaw = math.atan2(2.*(q.w*q.z+q.x*q.y), 1.-2.*(q.y*q.y+q.z*q.z))
            self.robot_pose = {'x': float(p.x), 'y': float(p.y), 'yaw': yaw}
            self.pose_cov = {'xx': float(cov[0]), 'yy': float(cov[7]), 'aa': float(cov[35])}
            self._amcl_stamp = stamp
            self._pose_received = time.monotonic()
        except (AttributeError, TypeError, ValueError, IndexError):
            return

    def _status_cb(self, msg):
        try:
            self.battery = float(msg.battery_voltage)
        except Exception:
            pass

    def _limo_status_cb(self, msg):
        for attr in ('battery_voltage', 'voltage', 'bat_voltage'):
            if hasattr(msg, attr):
                try:
                    self.battery = float(getattr(msg, attr))
                    return
                except Exception:
                    pass

    def _alert_cb(self, msg):
        names = {0: "fall", 1: "fire", 2: "smoke", 3: "water_leak",
                 4: "intruder", 5: "low_battery", 6: "robot_stuck"}
        name = names.get(msg.alert_type, "unknown")
        self._last_alert_mono = time.monotonic()
        if self.patrol_active:
            self._patrol_alert_count = getattr(self, '_patrol_alert_count', 0) + 1
        rospy.logwarn("告警! %s conf=%.2f", name, msg.confidence)
        self._push_json({
            "type": "alert",
            "alert_name": name,
            "alert_type": int(msg.alert_type),
            "confidence": round(float(msg.confidence), 3),
            "description": msg.description,
            "pose": dict(self.robot_pose),
            "patrol_active": bool(self.patrol_active),
        })

    def _schedule_tick(self):
        sched = getattr(self, 'patrol_scheduler', None)
        if sched is None or not sched.enabled:
            return
        due, reason = sched.check_due()
        if not due:
            return
        with self._task_lock:
            busy = (self._task_active is not None or self.patrol_active
                    or self.nav_busy or self.mapping_state in ('starting', 'mapping'))
        if busy:
            sched.mark_triggered(reason=reason, skipped_busy=True)
            rospy.loginfo("[定时巡检] 到点(%s)但小车忙，跳过本次", reason)
            self._push_json({'type': 'schedule', 'state': 'skipped_busy',
                             'reason': reason, 'message': '小车正忙，跳过本次定时巡检'})
            return
        sched.mark_triggered(reason=reason, skipped_busy=False)
        rospy.loginfo("[定时巡检] 到点(%s)，自动启动模式=%s", reason, sched.mode)
        self._push_json({'type': 'schedule', 'state': 'triggered', 'mode': sched.mode,
                         'reason': reason, 'message': '定时巡检已自动触发'})
        self.start_patrol(sched.mode)

    def _heartbeat(self, event):
        if not self.enable_status_push:
            return
        if self.patrol_active:
            mode = "patrolling"
        elif self.nav_busy:
            mode = "navigating"
        elif self.mapping_state in ("starting", "mapping"):
            mode = "mapping"
        else:
            mode = "idle"
        with self._task_lock:
            owner = self._task_active
            health = self._health
            payload = {"type": "status", "mode": mode, "battery": round(self.battery, 2),
                       "mapping_state": self.mapping_state,
                       "progress": round(self.mapping_progress, 2),
                       "pose": self.robot_pose,
                       # v10.7.0 诊断：排查"为什么不动/为什么说没数据"时不必再猜
                       "version": BRIDGE_VERSION,
                       "task_id": owner['id'] if owner else None,
                       "permit": "stop" if self._permit_stopped else "resume",
                       "safety_healthy": bool(health and health.get('healthy')),
                       "safety_status": (health or {}).get('status'),
                       "safety_reason": (health or {}).get('reason') or
                                         ('' if self._health_ok() else self._health_failure_reason()),
                       "safety": dict(health or {}),
                       "hotfix": BRIDGE_VERSION,
                       "front_clear": (health or {}).get('front_clear'),
                       "spin_clear": (health or {}).get('spin_clear'),
                       "scan_age": self._scan_age(),
                       "det_age": (self._frame_age(self._yolo_history[-1][0])
                                   if self._yolo_history else None),
                       "data_reason": self._data_reason,
                       "blocked_reason": self._blocked_reason,
                       "semantic_reason": self._semantic_reason}
        self._push_json(payload)
        self._schedule_tick()

    # ================================================================
    # 建图子进程（拉起 / 看门 / 收尾保存）
    # ================================================================
    def _push_mapping_state(self, state, **extra):
        self.mapping_state = state
        msg = {"type": "mapping", "state": state, "progress": self.mapping_progress}
        msg.update(extra)
        self._push_json(msg)

    def _mapping_task_worker(self):
        """v10.7.0：建图任务占用任务槽直到建图子进程退出/被取消。

        旧实现 spawn 后立刻返回，用户紧接 stop 会落到一个"没有 owner"的状态；
        新任务也可能在建图仍在跑时被准入。这里把生命周期显式绑定到 mapping_proc。
        """
        if not self._start_mapping():
            return
        while not rospy.is_shutdown():
            if self._cancelled():
                self._fail_mapping('建图任务被取消，未完成两遍覆盖；没有自动保存为完整地图')
                break
            proc = self.mapping_proc
            if proc is None or proc.poll() is not None:
                break
            self._wait_cancel(0.5)
        # Teardown also writes map metadata and the last App state after roslaunch exits.
        while not rospy.is_shutdown() and not self._mapping_done.wait(.2):
            pass

    def _start_mapping(self):
        # v10.7.0：与 _start_nav 共用同一把生命周期锁。
        # 否则"建图启动(先拿 mapping_lock 再停 nav)"与"导航启动(先拿 nav_lock_proc
        # 再收尾建图)"的加锁顺序相反，并发时会互相等待。
        with self._lifecycle_lock:
            return self._start_mapping_locked()

    def _start_mapping_locked(self):
        with self.mapping_lock:
            if not self._mapping_done.is_set() or (self.mapping_proc is not None and self.mapping_proc.poll() is None):
                self._push_mapping_state(self.mapping_state, message="建图已在运行")
                return False
            # 准入已确保没有旧任务；不得在这里给本轮建图设置全局停止标志。
            # 原代码 set 后立即 _cancelled()，导致每次建图都把自己取消。
            self.patrol_active = False
            self._cancel_goals()
            if self.nav_proc is not None:
                # v10.7.0：旧实现只丢一个后台 stop 线程再 sleep 2s，而 _stop_nav 可能等 10+5s，
                # 于是建图栈与导航栈会短暂并存（双 TF / 抢底盘）。现在同步等待并校验退出。
                rospy.loginfo("[建图] 先关闭导航栈再启动建图…")
                self._stop_nav()
                if self.nav_proc is not None and self.nav_proc.poll() is None:
                    msg = "导航栈未能退出，已拒绝启动建图（避免双栈并存）"
                    rospy.logerr("[建图] %s", msg)
                    self._push_mapping_state('error', message=msg)
                    return False
            if self._cancelled():
                self._push_mapping_state('idle', message="建图已被取消")
                return False
            # 建图用家居模型；复用常驻桥的 detection_server（同一摄像头/8888/8890），子栈不重复起检测
            try:
                self.model_set_pub.publish(String(data='mapping'))
            except Exception:
                pass
            bash = self._ros_bash_prefix()
            # v10.0 按 slam_type 选择建图 launch：
            #   cartographer -> bridge_mapping.launch（默认，TEB 规划）
            #   karto        -> bridge_mapping_karto.launch
            #   gmapping     -> bridge_mapping_gmapping.launch（应急回滚；若该 launch 未提供，
            #                  请回退旧 bridge_mapping.launch 并确认其内部 slam:=gmapping）
            if self.slam_type == 'rtabmap':
                map_launch = 'bridge_mapping_rtab.launch'
            elif self.slam_type == 'karto':
                map_launch = 'bridge_mapping_karto.launch'
            elif self.slam_type == 'gmapping':
                map_launch = 'bridge_mapping_gmapping.launch'
                rospy.logwarn("[建图] 使用 gmapping 应急回滚 launch=%s", map_launch)
            elif self.slam_type == 'cartographer':
                map_launch = self.mapping_launch_file   # bridge_mapping.launch
            else:
                map_launch = self.mapping_launch_file   # bridge_mapping.launch
                rospy.logwarn("[建图] 未知 SLAM=%s，回退 cartographer", self.slam_type)
            rospy.loginfo("[建图-v10] SLAM=%s 拉起 launch=%s", self.slam_type, map_launch)
            self._two_pass_explorer = map_launch in ('bridge_mapping.launch', 'bridge_mapping_rtab.launch',
                                                   'bridge_mapping_gmapping.launch', 'bridge_mapping_karto.launch')
            bash += "exec roslaunch limo_home_guard %s" % map_launch
            # 记录建图前栅格图修改时间，收尾时据此判断本次是否真的落了新图
            try:
                self._semantic_mtime_at_start = os.stat(self.semantic_map_path).st_mtime_ns
            except OSError:
                self._semantic_mtime_at_start = None
            self._grid_before_save = self._grid_file_versions()
            self._other_map_files_at_start = self._other_map_file_versions()
            # 新一次建图：复位收尾去重门
            with self._finish_gate_lock:
                self.mapping_finishing = False
            rospy.loginfo("APP 触发建图，拉起子进程")
            try:
                try:
                    os.makedirs(os.path.dirname(self.mapping_log), exist_ok=True)
                    self._mapping_logf = open(self.mapping_log, 'a')
                    self._mapping_logf.write("\n========== 新建立图会话 %s ==========\n"
                                             % time.strftime("%Y-%m-%d %H:%M:%S"))
                    out = self._mapping_logf
                except Exception:
                    out = subprocess.DEVNULL
                self.mapping_proc = subprocess.Popen(
                    ['/bin/bash', '-lc', bash], preexec_fn=os.setsid,
                    stdout=out, stderr=subprocess.STDOUT)
                self._mapping_done.clear()
            except Exception as e:
                if self._mapping_logf:
                    self._mapping_logf.close()
                    self._mapping_logf = None
                self._push_mapping_state('error', message=str(e))
                return False
            proc = self.mapping_proc
            self.mapping_progress = 0.0
            self._push_mapping_state('starting', message="正在启动建图…")
        threading.Thread(target=self._watch_mapping, args=(proc,), daemon=True).start()
        return True

    def _watch_mapping(self, proc):
        rc = proc.wait()
        rospy.loginfo("建图子进程退出 code=%s", rc)
        with self.mapping_lock, self._finish_gate_lock:
            if self.mapping_proc is not proc:
                return
            if self._mapping_cleanup_pending is proc:
                self._close_mapping_session('收尾超时后建图进程退出，地图未验证')
                return
            if self.mapping_finishing:
                return
            try:
                self._push_mapping_state('error', message="建图进程异常退出(code=%s)" % rc)
            finally:
                self._close_mapping_session('建图进程异常退出，地图未验证')

    def _close_mapping_session(self, invalid_reason=None):
        """Caller holds mapping_lock; release admission after terminal state and log close."""
        try:
            if invalid_reason:
                self._invalidate_changed_map(invalid_reason)
            if self._mapping_logf:
                self._mapping_logf.close()
        finally:
            self._mapping_logf = self.mapping_proc = self._mapping_cleanup_pending = None
            self._mapping_done.set()

    def _other_map_file_versions(self):
        return self._map_file_versions((self.mapping_origin_path, self.semantic_map_path,
                                        self.grid_map_prefix + '.pbstream'))

    def _grid_file_versions(self):
        return self._map_file_versions((self.grid_map_prefix + '.pgm', self.grid_map_prefix + '.yaml'))

    @staticmethod
    def _map_file_versions(paths):
        versions = []
        for path in paths:
            try:
                stat = os.stat(path)
                versions.append((stat.st_mtime_ns, stat.st_size) if stat.st_size > 0 else None)
            except OSError:
                versions.append(None)
        return tuple(versions)

    def _grid_map_updated(self):
        before = self._grid_before_save
        return all(new is not None and new != old for old, new in zip(before, self._grid_file_versions()))

    def _bridge_save_gridmap(self):
        """桥直接调用 map_saver 兜底存栅格图（必须在关闭建图子进程前、gmapping 仍在发布 /map 时调用）。"""
        try:
            out_dir = os.path.dirname(self.grid_map_prefix)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            bash = self._ros_bash_prefix()
            bash += "exec rosrun map_server map_saver -f %s" % self.grid_map_prefix
            rospy.loginfo("桥兜底存图: rosrun map_server map_saver -f %s", self.grid_map_prefix)
            subprocess.run(['/bin/bash', '-lc', bash],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True, timeout=30)
            if self._grid_map_updated():
                rospy.loginfo("桥兜底存图成功: %s.pgm/.yaml", self.grid_map_prefix)
                return True
            rospy.logerr("桥兜底存图后仍未找到栅格图文件")
            return False
        except Exception as e:
            rospy.logerr("桥兜底存图失败: %s", str(e))
            return False

    def _bridge_save_pbstream(self):
        """v10.5：cartographer 建图收尾把位姿图状态存成 home_map.pbstream（纯定位加载用）。
        必须在 cartographer_node 仍存活时调用：先 /finish_trajectory(0) 再 /write_state。
        带超时与重试；失败仅显著 warn，不阻断 pgm/yaml 建图，但 LOCALIZATION=cartographer 将不可用。"""
        pbstream = self.grid_map_prefix + '.pbstream'
        if _FinishTraj is None or _WriteState is None:
            rospy.logwarn("[建图-v10.5] 未安装 cartographer_ros_msgs，未保存 pbstream；"
                          "LOCALIZATION=cartographer 将不可用")
            return False
        try:
            rospy.loginfo("[建图-v10.5] 保存 Cartographer 状态: /finish_trajectory(trajectory_id=0) ...")
            rospy.wait_for_service('/finish_trajectory', timeout=5.0)
            response = rospy.ServiceProxy('/finish_trajectory', _FinishTraj)(trajectory_id=0)
            if response.status.code != 0:
                raise RuntimeError(response.status.message)
        except Exception as e:
            rospy.logwarn("[建图-v10.5] /finish_trajectory 调用失败: %s；未保存 pbstream，"
                          "LOCALIZATION=cartographer 将不可用", e)
            return False
        ok = False
        for attempt in range(1, 4):
            try:
                rospy.wait_for_service('/write_state', timeout=5.0)
                with tempfile.TemporaryDirectory(dir=os.path.dirname(pbstream) or '.') as tmp:
                    staged = os.path.join(tmp, 'new.pbstream')
                    response = rospy.ServiceProxy('/write_state', _WriteState)(filename=staged)
                    if response.status.code != 0:
                        raise RuntimeError(response.status.message)
                    if not os.path.isfile(staged) or not os.path.getsize(staged):
                        raise IOError('本轮未生成有效的状态文件')
                    os.replace(staged, pbstream)
                ok = True
                break
            except Exception as e:
                rospy.logwarn("[建图-v10.5] /write_state 第%d次调用失败: %s", attempt, e)
            time.sleep(1.0)
        if ok:
            rospy.loginfo("[建图-v10.5] 已保存 %s（LOCALIZATION=cartographer 可用）", pbstream)
            return True
        rospy.logwarn("[建图-v10.5] 未保存 pbstream，LOCALIZATION=cartographer 将不可用"
                      "（请用 v10.5 重新建图）")
        return False

    def _claim_mapping_finish(self, expected_proc):
        with self._finish_gate_lock:
            if self.mapping_finishing or self.mapping_proc is None:
                return False
            if expected_proc is not None and self.mapping_proc is not expected_proc:
                return False
            self.mapping_finishing = True
            return True

    def _fail_mapping(self, status, expected_proc=None):
        """Save usable partial maps on timeout or sustained stall."""
        if not self._claim_mapping_finish(expected_proc):
            return
        if status in ('FAILED_TIMEOUT', 'FAILED_STUCK'):
            reason = ('达到探索时限' if status == 'FAILED_TIMEOUT' else '120秒多次恢复仍无有效平移') + '，已停止探索；保存当前部分地图供导航/巡航验证，覆盖尚未完成'
            rospy.logwarn('[保存1089] %s', reason)
            self._stop_mapping(save=True, partial_reason=reason)
            return
        reason_map = {
            'FAILED_NO_TF': '建图失败：长时间无 map→base_link 定位（请检查雷达与 Cartographer），未保存地图',
            'FAILED_NAV': '建图失败：探索导航反复失败，未保存地图',
            'FAILED_NARROW': '建图失败：存在过窄门洞未能进入，地图不完整，未保存地图',
        }
        reason = reason_map.get(status, '建图未成功完成(%s)，未保存地图' % status)
        rospy.logerr("建图失败收尾：%s", reason)
        self._stop_mapping(save=False, fail_message=reason)

    def _request_finish_mapping(self, status=None, expected_proc=None):
        if not self._claim_mapping_finish(expected_proc):
            return
        reason = None if status == 'COMPLETE' else '主动结束探索，保存当前部分地图，未确认两遍覆盖'
        if status == 'COMPLETE' and not getattr(self, '_two_pass_explorer', False):
            reason = '探索器已结束，保存当前地图，未确认两遍覆盖'
        self._stop_mapping(save=True, partial_reason=reason, request_finish=status is None)

    def _terminate_mapping_process(self, proc):
        kill_signal = getattr(signal, 'SIGKILL', 9)
        for sig, timeout in ((signal.SIGINT, 20), (signal.SIGTERM, 8), (kill_signal, 5)):
            try:
                os.killpg(os.getpgid(proc.pid), sig)
            except ProcessLookupError:
                pass
            except (OSError, AttributeError):
                try:
                    if sig == kill_signal:
                        proc.kill()
                    else:
                        proc.terminate()
                except (OSError, AttributeError) as exc:
                    rospy.logwarn('无法向建图进程发出停止信号: %s', exc)
            try:
                proc.wait(timeout=timeout)
                return True
            except (subprocess.TimeoutExpired, OSError) as exc:
                rospy.logwarn('尚未确认建图进程退出: %s', exc)
        return False

    def _stop_mapping(self, save=True, fail_message=None, partial_reason=None, request_finish=False):
        with self.mapping_lock:
            proc = self.mapping_proc
            if proc is None:
                self._push_mapping_state('idle', message="当前没有建图任务")
                return
        pbstream_ready = False
        try:
            if save:
                self._push_mapping_state('stopping', partial=bool(partial_reason),
                                         message=partial_reason or '正在保存地图…')
                if request_finish:
                    try:
                        self.explore_cmd_pub.publish(String(data='finish'))
                    except Exception as exc:
                        rospy.logwarn('探索收尾命令发布失败，尝试桥接存图: %s', exc)
                time.sleep(self.save_wait)
                if not self._grid_map_updated():
                    self._bridge_save_gridmap()
                if self.slam_type == 'cartographer' and self._grid_map_updated():
                    pbstream_ready = bool(self._bridge_save_pbstream())
        except Exception as exc:
            save = False
            fail_message = '建图保存异常：%s' % exc
            rospy.logerr('%s', fail_message)

        exited = False
        invalid_reason = None
        try:
            exited = self._terminate_mapping_process(proc)
            if not exited:
                raise RuntimeError('建图进程退出尚未确认，已停车，等待进程退出后释放任务')
            self._report_map_save(save, partial_reason, pbstream_ready, fail_message)
        except Exception as exc:
            invalid_reason = '建图收尾失败：%s' % exc
            if not exited:
                self.stop_motion()
            self._push_mapping_state('error', saved=False, message='建图收尾失败：%s' % exc)
            rospy.logerr('建图收尾失败: %s', exc)
        finally:
            with self.mapping_lock:
                if self.mapping_proc is proc:
                    if exited or proc.poll() is not None:
                        self._close_mapping_session(invalid_reason)
                    else:
                        # Monitor owns the eventual release. Keep the terminal error.
                        self._mapping_cleanup_pending = proc

    def _invalidate_changed_map(self, reason):
        changed = (self._grid_before_save != self._grid_file_versions() or
                   (self._other_map_files_at_start is not None and
                    self._other_map_files_at_start != self._other_map_file_versions()))
        if changed:
            try:
                self._write_map_metadata({'version': BRIDGE_VERSION, 'grid_ready': False,
                                          'semantic_ready': False, 'pbstream_ready': False,
                                          'reason': reason})
            except OSError as exc:
                rospy.logerr('未能记录地图写入失败: %s', exc)

    def _report_map_save(self, save, partial_reason, pbstream_ready, fail_message):
        missing_grid = save and not self._grid_map_updated()
        if missing_grid or not save:
            self._invalidate_changed_map(fail_message or '本轮栅格文件未成对写入')
        if missing_grid:
            self._push_mapping_state('error', saved=False, message='地图保存失败，请检查磁盘和 map_saver 日志')
        elif save:
            partial = bool(partial_reason)
            object_count = 0
            try:
                if os.stat(self.semantic_map_path).st_mtime_ns != getattr(self, '_semantic_mtime_at_start', None):
                    semap = self._read_semantic_map()
                    if self._semantic_projection_ok(semap):
                        object_count = sum(self._semantic_entry_ok(entry, label)
                            for label, entries in semap.items() if not label.startswith('_') and isinstance(entries, list)
                            for entry in entries)
            except OSError:
                pass
            summary = ('栅格地图已保存，语义地图有 %d 个可用家具坐标' % object_count if object_count
                       else '栅格地图已保存，本轮没有可用家具坐标，不能按图导航到家具；请查看家居检测模型和语义投影日志')
            rospy.loginfo('[建图保存] %s', summary)
            metadata = {'version': BRIDGE_VERSION, 'partial': partial,
                        'coverage_complete': not partial, 'grid_ready': True, 'pbstream_ready': pbstream_ready,
                        'reason': partial_reason or '探索器上报覆盖完成',
                        'semantic_object_count': object_count, 'semantic_ready': bool(object_count),
                        'saved_at': time.time()}
            try:
                self._write_map_metadata(metadata)
            except Exception as exc:
                self._push_mapping_state('error', saved=False, message='栅格已写入，但本轮地图说明保存失败：%s' % exc)
                return
            self._push_mapping_state('completed', progress=self.mapping_progress if partial else 1.0,
                                     saved=True, partial=partial, coverage_complete=metadata['coverage_complete'],
                                     semantic_ready=bool(object_count), semantic_object_count=object_count,
                                     message=(partial_reason + '。' if partial_reason else '') + summary)
        elif fail_message:
            # v10.2 探索诚实失败：不保存地图，向 APP 推 error 与具体原因
            self._push_mapping_state('error', saved=False, message=fail_message)
        else:
            self._push_mapping_state('idle')

    def _exploration_status_cb(self, msg):
        proc = self.mapping_proc
        if proc is None or self.mapping_finishing:
            return
        data_str = msg.data
        if data_str == 'EXPLORING':
            if self.mapping_state not in ('mapping', 'starting', 'stopping'):
                self._push_mapping_state('mapping')
        elif data_str in ('COMPLETE', 'MANUAL_FINISH'):
            threading.Thread(target=self._request_finish_mapping, args=(data_str, proc), daemon=True).start()
        elif data_str.startswith('FAILED'):
            # v10.2 探索节点诚实失败（超时/无定位/受困/窄门）：绝不存图、绝不谎报完成
            rospy.logerr("探索节点上报失败：%s（转入收尾；超时/受困保留部分地图）", data_str)
            threading.Thread(target=self._fail_mapping, args=(data_str, proc), daemon=True).start()

    def _exploration_progress_cb(self, msg):
        if self.mapping_finishing:
            return
        self.mapping_progress = float(msg.data)
        if self.mapping_state in ('mapping', 'starting'):
            import time as _t
            now = _t.time()
            if now - self._last_progress_push > 2.0 or self.mapping_progress >= 1.0:
                self._last_progress_push = now
                self._push_mapping_state('mapping', progress=self.mapping_progress)

    def _cleanup_mapping(self):
        for proc, logf in ((self.mapping_proc, self._mapping_logf),
                           (self.nav_proc, self._nav_logf)):
            if proc is not None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:
                    pass
            if logf:
                try:
                    logf.close()
                except Exception:
                    pass

    def _cleanup_all(self):
        self.patrol_stop_event.set()
        self.stop_motion()
        self._cleanup_mapping()

    # ================================================================
    # TCP 服务主循环
    # ================================================================
    def start_server(self):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((self.host, self.port))
        # backlog 取 5：APP 在建图收尾/熄屏后可能快速重连，避免队列只有 1 时新连接被拒（表现为要重启 APP）
        server.listen(5)
        server.settimeout(1.0)
        rospy.loginfo("TCP 控制服务监听 %s:%d", self.host, self.port)
        while not rospy.is_shutdown():
            try:
                client, addr = server.accept()
            except socket.timeout:
                continue
            except Exception as e:
                rospy.logerr("accept 失败: %s", str(e))
                break
            self.client_socket = client
            self.client_addr = addr
            self._enable_keepalive(client)
            try:
                client.settimeout(2.0)
            except Exception:
                pass
            rospy.loginfo("APP 已连接: %s", addr)
            self._heartbeat(None)
            for kind in ('mapping', 'nav', 'patrol'):
                self._push_task_snapshot(kind)
            try:
                while not rospy.is_shutdown():
                    try:
                        command = self._receive_command(client)
                    except socket.timeout as exc:
                        # recv_exact 已吞掉无半帧的闲置 timeout；能到这里的一定是
                        # 半帧超过期限，继续读会丢拆帧边界，因此安全停车并断开该会话。
                        rospy.logwarn('指令半帧超时，断开控制连接: %s', exc)
                        break
                    except (ValueError, UnicodeDecodeError) as exc:
                        rospy.logwarn("非法指令帧: %s", exc)
                        self._push_json({"type": "error", "message": "非法指令：%s" % exc})
                        break
                    if command is None:
                        break
                    try:
                        self.handle_command(command)
                    except Exception as e:
                        rospy.logwarn("指令执行失败: %s", str(e))
                        self._push_json({"type": "error", "message": "指令执行失败：%s" % e})
            except Exception as e:
                rospy.logwarn("控制连接断开: %s", str(e))
            finally:
                rospy.loginfo("APP 断开: %s", addr)
                self.client_socket = None
                try:
                    self._control_disconnected()
                except Exception as exc:
                    rospy.logerr("断连停车失败: %s", exc)
                self.client_socket = None
                try:
                    client.close()
                except Exception:
                    pass


def unicode_safe(s):
    return s


if __name__ == '__main__':
    # 输出到 roslaunch 管道时 Python 默认块缓冲，会导致 tee 落盘的 00_bridge 日志看不到桥的实时输出；
    # 改为行缓冲（与一键脚本的 PYTHONUNBUFFERED=1 双保险），重定位位姿/选中坐标/停靠点都能即时进日志
    try:
        import sys
        for _s in (sys.stdout, sys.stderr):
            try:
                _s.reconfigure(line_buffering=True)
            except Exception:
                pass
    except Exception:
        pass
    try:
        node = TcpControlServer()
        node.start_server()
    except rospy.ROSInterruptException:
        pass
