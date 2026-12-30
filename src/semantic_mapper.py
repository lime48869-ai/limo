#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
v10.8.10：拍摄时间同步的激光/位姿缓存；分级家具与粗位置候选保存；诊断计数。
物体高度与尺寸为类别先验，不是单目实测3D；以下v10.4介绍是历史记录。

语义建图节点 v10.4（RTAB-Map 分层语义地图的“物体层”构建器）
=================================================================================
v10.4 架构升级（师兄师姐指出 v10.3 的“语义地图”并非真正语义地图）：
  真正的语义地图是分层 topometric 表达：
    度量层：RTAB-Map 2D 栅格（home_map.pgm）+ rtabmap.db 节点图；
    物体层（本节点）：每个物体记录【3D 位置 xyz + 朝向 yaw + 真实尺寸 cuboid(w,d,h)
                      + 占地半径 + 观测次数/置信度/离散度】，多视图融合；
    拓扑层：rtabmap.db 节点标签 + 未进入门口（二期增强）。
  本节点输出物体层 semantic_map.json，并在 RViz 以 3D CUBE 呈现。

v10.4 严格去幻影（根治 v10.3 的 8 个幻影冰箱）——宁可暂时少目标，也不要假目标：
  物体落盘必须【同时】满足：
    1) obs_count   >= min_persist_obs（默认4，多次观测，偶发误检进不来）；
    2) position_std < max_position_std（默认0.20m，回环收敛前的发散投影被剔除）；
    3) 观测时间跨度 >= min_obs_span_sec（默认3s，短暂连续误检进不来）。
  单次观测默认不落盘（single_obs_static_conf=1.1 禁用）；建图慢速遍历，真实大件在
  经过的数秒内会被看到远超 4 次。

坐标/投影沿用已验证逻辑：map->base_link TF（优先 tf2_ros，conda py38 用 simple_tf
兜底）、激光角度邻域中位数测距、归算到建图起点 origin（含 yaw 旋转）的二维系；
物体 z 与尺寸取家居类别先验，朝向取“物体正面法线指向观测者”的多视图向量平均。
'''

import os
import sys
import json
import math
import time
import threading
import uuid
from collections import deque, Counter
import rospy
import numpy as np
# catkin devel relay sets __file__ to this source but starts with devel/lib on
# sys.path. Its generated helper relay does not export the source's symbols.
_source_dir = os.path.dirname(os.path.abspath(__file__))
if sys.path[:1] != [_source_dir]:
    sys.path.insert(0, _source_dir)
from visual_servo_core import (laser_distance_at_bearing, optical_to_laser_bearing,
                               read_camera_alignment)
try:
    import tf2_ros
except Exception:
    tf2_ros = None
try:
    import simple_tf
except Exception:
    simple_tf = None
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Quaternion
from limo_home_guard.msg import SemanticObject


# 物体类别 → 持久性层（0动态/1半静态/2静态）
CATEGORY_LAYER = {
    'wall': 2, 'door': 2, 'window': 2, 'fridge': 2, 'refrigerator': 2,
    'stove': 2, 'oven': 2, 'sink': 2, 'cabinet': 2, 'bed': 2, 'sofa': 2,
    'wardrobe': 2, 'washing machine': 2, 'toilet': 2, 'bathtub': 2,
    'tv': 2, 'tvmonitor': 2, 'bookshelf': 2,
    'couch': 2, 'chair': 1, 'table': 2, 'desk': 2, 'dining table': 2, 'bench': 1,
    'bin': 1, 'trash': 1, 'plant': 1, 'potted plant': 1, 'lamp': 1,
    'shelf': 2, 'microwave': 1, 'toaster': 1, 'clock': 0, 'vase': 0,
    'cup': 0, 'bottle': 0,
    'person': 0, 'person_fallen': 0, 'fall': 0, 'dog': 0, 'cat': 0,
    'fire': 0, 'flame': 0, 'smoke': 0, 'water': 0, 'intruder': 0,
}

CATEGORY_COLOR = {
    'refrigerator': (0.2, 0.6, 1.0), 'fridge': (0.2, 0.6, 1.0),
    'chair': (0.0, 0.5, 1.0), 'table': (0.5, 0.5, 0.5),
    'couch': (0.5, 0.2, 0.6), 'sofa': (0.5, 0.2, 0.6),
    'bed': (0.0, 0.8, 0.2), 'door': (0.8, 0.6, 0.0),
    'tv': (0.7, 0.7, 0.2), 'toilet': (0.6, 0.8, 0.9),
    'default': (0.1, 0.9, 0.9),
}

# 家居白名单：只有固定家具/家电才进入物体层；动态类直接告警不入库。
INDOOR_WHITELIST = {
    'refrigerator', 'fridge', 'oven', 'microwave', 'toaster', 'sink',
    'tv', 'tvmonitor', 'bathtub', 'toilet', 'cabinet', 'wardrobe', 'door',
    'couch', 'sofa', 'bed', 'chair', 'dining table', 'table', 'desk',
    'bench', 'bookshelf', 'shelf', 'potted plant', 'plant',
    'clock', 'vase', 'washing machine', 'stove',
}

NAVIGABLE_FURNITURE = {
    'refrigerator', 'fridge', 'couch', 'sofa', 'bed',
    'dining table', 'table', 'desk', 'tv', 'tvmonitor',
    'toilet', 'sink', 'microwave', 'potted plant', 'plant', 'door',
    'washing machine', 'cabinet',
}

# 物体 2D 占地半径（去重区域 + RViz 兼容），用户物理口径（冰箱≈直径70→0.35）。
OBJECT_RADIUS = {
    'refrigerator': 0.35, 'fridge': 0.35, 'wardrobe': 0.35, 'cabinet': 0.30,
    'bed': 0.55, 'couch': 0.50, 'sofa': 0.50,
    'dining table': 0.45, 'table': 0.40, 'desk': 0.35,
    'oven': 0.30, 'stove': 0.30, 'sink': 0.30, 'washing machine': 0.32,
    'bathtub': 0.40, 'toilet': 0.30, 'bookshelf': 0.30, 'shelf': 0.25,
    'bench': 0.30, 'tv': 0.25, 'tvmonitor': 0.25, 'door': 0.25,
    'chair': 0.20, 'potted plant': 0.18, 'plant': 0.18,
    'microwave': 0.20, 'toaster': 0.15, 'clock': 0.12, 'vase': 0.12,
}
DEFAULT_OBJ_RADIUS = 0.25

# 物体 3D 尺寸先验（米）：size = (width 宽, depth 深, height 高)。
# 用于物体层 cuboid 描述；真实尺寸可在二期由多视图/点云细化。
OBJECT_DIMENSIONS = {
    'refrigerator': (0.70, 0.70, 1.80), 'fridge': (0.70, 0.70, 1.80),
    'wardrobe': (0.90, 0.60, 1.90), 'cabinet': (0.80, 0.45, 0.90),
    'bed': (1.50, 2.00, 0.55),
    'couch': (1.80, 0.90, 0.85), 'sofa': (1.80, 0.90, 0.85),
    'dining table': (1.40, 0.80, 0.75), 'table': (1.20, 0.70, 0.75),
    'desk': (1.20, 0.60, 0.75),
    'oven': (0.60, 0.60, 0.70), 'stove': (0.60, 0.60, 0.15),
    'sink': (0.60, 0.50, 0.90), 'washing machine': (0.60, 0.60, 0.85),
    'bathtub': (0.80, 1.70, 0.60), 'toilet': (0.40, 0.65, 0.75),
    'bookshelf': (0.80, 0.30, 1.80), 'shelf': (0.80, 0.30, 1.50),
    'bench': (1.20, 0.40, 0.45),
    'tv': (0.90, 0.08, 0.55), 'tvmonitor': (0.90, 0.08, 0.55),
    'door': (0.85, 0.05, 2.00),
    'chair': (0.45, 0.45, 0.90),
    'potted plant': (0.30, 0.30, 0.80), 'plant': (0.30, 0.30, 0.80),
    'microwave': (0.45, 0.35, 0.30), 'toaster': (0.25, 0.20, 0.20),
    'clock': (0.25, 0.08, 0.25), 'vase': (0.15, 0.15, 0.30),
}
DEFAULT_DIMENSIONS = (0.50, 0.50, 0.80)

# v10.6.5 区域(region)语义：本项目【不需要】物体级精确坐标，只需要一个"大致方位 + 半径"，
# 车开到该区域内/边缘后由在线视觉伺服做精确对正（v10.6 的 visual_first 架构）。
# 因此允许每个条目代表一个有界区域，但不同物体必须有各自的条目 —— 例如一个家里有多把椅子，
# 绝不能把两把椅子并成一把。下面的上限按物体真实尺寸给，让"同一物体的观测散布"可被吸收、
# 而"两个独立物体"仍各自成条。
#   · 椅子 0.45m -> 区域上限 0.55m：两把椅子相距 0.8m 也不会被并成一个
#   · 冰箱 0.70m -> 区域上限 0.80m
#   · 床/沙发 1.5~2.0m -> 区域上限 1.20m
REGION_RADIUS_MAX = {
    'refrigerator': 0.80, 'fridge': 0.80, 'wardrobe': 0.80, 'cabinet': 0.70,
    'bed': 1.20, 'couch': 1.20, 'sofa': 1.20,
    'dining table': 1.00, 'table': 0.90, 'desk': 0.85,
    'oven': 0.70, 'stove': 0.70, 'sink': 0.70, 'washing machine': 0.70,
    'bathtub': 0.90, 'toilet': 0.65, 'bookshelf': 0.70, 'shelf': 0.60,
    'bench': 0.70, 'tv': 0.55, 'tvmonitor': 0.55, 'door': 0.55,
    'chair': 0.55, 'potted plant': 0.45, 'plant': 0.45,
    'microwave': 0.50, 'toaster': 0.40, 'clock': 0.35, 'vase': 0.35,
    'person': 0.50, 'dog': 0.50, 'cat': 0.40,
}
DEFAULT_REGION_RADIUS = 0.70

MAP_VERSION = 'v10.7.0'
COORDINATE_CONVENTION = {
    'axes': 'x_forward_y_left_z_up', 'yaw': 'radians_ccw_left_positive',
    'image_bearing': 'left_positive_unless_image_mirrored',
    'object_frame': 'S_if_origin_offset_enabled_else_map',
    'laser_base_yaw': 'radians', 'camera_laser_yaw_deg': 'degrees',
}


def yaw_to_quat(yaw):
    return Quaternion(0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


class SemanticObjectEntry:
    def __init__(self, class_name, x, y, confidence, timestamp,
                 radius=DEFAULT_OBJ_RADIUS, dimensions=None,
                 last_seen_pose=None, approach_bearing=None, obj_yaw=0.0,
                 observation_key=None):
        self.instance_uid = uuid.uuid4().hex
        self.evidence = []
        self.class_name = class_name
        self.x = x
        self.y = y
        self.confidence = confidence
        self.timestamp = timestamp
        self.first_seen = timestamp
        self.obs_count = 1
        self._observation_keys = set()
        if observation_key is not None:
            self._observation_keys.add(tuple(observation_key))
        self.radius = radius
        dims = dimensions or DEFAULT_DIMENSIONS
        self.w, self.d, self.h = float(dims[0]), float(dims[1]), float(dims[2])
        self.z = self.h / 2.0
        self.last_seen_pose = last_seen_pose or {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
        self.approach_bearing = (float(approach_bearing)
                                 if approach_bearing is not None else None)
        self.position_std = 0.0
        self._obs_xy = [(x, y)]
        # 朝向用单位向量累加（避免角度环绕问题）
        obj_yaw = 0.0 if obj_yaw is None else float(obj_yaw)
        self._yaw_sin = math.sin(obj_yaw)
        self._yaw_cos = math.cos(obj_yaw)
        self.yaw = obj_yaw
        self.persistence = 0.1
        # v10.6.5 区域半径：本条目能代表多大范围。导航只需把车送到"区域边缘"，
        # 再用视觉伺服精确对正；因此散布在区域半径内的观测可以放心合并。
        self.region_radius = float(radius)

    def update(self, x, y, confidence, timestamp, last_seen_pose=None,
               approach_bearing=None, obj_yaw=None,
               position_alpha=None, region_radius_max=None, observation_key=None):
        """提交已通过离散度验收的唯一观测，不扩大物理区域半径。"""
        if observation_key is not None:
            key = tuple(observation_key)
            if key in self._observation_keys:
                return False
            self._observation_keys.add(key)
        alpha = 0.5 if position_alpha is None else float(position_alpha)
        self.x = self.x * (1 - alpha) + x * alpha
        self.y = self.y * (1 - alpha) + y * alpha
        self.confidence = max(self.confidence, confidence)
        is_latest = timestamp >= self.timestamp
        self.timestamp = max(self.timestamp, timestamp)
        self.first_seen = min(self.first_seen, timestamp)
        self.obs_count += 1
        if is_latest and last_seen_pose is not None:
            self.last_seen_pose = dict(last_seen_pose)
        if is_latest and approach_bearing is not None:
            self.approach_bearing = float(approach_bearing)
        if obj_yaw is not None:
            self._yaw_sin += math.sin(obj_yaw)
            self._yaw_cos += math.cos(obj_yaw)
            self.yaw = math.atan2(self._yaw_sin, self._yaw_cos)
        self._obs_xy.append((x, y))
        if len(self._obs_xy) > 30:
            self._obs_xy = self._obs_xy[-30:]
        self._recompute_std()
        # v10.7 不通过扩大区域半径掩盖投影离散。
        self.region_radius = float(self.radius)
        self.persistence = min(1.0, 0.1 + 0.15 * self.obs_count)
        return True

    @staticmethod
    def samples_std(samples):
        if len(samples) < 2:
            return 0.0
        xs = np.array([p[0] for p in samples], dtype=float)
        ys = np.array([p[1] for p in samples], dtype=float)
        return float(math.sqrt(max(float(xs.var(ddof=1)), 0.0)
                               + max(float(ys.var(ddof=1)), 0.0)))

    def _recompute_std(self):
        self.position_std = self.samples_std(self._obs_xy)

    @property
    def unique_obs_count(self):
        return len(self._observation_keys)

    def obs_span(self):
        return max(0.0, self.timestamp - self.first_seen)


class SemanticMapper:
    def __init__(self):
        rospy.init_node('semantic_mapper', anonymous=False)

        self._state_lock = threading.RLock()
        self.camera_hfov = float(rospy.get_param('~camera_hfov', 70.0))
        self.image_mirrored, camera_yaw, self.laser_base_yaw = read_camera_alignment(rospy.get_param, '~')
        self.camera_laser_yaw_deg = math.degrees(camera_yaw)
        self.laser_base_x = float(rospy.get_param('~laser_base_x', 0.0))
        self.laser_base_y = float(rospy.get_param('~laser_base_y', 0.0))
        self.max_capture_age_sec = float(rospy.get_param('~max_capture_age_sec', 1.5))
        self.max_scan_age_sec = float(rospy.get_param('~max_scan_age_sec', 1.0))
        self.max_tf_age_sec = float(rospy.get_param('~max_tf_age_sec', 1.0))
        self.max_scan_capture_delta_sec = float(
            rospy.get_param('~max_scan_capture_delta_sec', 0.25))
        self.max_tf_capture_delta_sec = float(
            rospy.get_param('~max_tf_capture_delta_sec', 0.25))
        for name in ('max_capture_age_sec', 'max_scan_age_sec', 'max_tf_age_sec',
                     'max_scan_capture_delta_sec', 'max_tf_capture_delta_sec'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError('%s 必须是有限正数' % name)
        for name in ('camera_laser_yaw_deg', 'laser_base_x', 'laser_base_y', 'laser_base_yaw'):
            if not math.isfinite(getattr(self, name)):
                raise ValueError('%s 必须有限' % name)
        self.slam = rospy.get_param('~slam_type', rospy.get_param('~slam', rospy.get_param(
            '~slam_backend', rospy.get_param('/slam_backend', 'unknown'))))
        self._det_highwater = {}
        self._active_detection_session = None
        self._scan_history = deque(maxlen=48)
        self._diagnostics = Counter()
        self._scan_received_mono = None
        self.min_confidence = float(rospy.get_param('~min_confidence', 0.5))
        self.merge_dist = float(rospy.get_param('~merge_dist', 0.8))
        # v10.4 严格去幻影三重门限
        self.min_persist_obs = int(rospy.get_param('~min_persist_obs', 4))
        self.max_position_std = float(rospy.get_param('~max_position_std', 0.20))
        # v10.7.0：合并准入与"落盘验证"用两个不同阈值。
        # 验证要严（0.20，剔除发散投影）；合并要能吸收真实投影噪声
        # （车绕物体走一圈，同一物体的单目投影本来就有 0.5~0.6m 散布，
        #  std 约 0.22）。若两者共用 0.20，一台冰箱会被拆成 3 个候选区域，
        #  导航就会连续三次粗导航都找不到目标 —— 正是"导航很不稳"的观感来源。
        self.merge_max_position_std = float(
            rospy.get_param('~merge_max_position_std', 0.35))
        self.min_obs_span_sec = float(rospy.get_param('~min_obs_span_sec', 3.0))
        # 单次落盘默认禁用（>1 即永不）；需要可设 0.75
        self.single_obs_static_conf = float(
            rospy.get_param('~single_obs_static_conf', 1.1))
        self.merge_loc_margin = float(rospy.get_param('~merge_loc_margin', 0.25))
        # v10.6.5 区域化建图：只求"粗方位+半径"，但不同物体必须分开
        #   位置平滑系数：0.5 让条目中心较快收敛到观测质心（0.3 会明显滞后）
        self.merge_position_alpha = float(
            rospy.get_param('~merge_position_alpha', 0.5))
        #   方位一致性容差：从条目观测质心看新点，方向差超过它即判"另一个物体"
        self.merge_bearing_tol_deg = float(
            rospy.get_param('~merge_bearing_tol_deg', 40.0))
        self.consolidate_enabled = bool(
            rospy.get_param('~consolidate_enabled', True))
        self.consolidate_dist = float(
            rospy.get_param('~consolidate_dist', 2.5))
        # v10.6.3：大件家具按自身尺寸放宽聚类距离（冰箱直径0.7 -> 2*0.35+margin）
        self.consolidate_use_object_size = bool(
            rospy.get_param('~consolidate_use_object_size', True))
        self.save_path = rospy.get_param('~save_path',
            '/home/agilex/agilex_ws/src/limo_home_guard/maps/semantic_map.json')
        self.save_interval = float(rospy.get_param('~save_interval', 10.0))
        self.map_frame = rospy.get_param('~map_frame', 'map')
        self.base_frame = rospy.get_param('~base_frame', 'base_link')
        self.require_origin = bool(rospy.get_param('~require_origin', True))
        # v10.6.3：全新一轮建图是否清空旧语义图。
        # 实车根因（反建图那趟）：启动即 `加载旧物体层 1 条`，把上一轮(正建图)的
        # semantic_map.json 读进来，带来两个后果：
        #   1) 旧坐标把 S 系原点(origin)先污染成上一轮的值 —— 新物体在 /mapping_origin
        #      到达前会被投到错误坐标系（见 _load_map 的 origin 回退分支）；
        #   2) 跨轮次同物合并，把一台冰箱拆成两条互相矛盾的记录。
        # 默认 True：每次 explore/start 都按"重头建图"处理。需要增量累积可设 false。
        self.fresh_start = bool(rospy.get_param('~fresh_start', True))
        self.laser_halfwin = int(rospy.get_param('~laser_halfwin', 3))

        # TF（优先 tf2_ros，conda py38 用 simple_tf 兜底）
        self.tf_buffer = None
        if tf2_ros is not None:
            try:
                self.tf_buffer = tf2_ros.Buffer()
                self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
            except Exception:
                self.tf_buffer = None
        if self.tf_buffer is None and simple_tf is not None:
            try:
                self.tf_buffer = simple_tf.SimpleTFBuffer(max_age_sec=self.max_tf_age_sec)
                rospy.logwarn('[语义建图%s] 已启用纯Py3 simple_tf（替代 tf2_ros）', MAP_VERSION)
            except Exception:
                self.tf_buffer = None
        self._last_no_origin_log = 0.0
        self._last_no_pose_log = 0.0

        self.origin_offset_enabled = bool(
            rospy.get_param('~origin_offset_enabled', True))
        self.origin = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
        self.origin_received = False

        # 可注入时钟（默认墙钟；离线测试替换为递增时钟以满足观测时间跨度门限）
        self._now = time.time
        self.scan = None
        self.semantic_map = {}
        self.last_save_time = time.time()
        self.marker_id = 0

        self.object_pub = rospy.Publisher('/semantic_objects', SemanticObject, queue_size=10)
        self.marker_pub = rospy.Publisher('/semantic_markers', MarkerArray, queue_size=10)
        self._load_map()
        rospy.Subscriber('/yolo_detections', String, self._detection_cb)
        rospy.Subscriber('/scan', LaserScan, self._scan_cb)
        rospy.Subscriber('/odom', Odometry, self._odom_cb)
        rospy.Subscriber('/mapping_origin', String, self._origin_cb)

        rospy.logwarn('=' * 14 + ' semantic_mapper %s ' + '=' * 14, MAP_VERSION)
        rospy.logwarn('[语义建图%s] 3D物体层 | 去幻影门限: obs>=%d 且 std<%.2f 且 span>=%.1fs',
                      MAP_VERSION, self.min_persist_obs, self.max_position_std,
                      self.min_obs_span_sec)

    # ---------- 回调 ----------
    def _scan_cb(self, msg):
        with self._state_lock:
            try:
                stamp = float(msg.header.stamp.to_sec())
                if (not self._stamp_fresh(stamp, rospy.Time.now().to_sec(), self.max_scan_age_sec)
                        or not math.isfinite(msg.angle_min) or not math.isfinite(msg.angle_increment)
                        or msg.angle_increment <= 0. or not len(msg.ranges)
                        or not 0. <= msg.range_min < msg.range_max):
                    self._record_diagnostic('invalid_scan')
                    return
            except (AttributeError, TypeError, ValueError, OverflowError):
                self._record_diagnostic('invalid_scan')
                return
            self.scan = msg
            self._scan_received_mono = time.monotonic()
            try:
                sample = self._pose(with_stamp=True)
                self._scan_history.append((msg, self._scan_received_mono, None, None))
                if sample is not None:
                    pose, pose_stamp = sample
                    # TF can arrive just after its scan; fill pending scans on the next callback.
                    self._scan_history = deque((
                        (scan, received, pose, pose_stamp)
                        if old_pose is None and (pose_stamp == 0. or
                            abs(scan.header.stamp.to_sec()-pose_stamp) <= self.max_tf_capture_delta_sec)
                        else (scan, received, old_pose, old_stamp)
                        for scan, received, old_pose, old_stamp in self._scan_history), maxlen=48)
            except (AttributeError, TypeError, ValueError):
                pass

    def _odom_cb(self, msg):
        pass

    def _origin_cb(self, msg):
        try:
            data = json.loads(msg.data)
            origin = {'x': float(data.get('x', 0.0)),
                      'y': float(data.get('y', 0.0)),
                      'yaw': float(data.get('yaw', 0.0))}
            if not all(math.isfinite(v) for v in origin.values()):
                return
            with self._state_lock:
                self.origin = origin
                self.origin_received = True
            rospy.loginfo('[语义建图%s] 收到建图原点 (%.3f,%.3f,yaw%.3f)',
                          MAP_VERSION, self.origin['x'], self.origin['y'],
                          self.origin['yaw'])
        except Exception:
            pass

    def _record_diagnostic(self, reason):
        self._diagnostics[reason] += 1
        rospy.loginfo_throttle(10, '[语义10810] %s', dict(self._diagnostics))

    def _detection_cb(self, msg):
        try:
            data = json.loads(msg.data)
        except Exception:
            self._record_diagnostic('bad_json')
            return
        if not isinstance(data, dict):
            self._record_diagnostic('bad_envelope')
            return
        # Unified perception health contract (v10.13.0 / R1-M4):
        # Reject degraded, invalid, or failed-inference frames BEFORE any map update.
        if bool(data.get('degraded', False)) or bool(data.get('frame_invalid', False)):
            self._record_diagnostic('degraded_or_invalid_frame')
            rospy.logwarn_throttle(10, '[语义建图] 拒绝降质或无效检测帧，防止污染语义地图')
            return
        if not (type(data.get('coco_loaded')) is bool and data.get('coco_loaded') is True):
            self._record_diagnostic('no_furniture_model')
            rospy.logwarn_throttle(10, '[语义建图] 当前没有已加载的家居检测模型，无法录入家具位置')
            return
        if not (type(data.get('coco_inference_ok')) is bool and data.get('coco_inference_ok') is True):
            self._record_diagnostic('coco_inference_failed')
            rospy.logwarn_throttle(10, '[语义建图] 家居模型推理未成功，拒绝入图')
            return
        session = data.get('publisher_session')
        frame_id = data.get('frame_id')
        generation = data.get('model_generation')
        if (not isinstance(session, str) or not session or
                type(frame_id) is not int or frame_id < 1 or
                type(generation) is not int or generation < 0):
            self._record_diagnostic('missing_frame_identity')
            return
        try:
            raw_cap = data['capture_stamp']
            raw_age = data['capture_age_sec']
            raw_fw = data['frame_width']
            raw_fh = data['frame_height']
            if any(isinstance(v, bool) or not isinstance(v, (int, float))
                   for v in (raw_cap, raw_age, raw_fw, raw_fh)):
                raise TypeError('non-numeric or boolean metadata')
            capture = float(raw_cap)
            age = float(raw_age)
            frame_w, frame_h = int(raw_fw), int(raw_fh)
        except (KeyError, ValueError, TypeError, OverflowError):
            self._record_diagnostic('missing_capture_metadata')
            return
        detections = data.get('detections', [])
        if (not isinstance(detections, list) or frame_w <= 0 or frame_h <= 0 or
                not math.isfinite(capture) or not math.isfinite(age) or
                age < 0.0 or age > self.max_capture_age_sec):
            self._record_diagnostic('invalid_capture')
            return
        with self._state_lock:
            # session 内代次和采集序号都不能倒退，同帧多框也只计一次观测。
            if not self._stamp_fresh(capture, rospy.Time.now().to_sec(), self.max_capture_age_sec):
                self._record_diagnostic('scan_capture_sync')
                return
            previous = self._det_highwater.get(session)
            if previous is not None and (session != self._active_detection_session or
                    generation < previous[0] or frame_id <= previous[1]):
                self._record_diagnostic('duplicate_frame')
                return
            active = self._det_highwater.get(self._active_detection_session)
            if active is not None and capture <= active[2]:
                self._record_diagnostic('capture_order')
                return
            self._det_highwater[session] = (generation, frame_id, capture)
            self._active_detection_session = session
            samples = [item for item in self._scan_history
                       if item[2] is not None and
                       (item[3] == 0.0 or
                        abs(item[3] - capture) <= self.max_tf_capture_delta_sec)]
            chosen = min(samples, key=lambda item: abs(item[0].header.stamp.to_sec()-capture)) if samples else None
            scan = chosen[0] if chosen else self.scan
            received = chosen[1] if chosen else self._scan_received_mono
            if scan is None or self._scan_received_mono is None:
                self._record_diagnostic('no_scan')
                return
            try:
                scan_stamp = scan.header.stamp.to_sec()
            except (AttributeError, TypeError):
                self._record_diagnostic('bad_scan_stamp')
                return
            now = rospy.Time.now().to_sec()
            if (not self._stamp_fresh(capture, now, self.max_capture_age_sec) or
                    not self._stamp_fresh(scan_stamp, now, self.max_capture_age_sec) or
                    time.monotonic() - received > self.max_capture_age_sec or
                    abs(scan_stamp - capture) > self.max_scan_capture_delta_sec):
                self._record_diagnostic('scan_capture_sync')
                return
            pose = chosen[2] if chosen else self._pose(capture_stamp=capture)
            now = rospy.Time.now().to_sec()
            if (pose is None or
                    not self._stamp_fresh(capture, now, self.max_capture_age_sec) or
                    not self._stamp_fresh(scan_stamp, now, self.max_capture_age_sec) or
                    time.monotonic() - received > self.max_capture_age_sec):
                self._record_diagnostic('pose_or_age')
                return
            self._record_diagnostic('accepted_frame')
            self._process_detections(detections, frame_w, frame_h, scan=scan,
                                     pose_map=pose, timestamp=capture,
                                     observation_key=(session, generation, frame_id))


    # ---------- 工具 ----------
    @staticmethod
    def _quat_to_yaw(q):
        return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                          1.0 - 2.0 * (q.y * q.y + q.z * q.z))

    @staticmethod
    def _stamp_fresh(stamp, now, max_age):
        return (math.isfinite(stamp) and math.isfinite(now) and stamp > 0.0 and
                0.0 <= now - stamp <= max_age)

    def _pose(self, capture_stamp=None, with_stamp=False):
        if self.tf_buffer is None:
            return None
        try:
            tr = self.tf_buffer.lookup_transform(
                self.map_frame, self.base_frame, rospy.Time(0), rospy.Duration(0.1))
            stamp = tr.header.stamp.to_sec()
            # simple_tf 的纯静态链输出 stamp=0；它永久有效。官方 TF 的零时间
            # 不足以证明链静态，不把未知时间误当成新鲜动态位姿。
            static_chain = (simple_tf is not None and
                            isinstance(self.tf_buffer, simple_tf.SimpleTFBuffer) and stamp == 0.0)
            if not static_chain:
                if not self._stamp_fresh(stamp, rospy.Time.now().to_sec(), self.max_tf_age_sec):
                    return None
                if (capture_stamp is not None and
                        abs(stamp - capture_stamp) > self.max_tf_capture_delta_sec):
                    return None
            t = tr.transform.translation
            pose = (t.x, t.y, self._quat_to_yaw(tr.transform.rotation))
            if not all(math.isfinite(v) for v in pose):
                return None
            return (pose, stamp) if with_stamp else pose
        except Exception:
            self._last_no_pose_log += 1
            return None

    def _laser_distance_at_angle(self, angle_deg, scan=None):
        scan = self.scan if scan is None else scan
        if scan is None:
            return None
        # The configured window is a number of neighboring beams, including the
        # nearest beam's half-cell. On a full scan it can cross the 0/360 seam.
        halfwin = (max(1, self.laser_halfwin) + .5) * scan.angle_increment
        return laser_distance_at_bearing(scan.angle_min, scan.angle_increment, scan.ranges,
            math.radians(angle_deg), halfwin, max(.08, scan.range_min), min(8., scan.range_max))

    def _project_detection(self, det, frame_w, frame_h, scan=None, pose_map=None):
        try:
            bb = det['bbox']
            if (not isinstance(bb, (list, tuple)) or len(bb) != 4
                    or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in bb)):
                return None
            x1, y1, x2, y2 = [float(v) for v in bb]
        except (KeyError, TypeError, ValueError):
            return None
        if (not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or
                not 0 <= x1 < x2 <= frame_w or not 0 <= y1 < y2 <= frame_h):
            return None
        cx = (x1 + x2) / 2.0
        # 非镜像图：图像左侧对应车体左侧，bearing/yaw 都是左正。
        optical = (0.5 - cx / frame_w) * math.radians(self.camera_hfov)
        laser_angle_deg = math.degrees(optical_to_laser_bearing(
            optical, self.image_mirrored, math.radians(self.camera_laser_yaw_deg)))
        depth = self._laser_distance_at_angle(laser_angle_deg, scan=scan)
        if depth is None or depth < 0.2 or depth > 8.0:
            return None
        pose_map = self._pose() if pose_map is None else pose_map
        if pose_map is None:
            return None
        rx, ry, ryaw = pose_map

        if self.origin_offset_enabled and self.require_origin and not self.origin_received:
            return None

        angle_rel = math.radians(laser_angle_deg) + self.laser_base_yaw
        base_x = self.laser_base_x + depth * math.cos(angle_rel)
        base_y = self.laser_base_y + depth * math.sin(angle_rel)
        cbase, sbase = math.cos(ryaw), math.sin(ryaw)
        raw_x = rx + cbase * base_x - sbase * base_y
        raw_y = ry + sbase * base_x + cbase * base_y
        approach_bearing = math.atan2(base_y, base_x)

        if self.origin_offset_enabled:
            ox, oy, oyaw = self.origin['x'], self.origin['y'], self.origin['yaw']
        else:
            ox = oy = oyaw = 0.0
        c, s = math.cos(-oyaw), math.sin(-oyaw)
        dx, dy = raw_x - ox, raw_y - oy
        det_x = c * dx - s * dy
        det_y = s * dx + c * dy
        rdx, rdy = rx - ox, ry - oy
        robot_x = c * rdx - s * rdy
        robot_y = s * rdx + c * rdy
        robot_yaw = math.atan2(math.sin(ryaw - oyaw), math.cos(ryaw - oyaw))

        robot_pose = {'x': round(robot_x, 3), 'y': round(robot_y, 3),
                      'yaw': round(robot_yaw, 3)}
        # 物体正面法线指向观测者（用于 cuboid 朝向）
        obj_yaw = math.atan2(robot_y - det_y, robot_x - det_x)
        return (det_x, det_y, depth, robot_pose, approach_bearing, obj_yaw)

    @staticmethod
    def _bbox_iou(b1, b2):
        ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
        ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
        a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
        union = a1 + a2 - inter
        return inter / union if union > 0.0 else 0.0

    @staticmethod
    def _valid_raw_bbox(det, frame_w, frame_h):
        bb = det.get('bbox') if isinstance(det, dict) else None
        if (not isinstance(bb, (list, tuple)) or len(bb) != 4
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in bb)):
            return None
        try:
            x1, y1, x2, y2 = [float(v) for v in bb]
        except (TypeError, ValueError, OverflowError):
            return None
        if (not all(math.isfinite(v) for v in (x1, y1, x2, y2))
                or not 0.0 <= x1 < x2 <= frame_w or not 0.0 <= y1 < y2 <= frame_h):
            return None
        return (x1, y1, x2, y2)

    def _process_detections(self, detections, frame_w, frame_h, scan=None,
                            pose_map=None, timestamp=None, observation_key=None):
        # Fail-closed whole-frame item validation (v10.14.0 M2/R1-M3):
        # If ANY detection item in the frame has malformed/bool/overflowing fields,
        # reject the ENTIRE frame so a corrupted competing box can never be silently
        # dropped to let a weaker competing box upgrade to verified=True.
        parsed_valid = []
        non_furniture_count = 0
        for det in detections:
            if not isinstance(det, dict) or not isinstance(det.get('label'), str) or not det['label'].strip():
                self._record_diagnostic('malformed_detection_item')
                return
            label = det['label'].lower().strip()
            raw_conf = det.get('confidence', None)
            if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)):
                self._record_diagnostic('malformed_detection_item')
                return
            try:
                conf = float(raw_conf)
            except (TypeError, ValueError, OverflowError):
                self._record_diagnostic('malformed_detection_item')
                return
            if not math.isfinite(conf) or conf < 0.0 or conf > 1.0:
                self._record_diagnostic('malformed_detection_item')
                return
            bb = self._valid_raw_bbox(det, frame_w, frame_h)
            if bb is None:
                self._record_diagnostic('malformed_detection_item')
                return
            if label in INDOOR_WHITELIST and CATEGORY_LAYER.get(label, 0) > 0:
                parsed_valid.append((det, label, conf, bb))
            else:
                non_furniture_count += 1
        for _ in range(non_furniture_count):
            self._record_diagnostic('class_or_confidence')

        for det, label, conf, bb in parsed_valid:
            if conf < self.min_confidence:
                self._record_diagnostic('class_or_confidence')
                continue
            # v10.13.0 (R1-M1): Suppress weaker cross-class duplicate on the same box (IoU>=0.65).
            suppressed = False
            for _o_det, o_label, o_conf, o_bb in parsed_valid:
                if o_label == label:
                    continue
                if o_conf > conf and self._bbox_iou(bb, o_bb) >= 0.65:
                    suppressed = True
                    break
            if suppressed:
                self._record_diagnostic('cross_class_overlap_suppressed')
                continue
            result = self._project_detection(det, frame_w, frame_h, scan=scan, pose_map=pose_map)
            if result is None:
                self._record_diagnostic('projection_missing_range_or_origin')
                continue
            self._record_diagnostic('projected_object')
            obj_x, obj_y, depth, robot_pose, approach_bearing, obj_yaw = result
            entry = self._merge_or_add(label, obj_x, obj_y, conf, robot_pose,
                               approach_bearing=approach_bearing, obj_yaw=obj_yaw,
                               timestamp=timestamp, observation_key=observation_key)
            ref = det.get('evidence')
            if isinstance(ref, dict) and all(k in ref for k in ('image','metadata','detection_index')):
                evidence = dict(ref, label=label, confidence=conf, bbox=list(det.get('bbox', [])))
                entry.evidence = (entry.evidence + [evidence])
                if len(entry.evidence)>5:
                    entry.evidence = entry.evidence[:1]+entry.evidence[-4:]


        self._publish_markers()
        if time.time() - self.last_save_time > self.save_interval:
            self._save_map()
            self.last_save_time = time.time()

    def _merge_radius(self, class_name):
        """基础合并半径（旧口径，保留给测试与向后兼容）。"""
        if class_name in OBJECT_RADIUS:
            return OBJECT_RADIUS[class_name] + self.merge_loc_margin
        return self.merge_dist

    def _region_cap(self, class_name):
        """该类别条目可代表的区域半径上限（见 REGION_RADIUS_MAX 注释）。"""
        return float(REGION_RADIUS_MAX.get(class_name, DEFAULT_REGION_RADIUS))

    def _effective_merge_radius(self, class_name, entry=None, dist=None):
        """固定空间闸，不用观测散布或测距误差扩大合并范围。"""
        return float(min(self._merge_radius(class_name), self._region_cap(class_name)))

    @staticmethod
    def _ang_diff(a, b):
        return abs(((a - b) + math.pi) % (2.0 * math.pi) - math.pi)

    def _entry_centroid(self, entry):
        xy = getattr(entry, '_obs_xy', None) or [(entry.x, entry.y)]
        n = float(len(xy))
        return (sum(p[0] for p in xy) / n, sum(p[1] for p in xy) / n)

    def _bearing_from_centroid(self, entry, x, y):
        cx, cy = self._entry_centroid(entry)
        if math.hypot(x - cx, y - cy) < 1e-3:
            return None
        return math.atan2(y - cy, x - cx)

    def is_consistent(self, entry, x, y, class_name=None):
        """固定距离与类别上限的空间闸；std 由调用方在提交前另行验收。"""
        cls = class_name or entry.class_name
        cap = self._region_cap(cls)
        d = math.hypot(entry.x - x, entry.y - y)
        if d > cap:
            return False
        try:
            r = self._effective_merge_radius(cls, entry=entry, dist=d)
        except Exception:
            r = self._merge_radius(cls)
        return d <= r

    def _merge_or_add(self, class_name, x, y, confidence, robot_pose=None,
                      approach_bearing=None, obj_yaw=None, timestamp=None,
                      observation_key=None):
        now = self._now() if timestamp is None else timestamp
        if class_name not in self.semantic_map:
            self.semantic_map[class_name] = []
        # v10.6.5：先只在"一致"的候选里挑最近的；不一致的一律另起新条目，
        # 这样同一类别存在多个真实物体（多把椅子）时不会被并成一条。
        best, best_dist = None, float('inf')
        for entry in self.semantic_map[class_name]:
            if not self.is_consistent(entry, x, y, class_name):
                continue
            # 先模拟完整样本的 std，验收之前不改中心、时间或计数。
            if SemanticObjectEntry.samples_std(entry._obs_xy + [(x, y)]) >= self._merge_std_limit():
                continue
            d = math.hypot(entry.x - x, entry.y - y)
            if d < best_dist:
                best_dist, best = d, entry
        if best is not None:
            best.update(x, y, confidence, now, robot_pose,
                        approach_bearing=approach_bearing, obj_yaw=obj_yaw,
                        position_alpha=float(getattr(self, 'merge_position_alpha', 0.5)),
                        region_radius_max=self._region_cap(class_name),
                        observation_key=observation_key)
        else:
            radius = OBJECT_RADIUS.get(class_name, DEFAULT_OBJ_RADIUS)
            dims = OBJECT_DIMENSIONS.get(class_name, DEFAULT_DIMENSIONS)
            entry = SemanticObjectEntry(
                class_name, x, y, confidence, now, radius=radius,
                dimensions=dims, last_seen_pose=robot_pose,
                approach_bearing=approach_bearing, obj_yaw=obj_yaw,
                observation_key=observation_key)
            self.semantic_map[class_name].append(entry)
            rospy.loginfo('[语义建图%s] 新物体: %s @(%.2f,%.2f) cuboid %.2fx%.2fx%.2f'
                          ' (类别现有 %d 条)',
                          MAP_VERSION, class_name, x, y, dims[0], dims[1], dims[2],
                          len(self.semantic_map[class_name]))

        return best if best is not None else entry

    # ---------- 3D 可视化 ----------
    def _publish_markers(self):
        marker_array = MarkerArray()
        self.marker_id = 0
        for class_name, entries in self.semantic_map.items():
            color = CATEGORY_COLOR.get(class_name, CATEGORY_COLOR['default'])
            for entry in entries:
                if not self._entry_should_keep(class_name, entry):
                    continue
                # 存储是 S 系；RViz 的 map 帧必须反算原点平移和旋转。
                mx, my, myaw = entry.x, entry.y, entry.yaw
                if self.origin_offset_enabled:
                    oyaw = self.origin['yaw']
                    c, s = math.cos(oyaw), math.sin(oyaw)
                    mx = self.origin['x'] + c * entry.x - s * entry.y
                    my = self.origin['y'] + s * entry.x + c * entry.y
                    myaw += oyaw
                cube = Marker()
                cube.header.frame_id = self.map_frame
                cube.header.stamp = rospy.Time.now()
                cube.ns = 'semantic_cuboids'
                cube.id = self.marker_id
                self.marker_id += 1
                cube.type = Marker.CUBE
                cube.action = Marker.ADD
                cube.pose.position.x = mx
                cube.pose.position.y = my
                cube.pose.position.z = entry.z
                cube.pose.orientation = yaw_to_quat(myaw)
                cube.scale.x = entry.w
                cube.scale.y = entry.d
                cube.scale.z = entry.h
                cube.color.r, cube.color.g, cube.color.b = color
                cube.color.a = 0.45
                marker_array.markers.append(cube)

                text = Marker()
                text.header.frame_id = self.map_frame
                text.header.stamp = rospy.Time.now()
                text.ns = 'semantic_labels'
                text.id = self.marker_id
                self.marker_id += 1
                text.type = Marker.TEXT_VIEW_FACING
                text.pose.position.x = mx
                text.pose.position.y = my
                text.pose.position.z = entry.h + 0.12
                text.scale.z = 0.18
                text.color.r, text.color.g, text.color.b = color
                text.color.a = 1.0
                text.text = '%s x%d' % (class_name, entry.obs_count)
                marker_array.markers.append(text)
        if marker_array.markers:
            self.marker_pub.publish(marker_array)

    # ---------- 去幻影门限 / 聚类 / 保存 ----------
    def _entry_verified(self, entry):
        return (entry.unique_obs_count >= max(3, self.min_persist_obs) and
                entry.position_std < self.max_position_std and
                entry.obs_span() >= self.min_obs_span_sec)

    def _entry_should_keep(self, class_name, entry):
        """严格验证物体及多帧稳定粗位置均可保留；粗位置始终为 candidate。"""
        if CATEGORY_LAYER.get(class_name, 0) == 0:
            return False
        if self._entry_verified(entry):
            return True
        # Coarse multi-frame hints remain usable for approach + live visual verification.
        if (entry.unique_obs_count >= 2 and entry.obs_span() >= .5
                and entry.position_std < self.merge_max_position_std
                and entry.confidence >= self.min_confidence):
            return True
        # 单次极高置信（默认禁用，single_obs_static_conf>1）
        if (CATEGORY_LAYER.get(class_name, 1) == 2
                and class_name in NAVIGABLE_FURNITURE
                and entry.confidence >= self.single_obs_static_conf
                and entry.position_std < self.max_position_std):
            return True
        return False

    def _merge_std_limit(self):
        """合并准入的 std 上限（与落盘验证阈值分开）。

        轻量桩对象可能没有这些属性、或 __getattr__ 返回 0/None；此时回退到
        验证阈值，再回退到 0.35，绝不让"取不到参数"变成"永远不合并"。
        """
        for name in ('merge_max_position_std', 'max_position_std'):
            value = getattr(self, name, None)
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value) and value > 0:
                return value
        return 0.35

    def _consolidate_threshold(self, e1, e2):
        """二次聚类门限：与在线空间闸同口径，但绝不比它更宽松。

        旧实现用 max(固定门限, 尺寸自适应) 一路放大到 2~3m，会把两个独立大件
        并到中间点；这里改为取 min(固定门限, 在线有效合并半径, 类别区域上限)，
        即"离线合并能做的，必须在线也允许做"。
        """
        cap = self._region_cap(e1.class_name)
        radii = []
        for entry in (e1, e2):
            try:
                radii.append(float(self._effective_merge_radius(
                    entry.class_name, entry=entry, dist=None)))
            except Exception:
                radii.append(float(self._merge_radius(entry.class_name)))
        return min(float(self.consolidate_dist), cap, max(radii))

    def _consolidate_clusters(self):
        """固定空间闸 + 不重叠唯一帧 + 模拟 std 验收后才提交合并。"""
        if not self.consolidate_enabled:
            return 0
        total = 0
        for class_name, entries in self.semantic_map.items():
            if len(entries) < 2:
                continue
            merged = True
            while merged:
                merged = False
                for i in range(len(entries)):
                    for j in range(i + 1, len(entries)):
                        a, b = entries[i], entries[j]
                        d = math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2)
                        thr = self._consolidate_threshold(a, b)
                        # 尺寸限制只收紧阈值，不扩大固定空间闸。
                        if getattr(self, 'consolidate_use_object_size', False):
                            rr = (float(getattr(a, 'region_radius', 0.0) or 0.0) +
                                  float(getattr(b, 'region_radius', 0.0) or 0.0))
                            if rr > 0.0:
                                thr = min(thr, rr)
                        # 必须互相满足固定空间闸。
                        if not (self.is_consistent(a, b.x, b.y, class_name) and
                                self.is_consistent(b, a.x, a.y, class_name)):
                            continue
                        if d < thr and (a.obs_count >= 2 or b.obs_count >= 2):
                            # 同一采集帧看见的两个条目不并；先模拟 std 再原子提交。
                            if a._observation_keys & b._observation_keys:
                                continue
                            samples = a._obs_xy + b._obs_xy
                            proposed_std = SemanticObjectEntry.samples_std(samples)
                            if not math.isfinite(proposed_std) or proposed_std >= self._merge_std_limit():
                                continue
                            wi, wj = float(a.obs_count), float(b.obs_count)
                            wt = wi + wj
                            a.x = (a.x * wi + b.x * wj) / wt
                            a.y = (a.y * wi + b.y * wj) / wt
                            a.confidence = max(a.confidence, b.confidence)
                            a.obs_count = int(wt)
                            a.first_seen = min(a.first_seen, b.first_seen)
                            if b.timestamp > a.timestamp:
                                a.last_seen_pose = dict(b.last_seen_pose)
                                a.approach_bearing = b.approach_bearing
                            a.timestamp = max(a.timestamp, b.timestamp)
                            a._yaw_sin += b._yaw_sin
                            a._yaw_cos += b._yaw_cos
                            a.yaw = math.atan2(a._yaw_sin, a._yaw_cos)
                            a.evidence = a.evidence+b.evidence
                            if len(a.evidence)>5:a.evidence=a.evidence[:1]+a.evidence[-4:]
                            a._observation_keys |= b._observation_keys
                            a._obs_xy = samples[-30:]
                            a._recompute_std()
                            a.region_radius = float(a.radius)
                            a.persistence = min(1.0, 0.1 + 0.15 * a.obs_count)
                            entries.pop(j)
                            total += 1
                            merged = True
                            break
                    if merged:
                        break
        return total

    def _load_map(self):
        # v10.6.3：全新建图 -> 不加载旧物体层，也不让旧图的 origin_offset 抢先污染
        # 本轮 S 系原点（新原点由 /mapping_origin 提供；缺失时保持 (0,0,0) 并因
        # require_origin 而拒绝写入物体，比"用上一轮的坐标系"安全得多）。
        if self.fresh_start:
            rospy.loginfo('[语义建图%s] fresh_start=true：忽略旧 semantic_map.json，'
                          '本轮从空物体层开始（不加载旧坐标/旧原点）', MAP_VERSION)
            return
        if not os.path.isfile(self.save_path):
            return
        try:
            with open(self.save_path, 'r') as f:
                data = json.load(f)
        except Exception:
            return
        if not isinstance(data, dict):
            return
        meta = data.get('_meta', {})
        if meta and not self.origin_received:
            off = meta.get('origin_offset', {})
            self.origin = {
                'x': float(off.get('x', 0.0)), 'y': float(off.get('y', 0.0)),
                'yaw': float(off.get('yaw', 0.0))}
        loaded = 0
        for key, items in data.items():
            if key.startswith('_') or not isinstance(items, list):
                continue
            for it in items:
                try:
                    x, y = float(it.get('x', 0)), float(it.get('y', 0))
                    conf = float(it.get('confidence', 0.5))
                    obs = int(it.get('obs_count', 1))
                    radius = float(it.get('radius', OBJECT_RADIUS.get(key, DEFAULT_OBJ_RADIUS)))
                    size = it.get('size', None)
                    dims = (size['w'], size['d'], size['h']) if isinstance(size, dict) \
                        else OBJECT_DIMENSIONS.get(key, DEFAULT_DIMENSIONS)
                    yaw = float(it.get('yaw', 0.0))
                    bearing = it.get('approach_bearing', None)
                    e = SemanticObjectEntry(
                        key, x, y, conf, time.time(), radius=radius,
                        dimensions=dims,
                        approach_bearing=(float(bearing) if bearing is not None else None),
                        obj_yaw=yaw)
                    # Preserve the actual viewing side when resuming a saved map.
                    # Missing historical observations carry no viewpoint preference.
                    e.last_seen_pose = {}
                    observer = it.get('last_seen_pose')
                    if isinstance(observer, dict):
                        try:
                            pose = {k: float(observer[k]) for k in ('x', 'y')}
                            pose['yaw'] = float(observer.get('yaw', 0.))
                            if all(math.isfinite(v) for v in pose.values()):
                                e.last_seen_pose = pose
                        except (KeyError, TypeError, ValueError, OverflowError):
                            pass
                    e.instance_uid = it.get('instance_uid') or e.instance_uid
                    e.evidence = [ref for ref in it.get('evidence', []) if isinstance(ref, dict)][:5]
                    e.obs_count = max(1, obs)
                    # v10.7.0：不把落盘里的 obs_count/verified 当作"唯一采集帧"证据。
                    # 旧图的计数无法证明这些观测来自不同帧，恢复它会让未验证条目
                    # 在下次保存时被当成已验证而长期留存；本轮新观测会重新累计。
                    e.position_std = float(it.get('position_std', 0.0))
                    # 旧图的 obs/verified 不证明唯一采集帧；新轮观测重新验证。
                    e.region_radius = float(radius)
                    self.semantic_map.setdefault(key, []).append(e)
                    loaded += 1
                except Exception:
                    continue
        if loaded:
            rospy.loginfo('[语义建图%s] 加载旧物体层 %d 条', MAP_VERSION, loaded)

    def _save_map(self):
        with self._state_lock:
            self._save_map_locked()

    def _save_map_locked(self):
        self._consolidate_clusters()
        try:
            data = {
                '_meta': {
                    'version': MAP_VERSION,
                    'producer_version': 'v10.8.27',
                    'diagnostics': dict(self._diagnostics),
                    'projection_version': 'v10.7.0',
                    'coordinate_convention': dict(COORDINATE_CONVENTION),
                    'coordinate_frame': 'S' if self.origin_offset_enabled else self.map_frame,
                    'origin_offset_enabled': self.origin_offset_enabled,
                    'map_frame': self.map_frame,
                    'base_frame': self.base_frame,
                    'slam': self.slam,
                    'image_mirrored': self.image_mirrored,
                    'camera_laser_yaw_deg': self.camera_laser_yaw_deg,
                    'laser_base_x': self.laser_base_x,
                    'laser_base_y': self.laser_base_y,
                    'laser_base_yaw': self.laser_base_yaw,
                    'map_type': 'layered_topometric',
                    'metric_map': 'maps/home_map.pgm',
                    'rtabmap_db': 'maps/rtabmap.db',
                    'origin_offset': {
                        'x': round(self.origin['x'], 3),
                        'y': round(self.origin['y'], 3),
                        'yaw': round(self.origin['yaw'], 3)},
                }}
            kept = 0
            dropped = 0
            for class_name, entries in self.semantic_map.items():
                stable = [e for e in entries
                          if self._entry_should_keep(class_name, e)]
                dropped += len(entries) - len(stable)
                if not stable:
                    continue
                data[class_name] = []
                for k, entry in enumerate(stable, 1):
                    data[class_name].append({
                        'instance_uid': entry.instance_uid,
                        'evidence': list(entry.evidence),
                        'id': '%s_%d' % (class_name.replace(' ', '_'), k),
                        'x': round(entry.x, 3),
                        'y': round(entry.y, 3),
                        'z': round(entry.z, 3),
                        'yaw': round(entry.yaw, 3),
                        'size': {'w': round(entry.w, 3),
                                 'd': round(entry.d, 3),
                                 'h': round(entry.h, 3)},
                        'radius': round(entry.radius, 3),
                        # v10.6.5：区域半径 —— 本条目代表的"大致方位+范围"。
                        # 导航只需把车送进该区域，再由视觉伺服精确对正。
                        'region_radius': round(float(getattr(
                            entry, 'region_radius', entry.radius)), 3),
                        'confidence': round(entry.confidence, 3),
                        'obs_count': entry.obs_count,
                        'unique_obs_count': entry.unique_obs_count,
                        'position_std': round(entry.position_std, 3),
                        'obs_span_sec': round(entry.obs_span(), 2),
                        'timestamp': entry.timestamp,
                        'first_seen': entry.first_seen,
                        'last_seen_pose': dict(entry.last_seen_pose),
                        'candidate': not self._entry_verified(entry),
                        'verified': self._entry_verified(entry),
                        'layer': CATEGORY_LAYER.get(class_name, 1),
                        'mobility': 'stable' if CATEGORY_LAYER.get(class_name, 1)==2 else 'movable',
                        'localization_reference': CATEGORY_LAYER.get(class_name, 1)==2 and self._entry_verified(entry),
                        'requires_visual_confirmation': True,
                        'approach_bearing': (round(entry.approach_bearing, 3)
                                             if entry.approach_bearing is not None else None),
                    })
                    kept += 1
            os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
            tmp = self.save_path + '.tmp'
            with open(tmp, 'w', newline='\n') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            os.replace(tmp, self.save_path)
            rospy.loginfo('[语义建图%s] 保存物体层: %d 个物体/粗导航候选（滤除 %d 个未达标），严格验证见verified字段',
                          MAP_VERSION, kept, dropped)
        except Exception as e:
            rospy.logwarn('[语义建图%s] 保存失败: %s', MAP_VERSION, str(e))

    def run(self):
        rospy.spin()
        self._save_map()


if __name__ == '__main__':
    try:
        SemanticMapper().run()
    except rospy.ROSInterruptException:
        pass
