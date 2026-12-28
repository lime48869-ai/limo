#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
前沿探索节点 v10.7.0（move_base 驱动 · 本轮 epoch 取消 · wall 超时兜底）
=================================================================================
设计动机（旧版 v8.8 的根因）：
  v8.8 不使用 move_base，而是自研 /cmd_vel（VFH+三级脱困+蠕行），并设
  progress_giveup_time=20s / progress_min_gain=0.5m（20 秒逼近不到 0.5m 就放弃）。
  实车日志显示：几乎每选一个前沿都先"脱困 Lv1/2/3"原地打转，随后
  "朝目标 20~33s 仅接近 0.27~0.49m，疑似不可达，放弃"，真正到达前沿仅 3 次。
  —— 瓶颈在"底层走不动"，不在"前沿选择"。

v10 核心改动：
  1. 移动全部交给 move_base action（SimpleActionClient('move_base', MoveBaseAction)）。
     探索器【不再直接发 /cmd_vel】，不做 VFH / 脱困 / 蠕行。
     /cmd_vel 仅用于启动原地环视(init_scan)与紧急停车。
  2. 前沿检测：订阅 /map(OccupancyGrid)，用 numpy 掩码找 free(0)↔unknown(-1)
     边界栅格，再 BFS 连通域聚簇，过滤小于 frontier_min_size 的簇；
     簇质心向 free 内部内缩 goal_inset 作为目标点。
  3. 几何可达性（flood-fill）：从车位姿所在 free 栅格出发 BFS（只走 free，不穿障碍），
     前沿目标点必须落在可达域内，并顺便得到 BFS 路径长度（米）。
     —— 不再用自研激光物理门（use_laser_gate 已删除），从源头杜绝幽灵前沿。
  4. 前沿选择代价函数：
       cost = w_info_gain*信息增益(负) + w_path_cost*路径长度(正)
              - w_novelty*新颖度 + 重复访问惩罚 + 失败冷却惩罚
     已失败前沿记忆 + 指数退避冷却（cooldown_base 起，封顶 cooldown_max）。
     连续失败 fail_count>=3 或车位姿停滞 stall_time(8s)：强制改选
     "可达、未访问、高信息增益且离当前最远"的前沿，立刻离开当前困局（治原地徘徊）。
  5. 放弃判据（删除 20s/0.5m 激进放弃）：
       move_base 结果 ABORTED/REJECTED -> 标记失败进冷却；
       超时 = goal_timeout_base(90) + 路径长度(m)*goal_timeout_per_meter(10)，封顶 120s；
       超时后 cancel_goal 并记失败。【不再有 progress_giveup_time / progress_min_gain】。
  6. 完成判定（多条件，避免误判）：
       无可达前沿持续 complete_no_frontier_time(60s) 且已探索时间>=min_explore_time(90s)
       且可达区域完成两遍实测覆盖 -> COMPLETE。1200s 超时上报 FAILED_TIMEOUT，保存部分地图。
       完成后发布 /exploration_status "COMPLETE"，由 explore_monitor 自动存图。
  7. 启动初始化：原地慢转一圈（init_scan，init_scan_speed=0.35 rad/s，360°）让前向
     雷达扫到四周；记录建图起点位姿并以 latch 发布到 /mapping_origin(JSON)。

纯逻辑方法（detect_frontiers / flood_fill_reachable / compute_cost 等）只接收
numpy 数组与普通参数，不触碰 ROS 运行时，便于离线单测。
"""

import math
import os
import sys
import json
import threading
import time
from collections import deque

import numpy as np
# In a catkin devel relay, helper modules must resolve beside the actual node.
_source_dir = os.path.dirname(os.path.abspath(__file__))
if sys.path[:1] != [_source_dir]:
    sys.path.insert(0, _source_dir)
from motion_watchdog import angle_delta, wheel_odom_sample
from entry_policy import planned_opening_mask

import rospy
import actionlib
from actionlib_msgs.msg import GoalStatus
from nav_msgs.msg import OccupancyGrid, Odometry
from geometry_msgs.msg import Twist
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from std_msgs.msg import String, Float32

# tf2_ros 获取 map->base_link；Py3 / 离线无 ROS 环境下导入失败则回退 /odom 近似位姿。
try:
    import tf2_ros
    _HAS_TF2 = True
except Exception:  # pragma: no cover - 离线无 ROS
    tf2_ros = None
    _HAS_TF2 = False

# v10.3：conda py38 无法 import Melodic 的 tf2_ros(C++扩展)，引入纯Py3 TF 监听兜底。
try:
    import simple_tf
except Exception:  # 同目录模块；离线/打包异常时允许为空
    simple_tf = None


# ======================================================================
class FrontierExplorerV10(object):
    """move_base 驱动的几何前沿探索器。"""

    # ---------------- 状态机常量 ----------------
    ST_IDLE = 'IDLE'            # 等待 start
    ST_INIT_SCAN = 'INIT_SCAN'  # 原地环视一圈
    ST_EXPLORING = 'EXPLORING'   # 正常选前沿 + move_base
    ST_COMPLETE = 'COMPLETE'     # 完成（存图）
    ST_STOPPED = 'STOPPED'       # 手动 stop

    # v10.2 显式构建版本戳：启动时醒目打印，实车日志可一眼确认跑的是不是这一版
    # （排查“源码已改、实车行为仍旧”的版本漂移问题）。
    CODE_VERSION = "frontier_v10.8.27"

    # 诚实失败状态（explore_monitor 只在 COMPLETE 时自动存图；FAILED_* 不存图）
    FINISH_COMPLETE = "COMPLETE"
    FINISH_FAILED_TIMEOUT = "FAILED_TIMEOUT"   # 达到最大时长仍有前沿/未走完
    FINISH_FAILED_NO_TF = "FAILED_NO_TF"        # 长时间拿不到 map->base_link
    FINISH_STOPPED = "STOPPED"

    # ==================================================================
    # 初始化 / 参数
    # ==================================================================
    def __init__(self):
        # ---------- 参数（从 rospy.get_param 读取，带默认值）----------
        self.max_linear = float(rospy.get_param('~max_linear', 0.2))
        self.max_angular = float(rospy.get_param('~max_angular', 0.4))
        self.goal_tolerance = float(rospy.get_param('~goal_tolerance', 0.3))
        self.map_update_interval = float(rospy.get_param('~map_update_interval', 2.0))

        self.visited_radius = float(rospy.get_param('~visited_radius', 0.8))
        self.frontier_min_size = int(rospy.get_param('~frontier_min_size', 5))
        self.goal_inset = float(rospy.get_param('~goal_inset', 0.45))
        self.reachability_check = bool(rospy.get_param('~reachability_check', True))

        # v10.1.3 破局（受困自救）相关参数
        # 车在“几乎没走出去”时，一次环视找不到可达前沿绝不允许直接判定完成，
        # 必须主动朝可达自由域中最靠近未知的方向推进一小段，换视角再扫。
        self.min_explore_distance = float(rospy.get_param('~min_explore_distance', 2.0))
        # v10.2：破局次数 6→4（目的是换方向而非在同一区域反复试），单次超时 40→30s
        self.breakout_max_attempts = int(rospy.get_param('~breakout_max_attempts', 4))
        self.breakout_min_dist = float(rospy.get_param('~breakout_min_dist', 0.5))
        self.breakout_max_dist = float(rospy.get_param('~breakout_max_dist', 1.3))
        self.breakout_goal_timeout = float(rospy.get_param('~breakout_goal_timeout', 30.0))
        # v10.7.0 后退默认关闭；显式启用仍须后方健康净空和真实里程计。
        self.backup_dist = float(rospy.get_param('~backup_dist', 0.20))
        self.backup_speed = float(rospy.get_param('~backup_speed', 0.10))
        self.backup_max = int(rospy.get_param('~backup_max', 4))
        self.escape_back = bool(rospy.get_param('~escape_back', False))
        self.safety_health_ttl = float(rospy.get_param('~safety_health_ttl', 0.30))
        # 安全相关参数必须有限、范围有界；不允许负速度/NaN 绕过限制。
        limits = {'max_linear': (0.0, 0.20), 'max_angular': (0.0, 1.0),
                  'init_scan_speed': (0.0, 1.0), 'backup_speed': (0.0, 0.15),
                  'backup_dist': (0.0, 0.50), 'safety_health_ttl': (0.0, 1.0)}
        for name, (lo, hi) in limits.items():
            if not hasattr(self, name):
                continue
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError('%s 必须有限' % name)
            setattr(self, name, max(lo, min(hi, value)))
        # 车位姿栅格被误标成非 free 时，在该半径内就近找 free 栅格作为 flood-fill 种子
        self.seed_search_radius_m = float(rospy.get_param('~seed_search_radius_m', 0.4))

        self.cooldown_base = float(rospy.get_param('~cooldown_base', 45.0))
        self.cooldown_max = float(rospy.get_param('~cooldown_max', 300.0))
        self.cooldown_radius = float(rospy.get_param('~cooldown_radius', 1.2))

        self.w_info_gain = float(rospy.get_param('~w_info_gain', 1.0))
        self.w_path_cost = float(rospy.get_param('~w_path_cost', 0.8))
        rospy.loginfo('[探索10816] 文件=%s；入口40/50cm；独立恢复通道+双向恢复', __file__)
        self.w_novelty = float(rospy.get_param('~w_novelty', 1.5))
        # v10.8.29 + v10.9.0: ray-cast expected visibility information gain + heading continuity
        # + external benchmark policies (ig_heading | yamauchi_nearest | largest_frontier)
        self.frontier_policy = str(rospy.get_param('~frontier_policy', 'ig_heading')).lower().strip()
        self.info_gain_raycast = bool(rospy.get_param('~info_gain_raycast', True))
        self.info_gain_range_m = float(rospy.get_param('~info_gain_range_m', 4.0))
        self.min_marginal_ig_cells = max(0, int(rospy.get_param('~min_marginal_ig_cells', 0)))
        self.w_heading = float(rospy.get_param('~w_heading', 0.35))
        self.coverage_cell_size = float(rospy.get_param('~coverage_cell_size', 0.5))
        self.required_coverage_passes = max(1, int(rospy.get_param('~required_coverage_passes', 2)))

        self.goal_timeout_base = float(rospy.get_param('~goal_timeout_base', 90.0))
        self.goal_timeout_per_meter = float(rospy.get_param('~goal_timeout_per_meter', 10.0))
        self.goal_timeout_max = float(rospy.get_param('~goal_timeout_max', 120.0))

        self.complete_no_frontier_time = float(rospy.get_param('~complete_no_frontier_time', 60.0))
        self.min_explore_time = float(rospy.get_param('~min_explore_time', 90.0))
        self.max_explore_time = float(rospy.get_param('~max_explore_time', 1200.0))
        self.stall_time = float(rospy.get_param('~stall_time', 8.0))

        self.semantic_warmup_timeout = float(rospy.get_param('~semantic_warmup_timeout', 0.))
        self._semantic_frames = set()
        rospy.Subscriber('/yolo_detections', String, self._semantic_frame_cb, queue_size=1)
        self.init_scan = bool(rospy.get_param('~init_scan', True))
        # v10.2：启动环视 0.5→0.35rad/s（8Hz 下每帧约 2.5°，前向180°雷达建图更稳）
        self.init_scan_speed = float(rospy.get_param('~init_scan_speed', 0.35))
        # v10.2：进入 EXPLORING 后连续多久拿不到 map->base_link 即诚实失败（不回退 odom）
        self.no_tf_timeout = float(rospy.get_param('~no_tf_timeout', 60.0))

        self.map_frame = rospy.get_param('~map_frame', 'map')
        self.base_frame = rospy.get_param('~base_frame', 'base_link')
        self.odom_frame = str(rospy.get_param('~odom_frame', 'odom')).lstrip('/')
        self.robot_radius = float(rospy.get_param('~robot_radius', 0.18))
        # v10.2 #39 车体可通行腐蚀 + 三档窄门口径：让"几何可达"与 move_base 的 footprint
        # 可通行一致，根治选了 move_base 过不去的窄口、车在门口徘徊乱闯。
        # 车宽 0.25（半宽 0.125）+0.03 余量；res=0.05 时腐蚀半径 ceil(0.155/0.05)=4 格(0.20m)。
        # 数学口径：净宽<0.40m 的口腐蚀后中间无 safe 格→不可达(不进)；0.50m 口中间剩 2 格→可过(窄门)。
        self.footprint_half_width = float(rospy.get_param('~footprint_half_width', 0.125))
        self.safe_extra_margin = float(rospy.get_param('~safe_extra_margin', 0.025))
        self.door_enter_min = float(rospy.get_param('~door_enter_min', 0.40))    # < 此净宽不进
        self.door_narrow_max = float(rospy.get_param('~door_narrow_max', 0.50))  # 此净宽以下为窄门
        self.unentered_openings = []   # v10.2：诚实记录进不去的窄/小门口（世界坐标+宽度+档位）

        # ---------- 话题 ----------
        # v10.3：运动话题可由 launch 指定（建图= /cmd_vel_explore，经安全闸仲裁），默认 raw 向后兼容。
        cmd_vel_topic = rospy.get_param('~cmd_vel_topic', '/cmd_vel_explore')
        self.recovery_pub = rospy.Publisher('/cmd_vel_recovery', Twist, queue_size=1)
        self.cmd_pub = rospy.Publisher(cmd_vel_topic, Twist, queue_size=10)
        self.status_pub = rospy.Publisher('/exploration_status', String, queue_size=1, latch=True)
        self.progress_pub = rospy.Publisher('/exploration_progress', Float32, queue_size=1, latch=True)
        # /mapping_origin latch：建图起点位姿（semantic_mapper 做 origin offset）
        self.origin_pub = rospy.Publisher('/mapping_origin', String, queue_size=1, latch=True)
        # v10.4：运动模式 normal/narrow（latch）。窄门目标前置 narrow，急停节点与
        # motion_mode_manager 订阅后临时降低安全距离/贴边蠕行；穿门后恢复 normal。
        motion_mode_topic = rospy.get_param('~motion_mode_topic', '/motion_mode')
        self.motion_mode_pub = rospy.Publisher(motion_mode_topic, String, queue_size=1, latch=True)
        self.narrow_settle_time = float(rospy.get_param('~narrow_settle_time', 2.0))
        self.motion_mode = 'normal'
        self.motion_mode_pub.publish(String(data='normal'))  # 启动声明安全默认

        # ---------- move_base action 客户端 ----------
        self.move_client = actionlib.SimpleActionClient('move_base', MoveBaseAction)

        # ---------- TF 监听（map->base_link） ----------
        # v10.3：优先官方 tf2_ros；conda py38 无法 import 时用纯Py3 simple_tf（订阅/tf），
        # 保证 py3 节点一定能拿到 map->base_link（根治 FAILED_NO_TF）。
        self.tf_buffer = None
        self.tf_listener = None
        self.tf_kind = None
        if _HAS_TF2:
            try:
                self.tf_buffer = tf2_ros.Buffer()
                self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
                self.tf_kind = 'tf2_ros'
            except Exception as e:
                rospy.logwarn("[v10] tf2_ros 初始化失败，尝试 simple_tf: %s", e)
                self.tf_buffer = None
        if self.tf_buffer is None and simple_tf is not None:
            try:
                self.tf_buffer = simple_tf.SimpleTFBuffer()
                self.tf_kind = 'simple_tf'
                rospy.logwarn("[v10] 已启用纯Py3 TF 监听 simple_tf（替代不可用的 tf2_ros）")
            except Exception as e:
                rospy.logerr("[v10] simple_tf 初始化失败: %s", e)
                self.tf_buffer = None

        # ---------- 状态 ----------
        self.map = None            # np.ndarray (height, width)，值 -1/0/100
        self.map_info = None       # nav_msgs/MapMetaData
        self.odom = None
        self._odom_wall = None
        self._odom_capture = self._wheel_pose = None
        self._odom_lock = threading.Lock()
        self.state = self.ST_IDLE
        self.finished = False

        # 运动 / 目标
        self.active_goal = False       # move_base 目标是否在执行
        self.goal_deadline = None      # monotonic 秒，本次目标超时时刻
        self.goal_path_len = 0.0       # 本次目标 BFS 路径长度（米），用于算超时
        self.goal_world = None         # (wx, wy, yaw) 当前目标

        # 统计 / 记忆
        self.explore_start_time = None
        self.consecutive_fail = 0      # 连续失败计数（>=3 触发强制逃逸选点）
        self.no_frontier_since = None  # 无可达前沿的起始时刻
        from task_progress import Coverage
        self._coverage = Coverage(size=self.coverage_cell_size,
                                  required_passes=self.required_coverage_passes)
        self._coverage_excluded = []
        self.coverage_clearance_m = float(rospy.get_param('~coverage_clearance_m', 0.32))
        self._breadcrumbs = []
        self._return_cooldowns = []
        self._no_goal_retry_at = 0.
        self._stuck_anchor = None
        self._stuck_since = None
        self._recovery_calls = 0
        self._stuck_recovery_base = 0
        self.visited_cells = set()     # 已访问栅格（车位姿栅格 + visited_radius 膨胀）
        self.failed_frontiers = []     # [{'x','y','t','backoff'}] 已失败前沿中心（世界系）
        self.mapping_origin = None    # 建图起点 (x, y, yaw)
        self.last_pose = None          # (rx, ry) 用于停滞检测
        self.last_pose_time = None
        self.last_unknown_count = None
        self.unknown_stable_since = None

        # v10.1.3 位移统计 / 破局自救 / 诊断
        self.start_pose_xy = None      # 建图起点 (x, y)，用于判定是否真正“走出去”
        self.max_displacement = 0.0    # 本轮距建图起点的最大直线位移（米）
        self.total_path = 0.0          # 本轮累计行驶里程（米）
        self.last_step_xy = None       # 上一周期车位姿（里程积分）
        self.breakout_count = 0        # 已发起的破局（受困自救）目标次数
        self.backup_count = 0
        self.rescan_done = False       # 破局耗尽后是否已补做过一次慢速环视
        self.pose_source = 'none'      # 当前位姿来源：tf / odom / none
        self.goal_kind = 'frontier'    # 当前目标类型：frontier / breakout
        self.last_select_diag = {}     # 最近一次选点诊断（供日志输出）
        self.last_diag_time = None     # 诊断日志节流
        self.last_tfwarn_time = None   # TF 不可用告警节流
        # v10.2 诚实失败：本次结束状态 COMPLETE / FAILED_TIMEOUT / FAILED_NO_TF
        self.finish_status = self.FINISH_COMPLETE
        self.no_pose_since = None      # 连续拿不到 map->base_link 位姿的起始时刻
        self._blocked_req = False
        self._run_lock = threading.RLock()
        self._run_local = threading.local()
        self.run_epoch = 0
        self.cancel_event = threading.Event()
        self.permit_epoch = -1
        self.permit_stopped = True
        self.explore_start_wall = None
        self.safety_health = None
        self.safety_health_stamp = None
        self._scan_fault = False
        if not math.isfinite(self.init_scan_speed):
            raise ValueError('init_scan_speed 必须有限')
        self.init_scan_speed = max(0.0, min(1.0, self.init_scan_speed))
        for name, value in vars(self).items():
            if type(value) in (float, int) and (not math.isfinite(value) or value < 0) \
                    and name != 'permit_epoch':
                raise ValueError('%s 参数必须有限且非负' % name)
        rospy.Subscriber('/map', OccupancyGrid, self._map_cb)
        self._drive_integral = (time.monotonic(), 0., 0.)
        rospy.Subscriber('/cmd_vel', Twist, self._actual_velocity_cb, queue_size=1)
        rospy.Subscriber('/odom', Odometry, self._odom_cb, queue_size=1)
        rospy.Subscriber('/explore_command', String, self._command_cb)
        rospy.Subscriber('/motion_permit', String, self._permit_cb)
        rospy.Subscriber('/safety_status', String, self._safety_status_cb)
        from task_progress import RetreatAdvice
        self._retreat_advice = RetreatAdvice()
        rospy.Subscriber('/safety/retreat', String,
            lambda msg: self._retreat_advice.receive(msg.data, time.monotonic()), queue_size=1)
        rospy.Subscriber('/safety/health', String, self._safety_health_cb)

        # 等待 move_base 与首帧地图
        rospy.loginfo("[v10] 等待 move_base server 与首帧 /map ...")
        self.move_client.wait_for_server(timeout=rospy.Duration(15.0))
        rospy.loginfo("[v10] 参数: 超时%.0f+%.0f/m(<=%.0f) | 冷却%.0f~%.0f | "
                      "权重 ig%.1f/pc%.1f/nov%.1f | 完成无前沿%.0fs/min%.0fs/max%.0fs",
                      self.goal_timeout_base, self.goal_timeout_per_meter, self.goal_timeout_max,
                      self.cooldown_base, self.cooldown_max,
                      self.w_info_gain, self.w_path_cost, self.w_novelty,
                      self.complete_no_frontier_time, self.min_explore_time, self.max_explore_time)
        # v10.2：醒目打印构建版本戳，实车日志可一眼确认跑的是哪一版
        rospy.logwarn("=" * 22 + " %s " + "=" * 22, self.CODE_VERSION)

    # ==================================================================
    # 回调
    # ==================================================================
    def _map_cb(self, msg):
        """接收 /map，重塑为 (height, width) 的 numpy 数组。"""
        try:
            info = msg.info
            if (info.width <= 0 or info.height <= 0 or info.resolution <= 0
                    or not all(math.isfinite(v) for v in
                               (info.resolution, info.origin.position.x, info.origin.position.y))):
                raise ValueError('地图参数无效')
            raw = np.asarray(msg.data)
            if (not np.all(np.isfinite(raw)) or np.any(raw < -1) or np.any(raw > 100)
                    or np.any(raw != np.floor(raw))):
                raise ValueError('OccupancyGrid must contain integers in [-1,100]')
            raw = raw.reshape(msg.info.height, msg.info.width)
            # Cartographer publishes probabilities, not only {-1,0,100}.
            self.map = np.where(raw == -1, -1, np.where(raw <= 25, 0, 100)).astype(np.int8)
            rospy.loginfo_throttle(10, '[地图1083] raw_zero=%d free_le25=%d unknown=%d',
                int(np.count_nonzero(raw == 0)), int(np.count_nonzero(self.map == 0)),
                int(np.count_nonzero(raw == -1)))
            known = raw[raw >= 0]
            if known.size:
                rospy.loginfo_throttle(10, '[地图1084] known_min=%d known_max=%d free_le49=%d',
                    int(known.min()), int(known.max()), int(np.count_nonzero((raw >= 0) & (raw <= 49))))
            self.map_info = msg.info
        except Exception as e:
            self.map = self.map_info = None
            self._cancel_goal_safe()
            self._stop_robot()
            rospy.logwarn_throttle(5.0, "[v10] /map 重塑失败: %s", e)

    def _actual_velocity_cb(self, msg):
        now = time.monotonic()
        last, velocity, total = self._drive_integral
        # Integrate the previous command over its measured, bounded lifetime.
        total += max(0., velocity)*min(.3, max(0., now-last))
        self._drive_integral = (now, float(msg.linear.x), total)

    def _pushing_without_motion(self, pose):
        if pose is None or not hasattr(self, '_drive_integral'):
            return False
        now = time.monotonic()
        total = self._drive_integral[2]
        anchor = getattr(self, '_drive_anchor', None)
        if anchor is None:
            self._drive_anchor = (pose[0], pose[1], total, now)
            return False
        expected = total-anchor[2]
        if expected < .10 or now-anchor[3] < 1.:
            return False
        if math.hypot(pose[0]-anchor[0], pose[1]-anchor[1]) >= expected*.5:
            self._drive_anchor = (pose[0], pose[1], total, now)
            return False
        return True

    def _odom_cb(self, msg):
        lock = getattr(self, '_odom_lock', None) or self._run_lock
        with lock:
            try:
                stamp, pose = wheel_odom_sample(msg, rospy.Time.now().to_sec(), time.monotonic(),
                                                .30, self.odom_frame, self.base_frame.lstrip('/'))
            except (AttributeError, ValueError, TypeError, OverflowError):
                self.odom = self._odom_wall = self._wheel_pose = None
                return
            if self._odom_capture is None or stamp > self._odom_capture:
                self.odom, self._odom_capture, self._odom_wall = msg, stamp, pose[3]
                self._wheel_pose = pose

    def _measured_wheel_pose(self):
        lock = getattr(self, '_odom_lock', None) or self._run_lock
        with lock:
            p = self._wheel_pose
            return p[:3] if p is not None and 0 <= time.monotonic()-p[3] <= .30 else None

    def _command_cb(self, msg):
        """接收 /explore_command：start/stop/finish/save。"""
        cmd = (msg.data or '').strip().lower()
        if cmd == 'start':
            rospy.logwarn("[v10] 收到 start，开始探索")
            self._reset_run()
        elif cmd == 'stop':
            self._stop_run()
        elif cmd in ('finish', 'save', 'complete', 'done'):
            rospy.logwarn("[v10] 收到手动收尾命令(%s)，结束探索并保存地图", cmd)
            self._finish_exploration('手动收尾', 'MANUAL_FINISH')

    def _stop_run(self):
        with self._run_lock:
            self.cancel_event.set()
            self.state = self.ST_STOPPED
            self.finish_status = self.FINISH_STOPPED
            self._cancel_goal_safe()
            self._stop_robot()
            self._publish_status('STOPPED')

    def _permit_cb(self, msg):
        with self._run_lock:
            try:
                permit = json.loads(msg.data)
                epoch, cmd = permit['epoch'], permit['cmd']
                if type(epoch) is not int or epoch < 0 or cmd not in ('stop', 'resume'):
                    raise ValueError('无效许可')
            except (ValueError, TypeError, KeyError):
                self.permit_stopped = True
                self._stop_run()
                return
            if epoch < self.permit_epoch:
                return
            if cmd == 'stop':
                self.permit_epoch = epoch
                self.permit_stopped = True
                self._stop_run()
            elif epoch > self.permit_epoch:
                self.permit_epoch = epoch
                self.permit_stopped = False
                self.odom = self._odom_wall = self._odom_capture = self._wheel_pose = None
                # resume 只恢复许可，不自动复活被取消的探索；仍需显式 start。

    def _safety_status_cb(self, msg):
        label = (msg.data or '').strip().upper()
        with self._run_lock:
            if label in ('SCAN_STALE', 'INVALID', 'SCAN_INVALID'):
                self._scan_fault = True
                self._blocked_req = True
                self._cancel_goal_safe()
                self._stop_robot()
            elif label == 'BLOCKED':
                self._blocked_req = True
                # Stop the action now; preserve goal snapshot until failure accounting.
                if self.active_goal:
                    self.move_client.cancel_goal()
                self._stop_robot()
            elif label in ('OK', 'EMERGENCY'):
                self._scan_fault = False
        self._scan_partial_reason = None

    def _safety_health_cb(self, msg):
        with self._run_lock:
            try:
                health = json.loads(msg.data)
                if any(type(health[k]) is not bool for k in
                       ('healthy', 'front_clear', 'rear_clear', 'spin_clear')):
                    raise ValueError('无效健康字段')
                if health.get('mode') not in ('normal', 'narrow'):
                    raise ValueError('无效运动模式')
                for key in ('age', 'min', 'front_min', 'rear_min', 'valid_beams'):
                    if key in health and health[key] is not None and \
                            (not math.isfinite(health[key]) or health[key] < 0):
                        raise ValueError('无效诊断数值')
                if health['healthy'] and 'age' in health and \
                        (health['age'] is None or health['age'] > self.safety_health_ttl):
                    raise ValueError('扫描已过期')
                if health['healthy'] and not health['front_clear']:
                    if getattr(self, '_front_blocked_since', None) is None:
                        self._front_blocked_since = time.monotonic()
                else:
                    self._front_blocked_since = None
                self.safety_health = health
                self.safety_health_stamp = time.monotonic()
                self._scan_fault = not health['healthy']
            except (ValueError, TypeError, KeyError):
                self.safety_health = None
                self.safety_health_stamp = None
                self._scan_fault = True
            if self._scan_fault:
                self._blocked_req = True
                self._cancel_goal_safe()
                self._stop_robot()

    def _cancelled(self, token=None):
        token = token or getattr(self._run_local, 'token', None)
        return (self.cancel_event.is_set() or self.state in (self.ST_STOPPED, self.ST_COMPLETE)
                or (token is not None and (token[0] != self.run_epoch or token[1].is_set())))

    def _motion_allowed(self, direction):
        health = self.safety_health
        stamp = self.safety_health_stamp
        return (not self.permit_stopped and not self._scan_fault and health is not None
                and stamp is not None and 0.0 <= time.monotonic()-stamp <= self.safety_health_ttl
                and health['healthy'] and (direction is None or health.get(direction) is True))

    def _run_expired(self):
        return (self.explore_start_wall is not None
                and time.monotonic()-self.explore_start_wall >= self.max_explore_time)

    def _wait_cancelable(self, seconds):
        token = (getattr(self._run_local, 'token', None) or (self.run_epoch, self.cancel_event))
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if self._cancelled(token) or self._run_expired() or not self._motion_allowed(None):
                self._stop_robot()
                return False
            token[1].wait(min(0.05, max(0.0, deadline-time.monotonic())))
        return not self._cancelled(token) and not self._run_expired() and self._motion_allowed(None)

    def _reset_run(self):
        """取消旧 epoch 和旧目标；清空本轮状态，不让旧动作在新 start 后复活。"""
        with self._run_lock:
            self.cancel_event.set()
            self._cancel_goal_safe()
            self._stop_robot()
            self.run_epoch += 1
            self.cancel_event = threading.Event()
            self.consecutive_fail = 0
            self.no_frontier_since = None
            self.explore_start_time = rospy.Time.now()
            self.explore_start_wall = time.monotonic()
            self.start_pose_xy = None
            self.max_displacement = self.total_path = 0.0
            self.last_step_xy = None
            self.breakout_count = self.backup_count = 0
            self.rescan_done = False
            self.last_select_diag = {}
            self.last_diag_time = self.last_tfwarn_time = None
            self.finish_status = self.FINISH_COMPLETE
            self.no_pose_since = None
            self.unentered_openings = []
            from task_progress import Coverage
            self._coverage = Coverage(
                size=getattr(self, 'coverage_cell_size', 0.5),
                required_passes=getattr(self, 'required_coverage_passes', 2))
            self._coverage_excluded = []
            self._breadcrumbs = []
            self._return_cooldowns = []
            self._no_goal_retry_at = 0.
            self._stuck_anchor = None
            self._stuck_since = None
            self._recovery_calls = 0
            self._stuck_recovery_base = 0
            self.visited_cells = set()
            self.failed_frontiers = []
            self.mapping_origin = None
            self.last_pose = self.last_pose_time = None
            self.last_unknown_count = self.unknown_stable_since = None
            self.goal_world = self.goal_deadline = None
            self.goal_kind = 'frontier'
            self.goal_path_len = 0.0
            self.finished = False
            self._blocked_req = False
            self.state = self.ST_INIT_SCAN if self.init_scan else self.ST_EXPLORING

    # ==================================================================
    # 位姿获取（只认 TF map->base_link；v10.2 删除 /odom 回退）
    # ==================================================================
    def get_pose(self):
        """
        返回当前车位姿 (x, y, yaw)，map 系。
        v10.2：探索/选点在 /map 上进行，就必须使用 map->base_link，绝不在 TF 缺失时
        偷偷回退到 odom（map->odom 会被回环修正，回退会导致选点/坐标错乱）。
        TF 不可用时返回 None，由主循环本轮跳过选点（不判完成）。
        """
        if self.tf_buffer is None:
            self.pose_source = 'none'
            return None
        try:
            tf = self.tf_buffer.lookup_transform(
                self.map_frame, self.base_frame,
                rospy.Time(0), rospy.Duration(0.2))
            x = tf.transform.translation.x
            y = tf.transform.translation.y
            q = tf.transform.rotation
            if not all(math.isfinite(v) for v in (x, y, q.x, q.y, q.z, q.w)) \
                    or q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w <= 1e-12:
                raise ValueError('TF 位姿无效')
            yaw = math.atan2(
                2.0 * (q.w * q.z + q.x * q.y),
                1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            self.pose_source = 'tf'
            return (x, y, yaw)
        except Exception as e:
            # 节流提示 TF 不可用（避免刷屏）；本轮不选点，不回退 odom
            now = rospy.Time.now()
            if self.last_tfwarn_time is None or \
                    (now - self.last_tfwarn_time).to_sec() > 5.0:
                rospy.logwarn_throttle(5.0,
                    "[v10] map->base_link TF 不可用，本轮暂停选点(不回退 odom): %s", e)
                self.last_tfwarn_time = now
            self.pose_source = 'none'
            return None

    # ==================================================================
    # 坐标换算（世界 <-> 栅格）
    # ==================================================================
    def world_to_grid(self, wx, wy):
        """世界坐标 -> 栅格 (gx, gy)。无地图时返回 (0,0)。"""
        if self.map_info is None:
            return (0, 0)
        res = self.map_info.resolution
        ox = self.map_info.origin.position.x
        oy = self.map_info.origin.position.y
        gx = int(math.floor((wx - ox) / res))
        gy = int(math.floor((wy - oy) / res))
        return (gx, gy)

    def grid_to_world(self, gx, gy):
        """栅格 -> 世界坐标（取栅格中心）。"""
        res = self.map_info.resolution
        ox = self.map_info.origin.position.x
        oy = self.map_info.origin.position.y
        wx = ox + (gx + 0.5) * res
        wy = oy + (gy + 0.5) * res
        return (wx, wy)

    # ==================================================================
    # 纯逻辑：前沿检测（离线可测）
    # ==================================================================
    @staticmethod
    def detect_frontiers(grid, width, height, min_size=5):
        """
        在占据栅格图上检测前沿簇。
        参数:
            grid:  np.ndarray, shape=(height, width)，值语义：0=free, -1=unknown, 其余=occupied
            width, height: 栅格图宽/高
            min_size: 簇最小栅格数，小于此值的簇丢弃
        返回:
            list[dict]，每个元素:
                {'cells': [(gx, gy), ...],   # 该簇的 free 边界栅格
                 'size':  int}               # 栅格数（信息增益原始量）
        说明: free 且四邻域存在 unknown 的栅格才是前沿；再做 4 连通域 BFS 聚簇。
        """
        grid = np.asarray(grid)
        free = (grid == 0)
        unknown = (grid == -1)
        if free.sum() == 0 or unknown.sum() == 0:
            return []

        # free 栅格若四邻域有 unknown，则它是前沿栅格
        fmask = np.zeros((height, width), dtype=bool)
        if height > 1:
            fmask[1:, :] |= free[1:, :] & unknown[:-1, :]
            fmask[:-1, :] |= free[:-1, :] & unknown[1:, :]
        if width > 1:
            fmask[:, 1:] |= free[:, 1:] & unknown[:, :-1]
            fmask[:, :-1] |= free[:, :-1] & unknown[:, 1:]
        fmask &= free

        visited = np.zeros((height, width), dtype=bool)
        clusters = []
        for sy in range(height):
            for sx in range(width):
                if not fmask[sy, sx] or visited[sy, sx]:
                    continue
                # BFS 4 连通聚簇
                cells = []
                q = deque()
                q.append((sx, sy))
                visited[sy, sx] = True
                while q:
                    gx, gy = q.popleft()
                    cells.append((gx, gy))
                    for nx, ny in ((gx + 1, gy), (gx - 1, gy), (gx, gy + 1), (gx, gy - 1)):
                        if 0 <= nx < width and 0 <= ny < height:
                            if fmask[ny, nx] and not visited[ny, nx]:
                                visited[ny, nx] = True
                                q.append((nx, ny))
                if len(cells) >= min_size:
                    clusters.append({'cells': cells, 'size': len(cells)})
        return clusters

    # ==================================================================
    # 纯逻辑：车体可通行腐蚀掩码 / 窄门口宽估计（v10.2 #39，离线可测）
    # ==================================================================
    @staticmethod
    def _cell_passable(passable, grid, x, y):
        """该栅格是否允许车中心占据：有 safe 掩码按掩码，否则按 free(0)。"""
        if passable is not None:
            return bool(passable[y, x])
        return grid[y, x] == 0

    @staticmethod
    def build_safe_mask(grid, width, height, erode_cells):
        """free 栅格按车体圆盘半径 erode_cells 腐蚀：仅当圆盘内全部为 free 时该格才 safe。
        unknown/occ 一律不可压，图外按障碍处理（边缘保守）。纯 numpy 偏移 AND，无 scipy 依赖。"""
        free = (grid == 0)
        if erode_cells <= 0:
            return free.copy()
        r = int(erode_cells)
        padded = np.zeros((height + 2 * r, width + 2 * r), dtype=bool)
        padded[r:r + height, r:r + width] = free
        safe = free.copy()
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx == 0 and dy == 0:
                    continue
                if dx * dx + dy * dy <= r * r:
                    safe &= padded[r + dy:r + dy + height, r + dx:r + dx + width]
        return safe

    @staticmethod
    def classify_opening(width_m, enter_min=0.40, narrow_max=0.50):
        """入口净宽小于 enter_min 时拒绝，至 narrow_max（含）为谨慎区。"""
        if width_m < enter_min:
            return 'too_small'
        if width_m <= narrow_max:
            return 'narrow'
        return 'normal'

    @staticmethod
    def route_opening_width(grid, gx, gy, resolution, dist):
        """Width estimate along one BFS route, including doorways before the goal.

        This only selects a cautious mode. TEB remains responsible for the
        actual trajectory and polygon feasibility, including rotated doors.
        """
        width = float('inf')
        while (gx, gy) in dist:
            width = min(width, FrontierExplorerV10.estimate_opening_width(
                grid, gx, gy, resolution))
            d = dist[(gx, gy)]
            if d == 0:
                return width
            previous = [(x, y) for x, y in ((gx-1, gy), (gx+1, gy), (gx, gy-1), (gx, gy+1))
                        if dist.get((x, y)) == d-1]
            if not previous:
                return 0.0
            gx, gy = previous[0]
        return 0.0

    @staticmethod
    def estimate_opening_width(grid, gx, gy, resolution, max_cells=None):
        """估计 (gx,gy) 处横向/纵向连续 free 开口的较小净宽（米）。
        门洞处沿墙方向被两侧障碍夹住、跨度即门宽（小于行进方向进深），故取两轴较小值。"""
        h, w = grid.shape
        if max_cells is None:
            max_cells = max(1, int(math.ceil(1.0 / max(resolution, 1e-6))))

        def run(dx, dy):
            cnt = 1
            x, y = gx + dx, gy + dy
            steps = 0
            while 0 <= x < w and 0 <= y < h and grid[y, x] == 0 and steps < max_cells:
                cnt += 1
                x += dx
                y += dy
                steps += 1
            x, y = gx - dx, gy - dy
            steps = 0
            while 0 <= x < w and 0 <= y < h and grid[y, x] == 0 and steps < max_cells:
                cnt += 1
                x -= dx
                y -= dy
                steps += 1
            return cnt * resolution

        return min(run(1, 0), run(0, 1))

    # ==================================================================
    # 纯逻辑：flood-fill 可达性（离线可测）
    # ==================================================================
    @staticmethod
    def flood_fill_reachable(grid, start_gx, start_gy, width, height, passable=None):
        """
        从起点栅格出发，只沿 free(0) 栅格 BFS（不穿障碍），求几何可达域与距离场。
        参数:
            grid:        np.ndarray (height, width)
            start_gx, start_gy: 起点栅格
            width, height: 图尺寸
        返回:
            (reachable_set, dist_dict)
            reachable_set: set[(gx,gy)]  所有可达 free 栅格
            dist_dict:     {(gx,gy): int}  从起点到该栅格的 BFS 步数（4 邻域）
        说明: 起点本身若不是 free 或越界，返回 (空set, 空dict)。
        """
        reachable = set()
        dist = {}
        if not (0 <= start_gx < width and 0 <= start_gy < height):
            return reachable, dist
        if not FrontierExplorerV10._cell_passable(passable, grid, start_gx, start_gy):
            return reachable, dist
        q = deque()
        q.append((start_gx, start_gy))
        reachable.add((start_gx, start_gy))
        dist[(start_gx, start_gy)] = 0
        while q:
            gx, gy = q.popleft()
            d = dist[(gx, gy)]
            for nx, ny in ((gx + 1, gy), (gx - 1, gy), (gx, gy + 1), (gx, gy - 1)):
                if 0 <= nx < width and 0 <= ny < height:
                    if (nx, ny) not in reachable and FrontierExplorerV10._cell_passable(passable, grid, nx, ny):
                        reachable.add((nx, ny))
                        dist[(nx, ny)] = d + 1
                        q.append((nx, ny))
        return reachable, dist

    # ==================================================================
    # 纯逻辑：flood-fill 种子就近容错（离线可测）
    # ==================================================================
    @staticmethod
    def nearest_free_seed(grid, gx, gy, width, height, radius_cells, passable=None,
                          doorway_mask=None):
        """
        车位姿栅格若被误标成非 free（车自身点/噪点），在 radius_cells 内 BFS
        找最近的 free 栅格作为 flood-fill 种子，避免“车下不是自由格→整片不可达”。
        返回 (sx, sy, moved)：
          - 原栅格即 free：(gx, gy, False)
          - 邻近找到 free：(sx, sy, True)
          - 找不到：(None, None, False)
        """
        if not (0 <= gx < width and 0 <= gy < height):
            return None, None, False
        if doorway_mask is not None and grid[gy, gx] == 0 and not doorway_mask[gy, gx]:
            return None, None, False
        if FrontierExplorerV10._cell_passable(passable, grid, gx, gy):
            return gx, gy, False
        if radius_cells <= 0:
            return None, None, False
        q = deque([(gx, gy, 0)])
        seen = {(gx, gy)}
        while q:
            x, y, d = q.popleft()
            if d >= radius_cells:
                continue
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if 0 <= nx < width and 0 <= ny < height and (nx, ny) not in seen:
                    seen.add((nx, ny))
                    if doorway_mask is not None and not doorway_mask[ny, nx]:
                        continue
                    if FrontierExplorerV10._cell_passable(passable, grid, nx, ny):
                        return nx, ny, True
                    q.append((nx, ny, d + 1))
        return None, None, False

    # ==================================================================
    # 纯逻辑：前沿簇“可达回退”选点（离线可测）
    # ==================================================================
    @staticmethod
    def cluster_reachable_goal(grid, cells, reachable, dist, resolution, inset_m):
        """
        标准内缩点不可达时的回退：在“簇边界 cells ∪ 朝 free 内缩 BFS 到的栅格”中，
        挑选属于 flood-fill 可达域的 free 栅格作为目标，避免单个内缩点落洞就丢整簇。
        选择优先级：① 最靠近未知边界（内缩 depth 最小，能最快看到新区域）；
                    ② 同等 depth 下离车 BFS 距离更大（更靠外）。
        返回 (gx, gy) 或 None（该簇确实不可达）。
        """
        if not cells:
            return None
        # 首选标准内缩点（与原行为一致，开阔图下直接命中）
        inset = FrontierExplorerV10.inset_goal_cell(grid, cells, resolution, inset_m)
        if inset is not None and inset in reachable:
            return inset

        height, width = grid.shape
        inset_cells = max(1, int(round(inset_m / max(resolution, 1e-6))))
        depth = {}
        q = deque()
        for (x, y) in cells:
            if 0 <= x < width and 0 <= y < height and grid[y, x] == 0:
                depth[(x, y)] = 0
                q.append((x, y))
        while q:
            x, y = q.popleft()
            d = depth[(x, y)]
            if d > inset_cells:
                continue
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if 0 <= nx < width and 0 <= ny < height and grid[ny, nx] == 0 \
                        and (nx, ny) not in depth:
                    depth[(nx, ny)] = d + 1
                    q.append((nx, ny))

        cand = [c for c in depth if c in reachable]
        if not cand:
            return None
        return min(cand, key=lambda c: (depth[c], -dist.get(c, 0)))

    # ==================================================================
    # 纯逻辑：卡住后是否主动短后退（离线可测）
    # ==================================================================
    @staticmethod
    def backup_decision(kind, consecutive_fail, backup_count, backup_max):
        """破局点失败不后退；后退次数封顶；标准前沿失败(连续失败>=1)才后退。"""
        if kind == 'breakout':
            return False
        if backup_count >= backup_max:
            return False
        return consecutive_fail >= 1

    # ==================================================================
    # 纯逻辑：破局（受困自救）目标选择（离线可测）
    # ==================================================================
    @staticmethod
    def breakout_target(grid, reachable, dist, width, height, resolution,
                        min_m, max_m):
        """
        无标准可达前沿（自由域被障碍圈死/门洞尚未 raytrace 打通）时，在可达自由域内
        选一个朝未知方向推进的近距安全目标，让车走近后换视角重新扫描：
          ① 优先距车 [min_m, max_m]、8 邻域 unknown 栅格更多、离车更远的 free 栅格；
          ② 自由域过小（环带无点）时退而取可达域内离车最远(>=0.2m)的 free 栅格。
        目标点本身必为 free，规划只在可达自由域内，安全不撞物。
        返回 (gx, gy) 或 None。
        """
        def unknown_neighbors(x, y):
            cnt = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = x + dx, y + dy
                    if not (0 <= nx < width and 0 <= ny < height):
                        cnt += 1
                        continue
                    if grid[ny, nx] == -1:
                        cnt += 1
            return cnt

        ring = []
        for (x, y) in reachable:
            dm = dist.get((x, y), 0) * resolution
            if min_m <= dm <= max_m:
                ring.append((x, y, unknown_neighbors(x, y), dist.get((x, y), 0)))
        if ring:
            x, y, _, _ = max(ring, key=lambda t: (t[2], t[3]))
            return (x, y)
        far = [(c, d) for c, d in dist.items() if d * resolution >= 0.2]
        if far:
            c, _ = max(far, key=lambda t: t[1])
            return c
        return None

    # ==================================================================
    # 纯逻辑：目标点内缩（朝 free 内部 inset_m）（离线可测）
    # ==================================================================
    @staticmethod
    def inset_goal_cell(grid, cluster_cells, resolution, inset_m):
        """
        给定前沿簇栅格，把目标点从未知边界朝 free 内部内缩 inset_m。
        做法：以簇内所有 free 栅格为种子，在 free 区域内 BFS 推进 inset_cells 步，
              取该深度上离簇质心最近的 free 栅格作为目标点。
        参数:
            cluster_cells: list[(gx,gy)]  前沿簇 free 栅格
            resolution:    栅格分辨率（米/格）
            inset_m:       内缩距离（米）
        返回:
            (gx, gy) 目标栅格；无法内缩时退化为离质心最近的簇内栅格；簇空返回 None。
        """
        if not cluster_cells:
            return None
        height, width = grid.shape
        inset_cells = max(1, int(round(inset_m / max(resolution, 1e-6))))

        # 簇质心（栅格坐标）
        cgx = sum(c[0] for c in cluster_cells) / float(len(cluster_cells))
        cgy = sum(c[1] for c in cluster_cells) / float(len(cluster_cells))

        seed_set = set(cluster_cells)
        frontier_cells = [None] * (inset_cells + 1)
        visited = {}
        q = deque()
        for (gx, gy) in cluster_cells:
            visited[(gx, gy)] = 0
            q.append((gx, gy))
        # BFS 在 free 内推进
        while q:
            gx, gy = q.popleft()
            d = visited[(gx, gy)]
            if d > inset_cells:
                continue
            for nx, ny in ((gx + 1, gy), (gx - 1, gy), (gx, gy + 1), (gx, gy - 1)):
                if 0 <= nx < width and 0 <= ny < height and grid[ny, nx] == 0 \
                        and (nx, ny) not in visited:
                    visited[(nx, ny)] = d + 1
                    q.append((nx, ny))

        # 收集 depth == inset_cells 的候选（不足则用最深的）
        best = None
        best_d2 = None
        target_d = inset_cells
        candidates = [(c, d) for c, d in visited.items() if d == target_d]
        if not candidates:
            # 自由空间太浅，用可达的最深层
            maxd = max(visited.values()) if visited else 0
            candidates = [(c, d) for c, d in visited.items() if d == maxd]
        for (gx, gy), _d in candidates:
            d2 = (gx - cgx) ** 2 + (gy - cgy) ** 2
            if best_d2 is None or d2 < best_d2:
                best_d2 = d2
                best = (gx, gy)
        return best if best is not None else (cluster_cells[0][0], cluster_cells[0][1])

    # ==================================================================
    # 纯逻辑：代价函数（离线可测）
    # ==================================================================
    @staticmethod
    def raycast_info_gain(grid, gx, gy, width, height, res, max_range_m=4.0, num_rays=16):
        """Estimate expected unknown-cell visibility gain from viewpoint (gx, gy).

        Casts sparse 2D rays up to max_range_m, terminating on occupied cells
        (>= 50) so unknown space behind real walls is not over-counted.
        """
        max_steps = max(2, int(round(float(max_range_m) / max(float(res), 1e-3))))
        n_rays = max(8, int(num_rays))
        seen_unknown = set()
        for k in range(n_rays):
            ang = 2.0 * math.pi * k / float(n_rays)
            ca, sa = math.cos(ang), math.sin(ang)
            for s in range(1, max_steps + 1):
                nx = int(round(gx + ca * s))
                ny = int(round(gy + sa * s))
                if not (0 <= nx < width and 0 <= ny < height):
                    break
                val = int(grid[ny, nx])
                if val >= 50:
                    break
                if val < 0:
                    seen_unknown.add((nx, ny))
        return len(seen_unknown)

    @staticmethod
    def compute_cost(path_len_m, info_gain_norm, visited_penalty, fail_penalty,
                     novelty_m, novelty_ref_m=3.0,
                     w_info_gain=1.0, w_path_cost=0.8, w_novelty=1.5,
                     heading_diff_rad=0.0, w_heading=0.0):
        """
        计算前沿选择代价，【值越小越优】。
            cost = w_path_cost*路径长度  -  w_info_gain*信息增益归一
                   -  w_novelty*(新颖度/novelty_ref)  +  w_heading*(|Δθ|/π)
                   +  重复访问惩罚  +  失败冷却惩罚
        """
        novelty_norm = novelty_m / max(novelty_ref_m, 1e-6)
        heading_pen = float(w_heading) * (abs(float(heading_diff_rad)) / math.pi)
        return (w_path_cost * path_len_m
                - w_info_gain * info_gain_norm
                - w_novelty * novelty_norm
                + heading_pen
                + visited_penalty
                + fail_penalty)

    # ==================================================================
    # 前沿选择（运行时，组合纯逻辑方法）
    # ==================================================================
    def _is_in_cooldown(self, wx, wy, now):
        """
        判断某世界坐标点是否落在某已失败前沿的冷却期内。
        返回 (in_cooldown, fail_penalty)。
        """
        penalty = 0.0
        in_cd = False
        for f in self.failed_frontiers:
            dist = math.hypot(wx - f['x'], wy - f['y'])
            if dist > self.cooldown_radius:
                continue
            cd = self.cooldown_base * (2.0 ** max(0, f['backoff'] - 1))
            cd = min(cd, self.cooldown_max)
            elapsed = (now - f['t']).to_sec() if isinstance(now, rospy.Time) else (now - f['t'])
            if elapsed < cd:
                in_cd = True
                # 越靠近失败中心、剩余冷却越长，惩罚越大
                remain_ratio = 1.0 - (elapsed / cd)
                proximity = 1.0 - (dist / max(self.cooldown_radius, 1e-6))
                penalty += 10.0 * remain_ratio * proximity
        return in_cd, penalty

    def _register_fail(self, wx, wy, now):
        """登记一次前沿失败：同区退避 +1，封顶冷却。"""
        merged = False
        for f in self.failed_frontiers:
            if math.hypot(wx - f['x'], wy - f['y']) <= self.cooldown_radius:
                f['t'] = now
                f['backoff'] += 1
                merged = True
                break
        if not merged:
            self.failed_frontiers.append({'x': wx, 'y': wy, 't': now, 'backoff': 1})
        # 只保留最近若干条，避免无界增长
        if len(self.failed_frontiers) > 40:
            self.failed_frontiers = self.failed_frontiers[-40:]

    def _mark_visited(self, gx, gy):
        """把车位姿栅格按 visited_radius 膨胀后记入已访问集合。"""
        radius_cells = int(math.ceil(self.visited_radius /
                                     max(self.map_info.resolution, 1e-6)))
        h, w = self.map.shape
        for dy in range(-radius_cells, radius_cells + 1):
            for dx in range(-radius_cells, radius_cells + 1):
                if dx * dx + dy * dy <= radius_cells * radius_cells:
                    nx, ny = gx + dx, gy + dy
                    if 0 <= nx < w and 0 <= ny < h:
                        self.visited_cells.add(self._world_visit_cell(nx, ny))

    def _world_visit_cell(self, gx, gy):
        wx, wy = self.grid_to_world(gx, gy)
        res = self.map_info.resolution
        return int(math.floor(wx/res)), int(math.floor(wy/res))

    def _select_frontier(self, pose):
        """
        主选点逻辑：检测前沿 -> flood-fill 可达过滤 -> 算代价 -> 选最优。
        连续失败/停滞时切换"强制逃逸选点"。
        返回 dict {wx, wy, yaw, path_len_m, info_gain} 或 None（无可达前沿）。
        """
        if self.map is None or self.map_info is None or pose is None:
            return None
        grid = self.map
        height, width = grid.shape
        res = self.map_info.resolution
        # v10.2 #39：按车体半宽+余量腐蚀 free，得到"车中心可安全占据"的 safe 掩码，
        # 可达性/内缩/破局全部只在 safe 上进行，与 move_base footprint 可通行口径一致。
        erode_cells = max(1, int(math.ceil(
            (self.footprint_half_width + self.safe_extra_margin) / max(res, 1e-6))))
        safe_mask = self.build_safe_mask(grid, width, height, erode_cells)
        doorway_mask = planned_opening_mask(grid, res, max(.40, self.door_enter_min))
        safe_mask &= doorway_mask

        # 诊断统计（v10.1.3）：每次选点记录地图构成与过滤结果，供日志定位
        free_n = int(np.count_nonzero(grid == 0))
        unk_n = int(np.count_nonzero(grid == -1))
        occ_n = int(grid.size - free_n - unk_n)
        diag = {'free': free_n, 'unknown': unk_n, 'occ': occ_n,
                'n_cluster': 0, 'max_cluster': 0, 'reachable_n': 0,
                'n_candidate': 0, 'n_unreachable_cluster': 0,
                'seed_moved': False, 'seed_ok': False,
                'n_too_small': 0, 'n_narrow': 0, 'n_deferred': 0}

        # 1) 检测前沿簇
        clusters = self.detect_frontiers(grid, width, height, self.frontier_min_size)
        diag['n_cluster'] = len(clusters)
        diag['max_cluster'] = max((c['size'] for c in clusters), default=0)
        if not clusters:
            self.last_select_diag = diag
            return None

        # 2) 车位姿所在 free 栅格（就近容错）+ flood-fill 可达域
        rx, ry, ryaw = pose
        rgx, rgy = self.world_to_grid(rx, ry)
        seed_radius_cells = int(math.ceil(self.seed_search_radius_m / max(res, 1e-6)))
        sgx, sgy, seed_moved = self.nearest_free_seed(
            grid, rgx, rgy, width, height, seed_radius_cells, safe_mask, doorway_mask)
        diag['seed_moved'] = bool(seed_moved)
        if sgx is None:
            rospy.logwarn_throttle(5.0,
                "[v10] 车位姿栅格及周围%.2fm 内无 free 栅格，无法 flood-fill（车被障碍围住或地图异常）",
                self.seed_search_radius_m)
            self.last_select_diag = diag
            return None
        diag['seed_ok'] = True
        if seed_moved:
            rospy.logwarn_throttle(5.0,
                "[v10] 车位姿栅格非 free，已就近取 (%d,%d) 为 flood-fill 种子", sgx, sgy)
        reachable, dist = self.flood_fill_reachable(grid, sgx, sgy, width, height, safe_mask)
        diag['reachable_n'] = len(reachable)
        if not reachable:
            rospy.logwarn_throttle(5.0, "[v10] flood-fill 可达域为空")
            self.last_select_diag = diag
            return None

        cov_cells = reachable
        cov_min_cells = 1
        cov_r_m = float(getattr(self, 'coverage_clearance_m', 0.32))
        if cov_r_m > 0.0:
            cov_r = int(math.ceil(cov_r_m / max(1e-3, res)))
            if 0 < cov_r <= 40:
                free_grid = (grid >= 0) & (grid <= 25)
                cpad = np.pad(free_grid, cov_r, mode='constant', constant_values=False)
                cov_clear = free_grid.copy()
                for cdy in range(-cov_r, cov_r + 1):
                    for cdx in range(-cov_r, cov_r + 1):
                        if math.hypot(cdx, cdy) * res <= cov_r_m:
                            cov_clear &= cpad[cov_r + cdy:cov_r + cdy + height,
                                              cov_r + cdx:cov_r + cdx + width]
                filtered = [(x, y) for x, y in reachable if cov_clear[y, x]]
                if filtered:
                    cov_cells = filtered
                    bin_cells = (float(self._coverage.size) / max(1e-3, res)) ** 2
                    cov_min_cells = max(1, int(math.ceil(0.30 * bin_cells)))
        self._coverage.register(
            (self.grid_to_world(x,y)[0] for x,y in cov_cells),
            (self.grid_to_world(x,y)[1] for x,y in cov_cells),
            min_cells=cov_min_cells)

        # 信息增益归一参考：最大簇大小
        max_size = max((c['size'] for c in clusters), default=1)

        now = rospy.Time.now()
        forced_escape = (self.consecutive_fail >= 3)
        candidates = []

        for cl in clusters:
            cells = cl['cells']
            size = cl['size']

            if self.reachability_check:
                # v10.1.3：内缩点不可达时回退到簇内可达的最靠前 free 栅格，不轻易丢簇
                goal_cell = self.cluster_reachable_goal(
                    grid, cells, reachable, dist, res, self.goal_inset)
                if goal_cell is None:
                    diag['n_unreachable_cluster'] += 1
                    self._classify_unreachable_cluster(grid, cells, reachable, res, diag)
                    continue
                gx, gy = goal_cell
                path_steps = dist.get((gx, gy))
                if path_steps is None:
                    diag['n_unreachable_cluster'] += 1
                    self._classify_unreachable_cluster(grid, cells, reachable, res, diag)
                    continue
                path_len_m = path_steps * res
            else:
                goal_cell = self.inset_goal_cell(grid, cells, res, self.goal_inset)
                if goal_cell is None:
                    continue
                gx, gy = goal_cell
                path_len_m = math.hypot(rx - self.grid_to_world(gx, gy)[0],
                                        ry - self.grid_to_world(gx, gy)[1])

            wx, wy = self.grid_to_world(gx, gy)
            cx = sum(c[0] for c in cells)/float(len(cells))
            cy = sum(c[1] for c in cells)/float(len(cells))
            view_yaw = math.atan2(cy-gy, cx-gx) if math.hypot(cx-gx,cy-gy)>1e-6 else math.atan2(wy-ry,wx-rx)
            size_norm = size / float(max_size)
            ig_raw = None
            if getattr(self, 'info_gain_raycast', False):
                ig_raw = self.raycast_info_gain(
                    grid, gx, gy, width, height, res,
                    max_range_m=getattr(self, 'info_gain_range_m', 4.0))
                # v10.9.0: Diminishing Marginal IG filter skips tiny unreachable slivers
                min_ig = int(getattr(self, 'min_marginal_ig_cells', 0))
                if min_ig > 0 and ig_raw < min_ig and size < max(self.frontier_min_size * 2, 12):
                    continue
                # Normalize against a 2.5m-radius quarter-sector visibility reference
                ig_ref = max(20.0, 0.25 * math.pi * ((getattr(self, 'info_gain_range_m', 4.0) / max(res, 1e-3)) ** 2) * 0.12)
                ig_ray_norm = min(1.0, float(ig_raw) / ig_ref)
                info_gain_norm = 0.65 * ig_ray_norm + 0.35 * size_norm
            else:
                info_gain_norm = size_norm
            travel_yaw = math.atan2(wy - ry, wx - rx) if math.hypot(wy - ry, wx - rx) > 1e-4 else ryaw
            heading_diff = math.atan2(math.sin(travel_yaw - ryaw), math.cos(travel_yaw - ryaw))
            # 选点和未进入口诊断共用三档净宽分类。
            opening_w = self.estimate_opening_width(grid, gx, gy, res)
            if self.reachability_check:
                opening_w = min(opening_w, self.route_opening_width(grid, gx, gy, res, dist))
            opening_class = self.classify_opening(opening_w, self.door_enter_min, self.door_narrow_max)
            if opening_class == 'too_small':
                diag['n_too_small'] += 1
                continue
            is_narrow = opening_class == 'narrow'

            # 4) 重复访问 / 失败冷却
            # 新颖度：目标到最近已访问栅格的世界距离
            visit_x, visit_y = self._world_visit_cell(gx, gy)
            novelty_m = self._nearest_visited_dist(visit_x, visit_y, res)
            # 访问惩罚：目标栅格本身是否在已访问膨胀区
            visited_penalty = 2.0 if (visit_x, visit_y) in self.visited_cells else 0.0
            in_cd, fail_penalty = self._is_in_cooldown(wx, wy, now)

            if in_cd:
                diag['n_deferred'] += 1
                continue
            if not forced_escape:
                policy = getattr(self, 'frontier_policy', 'ig_heading')
                if policy == 'yamauchi_nearest':
                    # Classic Yamauchi (1997) nearest-frontier baseline
                    cost = float(path_len_m) + visited_penalty + fail_penalty
                elif policy == 'largest_frontier':
                    # Classic largest-cluster frontier baseline
                    cost = -3.0 * size_norm + 0.15 * float(path_len_m) + visited_penalty + fail_penalty
                else:
                    cost = self.compute_cost(path_len_m, info_gain_norm, visited_penalty,
                                             fail_penalty, novelty_m,
                                             w_info_gain=self.w_info_gain,
                                             w_path_cost=self.w_path_cost,
                                             w_novelty=self.w_novelty,
                                             heading_diff_rad=heading_diff,
                                             w_heading=getattr(self, 'w_heading', 0.0))
                candidates.append({
                    'wx': wx, 'wy': wy, 'yaw': view_yaw,
                    'path_len_m': path_len_m,
                    'info_gain': info_gain_norm,
                    'cost': cost,
                    'novelty_m': novelty_m,
                    'narrow': is_narrow, 'opening_m': opening_w,
                })
            else:
                # 强制逃逸：可达、未访问优先，最大化信息增益 + 距离（远离困局）
                # 仍跳过明显已访问的点
                if (visit_x, visit_y) in self.visited_cells:
                    diag['n_deferred'] += 1
                    continue
                escape_score = (self.w_info_gain * info_gain_norm
                                + 0.5 * (path_len_m / 3.0))
                candidates.append({
                    'wx': wx, 'wy': wy, 'yaw': view_yaw,
                    'path_len_m': path_len_m,
                    'info_gain': info_gain_norm,
                    'cost': -escape_score,   # 统一用 cost 取最小
                    'novelty_m': novelty_m,
                    'narrow': is_narrow, 'opening_m': opening_w,
                })

        diag['n_candidate'] = len(candidates)
        self.last_select_diag = diag
        if not candidates:
            return None

        # 选 cost 最小
        selected_at = time.monotonic()
        self._coverage_excluded = [p for p in self._coverage_excluded if p['retry_after'] > selected_at]
        def priority(candidate):
            region = self._coverage.key(candidate['wx'], candidate['wy'])
            recently_targeted = any(math.hypot(p['x']-candidate['wx'], p['y']-candidate['wy']) < .35
                for p in self._coverage_excluded)
            return recently_targeted, self._coverage.counts.get(region, 0), candidate['cost']
        best = min(candidates, key=priority)
        if forced_escape:
            rospy.logwarn("[v10] 强制逃逸选点: 方向(%.2f,%.2f) 距离%.1fm 增益%.2f",
                          best['wx'], best['wy'], best['path_len_m'], best['info_gain'])
        return best

    def _nearest_visited_dist(self, gx, gy, res):
        """目标栅格到最近已访问栅格的世界距离（米）；无已访问记录返回一个较大值。"""
        if not self.visited_cells:
            return 5.0
        # 粗搜：找最近的已访问栅格（visited_cells 通常不会太大）
        best = None
        for (vx, vy) in self.visited_cells:
            d2 = (vx - gx) ** 2 + (vy - gy) ** 2
            if best is None or d2 < best:
                best = d2
        if best is None:
            return 5.0
        return math.sqrt(best) * res

    # ==================================================================
    # v10.2 #39 窄/小门口分类与诚实记录
    # ==================================================================
    def _classify_unreachable_cluster(self, grid, cells, reachable, res, diag):
        """safe 腐蚀后到不了的前沿簇，若在裸 free(不腐蚀) 上受限搜索能到达可达 safe 域，
        说明两者之间只隔着一道窄口（咽喉）。沿搜索路径取邻墙 free 格的最小开口宽度作为门宽，
        三档分类：<door_enter_min 记 too_small（车进不去，诚实记录并继续别处）；
        [door_enter_min, door_narrow_max] 记 narrow（临界/规划受限未能进入）；
        裸 free 也到不了 reachable 的（封闭/未连通）不记录，那不是窄门问题。"""
        if not cells:
            return
        h, w = grid.shape
        seen = set()
        q = deque()
        for c in list(cells)[:12]:
            if c not in seen:
                seen.add(c)
                q.append(c)
        bottleneck = None
        door_cell = None
        limit = 1200
        reached = False
        while q and len(seen) < limit:
            x, y = q.popleft()
            if (x, y) in reachable:
                # 不立即停止：继续扩散扫完整个咽喉截面，否则最短路径沿门中央直走、
                # 碰不到贴墙格，会漏测门宽。仅标记已与可达域连通。
                reached = True
            # 仅对邻接障碍(100)的 free 格估开口：开阔格四周无墙、不会是咽喉，跳过省算力
            near_occ = False
            for ax, ay in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if 0 <= ax < w and 0 <= ay < h and grid[ay, ax] == 100:
                    near_occ = True
                    break
            if near_occ:
                ow = self.estimate_opening_width(grid, x, y, res)
                if bottleneck is None or ow < bottleneck:
                    bottleneck = ow
                    door_cell = (x, y)
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if 0 <= nx < w and 0 <= ny < h and grid[ny, nx] == 0 and (nx, ny) not in seen:
                    seen.add((nx, ny))
                    q.append((nx, ny))
        if not reached or bottleneck is None:
            return
        cls = self.classify_opening(bottleneck, self.door_enter_min, self.door_narrow_max)
        if cls == 'too_small':
            diag['n_too_small'] += 1
        elif cls == 'narrow':
            diag['n_narrow'] += 1
        else:
            return
        gx, gy = door_cell
        wx, wy = self.grid_to_world(gx, gy)
        self._record_opening(wx, wy, bottleneck, cls)

    def _record_opening(self, wx, wy, width, cls):
        """按 0.6m 去重记录一处进不去的门口，避免同一门每轮重复计数。"""
        for o in self.unentered_openings:
            if math.hypot(o['x'] - wx, o['y'] - wy) < 0.6:
                return
        self.unentered_openings.append(
            {'x': round(wx, 2), 'y': round(wy, 2), 'width': round(width, 2), 'cls': cls})
        if cls == 'too_small':
            rospy.logwarn_throttle(
                8.0,
                "[v10窄门] 检测到净宽约%.2fm 的门口（<%.2fm，车宽0.25m 进不去），已跳过并继续别处建图",
                width, self.door_enter_min)
        else:
            rospy.logwarn_throttle(
                8.0,
                "[v10窄门] 检测到窄门净宽约%.2fm，本轮规划未能进入，先继续别处、稍后换视角再试",
                width)

    # ==================================================================
    # v10.1.3 破局（受困自救）选点 / 量化诊断
    # ==================================================================
    def _reachable_field(self, pose):
        """按当前位姿求 (grid, res, w, h, reachable, dist, seed)，供选点/破局复用。"""
        if self.map is None or self.map_info is None or pose is None:
            return None
        grid = self.map
        height, width = grid.shape
        res = self.map_info.resolution
        erode_cells = max(1, int(math.ceil(
            (self.footprint_half_width + self.safe_extra_margin) / max(res, 1e-6))))
        safe_mask = self.build_safe_mask(grid, width, height, erode_cells)
        doorway_mask = planned_opening_mask(grid, res, max(.40, self.door_enter_min))
        safe_mask &= doorway_mask
        rgx, rgy = self.world_to_grid(pose[0], pose[1])
        seed_r = int(math.ceil(self.seed_search_radius_m / max(res, 1e-6)))
        sgx, sgy, _ = self.nearest_free_seed(grid, rgx, rgy, width, height, seed_r, safe_mask, doorway_mask)
        if sgx is None:
            return None
        reachable, dist = self.flood_fill_reachable(grid, sgx, sgy, width, height, safe_mask)
        if not reachable:
            return None
        return grid, res, width, height, reachable, dist, (sgx, sgy), safe_mask

    def _select_breakout(self, pose):
        """
        无标准可达前沿时，在可达自由域内选一个朝未知方向推进的近距安全点（破局）。
        返回与 _send_goal 兼容的候选 dict（kind='breakout'），或 None。
        """
        field = self._reachable_field(pose)
        if field is None:
            return None
        grid, res, width, height, reachable, dist, _seed, _safe = field
        cell = self.breakout_target(grid, reachable, dist, width, height, res,
                                    self.breakout_min_dist, self.breakout_max_dist)
        if cell is None:
            return None
        gx, gy = cell
        wx, wy = self.grid_to_world(gx, gy)
        ryaw = pose[2]
        return {'wx': wx, 'wy': wy, 'yaw': math.atan2(wy-pose[1], wx-pose[0]),
                'path_len_m': dist.get((gx, gy), 0) * res,
                'info_gain': 0.0, 'cost': 0.0, 'kind': 'breakout'}

    def _log_select_diag(self, now, mode):
        """节流（5s）打印一次选点量化诊断，便于实车定位“为什么不往前走”。"""
        d = self.last_select_diag
        if not d:
            return
        if self.last_diag_time is not None and \
                (now - self.last_diag_time).to_sec() < 5.0:
            return
        self.last_diag_time = now
        rospy.loginfo(
            "[v10诊断] %s | 地图 free=%d unknown=%d occ=%d | 前沿簇=%d(最大%d) 可达格=%d "
            "候选=%d 不可达簇=%d 窄门(太窄/窄)=%d/%d 种子就近=%s | 位移=%.2fm 里程=%.2fm 破局=%d/%d 重扫=%s 位姿源=%s",
            mode, d.get('free', -1), d.get('unknown', -1), d.get('occ', -1),
            d.get('n_cluster', -1), d.get('max_cluster', -1), d.get('reachable_n', -1),
            d.get('n_candidate', -1), d.get('n_unreachable_cluster', -1),
            d.get('n_too_small', 0), d.get('n_narrow', 0),
            d.get('seed_moved', False),
            self.max_displacement, self.total_path,
            self.breakout_count, self.breakout_max_attempts,
            self.rescan_done, self.pose_source)

    # ==================================================================
    # move_base 目标下发 / 结果处理
    # ==================================================================
    def _set_motion_mode(self, mode):
        """v10.4：发布运动模式 normal/narrow（latch）。narrow=窄门低速蠕行，穿门后恢复 normal。"""
        token = getattr(self._run_local, 'token', None)
        if mode != 'normal' and self._cancelled(token):
            return
        if mode not in ('normal', 'narrow') or mode == self.motion_mode:
            return
        self.motion_mode = mode
        self.motion_mode_pub.publish(String(data=mode))
        rospy.logwarn("[v10] 运动模式 -> %s（%s）", mode,
                      '窄门贴边低速蠕行' if mode == 'narrow' else '恢复正常安全距离')

    def _send_goal(self, cand):
        """把候选前沿作为 MoveBaseGoal 下发到 move_base。"""
        token = (getattr(self._run_local, 'token', None) or (self.run_epoch, self.cancel_event))
        if self._cancelled(token) or self._run_expired() or not self._motion_allowed(None):
            return False
        if not all(math.isfinite(float(cand.get(k, 0.0))) for k in
                   ('wx', 'wy', 'yaw', 'path_len_m')) or cand['path_len_m'] < 0:
            self._stop_robot()
            return False
        # All candidate kinds share the same route check, including coverage,
        # breakout and return. The velocity gate also checks actual approach.
        if self.map is not None and self.map_info is not None:
            pose = self.get_pose()
            field = self._reachable_field(pose) if pose is not None else None
            gx, gy = self.world_to_grid(cand['wx'], cand['wy'])
            width = 0. if field is None else self.route_opening_width(field[0], gx, gy, field[1], field[5])
            if width < self.door_enter_min-1e-8:
                rospy.logwarn('[入口10815] 拒绝%s目标，路径净宽%.3fm，小于%.2fm',
                              cand.get('kind','frontier'), width, self.door_enter_min)
                self._register_fail(cand['wx'],cand['wy'],rospy.Time.now())
                self._coverage_excluded.append({'x':cand['wx'],'y':cand['wy'],
                                               'retry_after':time.monotonic()+60.})
                return False
            cand = dict(cand, narrow=width <= self.door_narrow_max+1e-8)
        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = self.map_frame
        goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.pose.position.x = cand['wx']
        goal.target_pose.pose.position.y = cand['wy']
        yaw = cand.get('yaw', 0.0)
        goal.target_pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal.target_pose.pose.orientation.w = math.cos(yaw / 2.0)

        # v10.4：窄门目标先切 narrow 蠕行（急停/TEB/costmap 临时降低），等待参数生效；
        # 其余目标确保 normal 安全配置。破局点不进窄门模式。
        if cand.get('narrow'):
            self._set_motion_mode('narrow')
            if self.narrow_settle_time > 0:
                if not self._wait_cancelable(self.narrow_settle_time):
                    return False
        else:
            self._set_motion_mode('normal')

        kind = cand.get('kind', 'frontier')
        if kind == 'breakout':
            # 破局点近，用更短超时，避免在一个方向卡太久
            timeout = self.breakout_goal_timeout
            rospy.logwarn("[v10] 【破局%d/%d】无标准前沿，主动推进到 (%.2f, %.2f) 约%.1fm，"
                          "靠近未知区换视角，超时%.0fs",
                          self.breakout_count, self.breakout_max_attempts,
                          cand['wx'], cand['wy'], cand['path_len_m'], timeout)
        else:
            # 动态超时：基础 90s + 路径长度*10s/m，封顶 120s
            timeout = self.goal_timeout_base + cand['path_len_m'] * self.goal_timeout_per_meter
            timeout = min(timeout, self.goal_timeout_max)
            rospy.loginfo("[v10] 下发前沿目标 (%.2f, %.2f) 路径约%.1fm 超时%.0fs",
                          cand['wx'], cand['wy'], cand['path_len_m'], timeout)
        with self._run_lock:
            if self._cancelled(token) or self._run_expired() or not self._motion_allowed(None):
                self._stop_robot()
                return False
            self.goal_kind = kind
            self.goal_world = (cand['wx'], cand['wy'], yaw)
            self.goal_path_len = cand['path_len_m']
            from task_progress import GoalProgress
            self._drive_anchor = None
            self._goal_progress = GoalProgress((cand['wx'], cand['wy'], yaw))
            self.goal_deadline = time.monotonic() + timeout
            self.active_goal = True
            try:
                self.move_client.send_goal(goal)
            except Exception:
                self._cancel_goal_safe()
                self._stop_robot()
                raise
            if self._cancelled(token):
                if token[0] == self.run_epoch:
                    self._cancel_goal_safe()
                    self._stop_robot()
                return False
            return True

    def _poll_goal(self):
        """
        非阻塞轮询 move_base 结果。
        SUCCEEDED -> 成功；ABORTED/REJECTED/PREEMPTED/RECALLED/LOST -> 失败进冷却；
        超时 -> cancel_goal 并记失败。
        """
        token = (getattr(self._run_local, 'token', None) or (self.run_epoch, self.cancel_event))
        if self._cancelled(token) or not self.active_goal or self._scan_fault:
            return
        if self._retreat_advice.blocked('explore', time.monotonic()) and self._motion_allowed(None):
            rospy.logwarn('[恢复10816] 速度闸连续拦截规划运动1秒，取消目标并恢复/换点')
            self._on_goal_fail(rospy.Time.now(), token)
            return
        blocked_since = getattr(self, '_front_blocked_since', None)
        if (blocked_since is not None and time.monotonic()-blocked_since >= .6
                and self._motion_allowed(None) and not self.safety_health['front_clear']
                and not self.safety_health['spin_clear']):
            rospy.logwarn('[恢复10814] 前方持续受阻0.6秒，先短退再换方向，不等转向也被阻止')
            self._on_goal_fail(rospy.Time.now(), token)
            return
        state = self.move_client.get_state()
        with self._run_lock:
            if self._cancelled(token) or not self.active_goal:
                return
            if state == GoalStatus.SUCCEEDED:
                # Reaching an edge of a region can satisfy move_base without
                # crossing into that region. Avoid immediately requesting it again.
                if self.goal_world is not None:
                    self._coverage_excluded.append(dict(x=self.goal_world[0], y=self.goal_world[1],
                        retry_after=time.monotonic()+45.))
                # action 成功不等于发现新区域；无增益破局不能刷新预算。
                self.consecutive_fail = 0
                if self.goal_kind != 'breakout':
                    self.backup_count = 0
                self.active_goal = False
                self._set_motion_mode('normal')
                self.goal_world = self.goal_deadline = None
                self.goal_kind = 'frontier'
                return
        now = rospy.Time.now()

        if state in (GoalStatus.ABORTED, GoalStatus.REJECTED,
                     GoalStatus.PREEMPTED, GoalStatus.RECALLED, GoalStatus.LOST):
            rospy.logwarn("[v10] move_base 结果 %s，前沿失败进冷却",
                          GoalStatus.to_string(state))
            self._on_goal_fail(now, token)
            return

        with self._run_lock:
            if self._cancelled(token):
                return
            timed_out = self.goal_deadline is not None and time.monotonic() > self.goal_deadline
        progress = getattr(self, '_goal_progress', None)
        pose = self.get_pose() if progress is not None else None
        if self._pushing_without_motion(pose):
            rospy.logwarn('[建图卡滞] 已下发至少10cm前进指令，地图位移不足指令行程的一半，停车并换点')
            self._stop_robot()
            self._on_goal_fail(now, token)
            return
        stalled = progress is not None and progress.stalled(pose, time.monotonic())
        if timed_out or stalled:
            if stalled:
                rospy.logwarn('[探索1088] 目标连续20秒无实际运动，恢复后换点')
            self._on_goal_fail(now, token)

    def _recover_obstacle(self):
        self._recovery_calls += 1
        from task_progress import recover
        def publish(v,w):
            with self._run_lock:
                if (v or w) and self._cancelled():return
                t=Twist();t.linear.x=v;t.angular.z=w
                self.recovery_pub.publish(t)
        return recover(lambda:self._cancelled() or self._run_expired(),
            lambda: self._retreat_advice.merge(self.safety_health, time.monotonic()) if self._motion_allowed(None) else {},
            self._measured_wheel_pose,publish,lambda d:self._wait_cancelable(d),
            report=lambda stage, distance, spin: rospy.logwarn(
                '[恢复10816] %s 实测进展=%.3f(m或rad) 转向允许=%s', stage, distance, spin),
            turn_sign=1 if self._recovery_calls % 2 else -1)

    def _recovery_stalled(self):
        """Raw wheel odometry, independent of goal changes and SLAM corrections."""
        now = time.monotonic()
        pose = self._measured_wheel_pose()
        if pose is None:
            return False
        xy = pose[:2]
        if self._stuck_anchor is None or math.hypot(
                xy[0]-self._stuck_anchor[0], xy[1]-self._stuck_anchor[1]) >= .15:
            self._stuck_anchor, self._stuck_since = xy, now
            self._stuck_recovery_base = self._recovery_calls
        return (self._recovery_calls-self._stuck_recovery_base >= 3
                and now-self._stuck_since >= 120.)

    def _coverage_goal(self, pose):
        from cruise_planner import CruisePlanner
        if self.map is None or self.map_info is None:return None
        self._coverage.observe(pose[0],pose[1])
        rospy.loginfo_throttle(10, '[覆盖1086] %s', str(self._coverage.stats()))
        i=self.map_info
        grid=(i.width,i.height,i.resolution,i.origin.position.x,i.origin.position.y,
              self.map.ravel().tolist())
        self._coverage_excluded=[p for p in self._coverage_excluded
                                if p.get('retry_after',0)>time.monotonic()]
        point,_=CruisePlanner().next_point(grid,{'x':pose[0],'y':pose[1],'yaw':pose[2]},
            self._coverage_excluded,coverage=self._coverage,
            coverage_clearance=float(getattr(self, 'coverage_clearance_m', 0.32)))
        if point is None:return None
        return {'wx':point['x'],'wy':point['y'],'yaw':point['yaw'],
                'path_len_m':point['path_distance'],'kind':'coverage','narrow':False}

    def _remember_traversed_pose(self, pose):
        # This is a list of candidate destinations, NOT permission to reverse.
        if (not self._breadcrumbs or math.hypot(
                pose[0]-self._breadcrumbs[-1][0], pose[1]-self._breadcrumbs[-1][1]) >= .30):
            self._breadcrumbs.append(tuple(pose[:3]))
            self._breadcrumbs = self._breadcrumbs[-128:]

    def _return_to_traversed_goal(self, pose):
        """Re-enter a previously visited open pose through move_base planning.

        Unlike coverage BFS, do not require the CURRENT cell to survive an
        inflated circular mask. Near a table corner that test may disconnect
        every candidate. The current full-body/live trajectory remains the
        local planner's responsibility; only the destination is selected here.
        """
        from cruise_planner import CruisePlanner
        if self.map is None or self.map_info is None:
            return None
        now = time.monotonic()
        self._return_cooldowns = [p for p in self._return_cooldowns if p[2] > now]
        i = self.map_info
        free = (self.map >= 0) & (self.map <= 25)
        # Recent open ground is generally closest to the route we just used.
        for x, y, yaw in reversed(self._breadcrumbs):
            d = math.hypot(x-pose[0], y-pose[1])
            if not .40 <= d <= 2.5:
                continue
            if any(math.hypot(x-p[0], y-p[1]) < .35 for p in self._return_cooldowns):
                continue
            if not CruisePlanner.footprint_clear(free, i.resolution,
                    i.origin.position.x, i.origin.position.y, x, y, yaw):
                continue
            # Cool down even a rejected/send-failed point so another is tried.
            self._return_cooldowns.append((x, y, now+60.))
            return {'wx': x, 'wy': y, 'yaw': yaw, 'path_len_m': d,
                    'kind': 'return', 'narrow': False}
        return None

    def _retry_without_frontier(self, pose):
        """No permanent idle state after breakout/rescan budgets are exhausted."""
        if self._cancelled() or self._run_expired() or time.monotonic() < self._no_goal_retry_at:
            return False
        self._no_goal_retry_at = time.monotonic()+10.
        # Same bounded retreat/turn routine used by failed goals. Never invent
        # rear clearance from these map breadcrumbs.
        progressed = self._recover_obstacle()
        if self._cancelled() or self._run_expired():
            return False
        current = self.get_pose()
        if current is None:
            return False
        cand = self._return_to_traversed_goal(current)
        if cand is not None:
            rospy.logwarn('[探索10813] 无前沿，返回已走空地(%.2f,%.2f)，交规划器重新求路',
                          cand['wx'], cand['wy'])
            if self._send_goal(cand):
                return True
        self._no_goal_retry_at = time.monotonic()+10.
        rospy.logwarn('[探索10813] 无可用返回目标；本次恢复位移=%s，10秒后重新评估，最长时长仍会保存部分地图',
                      bool(progressed))
        return bool(progressed)

    def _on_goal_fail(self, now, token=None):
        """失败统计原子更新，后退等待不持有锁，不污染新 epoch。"""
        token = token or (getattr(self._run_local, 'token', None) or (self.run_epoch, self.cancel_event))
        backup = False
        with self._run_lock:
            if self._cancelled(token) or self.goal_world is None:
                return
            if self.goal_kind == 'coverage' and self.goal_world is not None:
                self._coverage_excluded.append({'x':self.goal_world[0],'y':self.goal_world[1],
                                               'retry_after':time.monotonic()+20.})
            if self.goal_kind != 'breakout':
                if self.goal_world is not None:
                    self._register_fail(self.goal_world[0], self.goal_world[1], now)
                self.consecutive_fail += 1
                backup = (self.escape_back and self._motion_allowed('rear_clear') and
                          self.backup_decision('frontier', self.consecutive_fail,
                                               self.backup_count, self.backup_max))
                if backup:
                    self.backup_count += 1
            self._cancel_goal_safe()
        if not self._cancelled(token):
            self._recover_obstacle()
        if backup and not self._cancelled(token):
            self._back_up(self.backup_dist, self.backup_speed, '前沿卡住受控后退', token=token)

    def _cancel_goal_safe(self):
        """取消和目标缓存更新与 send_goal 使用同一把锁。"""
        with self._run_lock:
            if self.active_goal:
                try:
                    self.move_client.cancel_goal()
                except Exception as exc:
                    rospy.logerr('[v10] 取消目标失败（速度闸仍保持停车）: %s', exc)
            self.active_goal = False
            self.goal_world = self.goal_deadline = None
            self.goal_kind = 'frontier'
            self._set_motion_mode('normal')

    def _stop_robot(self):
        """紧急停车：发布一次零速（仅用于收尾/急停，不用于探索移动）。"""
        try:
            t = Twist()
            t.linear.x = 0.0
            t.angular.z = 0.0
            self.cmd_pub.publish(t)
        except Exception:
            pass

    # ==================================================================
    # 启动原地环视 init_scan
    # ==================================================================
    def _spin_in_place(self, speed, tag):
        """只按新鲜轮里程计的有符号转角确认一圈，停车和倒转不计进展。"""
        self._scan_partial_reason = None
        token = (getattr(self._run_local, 'token', None) or (self.run_epoch, self.cancel_event))
        if not math.isfinite(speed) or speed == 0:
            self._stop_robot()
            return False
        speed = max(-self.max_angular, min(self.max_angular, speed))
        if speed == 0:
            self._stop_robot()
            return False
        start = last_progress = time.monotonic()
        goal = 2.*math.pi
        deadline = start + 3. + 2.*goal/abs(speed)
        turned = checkpoint = 0.
        previous = None
        try:
            while not rospy.is_shutdown() and time.monotonic() < deadline:
                with self._run_lock:
                    if self._cancelled(token) or self._run_expired() or not self._motion_allowed('spin_clear'):
                        return False
                    pose = self._measured_wheel_pose()
                    if pose is None:
                        self._stop_robot()
                        rospy.logwarn_throttle(2., '[环视10825] %s 缺少新鲜 /odom，暂停等待', tag)
                        if time.monotonic()-last_progress >= 2.:
                            self._scan_partial_reason = '缺少新鲜 /odom 超时'
                            return False
                        # Keep lock released during sleep via flag below
                        need_wait = True
                    else:
                        need_wait = False
                    if not need_wait:
                        yaw = pose[2]
                        if previous is not None:
                            delta = angle_delta(yaw, previous)
                            if abs(delta) > .5:
                                rospy.logwarn('[环视10825] %s 里程计航向跳变，中止本次环视', tag)
                                return False
                            turned += delta if speed > 0 else -delta
                        previous = yaw
                        if turned >= goal-.001:
                            rospy.loginfo('[环视10825] %s 实测完成 %.1f°', tag, math.degrees(turned))
                            return True
                        if turned-checkpoint >= .025:
                            checkpoint, last_progress = turned, time.monotonic()
                        if time.monotonic()-last_progress >= 2.:
                            self._scan_partial_reason = '无正向转动进展'
                            break
                        t = Twist()
                        t.angular.z = speed
                        self.cmd_pub.publish(t)
                if not self._wait_cancelable(0.05):
                    return False
            if time.monotonic() >= deadline and not rospy.is_shutdown():
                self._scan_partial_reason = '已用尽单次环视时限'
            rospy.logwarn('[环视10825] %s 实测 %.1f°，未完成一圈', tag, math.degrees(turned))
            return False
        finally:
            self._stop_robot()

    def _back_up(self, dist, speed, tag, token=None):
        """默认禁止；显式模式仍要求后方净空，实际 odom 位移到位或超时停车。"""
        token = token or (getattr(self._run_local, 'token', None) or (self.run_epoch, self.cancel_event))
        if not self.escape_back or not all(math.isfinite(v) and v > 0 for v in (dist, speed)):
            self._stop_robot()
            return False
        speed, dist = min(abs(speed), 0.15), min(dist, 0.5)
        deadline = time.monotonic() + dist / speed + 1.0
        start_odom = self.odom
        travel = 0.0
        try:
            while not rospy.is_shutdown() and time.monotonic() < deadline:
                with self._run_lock:
                    if self._cancelled(token) or self._run_expired() or not self._motion_allowed('rear_clear'):
                        return False
                    if self.odom is None or start_odom is None:
                        return False
                    if self._odom_wall is None or not 0 <= time.monotonic()-self._odom_wall <= self.safety_health_ttl:
                        return False
                    current = self.odom
                    if current is not start_odom:
                        p0, p1 = start_odom.pose.pose.position, current.pose.pose.position
                        q = current.pose.pose.orientation
                        values = (p0.x, p0.y, p1.x, p1.y, q.x, q.y, q.z, q.w,
                                  current.twist.twist.linear.x)
                        if not all(math.isfinite(v) for v in values):
                            return False
                        norm = q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w
                        if not math.isfinite(norm) or norm <= 1e-12:
                            return False
                        yaw = math.atan2(2*(q.w*q.z+q.x*q.y)/norm,
                                         1-2*(q.y*q.y+q.z*q.z)/norm)
                        dx, dy = p1.x-p0.x, p1.y-p0.y
                        if math.hypot(dx, dy) > 0.05:
                            return False
                        if current.twist.twist.linear.x < 0:
                            travel += max(0.0, -(dx*math.cos(yaw)+dy*math.sin(yaw)))
                        start_odom = current
                    if travel >= dist:
                        return True
                    t = Twist()
                    t.linear.x = -abs(speed)
                    self.cmd_pub.publish(t)
                if not self._wait_cancelable(0.05):
                    return False
            return False
        finally:
            self._stop_robot()

    def _semantic_frame_cb(self, msg):
        try:
            d = json.loads(msg.data)
            if d.get('coco_loaded') is False:
                return
            if not 0 <= float(d['capture_age_sec']) <= 1.5 or not -.05 <= rospy.Time.now().to_sec()-float(d['capture_stamp']) <= 1.5:return
            self._semantic_frames.add((d['publisher_session'],d['model_generation'],d['frame_id']))
            if len(self._semantic_frames)>20:self._semantic_frames.pop()
        except (ValueError,TypeError,KeyError):return

    def _do_init_scan(self):
        """启动时原地慢转一圈（init_scan_speed，360°），让前向雷达扫到四周。"""
        if self._cancelled():
            return False
        if not self.init_scan:
            return True
        if self.semantic_warmup_timeout > 0:
            self._semantic_frames.clear()
            deadline = time.monotonic()+self.semantic_warmup_timeout
            rospy.loginfo('[语义10818] 保持起点视角，等待模型新帧，最长%.0f秒',self.semantic_warmup_timeout)
            while len(self._semantic_frames)<3 and time.monotonic()<deadline:
                self._stop_robot()
                if not self._wait_cancelable(.1):return False
            rospy.loginfo('[语义10818] 起点采集结束，新帧=%d；不足时仅告警并继续建图',len(self._semantic_frames))
        if not self._motion_allowed('spin_clear'):
            if not self._motion_allowed('front_clear'):
                return False
            rospy.logwarn_throttle(5, '[v10.8.10] 无旋转净空，跳过启动环视，使用当前前向地图探索')
            return True
        if self._spin_in_place(self.init_scan_speed, "启动原地环视一圈"):
            return True
        # A mechanically blocked spin must not keep INIT_SCAN looping forever.
        if (self._scan_partial_reason and not self._cancelled() and not self._run_expired()
                and self._measured_wheel_pose() is not None and self._motion_allowed('front_clear')):
            rospy.logwarn('[环视10825] 启动环视未完成（%s），使用已观测前向地图继续选点', self._scan_partial_reason)
            return True
        return False

    def _do_rescan(self):
        """破局仍找不到前沿时，补做一次更慢的原地环视，重建四周自由空间后再评估。"""
        with self._run_lock:
            if self._cancelled() or self.rescan_done:
                return False
            # Budget the attempt, including denied/interrupted spins.
            self.rescan_done = True
        if not self._motion_allowed('spin_clear'):
            rospy.logwarn('[探索1083] 本轮跳过受限重扫，继续等待地图/重新选点')
            return False
        rospy.logwarn("[v10] 破局仍无标准前沿，补做一次慢速重扫(0.35rad/s)以打通门洞/开口")
        if not self._spin_in_place(0.35, "破局后慢速重扫") or self._cancelled():
            return False
        with self._run_lock:
            if self._cancelled():
                return False
            self.rescan_done = True
            self.no_frontier_since = None
        return True

    # ==================================================================
    # 完成判定 / 进度
    # ==================================================================
    def _compute_coverage(self):
        """估算覆盖率 = 已知格 / (已知格 + 未知格)。无地图返回 0.0。"""
        if self.map is None:
            return 0.0
        unknown = int(np.count_nonzero(self.map == -1))
        known = int(self.map.size - unknown)
        total = max(known + unknown, 1)
        return float(known) / float(total)

    def _update_completion_tracking(self, has_reachable_frontier, now):
        """Finish only after stable frontier exhaustion AND two observed passes.

        Distance from origin is not coverage: a small room may never allow 2m.
        Cooldowns are pending frontiers, and a time limit is never proof of completion.
        """
        if self.explore_start_time is None:
            return None
        elapsed = (now-self.explore_start_time).to_sec()
        ledger = getattr(self, '_coverage', None)
        complete = ledger is not None and ledger.stats()['complete']
        if has_reachable_frontier or not complete:
            self.no_frontier_since = None
        elif self.no_frontier_since is None:
            self.no_frontier_since = now
        stable = (self.no_frontier_since is not None and
                  (now-self.no_frontier_since).to_sec() >= self.complete_no_frontier_time)
        if stable and complete and not has_reachable_frontier and elapsed >= self.min_explore_time:
            rospy.loginfo('[完成1088] 无待探索前沿持续达标，已发现可达区域均实际经过两遍')
            return self.FINISH_COMPLETE
        if elapsed >= self.max_explore_time:
            rospy.logerr('[完成1088] 时限耗尽仍未满足完成条件，覆盖=%s，待探索前沿=%s',
                         ledger.stats() if ledger else {}, has_reachable_frontier)
            return self.FINISH_FAILED_TIMEOUT
        return None

    def _detect_stall(self, pose, now):
        """检测车位姿是否停滞超过 stall_time。返回 True 表示停滞。"""
        if pose is None:
            return False
        rx, ry, _ = pose
        if self.last_pose is None:
            self.last_pose = (rx, ry)
            self.last_pose_time = now
            return False
        moved = math.hypot(rx - self.last_pose[0], ry - self.last_pose[1])
        if moved > 0.15:  # 移动超过 15cm 视为在走
            self.last_pose = (rx, ry)
            self.last_pose_time = now
            return False
        if self.last_pose_time is None:
            self.last_pose_time = now
            return False
        stalled = (now - self.last_pose_time).to_sec() >= self.stall_time
        if stalled:
            # 停滞期间临时提高连续失败信号，触发强制逃逸
            if self.consecutive_fail < 3:
                self.consecutive_fail = 3
        return stalled

    # ==================================================================
    # 状态机分发
    # ==================================================================
    def _publish_status(self, status, progress=None):
        with self._run_lock:
            token = getattr(self._run_local, 'token', None)
            if status != 'STOPPED' and (self.state == self.ST_STOPPED
                    or (token is not None and token[0] != self.run_epoch)):
                return
            try:
                self.status_pub.publish(String(data=status))
                if progress is not None:
                    self.progress_pub.publish(Float32(data=float(progress)))
            except Exception:
                pass

    def _publish_mapping_origin(self, pose):
        """记录建图起点位姿并 latch 发布 JSON。"""
        if self.mapping_origin is not None or pose is None:
            return
        rx, ry, ryaw = pose
        self.mapping_origin = {'x': rx, 'y': ry, 'yaw': ryaw}
        try:
            self.origin_pub.publish(String(data=json.dumps(self.mapping_origin)))
            rospy.loginfo("[v10] 建图起点已发布到 /mapping_origin: %s", self.mapping_origin)
        except Exception as e:
            rospy.logwarn("[v10] 发布 /mapping_origin 失败: %s", e)

    def _finish_exploration(self, why, status='COMPLETE'):
        """结束本轮：停车、cancel 目标、进入 COMPLETE 状态并广播。
        v10.2：status 可为 COMPLETE（存图）或 FAILED_TIMEOUT/FAILED_NO_TF（诚实失败，
        explore_monitor 只在 COMPLETE 时自动存图）。"""
        with self._run_lock:
            if self.finished or self._cancelled():
                return
            self.finished = True
            self.finish_status = status
            self.cancel_event.set()
            self._cancel_goal_safe()
            self._stop_robot()
            self.state = self.ST_COMPLETE
        if status == 'MANUAL_FINISH':
            self._publish_status(status, self._compute_coverage())
            rospy.loginfo('[建图] 手动结束，保存当前部分地图')
        elif status == self.FINISH_COMPLETE:
            self._publish_status('COMPLETE', 1.0)
            if self.unentered_openings:
                _ts = sum(1 for o in self.unentered_openings if o['cls'] == 'too_small')
                _ns = sum(1 for o in self.unentered_openings if o['cls'] == 'narrow')
                rospy.logwarn(
                    "[v10窄门] 本次建图有 %d 处过窄门口(<%.2fm)未进入、%d 处窄门未能进入"
                    "（已诚实记录，其余区域地图不受影响）",
                    _ts, self.door_enter_min, _ns)
                for o in self.unentered_openings[:10]:
                    rospy.logwarn("[v10窄门]   - %s 净宽约%.2fm @(%.2f,%.2f)",
                                  '门太窄' if o['cls'] == 'too_small' else '窄门',
                                  o['width'], o['x'], o['y'])
            rospy.logwarn("=" * 54)
            rospy.logwarn("[v10] ===== 探索完成(%s)，已请求保存栅格地图 =====", why)
            rospy.logwarn("[v10] ===== 确认 maps/ 下生成 home_map.pgm/.yaml 后可退出 =====")
            rospy.logwarn("=" * 54)
        else:
            # 失败：广播失败状态，进度给当前覆盖率（绝不伪造成 1.0/COMPLETE）
            self._publish_status(status, self._compute_coverage())
            rospy.logerr("=" * 54)
            rospy.logerr('[v10] ===== 探索未完成覆盖：%s（%s）；超时将保存部分地图 =====', status, why)
            rospy.logerr("[v10] ===== 请按日志 [v10诊断] 行与 home_map.pgm 排查后重新建图 =====")
            rospy.logerr("=" * 54)

    # ==================================================================
    # 主循环单步
    # ==================================================================
    def step(self):
        """本轮 token 随线程保存，stop/start 后旧调用栈不能接管新一轮。"""
        self._run_local.token = (self.run_epoch, self.cancel_event)
        try:
            self._step_run()
        finally:
            self._run_local.token = None

    def _step_run(self):
        # 必须在任何 noTF/active-goal/重扫分支之前兜底最长时长。
        if self.state in (self.ST_INIT_SCAN, self.ST_EXPLORING) and self._run_expired():
            self._finish_exploration('达到最大 wall 时长', self.FINISH_FAILED_TIMEOUT)
            return
        if self.state in (self.ST_STOPPED, self.ST_COMPLETE) or self._cancelled():
            self._stop_robot()
            return
        if self._blocked_req:
            self._blocked_req = False
            self._on_goal_fail(rospy.Time.now())
            self._stop_robot()
        if self.permit_stopped or self._scan_fault:
            self._cancel_goal_safe()
            self._stop_robot()
            return
        if self.state == self.ST_IDLE:
            # 启动即自动开始一轮（旧 launch 直接起探索）
            self._reset_run()

        elif self.state == self.ST_INIT_SCAN:
            # Record origin before turning, so initial visible furniture is retained.
            origin_pose = self.get_pose()
            if origin_pose is None:
                self._stop_robot()
                return
            self._publish_mapping_origin(origin_pose)
            if not self._do_init_scan() or self._cancelled():
                return
            pose = self.get_pose()
            with self._run_lock:
                if self._cancelled():
                    return
                self._publish_mapping_origin(pose)
                self.state = self.ST_EXPLORING
                self._publish_status('EXPLORING', self._compute_coverage())

        elif self.state == self.ST_EXPLORING:
            pose = self.get_pose()
            if self._cancelled():
                return
            now = rospy.Time.now()

            # v10.7.0：无 TF 先取消旧目标并停车；wall 最大时长已经在顶部兜底。
            # 持续 no_tf_timeout 则诚实失败 FAILED_NO_TF，不允许无定位目标继续运动。
            if pose is None:
                self._cancel_goal_safe()
                self._stop_robot()
                if self.no_pose_since is None:
                    self.no_pose_since = time.monotonic()
                elif self.explore_start_time is not None and \
                        time.monotonic() - self.no_pose_since >= self.no_tf_timeout:
                    self._finish_exploration(
                        '连续%.0fs 无 map->base_link TF（SLAM 未发布定位，检查雷达/Cartographer）'
                        % self.no_tf_timeout, self.FINISH_FAILED_NO_TF)
                return
            self.no_pose_since = None

            if self._blocked_req or not self._motion_allowed(None):
                self._blocked_req = False
                self._cancel_goal_safe()
                self._stop_robot()
                return

            if self._recovery_stalled():
                self._finish_exploration('120秒内多次恢复仍未离开15cm范围；保存部分地图', 'FAILED_STUCK')
                return

            # 位姿有效时：v10.1.3 位移统计 + 记录已访问 + 建图起点
            if pose is not None:
                rx, ry = pose[0], pose[1]
                self._coverage.observe(rx,ry)
                self._remember_traversed_pose(pose)
                rospy.loginfo_throttle(10, '[覆盖1088] %s 当前目标=%s',
                                      str(self._coverage.stats()), self.goal_kind)
                if self.start_pose_xy is None:
                    self.start_pose_xy = (rx, ry)
                if self.last_step_xy is not None:
                    self.total_path += math.hypot(rx - self.last_step_xy[0],
                                                  ry - self.last_step_xy[1])
                self.last_step_xy = (rx, ry)
                if self.start_pose_xy is not None:
                    disp = math.hypot(rx - self.start_pose_xy[0],
                                      ry - self.start_pose_xy[1])
                    if disp > self.max_displacement:
                        self.max_displacement = disp

                gx, gy = self.world_to_grid(rx, ry)
                if self.map_info is not None and 0 <= gx < self.map.shape[1] and \
                        0 <= gy < self.map.shape[0]:
                    self._mark_visited(gx, gy)
                self._publish_mapping_origin(pose)
                self._detect_stall(pose, now)

            # 轮询当前 move_base 目标
            if self.active_goal:
                self._poll_goal()
                if self._cancelled():
                    return
                self._publish_status('EXPLORING', self._compute_coverage())
            else:
                # 1) 优先选标准可达前沿
                cand = self._select_frontier(pose)
                if cand is not None:
                    region = self._coverage.key(cand['wx'], cand['wy'])
                    visits = self._coverage.counts.get(region, 0)
                    if visits:
                        alternate = self._coverage_goal(pose)
                        if alternate is not None:
                            other = self._coverage.key(alternate['wx'], alternate['wy'])
                            if self._coverage.counts.get(other, 0) < visits:
                                cand = alternate
                if self._cancelled():
                    return
                if cand is not None:
                    self.no_frontier_since = None
                    if self._send_goal(cand) and not self._cancelled():
                        self.no_frontier_since = None
                else:
                    coverage_goal = self._coverage_goal(pose)
                    if coverage_goal is not None:
                        self.no_frontier_since = None
                        self._send_goal(coverage_goal)
                        return
                    # 2) 无标准前沿：打印量化诊断，先尝试破局（主动走近未知开口）
                    self._log_select_diag(now, '无标准前沿')
                    acted = False
                    if self.breakout_count < self.breakout_max_attempts:
                        bcand = self._select_breakout(pose)
                        if self._cancelled():
                            return
                        if bcand is not None:
                            self.breakout_count += 1
                            acted = self._send_goal(bcand)
                            if self._cancelled():
                                return
                            if acted:
                                self.no_frontier_since = None

                    # 3) 破局次数耗尽仍无前沿：补做一次慢速重扫（全程仅 1 次），
                    #    重扫也不能刷新本轮破局预算
                    if not acted and not self.rescan_done and pose is not None:
                        rospy.logwarn("[v10] 破局%d次仍无标准前沿，执行一次慢速重扫",
                                      self.breakout_count)
                        acted = self._do_rescan()
                        if self._cancelled():
                            return
                        # 重扫不能刷新破局预算；整轮预算只由显式 reset 更新。

                    # v10.8.13: finite breakout budgets must not create an
                    # absorbing idle state. Try bounded recovery / visited space.
                    pending = (self.last_select_diag.get('n_deferred', 0) > 0
                               or self.last_select_diag.get('n_narrow', 0) > 0
                               or not self._coverage.stats()['complete'])
                    if not acted and pending:
                        acted = self._retry_without_frontier(pose)
                        if self._cancelled():
                            return
                    # Completion/timeout still use the original coverage ledger.
                    if not acted:
                        coverage = self._compute_coverage()
                        self._publish_status('EXPLORING', coverage)
                        deferred = (self.last_select_diag.get('n_deferred', 0) > 0
                                    or self.last_select_diag.get('n_narrow', 0) > 0)
                        finish = self._update_completion_tracking(deferred, now)
                        if finish == self.FINISH_COMPLETE:
                            self._finish_exploration('无待探索前沿持续达标且两遍覆盖已完成',
                                                     self.FINISH_COMPLETE)
                        elif finish == self.FINISH_FAILED_TIMEOUT:
                            self._finish_exploration('达到最大时长仍有待探索前沿或两遍覆盖不足',
                                                     self.FINISH_FAILED_TIMEOUT)

        elif self.state in (self.ST_COMPLETE, self.ST_STOPPED):
            # 完成/停止后保持停车
            self._stop_robot()

    # ==================================================================
    # 入口
    # ==================================================================
    def spin(self):
        """阻塞主循环，1Hz 重新评估前沿。"""
        rospy.loginfo("[v10] 主循环启动 (1Hz)")
        rate = rospy.Rate(1.0)
        self._publish_status('IDLE')
        while not rospy.is_shutdown():
            try:
                self.step()
            except rospy.ROSInterruptException:
                break
            except Exception as e:
                rospy.logerr("[v10] 主循环异常: %s", e)
            rate.sleep()
        # 退出前停车
        self._cancel_goal_safe()
        self._stop_robot()


# ======================================================================
# 节点入口
# ======================================================================
if __name__ == '__main__':
    rospy.init_node('frontier_explorer_v10', anonymous=False)
    try:
        node = FrontierExplorerV10()
        node.spin()
    except rospy.ROSInterruptException:
        pass
    except Exception as e:
        rospy.logerr("[v10] 节点异常退出: %s", e)
