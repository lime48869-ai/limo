#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
前沿探索节点 v7（几何安全层 · 不僵死 · 不误杀）
=============================================================
v6 实测暴露四个问题（ChatGPT LIMO-SAN v0.1 的 frontier 与 v6.1 逐字相同，
同样存在）：
  1) 粗扇区 min 把"斜侧擦边但不会撞"的点误判为障碍 → 走走停停
     （日志 RF0.28 但正前 F0.60 仍被 STOP）
  2) EMERGENCY 返回(0,0) 连转向都杀掉 → 被斜侧障碍逼停后僵在原地干等8s
  3) 通道宽度用左右两点余弦近似+硬阈值，0.48/0.49/0.50 边缘抖动 → 疯狂
     拉黑前沿，建图只覆盖一小块
  4) Lv1/Lv2 假脱困（移动0.25m就算成功）且顺手标记死胡同 → 循环+误杀

v7 解法：
★ 碰撞判据改为【车体矩形通道 footprint 几何投影】：
  每个激光点换算到"预期行进方向"坐标系，纵向 x=r·cosθ、横向 y=r·sinθ，
  只有落在车体通道 0<x≤lookahead 且 |y|<半宽+裕量 内的点才是真正会撞的，
  通道净空=这些点的最小纵向距离。斜侧擦边点不再误停。
★ 急停只停前进、绝不锁转向：直行遇障时按左右通道净空主动给柔和避让角，
  车永远能"转身离开"，只有左右也都贴死才真正停转。
★ 通道狭窄不再单点拉黑：连续 N 次确认通道净空都过不去才放弃该前沿。
★ 死胡同只在 Lv3/Lv4（低级脱困确实绕不出去）才标记，Lv1/Lv2 不标。
五扇区距离保留，仅用于 VFH 选向、脱困侧判断和日志。
"""

import rospy
import math
import numpy as np
from collections import deque
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist
from std_msgs.msg import String, Float32
# v8.5：前沿目标在 map 系，位姿优先用 map->base_link TF（tf 在小车 Melodic 上自带；离线/无 tf 环境可缺省回退 odom）
try:
    import tf
    from tf.transformations import euler_from_quaternion
    _HAS_TF = True
except Exception:
    _HAS_TF = False
    tf = None
    def euler_from_quaternion(q):
        return (0.0, 0.0, 0.0)


# ======================================================================
# 独立安全层（几何 footprint 通道检查）：所有速度的唯一出口
# ======================================================================
class SafetyFilter:
    def __init__(self, scan_getter,
                 emergency=0.20, stop=0.28, slow=0.45,
                 history=3, robot_half_width=0.18,
                 corridor_margin=0.04, lookahead=0.9):
        self._scan = scan_getter
        self.emergency = emergency
        self.stop = stop
        self.slow = slow
        self.hist = history
        self.half_w = robot_half_width + corridor_margin   # 车体半宽+裕量
        self.lookahead = lookahead
        self.scan_hist = deque(maxlen=history)
        # 5 扇区边界（度，左正右负）：右/右前/正前/左前/左（仅用于选向/日志）
        self.sectors = [(-90, -55), (-55, -20), (-20, 20), (20, 55), (55, 90)]
        self.last_state = 'FREE'

    def push_scan(self, scan):
        self.scan_hist.append(scan)

    # ---------- 多帧激光点汇总 ----------
    def _points(self):
        """把最近多帧激光去噪后汇总为 (角度数组, 距离数组)，迭代取快照防线程竞争"""
        A, R = [], []
        for scan in list(self.scan_hist):
            if scan is None:
                continue
            n = len(scan.ranges)
            if n == 0:
                continue
            ang = scan.angle_min + np.arange(n) * scan.angle_increment
            r = np.asarray(scan.ranges, dtype=np.float64)
            m = (r > 0.06) & (r < 10.0) & np.isfinite(r)
            A.append(ang[m]); R.append(r[m])
        if not A:
            return np.array([]), np.array([])
        return np.concatenate(A), np.concatenate(R)

    def _sector_min_multi(self, lo_deg, hi_deg):
        """指定角度扇区最近距离（用于VFH/侧判断/日志）"""
        A, R = self._points()
        if not len(R):
            return float('inf')
        lo, hi = math.radians(lo_deg), math.radians(hi_deg)
        m = (A >= lo) & (A <= hi)
        return float(np.min(R[m])) if np.any(m) else float('inf')

    def distances(self):
        """返回 (右, 右前, 正前, 左前, 左) 五扇区最近距离"""
        return [self._sector_min_multi(lo, hi) for lo, hi in self.sectors]

    # ---------- 核心：车体矩形通道净空（几何精确）----------
    def path_clearance(self, heading_bias=0.0, half_w=None, lookahead=None):
        """
        沿 heading_bias（弧度，预期短期行进方向）看车头矩形通道：
          纵向 x=r·cos(θ-bias)，横向 y=r·sin(θ-bias)
          通道内点满足 0.02<x≤lookahead 且 |y|<half_w
        返回通道内最近障碍的纵向距离；通道内无点返回 inf（可安全前进 lookahead）。
        """
        half_w = self.half_w if half_w is None else half_w
        lookahead = self.lookahead if lookahead is None else lookahead
        A, R = self._points()
        if not len(R):
            return float('inf')
        a = A - heading_bias
        xf = R * np.cos(a); yf = R * np.sin(a)
        in_c = (xf > 0.02) & (xf <= lookahead) & (np.abs(yf) < half_w)
        return float(np.min(xf[in_c])) if np.any(in_c) else float('inf')

    def side_clearance(self, near=1.0):
        """左右前侧(±20~80°、near米内)最近距离，用于选避让方向，返回(右,左)"""
        A, R = self._points()
        if not len(R):
            return near, near
        def side(lo, hi):
            m = (A >= math.radians(lo)) & (A <= math.radians(hi)) & (R < near)
            return float(np.min(R[m])) if np.any(m) else near
        return side(-80, -20), side(20, 80)

    def _escape_ang(self, requested_ang, turn=0.35):
        """急停/停止时的避让转向：尊重调用方明确转向，否则朝更空一侧柔和转；
        两侧都空（正前堵死）时默认左转，保证永远能转身离开、不僵死。"""
        if abs(requested_ang) > 0.05:
            return requested_ang
        rc, lc = self.side_clearance()
        if lc >= rc and lc > self.stop:
            return turn
        if rc > lc and rc > self.stop:
            return -turn
        return 0.0  # 两侧也都贴死，才真正不转

    def filter(self, lin_x, ang_z):
        """安全过滤，返回 (safe_lin, safe_ang, state)。原地旋转(lin≈0)不做前进检查。"""
        if lin_x > 0.001:
            bias = float(np.clip(ang_z * 0.6, -0.35, 0.35))  # 预期行进方向偏置
            clear = self.path_clearance(heading_bias=bias)
            if clear < self.emergency:
                self.last_state = 'EMERGENCY'
                return 0.0, self._escape_ang(ang_z), 'EMERGENCY'   # 停前进但保留/主动转向
            if clear < self.stop:
                self.last_state = 'STOP'
                return 0.0, self._escape_ang(ang_z), 'STOP'
            if clear < self.slow:
                self.last_state = 'SLOW'
                return lin_x * 0.5, ang_z, 'SLOW'
        self.last_state = 'FREE'
        return lin_x, ang_z, 'FREE'

    def best_escape_dir(self, target_yaw_rel=None, step=10, lookahead=0.7):
        """VFH选向：用几何通道净空判断每个候选方向是否可通行（度）"""
        best_ang, best_score, best_d = None, -1e9, 0.0
        for ang in range(-70, 71, step):
            rad = math.radians(ang)
            d = self.path_clearance(heading_bias=rad, lookahead=lookahead)
            if d < self.stop + 0.05:
                continue
            score = min(d, 1.2) - 0.4 * abs(rad)
            if target_yaw_rel is not None:
                score -= 0.8 * abs(self._norm(rad - target_yaw_rel))
            if score > best_score:
                best_score, best_ang, best_d = score, ang, d
        if best_ang is None:
            return None, 0.0
        return best_ang, best_d

    @staticmethod
    def _norm(a):
        while a > math.pi: a -= 2*math.pi
        while a < -math.pi: a += 2*math.pi
        return a


# ======================================================================
# 前沿探索主节点
# ======================================================================
class FrontierExplorerV7:
    def __init__(self):
        rospy.init_node('frontier_explorer', anonymous=False)

        self.max_linear = rospy.get_param('~max_linear', 0.2)
        self.max_angular = rospy.get_param('~max_angular', 0.4)
        self.avoid_dist = rospy.get_param('~avoid_distance', 0.35)

        self.min_frontier_dist = rospy.get_param('~min_frontier_dist', 1.0)
        self.goal_max_dist = rospy.get_param('~goal_max_dist', 3.2)   # v8.7: 6→3.2，只选近处目标小步蚕食，不再跨桌椅奔袭地图边缘的幽灵远点(自研控制无全局路径,远点到不了)
        # ---- v8.7 就近蚕食：正常选点按"距离圈"由近及远，圈内再逐级放宽，优先吃最近的可达开口 ----
        self.near_radius = rospy.get_param('~near_radius', 1.8)        # 第一圈：优先走到1.8m内的开口
        self.mid_radius = rospy.get_param('~mid_radius', 2.6)          # 第二圈：近处确无合格才扩到2.6m
        self.escape_max_dist = rospy.get_param('~escape_max_dist', 3.5)  # 困局逃逸选点距离硬上限(不再选5~6m幽灵远点)
        # ---- v8.7 朝目标无进展快速判死：疑似地图幽灵free/物理不可达的目标提前放弃，不空耗满40s脱困 ----
        self.progress_giveup_time = rospy.get_param('~progress_giveup_time', 20.0)  # 朝目标多少秒仍无法接近就放弃
        self.progress_min_gain = rospy.get_param('~progress_min_gain', 0.5)         # 该时间内到目标距离至少要缩短(m)
        # ---- v8.8 物理一致性：选点必须过"当前激光实测"，修地图把桌底/椅间当free的幽灵开口 ----
        self.use_laser_gate = bool(rospy.get_param('~use_laser_gate', 1))          # 是否用激光实测净空过滤/加权候选
        self.phys_block_dist = rospy.get_param('~phys_block_dist', 0.35)           # 近距第一跳方位激光净空<此值=眼前物理堵死(与avoid一致)
        self.laser_gate_lookahead = rospy.get_param('~laser_gate_lookahead', 0.9)  # 判定第一跳通道的前视距离(m)
        self.w_laser_open = rospy.get_param('~w_laser_open', 1.5)                  # 眼前开阔方向加分权重(引导从真实出口突破)
        self.ban_radius = rospy.get_param('~ban_radius', 1.0)                      # 永久判死点拉黑半径(任何等级/困局都不再选)
        self.open_exit_clear_min = rospy.get_param('~open_exit_clear_min', 0.9)    # 环视时正前净空≥此值记为"开阔突围出口"
        self.goal_tolerance = rospy.get_param('~goal_tolerance', 0.4)
        self.map_update_interval = rospy.get_param('~map_update_interval', 2.0)
        self.visited_radius = rospy.get_param('~visited_radius', 0.8)
        self.goal_timeout = rospy.get_param('~goal_timeout', 30.0)

        self.stall_time = rospy.get_param('~stall_time', 8.0)
        self.progress_min_move = rospy.get_param('~progress_min_move', 0.06)

        em = rospy.get_param('~emergency_dist', 0.20)
        st = rospy.get_param('~stop_dist', 0.28)
        sl = rospy.get_param('~slow_dist', 0.45)
        robot_radius = rospy.get_param('~robot_radius', 0.18)

        self.min_pass_width = rospy.get_param('~min_pass_width', 0.5)
        self.trail_interval = rospy.get_param('~trail_interval', 0.5)
        self.deadend_radius = rospy.get_param('~deadend_radius', 1.0)
        self.goal_bl_radius = rospy.get_param('~goal_bl_radius', 0.7)
        self.recover_min_dur = rospy.get_param('~recover_min_dur', 1.0)
        self.recover_clear_hold = rospy.get_param('~recover_clear_hold', 0.6)
        self.recover_escape_move = rospy.get_param('~recover_escape_move', 0.35)
        self.lv_max_dur = {1: 5.0, 2: 9.0, 3: 12.0}
        self.lv4_max_dur = rospy.get_param('~lv4_max_dur', 14.0)            # Lv4本级超时
        self.recover_total_timeout = rospy.get_param('~recover_total_timeout', 40.0)  # 脱困总超时兜底(Lv1-3共26s+Lv4完整14s)

        # ---- v8 选点层：可达性 + 失败冷却 + 困局换区（只改选点，不动运动/脱困层）----
        self.reach_check = bool(rospy.get_param('~reach_check', 1))          # 是否做free连通域可达性过滤
        # 失败时空冷却（指数退避）：第一次冷却base，再次翻倍，fails次后长期屏蔽
        self.cooldown_base = rospy.get_param('~cooldown_base', 45.0)
        self.cooldown_max = rospy.get_param('~cooldown_max', 300.0)
        self.cooldown_radius = rospy.get_param('~cooldown_radius', 1.2)      # 簇级拉黑半径(覆盖同一面边界相邻簇)
        self.cooldown_permanent_fails = int(rospy.get_param('~cooldown_permanent_fails', 3))
        # 困局检测：连续N次失败都困在同一小区域 -> 强制换区
        self.region_fail_count = int(rospy.get_param('~region_fail_count', 3))
        self.region_radius = rospy.get_param('~region_radius', 2.5)
        self.escape_dist_mult = rospy.get_param('~escape_dist_mult', 1.0)    # 困局逃逸期最远选点距离倍率(v8.6收紧为1.0:逃逸靠'远离困局中心'的方向打分,不靠选更远,避免选到地图远端的幽灵开口)
        # 前沿打分权重
        self.w_size = rospy.get_param('~w_size', 0.06)        # 前沿簇大小(信息增益)
        self.w_dist = rospy.get_param('~w_dist', 1.0)         # 距离(越近越好)
        self.w_orient = rospy.get_param('~w_orient', 0.6)     # 当前朝向(正常时轻微偏好)
        self.w_novel = rospy.get_param('~w_novel', 1.2)       # 新颖性(远离已访问/失败/困局区)
        self.visited_penalty_r = rospy.get_param('~visited_penalty_r', 1.0)
        # ---- v8.1：启动环视 + 目标点内缩 + 可达性抗碎裂 ----
        self.init_scan = bool(rospy.get_param('~init_scan', 1))           # 启动先原地转一圈再选点(前向180°雷达必须环视才不丢身后)
        self.init_scan_angle = rospy.get_param('~init_scan_angle', 2*math.pi)  # 环视累计转角(360°)
        self.init_scan_speed = rospy.get_param('~init_scan_speed', 0.5)  # 环视转速rad/s
        self.goal_inset = rospy.get_param('~goal_inset', 0.45)           # 目标点由未知边界向free内部内缩距离(保证车能真正开到,不贴障碍)
        self.reach_min_obst = rospy.get_param('~reach_min_obst', 0.30)   # 小于该尺寸的孤立障碍块(桌椅腿/雷达噪点)在可达性分析中视为可贴边穿过,连续墙保留
        # ---- v8.2：开阔锚点撤出(陷桌椅阵不再钉死) + 脱困转向锁定(治左右摇摆) + 低速蠕行 ----
        self.open_space_dist = rospy.get_param('~open_space_dist', 1.0)  # 正前净空≥该值视为开阔,记为可撤回的面包屑锚点
        self.anchor_interval = rospy.get_param('~anchor_interval', 0.5)
        self.anchor_max = int(rospy.get_param('~anchor_max', 40))
        self.retreat_min = rospy.get_param('~retreat_min', 0.8)          # 撤出锚点距被困点至少多远(太近没意义)
        self.retreat_max = rospy.get_param('~retreat_max', 3.5)          # 最多回撤多远找锚点
        self.creep_clear = rospy.get_param('~creep_clear', 0.24)         # 蠕行最小正前净空(必须>硬停0.2,绝不撞)
        self.creep_speed = rospy.get_param('~creep_speed', 0.06)         # 脱困蠕行线速度(极慢)
        self.lv1_relock_angle = rospy.get_param('~lv1_relock_angle', 1.57)  # Lv1锁定方向转过该角度仍不通则重选一次
        self.crowded_time = rospy.get_param('~crowded_time', 5.0)        # FORWARD连续拥挤多久就提前脱困(v8.8:3→5,给对准窄缝留出调整时间,减少一挤就脱困横跳)
        # ---- 完成判定与收尾：广播状态，由 explore_monitor 调 map_saver 存栅格图 ----
        self.finished = False                                            # 是否已宣告完成(只收尾一次)
        self.complete_confirm = 0                                       # 连续"无可达前沿"确认计数，防冷却期误判完成
        self.no_goal_since = None                                       # v8.8 地图有开口却连续选不到可走目标(激光门/冷却)的起始时刻
        self.complete_need = int(rospy.get_param('~complete_need', 3))  # 连续几个选点周期无可达前沿才判定完成(≈6s)
        # ---- v8.5 坐标一致性：前沿目标在 map 系，位姿优先取 map->base_link TF ----
        # 否则把 odom 位姿直接当 map 位姿，gmapping 回环/扫描匹配修正累积后目标距离方位会算偏。
        self.use_map_tf = bool(rospy.get_param('~use_map_tf', 1 if _HAS_TF else 0))
        self.map_frame = rospy.get_param('~map_frame', 'map')
        self.base_frame = rospy.get_param('~base_frame', 'base_link')
        self.tf_listener = tf.TransformListener() if (self.use_map_tf and _HAS_TF) else None
        # ---- v8.4 地图增长停滞自主完成 ----
        # 真实室内地图外边缘/桌椅腿间永远存在 free邻接unknown 的碎前沿，簇数随地图变大只增不减，
        # "零可达前沿"几乎永不触发；改用【已知面积长期不增长 + 最近目标连续失败/确无可达前沿】判完成。
        self.map_sample_dt = rospy.get_param('~map_sample_dt', 5.0)          # 已知格数采样周期(s)
        self.map_stall_min_growth = rospy.get_param('~map_stall_min_growth', 0.01)  # 采样窗内相对增长低于此=停滞
        self.map_stall_min_cells = int(rospy.get_param('~map_stall_min_cells', 200)) # 同时要求绝对增量低于此格(0.05m下200格=0.5㎡)
        self.map_stall_done_time = rospy.get_param('~map_stall_done_time', 60.0)    # 地图持续停滞多久且无健康目标→完成
        self.min_explore_time = rospy.get_param('~min_explore_time', 90.0)  # 启动后至少探索多久才允许停滞完成(防开局误判)
        self.stall_fail_need = int(rospy.get_param('~stall_fail_need', 3))  # 最近连续多少个目标失败作为"被困无新区域"强信号
        # ---- v8.6 完成判定加"全局有效开口"硬闸门：区分'真建完'与'被困在桌椅阵' ----
        # v8.4 仅靠"停滞+连续3目标失败"，车被桌椅困住、原地脱困打转(地图不增长)且远处幽灵前沿到不了时会误判建完。
        # v8.6：只有当全局再无【可达 + 具连续规模 + 导航点真能站人】的开口时才允许完成；连续失败只作诊断。
        self.eff_frontier_len = rospy.get_param('~eff_frontier_len', 0.8)    # 有效开口最小连续边界长度(m)，桌椅碎边/墙根噪声<此值不计
        self.eff_frontier_free = rospy.get_param('~eff_frontier_free', 0.4) # 有效开口导航点邻域free占比，低于此(桌底/贴墙)不算能进入
        self.max_explore_time = rospy.get_param('~max_explore_time', 1200.0)# 兜底最长探索(s)：超时且持续2倍停滞仍打不开(幽灵前沿/彻底困死)才收尾

        self.map = None; self.map_info = None
        self.odom = None; self.scan = None
        self.current_goal = None; self.goal_start_time = None; self.goal_start_dist = None
        self.visited_points = []; self.goal_blacklist = []; self.deadend_blacklist = []
        self.goal_cooldowns = []     # v8 失败冷却 [{x,y,t0,fails}]，临时屏蔽、指数退避、非永久
        self.fail_goals = []         # 最近放弃的前沿点，用于判定是否在同一区域反复失败
        self.stuck_region = None    # v8 困局区 {'x','y','until'}，逃逸期内强制选其他区域
        self.free_labeled = None; self.robot_reach_label = None; self.reach_cache_t = rospy.Time(0)
        self.free_edt = None        # free格到最近非free格的距离(格)，用于把目标点内缩到free内部
        self.trail = []; self.last_trail_pos = None
        self.last_map_time = rospy.Time(0)
        self.last_progress_pose = None; self.last_progress_time = rospy.Time.now()
        # v8.4 地图增长停滞跟踪 + 目标级成败序列(True=到达, False=放弃)
        self.explore_start_time = rospy.Time.now()
        self.last_map_sample_time = rospy.Time(0)
        self.last_known_count = None
        self.last_growth_time = rospy.Time.now()
        self.goal_outcomes = deque(maxlen=max(self.stall_fail_need, 3))
        self.state = 'INIT_SCAN' if self.init_scan else 'SELECT_GOAL'
        self.scan_start_yaw = None; self.scan_accum = 0.0; self.last_scan_yaw = None  # 启动环视累计转角
        self.recover_level = 0; self.recover_start_time = None
        self.recover_enter_pose = None; self.clear_since = None
        self.backtrack_target = None; self.uturn_start_yaw = None
        self.recover_total_start = None
        self.lv4_escape_dir = 0; self.lv4_forward_since = None  # Lv4转向迟滞，抑制左右摇摆
        self.open_anchors = []; self.last_anchor_pos = None     # v8.2 开阔面包屑：曾经开阔、可撤回的位姿序列
        self.open_exit_yaw = None; self.open_exit_clear = 0.0   # v8.8 环视/FORWARD记录的全局最开阔突围航向(绝对yaw)及净空
        self.retreat_goal = None                                # v8.2 Lv3撤出目标(最近开阔锚点)
        self.lv1_escape_dir = 0; self.lv1_lock_yaw = None       # v8.2 Lv1转向锁定，避免逐帧VFH抖动
        self.lv2_wall_dir = 0                                   # v8.2 Lv2沿墙方向锁定
        self.crowded_since = None                               # v8.2 FORWARD连续拥挤计时
        self.last_safety_log = 0

        self.safety = SafetyFilter(
            lambda: self.scan, emergency=em, stop=st, slow=sl,
            robot_half_width=robot_radius)

        self.cmd_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
        # 探索状态广播(latch，后启动的监控节点也能立刻收到) + 手动收尾命令
        self.status_pub = rospy.Publisher('/exploration_status', String, queue_size=1, latch=True)
        self.progress_pub = rospy.Publisher('/exploration_progress', Float32, queue_size=1, latch=True)
        rospy.Subscriber('/explore_command', String, self._command_cb)
        rospy.Subscriber('/map', OccupancyGrid, self._map_cb)
        rospy.Subscriber('/odom', Odometry, self._odom_cb)
        rospy.Subscriber('/scan', LaserScan, self._scan_cb)
        self.rate = rospy.Rate(10)
        self._publish_status('EXPLORING', 0.0)
        rospy.loginfo("[前沿探索v8.8] 启动 | 硬停%.2f/停%.2f/减速%.2f | 位姿:%s | 就近蚕食+激光物理门(堵<%.2f过滤)+永久禁区不重选+开阔出口突围 | 脱困%.0fs/无进展%.0fs | 最长%.0fs",
                      em, st, sl,
                      ("map->base TF" if self.tf_listener is not None else "odom回退"),
                      self.phys_block_dist,
                      self.recover_total_timeout, self.progress_giveup_time,
                      self.max_explore_time)

    # ---------- 回调 ----------
    def _map_cb(self, m):
        self.map = np.array(m.data).reshape(m.info.height, m.info.width); self.map_info = m.info
    def _odom_cb(self, m): self.odom = m
    def _scan_cb(self, m): self.scan = m; self.safety.push_scan(m)

    def _publish_status(self, status, progress=None):
        try:
            self.status_pub.publish(String(data=status))
            if progress is not None: self.progress_pub.publish(Float32(data=float(progress)))
        except Exception:
            pass

    def _command_cb(self, msg):
        """手动收尾：rostopic pub -1 /explore_command std_msgs/String "data: 'finish'"
        人判断'已经建够了'时可随时强制完成 -> 广播COMPLETE -> explore_monitor 自动存栅格图"""
        cmd = (msg.data or '').strip().lower()
        if cmd in ('finish', 'save', 'complete', 'done', 'stop'):
            rospy.logwarn("[v8] 收到手动收尾命令(%s)，结束探索并保存地图", cmd)
            self._finish_exploration("手动收尾")

    def _finish_exploration(self, why):
        """宣告探索完成：停车、进入COMPLETE、广播状态(explore_monitor据此map_saver)，只执行一次"""
        if self.finished:
            return
        self.finished = True
        self._stop()
        self.state = 'COMPLETE'
        self.current_goal = None
        # 清掉一切脱困/回退中间态，避免主循环脱困短路在 COMPLETE 后仍驱动小车
        self.recover_level = 0
        self.recover_start_time = None
        self.recover_total_start = None
        self.backtrack_target = None
        self.retreat_goal = None
        self._publish_status('COMPLETE', 1.0)
        rospy.logwarn("="*54)
        rospy.logwarn("[v8] ===== 探索完成(%s)，已停车并请求保存栅格/语义地图 =====", why)
        rospy.logwarn("[v8] ===== 确认 maps/ 下生成 home_map.pgm/.yaml 后可 Ctrl+C 结束 =====")
        rospy.logwarn("="*54)

    def _state_select(self):
        """SELECT_GOAL 单周期：选前沿；无前沿时连续确认 complete_need 个周期才判定完成，
        防止'前沿恰在冷却中/地图尚未更新'被误判为建完而提前收工。"""
        g = self._select_goal()
        if g is not None:
            self.complete_confirm = 0
            self.no_goal_since = None
            self.current_goal = g
            self.goal_start_time = rospy.Time.now()
            _px, _py = self._pose()[:2]
            self.goal_start_dist = math.hypot(g['x']-_px, g['y']-_py)  # v8.7 记录起始距离,供"无进展快速判死"
            self.state = 'ROTATE'
            return
        self._stop()
        # 仅当【可达域内】再无前沿才趋向完成；只是被冷却/已访问暂时挡住(可达前沿仍在)则清零重来
        fr_all = self._detect_frontiers()
        reach_n = sum(1 for f in fr_all if self._frontier_reachable(f))
        if reach_n == 0:
            self.no_goal_since = None
            self.complete_confirm += 1
            if self.complete_confirm >= self.complete_need:
                self._finish_exploration("全覆盖(无可达前沿)")
        else:
            self.complete_confirm = 0
            # v8.8 地图明明有可达开口、却被激光物理门/冷却连续挡到选不出可走目标(典型:起点被桌椅围住、
            # 地图把桌底误判为free) -> 不能原地停着，主动进入脱困、朝环视记录的最开阔出口突围离开起始窝
            now = rospy.Time.now()
            if self.no_goal_since is None:
                self.no_goal_since = now
            if (self.recover_level == 0 and self.open_exit_yaw is not None and
                    (now-self.no_goal_since).to_sec() > 5.0):
                _px, _py = self._pose()[:2]
                rospy.logwarn("[v8.8] 地图有%d个可达开口但激光门连续5s选不到可走目标，主动朝开阔出口(航向%.0f°)突围",
                              reach_n, math.degrees(self.open_exit_yaw))
                self.no_goal_since = None
                self._enter_recover(_px, _py)

    # ---------- v8.4 地图增长停滞自主完成 ----------
    def _known_cells(self):
        """已知格数(free+occupied，即非unknown)，衡量'已获取多少地图信息'。"""
        if self.map is None:
            return None
        return int(np.count_nonzero(self.map != -1))

    def _update_map_growth(self):
        """按采样周期统计已知格数；增量显著(相对或绝对任一超阈值)就刷新'最后增长时刻'。
        原地打转只会让unknown边界抖动、净增已知面积很小，不会被判为增长。
        返回本周期是否完成了一次采样(供停滞判定跟随该节拍，避免10Hz重复算前沿)。"""
        now = rospy.Time.now()
        if (now - self.last_map_sample_time).to_sec() < self.map_sample_dt:
            return False
        self.last_map_sample_time = now
        k = self._known_cells()
        if k is None:
            return False
        if self.last_known_count is not None:
            dk = k - self.last_known_count
            base = max(self.last_known_count, 1)
            if dk > self.map_stall_min_cells or dk / base > self.map_stall_min_growth:
                self.last_growth_time = now
        self.last_known_count = k
        return True

    def _record_goal_outcome(self, reached):
        self.goal_outcomes.append(bool(reached))

    def _effective_frontiers(self, fr):
        """筛出'有效可达开口'：可达 + 连续边界长度≥eff_frontier_len + 内缩导航点邻域真能站机器人。
        桌椅腿碎边、墙根噪声、钻不进的桌底、障碍背后的封闭未知区都不计入，避免把噪声当成'还有地方没探'，
        也避免车被困时把远处到不了的幽灵开口误当完成/未完成的依据。"""
        if self.map_info is None:
            return [], 3
        min_cells = max(3, int(round(self.eff_frontier_len / self.map_info.resolution)))
        eff = []
        for f in fr:
            if int(f.get('size', 0)) < min_cells:
                continue
            if not self._frontier_reachable(f):
                continue
            tx, ty = self._travel_point(f)
            if self._free_ratio(tx, ty) < self.eff_frontier_free:
                continue
            eff.append(f)
        return eff, min_cells

    def _check_stall_complete(self):
        """v8.6 完成判据：运行足够久 + 地图长期停滞 + 全局已无'有效可达开口' 三者同时满足。
        关键：连续目标失败【不再】单独触发完成——车被困在桌椅阵时会停滞+连续失败，
        但只要还存在有效开口，就是'被困'而非'建完'，应继续脱困/换区。"""
        if self.finished:
            return
        now = rospy.Time.now()
        t_run = (now - self.explore_start_time).to_sec()
        if t_run < self.min_explore_time:
            return
        stall = (now - self.last_growth_time).to_sec()
        if stall < self.map_stall_done_time:
            return
        # 全局有效开口闸门（先刷新可达域，保证 travel/free_ratio 判据用的是当前地图）
        x, y, _ = self._pose()
        try:
            self._update_reachability(x, y)
            fr = self._detect_frontiers()
            eff, min_cells = self._effective_frontiers(fr)
            n_eff = len(eff)
        except Exception:
            return   # 地图/可达性算不出来时保守不完成，等下一采样周期
        if n_eff == 0:
            rospy.logwarn("[v8.6] 地图已%.0fs无增长且无有效可达开口(连续边界≥%.1fm,碎边已过滤)，判定探索完成",
                          stall, self.eff_frontier_len)
            self._finish_exploration("探索完成(已无有效新区域)")
            return
        # 仍有有效开口：是被困，不是建完。打印诊断，继续脱困/困局换区，绝不在这里收尾。
        outcomes = list(self.goal_outcomes)
        fail_streak = 0
        for o in reversed(outcomes):
            if o is False: fail_streak += 1
            else: break
        rospy.logwarn_throttle(10,
            "[v8.6] 仍有%d个有效可达开口(≥%.1fm)但最近连续失败%d次 -> 判定被困,继续脱困/换区而非完成",
            n_eff, self.eff_frontier_len, fail_streak)
        # 兜底：跑到最大探索时长、且持续2倍停滞时间仍打不开(幽灵前沿/彻底困死)，才收尾并诚实标注可能不完整
        if t_run >= self.max_explore_time and stall >= self.map_stall_done_time * 2:
            rospy.logwarn("[v8.6] 达最大探索时长%.0fs且持续%.0fs无增长,收尾(可能未完整,请人工确认;也可手动finish)",
                          self.max_explore_time, stall)
            self._finish_exploration("达到最大探索时长收尾(可能未完整)")

    def _yaw(self):
        if self.odom is None: return 0.0
        q = self.odom.pose.pose.orientation
        return math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
    def _pose(self):
        # 前沿目标点在 map 系：优先取 map->base_link，与目标严格同系；
        # TF 尚不可用（gmapping 未起/瞬时丢帧）时回退 odom，不阻塞主循环。
        if self.tf_listener is not None:
            try:
                trans, rot = self.tf_listener.lookupTransform(
                    self.map_frame, self.base_frame, rospy.Time(0))
                _, _, yaw = euler_from_quaternion(rot)
                return (float(trans[0]), float(trans[1]), float(yaw))
            except Exception:
                pass
        if self.odom is None: return (0,0,0)
        p = self.odom.pose.pose.position
        return (p.x, p.y, self._yaw())
    def _grid_to_world(self, gx, gy):
        i = self.map_info
        return (gx*i.resolution+i.origin.position.x, gy*i.resolution+i.origin.position.y)

    @staticmethod
    def _norm(a):
        while a > math.pi: a -= 2*math.pi
        while a < -math.pi: a += 2*math.pi
        return a
    def _dist_any(self, x, y, pts, rad):
        return any(math.hypot(x-px, y-py) < rad for px, py in pts)

    # ---------- 唯一速度出口 ----------
    def _cmd(self, lin, ang):
        if self.finished:
            # 双保险：宣告完成后，任何路径再请求运动都只发零速
            self.cmd_pub.publish(Twist()); return 'STOP'
        slin, sang, stt = self.safety.filter(lin, ang)
        t = Twist(); t.linear.x = slin; t.angular.z = sang
        self.cmd_pub.publish(t)
        now = rospy.Time.now().to_sec()
        if stt in ('EMERGENCY', 'STOP') and now-self.last_safety_log > 1.0:
            d = self.safety.distances()
            clr = self.safety.path_clearance(float(np.clip(ang*0.6,-0.35,0.35)))
            rospy.logwarn_throttle(1.0,
                "[v8] 安全层%s 通道净空%.2f 五扇区[R%.2f RF%.2f F%.2f LF%.2f L%.2f] 期望(%.2f,%.2f)->(%.2f,%.2f)",
                stt, clr, d[0],d[1],d[2],d[3],d[4], lin, ang, slin, sang)
            self.last_safety_log = now
        return stt
    def _stop(self):
        self.cmd_pub.publish(Twist())

    # ---------- 进展检测 ----------
    def _update_progress(self, x, y):
        now = rospy.Time.now()
        if self.last_progress_pose is None:
            self.last_progress_pose = (x, y); self.last_progress_time = now; return
        if math.hypot(x-self.last_progress_pose[0], y-self.last_progress_pose[1]) > self.progress_min_move:
            self.last_progress_pose = (x, y); self.last_progress_time = now
    def _stalled(self):
        return (rospy.Time.now()-self.last_progress_time).to_sec() > self.stall_time

    # ---------- 前沿 ----------
    def _world_to_grid(self, wx, wy):
        res = self.map_info.resolution
        gx = int((wx-self.map_info.origin.position.x)/res)
        gy = int((wy-self.map_info.origin.position.y)/res)
        return gx, gy

    def _detect_frontiers(self):
        """free邻接unknown的格子聚成前沿簇，返回质心/大小/簇内格坐标(供可达性判断)。
        向量化实现：一次nonzero+bincount，避免对每个簇全图argwhere(O(n簇×总格))。"""
        if self.map is None: return []
        from scipy import ndimage
        unknown = (self.map == -1); free = (self.map == 0)
        mask = free & ndimage.binary_dilation(unknown, iterations=1)
        labeled, n = ndimage.label(mask)
        if n == 0: return []
        ys, xs = np.nonzero(labeled)
        labs = labeled[ys, xs]
        sizes = np.bincount(labs)
        sumx = np.bincount(labs, weights=xs); sumy = np.bincount(labs, weights=ys)
        out = []
        for i in range(1, n+1):
            sz = int(sizes[i])
            if sz < 3: continue
            sel = (labs == i)
            wx, wy = self._grid_to_world(float(sumx[i]/sz), float(sumy[i]/sz))
            out.append({'x': wx, 'y': wy, 'size': sz, 'gx': xs[sel], 'gy': ys[sel]})
        return out

    def _update_reachability(self, rx, ry):
        """在free栅格上做8连通标注，求机器人当前所在连通域作为'可达域'。
        v8.1: 先对free做形态学闭运算，桥接比机器人窄的桌椅腿/雷达噪点细缝，
        避免真实可绕行区域被零星障碍点切碎而误判不可达；同时算free距离变换供目标内缩。"""
        if self.map is None: return
        from scipy import ndimage
        free = (self.map == 0)
        self.free_edt = ndimage.distance_transform_edt(free)   # 每格到最近非free格距离(格)
        # 抗碎裂：把"小于车体尺度的孤立障碍块"(桌椅腿/雷达噪点)视为可贴边穿过，
        # 连续墙/大家具是大连通块予以保留——比形态学闭运算更精准，不会穿过连续薄墙
        s8 = np.ones((3,3), dtype=np.uint8)
        trav = free
        if self.reach_check:
            occupied = (self.map >= 60)
            olab, on_ = ndimage.label(occupied, structure=s8)
            if on_ > 0:
                osizes = np.bincount(olab.ravel())
                rc = max(1, int(round(self.reach_min_obst/self.map_info.resolution)))
                max_cells = rc*rc
                small = [i for i in range(1, on_+1) if osizes[i] <= max_cells]
                if small:
                    trav = free | np.isin(olab, small)
        self.free_labeled, _ = ndimage.label(trav, structure=s8)
        h, w = self.map.shape
        gx, gy = self._world_to_grid(rx, ry)
        lab = 0
        if 0 <= gy < h and 0 <= gx < w: lab = int(self.free_labeled[gy, gx])
        if lab == 0:   # 机器人恰好压在非free格(未知边缘)，取7x7邻域内最多的free标签
            vals = []
            for ddy in range(-3,4):
                for ddx in range(-3,4):
                    yy, xx = gy+ddy, gx+ddx
                    if 0 <= yy < h and 0 <= xx < w and self.free_labeled[yy,xx] > 0:
                        vals.append(int(self.free_labeled[yy,xx]))
            if vals:
                vals.sort(); lab = max(set(vals), key=vals.count)
        self.robot_reach_label = lab

    def _travel_point(self, f):
        """前沿导航点内缩：前沿簇本身贴在未知边界，车受安全距离限制永远靠不上去。
        在簇质心局部窗口内找'离任意障碍≥goal_inset'且离质心最近的free格，
        把目标点从墙根/桌椅腿边后撤到free内部，方向仍对准该前沿；太薄则取簇内最深处。"""
        if self.free_edt is None or self.map is None:
            return f['x'], f['y']
        res = self.map_info.resolution; h, w = self.map.shape
        need = self.goal_inset/res
        cgx = int(round(float(np.mean(f['gx'])))); cgy = int(round(float(np.mean(f['gy']))))
        R = int(need)+3
        best = None; best_d = 1e18
        y0,y1 = max(0,cgy-R), min(h,cgy+R+1); x0,x1 = max(0,cgx-R), min(w,cgx+R+1)
        for yy in range(y0,y1):
            for xx in range(x0,x1):
                if self.free_edt[yy,xx] >= need:
                    dd = (xx-cgx)**2+(yy-cgy)**2
                    if dd < best_d: best_d = dd; best = (xx,yy)
        if best is None:   # 前沿整体过薄：退而取簇内离障碍最远的格子
            gx, gy = f['gx'], f['gy']
            m = (gx>=0)&(gx<w)&(gy>=0)&(gy<h); gx,gy=gx[m],gy[m]
            if len(gx)==0: return f['x'],f['y']
            bi = int(np.argmax(self.free_edt[gy,gx])); best=(int(gx[bi]),int(gy[bi]))
        return self._grid_to_world(float(best[0]), float(best[1]))

    def _frontier_reachable(self, f):
        if not self.reach_check or self.free_labeled is None or self.robot_reach_label in (None, 0):
            return True
        h, w = self.map.shape
        gx, gy = f['gx'], f['gy']
        m = (gx >= 0)&(gx < w)&(gy >= 0)&(gy < h)
        if not np.any(m): return False
        return bool(np.any(self.free_labeled[gy[m], gx[m]] == self.robot_reach_label))

    # ---- 失败时空冷却（指数退避，非永久，保证没建完以后还会回来）----
    def _add_cooldown(self, wx, wy, now_sec):
        for c in self.goal_cooldowns:
            if math.hypot(wx-c['x'], wy-c['y']) <= self.cooldown_radius:
                c['fails'] += 1; c['t0'] = now_sec
                c['x'] = (c['x']+wx)*0.5; c['y'] = (c['y']+wy)*0.5
                return c['fails']
        self.goal_cooldowns.append({'x':wx,'y':wy,'t0':now_sec,'fails':1})
        return 1

    def _cooldown_secs(self, fails):
        if fails >= self.cooldown_permanent_fails: return float('inf')
        return min(self.cooldown_base*(2**(fails-1)), self.cooldown_max)

    def _in_cooldown(self, wx, wy, now_sec, ignore=False):
        if ignore: return False
        for c in self.goal_cooldowns:
            if math.hypot(wx-c['x'], wy-c['y']) <= self.cooldown_radius:
                if now_sec-c['t0'] < self._cooldown_secs(c['fails']):
                    return True
        return False

    # ---- 困局检测：连续多次失败都困在同一小区域 -> 形成困局区，强制换区 ----
    def _record_fail(self, wx, wy):
        self.fail_goals.append((wx,wy))
        self.fail_goals = self.fail_goals[-(self.region_fail_count+1):]
        if len(self.fail_goals) >= self.region_fail_count:
            recent = self.fail_goals[-self.region_fail_count:]
            cx = sum(p[0] for p in recent)/len(recent)
            cy = sum(p[1] for p in recent)/len(recent)
            far = max(math.hypot(px-cx,py-cy) for px,py in recent)
            if far <= self.region_radius and (self.stuck_region is None or
                    math.hypot(cx-self.stuck_region['x'],cy-self.stuck_region['y']) > 1e-3):
                self.stuck_region = {'x':cx,'y':cy}
                rospy.logwarn("[v8] 检测到困局区@(%.2f,%.2f) 连续%d次失败，进入强制换区",
                              cx,cy,self.region_fail_count)

    def _note_goal_reached(self, wx, wy):
        """成功到达前沿：若已走出困局区则清除困局与失败记忆，并减轻该处冷却(证明其实能到)"""
        escaped = True
        if self.stuck_region is not None:
            if math.hypot(wx-self.stuck_region['x'],wy-self.stuck_region['y']) <= self.region_radius:
                escaped = False
            else:
                rospy.loginfo("[v8] 已走出困局区，恢复正常选点")
                self.stuck_region = None; self.fail_goals = []
        # 到达点附近的冷却记录视为误判，移除
        self.goal_cooldowns = [c for c in self.goal_cooldowns
                               if math.hypot(wx-c['x'],wy-c['y']) > self.cooldown_radius]
        return escaped


    def _free_ratio(self, wx, wy):
        if self.map is None: return 1.0
        res = self.map_info.resolution
        rc = max(2, int(0.18/res))
        gx = int((wx-self.map_info.origin.position.x)/res)
        gy = int((wy-self.map_info.origin.position.y)/res)
        h, w = self.map.shape; tot = 0; blk = 0
        for dy in range(-rc, rc+1):
            for dx in range(-rc, rc+1):
                if dx*dx+dy*dy > rc*rc: continue
                xx, yy = gx+dx, gy+dy
                if 0 <= xx < w and 0 <= yy < h:
                    tot += 1
                    if self.map[yy, xx] >= 60: blk += 1
        return 1-blk/max(1, tot)

    def _laser_clear_toward(self, wx, wy, x, y, yaw):
        """v8.8：假设车头对准世界点(wx,wy)后，该航向矩形通道当前激光实测能走多远(m)。
        地图free可能把桌底/椅间/玻璃误判为可通行(2D激光盲区)，以此把'物理第一跳'拉回现实。
        无激光数据时返回 inf(不阻塞，回退到纯地图行为)。"""
        if not self.use_laser_gate or self.scan is None:
            return float('inf')
        rel = self._norm(math.atan2(wy-y, wx-x) - yaw)
        try:
            return self.safety.path_clearance(heading_bias=rel, lookahead=self.laser_gate_lookahead)
        except Exception:
            return float('inf')

    def _permanently_banned(self, wx, wy):
        """v8.8：该点是否落在'永久判死'冷却区(fails≥permanent_fails)。
        永久区在任何放宽等级(含困局换区/级3兜底)都不得再选——这是'反复去同一老地方'的直接修复。"""
        for c in self.goal_cooldowns:
            if c['fails'] >= self.cooldown_permanent_fails and \
               math.hypot(wx-c['x'], wy-c['y']) <= self.ban_radius:
                return True
        return False

    def _update_open_exit(self, yaw, heading_bias=0.0):
        """v8.8：记录当前激光看到的最开阔通道对应的全局航向，供起点即困局时朝真实出口突围。"""
        if not self.use_laser_gate or self.scan is None:
            return
        try:
            clr = self.safety.path_clearance(heading_bias=heading_bias,
                                             lookahead=self.open_exit_clear_min)
        except Exception:
            return
        if clr > self.open_exit_clear:
            self.open_exit_clear = clr
            self.open_exit_yaw = self._norm(yaw + heading_bias)

    def _score_frontier(self, f, x, y, yaw, escaping):
        """前沿打分：信息增益(簇大小) - 距离代价 + 轻微朝向偏好 - 重访惩罚 + 困局远离奖励"""
        d = math.hypot(f['x']-x, f['y']-y)
        ang = self._norm(math.atan2(f['y']-y, f['x']-x)-yaw)
        w_orient = 0.1 if escaping else self.w_orient
        score = self.w_size*f['size'] - self.w_dist*0.5*d + w_orient*max(0.0, math.cos(ang))
        # 重访惩罚：离已到达点越近越不优先（走廊必经之路只是轻微扣分，不禁止）
        if self.visited_points:
            dv = min(math.hypot(f['x']-px, f['y']-py) for px, py in self.visited_points)
            if dv < self.visited_penalty_r:
                score -= self.w_novel*(1-dv/self.visited_penalty_r)
        # 冷却中的区域额外扣分（正常级别已过滤，双保险）
        for c in self.goal_cooldowns:
            dc = math.hypot(f['x']-c['x'], f['y']-c['y'])
            if dc < self.cooldown_radius:
                score -= self.w_novel*1.5*(1-dc/self.cooldown_radius)
        # 困局逃逸：离困局中心越远越优先（战略性离开问题区域）
        if escaping:
            ds = math.hypot(f['x']-self.stuck_region['x'], f['y']-self.stuck_region['y'])
            score += min(ds/self.region_radius, 3.0)*2.0
        return score

    def _select_goal(self):
        now = rospy.Time.now()
        if (now-self.last_map_time).to_sec() < self.map_update_interval:
            return self.current_goal
        self.last_map_time = now
        x, y, yaw = self._pose()
        self._update_reachability(x, y)          # 刷新可达free连通域(抗碎裂) + free距离变换
        fr = self._detect_frontiers()
        if not fr: return None
        n_reach = sum(1 for f in fr if self._frontier_reachable(f))
        now_s = now.to_sec()
        escaping = self.stuck_region is not None
        # 逐级放宽：(free比例, 允许已访问, 忽略冷却, 忽略死胡同, 忽略可达性)
        # 前3级要求可达；最后兜底级连可达性也忽略，防止连通域被桌椅腿切碎时无目标可选
        levels = [(0.85,False,False,False,False),(0.60,False,False,False,False),
                  (0.40,True,True,False,False),(0.0,True,True,True,True)]
        # v8.7 就近蚕食：正常模式按距离圈由近及远(每圈内部再逐级放宽)，永远先吃最近的可达开口，
        # 走到后地图更新自然产生下一个近前沿，逐步推进；避免被信息增益带到5~6m外到不了的幽灵远点。
        # 困局逃逸用固定近距上限 escape_max_dist(不再按倍率放到6m)。
        if escaping:
            rings = [(self.min_frontier_dist, self.escape_max_dist)]
            use_levels = levels
        else:
            rings = [(self.min_frontier_dist, self.near_radius),
                     (self.near_radius, self.mid_radius),
                     (self.mid_radius, self.goal_max_dist)]
            use_levels = levels[:3]

        def gather(lo, hi, lvl, inner_lo):
            fth, allow_vis, ignore_cd, ignore_dead, ignore_reach = lvl
            out = []
            for f in fr:
                if not ignore_reach and not self._frontier_reachable(f):
                    continue                                   # 障碍背后/封闭区域前沿优先过滤
                tx, ty = self._travel_point(f)                 # 内缩到free内部的实际导航点(不贴障碍)
                d = math.hypot(tx-x, ty-y)
                if d < self.min_frontier_dist or d > hi: continue
                if inner_lo is not None and d <= inner_lo: continue   # 外圈只取(inner_lo, hi]，保证由近及远
                # v8.8 永久判死区：任何放宽等级(含困局换区/级3兜底)都不得再选，
                # 根治"失败到第3/4/5次被永久冷却的幽灵点仍被困局换区反复重选"
                if self._permanently_banned(tx, ty): continue
                if not allow_vis and self._dist_any(tx,ty,self.visited_points,self.visited_radius): continue
                if not ignore_cd and self._in_cooldown(tx,ty,now_s): continue
                if not ignore_dead and self._dist_any(tx,ty,self.deadend_blacklist,self.deadend_radius): continue
                if self._free_ratio(tx,ty) < fth: continue
                if escaping and not ignore_reach and math.hypot(
                        tx-self.stuck_region['x'],ty-self.stuck_region['y']) <= self.region_radius:
                    continue                                   # 困局逃逸期先不选困局区内的前沿
                # v8.8 激光物理门：地图可能把桌底/椅间当free(2D盲区)，用当前实测净空把第一跳拉回现实
                clear = self._laser_clear_toward(tx, ty, x, y, yaw)
                laser_block = (not math.isinf(clear)) and clear < self.phys_block_dist
                # 近距第一跳：对准后眼前仍物理堵死 -> 可达等级直接过滤(级3仅罚分，保留极端兜底)
                if laser_block and d <= self.near_radius and not ignore_reach:
                    continue
                g = dict(f); g['bx']=f['x']; g['by']=f['y']; g['x']=tx; g['y']=ty
                sc = self._score_frontier(g, x, y, yaw, escaping)
                if not math.isinf(clear):
                    if laser_block:
                        sc -= self.w_novel*3.0                 # 眼前物理堵死强罚(中距/级3也排到最后)
                    else:
                        sc += self.w_laser_open*min(clear/self.open_exit_clear_min, 1.0)  # 眼前越开阔越优先=真实出口
                out.append((sc, g, d))
            return out

        for ri,(lo,hi) in enumerate(rings):
            inner = None if ri == 0 else lo
            for li,lvl in enumerate(use_levels):
                cands = gather(lo, hi, lvl, inner)
                if cands:
                    cands.sort(reverse=True, key=lambda c:c[0])
                    b = cands[0][1]
                    rospy.loginfo("[v8.8] 选中导航点@(%.2f,%.2f)[边界(%.2f,%.2f)] 距=%.2f 簇%d/可达%d 候选=%d 圈%d级%d%s",
                                  b['x'],b['y'],b['bx'],b['by'],cands[0][2],len(fr),n_reach,len(cands),ri,li,
                                  " [困局换区]" if escaping else "")
                    return b
        if not escaping:
            # 兜底：连通域被桌椅腿切碎、可达等级全无目标时，允许忽略可达性，但仍限近距、绝不奔远端
            cands = gather(self.min_frontier_dist, self.goal_max_dist, levels[3], None)
            if cands:
                cands.sort(reverse=True, key=lambda c:c[0]); b = cands[0][1]
                rospy.loginfo("[v8.8] 兜底选中导航点@(%.2f,%.2f) 距=%.2f 簇%d 候选=%d",
                              b['x'],b['y'],cands[0][2],len(fr),len(cands))
                return b
        rospy.loginfo_throttle(5,
            "[v8.8] 暂无可选前沿（总簇%d 可达%d 冷却%d 死胡同%d 已访问%d）",
            len(fr), n_reach, len(self.goal_cooldowns), len(self.deadend_blacklist), len(self.visited_points))
        return None

    def _record_trail(self, x, y):
        if self.last_trail_pos is None:
            self.last_trail_pos=(x,y); self.trail.append((x,y)); return
        if math.hypot(x-self.last_trail_pos[0],y-self.last_trail_pos[1]) > self.trail_interval:
            self.trail.append((x,y)); self.last_trail_pos=(x,y)
            if len(self.trail)>25: self.trail.pop(0)

    # ---------- v8.2 开阔面包屑：记住"我曾经在开阔处"，被困时果断撤回 ----------
    def _record_open_anchor(self, x, y, clear):
        """前进中正前足够开阔就稀疏记一个锚点（来路方向上确认过可通行的点）"""
        if clear < self.open_space_dist:
            return
        if self.last_anchor_pos is not None and \
                math.hypot(x-self.last_anchor_pos[0], y-self.last_anchor_pos[1]) < self.anchor_interval:
            return
        self.open_anchors.append((x, y)); self.last_anchor_pos = (x, y)
        if len(self.open_anchors) > self.anchor_max: self.open_anchors.pop(0)

    def _pick_retreat_goal(self, x, y):
        """挑一个距被困点 retreat_min~retreat_max、物理距离最近的开阔锚点作为撤出目标；
        无锚点时退而从历史轨迹里找。保证撤出点既不在脚下(太近)、也不跨大半个地图(太远)。"""
        best = None; bd = 1e9
        for ax, ay in self.open_anchors:
            d = math.hypot(ax-x, ay-y)
            if self.retreat_min <= d <= self.retreat_max and d < bd:
                bd, best = d, (ax, ay)
        if best is None:
            for tx, ty in reversed(self.trail):
                d = math.hypot(tx-x, ty-y)
                if self.retreat_min <= d <= self.retreat_max:
                    best = (tx, ty); break
        return best

    # ---------- 脱困 ----------
    def _enter_recover(self, x, y):
        now = rospy.Time.now()
        if self.recover_level == 0:
            self.recover_level = 1
            self.recover_start_time = now
            self.recover_total_start = now
            self.recover_enter_pose = (x, y); self.clear_since = None
            self.lv1_escape_dir = 0; self.lv1_lock_yaw = self._yaw()
            rospy.loginfo("[v8] 进入脱困 Lv1 @(%.2f,%.2f)", x, y)
        else:
            self.recover_level += 1
            self.recover_start_time = now; self.clear_since = None
            if self.recover_level == 2:
                rc, lc = self.safety.side_clearance()
                self.lv2_wall_dir = 1 if lc >= rc else -1   # 沿墙方向进入时锁定，不逐帧翻转
                rospy.loginfo("[v8] 升级 Lv2 沿墙走(锁定%s侧)", "左" if self.lv2_wall_dir>0 else "右")
            elif self.recover_level == 3:
                self.retreat_goal = self._pick_retreat_goal(x, y)
                if self.retreat_goal is None: self._start_backtrack()
                if self.retreat_goal:
                    rospy.loginfo("[v8] 升级 Lv3 朝开阔锚点撤出@(%.2f,%.2f)", *self.retreat_goal)
                else:
                    rospy.loginfo("[v8] 升级 Lv3 轨迹回退(无开阔锚点)")
            elif self.recover_level >= 4:
                self.uturn_start_yaw = self._yaw()
                self.lv4_escape_dir = 0; self.lv4_forward_since = None
                if self.retreat_goal is None: self.retreat_goal = self._pick_retreat_goal(x, y)
                rospy.loginfo("[v8] 升级 Lv4 180掉头%s", "并对准来路撤出" if self.retreat_goal else "")

    def _recover_done(self, x, y, clear):
        """真正回到开阔：几何通道净空>avoid*1.2、持续hold、且离开卡住点足够远"""
        now = rospy.Time.now()
        dur = (now-self.recover_start_time).to_sec() if self.recover_start_time else 0
        ok = clear > self.avoid_dist*1.2
        if ok:
            if self.clear_since is None: self.clear_since = now
            held = (now-self.clear_since).to_sec()
        else:
            self.clear_since = None; held = 0
        moved = math.hypot(x-self.recover_enter_pose[0],y-self.recover_enter_pose[1]) if self.recover_enter_pose else 0
        return dur > self.recover_min_dur and held > self.recover_clear_hold and moved > self.recover_escape_move

    def _exit_recover(self, x, y):
        # 只有 Lv3/Lv4 仍绕不出去才判定为真死胡同；Lv1/Lv2 不标，避免误杀可探索区
        if self.recover_level >= 3 and self.recover_enter_pose:
            ex, ey = self.recover_enter_pose
            if not self._dist_any(ex,ey,self.deadend_blacklist,self.deadend_radius):
                self.deadend_blacklist.append((ex,ey))
                rospy.logwarn("[v8] 高级脱困确认死胡同@(%.2f,%.2f) 共%d", ex,ey,len(self.deadend_blacklist))
        rospy.loginfo("[v8] 脱困成功(Lv%d) 继续目标", self.recover_level)
        self.recover_level=0; self.recover_start_time=None; self.recover_enter_pose=None
        self.clear_since=None; self.backtrack_target=None; self.uturn_start_yaw=None
        self.retreat_goal=None; self.lv1_escape_dir=0; self.lv1_lock_yaw=None; self.lv2_wall_dir=0
        self.lv4_escape_dir=0; self.lv4_forward_since=None; self.crowded_since=None
        self.last_progress_pose=(x,y); self.last_progress_time=rospy.Time.now()
        self.state = 'FORWARD' if self.current_goal else 'SELECT_GOAL'

    def _abort_current_goal(self, x, y, reason):
        """脱困彻底失败的终极出口：放弃当前前沿、拉黑、回SELECT_GOAL重选。
        防止任何一级脱困（尤其Lv4无法再升级）无限卡死或左右摇摆。"""
        if self.current_goal is not None:
            gx_, gy_ = self.current_goal['x'], self.current_goal['y']
            fails = self._add_cooldown(gx_, gy_, rospy.Time.now().to_sec())
            self._record_fail(gx_, gy_)
            cd_ = self._cooldown_secs(fails)
            rospy.logwarn("[v8] 放弃目标@(%.2f,%.2f) 第%d次失败 冷却%.0fs: %s",
                          gx_, gy_, fails, (cd_ if cd_ != float('inf') else -1.0), reason)
        if self.recover_enter_pose and not self._dist_any(x, y, self.deadend_blacklist, self.deadend_radius):
            self.deadend_blacklist.append((x, y))
            rospy.logwarn("[v8] 标记不可达区域@(%.2f,%.2f) 共%d", x, y, len(self.deadend_blacklist))
        self.current_goal = None; self._stop()
        self._record_goal_outcome(False)
        self.recover_level=0; self.recover_start_time=None; self.recover_total_start=None
        self.recover_enter_pose=None; self.clear_since=None
        self.backtrack_target=None; self.uturn_start_yaw=None
        self.retreat_goal=None; self.lv1_escape_dir=0; self.lv1_lock_yaw=None; self.lv2_wall_dir=0
        self.lv4_escape_dir=0; self.lv4_forward_since=None; self.crowded_since=None
        self.last_progress_pose=(x,y); self.last_progress_time=rospy.Time.now()
        self.state = 'SELECT_GOAL'

    def _start_backtrack(self):
        if len(self.trail) >= 2:
            self.trail.pop(); self.backtrack_target = self.trail[-1]
        else: self.backtrack_target = None

    def _check_goal_no_progress(self, x, y):
        """v8.7：朝目标持续无法接近（地图幽灵 free / 物理不可达，如桌底、镂空、玻璃）时，
        在脱困中后段(Lv2起)提前放弃，不必每个伪目标都耗满 40s 脱困。
        只对较远(>1.5m)目标生效，且要求已努力转向/沿墙过，避免误伤临门一脚与正常绕障。"""
        if self.current_goal is None or self.goal_start_dist is None or self.goal_start_time is None:
            return False
        if self.goal_start_dist <= 1.5 or self.recover_level < 2:
            return False
        el = (rospy.Time.now() - self.goal_start_time).to_sec()
        if el < self.progress_giveup_time:
            return False
        d = math.hypot(self.current_goal['x']-x, self.current_goal['y']-y)
        if (self.goal_start_dist - d) < self.progress_min_gain:
            rospy.logwarn("[v8.8] 朝目标@(%.2f,%.2f) %.0fs仅接近%.2fm(<%.2f)，疑似不可达，提前放弃换点",
                          self.current_goal['x'], self.current_goal['y'],
                          el, self.goal_start_dist-d, self.progress_min_gain)
            self._abort_current_goal(x, y, "朝目标%.0fs无进展(疑似幽灵/不可达)" % el)
            return True
        return False

    def _recover(self, x, y, yaw):
        now = rospy.Time.now()
        # 脱困总超时兜底：无论卡在哪一级，超时即放弃当前目标换前沿，杜绝无限卡死/摇摆
        total = (now-self.recover_total_start).to_sec() if self.recover_total_start else 0
        if total > self.recover_total_timeout:
            self._abort_current_goal(x, y, "脱困总耗时%.0fs超限" % total); return
        clear = self.safety.path_clearance()          # 正前通道净空
        rc, lc = self.safety.side_clearance()         # 右/左前侧净空
        dur = (now-self.recover_start_time).to_sec() if self.recover_start_time else 0
        tgt_rel = None
        if self.current_goal:
            tgt_rel = self._norm(math.atan2(self.current_goal['y']-y, self.current_goal['x']-x)-yaw)
        # v8.8 起点即困局(还没有任何开阔面包屑)时，脱困不再偏向导致失败的目标方向(常是地图幽灵)，
        # 改偏好环视/行进中实测记录的最开阔出口；正常途中遇障(已有锚点)仍偏向目标绕行。
        prefer_rel = tgt_rel
        if not self.open_anchors and self.open_exit_yaw is not None:
            prefer_rel = self._norm(self.open_exit_yaw - yaw)

        if self.recover_level == 1:
            if self._recover_done(x,y,clear): self._exit_recover(x,y); return
            if dur > self.lv_max_dur[1]: self._enter_recover(x,y); return
            if clear > self.avoid_dist:
                # 通道已开，朝目标方向缓慢前探
                self._cmd(self.max_linear*0.4, self.max_angular*0.3*(1 if lc>=rc else -1))
            else:
                # 转向锁定：VFH只在首次、或朝锁定方向转过relock角度仍不通时重选，
                # 期间转向方向恒定，避免逐帧重选在噪声下左右摇摆
                if self.lv1_escape_dir == 0 or (self.lv1_lock_yaw is not None and
                        abs(self._norm(yaw-self.lv1_lock_yaw)) >= self.lv1_relock_angle):
                    ang_deg, _ = self.safety.best_escape_dir(prefer_rel)
                    if ang_deg is None:
                        _, lc0 = self.safety.side_clearance(); rc0,_ = self.safety.side_clearance()
                        self.lv1_escape_dir = 1 if lc0 >= rc0 else -1
                    else:
                        self.lv1_escape_dir = 1 if ang_deg >= 0 else -1
                    self.lv1_lock_yaw = yaw
                self._cmd(0.0, self.max_angular*self.lv1_escape_dir)
            return

        if self.recover_level == 2:
            if self._recover_done(x,y,clear): self._exit_recover(x,y); return
            if dur > self.lv_max_dur[2]: self._enter_recover(x,y); return
            wd = self.lv2_wall_dir if self.lv2_wall_dir != 0 else (1 if lc >= rc else -1)
            if clear < self.creep_clear:
                self._cmd(0.0, self.max_angular*wd)          # 连蠕行净空都没有，只转向
            else:
                # 净空>creep_clear(0.24,硬停0.2仍兜底)即可贴墙低速蠕行，不再被stop=0.28完全锁死
                side = lc if wd > 0 else rc
                ang = 0.25*wd if side > 0.45 else (-0.25*wd if side < 0.2 else 0.0)
                v = self.creep_speed if clear < self.safety.stop else self.max_linear*0.55
                self._cmd(v, ang)
            return

        if self.recover_level == 3:
            if self.retreat_goal is not None:
                # 首选：朝记忆中的最近开阔锚点撤出（车头朝前开向来路，高级回溯）
                tx, ty = self.retreat_goal
                if math.hypot(tx-x, ty-y) < 0.4:
                    if clear > self.avoid_dist*1.2:
                        self._exit_recover(x, y); return       # 已撤到开阔处
                    nxt = self._pick_retreat_goal(x, y)        # 该锚点仍挤，换更远的
                    self.retreat_goal = nxt
                    if nxt is None: self._enter_recover(x, y)
                    return
                if dur > self.lv_max_dur[3]: self._enter_recover(x,y); return
                err = self._norm(math.atan2(ty-y, tx-x)-yaw)
                if abs(err) > 0.25:
                    # 整体转向对准来路，允许转任意角度(不受VFH±70°限制)，方向由err唯一确定
                    self._cmd(0.0, self.max_angular*(1 if err > 0 else -1))
                elif clear < self.creep_clear:
                    self._cmd(0.0, 0.3*(1 if err >= 0 else -1))   # 对准了但太近，小幅找缝
                else:
                    v = self.creep_speed if clear < self.safety.stop else self.max_linear*0.5
                    self._cmd(v, 0.4*err)                         # 朝锚点直线/微修正撤出
                return
            # 无开阔锚点时退回相邻轨迹点回退
            if self.backtrack_target is None:
                self._start_backtrack()
                if self.backtrack_target is None: self._enter_recover(x,y); return
            tx, ty = self.backtrack_target
            if math.hypot(tx-x,ty-y) < 0.3:
                if clear > self.avoid_dist*1.3: self._exit_recover(x,y); return
                if len(self.trail)>=2:
                    self.trail.pop(); self.backtrack_target=self.trail[-1]
                else: self._enter_recover(x,y)
                return
            if dur > self.lv_max_dur[3]: self._enter_recover(x,y); return
            err = self._norm(math.atan2(ty-y,tx-x)-yaw)
            if clear < self.creep_clear:
                ad,_ = self.safety.best_escape_dir()
                self._cmd(0.0, self.max_angular*(1 if (ad is None or ad>0) else -1))
            elif abs(err) > 0.3:
                self._cmd(0.0, self.max_angular*(1 if err>0 else -1))
            else:
                self._cmd(self.max_linear*0.55, 0.0)
            return

        if self.recover_level >= 4:
            # Lv4是最高级、无法再升级，本级超时直接走终极放弃出口，避免无限摇摆
            if dur > self.lv4_max_dur:
                self._abort_current_goal(x, y, "Lv4掉头后%.0fs仍无法离开" % dur); return
            # 阶段1转向：有撤出锚点就对准来路锚点，否则机械转180
            if self.retreat_goal is not None:
                aim = self._norm(math.atan2(self.retreat_goal[1]-y, self.retreat_goal[0]-x)-yaw)
            elif self.open_exit_yaw is not None and not self.open_anchors:
                aim = self._norm(self.open_exit_yaw-yaw)   # v8.8 起点窝无锚点：对准环视实测最开阔出口，而非盲目转180
            else:
                aim = self._norm(self.uturn_start_yaw+math.pi-yaw)
            if abs(aim) >= 0.2:
                self._cmd(0.0, 0.35*(1 if aim>0 else -1)); return
            # 阶段2：已对准。净空>蠕行线即低速撤出(不再要求>avoid才动)，朝锚点微修正
            if clear > self.creep_clear:
                if self.lv4_forward_since is None: self.lv4_forward_since = now
                kp = 0.0
                if self.retreat_goal is not None:
                    kp = 0.4*self._norm(math.atan2(self.retreat_goal[1]-y, self.retreat_goal[0]-x)-yaw)
                v = self.creep_speed if clear < self.safety.stop else self.max_linear*0.5
                self._cmd(v, kp)
                if self._recover_done(x,y,clear): self._exit_recover(x,y)
            else:
                # 前方不通：锁定一个避让方向持续转到通道打开，方向一旦定了就不每帧跳变
                if self.lv4_escape_dir == 0:
                    ad,_ = self.safety.best_escape_dir()
                    self.lv4_escape_dir = 1 if (ad is None or ad >= 0) else -1
                    rospy.loginfo("[v8] Lv4锁定避让方向: %s", "左" if self.lv4_escape_dir>0 else "右")
                self._cmd(0.0, self.max_angular*self.lv4_escape_dir)
            return

    # ---------- 主循环 ----------
    def run(self):
        while not rospy.is_shutdown():
            if self.map is None or self.odom is None or self.scan is None:
                self.rate.sleep(); continue
            x, y, yaw = self._pose()
            self._update_progress(x, y)

            # v8.4 地图增长停滞自主完成（跟随采样节拍判定，可能在此置 finished）
            if self._update_map_growth():
                self._check_stall_complete()

            # 完成/手动收尾最高优先级闸：必须排在脱困短路之前。
            # 否则 finish 时若正处脱困(recover_level>0)，_recover 会继续发速度并把 COMPLETE 改回去，车停不下来
            if self.finished:
                self.state = 'COMPLETE'
                self._stop()
                rospy.loginfo_throttle(5,
                    "[v8] 探索已完成并请求保存，确认 maps/ 生成后可 Ctrl+C（或手机点结束保存）退出。")
                self.rate.sleep(); continue

            if self.recover_level > 0:
                if self._check_goal_no_progress(x, y):   # v8.7 朝远点无进展(幽灵/不可达)快速放弃，不空耗40s
                    self.rate.sleep(); continue
                self._recover(x, y, yaw); self.rate.sleep(); continue

            if self.state == 'INIT_SCAN':
                # 前向180°雷达：启动先原地转满一圈，把起点左右后全周扫出来再选点，
                # 否则初始前方前沿簇远大于未扫描的身后，车会一头直行、永不探索起点后方
                if self.scan_start_yaw is None:
                    self.scan_start_yaw = yaw; self.last_scan_yaw = yaw; self.scan_accum = 0.0
                    rospy.loginfo("[v8] 启动环视：原地转%.0f°建立全周初始地图", math.degrees(self.init_scan_angle))
                d_yaw = self._norm(yaw-self.last_scan_yaw); self.last_scan_yaw = yaw
                self.scan_accum += abs(d_yaw)
                self._update_open_exit(yaw, 0.0)   # v8.8 环视逐朝向记录最开阔突围航向(起点即困局时用)
                if self.scan_accum >= self.init_scan_angle:
                    self._stop(); self.state = 'SELECT_GOAL'
                    rospy.loginfo("[v8] 环视完成(累计%.0f°)，开始选前沿", math.degrees(self.scan_accum))
                    if self.open_exit_yaw is not None:
                        rospy.loginfo("[v8.8] 环视最开阔出口: 航向%.0f° 净空%.2fm",
                                      math.degrees(self.open_exit_yaw), min(self.open_exit_clear, 9.0))
                else:
                    self._cmd(0.0, self.init_scan_speed)
                self.rate.sleep(); continue

            if self.state == 'SELECT_GOAL':
                self._state_select()

            elif self.state == 'ROTATE':
                if self.current_goal is None: self.state='SELECT_GOAL'; continue
                err = self._norm(math.atan2(self.current_goal['y']-y,self.current_goal['x']-x)-yaw)
                if abs(err) < 0.2:
                    self._stop(); self.state='FORWARD'
                    self.last_progress_pose=(x,y); self.last_progress_time=rospy.Time.now()
                    self.crowded_since=None
                else:
                    self._cmd(0.0, self.max_angular*(1 if err>0 else -1))

            elif self.state == 'FORWARD':
                if self.current_goal is None: self.state='SELECT_GOAL'; continue
                self._record_trail(x, y)
                if (rospy.Time.now()-self.goal_start_time).to_sec() > self.goal_timeout:
                    gx_,gy_ = self.current_goal['x'],self.current_goal['y']
                    fails = self._add_cooldown(gx_,gy_,rospy.Time.now().to_sec())
                    self._record_fail(gx_,gy_)
                    rospy.logwarn("[v8] 目标超时@(%.2f,%.2f) 第%d次失败，临时冷却并换目标", gx_,gy_,fails)
                    self._record_goal_outcome(False)
                    self.current_goal=None; self._stop(); self.state='SELECT_GOAL'; continue
                if self._stalled():
                    rospy.logwarn("[v8] %.0fs无位移触发脱困", self.stall_time)
                    self._stop(); self._enter_recover(x,y); continue

                # 几何通道净空（沿当前期望航向）
                dx=self.current_goal['x']-x; dy=self.current_goal['y']-y
                goal_yaw_err = self._norm(math.atan2(dy,dx)-yaw)
                clear = self.safety.path_clearance(heading_bias=float(np.clip(goal_yaw_err,-0.35,0.35)))
                self._record_open_anchor(x, y, clear)   # 开阔处留下面包屑，被困时撤回用
                if clear < self.creep_clear:
                    # 比蠕行线(0.24)还近，逼近0.2硬底线：立即停并脱困
                    self._stop(); self._enter_recover(x,y); continue

                d = math.hypot(dx,dy)
                if d < self.goal_tolerance:
                    rospy.loginfo("[v8] 到达前沿@(%.2f,%.2f)", x,y)
                    self.visited_points.append((x,y)); self._note_goal_reached(x,y); self._stop()
                    self._record_goal_outcome(True)
                    self.current_goal=None; self.state='SELECT_GOAL'; continue

                # 注：clear是【纵向】净空（前方多远有障碍），不是横向通道宽度；
                # 前方临时有障碍属正常，靠安全层减速+脱困绕行，确实到不了由"脱困总超时"放弃目标，
                # 不在此因前方近而拉黑远处前沿（v7曾因此0.4m误杀大量目标，覆盖效率低）。
                if abs(goal_yaw_err) > 0.5:
                    self._stop(); self.state='ROTATE'; continue
                if clear >= self.avoid_dist:
                    self.crowded_since = None
                    self._update_open_exit(yaw, float(np.clip(goal_yaw_err,-0.35,0.35)))  # v8.8 走过开阔通道即刷新突围航向
                    speed = self.max_linear if clear > 0.8 else self.max_linear*0.5
                else:
                    # creep_clear~avoid 之间是窄缝：允许极低速蠕行贴近通过；挤太久仍出不去再脱困
                    if self.crowded_since is None: self.crowded_since = rospy.Time.now()
                    if (rospy.Time.now()-self.crowded_since).to_sec() > self.crowded_time:
                        rospy.logwarn("[v8] 窄缝蠕行%.0fs仍未通过，进入脱困", self.crowded_time)
                        self._stop(); self._enter_recover(x,y); continue
                    speed = self.creep_speed
                self._cmd(speed, self.max_angular*0.6*goal_yaw_err)

            elif self.state == 'COMPLETE':
                self._stop()
                rospy.loginfo_throttle(5, "[v8] 探索完成并已请求保存，确认 maps/ 生成 home_map.pgm/.yaml 后可 Ctrl+C 结束。")
            self.rate.sleep()


if __name__ == '__main__':
    try:
        try:
            from scipy import ndimage
        except ImportError:
            rospy.logerr("[v8] 需要 scipy"); exit(1)
        FrontierExplorerV7().run()
    except rospy.ROSInterruptException:
        pass

