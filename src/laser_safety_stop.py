#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v10.7.0：独立 wall 健康监控和方向净空，不依赖最终 /cmd_vel 才检查前方。

/safety/health String JSON 每 0.05s 发布；/safety_status 发布 SCAN_STALE、INVALID、
EMERGENCY、BLOCKED、OK。默认无回波不算净空，连续新鲜有效帧才能恢复健康。
旋转使用扫描已覆盖范围的保守最小距离，不承诺未覆盖后方或完整车体扫掠空间。
默认禁用自动后退；显式启用仍须后方覆盖、净空、新鲜里程计和实际后退位移。
"""
import json
import math
import os
import sys
import threading
import time

import rospy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
# In a catkin devel relay, helper modules must resolve beside the actual node.
_source_dir = os.path.dirname(os.path.abspath(__file__))
if sys.path[:1] != [_source_dir]:
    sys.path.insert(0, _source_dir)
from motion_watchdog import wheel_odom_sample

CODE_VERSION = "laser_safety_stop_v10.8.27"


def finite(*values):
    try:
        return all(math.isfinite(float(v)) for v in values)
    except (TypeError, ValueError, OverflowError):
        return False


def param(name, default, lo, hi):
    value = rospy.get_param(name, default)
    if not finite(value):
        raise ValueError('%s 必须是有限数值' % name)
    return max(lo, min(hi, float(value)))


class WallTimer(object):
    def __init__(self, period, callback):
        self.period = period
        self.callback = callback
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        deadline = time.monotonic() + self.period
        while not self.stopped.wait(max(0.0, deadline - time.monotonic())):
            try:
                self.callback(None)
            except Exception as exc:
                rospy.logerr('[激光定时器] 回调异常: %s', exc)
            deadline = time.monotonic() + self.period

    def shutdown(self):
        self.stopped.set()


def forward_min_distance(ranges, angle_min, angle_increment, half_fov_rad,
                         range_min, range_max):
    """仅提取有效有限回波的最小值；None 不代表净空，节点另做整帧健康校验。"""
    if not finite(angle_min, angle_increment, half_fov_rad, range_min, range_max):
        return None
    best = None
    for i, value in enumerate(ranges):
        angle = angle_min + i * angle_increment
        if abs(angle) > half_fov_rad + 1e-9:
            continue
        if finite(value) and range_min <= float(value) <= range_max:
            r = float(value)
            best = r if best is None else min(best, r)
    return best


def motion_kind(vx, wz, vx_eps=0.0, spin_eps=0.0):
    """所有非零低速也须检查；保留 eps 参数接口，不作为安全豁免。"""
    if not finite(vx, wz):
        return 'invalid'
    if vx > 0.0:
        return 'forward'
    if vx < 0.0:
        return 'backward'
    if wz != 0.0:
        return 'spin'
    return 'idle'


def active_stop_dist(kind, motion_mode, forward_dist, narrow_dist):
    if kind == 'forward':
        return narrow_dist if motion_mode == 'narrow' else forward_dist
    return None


def scan_metrics(ranges, angle_min, angle_increment, half_fov_rad,
                 range_min, range_max, inf_is_clear=False, min_valid_beams=3,
                 min_valid_ratio=0.6, min_sector_valid_ratio=0.8,
                 max_missing_run=10, allow_zero_placeholders=False,
                 max_missing_angle=math.radians(2.0)):
    """Separate fixed-grid scan quality from availability.

    Strict mode retains density/gap rejection. X2L compatibility keeps those
    as diagnostics; still requires front geometry, actual returns, no corrupt
    values. Missing samples never become fabricated clear range readings.
    """
    result = {'valid': False, 'min': None, 'front_min': None, 'rear_min': None,
              'valid_beams': 0, 'corrupt_beams': 0, 'valid_ratio': 0.0,
              'front_valid_ratio': 0.0,
              'front_covered': False, 'rear_covered': False,
              'missing_run': 0, 'front_missing_run': 0}
    if (not finite(angle_min, angle_increment, half_fov_rad, range_min, range_max)
            or angle_increment == 0.0 or not 0.0 < range_min < range_max
            or not 0.0 < half_fov_rad <= math.pi / 2 or len(ranges) < min_valid_beams
            or abs(angle_increment) > half_fov_rad
            or abs(angle_increment) * (len(ranges) - 1) > 2 * math.pi + abs(angle_increment)):
        return result
    values = []
    corrupt = 0
    for value in ranges:
        try:
            r = float(value)
        except (TypeError, ValueError):
            corrupt += 1
            values.append(None)
            continue
        if not math.isfinite(r):
            if r == float('inf'):
                # 无回波是物理常态（超量程/玻璃/深色织物），不算传感器故障。
                values.append(float(range_max) if inf_is_clear else None)
            else:
                corrupt += 1          # -inf 属于坏数据
                values.append(None)
            continue
        if r < 0.0:
            corrupt += 1              # 负值=数据损坏
            values.append(None)
            continue
        if r == 0.0:
            if not allow_zero_placeholders:
                corrupt += 1
            # 老驱动"角度裁剪+固定分辨率"的网格占位（无数据），不计损坏。
            values.append(None)
            continue
        if r < range_min:
            corrupt += 1              # 0<r<量程下限=数据损坏
            values.append(None)
            continue
        if r > range_max:
            values.append(None)       # 超出量程：按"无回波"处理
            continue
        values.append(r)
    # Body-aligned forward strip in the configured forward-facing scan frame.
    # Use two returns so an isolated speck is not treated as a moving object.
    strip = []
    for i, distance in enumerate(values):
        if distance is None or distance > .39:
            continue
        angle = angle_min + i*angle_increment
        x = distance*math.cos(angle)
        if .05 <= x <= .34 and abs(distance*math.sin(angle)) <= .11:
            strip.append(x)
    strip.sort()
    result['near_forward_x'] = next((x for x, y in zip(strip, strip[1:]) if y-x <= .02), None)
    result['valid_beams'] = sum(v is not None for v in values)
    result['corrupt_beams'] = corrupt
    # 诊断保留驱动原始编码，不把 0/NaN 猜成净空。便于确认 INVALID 的真实原因。
    def count_values(predicate):
        count = 0
        for value in ranges:
            try:
                count += int(predicate(float(value)))
            except (ValueError, TypeError, OverflowError):
                pass
        return count
    result['zero_beams'] = count_values(lambda r: r == 0.0)
    result['nan_beams'] = count_values(math.isnan)
    result['positive_inf_beams'] = count_values(lambda r: r == float('inf'))
    result['below_range_beams'] = count_values(lambda r: math.isfinite(r) and 0 < r < range_min)
    result['valid_ratio'] = (float(result['valid_beams']) / len(values)) if values else 0.0
    valid_values = [v for v in values if v is not None]
    result['min'] = min(valid_values) if valid_values else None
    a0, a1 = sorted((angle_min, angle_min + (len(ranges) - 1) * angle_increment))
    tolerance = abs(angle_increment) / 2.0 + 1e-9

    def missing_run(seq):
        # seq 按角度顺序，None=无数据；返回最长连续缺失长度。
        run = best = 0
        for v in seq:
            if v is None:
                run += 1
                if run > best:
                    best = run
            else:
                run = 0
        return best

    def sector(center):
        covered = any(a0 <= center + k * 2 * math.pi - half_fov_rad + tolerance
                      and a1 >= center + k * 2 * math.pi + half_fov_rad - tolerance
                      for k in range(-3, 4))
        selected = [v for i, v in enumerate(values)
                    if abs(math.atan2(math.sin(angle_min + i * angle_increment - center),
                                      math.cos(angle_min + i * angle_increment - center)))
                    <= half_fov_rad + 1e-9]
        usable = [v for v in selected if v is not None]
        ratio = (float(len(usable)) / len(selected)) if selected else 0.0
        miss_run = missing_run(selected)
        # 网格占位时连续缺失仅1~2；真实故障/大片遮挡会出现长连续缺失。
        enough = (len(usable) >= min_valid_beams and ratio >= min_sector_valid_ratio
                  and miss_run <= max_missing_run
                  and miss_run * abs(angle_increment) <= max_missing_angle)
        return (covered and enough), (min(usable) if usable else None), ratio, miss_run

    (result['front_covered'], result['front_min'],
     result['front_valid_ratio'], result['front_missing_run']) = sector(0.0)
    # 全圈扫描的后扇区可跨越 -pi/pi 拼接，但局部前扫描绝不能声明后方覆盖。
    rear_covered, rear_min, _rear_ratio, _rear_run = sector(math.pi)
    full_circle = a1 - a0 >= 2 * math.pi - abs(angle_increment) - 1e-9
    # The rear sector straddles -pi/pi: validate BOTH pieces as one circular run.
    if full_circle:
        rear_values = [v for i, v in enumerate(values)
                       if abs(math.atan2(math.sin(angle_min + i * angle_increment - math.pi),
                                         math.cos(angle_min + i * angle_increment - math.pi)))
                       <= half_fov_rad + 1e-9]
        # endpoints are adjacent around pi, so a missing run can wrap the array.
        rear_run = missing_run(rear_values + rear_values)
        rear_ratio = sum(v is not None for v in rear_values) / float(max(1, len(rear_values)))
        rear_covered = (len([v for v in rear_values if v is not None]) >= min_valid_beams
                        and rear_ratio >= min_sector_valid_ratio
                        and rear_run <= max_missing_run
                        and rear_run * abs(angle_increment) <= max_missing_angle)
    result['rear_covered'] = rear_covered
    result['rear_min'] = rear_min
    result['missing_run'] = missing_run(values)
    # Metadata and actual returns decide frame availability. Density/gaps
    # describe quality in the fixed-grid X2L compatibility profile, not faults.
    front_geometry = any(a0 <= k*2*math.pi-half_fov_rad+tolerance
                         and a1 >= k*2*math.pi+half_fov_rad-tolerance
                         for k in range(-3,4))
    front_count = sum(v is not None for i,v in enumerate(values)
        if abs(math.atan2(math.sin(angle_min+i*angle_increment),
                          math.cos(angle_min+i*angle_increment))) <= half_fov_rad+1e-9)
    result['front_geometry_covered'] = front_geometry
    result['front_valid_beams'] = front_count
    result['quality_warning'] = (result['valid_ratio'] < min_valid_ratio
                                or not result['front_covered'])
    supported_front = (front_geometry and front_count >= min_valid_beams
                       if allow_zero_placeholders else result['front_covered'])
    result['valid'] = (result['corrupt_beams'] == 0
                       and result['valid_beams'] >= min_valid_beams
                       and (allow_zero_placeholders or result['valid_ratio'] >= min_valid_ratio)
                       and supported_front)
    # Coverage is diagnostic only. Rotation obtains new viewpoints; missing
    # side returns must not create a prerequisite for observing those sides.
    result['spin_covered'] = (result['valid']
        and result['missing_run'] <= max_missing_run
        and result['missing_run'] * abs(angle_increment) <= max_missing_angle)
    result['spin_degraded'] = False
    return result


class EscapeFSM(object):
    CLEAR, STOP, BACK, BLOCKED = 'CLEAR', 'STOP', 'BACK', 'BLOCKED'

    def __init__(self, hold_time=0.8, back_dist=0.25, back_speed=0.10, back_max=3,
                 reset_progress=0.5, blocked_time=8.0, back_timeout=4.0,
                 hysteresis=0.05, enable_back=False):
        values = (hold_time, back_dist, back_speed, back_max, reset_progress,
                  blocked_time, back_timeout, hysteresis)
        if not finite(*values) or any(v < 0 for v in values) or back_max < 1:
            raise ValueError('无效脱困参数')
        self.hold_time = float(hold_time)
        self.back_dist = float(back_dist)
        self.back_speed = min(float(back_speed), 0.15)
        self.back_max = int(back_max)
        self.reset_progress = float(reset_progress)
        self.blocked_time = float(blocked_time)  # 兼容参数，不再用于解除 BLOCKED。
        self.back_timeout = float(back_timeout)
        self.hysteresis = float(hysteresis)
        self.enable_back = bool(enable_back)
        self.reset_all()

    def reset_all(self, stopped=False):
        self.phase = self.STOP if stopped else self.CLEAR
        self.back_count = 0
        self.progress = self.t_phase = self.back_travel = 0.0
        self.trigger_dist = None

    def emergency_vx(self):
        if self.phase in (self.STOP, self.BLOCKED):
            return 0.0
        if self.phase == self.BACK:
            return -self.back_speed
        return None

    def step(self, dt, kind, stop_dist, min_dist, signed_travel, rear_clear=False):
        if (not finite(dt, signed_travel) or dt < 0 or kind == 'invalid'
                or (min_dist is not None and not finite(min_dist))
                or (stop_dist is not None and (not finite(stop_dist) or stop_dist < 0))):
            if self.phase != self.BLOCKED:
                self._to_stop(self.trigger_dist)
            return self.phase
        # 缺回波绝不解除 STOP/BLOCKED，也不能继续 BACK。
        if min_dist is None:
            if self.phase == self.BACK:
                self._to_stop(self.trigger_dist)
            return self.phase
        threshold = self.trigger_dist
        if self.phase != self.CLEAR and threshold is not None \
                and min_dist > threshold + self.hysteresis:
            self.reset_all()
            return self.phase
        if self.phase == self.CLEAR:
            if kind == 'forward' and signed_travel > 0:
                self.progress += signed_travel
                if self.progress >= self.reset_progress:
                    self.back_count = 0
                    self.progress = 0.0
            if kind == 'forward' and stop_dist is not None and min_dist <= stop_dist:
                self._to_stop(stop_dist)
        elif self.phase == self.STOP:
            self.t_phase += dt
            if self.t_phase >= self.hold_time and self.trigger_dist is not None:
                if self.enable_back and rear_clear and self.back_count < self.back_max:
                    self.phase = self.BACK
                    self.t_phase = self.back_travel = 0.0
                else:
                    self.phase = self.BLOCKED
        elif self.phase == self.BACK:
            if not rear_clear:
                self._to_stop(self.trigger_dist)
                return self.phase
            self.t_phase += dt
            # 只能累计里程计真实直退，时间或发出的指令不能冒充行驶距离。
            if kind == 'backward':
                self.back_travel += max(0.0, -signed_travel)
            if self.t_phase >= self.back_timeout:
                self.phase = self.BLOCKED
            elif self.back_travel >= self.back_dist:
                self.back_count += 1
                self.progress = 0.0
                if self.back_count >= self.back_max:
                    self.phase = self.BLOCKED
                else:
                    self._to_stop(self.trigger_dist)
        # BLOCKED 只能在上述净空条件或显式 reset 下解除，不靠微位移/超时/旋转。
        return self.phase

    def _to_stop(self, stop_dist=None):
        self.phase = self.STOP
        self.t_phase = self.back_travel = 0.0
        self.trigger_dist = stop_dist

    def _to_clear(self):
        self.reset_all()


class LaserSafetyStop(object):
    def __init__(self):
        self.normal_stop = param('~normal_stop_dist', 0.20, 0.01, 2.0)
        self.narrow_stop = param('~narrow_stop_dist', 0.12, 0.01, self.normal_stop)
        self.spin_stop_dist = param('~spin_stop_dist', 0.12, 0.01, 2.0)
        self.rear_stop_dist = param('~rear_stop_dist', 0.20, 0.01, 2.0)
        self.hysteresis = param('~hysteresis', 0.05, 0.0, 0.5)
        self.half_fov_rad = math.radians(param('~half_fov_deg', 30.0, 5.0, 90.0))
        self.scan_timeout = param('~scan_timeout', 0.30, 0.01, 1.0)
        self.stamp_max_age = param('~stamp_max_age', 0.30, 0.01, 1.0)
        self.stamp_future_tolerance = param('~stamp_future_tolerance', 0.05, 0.0, 0.1)
        self.recovery_frames = int(param('~recovery_frames', 3, 1, 100))
        self.min_valid_beams = int(param('~min_valid_beams', 3, 1, 10000))
        # v10.7.1：真实雷达每帧必有少量无回波（玻璃/深色织物/超量程/边缘）。
        # 要求"每条都有效"会让健康永远 INVALID，安全闸于是拒绝一切运动。
        # 改用比例门槛：整帧 >=60%，前扇区 >=80%，且前扇区仍有有效回波。
        self.min_valid_ratio = param('~min_valid_ratio', 0.6, 0.1, 1.0)
        self.min_sector_valid_ratio = param('~min_sector_valid_ratio', 0.8, 0.1, 1.0)
        # v10.7.2：网格占位/少量无回波时连续缺失很短，真实故障才长。
        self.max_missing_run = int(param('~max_missing_run', 10, 1, 1000))
        self.allow_zero_placeholders = bool(rospy.get_param('~allow_zero_placeholders', False))
        self.max_missing_angle = math.radians(param('~max_missing_angle_deg', 2.0, 0.1, 5.0))
        self.inf_is_clear = bool(rospy.get_param('~inf_is_clear', False))
        self.fsm = EscapeFSM(
            hold_time=param('~escape_hold_time', 0.8, 0.0, 10.0),
            back_dist=param('~escape_back_dist', 0.25, 0.01, 0.5),
            back_speed=param('~escape_back_speed', 0.10, 0.01, 0.15),
            back_max=int(param('~escape_back_max', 3, 1, 10)),
            reset_progress=param('~escape_reset_progress', 0.5, 0.01, 10.0),
            blocked_time=param('~blocked_time', 8.0, 0.0, 60.0),
            back_timeout=param('~escape_back_timeout', 4.0, 0.1, 10.0),
            hysteresis=self.hysteresis,
            enable_back=bool(rospy.get_param('~escape_back', False)))
        self._lock = threading.RLock()
        self.mode = 'normal'
        self.permit_epoch = -1
        self.stop_latched = True
        self.cur_vx = self.cur_wz = 0.0
        self.last_min = None
        self.last_kind = 'idle'
        self._last_status_label = None
        self._em_active = False
        self._last_arrival = self._last_stamp = None
        self._stamp_age = 0.0
        self._last_tick = time.monotonic()
        self._valid_frames = 0
        self._scan = None
        self._invalid_reason = '未收到扫描'
        self._travel = 0.0
        self._last_odom_xy = self._odom_stamp = None
        self._odom_capture_stamp = None
        self.odom_frame = str(rospy.get_param('~odom_frame', 'odom')).lstrip('/')
        self.base_frame = str(rospy.get_param('~base_frame', 'base_link')).lstrip('/')
        self.em_pub = rospy.Publisher(rospy.get_param('~emergency_topic', '/cmd_vel_emergency'),
                                      Twist, queue_size=1)
        self.status_pub = rospy.Publisher(rospy.get_param('~status_topic', '/safety_status'),
                                          String, queue_size=1, latch=True)
        self.health_pub = rospy.Publisher('/safety/health', String, queue_size=1)
        rospy.Subscriber('/scan', LaserScan, self._scan_cb, queue_size=1)
        rospy.Subscriber('/motion_mode_applied', String, self._mode_cb, queue_size=1)
        rospy.Subscriber('/motion_permit', String, self._permit_cb, queue_size=20)
        rospy.Subscriber(rospy.get_param('~cmd_vel_topic', '/cmd_vel'), Twist,
                         self._cmd_vel_cb, queue_size=1)
        rospy.Subscriber('/odom', Odometry, self._odom_cb, queue_size=1)
        self.timer = WallTimer(0.05, self._health_tick)
        rospy.on_shutdown(self._shutdown)
        self._health_tick(None)
        rospy.logwarn('[激光安全] %s 自动后退=%s，inf净空=%s；spin仅保证扫描已覆盖范围',
                      CODE_VERSION, self.fsm.enable_back, self.inf_is_clear)
        # 联调热修标记：旧版要求每条光束都有回波，真实雷达必然不满足 -> 恒 INVALID
        rospy.logwarn('[激光安全1080] zero占位兼容=%s；有效率整帧/前向>=%.0f%%/%.0f%%，'
                      '最大缺口=%.1f度；缺测从不当作净空', self.allow_zero_placeholders,
                      100.0*self.min_valid_ratio, 100.0*self.min_sector_valid_ratio,
                      math.degrees(self.max_missing_angle))

    def _permit_cb(self, msg):
        with self._lock:
            try:
                permit = json.loads(msg.data)
                epoch, cmd = permit['epoch'], permit['cmd']
                if type(epoch) is not int or epoch < 0 or cmd not in ('stop', 'resume'):
                    raise ValueError('无效许可')
            except (ValueError, TypeError, KeyError):
                self.stop_latched = True
                self.fsm.reset_all(stopped=True)
                self._travel = 0.0
                self._health_tick(None)
                return
            if epoch < self.permit_epoch:
                return
            if cmd == 'stop':
                self.permit_epoch = epoch
                self.stop_latched = True
                self.mode = 'normal'
                self.fsm.reset_all(stopped=True)
                self._travel = 0.0
                self._health_tick(None)
            elif epoch > self.permit_epoch:
                self.permit_epoch = epoch
                self.stop_latched = False
                self.fsm.reset_all()
                self._travel = 0.0
                self._last_odom_xy = self._odom_stamp = self._odom_capture_stamp = None

    def _cmd_vel_cb(self, msg):
        with self._lock:
            values = (msg.linear.x, msg.linear.y, msg.linear.z,
                      msg.angular.x, msg.angular.y, msg.angular.z)
            self.cur_vx, self.cur_wz = ((float(msg.linear.x), float(msg.angular.z))
                                        if finite(*values) else (0.0, 0.0))

    def _odom_cb(self, msg):
        with self._lock:
            try:
                stamp, (x, y, yaw, wall_stamp) = wheel_odom_sample(
                    msg, rospy.Time.now().to_sec(), time.monotonic(), min(.30, self.scan_timeout),
                    self.odom_frame, self.base_frame)
                vx = msg.twist.twist.linear.x
                if not math.isfinite(vx):
                    raise ValueError('invalid odometry velocity')
            except (AttributeError, ValueError, TypeError, OverflowError):
                self._last_odom_xy = self._odom_stamp = None
                self._travel = 0.0
                return
            if self._odom_capture_stamp is not None and stamp <= self._odom_capture_stamp:
                return
            if self._last_odom_xy is not None and self._odom_stamp is not None \
                    and 0 < stamp - self._odom_capture_stamp <= min(.30, self.scan_timeout):
                dx, dy = x-self._last_odom_xy[0], y-self._last_odom_xy[1]
                # 排除重定位跳变及纯旋转/横向位移；只接受速度方向一致的投影。
                d = dx * math.cos(yaw) + dy * math.sin(yaw)
                if math.hypot(dx, dy) <= .15*(stamp-self._odom_capture_stamp) + .01 and d*vx > 0:
                    self._travel += d
            self._last_odom_xy, self._odom_stamp, self._odom_capture_stamp = (x, y), wall_stamp, stamp

    def _mode_cb(self, msg):
        with self._lock:
            mode = (msg.data or '').strip().lower()
            self.mode = mode if not self.stop_latched and mode in ('normal', 'narrow') else 'normal'
            self._health_tick(None)

    def _publish_status_label(self, label):
        if label != self._last_status_label:
            self._last_status_label = label
            self.status_pub.publish(String(data=label))
            rospy.logwarn('[激光安全] %s phase=%s min=%s', label, self.fsm.phase, self.last_min)

    def _scan_cb(self, msg):
        with self._lock:
            now = time.monotonic()
            if self._last_arrival is None or now - self._last_arrival + self._stamp_age > self.scan_timeout:
                self._valid_frames = 0
            self._last_arrival = now
            self._stamp_age = 0.0
            self._scan = None
            try:
                stamp = msg.header.stamp.to_sec()
                collected_now = rospy.Time.now().to_sec()
                if (not finite(stamp, collected_now) or stamp <= 0
                        or not -self.stamp_future_tolerance <= collected_now-stamp <= self.stamp_max_age
                        or (self._last_stamp is not None and stamp <= self._last_stamp)):
                    raise ValueError('采集 stamp 过期/未来/重复/倒退 now=%.6f stamp=%.6f age=%.3f last=%s max_age=%.3f'
                                     % (collected_now, stamp, collected_now-stamp, self._last_stamp, self.stamp_max_age))
                if any(not finite(getattr(msg, key, 0.0)) or getattr(msg, key, 0.0) < 0
                       for key in ('time_increment', 'scan_time')):
                    raise ValueError('扫描时间元数据无效')
                if hasattr(msg, 'angle_max') and (not finite(msg.angle_max) or
                        abs(msg.angle_max - (msg.angle_min + (len(msg.ranges)-1)*msg.angle_increment))
                        > abs(msg.angle_increment) + 1e-6):
                    raise ValueError('扫描角度元数据不一致')
                metrics = scan_metrics(msg.ranges, msg.angle_min, msg.angle_increment,
                                       self.half_fov_rad, msg.range_min, msg.range_max,
                                       self.inf_is_clear, self.min_valid_beams,
                                       self.min_valid_ratio, self.min_sector_valid_ratio,
                                       self.max_missing_run, self.allow_zero_placeholders,
                                       self.max_missing_angle)
                self._scan = metrics
                if not metrics['valid']:
                    raise ValueError('无足够前向实测回波/数据损坏: 有效%.0f%%,前向%.0f%%,覆盖=%s,坏束=%d,连续缺失=%d,zero=%d,nan=%d,inf=%d'
                                     % (100.0 * metrics['valid_ratio'],
                                        100.0 * metrics['front_valid_ratio'],
                                        metrics['front_covered'], metrics['corrupt_beams'],
                                        metrics.get('missing_run', 0),
                                        metrics.get('zero_beams', 0), metrics.get('nan_beams', 0),
                                        metrics.get('positive_inf_beams', 0)))
                if metrics.get('quality_warning',False):
                    rospy.loginfo_throttle(15.0, '[激光质量1087] 稀疏回波：前向有效点=%d，缺口仅提示；实际近障仍停车',
                                           metrics.get('front_valid_beams',0))
                self._last_stamp = stamp
                self._stamp_age = max(0.0, collected_now-stamp)
                self._invalid_reason = ''
                self._valid_frames += 1
            except (ValueError, TypeError, AttributeError, OverflowError) as exc:
                self._valid_frames = 0
                self._invalid_reason = str(exc) or '无效扫描/采集 stamp'
                rospy.logwarn_throttle(3.0, '[激光故障1087] %s', self._invalid_reason)
            self._health_tick(None)

    def _health_tick(self, _evt):
        with self._lock:
            now = time.monotonic()
            dt = max(0.0, now - self._last_tick)
            self._last_tick = now
            # stamp 仅在接收时校验/折算延迟，之后只用 monotonic 推进采集 age。
            age = None if self._last_arrival is None else now - self._last_arrival + self._stamp_age
            stale = age is None or not 0.0 <= age <= self.scan_timeout
            if stale:
                self._valid_frames = 0
            healthy = (not stale and not self._invalid_reason and self._scan is not None
                       and self._scan['valid'] and self._valid_frames >= self.recovery_frames)
            metrics = self._scan or {}
            self.last_min = metrics.get('front_min')
            stop_dist = self.narrow_stop if self.mode == 'narrow' else self.normal_stop
            rear_clear = (healthy and metrics.get('rear_covered', False)
                          and metrics.get('rear_min') is not None
                          and metrics['rear_min'] > self.rear_stop_dist)
            spin_clear = (healthy and metrics.get('min') is not None
                          and metrics['min'] > self.spin_stop_dist)
            self.last_kind = motion_kind(self.cur_vx, self.cur_wz)
            odom_fresh = (self._odom_stamp is not None
                          and 0 <= now-self._odom_stamp <= min(.30, self.scan_timeout))
            if not self.stop_latched and healthy:
                # CLEAR still detects close obstacles after vx is cut. BACK uses
                # the actual direction, so measured reverse travel is counted.
                kind = ('forward' if self.fsm.phase == self.fsm.CLEAR and self.last_min <= stop_dist
                        else self.last_kind)
                self.fsm.step(dt, kind, stop_dist, self.last_min, self._travel,
                              rear_clear=rear_clear and odom_fresh)
            elif not healthy and self.fsm.phase == self.fsm.BACK:
                self.fsm._to_stop(self.fsm.trigger_dist)
            self._travel = 0.0
            threshold = stop_dist
            if self.fsm.phase != self.fsm.CLEAR:
                threshold += self.hysteresis
            front_clear = healthy and self.last_min is not None and self.last_min > threshold
            label = ('SCAN_STALE' if stale else 'INVALID' if not healthy else
                     'BLOCKED' if self.fsm.phase == self.fsm.BLOCKED else
                     'EMERGENCY' if not front_clear else 'OK')
            health = {'motion_level': ('STOP' if not front_clear else 'CAUTION' if self.last_min < .50 else 'CLEAR'),
                      'healthy': bool(healthy), 'front_clear': bool(front_clear),
                      'rear_clear': bool(rear_clear), 'spin_clear': bool(spin_clear),
                      'mode': self.mode, 'age': age, 'min': metrics.get('min'),
                      'near_forward_x': metrics.get('near_forward_x'), 'scan_stamp': self._last_stamp,
                      'front_min': self.last_min, 'rear_min': metrics.get('rear_min'),
                      'valid_beams': metrics.get('valid_beams', 0), 'phase': self.fsm.phase,
                      'corrupt_beams': metrics.get('corrupt_beams', 0),
                      'missing_run': metrics.get('missing_run', 0),
                      'front_missing_run': metrics.get('front_missing_run', 0),
                      'zero_beams': metrics.get('zero_beams', 0),
                      'nan_beams': metrics.get('nan_beams', 0),
                      'positive_inf_beams': metrics.get('positive_inf_beams', 0),
                      'below_range_beams': metrics.get('below_range_beams', 0),
                      'valid_ratio': metrics.get('valid_ratio', 0.0),
                      'front_valid_ratio': metrics.get('front_valid_ratio', 0.0),
                      'front_covered': bool(metrics.get('front_covered', False)),
                      'quality_warning': bool(metrics.get('quality_warning', False)),
                      'front_valid_beams': metrics.get('front_valid_beams',0),
                      'front_geometry_covered': bool(metrics.get('front_geometry_covered',False)),
                      'rear_covered': bool(metrics.get('rear_covered', False)),
                      'spin_covered': bool(metrics.get('spin_covered', False)),
                      'spin_degraded': bool(metrics.get('spin_degraded', False)),
                      'spin_reason': ('扫描未就绪' if not healthy else
                                      '已观测近障' if not spin_clear else ''),
                      'spin_policy': 'observed_obstacles_only',
                      'spin_scope': 'scan_covered_only', 'status': label,
                      'reason': self._invalid_reason, 'valid_frames': self._valid_frames,
                      'permit_stopped': self.stop_latched}
            self.health_pub.publish(String(data=json.dumps(health, allow_nan=False)))
            self._publish_status_label(label)
            # 健康方向阻挡由 gate 分轴处理，不能持续 emergency 零速造成反馈锁死。
            # 不混入 nav 转向；真正 BACK 才发 emergency 后退，且每 tick 重验 rear/odom。
            evx = self.fsm.emergency_vx()
            hard_stop = self.stop_latched or not healthy
            backing = self.fsm.phase == self.fsm.BACK and rear_clear and odom_fresh
            if hard_stop or backing:
                out = Twist()
                if backing and not hard_stop:
                    out.linear.x = evx
                self.em_pub.publish(out)
                self._em_active = True
            elif self._em_active:
                self.em_pub.publish(Twist())
                self._em_active = False

    def _shutdown(self):
        self.timer.shutdown()
        with self._lock:
            self.stop_latched = True
            self._valid_frames = 0
            self._invalid_reason = '节点关闭'
            self._health_tick(None)


if __name__ == '__main__':
    rospy.init_node('laser_safety_stop', anonymous=False)
    try:
        node = LaserSafetyStop()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
