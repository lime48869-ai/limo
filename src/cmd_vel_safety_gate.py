#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v10.7.0：唯一速度闸，许可锁存 > 健康检查 > 四通道仲裁 > 方向净空。

/motion_permit 为 String JSON {cmd: stop|resume, epoch: int}。
启动锁存；同 epoch stop 优先，resume 必须严格更新 epoch 并清空所有缓存。
/safety/health 必须持续健康。手动直退默认人在环，不要求后向覆盖；自动盲退禁止。
限幅和 pick_active 可离线调用；运行时 TTL 和输出定时均使用 wall monotonic。
"""
import json
import math
import os
import sys
import threading
import time

import rospy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import String
# In a catkin devel relay, helper modules must resolve beside the actual node.
_source_dir = os.path.dirname(os.path.abspath(__file__))
if sys.path[:1] != [_source_dir]:
    sys.path.insert(0, _source_dir)
from motion_watchdog import wheel_odom_sample

CODE_VERSION = "safety_gate_v10.8.27"
PRIORITY = ('emergency', 'manual', 'recovery', 'nav', 'explore')


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def finite(*values):
    try:
        return all(math.isfinite(float(v)) for v in values)
    except (TypeError, ValueError, OverflowError):
        return False


def bounded_param(name, default, lo, hi):
    value = rospy.get_param(name, default)
    if not finite(value):
        raise ValueError('%s 必须是有限数值' % name)
    return clamp(float(value), lo, hi)


class WallTimer(object):
    """独立于 /clock 的周期定时器；Event.wait 使用 wall 时钟。"""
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
                rospy.logerr('[安全定时器] 回调异常: %s', exc)
            deadline = time.monotonic() + self.period

    def shutdown(self):
        self.stopped.set()


def pick_active(sources, now_sec, ttl):
    """sources={name:(msg, monotonic_stamp)}；未来时间/负 TTL 一律拒绝。"""
    if not finite(now_sec, ttl) or ttl < 0:
        return None
    # 时钟倒退时拒绝整份快照，不降级使用更旧通道。
    if any(msg is not None and (not finite(stamp) or stamp > now_sec)
           for msg, stamp in sources.values()):
        return None
    for name in PRIORITY:
        msg, stamp = sources.get(name, (None, 0.0))
        if msg is not None and 0.0 <= now_sec - stamp <= ttl:
            return name
    return None


class CmdVelSafetyGate(object):
    def __init__(self):
        self.max_linear = bounded_param('~max_linear', 0.20, 0.0, 0.20)
        self.manual_back = bounded_param('~manual_back', 0.15, 0.0, 0.15)
        self.auto_back = bounded_param('~auto_back', 0.0, 0.0, 0.15)
        self.emergency_back = bounded_param('~emergency_back', 0.0, 0.0, 0.15)
        self.manual_angular = bounded_param('~manual_angular', 0.80, 0.0, 1.0)
        self.auto_angular = bounded_param('~auto_angular', 0.60, 0.0, 1.0)
        self.ttl = bounded_param('~ttl', 0.30, 0.0, 1.0)
        self.health_ttl = bounded_param('~health_ttl', 0.30, 0.0, 1.0)
        self.require_safety_health = bool(rospy.get_param('~require_safety_health', True))
        self.manual_require_rear = bool(rospy.get_param('~manual_require_rear', False))
        self._lock = threading.RLock()
        from retreat_trail import RetreatTrail
        self.retreat_trail = RetreatTrail()
        from swept_retreat import SweptRetreat
        self.swept_retreat = SweptRetreat()
        from motion_watchdog import CommandProgress, ForwardContactGuard, PassageMemory
        self.command_progress = CommandProgress()
        self.contact_guard = ForwardContactGuard()
        self.passage = PassageMemory()
        self._odom_stamp = None
        self.odom_frame = str(rospy.get_param('~odom_frame', 'odom')).lstrip('/')
        self.base_frame = str(rospy.get_param('~base_frame', 'base_link')).lstrip('/')
        self._automatic_reversing = False
        self.permit_epoch = -1
        self.stop_latched = True
        self._health_seen_ok = False
        self._forward_lock_needs_permit = False
        # Optional real bumper. When configured, require a periodic Bool heartbeat.
        self.bumper_topic = str(rospy.get_param('~bumper_topic', '')).strip()
        self.bumper_sample = None
        if self.bumper_topic:
            from std_msgs.msg import Bool
            rospy.Subscriber(self.bumper_topic, Bool, self._bumper_cb, queue_size=1)
        self.sources = {name: [None, 0.0] for name in PRIORITY}
        self.health = None
        self.health_stamp = None
        self.cnt_back_cut = self.cnt_fwd_cut = self.cnt_ang_cut = 0
        self.require_entry_policy = bool(rospy.get_param('~require_entry_policy', False))
        from entry_policy import EntryMonitor
        self.entry_monitor = EntryMonitor()
        if self.require_entry_policy:
            from nav_msgs.msg import OccupancyGrid
            from tf2_msgs.msg import TFMessage
            rospy.Subscriber('/map', OccupancyGrid, self.entry_monitor.map_cb, queue_size=1)
            rospy.Subscriber('/move_base/local_costmap/costmap', OccupancyGrid, self.entry_monitor.local_cb, queue_size=1)
            rospy.Subscriber('/tf', TFMessage,
                lambda msg: self.entry_monitor.tf_cb(msg, time.monotonic()), queue_size=1)
        self.retreat_pub = rospy.Publisher('/safety/retreat', String, queue_size=1)
        self._advice_sent = 0.
        self._blocked_source = None
        self._blocked_since = None
        self._map_escape_anchor = None
        self._map_escape_used = 0.
        self._map_escape_last = None
        self.pub = rospy.Publisher(rospy.get_param('~output_topic', '/cmd_vel'),
                                   Twist, queue_size=1)
        rospy.Subscriber('/odom', Odometry, self._trail_cb, queue_size=1)
        for name in PRIORITY:
            topic = rospy.get_param('~%s_topic' % name, '/cmd_vel_%s' % name)
            rospy.Subscriber(topic, Twist, self._cb,
                             callback_args={'source': name}, queue_size=1)
        rospy.Subscriber('/motion_permit', String, self._permit_cb, queue_size=20)
        rospy.Subscriber('/safety/health', String, self._health_cb, queue_size=1)
        self.timer = WallTimer(1.0 / 30.0, self._tick)
        rospy.on_shutdown(self._shutdown)
        self.pub.publish(Twist())
        rospy.logwarn('[安全闸] %s 启动锁存，健康必需=%s；手动后退<=%.2f（人在环，rear必需=%s）',
                      CODE_VERSION, self.require_safety_health,
                      self.manual_back, self.manual_require_rear)

    def _bumper_cb(self, msg):
        with self._lock:
            self.bumper_sample = (bool(msg.data), time.monotonic())

    def _trail_cb(self, msg):
        with self._lock:
            self._trail_cb_locked(msg)

    def _trail_cb_locked(self, msg):
        if getattr(self,'stop_latched',True):
            self.retreat_trail.clear()
            self.swept_retreat.clear()
            return
        try:
            now = time.monotonic()
            stamp, odom = wheel_odom_sample(msg, rospy.Time.now().to_sec(), now, .30,
                                            self.odom_frame, self.base_frame)
            if self._odom_stamp is not None and stamp <= self._odom_stamp:
                return
            self._odom_stamp = stamp
            previous = self.swept_retreat.last
            self.passage.track(odom, now)
            backing = (self._automatic_reversing and previous is not None and
                       (odom[0]-previous[0])*math.cos(previous[2]) +
                       (odom[1]-previous[1])*math.sin(previous[2]) < 0.)
            if backing and self.passage.complete_reverse(odom):
                rospy.loginfo('[窄区10825] 已沿入口朝向退回入口外，解除谨慎模式')
            self.retreat_trail.update(*odom)
            self.swept_retreat.narrow_mode(self.passage.entry is not None)
            self.swept_retreat.update(*odom)
        except (AttributeError, ValueError, TypeError, OverflowError) as exc:
            self.retreat_trail.clear()
            self.swept_retreat.clear()
            rospy.logwarn_throttle(2., '[安全闸] /odom 无效，清空退路，等待新采集帧: %s', exc)

    def _clear_sources(self, reset_epoch=False):
        self.sources = {name: [None, 0.0] for name in PRIORITY}
        self.command_progress.clear()
        if reset_epoch:
            self.passage.clear()
            self._odom_stamp = None
        self._automatic_reversing = False

    def _permit_cb(self, msg):
        with self._lock:
            try:
                permit = json.loads(msg.data)
                epoch, cmd = permit['epoch'], permit['cmd']
                if type(epoch) is not int or epoch < 0 or cmd not in ('stop', 'resume'):
                    raise ValueError('无效许可')
            except (ValueError, TypeError, KeyError):
                self.stop_latched = True
                self._clear_sources(reset_epoch=True)
                self.pub.publish(Twist())
                return
            if epoch < self.permit_epoch:
                return
            if cmd == 'stop':
                self.retreat_trail.clear()
                self.swept_retreat.clear()
                self.permit_epoch = epoch
                self.stop_latched = True
                self._forward_lock_needs_permit = False
                self._clear_sources(reset_epoch=True)
                self.pub.publish(Twist())
            elif epoch > self.permit_epoch:
                self.retreat_trail.clear()
                self.swept_retreat.clear()
                self.permit_epoch = epoch
                self._forward_lock_needs_permit = False
                self._clear_sources(reset_epoch=True)
                self.stop_latched = False

    def _health_cb(self, msg):
        with self._lock:
            now = time.monotonic()
            try:
                health = json.loads(msg.data, parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)))
                if not isinstance(health, dict):
                    raise ValueError('健康报文必须是对象')
                if any(type(health[k]) is not bool for k in
                       ('healthy', 'front_clear', 'rear_clear', 'spin_clear')):
                    raise ValueError('健康字段必须是 bool')
                if health['mode'] not in ('normal', 'narrow'):
                    raise ValueError('无效 mode')
                for key in ('min', 'front_min', 'rear_min', 'near_forward_x', 'valid_beams'):
                    if key in health and health[key] is not None and (
                            type(health[key]) not in (int, float) or not finite(health[key]) or health[key] < 0):
                        raise ValueError('无效诊断数值')
                # v10.14.0 (M7 / health_input5): Strict timestamp & age contract.
                # Require BOTH finite non-bool age AND finite non-bool scan_stamp;
                # reject any future scan_stamp (ros_age < 0.0) or missing time evidence.
                if 'age' not in health or type(health['age']) not in (int, float):
                    raise ValueError('缺少或非法采集龄期 age')
                age = float(health['age'])
                if not finite(age) or age < 0.0 or age > self.health_ttl:
                    raise ValueError('采集已过期或非法')
                stamp = health.get('scan_stamp')
                if stamp is None or type(stamp) not in (int, float) or not finite(stamp) or stamp <= 0.0:
                    raise ValueError('缺少或无效采集时间 scan_stamp')
                ros_age = rospy.Time.now().to_sec() - float(stamp)
                if not finite(ros_age) or ros_age < 0.0 or ros_age > self.health_ttl:
                    raise ValueError('采集时间超前或已过期')
                age = max(age, ros_age)
                self.health = health
                self.health_stamp = now - age
            except (ValueError, TypeError, KeyError, OverflowError):
                self.health = None
                self.health_stamp = None
            if self._health_ok(now):
                self._health_seen_ok = True
            else:
                self._clear_sources()
                # v10.14.0 (M7 / R3-M1): Latch stop on health loss after active operation
                # when strict entry/automatic safety policy is enabled -> requires fresh permit!
                if getattr(self, 'require_entry_policy', False) and self._health_seen_ok and not self.stop_latched:
                    self.stop_latched = True
                self.pub.publish(Twist())

    def _health_ok(self, now):
        if not self.require_safety_health:
            return True
        return (self.health is not None and self.health['healthy'] is True
                and self.health_stamp is not None
                and 0.0 <= now - self.health_stamp <= self.health_ttl)

    def _limits(self, source):
        if source == 'manual':
            return -self.manual_back, self.max_linear, self.manual_angular
        if source == 'emergency':
            return -self.emergency_back, 0.0, self.auto_angular
        return -self.auto_back, self.max_linear, self.auto_angular

    def clamp_twist(self, source, vx, wz):
        """纯限幅不要求健康；无效输入必须整条指令零速。"""
        if source not in PRIORITY or not finite(vx, wz):
            return 0.0, 0.0, {'invalid'}
        vx, wz = float(vx), float(wz)
        vxlo, vxhi, wlim = self._limits(source)
        flags = set()
        if vx < vxlo:
            flags.add('back')
        if vx > vxhi:
            flags.add('overspeed')
        if abs(wz) > wlim:
            flags.add('angular')
        return clamp(vx, vxlo, vxhi), clamp(wz, -wlim, wlim), flags

    @staticmethod
    def _valid_twist(msg):
        # 用 getattr 兜底：真实 Twist 一定有全部字段，但部分自研/桩消息可能缺字段，
        # 缺字段按 0 处理，绝不能因为读属性抛异常而让安全闸整条 tick 挂掉。
        def _v(section, name):
            try:
                return getattr(getattr(msg, section), name)
            except AttributeError:
                return 0.0
        return finite(_v('linear', 'x'), _v('linear', 'y'), _v('linear', 'z'),
                      _v('angular', 'x'), _v('angular', 'y'), _v('angular', 'z'))

    def _cb(self, msg, cb_args):
        source = cb_args.get('source', 'nav')
        with self._lock:
            if source not in PRIORITY or self.stop_latched:
                return
            if not self._health_ok(time.monotonic()):
                self._clear_sources()
                self.pub.publish(Twist())
                return
            # 无效高优先级输入存为零速，不能让低优先级运动钻过校验。
            chosen = Twist()
            if self._valid_twist(msg):
                chosen.linear.x = float(msg.linear.x)
                chosen.angular.z = float(msg.angular.z)
            self.sources[source] = [chosen, time.monotonic()]

    def _map_escape_permits(self, source, vx, wz, commit=False):
        """Recovery-only 10cm allowance from a fresh known-free mapped sweep."""
        if source != 'recovery' or not getattr(self, 'require_entry_policy', False):return False
        now = time.monotonic()
        if self.health is None or not self.health.get('healthy', False) or not self._health_ok(now) or self.health.get('rear_min') is not None and self.health['rear_min'] <= .20:
            return False
        if self.health.get('min') is not None and self.health['min'] < .07:return False
        if commit and (self._map_escape_last is None or now-self._map_escape_last > .8):
            self._map_escape_anchor = None
            self._map_escape_used = 0.
        if commit:self._map_escape_last = now
        # Integrate the measured path, not SLAM displacement across corrections.
        odom = self.swept_retreat.last
        if odom is None or not 0 <= now-odom[3] <= .3:return False
        if commit and self._map_escape_anchor is not None:
            d = math.hypot(odom[0]-self._map_escape_anchor[0], odom[1]-self._map_escape_anchor[1])
            if d > .10:return False
            self._map_escape_used += d
        if commit:self._map_escape_anchor = odom[:2]
        if self._map_escape_used >= .10:return False
        snapshot = self.entry_monitor.escape_snapshot(now, rospy.Time.now().to_sec())
        if snapshot is None:return False
        from local_escape import trajectory_clear
        return trajectory_clear(snapshot[0], snapshot[1], vx, wz,
                                min(.6, max(.05, (.10-self._map_escape_used)/.04)))

    def _make_out(self, source, chosen):
        if not self._valid_twist(chosen):
            return Twist(), {'invalid'}
        vx, wz, flags = self.clamp_twist(source, chosen.linear.x, chosen.angular.z)
        automatic = source in ('nav', 'explore', 'recovery')
        narrow = automatic and self.passage.entry is not None
        if narrow:
            # Clamp BEFORE reverse swept-path checks: changing curvature after
            # permission would validate a different path from the one emitted.
            vx, wz = min(vx, .04), clamp(wz, -.12, .12)
        self.cnt_back_cut += int('back' in flags)
        self.cnt_fwd_cut += int('overspeed' in flags)
        self.cnt_ang_cut += int('angular' in flags)
        # Historical free space can be occupied now. A fresh positive obstacle
        # in the local costmap vetoes every automatic reverse permission path.
        if automatic and vx < 0. and getattr(self, 'require_entry_policy', False):
            snapshot = self.entry_monitor.local_snapshot(time.monotonic(), rospy.Time.now().to_sec())
            if snapshot is not None:
                from local_escape import trajectory_hits_occupied
                if trajectory_hits_occupied(snapshot[0], snapshot[1], vx, wz):
                    rospy.logwarn_throttle(2., '[退让10825] 新鲜局部代价地图发现后退扫掠区障碍，输出零速')
                    return Twist(), flags | {'rear_local_obstacle'}
        map_reverse = (vx < 0. and self._map_escape_permits(source, vx, wz, commit=True))
        if self.require_safety_health:
            if not self._health_ok(time.monotonic()):
                return Twist(), flags | {'health'}
            if vx > 0.0 and not self.health['front_clear']:
                vx = 0.0
                flags.add('front')
            reverse_swept = (source in ('recovery', 'nav', 'explore') and vx < 0.
                and (map_reverse or self.swept_retreat.permits(time.monotonic(), vx, wz)))
            # A reverse arc is not an in-place spin: its entire predicted body
            # must stay in measured traversed space, with a separate credit.
            if wz != 0.0 and not self.health['spin_clear'] and not reverse_swept:
                wz = 0.0
                flags.add('spin')
        # 自动后退即使显式打开限额，也必须有新鲜后方净空；不能用离线模式盲退。
        if vx < 0.0 and (source != 'manual' or self.manual_require_rear):
            if (self.health is None or self.health_stamp is None
                    or not 0.0 <= time.monotonic() - self.health_stamp <= self.health_ttl
                    or not self.health['healthy']
                    or (self.health.get('rear_min') is not None and self.health['rear_min'] <= .20)
                    or not (self.health['rear_clear']
                        or (source in ('recovery','nav','explore') and (
                            (abs(wz)<1e-6 and self.retreat_trail.permits(time.monotonic()))
                            or map_reverse or self.swept_retreat.permits(time.monotonic(), vx, wz))))):
                vx = 0.0
                flags.add('rear')
                age = (None if self.swept_retreat.updated is None else
                       round(time.monotonic()-self.swept_retreat.updated, 2))
                rospy.logwarn_throttle(2., '[退路10814] 拒绝后退：直线余额=%.3f 扫掠余额=%.3f '
                    '最后前进年龄=%s w=%.3f；需近期已走车体区域覆盖候选后退轨迹',
                    self.retreat_trail.budget, self.swept_retreat.budget, str(age), wz)
        if narrow and vx == 0. and wz != 0. and (source == 'recovery' or chosen.linear.x != 0.):
            wz = 0.
            flags.add('narrow_turn')
        # If reverse permission expires between checks, do not leave behind
        # an angular command whose only permission was the reverse arc.
        if vx == 0. and wz != 0. and self.require_safety_health and not self.health['spin_clear']:
            wz = 0.
            flags.add('spin')
        if source in ('nav','explore','recovery') and vx > 0. and self.health is not None:
            distance = self.health.get('front_min')
            if distance is not None and distance < .50:
                vx = min(vx, .08)
                flags.add('caution')
        if getattr(self, 'require_entry_policy', False) and source in ('recovery', 'nav', 'explore') and (vx > 0. or wz != 0.):
            now = time.monotonic()
            decision, width = self.entry_monitor.evaluate(now, rospy.Time.now().to_sec())
            odom = self.swept_retreat.last
            fresh_odom = odom is not None and 0. <= now-odom[3] <= .3
            if vx > 0.:
                had_entry = self.passage.entry is not None
                memory_state = ('unknown' if decision == 'normal' and not math.isfinite(width)
                                else decision)
                self.passage.observe(memory_state, odom, now)
                if not had_entry and self.passage.entry is not None:
                    rospy.loginfo('[窄区10825] 记录入口 odom=(%.3f,%.3f,%.3f) width=%s',
                                  *self.passage.entry, str(width))
                if decision in ('blocked', 'unavailable') or (decision == 'cautious' and not fresh_odom):
                    vx = 0.
                    wz = 0.
                    flags.add('entry')
                    rospy.logwarn_throttle(2., '[入口10825] 禁止前进 state=%s width=%s；窄区需要新鲜里程计',
                                           decision, str(width))
                elif decision == 'cautious':
                    vx = min(vx, .04)
                    wz = clamp(wz, -.12, .12)
                    flags.add('entry_caution')
            else:
                # v10.14.0 (M5 / R3-M2): First pure turn (or reverse+turn) in a known narrow/blocked
                # doorway MUST obey the exact same <40 cm double-zero and 40-50 cm |wz|<=0.12 limit!
                if decision == 'blocked' or (decision == 'cautious' and not fresh_odom):
                    vx = 0.
                    wz = 0.
                    flags.add('entry')
                    rospy.logwarn_throttle(2., '[入口10825] 窄区/禁入区禁止纯转向 state=%s width=%s',
                                           decision, str(width))
                elif decision == 'cautious':
                    wz = clamp(wz, -.12, .12)
                    flags.add('entry_caution')
        if source == 'recovery' and vx == 0. and wz != 0. and getattr(self, 'require_entry_policy', False):
            snapshot = self.entry_monitor.escape_snapshot(time.monotonic(), rospy.Time.now().to_sec())
            if snapshot is not None:
                from local_escape import trajectory_clear
                if not trajectory_clear(snapshot[0], snapshot[1], 0., wz):
                    wz = 0.
                    flags.add('mapped_body')
        if source == 'recovery' and (chosen.linear.x or chosen.angular.z):
            rospy.loginfo_throttle(1., '[退让10816] 请求=(%.3f,%.3f) 输出=(%.3f,%.3f) 地图退让=%s 拦截=%s',
                chosen.linear.x, chosen.angular.z, vx, wz, map_reverse, ','.join(sorted(flags)))
        out = Twist()
        out.linear.x, out.angular.z = vx, wz
        return out, flags

    def _tick(self, _evt):
        try:
            self._tick_checked(_evt)
        except Exception as exc:
            # A missing module or geometry error must publish stop THIS tick.
            with self._lock:
                self._clear_sources()
                self.pub.publish(Twist())
            rospy.logerr('[安全闸10817] 计算失败，已零速: %s', str(exc))

    def _tick_checked(self, _evt):
        with self._lock:
            now = time.monotonic()
            out = Twist()
            source, flags = None, set()
            if self.stop_latched or not self._health_ok(now):
                if (not self._health_ok(now) and getattr(self, 'require_entry_policy', False)
                        and self._health_seen_ok and not self.stop_latched):
                    self.stop_latched = True
                self._clear_sources()
            else:
                source = pick_active(self.sources, now, self.ttl)
                if source is not None:
                    out, flags = self._make_out(source, self.sources[source][0])
            requested = self.sources[source][0] if source is not None else None
            odom = self.swept_retreat.last
            if (source in ('nav', 'explore', 'recovery', 'emergency')
                    and (out.linear.x or out.angular.z) and
                    (odom is None or not 0 <= now-odom[3] <= .3)):
                out = Twist()
                flags.add('odom_unavailable')
                # v10.14.0 (M7 / R3-M1): Wipe cached pre-outage commands unconditionally so
                # returning odom alone can never auto-resume stale commands; latch stop under
                # strict entry policy so a strictly newer permit is required to resume!
                self._clear_sources()
                if getattr(self, 'require_entry_policy', False):
                    self.stop_latched = True
                rospy.logwarn_throttle(2., '[安全闸] source=%s /odom 缺失或采集已过期，清空缓存并输出零速', source)
            stalled = self.command_progress.check(source,
                (requested.linear.x, requested.angular.z) if requested is not None else (0., 0.),
                (out.linear.x, out.angular.z), self.swept_retreat.last, now)
            if stalled:
                out = Twist()
                flags.add('odom_stall')
                rospy.logwarn_throttle(2., '[卡滞10825] source=%s 请求=(%.3f,%.3f) '
                    'mode=%s 无进展时长=%.2f anchor=%s odom=%s；零速并通知恢复',
                    source, requested.linear.x, requested.angular.z, self.command_progress.mode,
                    now-self.command_progress.since, str(self.command_progress.anchor),
                    str(self.swept_retreat.last))
            automatic = source in ('nav', 'explore', 'recovery')
            already_locked = self.contact_guard.block_pose is not None
            # v10.14.0 (M7 / live ROS verification): Do NOT feed gate-blocked forward commands
            # into contact_guard.check while _forward_lock_needs_permit is active, or holding
            # forward on the same permit epoch would falsely re-latch forward_response_low!
            permit_blocked_fwd = bool(automatic and out.linear.x > 0. and self._forward_lock_needs_permit)
            contact = self.contact_guard.check(
                (out.linear.x if (automatic and not permit_blocked_fwd) else 0.), odom,
                (self.health or {}).get('near_forward_x'), now, (self.health or {}).get('scan_stamp'),
                odom_stamp=self._odom_stamp)
            if not already_locked and contact == 'forward_response_low':
                expected, measured = self.contact_guard.trigger_response
                if getattr(self, 'require_entry_policy', False):
                    self._forward_lock_needs_permit = True
                self.sources['nav'] = [None, 0.0]
                self.sources['explore'] = [None, 0.0]
                rospy.logwarn('[防推物10827] source=%s 前进锁触发 指令累计=%.3fm 里程计前向进展=%.3fm',
                              source, expected, measured)
            # v10.14.0 (M7 / R3-M1): Turning away clears contact_guard.block_pose for bounded
            # escape, but automatic forward motion still requires a strictly newer resume permit!
            if permit_blocked_fwd and not contact:
                contact = 'permit_required_after_forward_lock'
            if automatic and out.linear.x > 0 and self.bumper_topic:
                bumper = self.bumper_sample
                if bumper is None or now-bumper[1] > .5:
                    contact = 'bumper_unavailable'
                elif bumper[0]:
                    contact = 'bumper_pressed'
                    if odom is not None:
                        self.contact_guard.latch(contact, odom)
            if contact:
                out = Twist()
                flags.add(contact)
                rospy.logwarn_throttle(1., '[防推物10826] %s；停止自动前进，等待退离或改变朝向', contact)
            blocked = (source in ('nav', 'explore') and requested is not None
                       and (requested.linear.x or requested.angular.z)
                       and not (out.linear.x or out.angular.z) and bool(flags))
            if not blocked:
                self._blocked_source = self._blocked_since = None
            elif self._blocked_source != source:
                self._blocked_source, self._blocked_since = source, now
            self._automatic_reversing = source in ('nav', 'explore', 'recovery') and out.linear.x < 0.
            self.pub.publish(out)
            if now-self._advice_sent >= .1:
                advice = (self.swept_retreat.advice(now) if not self.stop_latched
                          and self._health_ok(now) else {'allowed': False, 'wz': 0.})
                active = pick_active(self.sources, now, self.ttl)
                if active == 'recovery' and not self.stop_latched and self._health_ok(now):
                    if not advice['allowed']:
                        for w in (0., -.12, .12):
                            if self._map_escape_permits('recovery', -.04, w):
                                advice = {'allowed': True, 'wz': w, 'basis': 'fresh_map'}
                                break
                    snapshot = (self.entry_monitor.escape_snapshot(now, rospy.Time.now().to_sec())
                                if self.passage.entry is None else None)
                    if snapshot is not None:
                        from local_escape import turn_choice
                        preferred = -1 if self.sources['recovery'][0].angular.z < 0. else 1
                        advice['turn_wz'] = turn_choice(*snapshot, preferred=preferred)
                # A physical forward lock survives zero commands between camera frames.
                advice['forward_lock'] = (
                    self.contact_guard.reason if self.contact_guard.block_pose is not None
                    else ('permit_required_after_forward_lock' if self._forward_lock_needs_permit else ''))
                if self.bumper_topic:
                    bumper = self.bumper_sample
                    if bumper is None or now-bumper[1] > .5:
                        advice['forward_lock'] = 'bumper_unavailable'
                    elif bumper[0]:
                        advice['forward_lock'] = 'bumper_pressed'
                advice['blocked_source'] = self._blocked_source
                advice['blocked_for'] = 0. if self._blocked_since is None else now-self._blocked_since
                advice['blocked_reason'] = ','.join(sorted(flags))
                advice.update(self.passage.advice(now, self.swept_retreat.last))
                self.retreat_pub.publish(String(data=json.dumps(advice)))
                self._advice_sent = now

    def _shutdown(self):
        self.timer.shutdown()
        with self._lock:
            self.stop_latched = True
            self._clear_sources()
            self.pub.publish(Twist())


if __name__ == '__main__':
    rospy.init_node('cmd_vel_safety_gate', anonymous=False)
    try:
        node = CmdVelSafetyGate()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
