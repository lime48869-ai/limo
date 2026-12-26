#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
visual_servo_docking.py  v10.7.0 —— 带采集时间和 ID 检查的视觉伺服节点
=================================================================================
本节点是【已冻结纯逻辑核心 visual_servo_core.VisualServoCore】的 ROS 胶水层，
自身不含任何控制律：单目(/yolo_detections)给方位 bearing、激光(/scan)给距离，
全部决策交给核心，本节点只负责"取数 -> 喂核心 -> 发速度/状态"。

设计要点（严格对应 SPEC §4）：
  · 纯局部闭环，不依赖 amcl/TF/全局定位；速度只发 /cmd_vel_nav（经安全闸）。
  · 节点级两态：IDLE / ACTIVE。
      - IDLE：一律不向 /cmd_vel_nav 发任何速度（避免与 move_base 抢通道）；
      - ACTIVE：30Hz 定时把最近一帧检测+激光喂给核心并发布决策；
      - 进入终态(DOCKED/ABORT)或收到 cancel：先发一帧零速，再回到 IDLE。
  · 话题：
      订阅 /yolo_detections(std_msgs/String JSON)、/scan(sensor_msgs/LaserScan)；
      订阅 latched /visual_servo/command(std_msgs/String JSON)：
          {"cmd":"start","target_classes":[...],"stop_distance":0.3} / {"cmd":"cancel"}；
      发布 /cmd_vel_nav(geometry_msgs/Twist)；
      发布 latched /visual_servo/status(std_msgs/String JSON)。
  · 所有参数走 ~param，与 ServoConfig 字段一一对应（见 __init__）。

离线可测：桩掉 rospy/各消息包后，直接 importlib 加载本文件即可驱动（见
tests/test_visual_servo_node.py），无需 roscore。
"""
import os
import sys
import json
import math
import time
import threading

# ----------------------------------------------------------------------------
# 部署可导入性引导（SPEC §2）：在候选目录里找含 visual_servo_core.py 的目录并插进
# sys.path。兼容两种部署位置：
#   dev 源码树  src/visual_servo_docking.py（核心就在同级 src/）；
#   catkin 安装后 devel/lib/limo_home_guard/ 下（核心也被 catkin_install_python 装到同级）。
# ----------------------------------------------------------------------------
def _bootstrap_core_path():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        here,
        os.path.join(here, "..", "src"),
        os.path.expanduser("~/agilex_ws/src/limo_home_guard/src"),
    ]
    for d in candidates:
        try:
            d_abs = os.path.abspath(d)
        except Exception:
            continue
        if os.path.exists(os.path.join(d_abs, "visual_servo_core.py")):
            if d_abs not in sys.path:
                sys.path.insert(0, d_abs)
            return


_bootstrap_core_path()

from visual_servo_core import (  # noqa: E402
    VisualServoCore,
    ServoConfig,
    laser_distance_at_bearing,
    target_bearing_from_detections,
    bbox_fill_ratio,
)

import rospy  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from geometry_msgs.msg import Twist  # noqa: E402
from sensor_msgs.msg import LaserScan  # noqa: E402

NODE_RATE_HZ = 30.0
FRONT_BEARING = 0.0   # 无目标时取正前方激光的方位，用于"前方过近安全停止"判断


class VisualServoDockingNode(object):
    """把 VisualServoCore 接到 ROS 话题上的薄包装。"""

    def __init__(self):
        # ---- 目标类 / 行为参数（~param，与 ServoConfig 字段一一对应）----
        self.target_classes = [str(c) for c in (
            rospy.get_param('~target_classes', []) or [])]

        # 先按节点参数构造一份核心（ACTIVE 前即可供解析 hfov）
        self.cfg = ServoConfig(**self._read_cfg_kwargs())
        self.core = VisualServoCore(self.cfg)

        # ---- 节点级状态 ----
        self.active = False

        # ---- 最新传感器缓存 ----
        self._latest_dets = []          # [{label,confidence,bbox}]
        self._latest_frame_width = 640.0
        self._latest_scan = None        # sensor_msgs/LaserScan
        self._lock = threading.RLock()
        self.observation_timeout = float(self._p('observation_timeout', 1.2))
        self.scan_timeout = float(self._p('scan_timeout', 0.6))
        self._observation_id = None
        self._observation_received = None
        self._observation_age = 0.0
        self._observation_stamp = None
        self._observation_valid = False
        self._observation_numeric_invalid = False
        self._scan_numeric_invalid = False
        self._frame_highwater = {}
        self._legacy_frame_serial = 0
        self._scan_id = None
        self._scan_received = None
        self._scan_age = 0.0
        self._scan_stamp = None
        self._scan_valid = False
        self._scan_highwater = None
        self._legacy_scan_serial = 0

        # ---- 发布 ----
        self.cmd_pub = rospy.Publisher('/cmd_vel_nav', Twist, queue_size=10)
        # 状态 latched：晚接入的控制端能立刻看到最近一次对接状态/结果
        self.status_pub = rospy.Publisher(
            '/visual_servo/status', String, queue_size=1, latch=True)

        # ---- 订阅 ----
        rospy.Subscriber('/yolo_detections', String, self._yolo_cb, queue_size=10)
        rospy.Subscriber('/scan', LaserScan, self._scan_cb, queue_size=10)
        # 命令话题由控制端 latched 发布；订阅侧无需特殊标记，rospy 会补发最后一帧
        rospy.Subscriber('/visual_servo/command', String, self._command_cb,
                         queue_size=1)

        rospy.Timer(rospy.Duration(1.0 / NODE_RATE_HZ), self._on_timer)

        self._publish_idle_status("init")
        rospy.logwarn("[视觉伺服] 节点就绪，等待 /visual_servo/command start | "
                      "默认目标类=%s（可由命令覆盖）", self.target_classes)

    # ------------------------------------------------------------------
    # 参数读取
    # ------------------------------------------------------------------
    @staticmethod
    def _p(name, default):
        return rospy.get_param('~' + name, default)

    def _read_cfg_kwargs(self):
        """把所有 ~param 读成 ServoConfig 的关键字参数。"""
        return dict(
            stop_distance=float(self._p('stop_distance', 0.30)),
            arrive_min=float(self._p('arrive_min', 0.24)),
            arrive_max=float(self._p('arrive_max', 0.42)),
            confirm_frames=int(self._p('confirm_frames', 3)),
            confirm_min_seconds=float(self._p('confirm_min_seconds', 0.4)),
            confirm_max_gap=float(self._p('confirm_max_gap', 1.2)),
            settle_tol=float(self._p('settle_tol', 0.05)),
            fine_vx=float(self._p('fine_vx', 0.04)),
            hfov_deg=float(self._p('hfov', 70.0)),
            bearing_center_tol_deg=float(self._p('bearing_center_tol_deg', 6.0)),
            align_forward_tol_deg=float(self._p('align_forward_tol_deg', 12.0)),
            kp_angular=float(self._p('kp_angular', 2.2)),
            max_wz=float(self._p('max_wz', 0.60)),
            approach_vx=float(self._p('approach_vx', 0.12)),
            near_vx=float(self._p('near_vx', 0.07)),
            near_distance=float(self._p('near_distance', 0.60)),
            min_approach_forward=float(self._p('min_approach_forward', 0.04)),
            laser_halfwin_deg=float(self._p('laser_halfwin', 8.0)),
            laser_min_valid=float(self._p('laser_min_valid', 0.05)),
            laser_max_valid=float(self._p('laser_max_valid', 6.0)),
            loss_frames=int(self._p('loss_frames', 10)),
            loss_frames_patience=int(self._p('loss_frames_patience', 40)),
            loss_seconds=float(self._p('loss_seconds', 4.0)),
            near_memory_wait_seconds=float(self._p('near_memory_wait_seconds', 1.2)),
            near_fill_ratio=float(self._p('near_fill_ratio', 0.8)),
            near_creep_max=float(self._p('near_creep_max', 0.75)),
            stale_max_seconds=float(self._p('stale_max_seconds', 2.0)),
            stale_wz_scale=float(self._p('stale_wz_scale', 0.25)),
            search_wz=float(self._p('search_wz', 0.35)),
            search_half_sweep_deg=float(self._p('search_half_sweep_deg', 60.0)),
            creep_vx=float(self._p('creep_vx', 0.05)),
            max_seconds=float(self._p('max_seconds', 90.0)),
            hard_stop_dist=float(self._p('hard_stop_dist', 0.18)),
        )

    # ------------------------------------------------------------------
    # 时间
    # ------------------------------------------------------------------
    def _now_sec(self):
        return time.monotonic()

    def _ros_now_sec(self):
        try:
            now = float(rospy.Time.now().to_sec())
            return now if math.isfinite(now) else None
        except (AttributeError, TypeError, ValueError):
            return None

    def _capture_age(self, stamp, age=0.0):
        age = float(age)
        if not math.isfinite(age) or age < 0:
            raise ValueError('采集 age 非法')
        if stamp is not None:
            stamp = float(stamp)
            if not math.isfinite(stamp) or stamp < 0:
                raise ValueError('采集时间非法')
            ros_now = self._ros_now_sec()
            if ros_now is not None:
                delta = ros_now - stamp
                if delta < -0.1:
                    raise ValueError('采集时间在未来')
                age = max(age, delta)
        return age

    def _sensor_fresh(self, valid, received, age, stamp, timeout, now):
        if not valid or received is None:
            return False
        try:
            elapsed = now - received
            effective_age = self._capture_age(stamp, age + max(0.0, elapsed))
            return (math.isfinite(timeout) and timeout > 0 and elapsed >= 0 and
                    effective_age <= timeout)
        except (TypeError, ValueError, OverflowError):
            return False

    # ------------------------------------------------------------------
    # 传感器回调：新 schema 去重；旧 schema 每次接收只生成一个本地 ID。
    # ------------------------------------------------------------------
    def _yolo_cb(self, msg):
        with self._lock:
            self._accept_yolo(msg)

    def _accept_yolo(self, msg):
        try:
            data = json.loads(msg.data)
            if not isinstance(data, dict):
                raise ValueError('检测消息必须为对象')
            frame_id = data.get('frame_id')
            if frame_id is not None:
                generation = data.get('model_generation', 0)
                session = data.get('publisher_session', '')
                if (type(frame_id) is not int or frame_id < 0 or
                        type(generation) is not int or generation < 0 or
                        not isinstance(session, str)):
                    raise ValueError('检测身份字段非法')
                stream = (session, generation)
                previous = self._frame_highwater.get(stream)
                if previous is not None and frame_id <= previous:
                    return
                # 过期 ID 也消耗，避免重发同帧并改写 age 复活。
                self._frame_highwater[stream] = frame_id
                observation_id = ('capture', session, generation, frame_id)
            else:
                self._legacy_frame_serial += 1
                observation_id = ('legacy', self._legacy_frame_serial)
            stamp = data.get('capture_stamp')
            stamp = float(stamp) if stamp is not None else None
            raw_age = float(data.get('capture_age_sec', 0.0))
            width = float(data.get('frame_width', 640.0))
            self._observation_numeric_invalid = not all(
                v is None or math.isfinite(v) for v in (stamp, raw_age, width))
            if self._observation_numeric_invalid:
                raise ValueError('检测消息含非有限数值')
            age = self._capture_age(stamp, raw_age)
            if age > self.observation_timeout:
                raise ValueError('采集检测帧已过期')
            dets = data.get('detections', []) or []
            if not isinstance(dets, list):
                raise ValueError('检测列表非法')
            self._latest_dets = dets
            self._latest_frame_width = width
            self._observation_id = observation_id
            self._observation_stamp = stamp
            self._observation_age = age
            self._observation_received = self._now_sec()
            self._observation_valid = True
        except (AttributeError, TypeError, ValueError, OverflowError):
            self._observation_valid = False
            self._latest_dets = []

    def _scan_cb(self, msg):
        with self._lock:
            try:
                header = getattr(msg, 'header', None)
                stamp_obj = getattr(header, 'stamp', None)
                stamp = float(stamp_obj.to_sec()) if stamp_obj is not None else None
                self._scan_numeric_invalid = stamp is not None and not math.isfinite(stamp)
                if self._scan_numeric_invalid:
                    raise ValueError('激光时间戳含非有限数值')
                age = self._capture_age(stamp)
                if stamp is not None and stamp > 0:
                    if self._scan_highwater is not None and stamp <= self._scan_highwater:
                        return
                    self._scan_highwater = stamp
                    scan_id = ('stamp', stamp)
                else:
                    seq = getattr(header, 'seq', None)
                    if seq is not None:
                        scan_id = ('seq', seq)
                        if scan_id == self._scan_id:
                            return
                    else:
                        self._legacy_scan_serial += 1
                        scan_id = ('legacy', self._legacy_scan_serial)
                    # stamp=0 是旧扫描无时间戳的惯例，按接收时间兼容。
                    stamp, age = None, 0.0
                if age > self.scan_timeout:
                    raise ValueError('激光采集帧已过期')
                self._latest_scan = msg
                self._scan_id = scan_id
                self._scan_stamp = stamp
                self._scan_age = age
                self._scan_received = self._now_sec()
                self._scan_valid = True
            except (AttributeError, TypeError, ValueError, OverflowError):
                self._scan_valid = False

    # ------------------------------------------------------------------
    # 命令回调
    # ------------------------------------------------------------------
    def _command_cb(self, msg):
        with self._lock:
            self._accept_command(msg)

    def _accept_command(self, msg):
        try:
            data = json.loads(msg.data)
        except (ValueError, AttributeError) as e:
            rospy.logwarn("[视觉伺服] 忽略非法命令 JSON: %s", e)
            return
        if not isinstance(data, dict):
            return
        cmd = data.get('cmd')
        if cmd == 'start':
            try:
                cats = data.get('target_classes', self.target_classes)
                classes = [str(c) for c in (cats or [])]
                kw = self._read_cfg_kwargs()
                if 'stop_distance' in data:
                    kw['stop_distance'] = float(data['stop_distance'])
                cfg = ServoConfig(**kw)
                next_core = VisualServoCore(cfg)
            except (TypeError, ValueError, OverflowError):
                # 非法新任务不能保留旧任务正在执行的非零命令。
                self.core = VisualServoCore(self.cfg).reset(now=self._now_sec())
                d = self.core.observe(False, None, float('nan'), now=self._now_sec())
                self._publish_twist(0.0, 0.0)
                self._publish_status(d, False, None, None)
                self.active = False
                return
            self.target_classes = classes
            self.cfg = cfg
            self.core = next_core
            self.core.reset(now=self._now_sec())
            self.active = True
            rospy.loginfo("[视觉伺服] 开始对接 目标类=%s 停靠=%.2fm",
                          self.target_classes, self.cfg.stop_distance)
        elif cmd == 'cancel':
            if self.active:
                self._publish_twist(0.0, 0.0)   # 进入 IDLE 前的一帧零速
                self._publish_idle_status("cancel")
            self.active = False
            rospy.logwarn("[视觉伺服] 收到 cancel，回到 IDLE（不再发速度）")

    # ------------------------------------------------------------------
    # 每周期：取数 -> 核心决策 -> 发速度/状态
    # ------------------------------------------------------------------
    def _scan_distance(self, bearing):
        """只在新鲜 scan 上取距离，过期或无回波返回 None。"""
        sc = self._latest_scan
        if sc is None or not self._sensor_fresh(
                self._scan_valid, self._scan_received, self._scan_age,
                self._scan_stamp, self.scan_timeout, self._now_sec()):
            return None
        try:
            if not all(math.isfinite(float(v)) for v in (sc.angle_min, sc.angle_increment)):
                return float('nan')
            return laser_distance_at_bearing(
                sc.angle_min, sc.angle_increment, sc.ranges,
                bearing, self.core.laser_halfwin,
                min_valid=self.cfg.laser_min_valid,
                max_valid=self.cfg.laser_max_valid)
        except (AttributeError, TypeError, ValueError):
            return None

    def _on_timer(self, _evt):
        with self._lock:
            self._tick()

    def _tick(self):
        # IDLE：绝不发任何速度（避免与 move_base 抢通道）
        if not self.active or self.core is None:
            return

        now = self._now_sec()
        visual_fresh = self._sensor_fresh(
            self._observation_valid, self._observation_received, self._observation_age,
            self._observation_stamp, self.observation_timeout, now)
        scan_fresh = self._sensor_fresh(
            self._scan_valid, self._scan_received, self._scan_age,
            self._scan_stamp, self.scan_timeout, now)
        seen, bearing, tbox = target_bearing_from_detections(
            self._latest_dets if visual_fresh else [], self.target_classes,
            self._latest_frame_width, self.core.hfov)
        # 近距大目标占满画面会丢框：把框占帧宽比例喂给核心，用于建立近距视觉记忆
        fill_x = bbox_fill_ratio(
            (tbox or {}).get("bbox"), self._latest_frame_width) if seen else None

        if seen and bearing is not None:
            dist = self._scan_distance(bearing)
        else:
            # 无目标：取正前方激光距离，供核心做"前方过近安全停止"判断
            dist = self._scan_distance(FRONT_BEARING)

        if self._observation_numeric_invalid or self._scan_numeric_invalid:
            dist = float('nan')
        target_id = None
        if tbox is not None:
            target_id = tbox.get('target_id', tbox.get('track_id'))
            if target_id is None:
                target_id = str(tbox.get('label', tbox.get('class_name', ''))).lower().strip()
        d = self.core.observe(
            seen, bearing if seen else None, dist, now=now, fill_x=fill_x,
            observation_id=self._observation_id if self._observation_id is not None else ('missing',),
            scan_id=self._scan_id if self._scan_id is not None else ('missing',),
            observation_fresh=visual_fresh and scan_fresh, target_id=target_id)

        self._publish_twist(d.vx, d.wz)
        self._publish_status(d, seen, bearing, dist)

        # 终态(DOCKED/ABORT)：核心已返回零速，再显式补一帧零速后回到 IDLE
        if d.done:
            self._publish_twist(0.0, 0.0)
            self.active = False
            rospy.logwarn("[视觉伺服] 进入终态 %s success=%s reason=%s，回 IDLE",
                          d.state, d.success, d.reason)

    # ------------------------------------------------------------------
    # 发布
    # ------------------------------------------------------------------
    def _publish_twist(self, vx, wz):
        t = Twist()
        t.linear.x = float(vx)
        t.angular.z = float(wz)
        self.cmd_pub.publish(t)

    def _publish_status(self, d, seen, bearing, dist):
        if bearing is not None:
            b_out = float(bearing)
        elif d.bearing is not None:
            b_out = float(d.bearing)
        else:
            b_out = None
        data = {
            "state": d.state,
            "seen": bool(d.seen),
            "bearing": b_out if b_out is None or math.isfinite(b_out) else None,
            "distance": (float(d.distance) if d.distance is not None and
                         math.isfinite(float(d.distance)) else None),
            "confirm_count": int(d.confirm_count),
            "confirmation_duration": float(d.confirmation_duration),
            "loss_count": int(d.loss_count),
            "done": bool(d.done),
            "success": bool(d.success),
            "near_memory": bool(getattr(d, "near_memory", False)),
            "reason": d.reason,
        }
        m = String()
        m.data = json.dumps(data)
        self.status_pub.publish(m)

    def _publish_idle_status(self, reason=""):
        data = {
            "state": "IDLE",
            "seen": False,
            "bearing": None,
            "distance": None,
            "confirm_count": 0,
            "confirmation_duration": 0.0,
            "loss_count": 0,
            "done": False,
            "success": False,
            "reason": reason,
        }
        m = String()
        m.data = json.dumps(data)
        self.status_pub.publish(m)


if __name__ == '__main__':
    rospy.init_node('visual_servo_docking', anonymous=False)
    try:
        VisualServoDockingNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
