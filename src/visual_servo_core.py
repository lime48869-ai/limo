#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v10.7.0 视觉伺服纯逻辑核心，不依赖 ROS 或硬件。

成功需要新视觉和新激光的连续居中证据，同时满足停驻窗口、帧数和时间。
丢框记忆只用于短时零速等待；未知距离不前进；终态保持到 reset。
"""
import math
from dataclasses import dataclass, replace

STATE_SEARCH = "SEARCH"
STATE_ALIGN = "ALIGN"
STATE_APPROACH = "APPROACH"
STATE_DOCKED = "DOCKED"
STATE_ABORT = "ABORT"

REASON_NONE = ""
REASON_DOCKED = "视觉连续%d帧居中且激光%.2fm，确认停在目标正前方"
REASON_LOST = "目标连续丢失，原地搜索未果"
REASON_TIMEOUT = "视觉伺服超时仍未到停驻窗口"
REASON_TOO_CLOSE_NO_TARGET = "激光距离低于到达下限，安全停止"
REASON_INVALID = "观测含非有限数值或无效时间，安全停止"
REASON_STALE = "视觉或激光证据停流/过期，安全停止"

# Physical horizontal width priors (meters) and conservative max viewing standoff
# for floor-height monocular cameras (z~0.165m, HFOV~70 deg). Keeps large/elevated
# furniture inside a recognizable framing ratio instead of driving into blind close range.
FURNITURE_VIEW_PRIORS = {
    'refrigerator': (0.70, 0.70, 0.35),
    'fridge': (0.70, 0.70, 0.35),
    'couch': (1.80, 1.20, 0.70),
    'sofa': (1.80, 1.20, 0.70),
    'bed': (1.50, 1.15, 0.70),
    'tv': (1.20, 1.55, 0.75),
    'tvmonitor': (1.20, 1.55, 0.75),
    'dining table': (1.40, 1.00, 0.65),
    'table': (1.20, 0.95, 0.60),
    'desk': (1.20, 0.95, 0.60),
    'toilet': (0.55, 0.75, 0.45),
    'sink': (0.60, 0.75, 0.45),
    'chair': (0.55, 0.70, 0.45),
}

# Approximate top-edge height (meters) for elevated targets observed from low camera (~0.24m).
FURNITURE_TOP_HEIGHT_M = {
    'tv': 1.15,
    'tvmonitor': 1.15,
}


def adaptive_furniture_view_max(target_cats, hfov_deg=70.0, target_fill=0.72, min_stop=0.30,
                                vfov_deg=54.0, cam_height_m=0.24):
    """Compute horizontal- and vertical-FOV-adaptive maximum verified docking standoff (meters).

    Combines pinhole horizontal framing (for wide furniture like couch/bed) and vertical
    elevation framing (for elevated screens like cabinet/wall-mounted TVs observed from
    a low chassis camera). Refrigerator/fridge stays at 0.70m for v10.8.27 compatibility.
    """
    cats = [str(c).strip().lower() for c in (target_cats or ()) if c]
    if not cats:
        return 0.0
    tan_half_h = math.tan(math.radians(max(30.0, min(120.0, float(hfov_deg))) * 0.5))
    tan_half_v = math.tan(math.radians(max(25.0, min(100.0, float(vfov_deg))) * 0.5))
    best = 0.0
    for cat in cats:
        prior = FURNITURE_VIEW_PRIORS.get(cat)
        if prior is None:
            continue
        width_m, cap_m, _ = prior
        fov_h = width_m / max(1e-3, 2.0 * target_fill * tan_half_h)
        fov_v = 0.0
        top_h = FURNITURE_TOP_HEIGHT_M.get(cat)
        if top_h is not None and top_h > float(cam_height_m):
            fov_v = (float(top_h) - float(cam_height_m)) / max(1e-3, 0.85 * tan_half_v)
        standoff = max(float(min_stop), min(float(cap_m), max(fov_h, fov_v)))
        # Preserve exact 0.70m fridge view band
        if cat in ('refrigerator', 'fridge'):
            standoff = 0.70
        if standoff > best:
            best = standoff
    return round(best, 3)


def furniture_map_distance_tolerance(target_cats):
    """Anti-occlusion map-vs-laser consistency tolerance (meters), accounting for object half-depth."""
    cats = [str(c).strip().lower() for c in (target_cats or ()) if c]
    tol = 0.35
    for cat in cats:
        prior = FURNITURE_VIEW_PRIORS.get(cat)
        if prior is not None and prior[2] > tol:
            tol = prior[2]
    return float(tol)


@dataclass
class ServoConfig(object):
    stop_distance: float = 0.30
    arrive_min: float = 0.24
    arrive_max: float = 0.42
    confirm_frames: int = 3
    confirm_min_seconds: float = 0.4
    confirm_max_gap: float = 1.2
    hfov_deg: float = 70.0
    bearing_center_tol_deg: float = 6.0
    align_forward_tol_deg: float = 12.0
    kp_angular: float = 2.2
    max_wz: float = 0.60
    approach_vx: float = 0.12
    near_vx: float = 0.07
    near_distance: float = 0.60
    min_approach_forward: float = 0.04
    furniture_view_max: float = 0.0
    settle_tol: float = 0.05
    fine_vx: float = 0.04
    laser_halfwin_deg: float = 8.0
    laser_min_valid: float = 0.05
    laser_max_valid: float = 6.0
    loss_frames: int = 10
    loss_frames_patience: int = 40
    loss_seconds: float = 4.0
    search_wz: float = 0.35
    search_half_sweep_deg: float = 60.0
    # 保留旧配置接口，未知距离和丢框时不再使用蠕行参数。
    creep_vx: float = 0.05
    near_fill_ratio: float = 0.80
    near_creep_max: float = 0.75
    near_memory_wait_seconds: float = 1.2
    max_seconds: float = 90.0
    hard_stop_dist: float = 0.18
    stale_wz_scale: float = 0.25
    stale_max_seconds: float = 2.0


@dataclass
class ServoDecision(object):
    state: str = STATE_SEARCH
    vx: float = 0.0
    wz: float = 0.0
    done: bool = False
    success: bool = False
    reason: str = REASON_NONE
    bearing: float = 0.0
    distance: float = None
    seen: bool = False
    confirm_count: int = 0
    confirmation_duration: float = 0.0
    loss_count: int = 0
    searched_yaw: float = 0.0
    near_memory: bool = False


def bbox_offset_to_bearing(offset_x, hfov_rad):
    """归一化横向偏移转方位，左正右负。"""
    return -float(offset_x) * hfov_rad


def read_camera_alignment(get_param, prefix):
    """Read the semantic mapper's installation angles in radians (laser yaw is already radians)."""
    mirrored = get_param(prefix + 'image_mirrored', False)
    if type(mirrored) is not bool:
        raise ValueError('image_mirrored 必须是 ROS 布尔参数')
    camera_yaw = math.radians(float(get_param(prefix + 'camera_laser_yaw_deg', 0.0)))
    laser_yaw = float(get_param(prefix + 'laser_base_yaw', 0.0))
    if not all(math.isfinite(v) for v in (camera_yaw, laser_yaw)):
        raise ValueError('相机或激光水平安装角必须是有限数')
    return mirrored, camera_yaw, laser_yaw


def optical_to_laser_bearing(optical_bearing, mirrored, camera_yaw):
    angle = camera_yaw + (-optical_bearing if mirrored else optical_bearing)
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def median(values):
    vals = sorted(float(v) for v in values)
    n = len(vals)
    if n == 0:
        return None
    mid = n // 2
    return vals[mid] if n % 2 else 0.5 * (vals[mid - 1] + vals[mid])


def laser_distance_at_bearing(angle_min, angle_increment, ranges,
                              bearing_rad, halfwin_rad,
                              min_valid=0.05, max_valid=10.0):
    """提取方位邻域有效回波中位数；无有效距离返回 None。"""
    if ranges is None or len(ranges) == 0:
        return None
    geometry = (angle_min, angle_increment, bearing_rad, halfwin_rad,
                min_valid, max_valid)
    if not all(math.isfinite(float(v)) for v in geometry) or angle_increment <= 0:
        return None
    span = (len(ranges) - 1) * angle_increment
    offset = bearing_rad - (angle_min + span / 2.)
    if abs(math.atan2(math.sin(offset), math.cos(offset))) > span / 2. + angle_increment / 2. + 1e-9:
        return None
    vals = []
    for i, value in enumerate(ranges):
        a = angle_min + i * angle_increment
        da = abs(((a - bearing_rad) + math.pi) % (2.0 * math.pi) - math.pi)
        if da <= halfwin_rad:
            try:
                r = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(r) and min_valid < r < max_valid:
                vals.append(r)
    return median(vals)


class VisualServoCore(object):
    """通过单调时间推进的状态机；旧调用未提供 ID 时每次调用视为一帧。"""

    def __init__(self, config=None):
        self.cfg = config if isinstance(config, ServoConfig) else ServoConfig()
        if not all(math.isfinite(float(v)) for v in vars(self.cfg).values()):
            raise ValueError("伺服配置必须为有限数值")
        self.hfov = math.radians(self.cfg.hfov_deg)
        self.bearing_tol = math.radians(self.cfg.bearing_center_tol_deg)
        self.forward_tol = math.radians(self.cfg.align_forward_tol_deg)
        self.laser_halfwin = math.radians(self.cfg.laser_halfwin_deg)
        self.search_half = math.radians(self.cfg.search_half_sweep_deg)
        self.reset()

    def arrival_band(self):
        cfg = self.cfg
        return (max(cfg.arrive_min, cfg.stop_distance-cfg.settle_tol),
                max(cfg.furniture_view_max, min(cfg.arrive_max, cfg.stop_distance+cfg.settle_tol)))

    def reset(self, now=0.0):
        self.state = STATE_SEARCH
        self.confirm_count = 0
        self.loss_count = 0
        self.seen_streak = 0
        self._last_now = float(now)
        self._elapsed = 0.0
        self._last_update_now = self._last_now
        self._loss_since = None
        self._confirm_start = None
        self._confirm_last = None
        self._observation_ids = set()
        self._scan_ids = set()
        self._target_id = None
        self._terminal = None
        self._search_dir = None
        self._search_acc = 0.0
        self._last_bearing = None
        self._last_dist = None
        self._last_seen = False
        self._near_memory = False
        return self

    @property
    def confirmation_duration(self):
        if self._confirm_start is None or self._confirm_last is None:
            return 0.0
        return max(0.0, self._confirm_last - self._confirm_start)

    def _clear_confirmation(self):
        self.confirm_count = 0
        self._confirm_start = None
        self._confirm_last = None

    def _align_command(self, bearing):
        return 0.0, clamp(self.cfg.kp_angular * bearing,
                          -self.cfg.max_wz, self.cfg.max_wz)

    def _approach_command(self, bearing, dist):
        wz = clamp(self.cfg.kp_angular * bearing, -self.cfg.max_wz, self.cfg.max_wz)
        if abs(bearing) <= self.bearing_tol:
            wz = 0.0
        if dist is None:
            return 0.0, 0.0
        settle_hi = min(self.cfg.arrive_max, self.cfg.stop_distance + self.cfg.settle_tol)
        if dist <= settle_hi:
            return 0.0, wz
        if dist <= self.cfg.arrive_max:
            # v10.7.0：到达带内但尚未对正时【绝不前进】——只允许原地转向。
            # v10.8.9 实车根因：0.43m、bearing=-10° 仍给 vx=0.07 继续蹭，
            # 结果触发激光急停并被 emergency 接管。只有已对正才允许 fine_vx 蠕动。
            if abs(bearing) > self.bearing_tol:
                return 0.0, wz
            return self.cfg.fine_vx, wz
        vx = self.cfg.near_vx if dist < self.cfg.near_distance else self.cfg.approach_vx
        remaining = dist - self.cfg.stop_distance
        vx = max(self.cfg.min_approach_forward, min(vx, remaining)) if remaining > 0 else 0.0
        return vx, wz

    def _initial_search_dir(self):
        b = self._last_bearing
        if b is None or abs(b) < math.radians(3.0):
            return 1.0
        return 1.0 if b > 0 else -1.0

    def _search_command(self, dt):
        if self._search_dir is None:
            self._search_dir = self._initial_search_dir()
        wz = self.cfg.search_wz * self._search_dir
        self._search_acc += abs(wz) * dt
        if self._search_acc >= self.search_half:
            self._search_dir *= -1.0
            self._search_acc = 0.0
        return 0.0, wz

    def observe(self, seen, bearing, laser_distance, now=None, fill_x=None, stale=False,
                *, observation_id=None, scan_id=None, observation_fresh=True, target_id=None):
        """旧六参数兼容；新增关键字 ID、新鲜度及目标身份。

        任一已消费 ID 重复时零速 hold，不补计帧或时间。只有视觉和 scan 的
        ID 都未消费才使用这一对证据；未提供的 ID 不参与去重。
        stale=True 等同 observation_fresh=False。确认持续时间只算新合格证据。
        """
        self._last_seen = bool(seen)
        if self._terminal is not None:
            return replace(self._terminal, seen=self._last_seen)
        cfg = self.cfg
        now = self._last_now if now is None else now
        try:
            now = float(now)
            b_input = float(bearing) if bearing is not None else None
            dist = float(laser_distance) if laser_distance is not None else None
            fill = float(fill_x) if fill_x is not None else None
            valid = all(v is None or math.isfinite(v) for v in (now, b_input, dist, fill))
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid or not math.isfinite(self._last_now) or now < self._last_now:
            self._clear_confirmation()
            return self._abort(REASON_INVALID, 0.0, None)
        dt = now - self._last_now
        self._last_now = now
        self._elapsed += dt
        self._last_dist = dist
        b = b_input if b_input is not None else (self._last_bearing or 0.0)
        if self._elapsed >= cfg.max_seconds:
            self._clear_confirmation()
            return self._abort(REASON_TIMEOUT, b, dist)
        if dist is not None and dist < cfg.arrive_min:
            self._clear_confirmation()
            return self._abort(REASON_TOO_CLOSE_NO_TARGET, b, dist)

        if target_id is not None and target_id != self._target_id:
            self._clear_confirmation()
            self._near_memory = False
            self._last_bearing = None
            self._search_dir = None
            self._target_id = target_id
        settle_lo, settle_hi = self.arrival_band()
        qualified = (bool(seen) and b_input is not None and
                     abs(b_input) <= self.bearing_tol and dist is not None and
                     settle_lo <= dist <= settle_hi)
        fresh = bool(observation_fresh) and not stale
        if not qualified or not fresh:
            self._clear_confirmation()
        elif self._confirm_last is not None and now - self._confirm_last > cfg.confirm_max_gap:
            self._clear_confirmation()

        new_observation = observation_id is None or observation_id not in self._observation_ids
        new_scan = scan_id is None or scan_id not in self._scan_ids
        new_pair = new_observation and new_scan
        if not seen and self._loss_since is None:
            self._loss_since = now
        loss_time_limit = (min(cfg.loss_seconds, cfg.near_memory_wait_seconds)
                           if self._near_memory else cfg.loss_seconds)
        if not fresh or not new_pair:
            if self._loss_since is not None and now - self._loss_since >= loss_time_limit:
                self._clear_confirmation()
                return self._abort(REASON_LOST, b, dist)
            if now - self._last_update_now >= cfg.stale_max_seconds:
                self._clear_confirmation()
                return self._abort(REASON_STALE, b, dist)
            # v10.7.0：重复帧/过期帧一律零速 hold —— 没有新证据就不产生新运动，
            # 也不累积确认。注意：对接期检测以 detect_interval=2 运行(约10Hz)，
            # 与 10Hz 控制周期基本同步，重复帧很少；若检测真的掉到 3Hz，
            # 车会呈"走一下停两下"，属于可观测的性能退化，不应靠放宽安全来补偿。
            return self._decide(self.state, 0.0, 0.0, b, dist)

        # 消费一对新证据后才允许确认、运动或递增丢帧计数。
        if observation_id is not None:
            self._observation_ids.add(observation_id)
        if scan_id is not None:
            self._scan_ids.add(scan_id)
        self._last_update_now = now
        if seen:
            if b_input is not None:
                self._last_bearing = b_input
            self.seen_streak += 1
            self.loss_count = 0
            self._loss_since = None
            self._search_dir = None
            self._search_acc = 0.0
            if b_input is not None and abs(b) <= self.forward_tol and (
                    (fill is not None and fill >= cfg.near_fill_ratio) or
                    (dist is not None and dist <= cfg.near_distance)):
                self._near_memory = True
            if qualified:
                if self._confirm_start is None:
                    self._confirm_start = now
                self._confirm_last = now
                self.confirm_count += 1
                if (self.confirm_count >= cfg.confirm_frames and
                        self.confirmation_duration + 1e-9 >= cfg.confirm_min_seconds):
                    return self._docked(b, dist)
                return self._decide(STATE_APPROACH, 0.0, 0.0, b, dist)
            if dist is None or b_input is None:
                return self._decide(STATE_APPROACH, 0.0, 0.0, b, dist)
            if cfg.furniture_view_max and settle_lo <= dist <= settle_hi:
                return self._decide(STATE_ALIGN, 0., self._align_command(b)[1], b, dist)
            if abs(b) > self.forward_tol:
                vx, wz = self._align_command(b)
                return self._decide(STATE_ALIGN, vx, wz, b, dist)
            vx, wz = self._approach_command(b, dist)
            return self._decide(STATE_APPROACH, vx, wz, b, dist)

        self.seen_streak = 0
        self.loss_count += 1
        if self._loss_since is None:
            self._loss_since = now
        loss_duration = now - self._loss_since
        frame_limit = cfg.loss_frames if self._near_memory else cfg.loss_frames_patience
        time_limit = min(cfg.loss_seconds, cfg.near_memory_wait_seconds) if self._near_memory else cfg.loss_seconds
        if self.loss_count >= frame_limit or loss_duration >= time_limit:
            return self._abort(REASON_LOST, b, dist)
        if self._near_memory:
            return self._decide(STATE_APPROACH, 0.0, 0.0, b, dist)
        vx, wz = self._search_command(dt)
        return self._decide(STATE_SEARCH, vx, wz, b, dist)

    def _decide(self, state, vx, wz, bearing, dist):
        self.state = state
        return ServoDecision(
            state=state, vx=round(vx, 4), wz=round(wz, 4),
            bearing=bearing, distance=dist, seen=self._last_seen,
            confirm_count=self.confirm_count, confirmation_duration=self.confirmation_duration,
            loss_count=self.loss_count, searched_yaw=self._search_acc,
            near_memory=self._near_memory)

    def _docked(self, bearing, dist):
        d = self._decide(STATE_DOCKED, 0.0, 0.0, bearing, dist)
        d.done = True
        d.success = True
        d.reason = REASON_DOCKED % (self.confirm_count, dist)
        self._terminal = replace(d)
        return d

    def _abort(self, reason, bearing, dist):
        d = self._decide(STATE_ABORT, 0.0, 0.0, bearing, dist)
        d.done = True
        d.reason = reason
        self._terminal = replace(d)
        return d


def target_bearing_from_detections(detections, target_cats, frame_width, hfov_rad):
    """同类目标取最靠近中心者；非有限几何保留为 NaN，由核心零速失败。"""
    cats = {str(c).lower().strip() for c in (target_cats or [])}
    fw = float(frame_width) if frame_width is not None else 640.0
    best = None
    best_off = None
    for d in detections or []:
        if not isinstance(d, dict):
            continue
        label = str(d.get("label", d.get("class_name", ""))).lower().strip()
        if label not in cats:
            continue
        bb = d.get("bbox", [])
        if not bb or len(bb) < 4:
            continue
        try:
            coords = [float(v) for v in bb[:4]]
            if not math.isfinite(fw) or not all(math.isfinite(v) for v in coords):
                return True, float("nan"), d
            if fw <= 1:
                continue
            cx = 0.5 * (coords[0] + coords[2])
            off = (cx / fw) - 0.5
        except (TypeError, ValueError, OverflowError):
            continue
        if best is None or abs(off) < abs(best_off):
            best_off, best = off, d
    if best is None:
        return False, None, None
    return True, bbox_offset_to_bearing(best_off, hfov_rad), best


def bbox_fill_ratio(bbox, frame_width, frame_height=None):
    """框宽占帧宽比例；非法或非有限输入返回 0。"""
    try:
        fw = float(frame_width) if frame_width is not None else 0.0
        if fw <= 1 or not math.isfinite(fw) or not bbox or len(bbox) < 4:
            return 0.0
        w = float(bbox[2]) - float(bbox[0])
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(w) or w <= 0:
        return 0.0
    return max(0.0, min(1.0, w / fw))
