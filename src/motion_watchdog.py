#!/usr/bin/env python3
"""Command/odometry progress, independent of ROS and SLAM corrections.

Wheel odometry cannot prove world motion when wheels slip. A stall is evidence
of missing measured progress, not a classification of the physical obstacle.
"""
import math


def wheel_odom_sample(msg, ros_now, wall_now, max_age, odom_frame, base_frame):
    """Return (capture stamp, x/y/yaw/wall capture time) for wheel-frame odometry."""
    stamp = msg.header.stamp.to_sec()
    age = ros_now - stamp
    if not (math.isfinite(stamp) and stamp > 0 and -.05 <= age <= max_age):
        raise ValueError('invalid odometry capture time')
    if (msg.header.frame_id.lstrip('/') != odom_frame
            or msg.child_frame_id.lstrip('/') != base_frame):
        raise ValueError('unexpected odometry frames')
    pose = msg.pose.pose
    q = pose.orientation
    x, y = pose.position.x, pose.position.y
    if not all(math.isfinite(v) for v in (x, y, q.x, q.y, q.z, q.w)):
        raise ValueError('non-finite odometry pose')
    norm2 = q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w
    if abs(math.sqrt(norm2) - 1.) > .05:
        raise ValueError('invalid odometry quaternion')
    yaw = math.atan2(2*(q.w*q.z + q.x*q.y), norm2 - 2*(q.y*q.y + q.z*q.z))
    return stamp, (x, y, yaw, wall_now-max(0., age))


class CommandProgress:
    def __init__(self, timeout=2.5):
        self.timeout = timeout
        self.clear()

    def clear(self):
        self.source = self.mode = self.anchor = self.since = self.last = None
        self.latched = False
        self.zero_since = None

    def check(self, source, requested, output, odom, now):
        # A short command dropout already stops the chassis at the gate. Keep
        # the latch until the same zero dwell used for a deliberate stop.
        if source is None and self.source in ('nav', 'explore'):
            requested, output, source = (0., 0.), (0., 0.), self.source
        if source not in ('nav', 'explore') or source != self.source:
            self.clear()
            self.source = source
        if source not in ('nav', 'explore'):
            return False
        if not any(abs(v) > 1e-5 for v in requested):
            if self.zero_since is None:
                self.zero_since = now
            if now-self.zero_since >= .6:
                self.clear()
            return False
        self.zero_since = None
        # Do not resume pushing just because our own stop output has no motion.
        if self.latched:
            return True
        mode = None
        if abs(output[0]) >= .005:
            mode = 'forward' if output[0] > 0. else 'reverse'
        elif abs(output[1]) >= .08:
            mode = 'left' if output[1] > 0. else 'right'
        valid = (odom is not None and len(odom) == 4 and
                 all(math.isfinite(v) for v in odom) and 0 <= now-odom[3] <= .3)
        if mode is None and not any(abs(v) > 1e-5 for v in output):
            return False
        if mode is None or not valid:
            self.anchor = self.since = self.last = self.mode = None
            return False
        # A discontinuity / scheduler gap does not count as a collision.
        jump = (self.last is not None and
                (not 0 <= now-self.last[3] <= .5 or
                 math.hypot(odom[0]-self.last[0], odom[1]-self.last[1]) > .10 or
                 abs(angle_delta(odom[2], self.last[2])) > .4))
        if self.anchor is None or self.mode != mode or jump:
            self.anchor, self.since, self.mode = odom[:3], now, mode
        self.last = odom[:3]+(now,)
        x, y, yaw = self.anchor
        if mode in ('forward', 'reverse'):
            distance = (odom[0]-x)*math.cos(yaw)+(odom[1]-y)*math.sin(yaw)
            progress = (distance if mode == 'forward' else -distance) >= .012
        else:
            angle = angle_delta(odom[2], yaw)
            progress = (angle if mode == 'left' else -angle) >= .05
        if progress:
            self.anchor, self.since = odom[:3], now
        self.latched = now-self.since >= self.timeout
        return self.latched


def angle_delta(a, b):
    return math.atan2(math.sin(a-b), math.cos(a-b))


class ForwardContactGuard:
    """Detect poor forward response or near returns moving with the chassis."""
    def __init__(self):
        self.block_pose = self.lock_last = None
        self.last_forward = None
        self.previous = None
        self.expected = self.measured = 0.
        self.near_anchor = None
        self.trigger_response = None
        self.reason = ''

    def latch(self, reason, pose):
        self.reason = reason
        self.block_pose = pose[:3]
        self.lock_last = pose
        self.previous = self.near_anchor = None
        self.expected = self.measured = 0.

    def check(self, speed, pose, near_x, now, scan_stamp=None, odom_stamp=None):
        fresh = pose is not None and 0 <= now-pose[3] <= .3
        if self.block_pose is not None and fresh:
            previous = self.lock_last
            if (previous is None or not 0 <= pose[3]-previous[3] <= 1.0
                    or math.hypot(pose[0]-previous[0], pose[1]-previous[1]) > .10
                    or abs(angle_delta(pose[2], previous[2])) > .25):
                # Odometry discontinuities cannot provide evidence of retreat.
                self.block_pose = pose[:3]
            self.lock_last = pose
            x, y, yaw = self.block_pose
            dx, dy = pose[0]-x, pose[1]-y
            if (dx*math.cos(yaw)+dy*math.sin(yaw) <= -.06 or
                    abs(angle_delta(pose[2], yaw)) >= .65 or abs(-dx*math.sin(yaw)+dy*math.cos(yaw)) > .25):
                self.block_pose = self.lock_last = None
                self.reason = ''
        if self.block_pose is not None:
            return self.reason if speed > 0 else ''
        previous = self.previous
        if not fresh:
            self.previous = None
            self.expected = self.measured = 0.
            self.near_anchor = None
            return ''
        self.previous = (now, speed, pose, odom_stamp)
        if previous:
            last_time, last_speed, old, last_odom_stamp = previous
            dt = now-last_time
            if (odom_stamp is not None and last_odom_stamp is not None
                    and math.isfinite(odom_stamp) and math.isfinite(last_odom_stamp)):
                dt_phys = odom_stamp - last_odom_stamp
            else:
                dt_phys = dt
            dx, dy = pose[0]-old[0], pose[1]-old[1]
            if (not 0 <= dt <= .4 or not 0 <= dt_phys <= .4
                    or math.hypot(dx, dy) > .10 or
                    abs(angle_delta(pose[2], old[2])) > .25 or speed < 0):
                self.expected = self.measured = 0.
                self.near_anchor = None
            elif dt_phys > 0. or odom_stamp is None:
                if last_speed > 0:
                    self.last_forward = now
                    self.expected += last_speed*dt_phys
                # Wheel feedback often arrives after a one-tick visual command.
                # Attribute the signed displacement to the same command window.
                if self.expected and self.last_forward is not None and now-self.last_forward <= .30:
                    self.measured += dx*math.cos(old[2])+dy*math.sin(old[2])
        if speed <= 0:
            return ''
        if self.expected >= .08:
            if self.measured < .55*self.expected:
                self.reason = 'forward_response_low'
                self.trigger_response = (self.expected, self.measured)
            self.expected = self.measured = 0.
        if near_x is None or scan_stamp is None or not .05 <= near_x <= .34:
            self.near_anchor = None
        elif self.near_anchor is None:
            self.near_anchor = (pose, near_x, scan_stamp)
        else:
            old, distance, first_stamp = self.near_anchor
            advance = (pose[0]-old[0])*math.cos(old[2])+(pose[1]-old[1])*math.sin(old[2])
            if abs(angle_delta(pose[2], old[2])) > .12 or abs(distance-near_x) > .025:
                self.near_anchor = (pose, near_x, scan_stamp)
            elif scan_stamp > first_stamp and advance >= .05 and abs(distance-near_x) <= .018:
                self.reason = 'near_obstacle_moves_with_robot'
        if self.reason:
            self.latch(self.reason, pose)
        return self.reason


class PassageMemory:
    """Remember the entry pose until measured travel clears a narrow passage.

    This stores a recovery reference, never grants reverse permission. The gate
    separately checks every reverse sweep against measured footprints or map.
    """
    def __init__(self):
        self.clear()

    def clear(self):
        self.entry = self.last = self.clear_anchor = None
        self.clear_since = None
        self.path = []

    def track(self, odom, now):
        if odom is None or not 0 <= now-odom[3] <= .3:
            return
        if self.last is not None and (math.hypot(odom[0]-self.last[0], odom[1]-self.last[1]) > .10
                                     or not 0 <= now-self.last[3] <= .5):
            self.clear()
        self.last = odom
        if self.entry is None:
            return
        if not self.path or math.hypot(odom[0]-self.path[-1][0], odom[1]-self.path[-1][1]) >= .01:
            self.path.append(odom[:3])
            self.path = self.path[-300:]

    def observe(self, decision, odom, now):
        self.track(odom, now)
        if odom is None or not 0 <= now-odom[3] <= .3:
            return
        if self.entry is None and decision == 'cautious':
            self.entry = odom[:3]
            self.path = [self.entry]
        if self.entry is None:
            return
        if decision == 'normal':
            if self.clear_anchor is None:
                self.clear_anchor, self.clear_since = odom[:3], now
            if (now-self.clear_since >= 2. and
                    math.hypot(odom[0]-self.clear_anchor[0], odom[1]-self.clear_anchor[1]) >= .30):
                self.clear()
        else:
            self.clear_anchor = self.clear_since = None

    def complete_reverse(self, odom):
        """Approximate return to the approach pose without re-reading the doorway ahead."""
        if self.entry is None or odom is None:
            return False
        x, y, yaw = self.entry
        dx, dy = odom[0]-x, odom[1]-y
        along = dx*math.cos(yaw)+dy*math.sin(yaw)
        lateral = -dx*math.sin(yaw)+dy*math.cos(yaw)
        if along <= -.025 and abs(lateral) <= .05 and abs(angle_delta(odom[2], yaw)) <= .2:
            self.clear()
            return True
        return False

    def advice(self, now, odom):
        if self.entry is None:
            return {}
        if odom is None or not 0 <= now-odom[3] <= .3:
            return {'narrow_active': True}
        distance = math.hypot(odom[0]-self.entry[0], odom[1]-self.entry[1])
        return {'narrow_active': True, 'entry_odom': list(self.entry),
                'entry_distance': distance, 'breadcrumb_count': len(self.path),
                'retreat_distance': min(.40, max(.10, distance+.04))}
