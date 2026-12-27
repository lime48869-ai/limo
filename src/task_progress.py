#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""World-coordinate coverage and bounded recovery; no ROS dependencies."""
import math
import time
import json


class RetreatAdvice:
    """Short-lived gate feedback; never substitutes for sensor health."""
    def __init__(self):
        self.value = None
        self.received = None

    def receive(self, data, now):
        try:
            value = json.loads(data)
            if type(value['allowed']) is not bool or not math.isfinite(value['wz']) or abs(value['wz']) > .12:
                raise ValueError('invalid retreat advice')
            if 'turn_wz' in value and (not math.isfinite(value['turn_wz']) or abs(value['turn_wz']) > .2):
                raise ValueError('invalid turn advice')
            self.value, self.received = value, now
        except (ValueError, TypeError, KeyError):
            self.value = self.received = None

    def forward_lock(self, now, since=None):
        # None means unavailable (or a legacy publisher), '' means explicitly clear.
        value, received = self.value, self.received
        if not value or received is None or not 0 <= now-received <= .3:
            return None
        if since is not None and received < since:
            return None
        lock = value.get('forward_lock')
        return lock if isinstance(lock, str) else None

    def blocked(self, source, now):
        if source in ('nav', 'explore') and self.forward_lock(now):
            return True
        if not self.value or self.received is None or not 0 <= now-self.received <= .3:
            return False
        duration = self.value.get('blocked_for', 0.)
        return (self.value.get('blocked_source') == source and isinstance(duration, (int, float))
                and math.isfinite(duration) and duration >= 1.)

    def merge(self, health, now):
        result = dict(health or {})
        result['retreat_wz'] = 0.
        if (self.value and self.value['allowed'] and self.received is not None
                and 0 <= now-self.received <= .3):
            result['retreat_wz'] = self.value['wz']
        if (self.value and 'turn_wz' in self.value and self.received is not None
                and 0 <= now-self.received <= .3):
            result['turn_wz'] = self.value['turn_wz']
        if (self.value and self.received is not None and 0 <= now-self.received <= .3
                and self.value.get('narrow_active') is True):
            distance = self.value.get('retreat_distance', .10)
            if isinstance(distance, (int, float)) and math.isfinite(distance):
                result['narrow_active'] = True
                result['retreat_distance'] = max(.10, min(.40, distance))
        return result

class Coverage:
    def __init__(self, size=.5, required_passes=2):
        self.size = float(size)
        self.required_passes = max(1, int(required_passes))
        self.counts = {}
        self.required = set()
        self.current = None
        self.travel = 0.
        self.last = None
        self.last_entry = {}

    def key(self, x, y):
        return int(math.floor(x/self.size)), int(math.floor(y/self.size))

    def observe(self, x, y):
        if not all(math.isfinite(v) for v in (x,y)):
            return
        if self.last:
            delta = math.hypot(x-self.last[0], y-self.last[1])
            if delta > .5:  # relocation discontinuity is not traveled distance
                self.current = None
                self.last = (x,y)
                return
            self.travel += delta
        self.last = (x,y)
        k = self.key(x,y)
        if k != self.current:
            if k not in self.last_entry or self.travel-self.last_entry[k] >= 1.0:
                self.counts[k] = min(self.required_passes, self.counts.get(k,0)+1)
                self.last_entry[k] = self.travel
            self.current = k

    def register(self, xs, ys, min_cells=1):
        if min_cells <= 1:
            self.required.update(self.key(float(x), float(y)) for x, y in zip(xs, ys))
            return
        counts = {}
        for x, y in zip(xs, ys):
            k = self.key(float(x), float(y))
            counts[k] = counts.get(k, 0) + 1
        kept = [k for k, c in counts.items() if c >= min_cells]
        if kept:
            self.required.update(kept)
        elif counts:
            self.required.update(counts.keys())

    def stats(self):
        pending = sum(self.counts.get(k,0)<self.required_passes for k in self.required)
        return {'regions':len(self.required), 'pending':pending,
                'complete':bool(self.required) and pending==0}


class MotionProgress:
    """Time without meaningful translation or yaw change, independent of ROS."""
    def __init__(self, timeout=20.0):
        self.timeout = timeout
        self.anchor = None
        self.since = None

    def stalled(self, pose, now):
        if pose is None or not all(math.isfinite(v) for v in pose):
            return True
        if self.anchor is None:
            self.anchor, self.since = tuple(pose), now
            return False
        distance = math.hypot(pose[0]-self.anchor[0], pose[1]-self.anchor[1])
        angle = abs(math.atan2(math.sin(pose[2]-self.anchor[2]), math.cos(pose[2]-self.anchor[2])))
        if distance >= .08 or angle >= .35:
            self.anchor, self.since = tuple(pose), now
        return now-self.since >= self.timeout


class GoalProgress:
    """Rotation far from the goal cannot indefinitely reset translation progress."""
    def __init__(self, goal, timeout=20.0):
        self.goal = tuple(goal)
        self.timeout = timeout
        self.best_distance = None
        self.best_angle = None
        self.since = None

    def stalled(self, pose, now):
        if pose is None or not all(math.isfinite(v) for v in pose):
            return True
        distance = math.hypot(pose[0]-self.goal[0], pose[1]-self.goal[1])
        angle = abs(math.atan2(math.sin(pose[2]-self.goal[2]), math.cos(pose[2]-self.goal[2])))
        if self.since is None or distance <= (self.best_distance-.08):
            self.best_distance, self.best_angle, self.since = distance, angle, now
        elif distance <= .30 and self.best_angle-angle >= .15:
            self.best_angle, self.since = angle, now
        return now-self.since >= self.timeout


def recover(cancelled, health, pose, publish, wait, clock=time.monotonic, report=None, turn_sign=1):
    """One serialized attempt. Reverse requires gate permission; verify motion.

    A missing reverse permission produces no progress, then uses rotation.
    Caller owns the action slot and has canceled the old goal before entry.
    """
    def emit(v,w):
        if cancelled() or not health().get('healthy',False) or pose() is None:
            return False
        publish(v,w)
        return True
    try:
        publish(0.,0.)
        end=clock()+.5
        while clock()<end:
            if cancelled() or not health().get('healthy',False):
                return False
            wait(.05)
        start=pose()
        if start is None:return False
        # Gate independently permits only fresh rear-clear or short proven trail.
        target = health().get('retreat_distance', .10) if health().get('narrow_active') else .10
        if not isinstance(target, (int, float)) or not math.isfinite(target):target = .10
        target = max(.10, min(.40, target))
        started = clock()
        end=started+min(11., target/.04+.5)
        reverse_progress_at=started; reverse_best=0.
        previous = start
        signed_reverse = 0.
        while clock()<end:
            # Gate advice follows a recently measured bend; gate independently
            # rechecks the actual command against its swept body history.
            reverse_wz = health().get('retreat_wz', 0.)
            if not math.isfinite(reverse_wz) or abs(reverse_wz) > .12:
                reverse_wz = 0.
            if not emit(-.04,reverse_wz):return False
            wait(.05)
            q = pose()
            if q is None or cancelled():return False
            dx, dy = q[0]-previous[0], q[1]-previous[1]
            da = math.atan2(math.sin(q[2]-previous[2]), math.cos(q[2]-previous[2]))
            if math.hypot(dx, dy) > .10 or abs(da) > .25:
                return False
            # Integrate signed reverse displacement around the short arc. Side
            # motion earns no credit and forward motion spends previous credit.
            heading = previous[2]+da/2.
            signed_reverse -= dx*math.cos(heading)+dy*math.sin(heading)
            previous = q
            if signed_reverse >= target:break
            if signed_reverse >= reverse_best+.005:
                reverse_best=signed_reverse; reverse_progress_at=clock()
            if clock()-reverse_progress_at >= 1.25:break
        publish(0.,0.)
        retreated = max(0., signed_reverse)
        moved = retreated >= .02
        if report is not None:
            report('reverse', retreated, bool(health().get('spin_clear', False)))
        # Still in the recorded narrow passage: replan after this bounded step,
        # rather than rotating the body across the doorway. Gate remains final
        # authority and can refuse any step whose traversed footprint expired.
        if health().get('narrow_active', False):
            return moved
        # Direction advice checks the mapped swept body. Without map advice,
        # alternate attempts; never spend seven seconds commanding a stalled turn.
        requested = health().get('turn_wz', .2*(1 if turn_sign >= 0 else -1))
        if not math.isfinite(requested) or abs(requested) > .2:return moved
        if requested == 0.:return moved
        for direction in (requested, -requested):
            if cancelled():return False
            start = pose()
            if start is None:return False
            last_yaw, angle = start[2], 0.
            end=clock()+5.
            progress_at=clock();best=0.
            while clock()<end:
                q=pose();h=health()
                if cancelled() or q is None or not h.get('healthy',False):return False
                delta = math.atan2(math.sin(q[2]-last_yaw), math.cos(q[2]-last_yaw))
                if abs(delta) > .25:return False
                angle += delta if direction > 0. else -delta
                last_yaw = q[2]
                if angle>=.8:return True
                if angle>=best+.05:best=angle;progress_at=clock()
                if not h.get('spin_clear',False):break
                advised=h.get('turn_wz')
                if advised == 0.:break
                if clock()-progress_at >= 1.25:break
                if not emit(0.,direction):return False
                wait(.05)
            publish(0.,0.)
            if report is not None:report('turn_left' if direction>0 else 'turn_right', best, bool(health().get('spin_clear',False)))
        return moved
    finally:
        publish(0.,0.)
