#!/usr/bin/env python3
"""Bounded reverse allowance inside the robot's recently traversed footprint.

This is historical odometry evidence, not a rear sensor. It cannot detect a
new object entering behind the robot. Unknown space is never added from a
command; only continuous measured forward travel earns credit (0.10 m normally,
up to 0.40 m while a narrow-passage entry is recorded). Every sweep is rechecked.
"""
import math
import numpy as np


class SweptRetreat(object):
    def __init__(self):
        # Sample the complete body (not just centre/corners) at 1cm spacing.
        xs, ys = np.meshgrid(np.linspace(-.16, .16, 33), np.linspace(-.125, .125, 26))
        self.body = np.column_stack((xs.ravel(), ys.ravel()))
        self.max_credit = .10
        self.max_age = 30.
        self.max_poses = 100
        self.clear()

    def narrow_mode(self, active):
        self.max_credit = .40 if active else .10
        self.max_age = 90. if active else 30.
        self.max_poses = 300 if active else 100
        self.budget = min(self.budget, self.max_credit)
        self._cache = None

    def clear(self):
        self.last = None
        self.poses = []
        self.budget = 0.
        self.updated = None
        self.refresh = None
        self._cache = None

    def update(self, x, y, yaw, now):
        if not all(math.isfinite(v) for v in (x, y, yaw, now)):
            self.clear()
            return
        if self.last is not None:
            px, py, pa, pt = self.last
            distance = math.hypot(x-px, y-py)
            da = abs(math.atan2(math.sin(yaw-pa), math.cos(yaw-pa)))
            if not 0 < now-pt <= .5 or distance > .10 or da > .15:
                self.clear()
            else:
                signed = (x-px)*math.cos(pa)+(y-py)*math.sin(pa)
                lateral = abs(-(x-px)*math.sin(pa)+(y-py)*math.cos(pa))
                if lateral > .025:
                    self.clear()
                else:
                    self.budget = min(self.max_credit, max(0., self.budget+signed))
                    if self.refresh is None:
                        self.refresh = (px, py, pa)
                    fx, fy, fa = self.refresh
                    # The initial mapping spin can turn 90/180 degrees before
                    # the first forward move. Rebase the measurement axis after
                    # a turn; do NOT refresh its time or earn travel by turning.
                    if abs(math.atan2(math.sin(yaw-fa), math.cos(yaw-fa))) > .20:
                        self.refresh = (x, y, yaw)
                        fx, fy, fa = self.refresh
                    if (x-fx)*math.cos(fa)+(y-fy)*math.sin(fa) >= .02:
                        self.updated = now
                        self.refresh = (x, y, yaw)
        self.last = (x, y, yaw, now)
        # Pure turns are measured occupied space but earn no reverse distance.
        self.poses = [p for p in self.poses if 0 <= now-p[3] <= self.max_age]
        if (not self.poses or math.hypot(x-self.poses[-1][0], y-self.poses[-1][1]) >= .01
                or abs(math.atan2(math.sin(yaw-self.poses[-1][2]),
                                  math.cos(yaw-self.poses[-1][2]))) >= .02):
            self.poses.append((x, y, yaw, now))
        self.poses = self.poses[-self.max_poses:]
        self._cache = None

    def permits(self, now, vx=-.04, wz=0.):
        if (not all(math.isfinite(v) for v in (now, vx, wz)) or vx >= 0
                or abs(vx) > .04+1e-9 or abs(wz) > .2
                or self.last is None or self.updated is None or self.budget <= .005
                or not 0 <= now-self.last[3] <= .3 or not 0 <= now-self.updated <= self.max_age):
            return False
        history = [p for p in self.poses if 0 <= now-p[3] <= self.max_age]
        if len(history) < 3:
            return False
        key = (vx, wz, len(history))
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        x, y, yaw, _ = self.last
        # A half-second swept prediction is rechecked on every odometry update.
        horizon = min(.5, self.budget/abs(vx))
        swept = []
        for t in np.linspace(0., horizon, 6):
            a = yaw+wz*t
            if abs(wz) < 1e-6:
                xx, yy = x+vx*t*math.cos(yaw), y+vx*t*math.sin(yaw)
            else:
                xx = x+vx/wz*(math.sin(a)-math.sin(yaw))
                yy = y-vx/wz*(math.cos(a)-math.cos(yaw))
            c, s = math.cos(a), math.sin(a)
            swept.append(np.column_stack((xx+c*self.body[:, 0]-s*self.body[:, 1],
                                           yy+s*self.body[:, 0]+c*self.body[:, 1])))
        points = np.concatenate(swept)
        covered = np.zeros(len(points), dtype=bool)
        # Current occupied body is always included, but cannot on its own
        # justify moving backwards into new space. Credit comes from travel.
        for px, py, a, _ in history + [self.last]:
            dx, dy = points[:, 0]-px, points[:, 1]-py
            c, s = math.cos(a), math.sin(a)
            # 3mm discretization tolerance between sampled odometry rectangles;
            # this finite sampling is not a continuous collision-free proof.
            covered |= (np.abs(c*dx+s*dy) <= .163) & (np.abs(-s*dx+c*dy) <= .128)
            if covered.all():
                self._cache = (key, True)
                return True
        self._cache = (key, False)
        return False

    def advice(self, now):
        """Try reversing the measured recent curvature before a straight chord."""
        if self.last is None:
            return {'allowed': False, 'wz': 0.}
        x, y, yaw, _ = self.last
        turn = 0.
        for px, py, a, stamp in reversed(self.poses):
            d = math.hypot(x-px, y-py)
            if d >= .04 and 0 <= now-stamp <= self.max_age:
                da = math.atan2(math.sin(yaw-a), math.cos(yaw-a))
                mid = a+da/2.
                signed = (x-px)*math.cos(mid)+(y-py)*math.sin(mid)
                if abs(signed) < .03:
                    continue
                turn = max(-.12, min(.12, -.04*da/signed))
                break
        for wz in (turn, 0.):
            if self.permits(now, -.04, wz):
                return {'allowed': True, 'wz': wz}
        return {'allowed': False, 'wz': 0.}
