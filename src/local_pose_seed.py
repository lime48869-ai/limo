#!/usr/bin/env python3
"""Bounded correlative scan proposal near a saved origin; never certifies pose.

The caller must initialize AMCL and validate NEW stationary scans afterwards.
An origin is a search hypothesis, not a required location or a success flag.
"""
import math
import numpy as np
from scan_alignment import ScanAlignment


def propose(grid, scan, laser, origin, cancelled=lambda: False):
    if (not all(math.isfinite(v) for v in (scan.angle_min, scan.angle_increment, scan.range_min, scan.range_max))
            or scan.angle_increment <= 0 or scan.range_max <= scan.range_min):
        return None, 'invalid scan geometry'
    align = ScanAlignment()
    # Build the same occupied-distance field as the independent checker.
    align.check(grid, scan, origin, laser)
    if align.field is None:
        return None, 'no occupied map evidence'
    w, h, res, ox, oy, data = grid
    cells = np.asarray(data).reshape(h, w)
    indices = [i for i, r in enumerate(scan.ranges) if r is not None
               and math.isfinite(r) and scan.range_min < r < min(scan.range_max, 8.)-.001]
    if len(indices) < 30 or scan.angle_increment <= 0:
        return None, 'insufficient scan evidence'
    indices = np.array(indices)[np.linspace(0, len(indices)-1, min(120, len(indices))).astype(int)]
    angles = scan.angle_min + indices*scan.angle_increment
    if angles[-1]-angles[0] < math.radians(60):
        return None, 'insufficient angular evidence'
    ranges = np.asarray(scan.ranges)[indices]
    lx, ly, la = laser
    bx, by = lx+ranges*np.cos(angles+la), ly+ranges*np.sin(angles+la)

    # Score all candidate translations for one heading together. The largest
    # temporary array is 121 translations by 120 laser endpoints.
    def layer(cx, cy, yaw, offsets):
        dx, dy = np.meshgrid(offsets, offsets)
        xs, ys = cx+dx.ravel(), cy+dy.ravel()
        c, s = math.cos(yaw), math.sin(yaw)
        gx = np.floor((xs[:, None]+c*bx-s*by-ox)/res).astype(int)
        gy = np.floor((ys[:, None]+s*bx+c*by-oy)/res).astype(int)
        valid = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h)
        gx, gy = np.clip(gx, 0, w-1), np.clip(gy, 0, h-1)
        valid &= cells[gy, gx] >= 0
        dist = np.where(valid, align.field[gy, gx], 2.)
        scores = np.exp(-.5*(dist/.12)**2).mean(axis=1)
        fractions = (dist <= .25).mean(axis=1)
        ix, iy = np.floor((xs-ox)/res).astype(int), np.floor((ys-oy)/res).astype(int)
        inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        centre = cells[np.clip(iy, 0, h-1), np.clip(ix, 0, w-1)]
        yaw = math.atan2(math.sin(yaw), math.cos(yaw))
        return [(float(scores[i]), float(fractions[i]), (float(xs[i]), float(ys[i]), yaw))
                for i in np.flatnonzero(inside & (centre >= 0) & (centre <= 25))]

    def distinct(a, b):
        angle = math.atan2(math.sin(a[2]-b[2]), math.cos(a[2]-b[2]))
        return math.hypot(a[0]-b[0], a[1]-b[1]) > .40 or abs(angle) > .35

    candidates = []
    translations = np.linspace(-.75, .75, 11)
    for da in np.linspace(-math.pi, math.pi, 48, endpoint=False):
        if cancelled():
            return None, 'cancelled'
        candidates.extend(layer(origin['x'], origin['y'], origin['yaw']+da, translations))
    if not candidates:
        return None, 'no known-free local seed'
    # Refine competing hypotheses as well as the winner before testing ambiguity.
    leaders = []
    for candidate in sorted(candidates, key=lambda item: item[0], reverse=True):
        if all(distinct(candidate[2], previous[2]) for previous in leaders):
            leaders.append(candidate)
            if len(leaders) == 3:
                break
    for _, _, (cx, cy, yaw) in leaders:
        for da in np.linspace(-math.pi/24, math.pi/24, 7):
            if cancelled():
                return None, 'cancelled'
            candidates.extend(layer(cx, cy, yaw+da, np.linspace(-.10, .10, 5)))
    value, fraction, p = max(candidates, key=lambda item: item[0])
    if abs(p[0]-origin['x']) >= .65 or abs(p[1]-origin['y']) >= .65:
        return None, 'peak at search boundary; use global localization'
    rivals = [c[0] for c in candidates if distinct(c[2], p)]
    gap = value-max(rivals, default=-1.)
    detail = 'local match=%.0f%% likelihood=%.3f separation=%.3f' % (fraction*100, value, gap)
    if fraction < .70 or value < .55 or gap < .04:
        return None, detail + ' (weak or ambiguous)'
    return dict(zip(('x', 'y', 'yaw'), p)), detail
