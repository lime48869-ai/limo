#!/usr/bin/env python3
"""Metric entrance policy shared by all automatic forward commands.

Unknown boundaries are not invented walls. Width estimates are conservative
grid estimates, not a measurement of the real doorway with millimetre accuracy.
"""
import math
import time
import numpy as np


def planned_opening_mask(values, resolution, minimum=.40):
    """Known-free centres outside measured sub-minimum grid-axis passages.

    The span between two occupied cell faces is the number of free cells
    times the resolution. Unknown space or a soft cost cannot close a pair.
    Scan in strips to bound temporary integer arrays on the Jetson Nano.
    This coarse check supplements footprint checks and the live angular gate.
    """
    free = (values >= 0) & (values <= 25)
    allowed = free.copy()
    for lines, known, result in ((values, free, allowed),
                                 (values.T, free.T, allowed.T)):
        width = lines.shape[1]
        if not width:
            continue
        indices = np.arange(width, dtype=np.int32)
        rows = max(1, 65536 // width)
        for start in range(0, len(lines), rows):
            section = slice(start, start + rows)
            boundary = ~known[section]
            left = np.maximum.accumulate(np.where(boundary, indices, -1), axis=1)
            right = np.minimum.accumulate(np.where(boundary, indices, width)[:, ::-1], axis=1)[:, ::-1]
            narrow = (left >= 0) & (right < width) & ((right - left - 1) * resolution < minimum - 1e-8)
            walls = lines[section] >= 65
            row_idx = np.arange(walls.shape[0], dtype=np.int32)[:, None]
            narrow &= walls[row_idx, left.clip(0, width-1)]
            narrow &= walls[row_idx, right.clip(0, width-1)]
            result[section] &= ~narrow
    return allowed


def _sample(grid, x, y):
    w, h, res, ox, oy, cells = grid
    gx = np.floor((x-ox)/res).astype(int)
    gy = np.floor((y-oy)/res).astype(int)
    valid = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h)
    return np.where(valid, cells[np.clip(gy, 0, h-1)*w + np.clip(gx, 0, w-1)], -1)


def opening_width(grid, x, y, yaw=0., open_bound=False, local_grid=None):
    grid = grid[:5]+(np.asarray(grid[5]),)
    res = grid[2]
    centre = _sample(grid, x, y)
    if local_grid is not None:
        res = min(res, local_grid[2])
        local_centre = _sample(local_grid, x, y)
        if local_centre == 100:
            return 0.
        if centre < 0 and local_centre < 0:
            return None
    elif centre < 0:
        return None
    if centre >= 65:
        return 0.
    # Dense axes plus the exact cross-heading avoid the old 22.5-degree blind
    # spot between four fixed axes. Vectorized rays are bounded to 60cm/side.
    angles = np.r_[np.arange(18)*math.pi/18., yaw+math.pi/2.]
    step = res/4.
    distances = np.arange(1, int(math.ceil(.6/step))+1)*step
    signed = np.array([-1., 1.])[None, :, None]*distances[None, None, :]
    xs = x+np.cos(angles)[:, None, None]*signed
    ys = y+np.sin(angles)[:, None, None]*signed
    samples = _sample(grid, xs, ys)
    if local_grid is not None:
        # Both grids use map coordinates, but the rolling grid has its own
        # origin/resolution. Only positive lethal evidence can tighten width.
        local = _sample(local_grid, xs, ys)
        samples = np.where((samples < 0) & (local >= 0), local, samples)
        samples = np.where(local == 100, 100, samples)
    terminal = (samples < 0) | (samples >= 65)
    index = np.argmax(terminal, axis=2)
    hit = samples[np.arange(len(angles))[:, None], np.arange(2)[None, :], index]
    walls = terminal.any(axis=2) & (hit >= 65)
    widths = distances[index].sum(axis=1)-step
    paired = walls.all(axis=1)
    if paired.any():
        return float(np.min(widths[paired]))
    if open_bound:
        # The final ray pair is across the vehicle. Use only its contiguous
        # observed free span, excluding the first unknown or occupied sample.
        free = np.where(terminal[-1].any(axis=1), index[-1]*step, distances[-1])
        if free.sum() > .50+1e-8:
            return float(free.sum())
    return float('inf')


def forward_policy(grid, pose, local_grid=None):
    """Check centre and forward swept approach BEFORE entering the doorway."""
    # Convert once per policy evaluation, not once for every sampled point.
    grid = grid[:5]+(np.asarray(grid[5]),)
    widths = []
    centre_known = False
    resolution = grid[2] if local_grid is None else min(grid[2], local_grid[2])
    for d in np.linspace(0., .35, int(math.ceil(.35/min(.025, resolution/2.)))+1):
        width = opening_width(grid, pose[0]+d*math.cos(pose[2]), pose[1]+d*math.sin(pose[2]),
                              pose[2], open_bound=d == 0., local_grid=local_grid)
        if d == 0.:
            centre_known = width is not None and math.isfinite(width)
        if width is not None:
            widths.append(width)
    width = min(widths, default=float('inf'))
    if width < .40-1e-8:
        return 'blocked', width
    if width <= .50+1e-8:
        return 'cautious', width
    return 'normal', width if centre_known else float('inf')


class EntryMonitor:
    def __init__(self):
        self.grid = None
        self.tf = {}
        self.local = None
        self.map_received = None
        self.map_stamp = None
        self.escape_grid = None
        self._policy_cache = None

    def map_cb(self, msg):
        i = msg.info
        q = i.origin.orientation
        if (msg.header.frame_id.lstrip('/') != 'map' or i.width <= 0 or i.height <= 0
                or i.width*i.height > 2000000 or i.width*i.height != len(msg.data)
                or not all(math.isfinite(v) for v in (i.origin.position.x,i.origin.position.y,q.x,q.y,q.z,q.w))
                or abs(abs(q.w)-1.) > 1e-6
                or not .01 <= i.resolution <= 1. or abs(q.x)+abs(q.y)+abs(q.z) > 1e-6):
            self.grid = self.escape_grid = None
            return
        data = np.asarray(msg.data)
        if (not np.all(np.isfinite(data)) or np.any((data < -1) | (data > 100))
                or np.any(data != np.floor(data))):
            self.grid = self.escape_grid = None
            return
        self.grid = (i.width, i.height, i.resolution, i.origin.position.x, i.origin.position.y,
                     np.asarray(msg.data, dtype=np.int16))
        self.escape_grid = self.grid
        self.map_received = time.monotonic()

    def tf_cb(self, msg, now):
        for tr in msg.transforms:
            self.tf[tr.child_frame_id.lstrip('/')] = (tr, now)

    def pose(self, now, ros_now):
        from simple_tf import TFGraph
        graph = TFGraph()
        for child, (tr, received) in self.tf.copy().items():
            if not 0 <= now-received <= 1. or not -1. <= ros_now-tr.header.stamp.to_sec() <= 1.:
                continue
            t, q = tr.transform.translation, tr.transform.rotation
            graph.set_edge(tr.header.frame_id.lstrip('/'), child, (t.x,t.y,t.z), (q.x,q.y,q.z,q.w))
        try:
            t, q = graph.lookup('map','base_link')
        except Exception:
            return None
        yaw = math.atan2(2*(q[3]*q[2]+q[0]*q[1]), 1-2*(q[1]**2+q[2]**2))
        if not all(math.isfinite(v) for v in (t[0],t[1],yaw)):
            return None
        return t[0],t[1],yaw

    def evaluate(self, now, ros_now):
        grid = self.grid
        p = self.pose(now, ros_now)
        if grid is None or p is None:
            return 'unavailable', None
        local = self._fresh_local(now, ros_now, 1.5)
        local_grid = local.escape_grid if local is not None else None
        cached = self._policy_cache
        if (cached is not None and cached[0] is grid and cached[4] is local_grid and 0 <= now-cached[2] <= .20
                and math.hypot(p[0]-cached[1][0], p[1]-cached[1][1]) < .01
                and abs(math.atan2(math.sin(p[2]-cached[1][2]), math.cos(p[2]-cached[1][2]))) < .02):
            return cached[3]
        result = forward_policy(grid, p)
        if result[0] != 'blocked' and local_grid is not None and np.any(local_grid[5] == 100):
            # A rolling costmap can treat unobserved space as free. Its positive
            # obstacles may restrict travel, but its empty area cannot certify
            # exit from a remembered passage or weaken the saved-map decision.
            live = forward_policy(grid, p, local_grid)
            if live[0] == 'blocked' or (live[0] == 'cautious' and live[1] < result[1]):
                result = live
        self._policy_cache = (grid, p, now, result, local_grid)
        return result

    def local_cb(self, msg):
        local = EntryMonitor()
        local.map_cb(msg)
        local.map_stamp = msg.header.stamp.to_sec()
        if local.escape_grid is not None:
            # ROS costmap publisher: 1..98 soft cost, 99 inscribed, 100 lethal.
            # Geometry is checked with the full polygon, so do not inflate twice.
            g = local.escape_grid
            costs = np.asarray(g[5])
            local.escape_grid = g[:5]+(np.where(costs < 0,-1,np.where(costs == 100,100,0)),)
        self.local = local

    def _fresh_local(self, now, ros_now, max_age):
        local = self.local
        if local is None or local.map_received is None or not 0 <= now-local.map_received <= max_age:
            return None
        if local.map_stamp is not None and not -.05 <= ros_now-local.map_stamp <= max_age:
            return None
        return local

    def local_snapshot(self, now, ros_now, max_age=1.5):
        local = self._fresh_local(now, ros_now, max_age)
        if local is None:
            return None
        local.tf = self.tf
        return local.escape_snapshot(now, ros_now)


    def escape_snapshot(self, now, ros_now):
        # A fresh local costmap checks changed obstacles, while the saved map
        # supplies known-space evidence (local track_unknown_space is false).
        saved_grid = self.grid
        if saved_grid is not None:
            snapshot = self.local_snapshot(now, ros_now, max_age=3.)
            if snapshot is not None:
                g, p = snapshot
                w,h,res,ox,oy,data = g
                sw,sh,sr,sx,sy,sd = saved_grid
                yy,xx = np.indices((h,w))
                gx = np.floor((ox+(xx+.5)*res-sx)/sr).astype(int)
                gy = np.floor((oy+(yy+.5)*res-sy)/sr).astype(int)
                valid = (gx>=0)&(gx<sw)&(gy>=0)&(gy<sh)
                saved = np.asarray(sd)[np.clip(gy,0,sh-1)*sw+np.clip(gx,0,sw-1)]
                known = valid & (saved>=0)&(saved<=25)
                return g[:5]+(np.where(known.ravel(),data,-1),), p

        # Mapping publishes a new grid every second. A cached static map alone
        # must not authorize backing into an unseen changed area minutes later.
        if self.escape_grid is None or self.map_received is None or not 0 <= now-self.map_received <= 3.:
            return None
        p = self.pose(now, ros_now)
        return None if p is None else (self.escape_grid, p)

