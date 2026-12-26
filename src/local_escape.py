#!/usr/bin/env python3
"""Small, bounded escape motions checked against known free map cells.

No command creates free space. Unknown cells fail. Caller also enforces fresh
map/TF/health, live rear-obstacle veto, distance budget and stop priority.
"""
import math
import numpy as np


def integrate(pose, v, w, t):
    x, y, a = pose
    b = a+w*t
    if abs(w) < 1e-8:
        return x+v*t*math.cos(a), y+v*t*math.sin(a), b
    return x+v/w*(math.sin(b)-math.sin(a)), y-v/w*(math.cos(b)-math.cos(a)), b


def body_clear(grid, pose, occupied_only=False):
    """Rectangle/cell intersection via all four separating axes (5mm padding)."""
    width, height, res, ox, oy, data = grid
    x, y, a = pose
    c, s = math.cos(a), math.sin(a)
    hx, hy = .165, .130
    ex, ey = abs(c)*hx+abs(s)*hy, abs(s)*hx+abs(c)*hy
    x0, x1 = math.floor((x-ex-ox)/res), math.floor((x+ex-ox)/res)
    y0, y1 = math.floor((y-ey-oy)/res), math.floor((y+ey-oy)/res)
    if x0 < 0 or y0 < 0 or x1 >= width or y1 >= height:
        if not occupied_only:
            return False
        x0, x1 = max(0, x0), min(width-1, x1)
        y0, y1 = max(0, y0), min(height-1, y1)
    gx, gy = np.meshgrid(np.arange(x0, x1+1), np.arange(y0, y1+1))
    dx, dy = ox+(gx+.5)*res-x, oy+(gy+.5)*res-y
    half = res/2.
    overlap = ((np.abs(dx) <= ex+half) & (np.abs(dy) <= ey+half)
               & (np.abs(c*dx+s*dy) <= hx+half*(abs(c)+abs(s)))
               & (np.abs(-s*dx+c*dy) <= hy+half*(abs(c)+abs(s))))
    values = np.asarray(data)[(gy*width+gx)[overlap]]
    if occupied_only:
        return not np.any(values >= 65)
    return bool(len(values) and np.all((values >= 0) & (values <= 25)))


def trajectory_clear(grid, pose, v, w, horizon=.6):
    if not all(math.isfinite(q) for q in tuple(pose)+(v, w, horizon)):
        return False
    if not -.04-1e-9 <= v <= 0. or abs(w) > .2+1e-9 or not 0 < horizon <= 3.:
        return False
    grid = tuple(grid[:5])+(np.asarray(grid[5]),)
    # <=2mm boundary motion between checks; padding covers that sampling gap.
    count = max(2, int(math.ceil((abs(v)+.22*abs(w))*horizon/.002))+1)
    return all(body_clear(grid, integrate(pose, v, w, float(t)))
               for t in np.linspace(0., horizon, count))


def trajectory_hits_occupied(grid, pose, v, w):
    """Veto a live obstacle. Only the normal clearance check grants permission."""
    width, height, res, ox, oy, cells = grid
    x, y, _ = pose
    horizon = .6
    reach = .22+abs(v)*horizon
    x0 = max(0, math.floor((x-reach-ox)/res))
    x1 = min(width, math.floor((x+reach-ox)/res)+1)
    y0 = max(0, math.floor((y-reach-oy)/res))
    y1 = min(height, math.floor((y+reach-oy)/res)+1)
    if x1 <= x0 or y1 <= y0 or not np.any(np.asarray(cells).reshape(height, width)[y0:y1, x0:x1] >= 65):
        return False
    count = max(2, int(math.ceil((abs(v)+.22*abs(w))*horizon/.002))+1)
    return any(not body_clear(grid, integrate(pose, v, w, float(t)), occupied_only=True)
               for t in np.linspace(0., horizon, count))


def turn_choice(grid, pose, preferred=1):
    """Sample both rotation trajectories; score useful known-free exit distance.

    DWA-style rollout and ranking, not a full DWA planner replacement.
    Commands remain bounded rotations and are rechecked by the velocity gate.
    """
    candidates = []
    for sign in (preferred, -preferred):
        w = sign*.2
        if not trajectory_clear(grid, pose, 0., w, 3.):continue
        end = integrate(pose,0.,w,3.)
        distance = 0.
        for step in range(1,17):
            d = step*.05
            q = (end[0]+d*math.cos(end[2]),end[1]+d*math.sin(end[2]),end[2])
            from entry_policy import forward_policy
            if not body_clear(grid,q) or forward_policy(grid,q)[0] == 'blocked':break
            distance = d
        candidates.append((distance, sign == preferred, w))
    return max(candidates)[2] if candidates else 0.
