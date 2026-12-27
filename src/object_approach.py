#!/usr/bin/env python3
"""Known-free object approach goals. ROS independent; live collision checking stays in move_base."""
import math
from collections import deque
import numpy as np
from entry_policy import planned_opening_mask
from cruise_planner import CruisePlanner


def _obstacle_distance_m(free, res):
    """Euclidean distance (meters) from each free cell to nearest non-free cell."""
    try:
        from scipy.ndimage import distance_transform_edt
        return distance_transform_edt(free) * float(res)
    except Exception:
        # Pure-NumPy multi-source BFS fallback when SciPy is unavailable in minimal mocks.
        h, w = free.shape
        dist = np.full((h, w), -1, dtype=np.int32)
        ys, xs = np.nonzero(~free)
        dist[ys, xs] = 0
        q = deque(zip(xs.tolist(), ys.tolist()))
        while q:
            x, y = q.popleft()
            nd = dist[y, x] + 1
            for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if 0 <= nx < w and 0 <= ny < h and dist[ny, nx] < 0:
                    dist[ny, nx] = nd
                    q.append((nx, ny))
        return np.maximum(0, dist).astype(np.float64) * float(res)


def approach_goals(grid, pose, target, preferred=1., limit=3, diagnostics=None, observer=None,
                   exclude=None):
    diag = diagnostics if diagnostics is not None else {}
    diag.clear()
    diag.update(reason='invalid_grid', reachable=0, ring_candidates=0, footprint_rejected=0, visibility_rejected=0)
    if grid is None:
        return []
    w, h, res, ox, oy, data = grid
    tx, ty = target
    if (w <= 0 or h <= 0 or w*h > 2000000 or len(data) != w*h or
            not all(math.isfinite(v) for v in (res, ox, oy, tx, ty, preferred,
                                               pose['x'], pose['y'], pose.get('yaw', 0.))) or
            not .01 <= res <= 1. or preferred <= 0):
        return []
    values = np.asarray(data).reshape(h, w)
    free = (values >= 0) & (values <= 25)
    # Connectivity clearance uses vehicle half width; goals check oriented rectangle.
    radius = .145 + res / math.sqrt(2.)
    r = int(math.ceil(radius/res))
    pad = np.pad(free, r, mode='constant', constant_values=False)
    safe = planned_opening_mask(values, res)
    for dy in range(-r, r+1):
        for dx in range(-r, r+1):
            if math.hypot(dx, dy)*res <= radius:
                safe &= pad[r+dy:r+dy+h, r+dx:r+dx+w]
    sx, sy = int(math.floor((pose['x']-ox)/res)), int(math.floor((pose['y']-oy)/res))
    diag.update(pose=dict(pose), target=list(target), map_bounds=[ox,oy,ox+w*res,oy+h*res], start_cell=[sx,sy])
    if not (0 <= sx < w and 0 <= sy < h):
        diag['reason']='pose_outside_map'
        return []
    diag['start_occupancy']=int(values[sy,sx])
    if not safe[sy,sx]:
        diag['reason']='start_clearance_blocked'
        return []
    distance = np.full((h, w), -1, dtype=np.int32)
    distance[sy, sx] = 0
    queue = deque([(sx, sy)])
    while queue:
        x, y = queue.popleft()
        for nx, ny in ((x-1,y), (x+1,y), (x,y-1), (x,y+1)):
            if 0 <= nx < w and 0 <= ny < h and safe[ny,nx] and distance[ny,nx] < 0:
                distance[ny,nx] = distance[y,x] + 1
                queue.append((nx,ny))
    ys, xs = np.nonzero(distance >= 0)
    wx, wy = ox+(xs+.5)*res, oy+(ys+.5)*res
    d = np.hypot(wx-tx, wy-ty)
    diag['reachable']=len(xs)
    eligible = (d >= .40) & (d <= max(1.4, preferred+.4))
    diag['ring_candidates']=int(np.count_nonzero(eligible))
    obs_dist = _obstacle_distance_m(free, res)
    # Strongly prefer viewpoints with comfortable clearance (>=0.38m) outside move_base's
    # inflation rim so global planning avoids ABORTED on wall-hugging cells.
    clearance_pen = 2.8 * np.maximum(0.0, 0.38 - obs_dist[ys, xs])
    score = distance[ys,xs]*res + 1.5*np.abs(d-preferred) + clearance_pen
    # Use the known viewing side only as a bounded preference; an unreachable
    # or occluded historical viewpoint can never override the checks below.
    if observer is not None:
        dx, dy = observer[0]-tx, observer[1]-ty
        norm = math.hypot(dx, dy)
        if norm >= .10 and math.isfinite(norm):
            cosine = ((wx-tx)*dx+(wy-ty)*dy)/(np.maximum(d, .001)*norm)
            score += .175*(1.-np.clip(cosine, -1., 1.))
    score[~eligible] = np.inf
    excluded = list(exclude or ())
    out = []
    for i in np.argsort(score, kind='mergesort'):
        if not math.isfinite(float(score[i])) or len(out) >= limit:
            break
        x, y = float(wx[i]), float(wy[i])
        if any(math.hypot(x-q[0], y-q[1]) < .45 for q in out):
            continue
        if any(math.hypot(x-ex[0], y-ex[1]) < .45 for ex in excluded):
            continue
        yaw = math.atan2(ty-y, tx-x)
        if not CruisePlanner.footprint_clear(free,res,ox,oy,x,y,yaw):
            diag['footprint_rejected']+=1
            continue
        # A wall between the stand-off point and target is not a viewing position.
        # The final .25m may be occupied by the target surface itself.
        length = float(d[i])
        visible = True
        for along in np.arange(0., max(0., length-.25), res*.5):
            px, py = x+along*math.cos(yaw), y+along*math.sin(yaw)
            gx, gy = int(math.floor((px-ox)/res)), int(math.floor((py-oy)/res))
            if not (0 <= gx < w and 0 <= gy < h and free[gy,gx]):
                visible = False
                break
        if visible:
            out.append((x,y,yaw))
        else:
            diag['visibility_rejected']+=1
    diag['reason']='ok' if out else ('no_reachable_target_ring' if not diag['ring_candidates'] else 'no_clear_view')
    diag['accepted']=len(out)
    return out
