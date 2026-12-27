#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bounded known-free patrol planning, independent of ROS (numpy only).

OccupancyGrid order is authoritative. Unknown cells and the map boundary are
obstacles. Connectivity uses the inscribed width, goals use the oriented body.
Connectivity is a candidate search, not a collision-free trajectory: move_base
must still check the swept polygon and live obstacles on each leg.
"""
import math
from collections import deque

import numpy as np
from entry_policy import planned_opening_mask


class CruisePlanner(object):
    def __init__(self, radius=0.15, spacing=0.70, min_travel=0.40):
        if not all(math.isfinite(v) and v > 0 for v in (radius, spacing, min_travel)):
            raise ValueError('巡航几何参数必须为有限正数')
        self.radius, self.spacing, self.min_travel = radius, spacing, min_travel

    @staticmethod
    def footprint_clear(free, res, ox, oy, x, y, yaw):
        """Conservative rectangle/cell overlap, body .32 x .25 plus .02m.

        A cell that overlaps the rectangle must be known free. Testing the
        projections on body axes over-approximates overlaps at rotated corners.
        Out-of-map cells are occupied. Never substitute a snapped start pose.
        """
        c, s = math.cos(yaw), math.sin(yaw)
        half_l, half_w = .18, .145
        cell_extent = .5 * res * (abs(c) + abs(s))
        reach = math.hypot(half_l, half_w) + res
        x0, x1 = int(math.floor((x-reach-ox)/res)), int(math.floor((x+reach-ox)/res))
        y0, y1 = int(math.floor((y-reach-oy)/res)), int(math.floor((y+reach-oy)/res))
        for gy in range(y0, y1+1):
            for gx in range(x0, x1+1):
                dx, dy = ox+(gx+.5)*res-x, oy+(gy+.5)*res-y
                if (abs(c*dx+s*dy) < half_l+cell_extent-1e-9
                        and abs(-s*dx+c*dy) < half_w+cell_extent-1e-9):
                    if not (0 <= gy < free.shape[0] and 0 <= gx < free.shape[1] and free[gy, gx]):
                        return False
        return True

    def next_point(self, grid, pose, excluded=(), coverage=None, coverage_clearance=0.0):
        """Return (point or None, diagnostic); choose new coverage at low travel cost.

        Excluded contains caller-selected cooldown points. Successful points
        remain eligible for a second pass when a coverage ledger is supplied. BFS is four-connected and
        cannot cut diagonally across an obstacle corner.
        """
        w, h, res, ox, oy, data = grid
        if (w <= 0 or h <= 0 or w * h > 2000000 or len(data) != w * h
                or not all(math.isfinite(v) for v in (res, ox, oy, pose['x'], pose['y'], pose.get('yaw', 0.)))
                or res < 0.01 or res > 1.0):
            raise ValueError('巡航地图尺寸、分辨率或位姿无效')
        values = np.asarray(data)
        if (not np.all(np.isfinite(values)) or np.any(values != np.floor(values))
                or np.any((values < -1) | (values > 100))):
            raise ValueError('巡航只接受 ROS OccupancyGrid [-1,100]')
        free = ((values >= 0) & (values <= 25)).reshape(h, w)
        # Include half a cell diagonal: cells are areas, not point obstacles.
        radius = self.radius + res / math.sqrt(2)
        r = int(math.ceil(radius / res))
        if r > 100:
            raise ValueError('巡航净空半径过大')
        padded = np.pad(free, r, mode='constant', constant_values=False)
        safe = planned_opening_mask(values.reshape(h, w), res)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if math.hypot(dx, dy) * res <= radius:
                    safe &= padded[r + dy:r + dy + h, r + dx:r + dx + w]
        sx = int(math.floor((pose['x'] - ox) / res))
        sy = int(math.floor((pose['y'] - oy) / res))
        if not (0 <= sx < w and 0 <= sy < h and safe[sy, sx]
                and self.footprint_clear(free, res, ox, oy, pose['x'], pose['y'], pose.get('yaw', 0.))):
            return None, '当前位姿不在有足够车体净空的已知空地；请移至开阔处并检查定位'
        distance = np.full((h, w), -1, dtype=np.int32)
        distance[sy, sx] = 0
        queue = deque([(sx, sy)])
        while queue:
            x, y = queue.popleft()
            for nx, ny in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
                if 0 <= nx < w and 0 <= ny < h and safe[ny, nx] and distance[ny, nx] < 0:
                    distance[ny, nx] = distance[y, x] + 1
                    queue.append((nx, ny))
        if coverage is not None:
            cov_mask = distance >= 0
            min_cells = 1
            if coverage_clearance and coverage_clearance > radius:
                cr = int(math.ceil(float(coverage_clearance) / res))
                if cr <= 100:
                    cpad = np.pad(free, cr, mode='constant', constant_values=False)
                    clear = free.copy()
                    for dy in range(-cr, cr + 1):
                        for dx in range(-cr, cr + 1):
                            if math.hypot(dx, dy) * res <= float(coverage_clearance):
                                clear &= cpad[cr + dy:cr + dy + h, cr + dx:cr + dx + w]
                    eroded = cov_mask & clear
                    if np.any(eroded):
                        cov_mask = eroded
                        bin_cells = (float(coverage.size) / res) ** 2
                        min_cells = max(1, int(math.ceil(0.30 * bin_cells)))
            ay, ax = np.nonzero(cov_mask)
            coverage.register(ox+(ax+.5)*res, oy+(ay+.5)*res, min_cells=min_cells)
            if coverage.stats()['complete']:return None, '全部已发现区域已独立经过两遍'
        goal_mask = distance * res >= self.min_travel
        if coverage is not None and coverage_clearance and coverage_clearance > radius:
            cov_goal_mask = goal_mask & cov_mask
            if np.any(cov_goal_mask):
                goal_mask = cov_goal_mask
        ys, xs = np.nonzero(goal_mask)
        if not len(xs):
            return None, '连通空地过小，没有足够距离的巡航点'
        wx, wy = ox + (xs + .5) * res, oy + (ys + .5) * res
        novelty = np.full(len(xs), self.spacing * 2)
        for p in excluded:
            novelty = np.minimum(novelty, np.hypot(wx - p['x'], wy - p['y']))
        eligible = novelty >= self.spacing
        if coverage is not None:
            eligible &= np.array([coverage.key(x,y)!=coverage.current for x,y in zip(wx,wy)])
            if coverage_clearance and coverage_clearance > radius and coverage.required:
                req_mask = np.array([coverage.key(x, y) in coverage.required for x, y in zip(wx, wy)])
                if np.any(eligible & req_mask):
                    eligible &= req_mask
        if not np.any(eligible):
            return None, '本轮可达空地区域已访问或已跳过'
        # Prefer coverage with a capped travel penalty, rather than repeatedly
        # choosing the nearest cell or crossing the room on every iteration.
        score = np.minimum(novelty, 2 * self.spacing) - .25 * distance[ys, xs] * res
        if coverage is not None:
            interior = np.minimum.reduce((wx % coverage.size, wy % coverage.size,
                coverage.size-wx % coverage.size, coverage.size-wy % coverage.size))
            score += 2.0 * interior
            score -= np.array([coverage.counts.get(coverage.key(x,y),0)*10.
                               for x,y in zip(wx,wy)])
        score[~eligible] = -np.inf
        # Bound oriented checks on the Nano; no full SE(2) search here.
        for index in np.argsort(-score, kind='mergesort')[:256]:
            if not eligible[index]:
                break
            x, y = float(wx[index]), float(wy[index])
            direction = math.atan2(y-pose['y'], x-pose['x'])
            for yaw in (direction, pose.get('yaw', 0.), 0., math.pi/2, math.pi, -math.pi/2):
                if self.footprint_clear(free, res, ox, oy, x, y, yaw):
                    return {'x': x, 'y': y, 'yaw': yaw,
                            'path_distance': float(distance[ys[index], xs[index]]) * res}, 'ok'
        return None, '候选巡航点无可容纳车体的朝向；本轮跳过'
