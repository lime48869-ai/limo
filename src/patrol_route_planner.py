#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Risk-aware visibility set-cover + 2-opt TSP patrol planner (pure NumPy, ROS-free).

Designed for low-cost home-guard mobile robots operating on 2D occupancy grids
and semantic maps:
  1. Computes clearance-safe reachable free space from the robot's current pose
     using the same 40/50 cm doorway opening policy and inscribed-body margin
     as CruisePlanner (never cuts through narrow/unknown gaps).
  2. Builds a semantic risk field over reachable space (elevating fire/water
     risk near kitchen appliances and fall/slip risk near bedroom/living/bath
     furniture).
  3. Evaluates candidate vantage points with bounded 2D ray-cast visibility
     (occluded by real map walls/furniture) and runs weighted greedy set-cover
     until target visibility coverage (default 90%) is achieved.
  4. Orders selected vantage points with Nearest-Neighbor + 2-opt TSP from the
     robot's current pose and assigns each waypoint a collision-free oriented
     body yaw facing the highest-risk visible sector.
"""
from collections import deque
import math

import numpy as np

from cruise_planner import CruisePlanner
from entry_policy import planned_opening_mask


# Domestic hazard risk priors by COCO semantic category (weight >= 1.0)
SEMANTIC_RISK_WEIGHTS = {
    'oven': 2.8,
    'microwave': 2.6,
    'refrigerator': 2.4,
    'fridge': 2.4,
    'sink': 2.3,
    'toilet': 2.3,
    'bed': 2.6,
    'couch': 2.4,
    'sofa': 2.4,
    'tv': 1.6,
    'tvmonitor': 1.6,
    'dining table': 1.5,
    'table': 1.4,
    'chair': 1.2,
}

CATEGORY_CN = {
    'refrigerator': u'厨房冰箱区',
    'fridge': u'厨房冰箱区',
    'oven': u'厨房灶具区',
    'microwave': u'厨房电器区',
    'sink': u'水槽区',
    'toilet': u'卫生间区',
    'bed': u'卧室床边区',
    'couch': u'客厅沙发区',
    'sofa': u'客厅沙发区',
    'tv': u'客厅电视区',
    'tvmonitor': u'客厅电视区',
    'dining table': u'餐厅区',
    'chair': u'座椅区',
}


class PatrolRoutePlanner(object):
    """Risk-aware visibility set-cover + 2-opt TSP autonomous patrol planner."""

    def __init__(self, radius=0.18, vis_range_m=2.6, target_coverage=0.90,
                 max_points=12, min_spacing_m=1.15, candidate_stride_m=0.55,
                 num_rays=24, spin_clearance_m=0.30,
                 strategy='submodular_risk', travel_alpha=0.12, seed=0):
        if not all(math.isfinite(v) and v > 0 for v in (
                radius, vis_range_m, target_coverage, min_spacing_m,
                candidate_stride_m, spin_clearance_m)):
            raise ValueError('PatrolRoutePlanner 几何参数必须为有限正数')
        self.radius = float(radius)
        self.vis_range_m = float(vis_range_m)
        self.target_coverage = min(0.99, max(0.30, float(target_coverage)))
        self.max_points = max(1, int(max_points))
        self.min_spacing_m = float(min_spacing_m)
        self.candidate_stride_m = float(candidate_stride_m)
        self.num_rays = max(8, int(num_rays))
        self.spin_clearance_m = float(spin_clearance_m)
        self.strategy = str(strategy or 'submodular_risk').lower().strip()
        self.travel_alpha = max(0.0, min(0.5, float(travel_alpha)))
        self.seed = int(seed)

    @staticmethod
    def _erode_circle(mask, radius_m, res):
        r = int(math.ceil(radius_m / res))
        if r <= 0:
            return mask.copy()
        if r > 100:
            raise ValueError('净空腐蚀半径过大')
        h, w = mask.shape
        padded = np.pad(mask, r, mode='constant', constant_values=False)
        out = mask.copy()
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if math.hypot(dx, dy) * res <= radius_m:
                    out &= padded[r + dy:r + dy + h, r + dx:r + dx + w]
        return out

    @staticmethod
    def _raycast_visible_coarse(occ_or_unk, gx, gy, vis_cells, cos_a, sin_a,
                                coarse_step, ch, cw):
        """Return set of coarse cell indices visible from (gx, gy) without crossing obstacles."""
        h, w = occ_or_unk.shape
        vis = set()
        cr0, cc0 = gy // coarse_step, gx // coarse_step
        if 0 <= cr0 < ch and 0 <= cc0 < cw:
            vis.add(cr0 * cw + cc0)
        for ca, sa in zip(cos_a, sin_a):
            for step in range(1, vis_cells + 1):
                nx = int(round(gx + ca * step))
                ny = int(round(gy + sa * step))
                if not (0 <= nx < w and 0 <= ny < h):
                    break
                if occ_or_unk[ny, nx]:
                    break
                cr, cc = ny // coarse_step, nx // coarse_step
                if 0 <= cr < ch and 0 <= cc < cw:
                    vis.add(cr * cw + cc)
        return vis

    @staticmethod
    def _solve_2opt_tsp(start_xy, points):
        """Open-path TSP (nearest-neighbor + 2-opt) anchored at start_xy."""
        n = len(points)
        if n <= 1:
            return list(points)

        def dist(a, b):
            return math.hypot(a[0] - b[0], a[1] - b[1])

        coords = [(p['x'], p['y']) for p in points]
        # Nearest-neighbor initialization from start_xy
        unused = list(range(n))
        order = []
        cur = start_xy
        while unused:
            best_i = min(unused, key=lambda idx: dist(cur, coords[idx]))
            order.append(best_i)
            unused.remove(best_i)
            cur = coords[best_i]

        def route_len(seq):
            total = dist(start_xy, coords[seq[0]])
            for k in range(len(seq) - 1):
                total += dist(coords[seq[k]], coords[seq[k + 1]])
            return total

        # 2-opt improvement (keep start_xy fixed before order[0])
        improved = True
        passes = 0
        while improved and passes < 30:
            improved = False
            passes += 1
            best_len = route_len(order)
            for i in range(n - 1):
                for j in range(i + 1, n):
                    cand = order[:i] + list(reversed(order[i:j + 1])) + order[j + 1:]
                    cand_len = route_len(cand)
                    if cand_len + 1e-4 < best_len:
                        order = cand
                        best_len = cand_len
                        improved = True
                        break
                if improved:
                    break
        return [points[idx] for idx in order]

    def plan_route(self, grid, pose, semantic_objects=()):
        """Compute risk-aware visibility set-cover + 2-opt TSP patrol route.

        Returns (route_list, meta_dict, reason).
        Each waypoint in route_list has:
          x, y, yaw, label, risk_score, spin_safe, coverage_gain_pct
        """
        w, h, res, ox, oy, data = grid
        if (w <= 0 or h <= 0 or w * h > 2000000 or len(data) != w * h
                or not all(math.isfinite(v) for v in (
                    res, ox, oy, pose['x'], pose['y'], pose.get('yaw', 0.0)))
                or res < 0.01 or res > 1.0):
            raise ValueError('巡检地图尺寸、分辨率或位姿无效')
        values = np.asarray(data)
        if (not np.all(np.isfinite(values)) or np.any(values != np.floor(values))
                or np.any((values < -1) | (values > 100))):
            raise ValueError('巡检规划只接受 ROS OccupancyGrid [-1,100]')

        grid2d = values.reshape(h, w)
        free = (grid2d >= 0) & (grid2d <= 25)
        occ_or_unk = ~free

        eff_radius = self.radius + res / math.sqrt(2.0)
        safe = planned_opening_mask(grid2d, res) & self._erode_circle(free, eff_radius, res)
        spin_mask = self._erode_circle(free, self.spin_clearance_m, res)

        sx = int(math.floor((pose['x'] - ox) / res))
        sy = int(math.floor((pose['y'] - oy) / res))
        if not (0 <= sx < w and 0 <= sy < h):
            return [], {}, '当前位姿超出地图边界'

        # Snap BFS seed slightly if pose is on a tight border cell, but never
        # relax footprint safety of selected patrol waypoints.
        if not safe[sy, sx]:
            found_seed = None
            for rad in range(1, int(math.ceil(0.35 / res)) + 1):
                for dy in range(-rad, rad + 1):
                    for dx in range(-rad, rad + 1):
                        nx, ny = sx + dx, sy + dy
                        if 0 <= nx < w and 0 <= ny < h and safe[ny, nx]:
                            found_seed = (nx, ny)
                            break
                    if found_seed:
                        break
                if found_seed:
                    break
            if found_seed is None:
                return [], {}, '当前位姿周围无安全连通空地'
            sx, sy = found_seed

        # 4-connected BFS reachability on clearance-safe free space
        dist_grid = np.full((h, w), -1, dtype=np.int32)
        dist_grid[sy, sx] = 0
        q = deque([(sx, sy)])
        while q:
            cx, cy = q.popleft()
            d_next = dist_grid[cy, cx] + 1
            for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                if 0 <= nx < w and 0 <= ny < h and safe[ny, nx] and dist_grid[ny, nx] < 0:
                    dist_grid[ny, nx] = d_next
                    q.append((nx, ny))

        reachable = dist_grid >= 0
        if int(np.count_nonzero(reachable)) < 8:
            return [], {}, '连通安全巡检区域过小'

        # Build coarse visibility grid (~0.40 m cells) for fast set cover
        coarse_step = max(2, int(round(0.40 / res)))
        ch = (h + coarse_step - 1) // coarse_step
        cw = (w + coarse_step - 1) // coarse_step

        ry, rx = np.nonzero(reachable)
        coarse_reach = set((int(y) // coarse_step) * cw + (int(x) // coarse_step)
                           for y, x in zip(ry, rx))
        if not coarse_reach:
            return [], {}, '无可达巡检栅格'

        # Compute semantic risk weight per coarse reachable cell
        clean_sem = []
        for obj in (semantic_objects or ()):
            if not isinstance(obj, dict):
                continue
            try:
                ox_o, oy_o = float(obj['x']), float(obj['y'])
                cls = str(obj.get('class', obj.get('label', ''))).lower().strip()
                if math.isfinite(ox_o) and math.isfinite(oy_o) and cls:
                    rw = float(SEMANTIC_RISK_WEIGHTS.get(cls, 1.3))
                    clean_sem.append({'class': cls, 'x': ox_o, 'y': oy_o, 'w': rw})
            except (KeyError, TypeError, ValueError):
                continue

        cell_weights = {}
        opt_weights = {}
        total_weight = 0.0
        total_opt_weight = 0.0
        for cid in coarse_reach:
            cr, cc = divmod(cid, cw)
            wx = ox + (cc * coarse_step + 0.5 * coarse_step) * res
            wy = oy + (cr * coarse_step + 0.5 * coarse_step) * res
            w_val = 1.0
            for obj in clean_sem:
                if math.hypot(wx - obj['x'], wy - obj['y']) <= 2.2:
                    if obj['w'] > w_val:
                        w_val = obj['w']
            cell_weights[cid] = w_val
            total_weight += w_val
            w_opt = 1.0 if self.strategy == 'uniform_risk_off' else w_val
            opt_weights[cid] = w_opt
            total_opt_weight += w_opt

        # Sample safe candidate vantage points at candidate_stride_m
        stride_cells = max(2, int(round(self.candidate_stride_m / res)))
        vis_cells = max(4, int(round(self.vis_range_m / res)))
        angles = [2.0 * math.pi * k / self.num_rays for k in range(self.num_rays)]
        cos_a = [math.cos(a) for a in angles]
        sin_a = [math.sin(a) for a in angles]

        candidates = []
        for gy in range(0, h, stride_cells):
            for gx in range(0, w, stride_cells):
                if not reachable[gy, gx]:
                    continue
                wx = ox + (gx + 0.5) * res
                wy = oy + (gy + 0.5) * res
                # Verify at least one collision-free oriented footprint yaw
                valid_yaws = []
                for y_try in (0.0, math.pi / 2.0, math.pi, -math.pi / 2.0,
                              math.pi / 4.0, -math.pi / 4.0, 3.0 * math.pi / 4.0, -3.0 * math.pi / 4.0):
                    if CruisePlanner.footprint_clear(free, res, ox, oy, wx, wy, y_try):
                        valid_yaws.append(y_try)
                if not valid_yaws:
                    continue
                vis = self._raycast_visible_coarse(
                    occ_or_unk, gx, gy, vis_cells, cos_a, sin_a, coarse_step, ch, cw)
                vis &= coarse_reach
                if not vis:
                    continue
                candidates.append({
                    'gx': gx, 'gy': gy, 'x': wx, 'y': wy,
                    'vis': vis,
                    'spin_safe': bool(spin_mask[gy, gx]),
                    'valid_yaws': valid_yaws,
                })

        if not candidates:
            return [], {}, '无满足车体净空的候选巡检观测点'

        # Prefer open vantage points with full 360-degree spin clearance so
        # navigation never wedges into tight chair-leg alcoves when open space exists.
        spin_safe_cands = [c for c in candidates if c['spin_safe']]
        if len(spin_safe_cands) >= min(3, self.max_points):
            candidates = spin_safe_cands

        # Select vantage points according to strategy:
        # - submodular_risk (Ours): Monotone submodular weighted visibility set-cover
        #   with gentle travel-distance normalization + 2-opt TSP.
        # - uniform_grid / lawnmower / random_wp: Classic published patrol baselines
        #   evaluated under the exact same clearance & safety constraints.
        covered = set()
        covered_weight = 0.0
        selected = []
        marginal_gains = []
        strategy = getattr(self, 'strategy', 'submodular_risk')

        def _append_wp(cand_item, new_cells, gain_w):
            near_sem = None
            best_sem_score = -1.0
            for obj in clean_sem:
                d_obj = math.hypot(cand_item['x'] - obj['x'], cand_item['y'] - obj['y'])
                if d_obj <= self.vis_range_m + 0.6:
                    sc = obj['w'] / (0.6 + d_obj)
                    if sc > best_sem_score:
                        best_sem_score = sc
                        near_sem = obj
            if near_sem is not None and strategy == 'submodular_risk':
                des_yaw = math.atan2(near_sem['y'] - cand_item['y'],
                                     near_sem['x'] - cand_item['x'])
                label = CATEGORY_CN.get(near_sem['class'], near_sem['class'])
            elif new_cells:
                avg_x = sum(ox + ((cid % cw) * coarse_step + 0.5 * coarse_step) * res
                            for cid in new_cells) / float(len(new_cells))
                avg_y = sum(oy + ((cid // cw) * coarse_step + 0.5 * coarse_step) * res
                            for cid in new_cells) / float(len(new_cells))
                des_yaw = math.atan2(avg_y - cand_item['y'], avg_x - cand_item['x'])
                label = u'房间巡航点%d' % (len(selected) + 1)
            else:
                des_yaw = 0.0
                label = u'房间巡航点%d' % (len(selected) + 1)
            if CruisePlanner.footprint_clear(free, res, ox, oy,
                                             cand_item['x'], cand_item['y'], des_yaw):
                yaw = des_yaw
            else:
                yaw = min(cand_item['valid_yaws'],
                          key=lambda a: abs(math.atan2(math.sin(a - des_yaw),
                                                       math.cos(a - des_yaw))))
            selected.append({
                'x': round(cand_item['x'], 3),
                'y': round(cand_item['y'], 3),
                'yaw': round(float(yaw), 4),
                'label': label,
                'risk_score': round(gain_w, 2),
                'spin_safe': cand_item['spin_safe'],
                'coverage_gain_pct': round(100.0 * gain_w / max(total_weight, 1e-6), 1),
            })

        if strategy == 'random_wp':
            import random
            rng = random.Random(int(getattr(self, 'seed', 0)))
            pool = list(candidates)
            rng.shuffle(pool)
            for c in pool:
                if len(selected) >= self.max_points:
                    break
                if any(math.hypot(c['x'] - s['x'], c['y'] - s['y']) < self.min_spacing_m
                       for s in selected):
                    continue
                new_cells = c['vis'] - covered
                gain_w = sum(cell_weights[cid] for cid in new_cells)
                covered |= new_cells
                covered_weight += gain_w
                marginal_gains.append(round(100.0 * gain_w / max(total_weight, 1e-6), 2))
                _append_wp(c, new_cells, gain_w)
        elif strategy in ('uniform_grid', 'lawnmower'):
            # Spatially uniform / boustrophedon (lawnmower) sweep over reachable map
            row_band = max(self.min_spacing_m, 1.5)
            sorted_cands = sorted(candidates, key=lambda c: (int(math.floor(c['y'] / row_band)),
                                                             c['x'] if (int(math.floor(c['y'] / row_band)) % 2 == 0) else -c['x']))
            chosen = []
            for c in sorted_cands:
                if any(math.hypot(c['x'] - s['x'], c['y'] - s['y']) < max(self.min_spacing_m * 1.35, 1.6)
                       for s in chosen):
                    continue
                chosen.append(c)
            if len(chosen) > self.max_points:
                idxs = np.linspace(0, len(chosen) - 1, self.max_points).astype(int)
                chosen = [chosen[int(i)] for i in idxs]
            for c in chosen:
                new_cells = c['vis'] - covered
                gain_w = sum(cell_weights[cid] for cid in new_cells)
                covered |= new_cells
                covered_weight += gain_w
                marginal_gains.append(round(100.0 * gain_w / max(total_weight, 1e-6), 2))
                _append_wp(c, new_cells, gain_w)
        else:
            # Default: Cost-normalized greedy risk-visibility set cover (or unweighted when uniform_risk_off)
            prev_xy = (float(pose['x']), float(pose['y']))
            alpha = float(getattr(self, 'travel_alpha', 0.12))
            covered_opt_weight = 0.0
            while len(selected) < self.max_points:
                if covered_opt_weight >= self.target_coverage * total_opt_weight:
                    break
                best_cand = None
                best_score = 0.0
                best_gain_w = 0.0
                best_gain_opt = 0.0
                for c in candidates:
                    if any(math.hypot(c['x'] - s['x'], c['y'] - s['y']) < self.min_spacing_m
                           for s in selected):
                        continue
                    new_cells = c['vis'] - covered
                    if not new_cells:
                        continue
                    gain_opt = sum(opt_weights[cid] for cid in new_cells)
                    gain_w = sum(cell_weights[cid] for cid in new_cells)
                    d_step = math.hypot(c['x'] - prev_xy[0], c['y'] - prev_xy[1])
                    dist_norm = (1.0 + d_step) ** alpha if alpha > 0.0 else 1.0
                    # Slight bonus for viewpoints with full 360-degree spin clearance
                    score = (gain_opt / dist_norm) * (1.12 if c['spin_safe'] else 1.0)
                    if score > best_score:
                        best_score = score
                        best_gain_w = gain_w
                        best_gain_opt = gain_opt
                        best_cand = c
                if best_cand is None or best_gain_opt <= 1e-6:
                    break
                # Stop adding marginal points once >= 82% covered and gain < 2.5%
                if (covered_opt_weight >= 0.82 * total_opt_weight
                        and best_gain_opt < 0.025 * total_opt_weight):
                    break
                new_cells = best_cand['vis'] - covered
                covered |= new_cells
                covered_weight += best_gain_w
                covered_opt_weight += best_gain_opt
                prev_xy = (best_cand['x'], best_cand['y'])
                marginal_gains.append(round(100.0 * best_gain_w / max(total_weight, 1e-6), 2))
                _append_wp(best_cand, new_cells, best_gain_w)

        if not selected:
            return [], {}, '未生成有效巡检路线'

        # Order selected viewpoints: keep boustrophedon order for lawnmower, 2-opt TSP otherwise
        if strategy == 'lawnmower':
            ordered = list(selected)
        else:
            ordered = self._solve_2opt_tsp((float(pose['x']), float(pose['y'])), selected)
        # Disambiguate duplicate zone labels (e.g., 客厅沙发区#1, #2)
        seen_labels = {}
        for wp in ordered:
            lbl = wp['label']
            seen_labels[lbl] = seen_labels.get(lbl, 0) + 1
            if seen_labels[lbl] > 1:
                wp['label'] = u'%s#%d' % (lbl, seen_labels[lbl])

        route_len = math.hypot(ordered[0]['x'] - pose['x'], ordered[0]['y'] - pose['y'])
        for idx in range(len(ordered) - 1):
            route_len += math.hypot(ordered[idx + 1]['x'] - ordered[idx]['x'],
                                    ordered[idx + 1]['y'] - ordered[idx]['y'])

        meta = {
            'strategy': strategy,
            'waypoint_count': len(ordered),
            'coverage_pct': round(100.0 * len(covered) / float(len(coarse_reach)), 1),
            'risk_coverage_pct': round(100.0 * covered_weight / max(total_weight, 1e-6), 1),
            'route_length_m': round(route_len, 2),
            'reachable_cells': len(coarse_reach),
            'semantic_anchors': len(clean_sem),
            'marginal_gains_pct': marginal_gains,
        }
        return ordered, meta, 'ok'

    def evaluate_route_coverage(self, grid, pose, waypoints, semantic_objects=()):
        """Compute executed unweighted and risk-weighted visibility coverage over the
        actually reached waypoints (R3-M2: separate executed coverage from planned)."""
        if not waypoints:
            return {'executed_coverage_pct': 0.0, 'executed_risk_coverage_pct': 0.0}
        w, h, res, ox, oy, data = grid
        grid2d = np.asarray(data).reshape(h, w)
        free = (grid2d >= 0) & (grid2d <= 25)
        occ_or_unk = ~free
        eff_radius = self.radius + res / math.sqrt(2.0)
        safe = planned_opening_mask(grid2d, res) & self._erode_circle(free, eff_radius, res)
        sx = int(math.floor((pose['x'] - ox) / res))
        sy = int(math.floor((pose['y'] - oy) / res))
        if not (0 <= sx < w and 0 <= sy < h) or not safe[sy, sx]:
            ry, rx = np.nonzero(safe)
            if len(rx) == 0:
                return {'executed_coverage_pct': 0.0, 'executed_risk_coverage_pct': 0.0}
            reachable = safe
        else:
            dist_grid = np.full((h, w), -1, dtype=np.int32)
            dist_grid[sy, sx] = 0
            q = deque([(sx, sy)])
            while q:
                cx, cy = q.popleft()
                for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                    if 0 <= nx < w and 0 <= ny < h and safe[ny, nx] and dist_grid[ny, nx] < 0:
                        dist_grid[ny, nx] = dist_grid[cy, cx] + 1
                        q.append((nx, ny))
            reachable = dist_grid >= 0
        coarse_step = max(2, int(round(0.40 / res)))
        ch = (h + coarse_step - 1) // coarse_step
        cw = (w + coarse_step - 1) // coarse_step
        ry, rx = np.nonzero(reachable)
        coarse_reach = set((int(y) // coarse_step) * cw + (int(x) // coarse_step)
                           for y, x in zip(ry, rx))
        if not coarse_reach:
            return {'executed_coverage_pct': 0.0, 'executed_risk_coverage_pct': 0.0}
        clean_sem = []
        for obj in (semantic_objects or ()):
            if not isinstance(obj, dict):
                continue
            try:
                ox_o, oy_o = float(obj['x']), float(obj['y'])
                cls = str(obj.get('class', obj.get('label', ''))).lower().strip()
                if math.isfinite(ox_o) and math.isfinite(oy_o) and cls:
                    clean_sem.append({'x': ox_o, 'y': oy_o,
                                      'w': float(SEMANTIC_RISK_WEIGHTS.get(cls, 1.3))})
            except (KeyError, TypeError, ValueError):
                continue
        cell_weights = {}
        total_weight = 0.0
        for cid in coarse_reach:
            cr, cc = divmod(cid, cw)
            wx = ox + (cc * coarse_step + 0.5 * coarse_step) * res
            wy = oy + (cr * coarse_step + 0.5 * coarse_step) * res
            w_val = 1.0
            for obj in clean_sem:
                if math.hypot(wx - obj['x'], wy - obj['y']) <= 2.2 and obj['w'] > w_val:
                    w_val = obj['w']
            cell_weights[cid] = w_val
            total_weight += w_val
        vis_cells = max(4, int(round(self.vis_range_m / res)))
        angles = [2.0 * math.pi * k / self.num_rays for k in range(self.num_rays)]
        cos_a = [math.cos(a) for a in angles]
        sin_a = [math.sin(a) for a in angles]
        covered = set()
        for wp in waypoints:
            gx = int(math.floor((float(wp['x']) - ox) / res))
            gy = int(math.floor((float(wp['y']) - oy) / res))
            if 0 <= gx < w and 0 <= gy < h:
                covered |= (self._raycast_visible_coarse(
                    occ_or_unk, gx, gy, vis_cells, cos_a, sin_a, coarse_step, ch, cw) & coarse_reach)
        cov_w = sum(cell_weights[cid] for cid in covered)
        return {
            'executed_coverage_pct': round(100.0 * len(covered) / float(len(coarse_reach)), 1),
            'executed_risk_coverage_pct': round(100.0 * cov_w / max(total_weight, 1e-6), 1),
        }
