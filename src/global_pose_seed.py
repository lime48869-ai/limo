#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Global multi-resolution correlative scan matching with monocular semantic
landmark disambiguation (SemCSM-AMCL).

Pure Python 3.6 + NumPy 1.13 + SciPy; ROS-independent. Never certifies pose on
its own: callers must still initialize AMCL and verify NEW stationary scans via
ScanAlignment (>=60% endpoint match).
"""
import math
import time
import numpy as np
from scan_alignment import ScanAlignment
from cruise_planner import CruisePlanner

LABEL_ALIASES = {
    'fridge': 'refrigerator',
    'sofa': 'couch',
    'tvmonitor': 'tv',
    'tv monitor': 'tv',
}

STATIC_TIER_WEIGHT = {
    'refrigerator': 1.0,
    'couch': 1.0,
    'bed': 1.0,
    'tv': 0.95,
    'toilet': 1.0,
    'dining table': 0.75,
    'table': 0.70,
    'sink': 0.85,
    'oven': 0.85,
    'microwave': 0.80,
    'cabinet': 0.65,
}


MOVABLE_TIER_WEIGHT = {
    'chair': 1.0,
    'bench': 1.0,
    'potted plant': 0.8,
}


def canonical_label(label):
    if not label:
        return ''
    key = str(label).strip().lower()
    return LABEL_ALIASES.get(key, key)


def _wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def extract_semantic_landmarks(semap, nav_origin=None, include_movable=False, use_idf=True):
    """Convert stored semantic map entries to map-frame landmarks.

    Default (SemCSM-AMCL): filters to static localization_reference fixtures and applies
    IDF attenuation 1/sqrt(N_c). Setting include_movable=True, use_idf=False yields the
    unweighted naive-semantic ablation baseline.
    """
    if not isinstance(semap, dict):
        return []
    meta = semap.get('_meta') if isinstance(semap.get('_meta'), dict) else {}
    frame = str(meta.get('coordinate_frame', 'S')).strip()
    ox = oy = oyaw = 0.0
    if frame != 'map' and isinstance(nav_origin, dict):
        ox = float(nav_origin.get('x', 0.0))
        oy = float(nav_origin.get('y', 0.0))
        oyaw = float(nav_origin.get('yaw', 0.0))
    c_o, s_o = math.cos(oyaw), math.sin(oyaw)
    out = []
    class_counts = {}
    for raw_cat, entries in semap.items():
        if raw_cat == '_meta' or not isinstance(entries, list):
            continue
        cat = canonical_label(raw_cat)
        weight = STATIC_TIER_WEIGHT.get(cat, 0.0)
        if weight <= 0.0 and include_movable:
            weight = MOVABLE_TIER_WEIGHT.get(cat, 0.0)
        if weight <= 0.0:
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            if not include_movable and entry.get('localization_reference') is False:
                continue
            try:
                ex = float(entry['x'])
                ey = float(entry['y'])
                conf = float(entry.get('confidence', 0.0))
                obs = int(entry.get('obs_count', 0))
                rad = float(entry.get('region_radius', entry.get('radius', 0.35)))
            except (KeyError, ValueError, TypeError):
                continue
            if not all(math.isfinite(v) for v in (ex, ey, conf, rad)):
                continue
            if conf < 0.50 or obs < 1:
                continue
            if obs == 1 and conf < 0.75:
                continue
            if frame == 'map':
                mx, my = ex, ey
            else:
                mx = ox + c_o * ex - s_o * ey
                my = oy + s_o * ex + c_o * ey
            class_counts[cat] = class_counts.get(cat, 0) + 1
            out.append({
                'label': cat,
                'x': mx,
                'y': my,
                'confidence': conf,
                'radius': max(0.20, min(1.0, rad)),
                'weight': weight,
            })
    # Inverse-multiplicity (IDF-style) weighting: unique room-signature fixtures keep full weight
    if use_idf:
        for lm in out:
            n_c = max(1, class_counts.get(lm['label'], 1))
            lm['weight'] = lm['weight'] / math.sqrt(float(n_c))
    return out


def ray_visible(cells, w, h, res, ox, oy, x0, y0, x1, y1, margin=0.35):
    """Check whether line-of-sight from (x0, y0) to (x1, y1) is unobstructed by walls.

    Stops `margin` meters before the target center so the target's own footprint
    does not self-occlude. Only hard occupied walls (cells >= 65) block vision.
    """
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist <= margin:
        return True
    ux, uy = dx / dist, dy / dist
    limit = max(0.0, dist - margin)
    step = max(0.02, res * 0.5)
    n = int(limit / step)
    for i in range(1, n + 1):
        d = i * step
        gx = int(math.floor((x0 + ux * d - ox) / res))
        gy = int(math.floor((y0 + uy * d - oy) / res))
        if not (0 <= gx < w and 0 <= gy < h):
            return False
        if cells[gy, gx] >= 65:
            return False
    return True


def score_semantic_hypothesis(pose, live_observations, landmarks, cells, w, h, res, ox, oy,
                              include_movable=False):
    """Score a candidate pose (x, y, yaw) against live monocular YOLO observations.

    Returns (score, matched_count) where score lies in [-0.25, +0.75].
    Positive score means live detections match visible landmarks at expected
    bearings/ranges; negative score penalizes unexplained detections in a
    geometrically symmetric wrong room. Uses per-landmark IDF weights when available.
    """
    if not live_observations or not landmarks:
        return 0.0, 0
    rx, ry, yaw = pose
    sigma_b = math.radians(22.0)
    sigma_r = 0.70
    num = 0.0
    den = 0.0
    matched = 0
    # Effective category weight from landmark IDF weights (falls back to static tier weight)
    cat_weights = {}
    for lm in landmarks:
        c = lm.get('label')
        w_lm = float(lm.get('weight', STATIC_TIER_WEIGHT.get(c, 0.0)))
        if c and (c not in cat_weights or w_lm > cat_weights[c]):
            cat_weights[c] = w_lm
    for obs in live_observations:
        cat = canonical_label(obs.get('label'))
        base_w = cat_weights.get(cat, STATIC_TIER_WEIGHT.get(cat, 0.0))
        if base_w <= 0.0 and include_movable:
            base_w = MOVABLE_TIER_WEIGHT.get(cat, 0.0)
        if base_w <= 0.0:
            continue
        try:
            bearing = float(obs['bearing'])
            conf = float(obs.get('confidence', 0.6))
            obs_range = obs.get('range')
            obs_range = float(obs_range) if obs_range is not None else None
        except (KeyError, ValueError, TypeError):
            continue
        if not math.isfinite(bearing) or not math.isfinite(conf) or conf < 0.45:
            continue
        if obs_range is not None and (not math.isfinite(obs_range) or obs_range <= 0.1):
            obs_range = None
        w_obs = base_w * max(0.5, min(1.0, conf))
        best_support = 0.0
        for lm in landmarks:
            if lm['label'] != cat:
                continue
            dx = lm['x'] - rx
            dy = lm['y'] - ry
            exp_r = math.hypot(dx, dy)
            if exp_r < 0.25 or exp_r > 7.5:
                continue
            exp_b = _wrap_angle(math.atan2(dy, dx) - yaw)
            db = abs(_wrap_angle(bearing - exp_b))
            if db > math.radians(55.0):
                continue
            if not ray_visible(cells, w, h, res, ox, oy, rx, ry, lm['x'], lm['y'],
                               margin=max(0.35, lm['radius'] + 0.15)):
                continue
            p_b = math.exp(-0.5 * (db / sigma_b) ** 2)
            if obs_range is not None:
                r_err = max(0.0, abs(obs_range - exp_r) - lm['radius'])
                p_r = math.exp(-0.5 * (r_err / sigma_r) ** 2)
            else:
                p_r = 1.0
            support = p_b * p_r
            if support > best_support:
                best_support = support
        if best_support >= 0.35:
            matched += 1
        num += w_obs * (best_support - 0.25)
        den += w_obs
    if den <= 1e-9:
        return 0.0, 0
    return float(num / den), matched


def _distinct(a, b, dist_tol=0.50, yaw_tol=0.40):
    ang = _wrap_angle(a[2] - b[2])
    return math.hypot(a[0] - b[0], a[1] - b[1]) > dist_tol or abs(ang) > yaw_tol


def propose_global(grid, scan, laser, semantic_landmarks=(), live_observations=(),
                   mode='semantic', cancelled=lambda: False, diagnostics=None):
    """Global multi-resolution correlative scan matching + optional semantic disambiguation.

    Returns (proposal_dict_or_None, status, detail).
    status in {'accepted_geo', 'accepted_semantic', 'ambiguous', 'weak', 'invalid', 'cancelled'}.
    """
    t0 = time.monotonic()
    diag = diagnostics if diagnostics is not None else {}
    diag.clear()
    if (grid is None or scan is None or laser is None
            or not all(math.isfinite(v) for v in (scan.angle_min, scan.angle_increment,
                                                  scan.range_min, scan.range_max))
            or scan.angle_increment <= 0 or scan.range_max <= scan.range_min):
        return None, 'invalid', 'invalid grid or scan geometry'

    w, h, res, ox, oy, data = grid
    if w <= 0 or h <= 0 or w * h > 2000000 or len(data) != w * h or not (0.01 <= res <= 1.0):
        return None, 'invalid', 'invalid grid dimensions'

    cells = np.asarray(data, dtype=np.int16).reshape(h, w)
    if not np.any(cells >= 65):
        return None, 'invalid', 'no occupied map evidence'

    align = ScanAlignment()
    # Reuse ScanAlignment's exact distance field via a dummy free-cell check or direct EDT
    from scipy.ndimage import distance_transform_edt
    field = distance_transform_edt(cells < 65) * res
    free = (cells >= 0) & (cells <= 25)

    valid_idx = [i for i, r in enumerate(scan.ranges) if r is not None
                 and math.isfinite(r) and scan.range_min < r < min(scan.range_max, 8.0) - 0.001]
    if len(valid_idx) < 30:
        return None, 'invalid', 'insufficient scan returns (%d)' % len(valid_idx)
    valid_arr = np.asarray(valid_idx, dtype=np.int32)
    fine_idx = valid_arr[np.linspace(0, len(valid_arr) - 1, min(120, len(valid_arr))).astype(np.int32)]
    coarse_idx = valid_arr[np.linspace(0, len(valid_arr) - 1, min(64, len(valid_arr))).astype(np.int32)]

    fine_angles = scan.angle_min + fine_idx * scan.angle_increment
    if fine_angles[-1] - fine_angles[0] < math.radians(60):
        return None, 'invalid', 'insufficient angular scan span'

    lx, ly, la = float(laser[0]), float(laser[1]), float(laser[2])
    ranges_all = np.asarray(scan.ranges, dtype=np.float64)
    c_ang = scan.angle_min + coarse_idx * scan.angle_increment
    c_rng = ranges_all[coarse_idx]
    cbx = lx + c_rng * np.cos(c_ang + la)
    cby = ly + c_rng * np.sin(c_ang + la)

    f_rng = ranges_all[fine_idx]
    fbx = lx + f_rng * np.cos(fine_angles + la)
    fby = ly + f_rng * np.sin(fine_angles + la)

    # Stage 1: Coarse global search across ALL known-free space with >=0.15m clearance
    stride = max(1, int(round(0.30 / res)))
    cy_idx, cx_idx = np.nonzero(free & (field >= 0.15))
    if len(cx_idx) == 0:
        cy_idx, cx_idx = np.nonzero(free)
    if len(cx_idx) == 0:
        return None, 'weak', 'no known-free cells in map'
    keep = ((cx_idx % stride) == 0) & ((cy_idx % stride) == 0)
    if np.count_nonzero(keep) < 10:
        keep = np.ones(len(cx_idx), dtype=bool)
    cxs = ox + (cx_idx[keep] + 0.5) * res
    cys = oy + (cy_idx[keep] + 0.5) * res

    coarse_candidates = []
    inv_2s2_c = -0.5 / (0.22 ** 2)
    for yaw in np.linspace(-math.pi, math.pi, 24, endpoint=False):
        if cancelled():
            return None, 'cancelled', 'cancelled'
        cy, sy = math.cos(yaw), math.sin(yaw)
        gx = np.floor((cxs[:, None] + cy * cbx - sy * cby - ox) / res).astype(np.int32)
        gy = np.floor((cys[:, None] + sy * cbx + cy * cby - oy) / res).astype(np.int32)
        inb = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h)
        gxc = np.clip(gx, 0, w - 1)
        gyc = np.clip(gy, 0, h - 1)
        valid = inb & (cells[gyc, gxc] >= 0)
        dist = np.where(valid, field[gyc, gxc], 2.0)
        scores = np.exp(inv_2s2_c * (dist ** 2)).mean(axis=1)
        # Keep top 12 positions per heading to bound NMS cost
        top_n = min(12, len(scores))
        order = np.argsort(scores, kind='mergesort')[-top_n:]
        y_w = _wrap_angle(float(yaw))
        for idx in order:
            coarse_candidates.append((float(scores[idx]), (float(cxs[idx]), float(cys[idx]), y_w)))

    coarse_candidates.sort(key=lambda item: item[0], reverse=True)
    modes = []
    for sc, pose in coarse_candidates:
        if all(_distinct(pose, m[1], dist_tol=0.55, yaw_tol=0.45) for m in modes):
            modes.append((sc, pose))
            if len(modes) >= 10:
                break
    if not modes:
        return None, 'weak', 'no coarse geometric modes'

    # Stage 2: Two-stage fine correlative refinement on each top-K mode
    inv_2s2_f = -0.5 / (0.12 ** 2)

    def eval_patch(px, py, pyaw, t_offsets, a_offsets):
        best = None
        dx, dy = np.meshgrid(t_offsets, t_offsets)
        xs = px + dx.ravel()
        ys = py + dy.ravel()
        ix = np.floor((xs - ox) / res).astype(np.int32)
        iy = np.floor((ys - oy) / res).astype(np.int32)
        inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        ok_center = inside & free[np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)]
        if not np.any(ok_center):
            return None
        xs = xs[ok_center]
        ys = ys[ok_center]
        for da in a_offsets:
            if cancelled():
                return 'cancelled'
            yaw = _wrap_angle(pyaw + float(da))
            cy, sy = math.cos(yaw), math.sin(yaw)
            gx = np.floor((xs[:, None] + cy * fbx - sy * fby - ox) / res).astype(np.int32)
            gy = np.floor((ys[:, None] + sy * fbx + cy * fby - oy) / res).astype(np.int32)
            inb = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h)
            gxc = np.clip(gx, 0, w - 1)
            gyc = np.clip(gy, 0, h - 1)
            valid = inb & (cells[gyc, gxc] >= 0)
            dist = np.where(valid, field[gyc, gxc], 2.0)
            scores = np.exp(inv_2s2_f * (dist ** 2)).mean(axis=1)
            fracs = (dist <= 0.25).mean(axis=1)
            i_max = int(np.argmax(scores))
            cand = (float(scores[i_max]), float(fracs[i_max]),
                    (float(xs[i_max]), float(ys[i_max]), yaw))
            if best is None or cand[0] > best[0]:
                best = cand
        return best

    refined_raw = []
    t_mid = np.linspace(-0.21, 0.21, 7)
    a_mid = np.linspace(-math.radians(10.0), math.radians(10.0), 7)
    t_fin = np.linspace(-0.08, 0.08, 5)
    a_fin = np.linspace(-math.radians(3.0), math.radians(3.0), 5)
    for _, (mx, my, myaw) in modes:
        r1 = eval_patch(mx, my, myaw, t_mid, a_mid)
        if r1 == 'cancelled':
            return None, 'cancelled', 'cancelled'
        if r1 is None:
            continue
        r2 = eval_patch(r1[2][0], r1[2][1], r1[2][2], t_fin, a_fin)
        if r2 == 'cancelled':
            return None, 'cancelled', 'cancelled'
        cand = r2 if (r2 is not None and r2[0] >= r1[0]) else r1
        if CruisePlanner.footprint_clear(free, res, ox, oy, cand[2][0], cand[2][1], cand[2][2]):
            refined_raw.append(cand)

    refined_raw.sort(key=lambda item: item[0], reverse=True)
    hypotheses = []
    for sc, frac, pose in refined_raw:
        if all(_distinct(pose, h_item[2], dist_tol=0.45, yaw_tol=0.35) for h_item in hypotheses):
            hypotheses.append((sc, frac, pose))
            if len(hypotheses) >= 8:
                break

    elapsed_ms = (time.monotonic() - t0) * 1000.0
    if not hypotheses:
        return None, 'weak', 'no footprint-clear global modes (%.0fms)' % elapsed_ms

    best_geo, best_frac, best_pose = hypotheses[0]
    rival_geo = hypotheses[1][0] if len(hypotheses) > 1 else -1.0
    geo_gap = best_geo - rival_geo

    diag.update({
        'mode': mode,
        'coarse_positions': int(len(cxs)),
        'refined_modes': len(hypotheses),
        'top_geo': round(best_geo, 4),
        'top_frac': round(best_frac, 4),
        'geo_gap': round(geo_gap, 4),
        'elapsed_ms': round(elapsed_ms, 1),
    })

    if best_frac < 0.65 or best_geo < 0.50:
        detail = ('global geo weak: match=%.0f%% geo=%.3f gap=%.3f (%.0fms)'
                  % (best_frac * 100.0, best_geo, geo_gap, elapsed_ms))
        return None, 'weak', detail

    # Unambiguous pure geometry succeeds immediately without needing semantic tie-breaking:
    # - Pure geo mode ('geo'): accepts at standard gap >= 0.045
    # - Semantic mode ('semantic'): when a rival mode is within 0.14 and live semantic
    #   observations exist, ALWAYS evaluate the joint geometric-semantic posterior so
    #   semantics can disambiguate perceptually aliased / mirror-symmetric rooms!
    use_sem = mode in ('semantic', 'semantic_naive')
    naive_sem = (mode == 'semantic_naive')
    geo_short_circuit = (
        best_frac >= 0.72 and best_geo >= 0.58 and (
            (not use_sem and geo_gap >= 0.045)
            or (use_sem and (
                geo_gap >= 0.14
                or (not semantic_landmarks and geo_gap >= 0.045)
                or (not live_observations and geo_gap >= 0.08)
            ))
        )
    )
    if geo_short_circuit:
        detail = ('global geo unambiguous: match=%.0f%% geo=%.3f gap=%.3f (%.0fms)'
                  % (best_frac * 100.0, best_geo, geo_gap, elapsed_ms))
        return dict(zip(('x', 'y', 'yaw'), best_pose)), 'accepted_geo', detail

    if not use_sem or not semantic_landmarks or not live_observations:
        detail = ('global geo ambiguous: match=%.0f%% geo=%.3f gap=%.3f modes=%d obs=%d (%.0fms)'
                  % (best_frac * 100.0, best_geo, geo_gap, len(hypotheses),
                     len(live_observations), elapsed_ms))
        return None, 'ambiguous', detail

    # Stage 3: Joint Geometric-Semantic Landmark Visibility & Bearing Posterior
    lambda_sem = 0.25
    scored = []
    for geo_s, frac, pose in hypotheses:
        if geo_s < best_geo - 0.15:
            continue
        sem_s, sem_m = score_semantic_hypothesis(
            pose, live_observations, semantic_landmarks, cells, w, h, res, ox, oy,
            include_movable=naive_sem)
        total = geo_s + lambda_sem * sem_s
        scored.append((total, geo_s, sem_s, sem_m, frac, pose))
    scored.sort(key=lambda item: item[0], reverse=True)
    top = scored[0]
    fused_gap = top[0] - (scored[1][0] if len(scored) > 1 else -1.0)
    diag.update({
        'top_fused': round(top[0], 4),
        'top_sem': round(top[2], 4),
        'sem_matches': int(top[3]),
        'fused_gap': round(fused_gap, 4),
    })
    detail = ('global sem-fused: match=%.0f%% geo=%.3f sem=%.3f(%d) fused_gap=%.3f (%.0fms)'
              % (top[4] * 100.0, top[1], top[2], top[3], fused_gap, elapsed_ms))
    if top[3] >= 1 and top[4] >= 0.68 and top[1] >= 0.52 and fused_gap >= 0.04:
        return dict(zip(('x', 'y', 'yaw'), top[5])), 'accepted_semantic', detail
    # If semantics did not match any landmark (e.g. non-mapped object) but pure geo was clearly distinct
    if top[3] == 0 and best_frac >= 0.72 and best_geo >= 0.58 and geo_gap >= 0.08:
        return dict(zip(('x', 'y', 'yaw'), best_pose)), 'accepted_geo', detail + ' (geo fallback)'
    return None, 'ambiguous', detail + ' (still ambiguous)'
