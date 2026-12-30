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
                              include_movable=False, use_neg_vis=True, fov_half_deg=26.0,
                              suppressed_neg_labels=None):
    """Score a candidate pose (x, y, yaw) against live monocular YOLO observations
    using both Positive and Negative IDF-weighted semantic visibility likelihoods.

    Returns (score, matched_count) where score lies in [-0.45, +0.75].
    - Positive term: rewards live detections matching ray-visible landmarks at
      expected bearing and range (weighted by IDF 1/sqrt(N_c)).
    - Negative visibility term (when use_neg_vis=True, inspired by Zimmerman et al.,
      IEEE RA-L 2023): penalizes hypotheses predicting an unoccluded high-IDF
      landmark squarely inside the camera FOV that was NOT detected.
    """
    if not landmarks:
        return 0.0, 0
    rx, ry, yaw = pose
    sigma_b = math.radians(22.0)
    sigma_r = 0.70
    num = 0.0
    den = 0.0
    matched = 0
    seen_cats = set()
    # Effective category weight from landmark IDF weights (falls back to static tier weight)
    cat_weights = {}
    for lm in landmarks:
        c = lm.get('label')
        w_lm = float(lm.get('weight', STATIC_TIER_WEIGHT.get(c, 0.0)))
        if c and (c not in cat_weights or w_lm > cat_weights[c]):
            cat_weights[c] = w_lm
    for obs in (live_observations or ()):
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
        seen_cats.add(cat)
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

    pos_score = float(num / den) if den > 1e-9 else 0.0

    # Negative Semantic Visibility Likelihood: penalize predicting an unoccluded
    # unique/high-IDF landmark right in front of the camera when none was observed.
    suppressed = set(canonical_label(c) for c in (suppressed_neg_labels or ()) if canonical_label(c))
    neg_pen = 0.0
    if use_neg_vis:
        fov_rad = math.radians(max(10.0, min(32.0, float(fov_half_deg))))
        for lm in landmarks:
            w_lm = float(lm.get('weight', 0.0))
            if w_lm < 0.55 or lm['label'] in seen_cats or lm['label'] in suppressed:
                continue
            dx = lm['x'] - rx
            dy = lm['y'] - ry
            exp_r = math.hypot(dx, dy)
            if not (0.95 <= exp_r <= 3.8):
                continue
            exp_b = abs(_wrap_angle(math.atan2(dy, dx) - yaw))
            if exp_b > fov_rad:
                continue
            if not ray_visible(cells, w, h, res, ox, oy, rx, ry, lm['x'], lm['y'],
                               margin=max(0.35, lm['radius'] + 0.15)):
                continue
            center_fac = math.cos(0.5 * math.pi * (exp_b / fov_rad))
            range_fac = max(0.35, 1.0 - max(0.0, exp_r - 1.5) / 3.0)
            neg_pen += 0.18 * w_lm * center_fac * range_fac
        neg_pen = min(0.35, neg_pen)

    return float(pos_score - neg_pen), matched


def score_semantic_hsmcl(pose, live_observations, landmarks, cells, w, h, res, ox, oy,
                         fov_half_deg=28.0, use_neg_vis=True, suppressed_neg_labels=None):
    """External Baseline B: Semantic visibility likelihood inspired by Zimmerman et al.
    (IEEE RA-L 2023, HSMCL Section III-D), adapted to identical 2D map, sparse semantic
    landmarks, and live monocular bearing/range observations.

    Computes un-IDF-weighted visibility-gated semantic matching + fixed-rate miss
    penalty for unoccluded landmarks inside the camera FOV (returns score in [-0.45, +0.75]).
    """
    if not landmarks:
        return 0.0, 0
    rx, ry, yaw = pose
    fov_rad = math.radians(max(12.0, min(35.0, float(fov_half_deg))))
    sigma_b = math.radians(20.0)
    sigma_r = 0.80
    seen_cats = set()
    pos_terms = []
    matched = 0
    for obs in (live_observations or ()):
        cat = canonical_label(obs.get('label'))
        if not cat:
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
        seen_cats.add(cat)
        if obs_range is not None and (not math.isfinite(obs_range) or obs_range <= 0.1):
            obs_range = None
        best = 0.0
        for lm in landmarks:
            if lm['label'] != cat:
                continue
            dx, dy = lm['x'] - rx, lm['y'] - ry
            exp_r = math.hypot(dx, dy)
            if exp_r < 0.25 or exp_r > 7.5:
                continue
            exp_b = _wrap_angle(math.atan2(dy, dx) - yaw)
            db = abs(_wrap_angle(bearing - exp_b))
            if db > fov_rad * 1.4:
                continue
            if not ray_visible(cells, w, h, res, ox, oy, rx, ry, lm['x'], lm['y'],
                               margin=max(0.35, lm['radius'] + 0.15)):
                continue
            p_b = math.exp(-0.5 * (db / sigma_b) ** 2)
            p_r = (math.exp(-0.5 * (max(0.0, abs(obs_range - exp_r) - lm['radius']) / sigma_r) ** 2)
                   if obs_range is not None else 1.0)
            s_val = p_b * p_r
            if s_val > best:
                best = s_val
        if best >= 0.35:
            matched += 1
        pos_terms.append(best - 0.25)
    pos_score = (sum(pos_terms) / float(len(pos_terms))) if pos_terms else 0.0
    suppressed = set(canonical_label(c) for c in (suppressed_neg_labels or ()) if canonical_label(c))
    neg_pen = 0.0
    if use_neg_vis:
        for lm in landmarks:
            if lm['label'] in seen_cats or lm['label'] in suppressed:
                continue
            dx, dy = lm['x'] - rx, lm['y'] - ry
            exp_r = math.hypot(dx, dy)
            if not (0.90 <= exp_r <= 4.0):
                continue
            if abs(_wrap_angle(math.atan2(dy, dx) - yaw)) > fov_rad:
                continue
            if ray_visible(cells, w, h, res, ox, oy, rx, ry, lm['x'], lm['y'],
                           margin=max(0.35, lm['radius'] + 0.15)):
                neg_pen += 0.12
        neg_pen = min(0.35, neg_pen)
    return float(pos_score - neg_pen), matched


DISCRETE_PEEK_DELTAS_DEG = (60.0, -60.0, 90.0, -90.0, 120.0, -120.0, 150.0, -150.0, 180.0)


def _expected_visibility_profile(pose, delta, semantic_landmarks, cells, w, h, res, ox, oy,
                                 fov_half_deg=30.0, use_bearing_bins=True):
    """Predict visible high-weight landmark features at yaw + delta.

    When use_bearing_bins=True, bins relative bearing into coarse FOV sectors (L/C/R)
    so two rooms containing the same category at distinct bearings remain separable.
    """
    rx, ry, yaw0 = pose
    yaw = _wrap_angle(yaw0 + delta)
    fov_rad = math.radians(fov_half_deg)
    sector_cut = math.radians(10.0)
    prof = {}
    for lm in semantic_landmarks:
        w_lm = float(lm.get('weight', 0.0))
        if w_lm < 0.35:
            continue
        dx, dy = lm['x'] - rx, lm['y'] - ry
        exp_r = math.hypot(dx, dy)
        if not (0.75 <= exp_r <= 4.5):
            continue
        rel_b = _wrap_angle(math.atan2(dy, dx) - yaw)
        if abs(rel_b) > fov_rad:
            continue
        if ray_visible(cells, w, h, res, ox, oy, rx, ry, lm['x'], lm['y'],
                       margin=max(0.35, lm['radius'] + 0.15)):
            lbl = lm['label']
            if use_bearing_bins:
                sec = 'L' if rel_b > sector_cut else ('R' if rel_b < -sector_cut else 'C')
                key = '%s:%s' % (lbl, sec)
            else:
                key = lbl
            prof[key] = max(prof.get(key, 0.0), w_lm)
    return prof


def select_disambiguating_yaw(hypotheses, semantic_landmarks, cells, w, h, res, ox, oy,
                              fov_half_deg=30.0, use_bearing_bins=True, turn_penalty=0.03,
                              diagnostics=None):
    """Discrete 9-heading active semantic angle selection (v10.10.0).

    Enumerates 9 candidate relative rotations (+-60, +-90, +-120, +-150, 180 deg) on
    the top-4 competing geometric hypotheses, maximizing weighted L1 semantic
    visibility divergence minus a linear turn penalty (turn_penalty * |delta_rad|).
    Falls back to +120 deg if no heading yields divergence > 0.15.
    """
    if len(hypotheses) < 2 or not semantic_landmarks:
        return math.radians(120.0)
    top_h = hypotheses[:4]
    best_delta = math.radians(120.0)
    best_util = 0.0
    angle_scores = {}

    for deg in DISCRETE_PEEK_DELTAS_DEG:
        delta = math.radians(deg)
        profs = [_expected_visibility_profile(
            item[2], delta, semantic_landmarks, cells, w, h, res, ox, oy,
            fov_half_deg=fov_half_deg, use_bearing_bins=use_bearing_bins) for item in top_h]
        div = 0.0
        for i in range(len(profs)):
            for j in range(i + 1, len(profs)):
                keys = set(profs[i].keys()) | set(profs[j].keys())
                pair_d = sum(abs(profs[i].get(k, 0.0) - profs[j].get(k, 0.0)) for k in keys)
                div += pair_d / float(1 + i + j)
        util = div - float(turn_penalty) * abs(delta)
        angle_scores[int(deg)] = round(util, 4)
        if div > 0.15 and util > best_util:
            best_util = util
            best_delta = delta
    if diagnostics is not None:
        diagnostics['peek_selector'] = 'discrete_l1'
        diagnostics['peek_angle_scores'] = angle_scores
        diagnostics['peek_best_util'] = round(best_util, 4)
    return best_delta


def select_disambiguating_yaw_fox_entropy(hypotheses, semantic_landmarks, cells, w, h, res, ox, oy,
                                          fov_half_deg=30.0, p_det=0.80, p_fp=0.05,
                                          turn_penalty=0.03, use_bearing_bins=True,
                                          diagnostics=None):
    """External Baseline A: Finite-candidate Active Markov Localization inspired by
    Fox et al. (1998), selecting among the exact same 9 discrete candidate headings
    to maximize expected Shannon entropy reduction E[H(b) - H(b' | delta)] - c*|delta|."""
    if len(hypotheses) < 2 or not semantic_landmarks:
        return math.radians(120.0)
    top_h = hypotheses[:4]
    # Softmax prior belief over top geometric candidates
    geos = [float(item[0]) for item in top_h]
    g_max = max(geos)
    ws = [math.exp(12.0 * (g - g_max)) for g in geos]
    w_sum = sum(ws) or 1.0
    prior = [v / w_sum for v in ws]

    def _entropy(probs):
        return -sum(p * math.log(p) for p in probs if p > 1e-12)

    h_prior = _entropy(prior)
    best_delta = math.radians(120.0)
    best_util = 0.0
    angle_scores = {}

    for deg in DISCRETE_PEEK_DELTAS_DEG:
        delta = math.radians(deg)
        profs = [_expected_visibility_profile(
            item[2], delta, semantic_landmarks, cells, w, h, res, ox, oy,
            fov_half_deg=fov_half_deg, use_bearing_bins=use_bearing_bins) for item in top_h]
        # Rank features by max weight across hypotheses, cap at 4 -> <=16 exact outcomes
        feat_w = {}
        for pr in profs:
            for k, v in pr.items():
                if v > feat_w.get(k, 0.0):
                    feat_w[k] = v
        feats = [k for k, _ in sorted(feat_w.items(), key=lambda kv: (-kv[1], kv[0]))[:4]]
        if not feats:
            angle_scores[int(deg)] = round(-float(turn_penalty) * abs(delta), 4)
            continue
        exp_h_post = 0.0
        n_f = len(feats)
        for mask in range(1 << n_f):
            joint = []
            for i, pr in enumerate(profs):
                lik = 1.0
                for bit, fk in enumerate(feats):
                    seen_flag = bool((mask >> bit) & 1)
                    vis_flag = (fk in pr)
                    p_one = p_det if vis_flag else p_fp
                    lik *= p_one if seen_flag else (1.0 - p_one)
                joint.append(prior[i] * lik)
            pz = sum(joint)
            if pz > 1e-12:
                post = [v / pz for v in joint]
                exp_h_post += pz * _entropy(post)
        ig = max(0.0, h_prior - exp_h_post)
        util = ig - float(turn_penalty) * abs(delta)
        angle_scores[int(deg)] = round(util, 4)
        if ig > 0.05 and util > best_util:
            best_util = util
            best_delta = delta
    if diagnostics is not None:
        diagnostics['peek_selector'] = 'fox_entropy'
        diagnostics['peek_angle_scores'] = angle_scores
        diagnostics['peek_best_util'] = round(best_util, 4)
    return best_delta


def choose_peek_angle(hypotheses, semantic_landmarks, cells, w, h, res, ox, oy,
                      policy='recommended', seed=0, fov_half_deg=30.0,
                      use_bearing_bins=True, diagnostics=None):
    """Equal-budget discrete peek angle selector supporting controlled ablations:
      - 'recommended': Ours (signed 9-heading visibility divergence)
      - 'fox_entropy': Fox et al. (1998) finite-candidate expected entropy reduction
      - 'random_sign': Equal-magnitude |delta| of 'recommended', randomized +- sign
      - 'fixed_120'  : Fixed +120 deg control
      - 'uniform_9'  : Uniform random draw over the 9 candidate headings
      - 'none'       : 0.0 rad (no extra observation)
    """
    pol = str(policy or 'recommended').strip().lower()
    if pol == 'none':
        return 0.0
    if pol == 'fixed_120':
        if diagnostics is not None:
            diagnostics['peek_selector'] = 'fixed_120'
        return math.radians(120.0)
    if pol == 'uniform_9':
        rng = np.random.RandomState(int(seed) & 0x7fffffff)
        deg = float(DISCRETE_PEEK_DELTAS_DEG[int(rng.randint(0, len(DISCRETE_PEEK_DELTAS_DEG)))])
        if diagnostics is not None:
            diagnostics['peek_selector'] = 'uniform_9'
        return math.radians(deg)
    if pol == 'fox_entropy':
        return select_disambiguating_yaw_fox_entropy(
            hypotheses, semantic_landmarks, cells, w, h, res, ox, oy,
            fov_half_deg=fov_half_deg, use_bearing_bins=use_bearing_bins,
            diagnostics=diagnostics)
    rec = select_disambiguating_yaw(
        hypotheses, semantic_landmarks, cells, w, h, res, ox, oy,
        fov_half_deg=fov_half_deg, use_bearing_bins=use_bearing_bins,
        diagnostics=diagnostics)
    if pol == 'random_sign':
        rng = np.random.RandomState(int(seed) & 0x7fffffff)
        sign = 1.0 if int(rng.randint(0, 2)) == 0 else -1.0
        if abs(abs(rec) - math.pi) < 1e-3:
            out = math.pi
        else:
            out = sign * abs(rec)
        if diagnostics is not None:
            diagnostics['peek_selector'] = 'random_sign'
            diagnostics['peek_unsigned_rec_rad'] = round(abs(rec), 4)
        return out
    return rec


def _distinct(a, b, dist_tol=0.50, yaw_tol=0.40):
    ang = _wrap_angle(a[2] - b[2])
    return math.hypot(a[0] - b[0], a[1] - b[1]) > dist_tol or abs(ang) > yaw_tol


def _is_exterior_halo_pose(cells, w, h, res, ox, oy, x, y, n_rays=36):
    """Return True iff (x, y) lies outside mapped building walls in an exterior ray-leak halo.

    Requires BOTH <50% total wall enclosure AND a contiguous >=165 deg open arc shooting
    straight into unknown (<0)/OOB without hitting an occupied wall (>=65). This cleanly
    eliminates exterior backside-of-wall halos (e.g. 190 deg open half-space) while
    preserving 100% of interior doorway/window poses (open arc <=130 deg).
    """
    gx0 = (float(x) - ox) / res
    gy0 = (float(y) - oy) / res
    max_steps = max(w, h)
    hits = []
    for k in range(n_rays):
        rad = (2.0 * math.pi * k) / float(n_rays)
        ca, sa = math.cos(rad), math.sin(rad)
        hit_occ = False
        for step in range(1, max_steps):
            rx = int(gx0 + step * ca)
            ry = int(gy0 + step * sa)
            if not (0 <= rx < w and 0 <= ry < h):
                break
            v = cells[ry, rx]
            if v >= 65:
                hit_occ = True
                break
            if v < 0:
                break
        hits.append(hit_occ)
    enc = sum(1 for h_flag in hits if h_flag) / float(n_rays)
    if enc >= 0.50:
        return False
    best_run = cur = 0
    for h_flag in (hits + hits):
        if not h_flag:
            cur += 1
            if cur > best_run:
                best_run = cur
        else:
            cur = 0
    max_open_deg = min(best_run, n_rays) * (360.0 / float(n_rays))
    return max_open_deg >= 165.0


def propose_global(grid, scan, laser, semantic_landmarks=(), live_observations=(),
                   mode='semantic', cancelled=lambda: False, diagnostics=None,
                   visual_frame_valid=None, use_neg_vis=None, peek_policy='recommended',
                   peek_seed=0, use_bearing_bins=True, suppressed_neg_labels=None,
                   scan_max_age_sec=None, scan_ros_now=None, scan_mono_now=None,
                   scan_received_mono=None):
    """Global multi-resolution correlative scan matching + optional semantic disambiguation.

    Returns (proposal_dict_or_None, status, detail).
    status in {'accepted_geo', 'accepted_semantic', 'ambiguous', 'weak', 'invalid', 'stale', 'cancelled'}.
    """
    t0 = time.monotonic()
    diag = diagnostics if diagnostics is not None else {}
    diag.clear()
    # v10.14.0 (M3 / R1-M6): Consumer-side dual-clock scan freshness guard right at matcher entry.
    if scan_max_age_sec is not None and scan is not None:
        max_age = float(scan_max_age_sec)
        if scan_ros_now is not None:
            try:
                st_obj = getattr(getattr(scan, 'header', None), 'stamp', None)
                sc_st = float(st_obj.to_sec()) if st_obj is not None else None
                now_r = float(scan_ros_now() if callable(scan_ros_now) else scan_ros_now)
            except (TypeError, ValueError, AttributeError, OverflowError):
                sc_st, now_r = None, float('nan')
            if sc_st is not None:
                ros_age = now_r - sc_st
                diag['consumer_scan_ros_age_sec'] = round(ros_age, 4) if math.isfinite(ros_age) else None
                if not math.isfinite(ros_age) or ros_age < 0.0 or ros_age > max_age:
                    diag['rejected_stale_at_entry'] = True
                    return None, 'stale', 'scan expired or rewound at matcher entry (ros_age=%s)' % str(ros_age)
        if scan_mono_now is not None and scan_received_mono is not None:
            try:
                now_m = float(scan_mono_now() if callable(scan_mono_now) else scan_mono_now)
                mono_age = now_m - float(scan_received_mono)
            except (TypeError, ValueError, OverflowError):
                mono_age = float('nan')
            diag['consumer_scan_mono_age_sec'] = round(mono_age, 4) if math.isfinite(mono_age) else None
            if not math.isfinite(mono_age) or mono_age < 0.0 or mono_age > max_age:
                diag['rejected_stale_at_entry'] = True
                return None, 'stale', 'scan monotonic age expired at matcher entry (mono_age=%s)' % str(mono_age)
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
            # Occlusion-robust truncated tail (v10.9.0): localized unmapped objects
            # cap at 0.80m instead of collapsing the full scan likelihood.
            dist_rob = np.minimum(dist, 0.80)
            scores = np.exp(inv_2s2_f * (dist_rob ** 2)).mean(axis=1)
            matched_arr = np.sum(dist <= 0.25, axis=1)
            checked_cnt = int(dist.shape[1])
            fracs = matched_arr / float(checked_cnt)
            i_max = int(np.argmax(scores))
            cand = (float(scores[i_max]), float(fracs[i_max]),
                    (float(xs[i_max]), float(ys[i_max]), yaw),
                    int(matched_arr[i_max]), checked_cnt)
            if best is None or cand[0] > best[0]:
                best = cand
        return best

    refined_raw = []
    raw_refined_count = 0
    footprint_rejected = 0
    exterior_halo_rejected = 0
    has_unknown_cells = bool(np.any(cells < 0))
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
        raw_refined_count += 1
        if not CruisePlanner.footprint_clear(free, res, ox, oy, cand[2][0], cand[2][1], cand[2][2]):
            footprint_rejected += 1
            continue
        if has_unknown_cells and _is_exterior_halo_pose(cells, w, h, res, ox, oy, cand[2][0], cand[2][1]):
            exterior_halo_rejected += 1
            continue
        refined_raw.append(cand)

    refined_raw.sort(key=lambda item: item[0], reverse=True)
    hypotheses = []
    for item in refined_raw:
        pose = item[2]
        if all(_distinct(pose, h_item[2], dist_tol=0.45, yaw_tol=0.35) for h_item in hypotheses):
            hypotheses.append(item)
            if len(hypotheses) >= 8:
                break

    elapsed_ms = (time.monotonic() - t0) * 1000.0
    if not hypotheses:
        diag.update({
            'mode': mode,
            'coarse_positions': int(len(cxs)),
            'raw_refined_count': int(raw_refined_count),
            'footprint_rejected': int(footprint_rejected),
            'exterior_halo_rejected': int(exterior_halo_rejected),
            'refined_modes': 0,
            'single_mode_only': False,
            'scoring_spec': {'max_beams': 120, 'endpoint_tol_m': 0.25},
            'elapsed_ms': round(elapsed_ms, 1),
        })
        return None, 'weak', 'no footprint-clear global modes (%.0fms)' % elapsed_ms

    best_geo, best_frac, best_pose, best_matched, best_checked = hypotheses[0]
    has_rival = len(hypotheses) > 1
    rival_geo = hypotheses[1][0] if has_rival else -1.0
    geo_gap = best_geo - rival_geo

    diag.update({
        'mode': mode,
        'coarse_positions': int(len(cxs)),
        'raw_refined_count': int(raw_refined_count),
        'footprint_rejected': int(footprint_rejected),
        'exterior_halo_rejected': int(exterior_halo_rejected),
        'refined_modes': len(hypotheses),
        'single_mode_only': not has_rival,
        'has_rival': bool(has_rival),
        'rival_geo': round(float(rival_geo), 4) if has_rival else None,
        'top_geo': round(best_geo, 4),
        'top_frac': round(best_frac, 4),
        'top_matched': int(best_matched),
        'top_checked': int(best_checked),
        'winner_geo': round(best_geo, 4),
        'winner_frac': round(best_frac, 4),
        'winner_matched': int(best_matched),
        'winner_checked': int(best_checked),
        'geo_gap': round(geo_gap, 4),
        'scoring_spec': {'max_beams': 120, 'endpoint_tol_m': 0.25},
        'elapsed_ms': round(elapsed_ms, 1),
        'top_hypotheses': [
            {'geo': round(float(h_it[0]), 4), 'frac': round(float(h_it[1]), 4),
             'matched': int(h_it[3]), 'checked': int(h_it[4]),
             'x': round(float(h_it[2][0]), 3), 'y': round(float(h_it[2][1]), 3), 'yaw': round(float(h_it[2][2]), 4)}
            for h_it in hypotheses[:6]
        ],
    })

    if best_frac < 0.60 or best_geo < 0.46:
        detail = ('global geo weak: match=%.0f%% geo=%.3f gap=%.3f (%.0fms)'
                  % (best_frac * 100.0, best_geo, geo_gap, elapsed_ms))
        return None, 'weak', detail

    # Strict visual frame validity separation (v10.10.0, P0-B / R1-M3):
    # - visual_frame_valid=True : fresh, post-turn, synchronized camera frame (empty list IS valid absence evidence)
    # - visual_frame_valid=False: missing/stale/pre-turn/degraded frame (NEVER allows negative visibility penalty)
    # - visual_frame_valid=None : legacy caller fallback -> only treat non-empty live_observations as valid visual input
    if visual_frame_valid is True:
        frame_valid = True
    elif visual_frame_valid is False:
        frame_valid = False
    else:
        frame_valid = bool(live_observations)

    use_sem = mode in ('semantic', 'semantic_naive', 'semantic_pos_only', 'hsmcl')
    naive_sem = (mode == 'semantic_naive')
    hsmcl_mode = (mode == 'hsmcl')
    if use_neg_vis is None:
        neg_vis_cfg = mode in ('semantic', 'hsmcl')
    else:
        neg_vis_cfg = bool(use_neg_vis)
    neg_vis_allowed = bool(neg_vis_cfg and frame_valid)

    diag['visual_frame_valid'] = bool(frame_valid)
    diag['neg_vis_allowed'] = bool(neg_vis_allowed)

    geo_short_circuit = (
        best_frac >= 0.72 and best_geo >= 0.58 and (
            (not use_sem and geo_gap >= 0.045)
            or (use_sem and (
                geo_gap >= 0.14
                or (not semantic_landmarks and geo_gap >= 0.045)
                or (not neg_vis_allowed and not live_observations and geo_gap >= 0.08)
            ))
        )
    )
    if geo_short_circuit:
        detail = ('global geo unambiguous: match=%.0f%% geo=%.3f gap=%.3f (%.0fms)'
                  % (best_frac * 100.0, best_geo, geo_gap, elapsed_ms))
        return dict(zip(('x', 'y', 'yaw'), best_pose)), 'accepted_geo', detail

    # When no valid visual frame is available (or no landmarks / positive-only with no detections),
    # preserve geometric ambiguity rather than fabricating negative evidence!
    if (not use_sem or not semantic_landmarks or not frame_valid
            or (not neg_vis_allowed and not live_observations)):
        if use_sem and semantic_landmarks:
            diag['recommended_peek_rad'] = round(float(choose_peek_angle(
                hypotheses, semantic_landmarks, cells, w, h, res, ox, oy,
                policy=peek_policy, seed=peek_seed, use_bearing_bins=use_bearing_bins,
                diagnostics=diag)), 4)
        detail = ('global geo ambiguous: match=%.0f%% geo=%.3f gap=%.3f modes=%d obs=%d vf=%s (%.0fms)'
                  % (best_frac * 100.0, best_geo, geo_gap, len(hypotheses),
                     len(live_observations or ()), int(frame_valid), elapsed_ms))
        return None, 'ambiguous', detail

    # Stage 3: Joint Geometric-Semantic Landmark Visibility & Bearing Scoring
    lambda_sem = 0.25
    scored = []
    for geo_s, frac, pose, matched_i, checked_i in hypotheses:
        if geo_s < best_geo - 0.15:
            continue
        if hsmcl_mode:
            sem_s, sem_m = score_semantic_hsmcl(
                pose, live_observations, semantic_landmarks, cells, w, h, res, ox, oy,
                use_neg_vis=neg_vis_allowed, suppressed_neg_labels=suppressed_neg_labels)
        else:
            sem_s, sem_m = score_semantic_hypothesis(
                pose, live_observations, semantic_landmarks, cells, w, h, res, ox, oy,
                include_movable=naive_sem, use_neg_vis=neg_vis_allowed,
                suppressed_neg_labels=suppressed_neg_labels)
        total = geo_s + lambda_sem * sem_s
        scored.append((total, geo_s, sem_s, sem_m, frac, pose, matched_i, checked_i))
    scored.sort(key=lambda item: item[0], reverse=True)
    top = scored[0]
    fused_gap = top[0] - (scored[1][0] if len(scored) > 1 else -1.0)
    sem_contrast = top[2] - (scored[1][2] if len(scored) > 1 else 0.0)
    diag.update({
        'top_fused': round(top[0], 4),
        'top_sem': round(top[2], 4),
        'sem_matches': int(top[3]),
        'sem_contrast': round(sem_contrast, 4),
        'fused_gap': round(fused_gap, 4),
        'winner_geo': round(float(top[1]), 4),
        'winner_frac': round(float(top[4]), 4),
        'winner_matched': int(top[6]),
        'winner_checked': int(top[7]),
    })
    detail = ('global sem-fused: match=%.0f%% geo=%.3f sem=%.3f(%d) fused_gap=%.3f vf=%d (%.0fms)'
              % (top[4] * 100.0, top[1], top[2], top[3], fused_gap, int(frame_valid), elapsed_ms))
    # Accept via positive semantic match OR verified-frame negative-visibility contrast,
    # enforcing the same minimum geometric scan quality bar (frac>=0.72, geo>=0.58) as
    # geo_short_circuit so a single noisy detection cannot promote a poor geometric fit.
    if ((top[3] >= 1 or (neg_vis_allowed and sem_contrast >= 0.12))
            and top[4] >= 0.72 and top[1] >= 0.58 and fused_gap >= 0.04):
        return dict(zip(('x', 'y', 'yaw'), top[5])), 'accepted_semantic', detail
    # If semantics did not match any landmark (e.g. non-mapped object) but pure geo was clearly distinct
    if top[3] == 0 and best_frac >= 0.72 and best_geo >= 0.58 and geo_gap >= 0.08:
        return dict(zip(('x', 'y', 'yaw'), best_pose)), 'accepted_geo', detail + ' (geo fallback)'
    diag['recommended_peek_rad'] = round(float(choose_peek_angle(
        hypotheses, semantic_landmarks, cells, w, h, res, ox, oy,
        policy=peek_policy, seed=peek_seed, use_bearing_bins=use_bearing_bins,
        diagnostics=diag)), 4)
    return None, 'ambiguous', detail + ' (still ambiguous)'


propose_global._accepts_scan_age_guard = True
