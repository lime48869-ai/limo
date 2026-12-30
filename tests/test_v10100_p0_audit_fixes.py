#!/usr/bin/env python3
"""v10.10.0 P0 Audit Fix Regression Suite:
  1. P0-A (R1-M1): Signed active peek execution across ALL 9 discrete angles
     (+-60, +-90, +-120, +-150, 180 deg) including +-pi wraparound, zero-vel stop
     on completion/interrupt/e-stop/stale-odom, and post-turn frame gating.
  2. P0-B (R1-M3): Strict visual_frame_valid gating so missing/stale/pre-turn/
     scan-skewed/degraded frames NEVER trigger negative visibility tie-breaking.
  3. Coarse bearing-sector (L/C/R) visibility disambiguation + External Baselines
     (Fox 1998 expected entropy peek; Zimmerman 2023 HSMCL semantic visibility)
     + equal-budget peek policies (random_sign, fixed_120, uniform_9, none).
  4. P0-C (R3-M2): Honest patrol terminal states (completed / partial / error),
     executed vs planned coverage separation, and uniform_risk_off ablation.
"""
import json
import math
import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.normpath(os.path.join(_TESTS_DIR, '..', 'src'))
for _p in (_TESTS_DIR, _SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import global_pose_seed as gps
from patrol_route_planner import PatrolRoutePlanner
import test_cruise_v108 as ct


def _yaw_to_quat(yaw):
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


def _make_symmetric_twin_grid():
    """Exact 180-deg rotationally symmetric twin-room layout (0.05m res, 16m x 5m)
    about center (8.0, 2.5), so (x, y, yaw) and (16-x, 5-y, yaw+pi) yield identical scans."""
    res = 0.05
    w, h = 320, 100
    g = np.zeros((h, w), dtype=np.int16)
    g[0:4, :] = 100
    g[-4:, :] = 100
    g[:, 0:4] = 100
    g[:, -4:] = 100
    g[:, 158:162] = 100
    g[40:60, 158:162] = 0  # central doorway symmetric about (8.0, 2.5)
    # 180-deg rotationally symmetric pillars about (160, 50)
    g[20:26, 40:46] = 100
    g[74:80, 274:280] = 100
    grid = (w, h, res, 0.0, 0.0, g.ravel().tolist())
    return g, grid, res


def _raycast_scan(g, res, px, py, pyaw, n_rays=180):
    h, w = g.shape
    occ = (g >= 65)
    ang_min = -math.pi
    ang_inc = 2.0 * math.pi / n_rays
    ranges = []
    for i in range(n_rays):
        a = pyaw + ang_min + i * ang_inc
        ca, sa = math.cos(a), math.sin(a)
        hit = 8.0
        d = 0.15
        while d < 8.0:
            gx = int((px + d * ca) / res)
            gy = int((py + d * sa) / res)
            if gx < 0 or gx >= w or gy < 0 or gy >= h:
                break
            if occ[gy, gx]:
                hit = d
                break
            d += res * 0.8
        ranges.append(hit)
    return NS(
        header=NS(stamp=NS(to_sec=lambda: 100.0)),
        angle_min=ang_min, angle_increment=ang_inc,
        range_min=0.05, range_max=8.0, ranges=ranges,
    )


class _KinematicSpinRig(object):
    """Integrates published Twist.angular.z into fresh wheel-odom yaw and ROS clock."""
    def __init__(self, server, init_yaw=0.0, init_ros=100.0, dt=0.05):
        self.server = server
        self.yaw = float(init_yaw)
        self.ros_t = float(init_ros)
        self.dt = float(dt)
        self.cmd_history = []
        self.server._ros_seconds = lambda: self.ros_t
        self.server._health = {'healthy': True}
        self.server._permit_stopped = False
        self.server._cancelled = lambda: False
        self._update_odom()

        orig_pub = self.server.cmd_vel_pub.publish

        def _pub(msg):
            wz = float(getattr(getattr(msg, 'angular', None), 'z', 0.0))
            vx = float(getattr(getattr(msg, 'linear', None), 'x', 0.0))
            self.cmd_history.append((vx, wz))
            orig_pub(msg)

        self.server.cmd_vel_pub.publish = _pub

        def _wait(step_dt):
            last_wz = self.cmd_history[-1][1] if self.cmd_history else 0.0
            self.yaw = math.atan2(math.sin(self.yaw + last_wz * self.dt),
                                  math.cos(self.yaw + last_wz * self.dt))
            self.ros_t += self.dt
            self._update_odom()

        self.server._wait_cancel = _wait

    def _update_odom(self):
        import time
        self.server._wheel_heading = {
            'parent': 'odom',
            'received': time.monotonic(),
            'stamp': self.ros_t,
            'q': _yaw_to_quat(self.yaw),
        }


class TestV10100P0AuditFixes(unittest.TestCase):
    def test_p0a_signed_peek_all_9_angles_including_wraparound(self):
        """Every angle in DISCRETE_PEEK_DELTAS_DEG executes with exact sign, magnitude,
        zero-vel stop, and post-turn frame acceptance (rejecting pre-turn frames)."""
        class _FakePoseMsg(object):
            def __init__(self):
                self.header = NS(frame_id='', stamp=None)
                self.pose = NS(
                    pose=NS(position=NS(x=0.0, y=0.0, z=0.0),
                            orientation=NS(x=0.0, y=0.0, z=0.0, w=1.0)),
                    covariance=[0.0] * 36,
                )

        # Test across all 9 angles; start negative angles near -170 deg and positive near +170 deg
        # to exercise +-pi quaternion wraparound in _turn_measured.
        for deg in gps.DISCRETE_PEEK_DELTAS_DEG:
            rad = math.radians(deg)
            init_yaw = math.radians(-170.0 if deg < 0 else 170.0)
            n = ct.tcp.TcpControlServer()
            rig = _KinematicSpinRig(n, init_yaw=init_yaw, init_ros=200.0, dt=0.05)
            n.global_seed_mode = 'semantic'
            n.reloc_spin_rate = 0.40
            n.reloc_max_peeks = 1
            n._pose_fresh = lambda: True
            n._reloc_converged = lambda: True
            n._confirm_scan_alignment = lambda: (True, 'endpoint match 95%')
            n._request_nomotion_update = lambda times=1: None
            n._laser_pose_in_base = lambda scan: (0.0, 0.0, 0.0)
            n._scan_age = lambda: 0.05
            n._latest_grid = (10, 10, 0.05, 0.0, 0.0, [0] * 100)
            n._latest_scan = NS(
                header=NS(stamp=NS(to_sec=lambda: rig.ros_t)),
                angle_min=-math.pi, angle_increment=0.02,
                range_min=0.05, range_max=8.0, ranges=[2.0] * 180,
            )
            n._read_semantic_map = lambda: {
                'refrigerator': [{'x': 3.0, 'y': 2.0, 'confidence': 0.9, 'obs_count': 20, 'verified': True}]
            }
            # Pre-turn frame stamped at 199.9s (MUST be rejected after turn ends >200.5s!)
            n._frame_age = lambda s: max(0.0, rig.ros_t - s)
            n._yolo_history = [(199.9, [], 640)]
            n._yolo_meta = {199.9: {'capture': 199.9}}

            call_idx = [0]
            captured_calls = []

            def _fake_propose(grid, scan, laser, **kwargs):
                idx = call_idx[0]
                call_idx[0] += 1
                diag = kwargs.get('diagnostics')
                captured_calls.append({
                    'idx': idx,
                    'vf': kwargs.get('visual_frame_valid'),
                    'obs': list(kwargs.get('live_observations') or ()),
                })
                if idx == 0:
                    if diag is not None:
                        diag['recommended_peek_rad'] = rad
                    # Inject a post-turn fresh frame ONLY AFTER the turn finishes,
                    # by attaching a hook on _spin_angle? No: check real gating first!
                    return None, 'ambiguous', 'tie'
                return {'x': 3.5, 'y': 2.0, 'yaw': 0.0}, 'accepted_semantic', 'resolved'

            orig_spin = n._spin_angle
            spin_traces = []

            def _wrapped_spin(angle_rad, speed=None, trace=None):
                ok = orig_spin(angle_rad, speed=speed, trace=trace)
                spin_traces.append(dict(trace or {}))
                # Inject a fresh mid-turn frame (0.25s BEFORE turn_end_ros_sec):
                # age is fresh (<1.5s), yet capture < turn_end_ros_sec -> MUST be rejected as 'pre_turn'!
                mid_t = trace['turn_end_ros_sec'] - 0.25
                n._yolo_history.append((mid_t, [
                    {'label': 'refrigerator', 'confidence': 0.88, 'bbox': [260, 120, 380, 360]}
                ], 640))
                n._yolo_meta[mid_t] = {'capture': mid_t}
                _, pre_ok, pre_meta = n._collect_live_semantic_bundle(
                    min_capture=trace['turn_end_ros_sec'])
                self.assertFalse(pre_ok, 'Pre-turn frame must be rejected for %+.0f deg' % deg)
                self.assertEqual(pre_meta['reason'], 'pre_turn')
                # Now publish genuine post-turn frame stamped after turn_end_ros_sec
                post_t = trace['turn_end_ros_sec'] + 0.15
                rig.ros_t = post_t + 0.02
                n._yolo_history.append((post_t, [
                    {'label': 'refrigerator', 'confidence': 0.88, 'bbox': [260, 120, 380, 360]}
                ], 640))
                n._yolo_meta[post_t] = {'capture': post_t}
                return ok

            n._spin_angle = _wrapped_spin
            with mock.patch.object(ct.tcp, 'PoseWithCovarianceStamped', _FakePoseMsg), \
                 mock.patch('global_pose_seed.propose_global', side_effect=_fake_propose):
                ok = n._try_global_pose_seed()

            self.assertTrue(ok, 'Failed reloc for angle %+.0f deg' % deg)
            self.assertEqual(len(spin_traces), 1)
            tr = spin_traces[0]
            expected_dir = 1 if deg >= 0 else -1
            self.assertEqual(tr['direction'], expected_dir, 'Wrong direction for %+.0f' % deg)
            self.assertTrue(tr['first_nonzero_wz'] * expected_dir > 0.0,
                            'Wrong first cmd_vel.angular.z sign for %+.0f: %s' % (deg, tr))
            self.assertAlmostEqual(tr['measured_signed_rad'], rad, delta=0.08,
                                   msg='Wrong signed turn magnitude for %+.0f: %s' % (deg, tr))
            self.assertTrue(tr['zero_vel_published'])
            self.assertIsNone(tr['interrupted_reason'])
            self.assertEqual(rig.cmd_history[-1], (0.0, 0.0), 'Final cmd_vel must be zero')
            # Second propose_global call received the verified post-turn frame!
            self.assertEqual(len(captured_calls), 2)
            self.assertTrue(captured_calls[1]['vf'])
            self.assertEqual(len(captured_calls[1]['obs']), 1)

    def test_p0a_interrupt_estop_stale_odom_stops_cleanly(self):
        """Cancellation, e-stop (_permit_stopped), and stale odom during negative peek
        must always publish zero cmd_vel and record non-None interrupted_reason."""
        for scenario in ('cancel', 'estop', 'stale_odom'):
            n = ct.tcp.TcpControlServer()
            rig = _KinematicSpinRig(n, init_yaw=0.0, init_ros=100.0, dt=0.05)
            ticks = [0]
            orig_wait = n._wait_cancel

            def _wait_interrupt(step_dt):
                ticks[0] += 1
                orig_wait(step_dt)
                if scenario == 'cancel' and ticks[0] >= 3:
                    n._cancelled = lambda: True
                elif scenario == 'estop' and ticks[0] >= 3:
                    n._permit_stopped = True
                elif scenario == 'stale_odom' and ticks[0] >= 2:
                    n._wheel_heading = None
                    n._tf_cache = {}
                    # Advance monotonic clock by mocking or directly setting old received
                    n._health = {'healthy': False, 'reason': '里程计超时'}

            n._wait_cancel = _wait_interrupt
            tr = {}
            ok = n._spin_angle(math.radians(-90.0), 0.40, trace=tr)
            self.assertFalse(ok, 'Scenario %s should interrupt turn' % scenario)
            self.assertTrue(tr['zero_vel_published'])
            self.assertIsNotNone(tr['interrupted_reason'])
            self.assertEqual(rig.cmd_history[-1], (0.0, 0.0))

    def test_p0b_missing_stale_preturn_frames_never_break_symmetry(self):
        """Reviewer missing_frame_case counterexample: missing/stale/pre-turn visual frames
        must preserve 'ambiguous' (proposal=None) instead of 8.97m wrong-room acceptance."""
        g, grid, res = _make_symmetric_twin_grid()
        # Fridge ONLY in left room at (5.6, 2.2); robot is in left room at (3.9, 2.2, 0.0) facing fridge
        smap = {'refrigerator': [{'x': 5.6, 'y': 2.2, 'confidence': 0.9, 'obs_count': 30, 'verified': True}]}
        lms = gps.extract_semantic_landmarks(smap)
        pose = (3.9, 2.2, 0.0)
        scan = _raycast_scan(g, res, *pose)

        # 1) Explicit visual_frame_valid=False (camera missing/stale/pre-turn): MUST stay ambiguous!
        d_inv = {}
        prop_inv, st_inv, _ = gps.propose_global(
            grid, scan, (0.0, 0.0, 0.0),
            semantic_landmarks=lms, live_observations=[],
            mode='semantic', diagnostics=d_inv, visual_frame_valid=False)
        self.assertIsNone(prop_inv)
        self.assertEqual(st_inv, 'ambiguous')
        self.assertFalse(d_inv['visual_frame_valid'])
        self.assertFalse(d_inv['neg_vis_allowed'])

        # 2) Legacy caller omitting visual_frame_valid with empty list: ALSO safe ('ambiguous')!
        d_leg = {}
        prop_leg, st_leg, _ = gps.propose_global(
            grid, scan, (0.0, 0.0, 0.0),
            semantic_landmarks=lms, live_observations=[],
            mode='semantic', diagnostics=d_leg)
        self.assertIsNone(prop_leg)
        self.assertEqual(st_leg, 'ambiguous')
        self.assertFalse(d_leg['neg_vis_allowed'])

        # 3) Verified valid frame WITH fridge seen: accurately accepts true left room!
        d_ok = {}
        prop_ok, st_ok, _ = gps.propose_global(
            grid, scan, (0.0, 0.0, 0.0),
            semantic_landmarks=lms,
            live_observations=[{'label': 'refrigerator', 'bearing': 0.0, 'range': 1.7, 'confidence': 0.9}],
            mode='semantic', diagnostics=d_ok, visual_frame_valid=True)
        self.assertIsNotNone(prop_ok)
        self.assertEqual(st_ok, 'accepted_semantic')
        self.assertLess(math.hypot(prop_ok['x'] - pose[0], prop_ok['y'] - pose[1]), 0.35)

        # 4) Verified valid EMPTY frame when robot actually IS at the 180-deg twin right room
        # pose (12.1, 2.8, pi) where NO fridge exists -> negative visibility legitimately resolves right room!
        right_pose = (12.1, 2.8, math.pi)
        scan_r = _raycast_scan(g, res, *right_pose)
        d_neg = {}
        prop_neg, st_neg, _ = gps.propose_global(
            grid, scan_r, (0.0, 0.0, 0.0),
            semantic_landmarks=lms, live_observations=[],
            mode='semantic', diagnostics=d_neg, visual_frame_valid=True)
        self.assertIsNotNone(prop_neg)
        self.assertEqual(st_neg, 'accepted_semantic')
        self.assertTrue(d_neg['neg_vis_allowed'])
        self.assertLess(math.hypot(prop_neg['x'] - right_pose[0], prop_neg['y'] - right_pose[1]), 0.35)

        # 5) Test _collect_live_semantic_bundle directly on all 5 invalid states + valid empty
        n = ct.tcp.TcpControlServer()
        now_t = 500.0
        n._frame_age = lambda s: now_t - s
        n._yolo_history = []
        n._yolo_meta = {}
        _, vf, meta = n._collect_live_semantic_bundle()
        self.assertFalse(vf)
        self.assertEqual(meta['reason'], 'no_stream')

        # Stale (>1.5s)
        n._yolo_history = [(497.0, [], 640)]
        n._yolo_meta = {497.0: {'capture': 497.0}}
        _, vf, meta = n._collect_live_semantic_bundle()
        self.assertFalse(vf)
        self.assertEqual(meta['reason'], 'stale')

        # Pre-turn
        n._yolo_history = [(499.5, [], 640)]
        n._yolo_meta = {499.5: {'capture': 499.5}}
        _, vf, meta = n._collect_live_semantic_bundle(min_capture=499.8)
        self.assertFalse(vf)
        self.assertEqual(meta['reason'], 'pre_turn')

        # Scan time skew (>0.85s)
        _, vf, meta = n._collect_live_semantic_bundle(scan_stamp=498.0)
        self.assertFalse(vf)
        self.assertEqual(meta['reason'], 'scan_time_skew')

        # Degraded frame
        n._yolo_meta = {499.5: {'capture': 499.5, 'degraded': True}}
        _, vf, meta = n._collect_live_semantic_bundle(scan_stamp=499.5)
        self.assertFalse(vf)
        self.assertEqual(meta['reason'], 'degraded_or_invalid')

        # Valid empty post-turn frame
        n._yolo_meta = {499.5: {'capture': 499.5}}
        obs, vf, meta = n._collect_live_semantic_bundle(min_capture=499.2, scan_stamp=499.5)
        self.assertTrue(vf)
        self.assertEqual(obs, [])
        self.assertEqual(meta['reason'], 'ok')

    def test_bearing_sector_disambiguation_and_external_baselines(self):
        """Coarse L/C/R bearing bins separate repeated-category twin rooms; Fox (1998)
        entropy peek and Zimmerman (2023) HSMCL scoring work cleanly."""
        cells = np.zeros((160, 320), dtype=np.int16)
        # Room A has fridge at +90+20 deg (left sector); Room B has fridge at +90-20 deg (right sector)
        lms = [
            {'label': 'refrigerator', 'x': 2.0 - 0.85, 'y': 2.0 + 2.3, 'radius': 0.35, 'weight': 1.0},
            {'label': 'refrigerator', 'x': 10.0 + 0.85, 'y': 2.0 + 2.3, 'radius': 0.35, 'weight': 1.0},
        ]
        hyps = [
            (0.86, 0.92, (2.0, 2.0, 0.0)),
            (0.85, 0.92, (10.0, 2.0, 0.0)),
        ]
        d_bins = {}
        ang_bins = gps.select_disambiguating_yaw(
            hyps, lms, cells, 320, 160, 0.05, 0.0, 0.0, use_bearing_bins=True, diagnostics=d_bins)
        d_nobins = {}
        ang_nobins = gps.select_disambiguating_yaw(
            hyps, lms, cells, 320, 160, 0.05, 0.0, 0.0, use_bearing_bins=False, diagnostics=d_nobins)
        self.assertAlmostEqual(ang_bins, math.radians(90.0), places=3)
        self.assertGreater(d_bins['peek_angle_scores'][90], 0.5)
        self.assertLess(d_nobins['peek_angle_scores'][90], 0.0)

        # Fox (1998) expected posterior entropy selector picks +90 deg as well
        d_fox = {}
        ang_fox = gps.choose_peek_angle(
            hyps, lms, cells, 320, 160, 0.05, 0.0, 0.0, policy='fox_entropy', diagnostics=d_fox)
        self.assertAlmostEqual(ang_fox, math.radians(90.0), places=3)
        self.assertEqual(d_fox['peek_selector'], 'fox_entropy')

        # Equal-budget controls
        self.assertAlmostEqual(
            gps.choose_peek_angle(hyps, lms, cells, 320, 160, 0.05, 0.0, 0.0, policy='fixed_120'),
            math.radians(120.0), places=3)
        self.assertAlmostEqual(
            gps.choose_peek_angle(hyps, lms, cells, 320, 160, 0.05, 0.0, 0.0, policy='none'),
            0.0, places=3)
        rs_signs = set()
        for sd in range(12):
            ang_rs = gps.choose_peek_angle(
                hyps, lms, cells, 320, 160, 0.05, 0.0, 0.0, policy='random_sign', seed=sd)
            self.assertAlmostEqual(abs(ang_rs), math.radians(90.0), places=3)
            rs_signs.add(1 if ang_rs > 0 else -1)
        self.assertEqual(rs_signs, {-1, 1})

        # Zimmerman (2023) HSMCL visibility likelihood scores matching room higher
        sc_a, m_a = gps.score_semantic_hsmcl(
            (2.0, 2.0, math.pi / 2.0),
            [{'label': 'refrigerator', 'bearing': math.radians(20.0), 'range': 2.45, 'confidence': 0.85}],
            lms, cells, 320, 160, 0.05, 0.0, 0.0, use_neg_vis=True)
        sc_b, m_b = gps.score_semantic_hsmcl(
            (10.0, 2.0, math.pi / 2.0),
            [{'label': 'refrigerator', 'bearing': math.radians(20.0), 'range': 2.45, 'confidence': 0.85}],
            lms, cells, 320, 160, 0.05, 0.0, 0.0, use_neg_vis=True)
        self.assertEqual(m_a, 1)
        self.assertGreater(sc_a, sc_b + 0.25)

    def test_p0c_patrol_honest_states_and_executed_coverage(self):
        """_risk_patrol_points reports 'completed' only on 100% waypoints reached, 'partial'
        on subset reached with true executed_coverage_pct < planned_coverage_pct, 'error' on 0."""
        res = 0.05
        w, h = 140, 100
        g = np.zeros((h, w), dtype=np.int8)
        g[0:3, :] = 100
        g[-3:, :] = 100
        g[:, 0:3] = 100
        g[:, -3:] = 100
        g[0:60, 68:72] = 100
        grid = (w, h, res, 0.0, 0.0, g.ravel().tolist())
        pose = {'x': 1.0, 'y': 2.5, 'yaw': 0.0}
        sem = [{'class': 'refrigerator', 'x': 6.0, 'y': 1.2},
               {'class': 'couch', 'x': 2.0, 'y': 4.0}]

        # Also check uniform_risk_off & marginal_gains sum invariant
        for strat in ('submodular_risk', 'uniform_risk_off'):
            pl = PatrolRoutePlanner(max_points=6, strategy=strat)
            route, meta, reason = pl.plan_route(grid, pose, sem)
            self.assertEqual(reason, 'ok')
            self.assertAlmostEqual(sum(meta['marginal_gains_pct']), meta['risk_coverage_pct'], delta=0.35)
            # Full executed coverage matches planned coverage!
            ev_full = pl.evaluate_route_coverage(grid, pose, route, semantic_objects=sem)
            self.assertAlmostEqual(ev_full['executed_coverage_pct'], meta['coverage_pct'], delta=0.2)
            self.assertAlmostEqual(ev_full['executed_risk_coverage_pct'], meta['risk_coverage_pct'], delta=0.2)
            # Single-waypoint executed coverage strictly smaller than full planned coverage
            ev_part = pl.evaluate_route_coverage(grid, pose, route[:1], semantic_objects=sem)
            self.assertGreater(ev_part['executed_coverage_pct'], 0.0)
            self.assertLess(ev_part['executed_coverage_pct'], meta['coverage_pct'])

        # Drive TcpControlServer._risk_patrol_points in 3 modes: all_ok, half_ok, none_ok
        for mode_case, exp_state in (('all_ok', 'completed'), ('half_ok', 'partial'), ('none_ok', 'error')):
            n = ct.tcp.TcpControlServer()
            pushed = []
            n._push_json = lambda d: pushed.append(dict(d))
            n._cancelled = lambda: False
            n._wait_patrol_pose_and_health = lambda deadline, max_wait=2.5: True
            n._health_ok = lambda: True
            n._pose_fresh = lambda: True
            n._switch_detection_model = lambda m: None
            n._patrol_active_scan = lambda dwell, dl, spin_safe=True: None
            n._latest_grid = grid
            n.robot_pose = dict(pose)
            n._collect_semantic_anchors_map = lambda: list(sem)
            n.patrol_max_points = 4
            n.patrol_route_max_points = 4

            step = [0]

            def _fake_goal(gx, gy, gyaw, timeout=60.0):
                idx = step[0]
                step[0] += 1
                if mode_case == 'all_ok' or (mode_case == 'half_ok' and idx == 0):
                    n.robot_pose = {'x': gx, 'y': gy, 'yaw': gyaw}
                    return True, 'ok'
                return False, 'move_base ABORTED'

            n._send_goal_and_wait = _fake_goal
            n._risk_patrol_points()
            final = pushed[-1]
            self.assertEqual(final['state'], exp_state, '%s -> %s' % (mode_case, final))
            self.assertEqual(final['full_route_completed'], mode_case == 'all_ok')
            if mode_case == 'half_ok':
                self.assertEqual(final['reached'], 1)
                self.assertGreater(final['failed'], 0)
                self.assertLess(final['executed_coverage_pct'], final['planned_coverage_pct'])
                self.assertGreater(final['executed_coverage_pct'], 0.0)
            elif mode_case == 'none_ok':
                self.assertEqual(final['executed_coverage_pct'], 0.0)
            self.assertEqual(final.get('executed_coverage_basis'),
                             'reached_waypoints_360_los_theoretical')

    def test_r1m1_producer_and_callback_fault_cases_never_trigger_neg_vis(self):
        """R1-M1 Round-2 regression: unloaded/failed/patrol-only COCO, malformed items,
        subthreshold detections, newer degraded frame, and missing/NaN scan_stamp must
        all disable negative visibility and preserve 'ambiguous'."""
        import ast
        import copy
        import datetime
        import json
        import pathlib
        import threading
        import time

        g, grid, res = _make_symmetric_twin_grid()
        lms = gps.extract_semantic_landmarks({
            'refrigerator': [{'x': 5.6, 'y': 2.2, 'confidence': 0.9, 'obs_count': 30, 'verified': True}]
        })
        scan_left = _raycast_scan(g, res, 3.9, 2.2, 0.0)
        scan_right = _raycast_scan(g, res, 12.1, 2.8, math.pi)

        # 1) Producer-side detection_server.py AST-extracted real methods
        det_src = (pathlib.Path(__file__).resolve().parents[1] / 'src' / 'detection_server.py').read_text(encoding='utf-8')
        tree = ast.parse(det_src)
        want_names = {'_json_result', '_commit_detection', 'run_detection'}
        methods = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name in want_names]
        self.assertEqual(len(methods), 3)
        scope = {
            'datetime': datetime.datetime, 'rospy': mock.Mock(),
            'String': NS, 'copy': copy, 'time': time, 'json': json,
        }
        exec(compile(ast.Module(body=methods, type_ignores=[]), 'detection_server.py', 'exec'), scope)
        DetStub = type('DetStub', (), {k: scope[k] for k in want_names})

        for case in ('empty_model_list', 'raised_coco', 'only_fire', 'healthy_empty_control'):
            n = ct.tcp.TcpControlServer()
            n._ros_seconds = lambda: 100.0
            frame = np.zeros((480, 640, 3), dtype='uint8')
            f = DetStub()
            f.current_frame = frame
            f._capture_epoch = 1
            f.model_generation = 1
            f.model_lock = threading.RLock()
            f.max_det = 32
            f.max_capture_age_sec = 1.5
            f._capture_age = lambda m: 0.10
            f._parse_boxes = mock.Mock(return_value=0)
            f.publish_alerts = mock.Mock()
            f.detection_pub = NS(publish=n._yolo_detections_cb)
            mdl = mock.Mock()
            if case == 'raised_coco':
                mdl.predict.side_effect = ValueError('forced predictor error')
            else:
                mdl.predict.return_value = [NS(boxes=None)]
            if case == 'empty_model_list':
                models = []
            elif case == 'only_fire':
                models = [('fire', mdl, 0.4)]
            else:
                models = [('coco', mdl, 0.4)]
            meta = {
                'publisher_session': 'audit', 'model_generation': 1, 'capture_epoch': 1,
                'frame_id': 1, 'capture_stamp': 99.9,
                'coco_loaded': any(k == 'coco' for k, _, _ in models),
            }
            annotated, dets = f.run_detection(
                frame, models_snapshot=models, imgsz=640, fall_detector=mock.Mock(), frame_id=1)
            self.assertTrue(f._commit_detection(annotated, dets, meta, mock.Mock()))
            obs, vf, fm = n._collect_live_semantic_bundle(min_capture=99.0, scan_stamp=99.9)
            diag = {}
            prop, st, _ = gps.propose_global(
                grid, scan_left if case != 'healthy_empty_control' else scan_right,
                (0.0, 0.0, 0.0), semantic_landmarks=lms, live_observations=obs,
                mode='semantic', diagnostics=diag, visual_frame_valid=vf)
            if case == 'healthy_empty_control':
                self.assertTrue(vf, 'healthy_empty_control must be valid: %s' % fm)
                self.assertTrue(diag['neg_vis_allowed'])
                self.assertEqual(st, 'accepted_semantic')
                self.assertLess(math.hypot(prop['x'] - 12.1, prop['y'] - 2.8), 0.35)
            else:
                self.assertFalse(vf, '%s must be invalid: %s' % (case, fm))
                self.assertFalse(diag['neg_vis_allowed'], '%s must disable neg_vis' % case)
                self.assertIsNone(prop, '%s must not accept wrong room' % case)
                self.assertEqual(st, 'ambiguous', '%s must stay ambiguous' % case)

        # 2) Callback edge cases: no_coco, malformed_items, weak_fridge, older_then_degraded,
        #    no_scan_stamp, nan_scan_stamp + positive controls
        inputs = {
            'positive_fridge': ([{'detections': [{'label': 'refrigerator', 'confidence': 0.9, 'bbox': [260, 120, 380, 360]}]}], 499.5, True),
            'good_empty_control': ([{}], 499.5, True),
            'invalid_control': ([{'frame_invalid': True}], 499.5, False),
            'no_coco': ([{'coco_loaded': False}], 499.5, False),
            'malformed_items': ([{'detections': [None, {}]}], 499.5, False),
            'weak_fridge': ([{'detections': [{'label': 'refrigerator', 'confidence': 0.42, 'bbox': [260, 120, 380, 360]}]}], 499.5, False),
            'older_then_degraded': ([{}, {'degraded': True}], 499.5, False),
            'no_scan_stamp': ([{}], None, False),
            'nan_scan_stamp': ([{}], float('nan'), False),
        }
        for cname, (frames, sc_stamp, exp_vf) in inputs.items():
            n = ct.tcp.TcpControlServer()
            n._ros_seconds = lambda: 500.0
            n._paired_target_ranges = lambda cap, b: (1.70, 0.0, 1.70, 0.0, 0.0)
            for i, fr in enumerate(frames):
                pkt = {
                    'publisher_session': 'probe', 'model_generation': 1, 'frame_id': 10 + i,
                    'capture_stamp': 499.5 + 0.2 * i, 'capture_age_sec': 0.5 - 0.2 * i,
                    'frame_width': 640, 'frame_height': 480, 'coco_loaded': True, 'coco_inference_ok': True,
                    'detections': [],
                }
                pkt.update(fr)
                n._yolo_detections_cb(NS(data=json.dumps(pkt)))
            obs, vf, fm = n._collect_live_semantic_bundle(min_capture=499.2, scan_stamp=sc_stamp)
            self.assertEqual(vf, exp_vf, '%s: got vf=%s meta=%s' % (cname, vf, fm))
            if not exp_vf:
                diag = {}
                prop, st, _ = gps.propose_global(
                    grid, scan_left, (0.0, 0.0, 0.0), semantic_landmarks=lms,
                    live_observations=obs, mode='semantic', diagnostics=diag,
                    visual_frame_valid=vf)
                self.assertIsNone(prop, '%s must not accept' % cname)
                self.assertEqual(st, 'ambiguous')
                self.assertFalse(diag['neg_vis_allowed'])

    def test_r1m2_post_turn_stale_and_pre_turn_scan_never_paired(self):
        """R1-M2 Round-2 regression: after a peek turn ending at 103.0s, a pre-turn/stale
        scan (102.9s) must NEVER be fed into propose_global; a fresh post-turn scan (103.4s) passes."""
        for post_scan_stamp, expect_second_call in ((102.9, False), (103.4, True)):
            n = ct.tcp.TcpControlServer()
            t = [100.0, 99.9]
            n.global_seed_mode = 'semantic'
            n.reloc_max_peeks = 1
            n._cancelled = lambda: False
            n._ros_seconds = lambda: t[0]
            n._read_semantic_map = lambda: {
                'refrigerator': [{'x': 2.0, 'y': 2.0, 'confidence': 0.9, 'obs_count': 30, 'verified': True}]
            }
            n._laser_pose_in_base = lambda s: (0.0, 0.0, 0.0)
            n._latest_grid = (10, 10, 0.05, 0.0, 0.0, [0] * 100)
            n._latest_scan = NS(header=NS(stamp=NS(to_sec=lambda: t[1])))
            n._scan_age = lambda: t[0] - t[1]
            n._frame_age = lambda stamp: t[0] - stamp
            n._yolo_history = [(99.95, [], 640)]
            n._yolo_meta = {99.95: {'capture': 99.95}}

            def _wait(dt):
                t[0] += dt

            n._wait_cancel = _wait

            def _spin(angle, speed, trace):
                trace.update(turn_end_ros_sec=103.0)
                t[:] = [103.45, post_scan_stamp]
                n._yolo_history = [(103.3, [], 640)]
                n._yolo_meta = {103.3: {'capture': 103.3}}
                return True

            n._spin_angle = _spin
            calls = []

            def _obs(grid, scan, laser, **kw):
                calls.append({
                    'laser': scan.header.stamp.to_sec(),
                    'age': round(n._scan_age(), 4),
                    'vf': kw['visual_frame_valid'],
                })
                kw['diagnostics']['recommended_peek_rad'] = math.pi / 2.0
                return None, 'ambiguous', 'probe'

            with mock.patch('global_pose_seed.propose_global', side_effect=_obs), \
                 mock.patch.object(ct.tcp.time, 'monotonic', side_effect=lambda: t[0]):
                n._try_global_pose_seed()

            if expect_second_call:
                self.assertEqual(len(calls), 2, 'Fresh post-turn scan should run 2nd propose_global')
                self.assertGreaterEqual(calls[1]['laser'], 103.0)
                self.assertLessEqual(calls[1]['age'], 0.6)
                self.assertTrue(calls[1]['vf'])
            else:
                self.assertEqual(len(calls), 1,
                                 'Pre-turn/stale scan (102.9) must NOT reach 2nd propose_global: %s' % calls)

    def test_r1m5_invalid_and_degraded_frames_blocked_in_docking_streak_and_handoff(self):
        """R1-M5 Round-2 regression: degraded/frame_invalid/coco-not-ready frames with centered
        couch boxes must never confirm docking, issue forward vx, pass _seen_streak_ok, or trigger handoff."""
        import json
        def _send_pkt(n, idx, ts, extra):
            pkt = {
                'publisher_session': 'audit', 'model_generation': 1, 'frame_id': idx,
                'capture_stamp': ts, 'capture_age_sec': 0.01,
                'frame_width': 640, 'frame_height': 480,
                'coco_loaded': True, 'coco_inference_ok': True,
                'detections': [{'label': 'couch', 'confidence': 0.91, 'bbox': [94, 100, 546, 405]}],
            }
            pkt.update(extra)
            n._yolo_detections_cb(NS(data=json.dumps(pkt)))

        for with_target in (False, True):
            for dist in (0.90, 1.60):
                for flags in ({}, {'degraded': True}, {'frame_invalid': True},
                              {'coco_loaded': False}, {'coco_inference_ok': False}):
                    n = ct.tcp.TcpControlServer()
                    clk = [100.0, 0]
                    n._ros_seconds = lambda: clk[0]
                    n._cancelled = lambda: clk[0] >= 101.5
                    n._health_ok = lambda: True
                    n._heading_change = lambda cap: 0.0
                    n._paired_target_ranges = lambda *args: (dist, clk[1], dist, 0.01, 0.02)
                    if with_target:
                        n._dock_map_target = (dist, 0.0)
                        n.robot_pose = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
                        n._pose_fresh = lambda: True

                    def _feed(dt):
                        clk[0] += 0.21
                        clk[1] += 1
                        _send_pkt(n, clk[1], clk[0] - 0.01, flags)

                    n._wait_cancel = _feed
                    with mock.patch.object(ct.tcp.time, 'monotonic', side_effect=lambda: clk[0]):
                        _feed(0)
                        ok, detail = n._visual_servo_dock('沙发', ['couch'])
                        streak_ok, _ = n._seen_streak_ok(['couch'])
                        ho_streak, _, _ = n._handoff_track(['couch'])
                    max_vx = max([m.linear.x for m in n.cmd_vel_pub.msgs] + [0.0])
                    if flags:
                        self.assertFalse(ok, 'Invalid flags=%s dist=%.2f must fail dock: %s' % (flags, dist, detail))
                        self.assertEqual(max_vx, 0.0, 'Invalid flags=%s dist=%.2f must emit zero vx' % (flags, dist))
                        self.assertFalse(streak_ok, 'Invalid flags=%s must fail _seen_streak_ok' % flags)
                        self.assertEqual(ho_streak, 0, 'Invalid flags=%s must block _handoff_track' % flags)
                    elif dist == 0.90:
                        self.assertTrue(ok, 'Healthy positive control at 0.90m must dock: %s' % detail)
                        self.assertTrue(streak_ok)
                        self.assertGreaterEqual(ho_streak, 3)

    def test_zero_angle_spin_publishes_zero_twist(self):
        """_spin_angle(0) must actually publish a zero Twist when recording zero_vel_published=True."""
        n = ct.tcp.TcpControlServer()
        calls = []
        n.cmd_vel_pub.publish = calls.append
        tr = {}
        self.assertTrue(n._spin_angle(0.0, trace=tr))
        self.assertTrue(tr['zero_vel_published'])
        self.assertEqual(len(calls), 1)
        self.assertEqual((calls[0].linear.x, calls[0].angular.z), (0.0, 0.0))

    def test_r1_m1_mixed_subthreshold_and_missing_fields_block_neg_vis(self):
        """R1-M1: mixed [0.90 person + 0.42 refrigerator], missing bbox/conf, or missing flags must NOT trigger neg-vis."""
        g, grid, res = _make_symmetric_twin_grid()
        lm_map = {'refrigerator': [{'x': 5.6, 'y': 2.2, 'confidence': 0.9, 'obs_count': 30, 'verified': True}]}
        landmarks = gps.extract_semantic_landmarks(lm_map)
        scan = _raycast_scan(g, res, 3.9, 2.2, 0.0)
        strong = {'label': 'refrigerator', 'confidence': 0.90, 'bbox': [260, 120, 380, 360]}
        weak = dict(strong, confidence=0.42)
        person = {'label': 'person', 'confidence': 0.90, 'bbox': [1, 200, 70, 340]}

        def _run_case(dets, drop_flags=False):
            n = ct.tcp.TcpControlServer()
            n._ros_seconds = lambda: 500.0
            n._paired_target_ranges = lambda cap, b: (1.70, 0.0, 1.70, 0.0, 0.0)
            pkt = {
                'publisher_session': 'r1m1', 'model_generation': 1, 'frame_id': 1,
                'capture_stamp': 499.5, 'capture_age_sec': 0.01,
                'frame_width': 640, 'frame_height': 480,
                'coco_loaded': True, 'coco_inference_ok': True, 'detections': dets,
            }
            if drop_flags:
                del pkt['coco_loaded'], pkt['coco_inference_ok']
            n._yolo_detections_cb(NS(data=json.dumps(pkt)))
            obs, vf, meta = n._collect_live_semantic_bundle(min_capture=499.2, scan_stamp=499.5)
            diag = {}
            prop, st, _ = gps.propose_global(
                grid, scan, (0.0, 0.0, 0.0), semantic_landmarks=landmarks,
                live_observations=obs, mode='semantic', diagnostics=diag,
                visual_frame_valid=vf, suppressed_neg_labels=meta.get('suppressed_neg_labels'))
            return vf, diag.get('neg_vis_allowed'), st, prop

        # Blocked cases
        for dets, drop in (
            ([weak, person], False),
            ([{'label': 'refrigerator', 'confidence': 0.91}], False),
            ([{'label': 'refrigerator', 'bbox': strong['bbox']}], False),
            ([], True),
        ):
            vf, neg, st, prop = _run_case(dets, drop_flags=drop)
            self.assertFalse(vf)
            self.assertFalse(neg)
            self.assertEqual(st, 'ambiguous')
            self.assertIsNone(prop)
        # Positive & valid-empty controls preserved
        vf_s, _, st_s, prop_s = _run_case([strong])
        self.assertTrue(vf_s)
        self.assertEqual(st_s, 'accepted_semantic')
        self.assertLess(math.hypot(prop_s['x'] - 3.9, prop_s['y'] - 2.2), 0.25)
        vf_e, neg_e, _, _ = _run_case([])
        self.assertTrue(vf_e)
        self.assertTrue(neg_e)

    def test_r1_m2_pre_match_stale_scan_blocked_and_recovery_re_paired(self):
        """R1-M2: scan aging past 0.60s during visual wait must abort match; fresh dual-stream must recover."""
        g, grid, res = _make_symmetric_twin_grid()
        lm_map = {'refrigerator': [{'x': 5.6, 'y': 2.2, 'confidence': 0.9, 'obs_count': 30, 'verified': True}]}

        def _run_stream(incoming):
            n = ct.tcp.TcpControlServer()
            t = [100.0]
            calls = []
            n.global_seed_mode = 'semantic'
            n.reloc_max_peeks = 0
            n._cancelled = lambda: False
            n._ros_seconds = lambda: t[0]
            n._read_semantic_map = lambda: lm_map
            n._latest_grid = grid
            n._laser_pose_in_base = lambda msg: (0.0, 0.0, 0.0)

            def _pub_scan(st):
                sc = _raycast_scan(g, res, 3.9, 2.2, 0.0)
                sc.header = NS(stamp=NS(to_sec=lambda: st), seq=int(st * 10))
                n._scan_cb(sc)

            def _wait(dt):
                t[0] += dt
                if incoming != 'none' and t[0] >= 100.50 and not n._yolo_history:
                    pkt = {
                        'publisher_session': 'r1m2', 'model_generation': 1, 'frame_id': 1,
                        'capture_stamp': 100.49, 'capture_age_sec': 0.01,
                        'frame_width': 640, 'frame_height': 480,
                        'coco_loaded': True, 'coco_inference_ok': True, 'detections': [],
                    }
                    n._yolo_detections_cb(NS(data=json.dumps(pkt)))
                    if incoming == 'both':
                        _pub_scan(100.49)

            def _obs(cg, sc, ls, **kw):
                calls.append((round(t[0], 3), n._scan_stamp_sec(sc), round(n._scan_age(), 3), kw['visual_frame_valid']))
                return None, 'ambiguous', 'stub'

            n._wait_cancel = _wait
            with mock.patch.object(ct.tcp.time, 'monotonic', side_effect=lambda: t[0]), \
                    mock.patch('global_pose_seed.propose_global', side_effect=_obs):
                _pub_scan(99.90)
                n._try_global_pose_seed()
            return calls

        self.assertEqual(_run_stream('none'), [])
        self.assertEqual(_run_stream('camera'), [])
        both = _run_stream('both')
        self.assertEqual(len(both), 1)
        self.assertLessEqual(both[0][2], 0.60)
        self.assertTrue(both[0][3])

    def test_r1_m5_newer_degraded_null_and_int_zero_cut_old_votes_and_recover(self):
        """R1-M5: newer detections=null / no_flags / int_zero must supersede old valid frame and allow clean recovery."""
        def _mk(idx, ts, dets):
            return {
                'publisher_session': 'r1m5', 'model_generation': 1, 'frame_id': idx,
                'capture_stamp': ts, 'capture_age_sec': 0.01,
                'frame_width': 640, 'frame_height': 480,
                'coco_loaded': True, 'coco_inference_ok': True, 'detections': dets,
            }

        box = [{'label': 'couch', 'confidence': 0.91, 'bbox': [94, 100, 546, 405]}]
        for fault_kind in ('degraded_null', 'no_flags', 'int_zero'):
            n = ct.tcp.TcpControlServer()
            t = [100.0, 0]
            n._ros_seconds = lambda: t[0]
            n._cancelled = lambda: t[0] >= 101.50
            n._health_ok = lambda: True
            n._heading_change = lambda cap: 0.0
            n._paired_target_ranges = lambda *a: (1.60, t[1], 1.60, 0.01, 0.02)

            def _feed(dt):
                t[0] += 0.21
                t[1] += 1
                p = _mk(2 * t[1], t[0] - 0.02, box)
                if fault_kind == 'no_flags':
                    del p['coco_loaded'], p['coco_inference_ok']
                elif fault_kind == 'int_zero':
                    p['coco_inference_ok'] = 0
                n._yolo_detections_cb(NS(data=json.dumps(p)))
                if fault_kind == 'degraded_null':
                    p2 = _mk(2 * t[1] + 1, t[0] - 0.01, None)
                    p2.update(degraded=True, coco_inference_ok=False)
                    n._yolo_detections_cb(NS(data=json.dumps(p2)))

            n._wait_cancel = _feed
            with mock.patch.object(ct.tcp.time, 'monotonic', side_effect=lambda: t[0]):
                _feed(0)
                ok, _ = n._visual_servo_dock('couch', ['couch'])
                st_ok, _ = n._seen_streak_ok(['couch'])
                ho, _, _ = n._handoff_track(['couch'])
            self.assertFalse(ok, fault_kind)
            self.assertFalse(st_ok, fault_kind)
            self.assertEqual(ho, 0, fault_kind)
            self.assertEqual(max([m.linear.x for m in n.cmd_vel_pub.msgs] + [0.0]), 0.0, fault_kind)

            # Verify clean recovery once healthy packets resume
            for k in range(3):
                t[0] += 0.20
                t[1] += 1
                with mock.patch.object(ct.tcp.time, 'monotonic', side_effect=lambda: t[0]):
                    n._yolo_detections_cb(NS(data=json.dumps(_mk(100 + k, t[0] - 0.01, box))))
            with mock.patch.object(ct.tcp.time, 'monotonic', side_effect=lambda: t[0]):
                self.assertTrue(n._seen_streak_ok(['couch'])[0], 'recovery failed after %s' % fault_kind)

    def test_v10112_null_label_y_bounds_and_bad_meta_barrier_protect_delayed_old(self):
        """v10.11.2 P0: block label=None, y-outside/off-image bboxes, newer bad-metadata faults while ignoring delayed_old."""
        # 1. label=None must be rejected as malformed and NEVER trigger neg-vis
        g, grid, res = _make_symmetric_twin_grid()
        lm_map = {'refrigerator': [{'x': 5.6, 'y': 2.2, 'confidence': 0.9, 'obs_count': 30, 'verified': True}]}
        landmarks = gps.extract_semantic_landmarks(lm_map)
        scan = _raycast_scan(g, res, 3.9, 2.2, 0.0)
        n0 = ct.tcp.TcpControlServer()
        n0._ros_seconds = lambda: 500.0
        n0._paired_target_ranges = lambda cap, b: (1.70, 0.0, 1.70, 0.0, 0.0)
        pkt0 = {
            'publisher_session': 'r3s6', 'model_generation': 1, 'frame_id': 1,
            'capture_stamp': 499.5, 'capture_age_sec': 0.01,
            'frame_width': 640, 'frame_height': 480,
            'coco_loaded': True, 'coco_inference_ok': True,
            'detections': [{'label': None, 'confidence': 0.90, 'bbox': [260, 120, 380, 360]}],
        }
        n0._yolo_detections_cb(NS(data=json.dumps(pkt0)))
        obs0, vf0, meta0 = n0._collect_live_semantic_bundle(min_capture=499.2, scan_stamp=499.5)
        d0 = {}
        prop0, st0, _ = gps.propose_global(
            grid, scan, (0.0, 0.0, 0.0), semantic_landmarks=landmarks,
            live_observations=obs0, mode='semantic', diagnostics=d0,
            visual_frame_valid=vf0, suppressed_neg_labels=meta0.get('suppressed_neg_labels'))
        self.assertFalse(vf0)
        self.assertFalse(d0.get('neg_vis_allowed'))
        self.assertEqual(st0, 'ambiguous')
        self.assertIsNone(prop0)

        # 2. y_outside, y_off_image, bad_age, future, missing_age cut off old votes; boundary & delayed_old still pass!
        def _mk(idx, ts, bbox):
            return {
                'publisher_session': 'r3s6', 'model_generation': 1, 'frame_id': idx,
                'capture_stamp': ts, 'capture_age_sec': 0.01,
                'frame_width': 640, 'frame_height': 480,
                'coco_loaded': True, 'coco_inference_ok': True,
                'detections': [{'label': 'couch', 'confidence': 0.91, 'bbox': bbox}],
            }

        for mode in ('y_outside', 'y_off_image', 'bad_age', 'future', 'missing_age', 'boundary_ok', 'delayed_old'):
            for dist in (0.90, 1.60):
                n = ct.tcp.TcpControlServer()
                t = [100.0, 0]
                n._ros_seconds = lambda: t[0]
                n._cancelled = lambda: t[0] >= 101.50
                n._health_ok = lambda: True
                n._heading_change = lambda cap: 0.0
                n._paired_target_ranges = lambda *a: (dist, t[1], dist, 0.01, 0.02)

                def _feed(dt):
                    t[0] += 0.21
                    t[1] += 1
                    bb = [94, 100, 546, 405]
                    if mode == 'y_outside':
                        bb = [94, 520, 546, 720]
                    elif mode == 'y_off_image':
                        bb = [94, 100, 546, 2000]
                    elif mode == 'boundary_ok':
                        bb = [0, 0, 640, 480]
                    n._yolo_detections_cb(NS(data=json.dumps(_mk(2 * t[1], t[0] - 0.02, bb))))
                    if mode in ('bad_age', 'future', 'missing_age'):
                        newer = _mk(2 * t[1] + 1, t[0] - 0.01, [94, 100, 546, 405])
                        newer.update(degraded=True, coco_inference_ok=False, detections=None)
                        if mode == 'bad_age':
                            newer['capture_age_sec'] = -0.01
                        elif mode == 'future':
                            newer['capture_stamp'] = t[0] + 0.08
                        elif mode == 'missing_age':
                            del newer['capture_age_sec']
                        n._yolo_detections_cb(NS(data=json.dumps(newer)))
                    elif mode == 'delayed_old':
                        old = _mk(2 * t[1] - 1, t[0] - 0.08, [94, 100, 546, 405])
                        old.update(degraded=True, coco_inference_ok=False, detections=None)
                        n._yolo_detections_cb(NS(data=json.dumps(old)))

                n._wait_cancel = _feed
                with mock.patch.object(ct.tcp.time, 'monotonic', side_effect=lambda: t[0]):
                    _feed(0)
                    ok, _ = n._visual_servo_dock('couch', ['couch'])
                    st_ok, _ = n._seen_streak_ok(['couch'])
                    ho, _, _ = n._handoff_track(['couch'])
                vx = max([m.linear.x for m in n.cmd_vel_pub.msgs] + [0.0])
                if mode in ('boundary_ok', 'delayed_old'):
                    self.assertTrue(st_ok, '%s dist=%.2f must preserve healthy streak' % (mode, dist))
                    self.assertGreaterEqual(ho, 3, '%s dist=%.2f must preserve handoff' % (mode, dist))
                    if dist == 0.90:
                        self.assertTrue(ok, '%s at 0.90m must dock' % mode)
                else:
                    self.assertFalse(ok, '%s dist=%.2f must fail dock' % (mode, dist))
                    self.assertFalse(st_ok, '%s dist=%.2f must fail streak' % (mode, dist))
                    self.assertEqual(ho, 0, '%s dist=%.2f must block handoff' % (mode, dist))
                    self.assertEqual(vx, 0.0, '%s dist=%.2f must emit zero vx' % (mode, dist))
                    # Verify clean recovery after fault barrier
                    for k in range(3):
                        t[0] += 0.20
                        with mock.patch.object(ct.tcp.time, 'monotonic', side_effect=lambda: t[0]):
                            n._yolo_detections_cb(NS(data=json.dumps(_mk(200 + k, t[0] - 0.01, [94, 100, 546, 405]))))
                    with mock.patch.object(ct.tcp.time, 'monotonic', side_effect=lambda: t[0]):
                        self.assertTrue(n._seen_streak_ok(['couch'])[0], 'recovery failed after %s' % mode)

    def test_v10120_exterior_halo_rejected_and_interior_preserved(self):
        """v10.12.0: Exterior ray-leaked free cells outside walls (enclosure<0.50) are rejected."""
        res = 0.05
        w, h = 160, 160  # 8m x 8m grid surrounded by unknown (-1)
        cells = np.full((h, w), -1, dtype=np.int16)
        # Interior room x in [2.5, 5.5], y in [2.5, 5.5]
        x0, x1 = int(2.5 / res), int(5.5 / res)
        y0, y1 = int(2.5 / res), int(5.5 / res)
        cells[y0:y1, x0:x1] = 0
        # Exterior ray-leaked halo outside west wall x in [0.5, 2.4]
        cells[y0:y1, int(0.5 / res):x0] = 0
        # Walls around interior room
        cells[y0 - 1:y0 + 1, x0:x1] = 100
        cells[y1 - 1:y1 + 1, x0:x1] = 100
        cells[y0:y1, x0 - 1:x0 + 1] = 100
        cells[y0:y1, x1 - 1:x1 + 1] = 100
        self.assertFalse(gps._is_exterior_halo_pose(cells, w, h, res, 0.0, 0.0, 4.0, 4.0))
        self.assertTrue(gps._is_exterior_halo_pose(cells, w, h, res, 0.0, 0.0, 1.5, 4.0))
        # A scan taken outside the west wall facing east cannot be accepted because exterior halo is filtered
        scan_ext = _raycast_scan(cells, res, 2.0, 4.0, 0.0)
        grid = (w, h, res, 0.0, 0.0, cells.ravel().tolist())
        prop, st, _ = gps.propose_global(grid, scan_ext, (0.0, 0.0, 0.0), mode='geo')
        if prop is not None:
            self.assertGreaterEqual(prop['x'], 2.5, 'must never propose exterior halo pose outside x=2.5')

    def test_v10120_low_geo_hypothesis_not_promoted_by_single_semantic_hit(self):
        """v10.12.0: Weak geometric fit (frac<0.72 / geo<0.58) must NOT be accepted via single semantic match."""
        g, grid, res = _make_symmetric_twin_grid()
        # Corrupt 35% of beams so top_frac < 0.72 and top_geo < 0.58
        scan = _raycast_scan(g, res, 3.9, 2.2, 0.0)
        bad_ranges = list(scan.ranges)
        for i in range(0, len(bad_ranges), 3):
            bad_ranges[i] = 0.40  # spurious short hits
        scan_bad = NS(
            header=scan.header, angle_min=scan.angle_min, angle_increment=scan.angle_increment,
            range_min=scan.range_min, range_max=scan.range_max, ranges=bad_ranges,
        )
        lms = gps.extract_semantic_landmarks({
            'refrigerator': [{'x': 5.6, 'y': 2.2, 'confidence': 0.9, 'obs_count': 20, 'verified': True}]
        })
        live = [{'label': 'refrigerator', 'bearing': 0.0, 'confidence': 0.85, 'range': 1.7}]
        diag = {}
        prop, st, _ = gps.propose_global(
            grid, scan_bad, (0.0, 0.0, 0.0), semantic_landmarks=lms,
            live_observations=live, mode='semantic', diagnostics=diag, visual_frame_valid=True)
        self.assertIsNone(prop, 'Weak geometric match must not be promoted: diag=%s' % diag)
        self.assertIn(st, ('ambiguous', 'weak'))

    def test_v10120_amcl_fallback_rejects_weak_local_minimum_after_high_match_global_ambiguity(self):
        """v10.12.0: If global solver proved >=85% ambiguous peak, AMCL fallback scoring 72% must be rejected."""
        n = ct.tcp.TcpControlServer()
        n.reloc_spin_enabled = True
        n.localization = 'amcl'
        n.reloc_mode = 'global'
        n.local_seed_enabled = True
        n.reloc_max_attempts = 1
        n.reloc_settle = 0.0
        n._cancel_goals = lambda: None
        n._load_nav_origin = lambda: None
        n._try_local_pose_seed = lambda: False
        def _fake_global():
            n._last_global_seed_ambiguous_top_frac = 0.95
            return False
        n._try_global_pose_seed = _fake_global
        n._request_global_localization = lambda: True
        n._request_nomotion_update = lambda times=1: None
        n._spin_once = lambda watch_cats=None: None
        n._wait_cancel = lambda dt: None
        n._reloc_converged = lambda: True
        n._pose_fresh = lambda: True
        n._push_json = lambda d: None
        # Weak 72% AMCL local minimum (130/180 = 72.22% < 95% - 7% = 88%) -> rejected!
        n._confirm_scan_alignment = lambda: (True, 'endpoint match 72% (130/180, distance <= 0.30m, required 60%)')
        ok_bad, msg_bad = n._relocalize_spin()
        self.assertFalse(ok_bad, '72%% AMCL fallback must be rejected after 95%% global peak: %s' % msg_bad)
        self.assertIn('below global ambiguous peak', msg_bad)
        # Competitive 90% AMCL convergence (>= 95% - 7% = 88%) -> accepted!
        n._confirm_scan_alignment = lambda: (True, 'endpoint match 90% (162/180, distance <= 0.30m, required 60%)')
        ok_good, _ = n._relocalize_spin()
        self.assertTrue(ok_good)

    def test_v10120_search_unfreezes_when_facing_map_target_and_smooth_outer_entry(self):
        """v10.12.0: SEARCH pans slowly (vx=0) when already facing map target; smooth outer-band entry does not error."""
        n = ct.tcp.TcpControlServer()
        n._health_ok = lambda: True
        n._pose_fresh = lambda: True
        n.robot_pose = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
        n._dock_map_target = (1.5, 0.0)  # angle = 0.0 (<= 0.14 rad!)
        t = [100.0, 0]
        n._ros_seconds = lambda: t[0]
        n._cancelled = lambda: t[1] >= 12
        n._heading_change = lambda cap: 0.0
        def _wait(dt):
            t[0] += 0.11
            t[1] += 1
        n._wait_cancel = _wait
        def _parse_lost(*a):
            n._parsed_observation = {'id': ('s', 1, t[1]), 'capture': t[0] - 0.02, 'det_age': 0.02}
            return False, None, None, False
        n._parse_latest_frame = _parse_lost
        n._paired_target_ranges = lambda *a: (1.50, t[1], 1.50, 0.0, 0.02)
        with mock.patch.object(ct.tcp.time, 'monotonic', side_effect=lambda: t[0]):
            n._visual_servo_dock('couch', ['couch'])
        wzs = [m.angular.z for m in n.cmd_vel_pub.msgs]
        vxs = [m.linear.x for m in n.cmd_vel_pub.msgs]
        self.assertTrue(all(v == 0.0 for v in vxs), 'SEARCH must never emit forward vx')
        self.assertEqual(wzs[0], 0.0, 'First lost frame must hold wz=0 for delay absorption')
        self.assertTrue(any(0.05 <= abs(w) <= 0.22 + 1e-6 for w in wzs),
                        'SEARCH must pan slowly instead of freezing at wz=0 when facing map target: %s' % wzs)

        # Smooth outer-band crossing (laser_d=1.23 > hi=1.20, current_d=1.19 <= hi, diff=0.04 <= 0.10):
        # must NOT reject as range mismatch, and must NOT dock on that frame.
        n2 = ct.tcp.TcpControlServer()
        n2._health_ok = lambda: True
        n2._pose_fresh = lambda: True
        n2.robot_pose = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
        n2._dock_map_target = (1.20, 0.0)
        t2 = [200.0, 0]
        n2._ros_seconds = lambda: t2[0]
        n2._cancelled = lambda: t2[1] >= 2
        n2._heading_change = lambda cap: 0.0
        n2._wait_cancel = lambda dt: (t2.__setitem__(0, t2[0] + 0.15), t2.__setitem__(1, t2[1] + 1))
        def _parse_seen(*a):
            n2._parsed_observation = {'id': ('s', 1, t2[1]), 'capture': t2[0] - 0.05, 'det_age': 0.05,
                                      'det': {'label': 'couch', 'confidence': 0.85, 'bbox': [140, 120, 500, 420]},
                                      'target_id': 1, 'hysteresis': False}
            return True, 0.0, 0.56, False
        n2._parse_latest_frame = _parse_seen
        n2._paired_target_ranges = lambda *a: (1.23, t2[1], 1.19, 0.0, 0.02)
        with mock.patch.object(ct.tcp.time, 'monotonic', side_effect=lambda: t2[0]):
            ok2, detail2 = n2._visual_servo_dock('couch', ['couch'])
        self.assertFalse(ok2)
        self.assertNotIn('采集时与当前激光距离不一致', detail2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
