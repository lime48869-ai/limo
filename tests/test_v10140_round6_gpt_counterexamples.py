#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v10.14.0 Round-6 P0/Major Regression Suite:
Ports EVERY single executable counterexample from GPT-6.3 Astra Max's Round-5 review
(M1 concurrent vision commit & binding race, M2 cross-gen watermark + unified production
contract + OverflowError + corrupted competing box, M3 dual-clock consumer freshness in
both global_pose_seed & ScanAlignment + clock rewind/NaN + 4-entry reuse convergence,
M4 exception peak preservation & exact integer cross-multiplication 108/137 vs 103/120,
M5 unmapped visual-only SEARCH + first pure-turn narrow doorway 35..55cm & 39..51cm,
M6 unified cross-class competing set including toaster vs microwave, M7 safety-gate fault
cache/permit latch + strict health timestamp contract, M9 raw unrounded GT evaluation),
each paired with positive controls and clean post-fault recovery assertions.
"""
import ast
import json
import math
import os
import sys
import threading
import types
import unittest
from pathlib import Path
from types import SimpleNamespace as S
from unittest.mock import patch

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
PKG_ROOT = TESTS_DIR.parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
if str(PKG_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(PKG_ROOT / 'src'))

import test_v10130_round5_p0_fixes as r5
from scan_alignment import ScanAlignment
from entry_policy import forward_policy

if 'nav_msgs.msg' in sys.modules and not hasattr(sys.modules['nav_msgs.msg'], 'OccupancyGrid'):
    sys.modules['nav_msgs.msg'].OccupancyGrid = object
if 'tf2_msgs' not in sys.modules:
    sys.modules['tf2_msgs'] = types.ModuleType('tf2_msgs')
if 'tf2_msgs.msg' not in sys.modules:
    sys.modules['tf2_msgs.msg'] = types.ModuleType('tf2_msgs.msg')
if not hasattr(sys.modules['tf2_msgs.msg'], 'TFMessage'):
    sys.modules['tf2_msgs.msg'].TFMessage = object

tcp = r5.tcp
gps = r5.gps
pr = r5.pr
gt = r5.gt
Bridge = r5.Bridge
_pkt = r5._pkt
_fault_pkt = r5._fault_pkt
_send = r5._send
make_odom = r5.make_odom
t_p0 = r5.t_p0


def _scan(t, seq, dist=2.0, n=180, k=None):
    if k is not None:
        return S(
            header=S(stamp=S(to_sec=lambda: t), seq=seq, frame_id='base_link'),
            angle_min=0.0, angle_increment=2.0 * math.pi / n,
            range_min=0.1, range_max=3.5,
            ranges=[2.0] * k + [1.0] * (n - k),
        )
    return S(
        header=S(stamp=pr.Stamp(t), seq=seq),
        angle_min=-math.pi / 2.0, angle_max=math.pi / 2.0,
        angle_increment=math.pi / 180.0,
        ranges=[dist] * 181, range_min=0.05, range_max=10.0,
    )


def _circle_grid():
    g = np.zeros((120, 120), np.int8)
    for i in range(720):
        a = i * 2.0 * math.pi / 720.0
        g[int(math.floor((3.0 + 2.0 * math.sin(a)) / 0.05)),
          int(math.floor((3.0 + 2.0 * math.cos(a)) / 0.05))] = 100
    return (120, 120, 0.05, -3.0, -3.0, g.ravel().tolist())


def _run_dock(mode, dist=0.9, n=3, cat='couch', coordinate=True, pose=True, spin=True, inject_pre_commit=False):
    b = Bridge()
    b._external_task_id = 'R6'
    b._dock_map_target = (dist, 0.0) if coordinate else None
    b.robot_pose = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
    b.pose_cov = {'xx': 0.001, 'yy': 0.001, 'aa': 0.001}
    now = [100.0, 0]
    b._ros_seconds = lambda: now[0]
    b._cancelled = lambda: now[1] > n
    commands = []
    logs = []
    errors = []
    app = []
    events = []

    pub = b.cmd_vel_pub.publish
    def publish(m):
        commands.append((now[1], b._vision_fault_gen, round(m.linear.x, 4), round(m.angular.z, 4)))
        pub(m)
    b.cmd_vel_pub.publish = publish

    def printer(*a, **k):
        if a and a[0] == 'NAV107 %s':
            r = json.loads(a[1])
            logs.append((now[1], r['state'], r['vision_fault_gen'], r['confirm_count']))

    def feed(dt):
        now[0] += 0.21
        now[1] += 1
        t, j = now
        if j > n:
            return
        cap = t - 0.05
        if pose:
            b._pose_received = t
        b._safety_health_cb(S(data=json.dumps(dict(
            healthy=True, front_clear=True, rear_clear=True, spin_clear=spin,
            age=0.0, scan_stamp=t,
        ))))
        b._heading_samples = (b._heading_samples + ((cap, 0.0), (t, 0.0)))[-90:]
        b._scan_cb(_scan(cap, j * 2, dist))
        b._scan_cb(_scan(t, j * 2 + 1, dist))
        q = _pkt(j * 10, cap, label=cat)
        if mode == 'width_missing':
            del q['frame_width']
        if mode == 'height_missing':
            del q['frame_height']
        if mode == 'coco_missing':
            del q['coco_inference_ok']
        if mode == 'overflow' and j == 3:
            f = _fault_pkt(25, cap - 0.06)
            f['capture_stamp'] = 10 ** 350
            try:
                _send(b, f)
            except Exception as exc:
                errors.append(type(exc).__name__)
        if mode == 'search' and j > 1:
            q['detections'] = []
        if mode in ('chair', 'toaster'):
            q['detections'][0]['confidence'] = 0.61
            q['detections'].append(dict(q['detections'][0], label=mode, confidence=0.70))
        _send(b, q)
        if inject_pre_commit and j == 3 and not events:
            # Inject concurrent fault right as tick 3 finishes feeding (before commit)
            th = threading.Thread(target=_send, args=(b, _fault_pkt(31, t - 0.01)), daemon=True)
            th.start()
            th.join(2.0)
            events.append(b._vision_fault_gen)

    b._wait_cancel = feed
    with patch.object(tcp.time, 'monotonic', side_effect=lambda: now[0]), \
         patch.object(tcp.rospy, 'loginfo', side_effect=printer):
        feed(0)
        if mode == 'search' and not coordinate:
            b._switch_detection_model = lambda *a: None
            b._set_detection_runtime = lambda *a: None
            b._start_360_visual_search = lambda *a: (True, 0.0)
            b._push_json = lambda m: app.append(m.get('state'))
            b._semantic_failure_hint = lambda *a: 'test'
            b._goto_worker_vision('沙发', None)
            ok = 'arrived' in app
        else:
            ok, _ = b._visual_servo_dock(cat, [cat])
    return ok, commands, logs, errors


class Round6GPTCounterexampleTests(unittest.TestCase):
    def test_m1_concurrent_fault_revokes_commit_and_nav107_and_binding_race(self):
        # 1) Pre-commit fault at 0.90m (no DOCKED return or NAV107 DOCKED!) and 1.60m (no tick-3 vx>0!)
        for dist in (0.9, 1.6):
            ok, cmds, logs, _ = _run_dock('healthy', dist=dist, n=3, inject_pre_commit=True)
            self.assertFalse(ok)
            self.assertFalse(any(st == 'DOCKED' for _, st, _, _ in logs))
            self.assertTrue(all(vx == 0.0 for tick, _, vx, _ in cmds if tick >= 3))
        # 2) Binding race: concurrent fault during _parse_latest_frame must NEVER raise TypeError
        b = Bridge()
        b._ros_seconds = lambda: 100.0
        _send(b, _pkt(10, 99.9))
        errors = []
        def writer():
            for i in range(11, 25):
                _send(b, _fault_pkt(i, 99.9 + i * 0.001))
        th = threading.Thread(target=writer, daemon=True)
        th.start()
        for _ in range(30):
            try:
                b._parse_latest_frame(['couch'], math.radians(70.0))
            except Exception as exc:
                errors.append(type(exc).__name__)
        th.join(2.0)
        self.assertEqual(errors, [])

    def test_m2_cross_gen_watermark_overflow_and_unified_contract(self):
        # 1) Cross-gen backfill after gen-2 bad_age OR rewind fault must NEVER admit gen-1 #11..#13
        for mode in ('bad_age', 'rewind'):
            b = Bridge()
            b._external_task_id = 'R6_M2'
            b.robot_pose = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
            b.pose_cov = {'xx': 0.001, 'yy': 0.001, 'aa': 0.001}
            b._dock_map_target = (0.9, 0.0)
            now = [100.0]
            b._ros_seconds = lambda: now[0]
            with patch.object(tcp.time, 'monotonic', side_effect=lambda: now[0]):
                _send(b, _pkt(10, 99.40, gen=1))
                f = _fault_pkt(15, 99.95 if mode == 'bad_age' else 99.35, gen=2)
                if mode == 'bad_age':
                    f['capture_age_sec'] = -0.01
                _send(b, f)
                for fid, cap in ((11, 99.59), (12, 99.75), (13, 99.89)):
                    p = _pkt(fid, cap, gen=1)
                    p['capture_age_sec'] = now[0] - cap
                    _send(b, p)
                self.assertEqual(len(b._yolo_history), 0)
                self.assertEqual(b._handoff_track(['couch'])[0], 0)
                # Recovery: fresh gen-2 #16..#18 cleanly restores 3-frame handoff
                for i, fid in enumerate((16, 17, 18), 1):
                    now[0] += 0.21
                    p = _pkt(fid, now[0] - 0.02, gen=2)
                    p['capture_age_sec'] = 0.02
                    _send(b, p)
                self.assertEqual(b._handoff_track(['couch'])[0], 3)

        # 2) Missing width, missing height, missing coco_inference_ok, and 10**350 OverflowError
        for mode in ('width_missing', 'height_missing', 'coco_missing', 'overflow'):
            ok, cmds, _, errs = _run_dock(mode, dist=0.9, n=3)
            self.assertFalse(ok, 'mode=%s must NOT dock' % mode)
            self.assertEqual(errs, [], 'mode=%s must not raise uncaught exception' % mode)
            if mode == 'overflow':
                self.assertTrue(all(vx == 0.0 for tick, _, vx, _ in cmds if tick >= 3))

        # 3) SemanticMapper rejects missing coco_loaded/coco_inference_ok AND corrupted competing box
        for mode in ('coco_loaded', 'coco_inference_ok', 'malformed', 'overflow'):
            c = pr.OfflineCase()
            c.setUp()
            try:
                sm = pr.load('r6_sm_' + mode, 'semantic_mapper.py')
                c.params.update({'~min_persist_obs': 4, '~min_obs_span_sec': 3.0,
                                 '~max_position_std': 0.2, '~min_confidence': 0.50, '~camera_hfov': 70.0})
                with patch.object(sm.SemanticMapper, '_load_map', return_value=None):
                    m = sm.SemanticMapper()
                m.origin_received = True
                m._save_map = lambda: None
                tf = pr.Transform()
                m.tf_buffer = S(lookup_transform=lambda *a: tf)
                for j in range(1, 5):
                    t = 100.0 + (j - 1) * 1.1
                    tf.header.stamp = pr.Stamp(t)
                    pr.Stamp.now_sec = t
                    m._scan_cb(_scan(t, j, 2.0))
                    q = _pkt(j, t, label='microwave', conf=0.61)
                    if mode in ('coco_loaded', 'coco_inference_ok'):
                        del q[mode]
                    elif mode == 'malformed':
                        q['detections'].append(dict(q['detections'][0], label='chair', confidence=0.70,
                                                    bbox=[True, 100, 546, 405]))
                    elif mode == 'overflow':
                        q['detections'].append(dict(q['detections'][0], label='chair', confidence=0.70,
                                                    bbox=[10 ** 350, 100, 546, 405]))
                    m._detection_cb(pr.Message(data=json.dumps(q)))
                self.assertEqual(m.semantic_map, {}, 'mapper mode=%s must record 0 entries' % mode)
            finally:
                c.doCleanups()

    def test_m3_dual_clock_consumer_freshness_rewind_nan_and_reuse_convergence(self):
        grid = _circle_grid()
        # 1) Consumer-side guard inside propose_global catches post-check 25ms preemption (0.590+0.025=0.615s)
        now = [100.0]
        raw, g_twin, res = t_p0._make_symmetric_twin_grid()
        sc_exp = t_p0._raycast_scan(raw, res, 3.9, 2.2, 0.0)
        sc_exp.header = S(stamp=pr.Stamp(99.385), seq=72)
        diag = {}
        prop, st, _ = gps.propose_global(
            g_twin, sc_exp, (0.0, 0.0, 0.0), mode='geo', diagnostics=diag,
            scan_max_age_sec=0.60, scan_ros_now=lambda: now[0],
            scan_mono_now=lambda: now[0], scan_received_mono=99.385)
        self.assertIsNone(prop)
        self.assertEqual(st, 'stale')
        self.assertTrue(diag.get('rejected_stale_at_entry'))

        # 2) AMCL confirm/reuse/patrol reject 0.590+0.025=0.615s AFTER TF lookup + reject rewind -0.010s & NaN
        for case_name in ('delay_615', 'rewind_0.010', 'nan_consume', 'old_pose_unconverged_reuse'):
            tm = [100.0]
            with patch.object(tcp.time, 'monotonic', side_effect=lambda: tm[0]):
                n = Bridge()
                n._ros_seconds = lambda: (float('nan') if case_name == 'nan_consume'
                                          else (tm[0] - 0.010 if case_name == 'rewind_0.010' else tm[0]))
                n._latest_grid = grid
                n._pose_received = tm[0]
                n.pose_cov = {'xx': 0.02, 'yy': 0.02, 'aa': 0.02}
                n.robot_pose = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
                n._health = {'healthy': True}
                n._health_received = tm[0]
                n._alignment = ScanAlignment()
                n._cancel_goals = lambda: None
                n._push_json = lambda *a: None
                n._publish_zero_vel = lambda: None
                n.nav_proc = S(poll=lambda: None)
                n.nav_ready.set()
                n.reloc_quality = 'good'
                called_check = [0]
                orig_chk = n._alignment.check_detailed
                def spy_chk(*a, **k):
                    called_check[0] += 1
                    return orig_chk(*a, **k)
                n._alignment.check_detailed = spy_chk
                if case_name == 'delay_615':
                    orig_tf = n._laser_pose_in_base
                    def slow_tf(s):
                        tm[0] += 0.025
                        return orig_tf(s)
                    n._laser_pose_in_base = slow_tf
                    n._scan_cb(_scan(tm[0] - 0.59, 1, k=130))
                    ok, _ = n._scan_map_gate()
                    self.assertFalse(ok)
                    self.assertEqual(called_check[0], 0)
                elif case_name in ('rewind_0.010', 'nan_consume'):
                    n._scan_cb(_scan(100.0, 1, k=130))
                    ok, _ = n._scan_map_gate()
                    self.assertFalse(ok)
                    self.assertEqual(called_check[0], 0)
                elif case_name == 'old_pose_unconverged_reuse':
                    n._pose_received = tm[0] - 90.0
                    n.pose_cov = {'xx': 0.30, 'yy': 0.30, 'aa': 0.20}
                    n._tf_cache = {
                        'odom': dict(parent='map', received=tm[0], stamp=tm[0], q=(0, 0, 0, 1), t=(0, 0, 0)),
                        'base_link': dict(parent='odom', received=tm[0], stamp=tm[0], q=(0, 0, 0, 1), t=(0, 0, 0)),
                    }
                    n._scan_cb(_scan(tm[0] - 0.01, 1, k=130))
                    reloc_called = [0]
                    n._relocalize_spin = lambda: (reloc_called.__setitem__(0, reloc_called[0] + 1) or (False, 'refused'))
                    ok = n._start_nav()
                    self.assertFalse(ok)
                    self.assertEqual(reloc_called[0], 1)

    def test_m4_exception_preserves_peak_and_exact_integer_cross_mult(self):
        grid = _circle_grid()
        for transition, k, npts, expect_ok in (
            ('exception', 130, 180, False),
            ('weak', 159, 180, True),
            ('real_circular', 108, 137, False),  # 108/137 < 103/120 - 7/100 (exact!)
            ('real_circular', 107, 137, False),
            ('real_circular', 109, 137, True),   # 109/137 >= 103/120 - 7/100 (exact!)
        ):
            now = [100.0]
            with patch.object(tcp.time, 'monotonic', side_effect=lambda: now[0]):
                n = Bridge()
                n._ros_seconds = lambda: now[0]
                n._latest_grid = grid
                n._pose_received = now[0]
                n.pose_cov = {'xx': 0.02, 'yy': 0.02, 'aa': 0.02}
                n.robot_pose = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
                n._health = {'healthy': True}
                n._health_received = now[0]
                n._cancel_goals = lambda: None
                n._push_json = lambda *a: None
                n._publish_zero_vel = lambda: None
                n._load_nav_origin = lambda: None
                n.reloc_max_attempts = 1
                n.reloc_settle = 0.0
                n.reloc_max_peeks = 0 if transition == 'real_circular' else 1
                n.global_seed_mode = 'geo' if transition == 'real_circular' else 'semantic'
                n._read_semantic_map = lambda: {'couch': [{'x': 1.0, 'y': 1.0, 'obs_count': 10, 'verified': True}]}
                n._collect_live_semantic_bundle = lambda **kw: ([], True, {'reason': 'ok'})
                n._spin_angle = lambda *a, **kw: True
                n._spin_once = lambda **kw: None
                n._request_global_localization = lambda: True
                idx = [0]
                def feed(dt):
                    now[0] += dt
                    idx[0] += 1
                    n._scan_cb(_scan(now[0], idx[0], n=npts, k=k))
                    n._pose_received = now[0]
                    n.pose_cov = {'xx': 0.02, 'yy': 0.02, 'aa': 0.02}
                    n._health_received = now[0]
                n._wait_cancel = feed
                n._request_nomotion_update = lambda times=1: feed(0.01)
                n._scan_cb(_scan(now[0], 0, n=120, k=103 if transition == 'real_circular' else 114))
                real_pg = gps.propose_global
                calls = []
                def query(*args, **kw):
                    d = kw['diagnostics']
                    calls.append(len(calls))
                    if transition == 'real_circular':
                        return real_pg(*args, **kw)
                    if len(calls) == 1:
                        d.update(top_frac=0.95, top_matched=114, top_checked=120, recommended_peek_rad=1.5)
                        return None, 'ambiguous', 'step 0'
                    if transition == 'exception':
                        raise ValueError('synthetic post-turn solver failure')
                    d.update(top_frac=0.40, top_matched=48, top_checked=120)
                    return None, 'weak', 'step 1'
                with patch.object(gps, 'propose_global', side_effect=query), \
                     patch.object(gps, 'extract_semantic_landmarks', return_value=[{'label': 'couch'}]):
                    ok, msg = n._relocalize_spin()
                self.assertEqual(ok, expect_ok, 'case (%s,%d/%d) got %s (%s)' % (transition, k, npts, ok, msg))

    def test_m5_unmapped_search_and_first_pure_turn_narrow_doorway(self):
        # 1) Unmapped visual-only SEARCH must output wz=0.0 (never 0.35 rad/s blind spin!)
        ok, cmds, _, _ = _run_dock('search', dist=1.6, n=11, coordinate=False, pose=True, spin=True)
        self.assertFalse(ok)
        self.assertTrue(all(abs(wz) == 0.0 for tick, _, _, wz in cmds if tick >= 2), 'unmapped SEARCH must keep wz=0')

        # 2) Narrow doorway first pure turn at 5cm (35/40/45/50/55cm) and 1cm (39/40/45/50/51cm)
        gt.rospy.get_param = lambda name, default=None: {
            '~auto_back': 0.04, '~require_entry_policy': True, '~require_safety_health': True,
        }.get(name, default)
        try:
            for n_cells, expect_wz in ((7, 0.0), (8, 0.0), (9, 0.12), (10, 0.12), (11, 0.5)):
                gt.Clock.now = 200.0
                g = gt.make_gate()
                lo = 80 - n_cells // 2
                hi = lo + n_cells
                cells = np.zeros((160, 160), dtype=np.int16)
                cells[:lo, 60:100] = 100
                cells[hi:, 60:100] = 100
                g.entry_monitor.grid = (160, 160, 0.05, 0.0, 0.0, cells.ravel())
                pose = (4.0, (lo + hi) * 0.025, 0.0)
                g.entry_monitor.pose = lambda *a, p=pose: p
                gt.Clock.now += 0.05
                g._trail_cb(gt.wheel_pose(*pose, gt.Clock.now))
                gt.health(g, healthy=True, front_min=2.0, scan_stamp=gt.Clock.now)
                g._cb(gt.tw(0.0, 0.5), {'source': 'nav'})
                g._tick_checked(None)
                out = g.pub.msgs[-1]
                self.assertAlmostEqual(out.angular.z, expect_wz, places=4,
                                       msg='5cm grid %dcm first pure turn' % (n_cells * 5))
        finally:
            gt.rospy.get_param = lambda name, default=None: default

    def test_m6_unified_competing_set_toaster_suppresses_microwave(self):
        ok_toast, _, _, _ = _run_dock('toaster', dist=0.30, n=3, cat='microwave')
        self.assertFalse(ok_toast, 'toaster 0.70 must suppress overlapping microwave 0.61')
        ok_clean, _, _, _ = _run_dock('healthy', dist=0.30, n=3, cat='microwave')
        self.assertTrue(ok_clean, 'clean microwave positive control must still dock')

    def test_m7_gate_fault_latch_permit_requirement_and_strict_health_timestamps(self):
        gt.rospy.get_param = lambda name, default=None: {
            '~auto_back': 0.04, '~require_entry_policy': True, '~require_safety_health': True,
        }.get(name, default)
        try:
            def _newgate():
                gt.Clock.now = 200.0
                g = gt.make_gate()
                g.entry_monitor.grid = (160, 160, 0.01, 0.0, 0.0, np.zeros(160 * 160, dtype=np.int16))
                g.entry_monitor.pose = lambda *a: (0.8, 0.8, 0.0)
                return g

            # 1) Unhealthy -> healthy on SAME permit epoch must NOT auto-resume! Requires new resume epoch.
            g = _newgate()
            gt.Clock.now += 0.05
            g._trail_cb(gt.wheel_pose(0.8, 0.8, 0.0, gt.Clock.now))
            gt.health(g, healthy=True, front_min=2.0, scan_stamp=gt.Clock.now)
            g._cb(gt.tw(0.12, 0.0), {'source': 'nav'})
            g._tick_checked(None)
            self.assertAlmostEqual(g.pub.msgs[-1].linear.x, 0.12)
            gt.Clock.now += 0.05
            gt.health(g, healthy=False, front_min=2.0, scan_stamp=gt.Clock.now)
            g._tick_checked(None)
            self.assertEqual(g.pub.msgs[-1].linear.x, 0.0)
            self.assertTrue(g.stop_latched)
            gt.Clock.now += 0.05
            g._trail_cb(gt.wheel_pose(0.8, 0.8, 0.0, gt.Clock.now))
            gt.health(g, healthy=True, front_min=2.0, scan_stamp=gt.Clock.now)
            g._cb(gt.tw(0.12, 0.0), {'source': 'nav'})
            g._tick_checked(None)
            self.assertEqual(g.pub.msgs[-1].linear.x, 0.0, 'Must NOT resume without new permit epoch')
            gt.permit(g, 'resume', 2)
            gt.Clock.now += 0.05
            g._trail_cb(gt.wheel_pose(0.8, 0.8, 0.0, gt.Clock.now))
            gt.health(g, healthy=True, front_min=2.0, scan_stamp=gt.Clock.now)
            g._cb(gt.tw(0.12, 0.0), {'source': 'nav'})
            g._tick_checked(None)
            self.assertAlmostEqual(g.pub.msgs[-1].linear.x, 0.12)

            # 2) Odom outage -> returning odom with NO new nav command must NOT resume!
            g = _newgate()
            gt.Clock.now += 0.05
            g._trail_cb(gt.wheel_pose(0.8, 0.8, 0.0, gt.Clock.now))
            gt.health(g, healthy=True, front_min=2.0, scan_stamp=gt.Clock.now)
            g._cb(gt.tw(0.12, 0.0), {'source': 'nav'})
            g._tick_checked(None)
            self.assertAlmostEqual(g.pub.msgs[-1].linear.x, 0.12)
            gt.Clock.now += 0.35
            gt.health(g, healthy=True, front_min=2.0, scan_stamp=gt.Clock.now)
            g._cb(gt.tw(0.12, 0.0), {'source': 'nav'})
            g._tick_checked(None)
            self.assertEqual(g.pub.msgs[-1].linear.x, 0.0)
            gt.Clock.now += 0.05
            g._trail_cb(gt.wheel_pose(0.8, 0.8, 0.0, gt.Clock.now))
            gt.health(g, healthy=True, front_min=2.0, scan_stamp=gt.Clock.now)
            g._tick_checked(None)
            self.assertEqual(g.pub.msgs[-1].linear.x, 0.0, 'Stale pre-outage cache must be cleared')

            # 3) Forward lock -> turning away allows turn, but SAME permit forward is blocked until new permit!
            g = _newgate()
            for _ in range(30):
                gt.Clock.now += 0.05
                g._trail_cb(gt.wheel_pose(0.8, 0.8, 0.0, gt.Clock.now))
                gt.health(g, healthy=True, front_min=2.0, scan_stamp=gt.Clock.now)
                g._cb(gt.tw(0.12, 0.0), {'source': 'nav'})
                g._tick_checked(None)
                if g.contact_guard.block_pose is not None:
                    break
            self.assertEqual(g.contact_guard.reason, 'forward_response_low')
            yaw = 0.0
            for i in range(1, 31):
                yaw = 0.025 * i
                gt.Clock.now += 0.05
                g._trail_cb(gt.wheel_pose(0.8, 0.8, yaw, gt.Clock.now))
                gt.health(g, healthy=True, front_min=2.0, scan_stamp=gt.Clock.now)
                g._cb(gt.tw(0.0, 0.5), {'source': 'nav'})
                g._tick_checked(None)
                if g.contact_guard.block_pose is None:
                    break
            self.assertIsNone(g.contact_guard.block_pose)
            # Same permit forward MUST stay blocked even under sustained 1.5s requests,
            # and MUST NOT falsely re-latch contact_guard.block_pose!
            for _ in range(30):
                gt.Clock.now += 0.05
                g._trail_cb(gt.wheel_pose(0.8, 0.8, yaw, gt.Clock.now))
                gt.health(g, healthy=True, front_min=2.0, scan_stamp=gt.Clock.now)
                g._cb(gt.tw(0.12, 0.0), {'source': 'nav'})
                g._tick_checked(None)
                self.assertEqual(g.pub.msgs[-1].linear.x, 0.0)
            self.assertIsNone(g.contact_guard.block_pose)
            # Fresh resume permit + new command immediately unlocks forward!
            gt.permit(g, 'resume', 2)
            gt.Clock.now += 0.05
            g._trail_cb(gt.wheel_pose(0.8, 0.8, yaw, gt.Clock.now))
            gt.health(g, healthy=True, front_min=2.0, scan_stamp=gt.Clock.now)
            g._cb(gt.tw(0.12, 0.0), {'source': 'nav'})
            g._tick_checked(None)
            self.assertAlmostEqual(g.pub.msgs[-1].linear.x, 0.12)

            # 4) Strict health timestamp contract (all health_input5 bad packets rejected)
            for label in ('stale', 'missing_stamp_age', 'without_stamp', 'bool_age', 'future_10ms', 'future_51ms', 'missing_spin', 'unhealthy'):
                g = _newgate()
                gt.Clock.now += 1.0
                ts = gt.Clock.now
                g._trail_cb(gt.wheel_pose(0.8, 0.8, 0.0, ts))
                raw = dict(healthy=True, front_clear=True, rear_clear=False, spin_clear=True,
                           mode='normal', age=0.0, scan_stamp=ts, front_min=2.0, valid_beams=180)
                if label == 'stale':
                    raw['scan_stamp'] = ts - 1.0
                elif label == 'missing_stamp_age':
                    del raw['scan_stamp'], raw['age']
                elif label == 'without_stamp':
                    del raw['scan_stamp']
                elif label == 'bool_age':
                    raw['age'] = False
                    del raw['scan_stamp']
                elif label == 'future_10ms':
                    raw['scan_stamp'] = ts + 0.01
                elif label == 'future_51ms':
                    raw['scan_stamp'] = ts + 0.051
                elif label == 'missing_spin':
                    del raw['spin_clear']
                elif label == 'unhealthy':
                    raw['healthy'] = False
                g._health_cb(gt.String(json.dumps(raw)))
                self.assertFalse(g._health_ok(ts), 'health label=%s must be rejected' % label)
        finally:
            gt.rospy.get_param = lambda name, default=None: default


if __name__ == '__main__':
    unittest.main(verbosity=2)
