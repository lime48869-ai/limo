#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-5 (v10.13.0) comprehensive P0 regression suite.

Ports all Round-4 independent reviewer probes (r1_probe, r2_routes, bridge_trials,
r3_evidence) plus positive controls, recovery controls, multi-entry reloc checks,
cross-class overlapping furniture guards, and automatic-channel safety-gate /
narrow-doorway boundary checks.
"""
import hashlib
import inspect
import json
import math
import os
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock
import numpy as np

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.dirname(_TESTS_DIR)
_SRC_DIR = os.path.join(_PKG_ROOT, 'src')
for _p in (_TESTS_DIR, _SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import test_cruise_v108 as ct
import test_v10100_p0_audit_fixes as t_p0
import test_perception_reliability_v107 as pr
import test_cmd_vel_safety_gate as gt
from test_runtime10814 import odom as make_odom
import global_pose_seed as gps
from scan_alignment import ScanAlignment
from entry_policy import forward_policy

tcp = ct.tcp
Bridge = tcp.TcpControlServer


def _module_sha256(path_str):
    with open(path_str, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def _print_loaded_evidence():
    for mod in (tcp, gps):
        p = os.path.abspath(inspect.getsourcefile(mod))
        print('[v10.13.0-audit] loaded %s sha256=%s' % (p, _module_sha256(p)))
    for rel in ('src/scan_alignment.py', 'src/detection_server.py', 'src/semantic_mapper.py'):
        p = os.path.abspath(os.path.join(_PKG_ROOT, rel))
        print('[v10.13.0-audit] loaded %s sha256=%s' % (p, _module_sha256(p)))


def _pkt(frame_id, stamp, label='couch', conf=0.91, bbox=None, gen=1, session='R5'):
    return {
        'publisher_session': session,
        'model_generation': gen,
        'frame_id': frame_id,
        'capture_stamp': stamp,
        'capture_age_sec': 0.01,
        'frame_width': 640,
        'frame_height': 480,
        'coco_loaded': True,
        'coco_inference_ok': True,
        'frame_invalid': False,
        'degraded': False,
        'detections': [{
            'label': label,
            'confidence': conf,
            'bbox': list(bbox if bbox is not None else [94, 100, 546, 405]),
        }],
    }


def _send(bridge, payload):
    bridge._yolo_detections_cb(NS(data=json.dumps(payload)))


def _fault_pkt(frame_id, stamp, gen=1, session='R5'):
    p = _pkt(frame_id, stamp, gen=gen, session=session)
    p.update(coco_inference_ok=False, degraded=True, detections=[])
    return p


class Round5P0BRelocTests(unittest.TestCase):
    """P0-B: Decoupled local/global seed, trusted origin prior, exact 3-frame AMCL peak guard."""

    def test_launch_and_defaults_decouple_local_and_global_seeds(self):
        # Verify production launch defaults (R1-M5, R2-M1, R3-M2)
        launch_path = os.path.join(_PKG_ROOT, 'launch', '00_bridge.launch')
        root = ET.parse(launch_path).getroot()
        tcp_node = None
        for node in root.findall('node'):
            if node.attrib.get('name') == 'tcp_control_server':
                tcp_node = node
                break
        self.assertIsNotNone(tcp_node)
        params = {p.attrib['name']: p.attrib['value'] for p in tcp_node.findall('param')}
        self.assertEqual(params.get('reloc_mode'), 'global')
        self.assertEqual(params.get('local_seed_enabled'), 'false')
        self.assertEqual(params.get('origin_prior_trusted'), 'false')
        self.assertEqual(params.get('global_seed_enabled'), 'true')
        self.assertEqual(params.get('global_seed_mode'), 'semantic')

        # Verify class defaults match arbitrary placement safety
        n = Bridge()
        self.assertEqual(n.reloc_mode, 'global')
        self.assertFalse(n.local_seed_enabled)
        self.assertFalse(n.origin_prior_trusted)
        self.assertTrue(n.global_seed_enabled)
        self.assertEqual(n.global_seed_mode, 'semantic')

    def _run_amcl_route(self, local_enabled=False, origin_trusted=False, local_found=False,
                        matched=(130, 130, 130), total=180,
                        steps=(('ambiguous', 0.95),), malformed=False, use_real_scan_alignment=False):
        n = Bridge()
        n.reloc_spin_enabled = True
        n.localization = 'amcl'
        n.reloc_mode = 'global'
        n.local_seed_enabled = local_enabled
        n.origin_prior_trusted = origin_trusted
        n.global_seed_enabled = True
        n.global_seed_mode = 'semantic'
        n.reloc_max_attempts = 1
        n.reloc_settle = 0.0
        n.reloc_max_peeks = max(0, len(steps) - 1)
        n._cancel_goals = lambda: None
        n._load_nav_origin = lambda: None
        n._push_json = lambda d: None
        n._cancelled = lambda: False
        n._request_nomotion_update = lambda times=1: None
        n._spin_once = lambda watch_cats=None: None
        n._reloc_converged = lambda: True
        n._pose_fresh = lambda: True
        n._spin_angle = lambda *a, **k: True
        n._read_semantic_map = lambda: {'couch': [{'x': 1.0, 'y': 1.0, 'obs_count': 10, 'verified': True}]}
        n._collect_live_semantic_bundle = lambda **k: ([], True, {'reason': 'ok'})
        n._laser_pose_in_base = lambda s: (0.0, 0.0, 0.0)
        n.robot_pose = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
        ts = [100.0]
        n._ros_seconds = lambda: ts[0]
        n._scan_age = lambda: 0.01

        calls = []
        n._try_local_pose_seed = lambda: (calls.append('local') or local_found)
        n._request_global_localization = lambda: (calls.append('amcl') or True)

        if use_real_scan_alignment:
            # Build synthetic circular room at r=2.0m (same as bridge_trials.py)
            g0 = np.zeros((120, 120), np.int8)
            for i in range(total):
                a = i * 2.0 * math.pi / float(total)
                g0[int(math.floor((3.0 + 2.0 * math.sin(a)) / 0.05)),
                   int(math.floor((3.0 + 2.0 * math.cos(a)) / 0.05))] = 100
            n._latest_grid = (120, 120, 0.05, -3.0, -3.0, g0.ravel().tolist())
            idx = [0]

            def _feed_real(dt):
                ts[0] += dt
                if dt == 0.15 or idx[0] == 0:
                    k = min(idx[0], len(matched) - 1)
                    idx[0] += 1
                    m_cnt = matched[k]
                    n._scan_meta = {'stamp': ts[0], 'age': 0.0, 'received': ts[0], 'id': idx[0]}
                    n._latest_scan = NS(
                        header=NS(stamp=NS(to_sec=lambda s=ts[0]: s), seq=idx[0], frame_id='base_link'),
                        angle_min=0.0, angle_increment=2.0 * math.pi / float(total),
                        range_min=0.1, range_max=3.5,
                        ranges=[2.0] * m_cnt + [1.0] * (total - m_cnt),
                    )

            n._wait_cancel = _feed_real
            _feed_real(0.0)
            n._wait_fresh_scan = lambda **kw: (n._latest_scan, ts[0], 0.0)
        else:
            n._latest_grid = object()
            n._latest_scan = NS(header=NS(stamp=NS(to_sec=lambda: ts[0]), seq=1))
            n._scan_meta = {'id': 0, 'stamp': ts[0], 'age': 0.0, 'received': ts[0]}
            n._wait_fresh_scan = lambda **kw: (n._latest_scan, ts[0], 0.0)

            def _gate(scan_snapshot=None):
                i_cur = scan_snapshot[1]['id']
                cnt = matched[min(i_cur, len(matched) - 1)]
                calls.append('%d/%d' % (cnt, total))
                reason = ('different detail format' if malformed else
                          'endpoint match %.0f%% (%d/%d, distance <= 0.30m, required 60%%)'
                          % (100.0 * cnt / float(total), cnt, total))
                return (cnt / float(total)) >= 0.60, reason

            n._scan_map_gate = _gate
            n._wait_cancel = lambda dt: n._scan_meta.update(id=n._scan_meta['id'] + 1) if dt == 0.15 else None

        steps_iter = iter(steps)

        def _fake_propose(grid, scan, laser, **kw):
            st, pk = next(steps_iter)
            calls.append('global_%s_%g' % (st, pk))
            d = kw['diagnostics']
            d.clear()
            d.update(top_frac=pk, recommended_peek_rad=1.5)
            return None, st, 'stubbed'

        with mock.patch.object(tcp.time, 'monotonic', side_effect=lambda: ts[0]), \
                mock.patch.object(gps, 'propose_global', side_effect=_fake_propose), \
                mock.patch.object(gps, 'extract_semantic_landmarks', return_value=[{'label': 'couch'}]):
            ok, msg = n._relocalize_spin()
        return ok, msg, calls, n._last_global_seed_ambiguous_top_frac

    def test_local_seed_off_still_runs_global_and_blocks_weak_amcl(self):
        # R1-M5, R2-M1, R3-M2: Disabling local_seed_enabled MUST NOT skip global solver!
        ok, msg, calls, peak = self._run_amcl_route(
            local_enabled=False, origin_trusted=False, matched=(130, 130, 130), use_real_scan_alignment=True)
        self.assertFalse(ok, msg)
        self.assertNotIn('local', calls)
        self.assertIn('global_ambiguous_0.95', calls)
        self.assertAlmostEqual(peak, 0.95)

    def test_arbitrary_placement_forbids_local_shortcut_even_if_local_flag_set(self):
        # R2-M1: Without origin_prior_trusted=True, local_seed_enabled=True CANNOT direct-accept.
        ok, msg, calls, _ = self._run_amcl_route(
            local_enabled=True, origin_trusted=False, local_found=True, matched=(130, 130, 130))
        self.assertFalse(ok, msg)
        self.assertNotIn('local', calls)
        self.assertIn('global_ambiguous_0.95', calls)

        # Positive control: Explicit trusted origin mode allows local fast path.
        ok_pos, _, calls_pos, _ = self._run_amcl_route(
            local_enabled=True, origin_trusted=True, local_found=True, matched=(130, 130, 130))
        self.assertTrue(ok_pos)
        self.assertEqual(calls_pos, ['local'])

    def test_exact_unrounded_3frame_peak_guard_all_boundaries(self):
        # R1-M5, R2-M2, R3-M2: 95% peak -> requires exact >= 88.00% on ALL 3 frames.
        # 1) 158/180 = 87.777...% (rounds to "88%") -> MUST REJECT!
        ok, msg, _, _ = self._run_amcl_route(matched=(158, 158, 158), total=180, use_real_scan_alignment=True)
        self.assertFalse(ok, '158/180 (87.78%%) must be rejected under 95%%-7%%=88%%: %s' % msg)
        # 2) 159/180 = 88.333...% -> MUST ACCEPT (positive control)!
        ok, msg, _, _ = self._run_amcl_route(matched=(159, 159, 159), total=180, use_real_scan_alignment=True)
        self.assertTrue(ok, '159/180 (88.33%%) must be accepted: %s' % msg)
        # 3) 140/160 = 87.50% (rounds to "88%") -> MUST REJECT; 144/160 = 90% -> ACCEPT!
        ok_140, _, _, _ = self._run_amcl_route(matched=(140, 140, 140), total=160)
        ok_144, _, _, _ = self._run_amcl_route(matched=(144, 144, 144), total=160)
        self.assertFalse(ok_140)
        self.assertTrue(ok_144)
        # 4) Last-frame spike [109, 110, 162] and reversed [162, 110, 109] -> BOTH REJECTED!
        for seq in ((109, 110, 162), (162, 110, 109), (116, 116, 144)):
            ok_s, _, _, _ = self._run_amcl_route(matched=seq, total=180, use_real_scan_alignment=True)
            self.assertFalse(ok_s, 'Sequence %s must be rejected' % (seq,))
        # 5) Malformed / unparseable detail string -> FAIL-CLOSED REJECTED!
        ok_m, _, _, _ = self._run_amcl_route(matched=(162, 162, 162), total=180, malformed=True)
        self.assertFalse(ok_m, 'Missing structured metrics must fail closed')
        # 6) Step 0 ambiguous 95%, step 1 weak 40% or ambiguous 80% -> MUST preserve 95% peak!
        for steps in ((('ambiguous', 0.95), ('weak', 0.40)),
                      (('ambiguous', 0.95), ('ambiguous', 0.80))):
            ok_p, _, _, peak = self._run_amcl_route(matched=(130, 130, 130), total=180, steps=steps)
            self.assertFalse(ok_p, 'Earlier 95%% peak must not be erased by %s' % (steps,))
            self.assertAlmostEqual(peak, 0.95)
        # 7) 85% trigger boundary: peak=0.85 -> requires >= 0.78 (140/180=77.78% reject, 141/180=78.33% accept)
        ok_b_lo, _, _, _ = self._run_amcl_route(matched=(140, 140, 140), total=180, steps=(('ambiguous', 0.85),))
        ok_b_hi, _, _, _ = self._run_amcl_route(matched=(141, 141, 141), total=180, steps=(('ambiguous', 0.85),))
        self.assertFalse(ok_b_lo)
        self.assertTrue(ok_b_hi)
        # 8) Below 85% peak (0.84) still enforces base 60% floor
        ok_sub, _, _, _ = self._run_amcl_route(matched=(120, 120, 120), total=180, steps=(('ambiguous', 0.84),))
        self.assertTrue(ok_sub)

    def test_live_stack_reuse_and_midtask_recovery_use_same_reloc_gate(self):
        # R2-M1: Reusing an alive nav stack with reloc_quality='poor' triggers _relocalize_spin.
        n = Bridge()
        n.nav_proc = NS(poll=lambda: None)
        n.nav_ready.set()
        n._health_ok = lambda: True
        n._pose_fresh = lambda: True
        n._scan_map_gate = lambda: (True, 'ok')
        n.reloc_quality = 'poor'
        n._relocalize_spin = mock.Mock(return_value=(False, 'global ambiguous'))
        n._push_json = lambda d: None
        self.assertFalse(n._start_nav_locked())
        n._relocalize_spin.assert_called_once()

    def test_global_pose_seed_diagnostics_and_single_mode_flag(self):
        # R2-M6: Records raw_refined_count, exterior_halo_rejected, single_mode_only, winner_frac/geo.
        res = 0.05
        w, h = 120, 120
        cells = np.full((h, w), -1, dtype=np.int16)
        cells[20:100, 20:100] = 0
        cells[20:22, 20:100] = 100
        cells[98:100, 20:100] = 100
        cells[20:100, 20:22] = 100
        cells[20:100, 98:100] = 100
        # Add an asymmetric inner shelf so one mode dominates cleanly
        cells[50:70, 75:82] = 100
        grid = (w, h, res, 0.0, 0.0, cells.ravel().tolist())
        scan = t_p0._raycast_scan(cells, res, 2.5, 3.0, 0.2)
        diag = {}
        prop, st, _ = gps.propose_global(grid, scan, (0.0, 0.0, 0.0), mode='geo', diagnostics=diag)
        self.assertIn('raw_refined_count', diag)
        self.assertIn('footprint_rejected', diag)
        self.assertIn('exterior_halo_rejected', diag)
        self.assertIn('single_mode_only', diag)
        self.assertIn('winner_geo', diag)
        self.assertIn('winner_frac', diag)
        self.assertEqual(diag['scoring_spec'], {'max_beams': 120, 'endpoint_tol_m': 0.25})
        self.assertIsNotNone(prop)


class Round5P0CPerceptionTimingTests(unittest.TestCase):
    """P0-C: Fault generation, timestamp conflicts, backfill block, strict bbox/height, mapper contract, prematch scan age."""

    def _run_dock(self, mode, cap=0.90, cur=None, cat='couch', mapping=None, count=3, recover_after=False):
        now = [100.0, 0]
        cur = cap if cur is None else cur
        n = Bridge()
        n._external_task_id = 'test_%s' % mode
        n._ros_seconds = lambda: now[0]
        total_ticks = count + (4 if recover_after else 0)
        n._cancelled = lambda: now[1] > total_ticks
        n._health_ok = lambda: True
        n._heading_change = lambda c: 0.0
        n._pose_fresh = lambda: mode != 'pose_missing'
        n.robot_pose = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
        n._dock_map_target = mapping if mapping is not None else (cur, 0.0)

        def _pair(*args):
            if mode in ('during_pair', 'malformed_during_pair') and (now[1] == 3 or mode == 'malformed_during_pair'):
                if not recover_after or now[1] <= count:
                    f = _fault_pkt(now[1] * 10 + 1, now[0] - 0.01)
                    if mode == 'malformed_during_pair':
                        del f['capture_age_sec']
                    _send(n, f)
            return cap, now[1], cur, 0.01, 0.02

        n._paired_target_ranges = _pair

        def _feed(dt):
            now[0] += 0.21
            now[1] += 1
            if now[1] > total_ticks:
                return
            j, stamp = now[1] * 10, now[0] - 0.03
            q = _pkt(j, stamp, label=cat)
            if recover_after and now[1] > count:
                _send(n, q)
                return
            if mode in ('gap_degraded', 'gap_null', 'gap_bad_age', 'gap_old') and now[1] == 3:
                f = _fault_pkt(25, stamp - 0.10)
                if mode == 'gap_null':
                    f['detections'] = None
                elif mode == 'gap_bad_age':
                    f['capture_age_sec'] = -0.01
                elif mode == 'gap_old':
                    f['frame_id'], f['capture_stamp'] = 19, stamp - 0.28
                _send(n, f)
            if mode == 'missing_height':
                del q['frame_height']
                q['detections'][0]['bbox'] = [94, 520, 546, 720]
            elif mode == 'strings':
                q['detections'][0]['bbox'] = ['94', '100', '546', '405']
            elif mode == 'bool_bbox':
                q['detections'][0]['bbox'] = [True, 100, 546, 405]
            elif mode == 'dip' and now[1] > 1:
                q['detections'][0]['confidence'] = 0.40
            elif mode in ('pose_missing', 'empty'):
                q['detections'] = []
            elif mode == 'fault_then_late':
                bad = _fault_pkt(j + 2, stamp + 0.01)
                bad['capture_age_sec'] = -0.01
                _send(n, bad)
            _send(n, q)
            if mode == 'degraded':
                _send(n, _fault_pkt(j + 1, stamp + 0.01))
            elif mode == 'same_stamp':
                _send(n, _fault_pkt(j + 1, stamp))
            elif mode == 'rewind':
                _send(n, _fault_pkt(j + 1, stamp - 0.01))
            elif mode == 'higher_gen_old_stamp':
                _send(n, _fault_pkt(j + 1, stamp - 0.02, gen=2))

        n._wait_cancel = _feed
        with mock.patch.object(tcp.time, 'monotonic', side_effect=lambda: now[0]):
            _feed(0)
            ok, detail = n._visual_servo_dock(cat, [cat])
            streak = n._seen_streak_ok([cat])[0]
            handoff = n._handoff_track([cat])[0]
        vxs = [round(m.linear.x, 3) for m in n.cmd_vel_pub.msgs]
        wzs = [round(m.angular.z, 3) for m in n.cmd_vel_pub.msgs]
        return ok, detail, streak, handoff, vxs, wzs

    def test_r1m2_interleaved_and_during_pair_faults_blocked_and_recover(self):
        # Controls: healthy and genuinely old delayed packet (#19 after #20) pass!
        for ok_mode in ('healthy', 'gap_old', 'dip'):
            ok, detail, _, _, _, _ = self._run_dock(ok_mode, cap=0.90)
            self.assertTrue(ok, '%s should dock cleanly: %s' % (ok_mode, detail))

        # Faults at 0.90m: NEVER dock within 3 ticks!
        for bad_mode in ('degraded', 'gap_degraded', 'gap_null', 'gap_bad_age',
                         'during_pair', 'malformed_during_pair'):
            ok, detail, _, _, _, _ = self._run_dock(bad_mode, cap=0.90)
            self.assertFalse(ok, '%s must NOT dock on stale/interleaved votes: %s' % (bad_mode, detail))

        # Recovery control: after gap_degraded at tick 3, 3+ fresh healthy ticks recover cleanly!
        ok_rec, detail_rec, _, _, _, _ = self._run_dock('gap_degraded', cap=0.90, recover_after=True)
        self.assertTrue(ok_rec, 'Clean post-fault healthy stream must recover: %s' % detail_rec)

        # At 1.60m: during_pair on tick 3 must emit 0.0 on tick 3 (at most 2 nonzero vx from pre-fault ticks 1-2);
        # malformed_during_pair on every tick must emit strictly zero vx!
        ok_dp, _, _, _, vxs_dp, _ = self._run_dock('during_pair', cap=1.60)
        self.assertFalse(ok_dp)
        self.assertLessEqual(sum(1 for v in vxs_dp if v > 0), 2, 'Tick 3 fault must block 3rd forward cmd: %s' % vxs_dp)
        self.assertEqual(vxs_dp[-1], 0.0)
        ok_mdp, _, _, _, vxs_mdp, _ = self._run_dock('malformed_during_pair', cap=1.60)
        self.assertFalse(ok_mdp)
        self.assertEqual(max(vxs_mdp, default=0.0), 0.0)

    def test_r1m3_r2m7_timestamp_conflicts_backfill_missing_height_strings_bools(self):
        for bad_mode in ('same_stamp', 'rewind', 'higher_gen_old_stamp',
                         'missing_height', 'strings', 'bool_bbox', 'fault_then_late'):
            for dist in (0.90, 1.60):
                ok, detail, streak, handoff, vxs, _ = self._run_dock(bad_mode, cap=dist)
                self.assertFalse(ok, '%s @%.2fm must fail: %s' % (bad_mode, dist, detail))
                self.assertFalse(streak, '%s @%.2fm must fail streak' % (bad_mode, dist))
                self.assertEqual(handoff, 0, '%s @%.2fm must block handoff' % (bad_mode, dist))
                self.assertEqual(max(vxs, default=0.0), 0.0, '%s @%.2fm must emit zero vx: %s' % (bad_mode, dist, vxs))

        # Late backfill after invalid #15 (R1-M3): #11..#13 must NEVER rebuild 3 votes, while #16..#18 recover!
        n = Bridge()
        now = [100.0]
        n._ros_seconds = lambda: now[0]
        with mock.patch.object(tcp.time, 'monotonic', side_effect=lambda: now[0]):
            _send(n, _pkt(10, 99.5))
            bad15 = _fault_pkt(15, 99.9)
            bad15['capture_age_sec'] = -0.01
            _send(n, bad15)
            self.assertEqual(len(n._yolo_history), 0)
            for fid in (11, 12, 13):
                _send(n, _pkt(fid, 99.5 + (fid - 10) * 0.1))
            self.assertEqual(len(n._yolo_history), 0, 'Pre-fault frames #11..#13 must not backfill')
            self.assertEqual(n._handoff_track(['couch'])[0], 0)
            self.assertFalse(n._seen_streak_ok(['couch'])[0])
            # Post-fault fresh frames #16..#18 recover cleanly
            for idx, fid in enumerate((16, 17, 18)):
                now[0] += 0.20
                _send(n, _pkt(fid, now[0] - 0.01))
            self.assertTrue(n._seen_streak_ok(['couch'])[0])
            self.assertEqual(n._handoff_track(['couch'])[0], 3)

    def test_r1m4_detection_server_atomic_and_semantic_mapper_unified_contract(self):
        case = pr.OfflineCase()
        case.setUp()
        self.addCleanup(case.doCleanups)
        sm = pr.load('r5mapper', 'semantic_mapper.py')
        case.params.update({
            '~min_persist_obs': 4, '~min_obs_span_sec': 3.0,
            '~single_obs_static_conf': 0.75, '~max_position_std': 0.20,
            '~camera_hfov': 70.0, '~min_confidence': 0.50,
        })
        with mock.patch.object(sm.SemanticMapper, '_load_map', return_value=None):
            m = sm.SemanticMapper()
        m.origin_received = True
        m._save_map = lambda: None
        tf = pr.Transform()
        m.tf_buffer = NS(lookup_transform=lambda *a: tf)

        ds = case.server()
        ds.is_danger = lambda label: False
        ds._draw_box = mock.Mock(side_effect=RuntimeError('fault after append'))
        result = NS(boxes=[NS(cls=np.array([0]), conf=np.array([0.91]), xyxy=np.array([[94, 100, 546, 405]]))])
        model = NS(names={0: 'refrigerator'}, predict=lambda *a, **kw: [result])

        # 1) Producer discards partial boxes when _draw_box throws; mapper rejects degraded even if boxes manually injected!
        for idx in range(4):
            ts = 100.0 + idx * 1.1
            pr.Stamp.now_sec = ts
            tf.header.stamp = pr.Stamp(ts)
            scan = NS(header=NS(stamp=pr.Stamp(ts)), angle_min=-math.pi, angle_max=math.pi,
                      angle_increment=math.pi / 180.0, ranges=[2.0] * 361, range_min=0.05, range_max=10.0)
            m._scan_cb(scan)
            annotated, boxes = ds.run_detection(pr.Frame(), [('coco', model, 0.4)], frame_id=idx + 1)
            self.assertEqual(len(boxes), 0, 'Failed model must not leak partial boxes')
            q = ds._json_result(annotated, boxes, {
                'frame_id': idx + 1, 'model_generation': 1, 'publisher_session': 'R5',
                'capture_stamp': ts, 'received_mono': 1000.0, 'coco_loaded': True,
            })
            self.assertTrue(q['degraded'])
            self.assertFalse(q['coco_inference_ok'])
            # Even if a broken upstream injected a box into a degraded packet, mapper MUST reject it!
            q_injected = dict(q, detections=[{'label': 'refrigerator', 'confidence': 0.91, 'bbox': [94, 100, 546, 405]}])
            m._detection_cb(pr.Message(data=json.dumps(q_injected)))
        self.assertEqual(len(m.semantic_map.get('refrigerator', [])), 0, 'Degraded frames must add 0 entries')

        # 2) Healthy recovery stream after faults maps cleanly and reaches verified=True!
        ds._draw_box = mock.Mock(return_value=None)
        for idx in range(4):
            ts = 110.0 + idx * 1.1
            pr.Stamp.now_sec = ts
            tf.header.stamp = pr.Stamp(ts)
            scan = NS(header=NS(stamp=pr.Stamp(ts)), angle_min=-math.pi, angle_max=math.pi,
                      angle_increment=math.pi / 180.0, ranges=[2.0] * 361, range_min=0.05, range_max=10.0)
            m._scan_cb(scan)
            annotated, boxes = ds.run_detection(pr.Frame(), [('coco', model, 0.4)], frame_id=10 + idx)
            self.assertEqual(len(boxes), 1)
            q = ds._json_result(annotated, boxes, {
                'frame_id': 10 + idx, 'model_generation': 1, 'publisher_session': 'R5',
                'capture_stamp': ts, 'received_mono': 1000.0, 'coco_loaded': True,
            })
            m._detection_cb(pr.Message(data=json.dumps(q)))
        entries = m.semantic_map.get('refrigerator', [])
        self.assertEqual(len(entries), 1)
        self.assertTrue(m._entry_verified(entries[0]))

    def test_r1m7_prematch_scan_age_rechecked_after_extrinsic_preemption(self):
        # 0.590s + 0.000s = 0.590s -> enters matcher; 0.590s + 0.025s = 0.615s -> BLOCKED!
        for extra, expect_called in ((0.0, True), (0.025, False)):
            n = Bridge()
            now = [100.0]
            n.global_seed_mode = 'semantic'
            n.reloc_max_peeks = 0
            n._cancelled = lambda: False
            n._ros_seconds = lambda: now[0]
            n._read_semantic_map = lambda: {'refrigerator': [{'x': 5.6, 'y': 2.2, 'confidence': 0.9, 'obs_count': 30, 'verified': True}]}
            g, grid, res = t_p0._make_symmetric_twin_grid()
            n._latest_grid = grid
            scan = t_p0._raycast_scan(g, res, 3.9, 2.2, 0.0)
            scan.header = NS(stamp=NS(to_sec=lambda: 99.41), seq=72)
            n._laser_pose_in_base = lambda msg: (now.__setitem__(0, now[0] + extra) or (0.0, 0.0, 0.0))
            n._wait_cancel = lambda dt: now.__setitem__(0, now[0] + dt)
            called = []

            def _watch(g_, s_, l_, **kw):
                called.append(round(now[0] - s_.header.stamp.to_sec(), 3))
                return None, 'ambiguous', 'probe'

            with mock.patch.object(tcp.time, 'monotonic', side_effect=lambda: now[0]), \
                    mock.patch.object(gps, 'propose_global', side_effect=_watch):
                n._scan_cb(scan)
                _send(n, _pkt(1, 99.41))
                n._try_global_pose_seed()
            self.assertEqual(bool(called), expect_called, 'extra=%.3f called=%s' % (extra, called))
            if called:
                self.assertLessEqual(called[0], 0.60)


class Round5P0DDockingSafetyTests(unittest.TestCase):
    """P0-D: Zero-vx outer-band crossing, safe SEARCH pan, cross-class overlap guard, automatic safety gate & doorways."""

    def test_r1m6_r3m3_smooth_outer_crossing_zero_vx_and_no_premature_dock(self):
        # 1) couch 1.228 -> 1.199 with wrong map (5m) and with fresh/stale pose: first vx MUST be 0.0!
        for cat, old_d, cur_d, map_xy, pose_ok in (
                ('couch', 1.228, 1.199, (3.0, 0.0), False),
                ('couch', 1.228, 1.199, (5.0, 0.0), True),
                ('couch', 1.228, 1.199, (1.2, 0.0), True),
                ('microwave', 0.36, 0.27, (0.30, 0.0), True),
                ('potted plant', 0.351, 0.255, (0.30, 0.0), True)):
            n = Bridge()
            t = [100.0, 0]
            n._ros_seconds = lambda: t[0]
            n._cancelled = lambda: t[1] >= 1
            n._health_ok = lambda: True
            n._pose_fresh = lambda: pose_ok
            n.robot_pose = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
            n._dock_map_target = map_xy
            n._heading_change = lambda c: 0.0
            n._paired_target_ranges = lambda *a: (old_d, 1, cur_d, 0.01, 0.02)
            n._wait_cancel = lambda dt: (t.__setitem__(0, t[0] + 0.15), t.__setitem__(1, t[1] + 1))

            def _parse(*a, _cat=cat):
                n._parsed_observation = {
                    'id': ('R5', 1, t[1] + 1), 'capture': t[0] - 0.02, 'det_age': 0.02,
                    'det': {'label': _cat, 'confidence': 0.87, 'bbox': [140, 120, 500, 420]},
                    'target_id': 1, 'hysteresis': False,
                }
                return True, 0.0, 0.56, False

            n._parse_latest_frame = _parse
            with mock.patch.object(tcp.time, 'monotonic', side_effect=lambda: t[0]):
                ok, detail = n._visual_servo_dock(cat, [cat])
            vxs = [m.linear.x for m in n.cmd_vel_pub.msgs]
            self.assertFalse(ok)
            self.assertEqual(max(vxs, default=0.0), 0.0,
                             '%s %.3f->%.3f must emit zero vx on crossing: %s' % (cat, old_d, cur_d, vxs))
            self.assertNotIn('采集时与当前激光距离不一致', detail)

    def test_r1m6_search_pan_requires_fresh_pose_and_spin_clear(self):
        for pose_ok, spin_clear, expect_pan in ((False, True, False), (True, False, False), (True, True, True)):
            n = Bridge()
            t = [100.0, 0]
            n._ros_seconds = lambda: t[0]
            n._cancelled = lambda: t[1] >= 10
            n._health_ok = lambda: True
            n._health = {'healthy': True, 'spin_clear': spin_clear}
            n._pose_fresh = lambda: pose_ok
            n.robot_pose = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
            n._dock_map_target = (1.6, 0.0)
            n._heading_change = lambda c: 0.0
            n._paired_target_ranges = lambda *a: (1.6, t[1], 1.6, 0.01, 0.02)
            n._wait_cancel = lambda dt: (t.__setitem__(0, t[0] + 0.12), t.__setitem__(1, t[1] + 1))

            def _parse(*a):
                n._parsed_observation = {'id': ('R5', 1, t[1] + 1), 'capture': t[0] - 0.02, 'det_age': 0.02}
                return False, None, None, False

            n._parse_latest_frame = _parse
            with mock.patch.object(tcp.time, 'monotonic', side_effect=lambda: t[0]):
                n._visual_servo_dock('couch', ['couch'])
            vxs = [m.linear.x for m in n.cmd_vel_pub.msgs]
            wzs = [m.angular.z for m in n.cmd_vel_pub.msgs]
            self.assertEqual(max(vxs, default=0.0), 0.0)
            self.assertEqual(wzs[-1], 0.0)
            max_wz = max((abs(w) for w in wzs), default=0.0)
            if expect_pan:
                self.assertGreaterEqual(max_wz, 0.05)
                self.assertLessEqual(max_wz, 0.22 + 1e-6)
            else:
                self.assertEqual(max_wz, 0.0, 'pose=%s spin=%s must hold wz=0: %s' % (pose_ok, spin_clear, wzs))

    def test_r1m1_u3_cross_class_overlap_blocks_armchair_keeps_true_sofa(self):
        # 1) Bridge dock & streak: U3 armchair (chair 0.70 + couch 0.61, IoU~0.90) -> REJECTED!
        #    U1 real sofa (couch 0.61 + bed 0.59, IoU~0.85) -> ACCEPTED!
        #    U3 real sofa (couch 0.61 + non-overlapping chair 0.85, IoU=0.0) -> ACCEPTED!
        scenarios = [
            ('u3_armchair_neg', [
                {'label': 'chair', 'confidence': 0.70, 'bbox': [180, 140, 460, 410]},
                {'label': 'couch', 'confidence': 0.61, 'bbox': [185, 145, 455, 405]},
            ], False),
            ('u1_sofa_over_bed_pos', [
                {'label': 'couch', 'confidence': 0.61, 'bbox': [100, 140, 540, 420]},
                {'label': 'bed', 'confidence': 0.59, 'bbox': [110, 145, 530, 415]},
            ], True),
            ('u3_sofa_beside_chair_pos', [
                {'label': 'couch', 'confidence': 0.61, 'bbox': [180, 140, 460, 420]},
                {'label': 'chair', 'confidence': 0.85, 'bbox': [10, 160, 160, 400]},
            ], True),
        ]
        for sname, dets, expect_dock in scenarios:
            n = Bridge()
            now = [100.0, 0]
            n._ros_seconds = lambda: now[0]
            n._cancelled = lambda: now[1] > 4
            n._health_ok = lambda: True
            n._pose_fresh = lambda: True
            n.robot_pose = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
            n._dock_map_target = (0.95, 0.0)
            n._heading_change = lambda c: 0.0
            n._paired_target_ranges = lambda *a: (0.95, now[1], 0.95, 0.01, 0.02)

            def _feed(dt, _dets=dets):
                now[0] += 0.21
                now[1] += 1
                p = _pkt(now[1], now[0] - 0.02)
                p['detections'] = [dict(d) for d in _dets]
                _send(n, p)

            n._wait_cancel = _feed
            with mock.patch.object(tcp.time, 'monotonic', side_effect=lambda: now[0]):
                _feed(0)
                ok, detail = n._visual_servo_dock('couch', ['couch'])
            self.assertEqual(ok, expect_dock, '%s expected=%s got=%s (%s)' % (sname, expect_dock, ok, detail))

        # 2) SemanticMapper: armchair (chair 0.70 + couch 0.61) maps ONLY chair, 0 couch!
        case = pr.OfflineCase()
        case.setUp()
        self.addCleanup(case.doCleanups)
        sm = pr.load('r5mapper_ov', 'semantic_mapper.py')
        with mock.patch.object(sm.SemanticMapper, '_load_map', return_value=None):
            m = sm.SemanticMapper()
        m.origin_received = True
        m._save_map = lambda: None
        tf = pr.Transform()
        m.tf_buffer = NS(lookup_transform=lambda *a: tf)
        ts = 100.0
        pr.Stamp.now_sec = ts
        tf.header.stamp = pr.Stamp(ts)
        scan = NS(header=NS(stamp=pr.Stamp(ts)), angle_min=-math.pi, angle_max=math.pi,
                  angle_increment=math.pi / 180.0, ranges=[2.0] * 361, range_min=0.05, range_max=10.0)
        m._scan_cb(scan)
        p_arm = _pkt(1, ts)
        p_arm['detections'] = [
            {'label': 'chair', 'confidence': 0.70, 'bbox': [180, 140, 460, 410]},
            {'label': 'couch', 'confidence': 0.61, 'bbox': [185, 145, 455, 405]},
        ]
        m._detection_cb(pr.Message(data=json.dumps(p_arm)))
        self.assertEqual(len(m.semantic_map.get('chair', [])), 1)
        self.assertEqual(len(m.semantic_map.get('couch', [])), 0)

    def test_r3m6_automatic_nav_channel_doorway_boundaries_and_antipush_lock(self):
        # 1) Exact doorway width boundaries: 39 (<40 blocked), 40/45/50 (cautious), 51 (>50 normal)
        res = 0.01  # 1cm grid to test exact cm boundaries cleanly
        for width_cm, expected_state in ((39, 'blocked'), (40, 'cautious'), (45, 'cautious'),
                                         (50, 'cautious'), (51, 'normal')):
            cells = np.zeros((160, 160), dtype=np.int16)
            mid = 80
            half_free = width_cm // 2
            # Vertical doorway centered at x=80cm, spanning y in [70..120]cm
            # Place walls leaving exactly width_cm free cells across y-axis along x-motion
            y_lo = mid - half_free - 1
            y_hi = y_lo + width_cm + 1
            cells[:y_lo + 1, 75:125] = 100
            cells[y_hi:, 75:125] = 100
            grid = (160, 160, res, 0.0, 0.0, cells.ravel())
            dec, est_w = forward_policy(grid, (0.80, (y_lo + 1 + y_hi) * 0.5 * res, 0.0))
            self.assertEqual(dec, expected_state,
                             'Door width %dcm: expected %s got %s (est=%.3fm)' % (width_cm, expected_state, dec, est_w))

        # 2) Automatic /cmd_vel_nav channel anti-push lock (forward_response_low):
        #    robot commands vx=0.12 on nav channel while odom stalls at x=1.00 -> gate MUST lock to vx=0.0!
        gt.Clock.now = 200.0
        g = gt.make_gate()
        g.require_entry_policy = False
        g._trail_cb(make_odom(1.0, 1.0, 0.0, gt.Clock.now))
        locked_at = None
        for step in range(45):
            gt.Clock.now += 0.05
            g._trail_cb(make_odom(1.0, 1.0, 0.0, gt.Clock.now))
            gt.health(g, front_clear=True, front_min=2.0, near_forward_x=None)
            out = gt.send(g, 'nav', 0.12, 0.0)
            if g.contact_guard.block_pose is not None:
                locked_at = step
                self.assertEqual(out.linear.x, 0.0, 'First tick after forward_response_low lock must be 0.0')
                break
        self.assertIsNotNone(locked_at, 'Automatic nav channel stall must latch forward_response_low lock')
        # Subsequent forward commands remain strictly zeroed while locked!
        gt.Clock.now += 0.05
        g._trail_cb(make_odom(1.0, 1.0, 0.0, gt.Clock.now))
        gt.health(g, front_clear=True, front_min=2.0)
        self.assertEqual(gt.send(g, 'nav', 0.12, 0.0).linear.x, 0.0)

    def test_sume2_nav107_logs_non_null_task_id_and_build_sha(self):
        n = Bridge()
        n._external_task_id = 'trial_u3_couch_01'
        logged = []
        with mock.patch.object(tcp.rospy, 'loginfo', side_effect=lambda fmt, *a: logged.append(fmt % a if a else fmt)):
            n._nav107_log('couch', 'APPROACH', {'id': ('R5', 1, 1), 'det_age': 0.02, 'target_id': 1},
                          0.02, 0.01, True, False, 0.0, 1.0,
                          NS(confirm_count=0, confirmation_duration=0.0), 0.12, 0.0, 'ok', 1, 1.0)
        self.assertTrue(logged)
        raw_json = logged[0].split('NAV107 ', 1)[1]
        payload = json.loads(raw_json)
        self.assertEqual(payload['version'], 'v10.8.27')
        self.assertEqual(payload['algo_release'], tcp.ALGO_RELEASE)
        self.assertEqual(payload['task_id'], 'trial_u3_couch_01')
        self.assertTrue(payload['build_sha'])
        self.assertIn('vision_fault_gen', payload)


if __name__ == '__main__':
    _print_loaded_evidence()
    unittest.main(verbosity=2)
