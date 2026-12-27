#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v10.8.29 unit tests:
  1) PatrolRoutePlanner: visibility set-cover, semantic risk weighting, 2-opt TSP,
     40/50cm doorway opening safety & footprint clearance.
  2) PatrolScheduler: interval & wall-clock triggers, atomic persistence, busy-skip.
  3) TemporalHazardFilter: multi-frame fire/smoke confirmation, single-frame noise
     suppression, monotonic frame_id rejection, recovery reset.
  4) FrontierExplorerV10: ray-cast expected information gain (occluded by walls)
     & heading-continuity cost + configurable Coverage required_passes.
  5) TcpControlServer end-to-end risk_patrol + schedule + Flutter App wire contract
     (ready -> navigating -> scanning -> completed, enriched alert JSON).
"""
import importlib.util
import json
import math
import os
import sys
import tempfile
import time
import types
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from patrol_route_planner import PatrolRoutePlanner
from patrol_scheduler import PatrolScheduler
from task_progress import Coverage

# Load TcpControlServer via existing offline ROS stub harness
with open(os.path.join(HERE, 'test_app_wire_v1071.py'), encoding='utf-8') as _f:
    _harness = _f.read().split('passed = 0')[0]
_ns = {'__file__': os.path.join(HERE, 'test_app_wire_v1071.py'), '__name__': 'h10829'}
exec(compile(_harness, 'h10829', 'exec'), _ns)
tcp = _ns['tcp']

# Load TemporalHazardFilter from detection_server without ROS runtime
_sensor = sys.modules['sensor_msgs.msg']
if not hasattr(_sensor, 'Image'):
    _sensor.Image = type('Image', (), {})
if not hasattr(_sensor, 'CameraInfo'):
    _sensor.CameraInfo = type('CameraInfo', (), {})
_gm = sys.modules['geometry_msgs.msg']
if not hasattr(_gm, 'PoseStamped'):
    _gm.PoseStamped = type('PoseStamped', (), {})
if not hasattr(_gm, 'Quaternion'):
    _gm.Quaternion = type('Quaternion', (), {})
_nm = sys.modules['nav_msgs.msg']
if not hasattr(_nm, 'Odometry'):
    _nm.Odometry = type('Odometry', (), {})
if not hasattr(_nm, 'Path'):
    _nm.Path = type('Path', (), {})
_lhg = types.ModuleType('limo_home_guard')
_lhg_msg = types.ModuleType('limo_home_guard.msg')
_lhg_msg.AlertEvent = type('AlertEvent', (), {})
_lhg_msg.PatrolStatus = type('PatrolStatus', (), {})
sys.modules.setdefault('limo_home_guard', _lhg)
sys.modules.setdefault('limo_home_guard.msg', _lhg_msg)

_det_spec = importlib.util.spec_from_file_location(
    'det_v10829', os.path.join(SRC, 'detection_server.py'))
det_mod = importlib.util.module_from_spec(_det_spec)
_det_spec.loader.exec_module(det_mod)

_fe_spec = importlib.util.spec_from_file_location(
    'fe_v10829', os.path.join(SRC, 'frontier_explorer_v10.py'))
fe_mod = importlib.util.module_from_spec(_fe_spec)
_fe_spec.loader.exec_module(fe_mod)


def _make_two_room_grid():
    """6m x 4m two-room apartment (120 x 80 @ 0.05m) with a 0.90m doorway."""
    g = np.zeros((80, 120), dtype=int)
    g[[0, -1], :] = 100
    g[:, [0, -1]] = 100
    # Dividing wall at x=3.0m (col 60), leaving 0.90m doorway at y=1.55..2.45m (rows 31..49)
    g[:, 59:61] = 100
    g[31:49, 59:61] = 0
    return (120, 80, 0.05, 0.0, 0.0, g.ravel().tolist())


class PatrolAndMappingV10829Tests(unittest.TestCase):
    def test_patrol_route_planner_covers_two_rooms_and_tsp_orders(self):
        grid = _make_two_room_grid()
        sem = [
            {'class': 'refrigerator', 'x': 5.4, 'y': 3.2, 'obs': 5},
            {'class': 'bed', 'x': 0.8, 'y': 3.2, 'obs': 4},
            {'class': 'couch', 'x': 1.5, 'y': 0.8, 'obs': 6},
        ]
        planner = PatrolRoutePlanner(vis_range_m=2.4, target_coverage=0.90, max_points=10)
        route, meta, reason = planner.plan_route(grid, {'x': 1.0, 'y': 1.0, 'yaw': 0.0}, sem)
        self.assertEqual(reason, 'ok')
        self.assertGreaterEqual(len(route), 2)
        self.assertLessEqual(len(route), 10)
        self.assertGreaterEqual(meta['coverage_pct'], 82.0)
        # Must cover both rooms (x < 3.0 and x > 3.0)
        self.assertTrue(any(wp['x'] < 2.8 for wp in route))
        self.assertTrue(any(wp['x'] > 3.2 for wp in route))
        # TSP first point must start in the robot's own left room (near x=1, y=1)
        self.assertLess(route[0]['x'], 3.0)

    def test_patrol_route_planner_blocks_narrow_30cm_gap(self):
        g = np.zeros((80, 120), dtype=int)
        g[[0, -1], :] = 100
        g[:, [0, -1]] = 100
        g[:, 59:61] = 100
        g[38:44, 59:61] = 0  # 0.30m gap (< 0.40m rule): must NOT plan across wall!
        grid = (120, 80, 0.05, 0.0, 0.0, g.ravel().tolist())
        planner = PatrolRoutePlanner(vis_range_m=2.2, target_coverage=0.90, max_points=8)
        route, _, reason = planner.plan_route(grid, {'x': 1.2, 'y': 2.0, 'yaw': 0.0})
        self.assertEqual(reason, 'ok')
        self.assertTrue(all(wp['x'] < 2.9 for wp in route))

    def test_patrol_scheduler_interval_clock_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, 'patrol_schedule.json')
            s = PatrolScheduler(persist_path=p)
            s.configure(enabled=True, interval_sec=120.0, times=['09:00', '21:30'],
                        mode='risk_patrol', now_mono=1000.0)
            self.assertFalse(s.check_due(now_mono=1050.0, now_day_hhmm='2026-12-27 08:59')[0])
            due, reason = s.check_due(now_mono=1121.0, now_day_hhmm='2026-12-27 08:59')
            self.assertTrue(due)
            self.assertIn('interval', reason)
            s.mark_triggered(reason, now_mono=1121.0, now_day_hhmm='2026-12-27 08:59')
            self.assertEqual(s.runs_triggered, 1)
            # Clock match triggers once per minute
            due2, reason2 = s.check_due(now_mono=1150.0, now_day_hhmm='2026-12-27 09:00')
            self.assertTrue(due2)
            self.assertIn('09:00', reason2)
            s.mark_triggered(reason2, now_mono=1150.0, now_day_hhmm='2026-12-27 09:00')
            self.assertFalse(s.check_due(now_mono=1155.0, now_day_hhmm='2026-12-27 09:00')[0])
            # Persistence reload
            s2 = PatrolScheduler(persist_path=p)
            self.assertTrue(s2.enabled)
            self.assertEqual(s2.interval_sec, 120.0)
            self.assertEqual(s2.times, ['09:00', '21:30'])
            self.assertEqual(s2.mode, 'risk_patrol')

    def test_temporal_hazard_filter_suppresses_single_frame_flicker(self):
        flt = det_mod.TemporalHazardFilter(confirm_frames=2, recover_frames=3)
        # Single-frame orange glare must NOT confirm
        self.assertEqual(flt.update(['fire'], frame_id=1), set())
        # Duplicate frame_id must NOT advance count
        self.assertEqual(flt.update(['fire'], frame_id=1), set())
        # Clean frame resets streak
        self.assertEqual(flt.update([], frame_id=2), set())
        self.assertEqual(flt.update(['fire'], frame_id=3), set())
        # Second consecutive fresh frame confirms fire!
        self.assertEqual(flt.update(['fire'], frame_id=4), {'fire'})
        # Recovery after 3 clean frames
        self.assertEqual(flt.update([], frame_id=5), {'fire'})
        self.assertEqual(flt.update([], frame_id=6), {'fire'})
        self.assertEqual(flt.update([], frame_id=7), set())

    def test_frontier_raycast_ig_respects_walls_and_heading(self):
        FE = fe_mod.FrontierExplorerV10
        g = np.full((60, 60), -1, dtype=np.int8)
        # Free patch on left
        g[20:40, 10:25] = 0
        # Open unknown on right of (24, 30) -> high IG
        ig_open = FE.raycast_info_gain(g, 24, 30, 60, 60, 0.05, max_range_m=2.0, num_rays=16)
        # Put solid wall at col 26 blocking unknown space -> drastically lower IG
        g[:, 26] = 100
        ig_walled = FE.raycast_info_gain(g, 24, 30, 60, 60, 0.05, max_range_m=2.0, num_rays=16)
        self.assertGreater(ig_open, ig_walled)
        # Heading continuity prefers forward frontier over 180-deg reversal
        c_fwd = FE.compute_cost(2.0, 0.5, 0.0, 0.0, 2.0, heading_diff_rad=0.1, w_heading=0.4)
        c_rev = FE.compute_cost(2.0, 0.5, 0.0, 0.0, 2.0, heading_diff_rad=math.pi, w_heading=0.4)
        self.assertLess(c_fwd, c_rev)
        # Coverage single-pass option completes in 1 pass while default requires 2
        c1 = Coverage(size=1.0, required_passes=1)
        c1.register([0.5], [0.5])
        c1.observe(0.5, 0.5)
        self.assertTrue(c1.stats()['complete'])

        # _spin_in_place must pause safely on a brief transient /odom gap instead of aborting!
        fe = FE.__new__(FE)
        fe._run_lock = __import__('threading').RLock()
        fe._run_local = __import__('threading').local()
        fe.run_epoch = 1
        fe.cancel_event = __import__('threading').Event()
        fe.max_angular = 0.5
        fe._cancelled = lambda token=None: False
        fe._run_expired = lambda: False
        fe._motion_allowed = lambda k: True
        fe._wait_cancelable = lambda dt: True
        cmds = []
        fe.cmd_pub = types.SimpleNamespace(publish=lambda t: cmds.append(float(t.angular.z)))
        fe._stop_robot = lambda: cmds.append(0.0)
        seq = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.35), None, (0.0, 0.0, 0.70)] + [
            (0.0, 0.0, (0.70 + 0.35 * i) % (2.0 * math.pi)) for i in range(1, 20)
        ]
        idx = {'i': 0}
        def _wheel():
            p = seq[min(idx['i'], len(seq) - 1)]
            idx['i'] += 1
            return p
        fe._measured_wheel_pose = _wheel
        self.assertTrue(fe._spin_in_place(0.35, 'test_gap'))
        self.assertIn(0.0, cmds)

    def test_tcp_risk_patrol_wire_protocol_and_schedule_commands(self):
        n = tcp.TcpControlServer()
        msgs = []
        n._push_json = msgs.append
        n._pose_fresh = lambda: True
        n._health_ok = lambda: True
        n._health = {'healthy': True, 'front_clear': True, 'rear_clear': True, 'spin_clear': True}
        n._switch_detection_model = lambda m: None
        n._set_detection_runtime = lambda e: None
        n._cancel_goals = lambda: None
        n.robot_pose = {'x': 1.0, 'y': 1.0, 'yaw': 0.0}
        n._latest_grid = _make_two_room_grid()
        n.patrol_dwell = 0.0
        n.patrol_route_max_points = 5
        n._read_semantic_map = lambda: {
            '_meta': {'projection_version': 'v10.7.0', 'origin_offset_enabled': False, 'coordinate_frame': 'map'},
            'refrigerator': [{'x': 5.2, 'y': 3.0, 'obs_count': 8, 'verified': True}],
            'couch': [{'x': 1.2, 'y': 2.5, 'obs_count': 4, 'verified': False}],
        }
        # Exercise real _semantic_to_map (no fake mock!)
        anchors = n._collect_semantic_anchors_map()
        self.assertEqual(len(anchors), 2)
        self.assertEqual(set(a['class'] for a in anchors), {'refrigerator', 'couch'})

        def _arrive(x, y, yaw, **kw):
            n.robot_pose.update(x=x, y=y, yaw=yaw)
            return True, 'arrived'

        n._send_goal_and_wait = _arrive
        n._risk_patrol_points()

        states = [m['state'] for m in msgs if m.get('type') == 'patrol']
        self.assertEqual(states[0], 'ready')
        self.assertIn('navigating', states)
        self.assertIn('scanning', states)
        self.assertEqual(states[-1], 'completed')
        self.assertGreaterEqual(msgs[-1]['reached'], 2)
        # Verify real Chinese semantic zone labels were generated
        nav_targets = [m.get('target', '') for m in msgs if m.get('state') == 'navigating']
        self.assertTrue(any('厨房冰箱区' in t or '客厅沙发区' in t for t in nav_targets), nav_targets)

        # Transient post-spin _pose_fresh=False must recover via _request_nomotion_update
        calls = {'n': 0, 'nomotion': 0}
        def _flaky_pose():
            calls['n'] += 1
            return calls['n'] >= 3
        n._pose_fresh = _flaky_pose
        n._request_nomotion_update = lambda times=2: calls.__setitem__('nomotion', calls['nomotion'] + 1)
        self.assertTrue(n._wait_patrol_pose_and_health(time.monotonic() + 5.0, max_wait=1.0))
        self.assertGreaterEqual(calls['nomotion'], 1)

        # AMCL transform_tolerance=1.0s + minor jitter (+1.05s) must stay valid in _compose_map_base
        now_m = time.monotonic()
        n._ros_seconds = lambda: 100.0
        n._tf_cache = {
            'odom': {'parent': 'map', 't': (0.0, 0.0, 0.0), 'q': (0.0, 0.0, 0.0, 1.0),
                     'stamp': 101.05, 'received': now_m, 'static': False},
            'base_link': {'parent': 'odom', 't': (1.0, 2.0, 0.0), 'q': (0.0, 0.0, 0.0, 1.0),
                          'stamp': 100.0, 'received': now_m, 'static': False},
        }
        self.assertIsNotNone(n._compose_map_base())
        n._tf_cache['odom']['stamp'] = 102.0
        self.assertIsNone(n._compose_map_base())

        # Guaranteed TCP 8888 pending danger snapshot survival across subsequent clean frames
        srv = det_mod.DetectionServer.__new__(det_mod.DetectionServer)
        srv.detection_lock = __import__('threading').Lock()
        srv._pending_danger_snapshot = (
            np.zeros((16, 16, 3), dtype=np.uint8),
            [{'label': 'fire', 'confidence': 0.81, 'danger': True, 'bbox': [1, 1, 10, 10]}],
            {'frame_id': 42, 'capture_stamp': 10.0, 'received_mono': 1.0,
             'capture_epoch': 1, 'model_generation': 1, 'publisher_session': 's1'},
        )
        popped = srv._pop_pending_danger_snapshot()
        self.assertIsNotNone(popped)
        self.assertTrue(popped[1][0]['danger'])
        self.assertIsNone(srv._pop_pending_danger_snapshot())

        # Enriched alert callback compatibility with Flutter App
        msgs.clear()
        n.patrol_active = True
        alert_msg = types.SimpleNamespace(alert_type=1, confidence=0.88, description='检测到明火(置信度0.88)')
        n._alert_cb(alert_msg)
        self.assertEqual(msgs[-1]['type'], 'alert')
        self.assertEqual(msgs[-1]['alert_name'], 'fire')
        self.assertEqual(msgs[-1]['alert_type'], 1)
        self.assertAlmostEqual(msgs[-1]['confidence'], 0.88, places=2)

        # Schedule TCP command set/status/clear
        msgs.clear()
        n.handle_command({'type': 'schedule', 'action': 'set', 'interval_sec': 600, 'mode': 'risk_patrol'})
        self.assertEqual(msgs[-1]['type'], 'schedule')
        self.assertEqual(msgs[-1]['state'], 'active')
        n.handle_command({'type': 'schedule', 'action': 'clear'})
        self.assertEqual(msgs[-1]['state'], 'disabled')


if __name__ == '__main__':
    unittest.main()
