# -*- coding: utf-8 -*-
"""Real planning and worker execution, no ROS/hardware."""
import math
import os
import sys
import types
import unittest
from unittest import mock
import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from cruise_planner import CruisePlanner
with open(os.path.join(HERE, 'test_app_wire_v1071.py'), encoding='utf-8') as f:
    harness = f.read().split('passed = 0')[0]
ns = {'__file__': os.path.join(HERE, 'test_app_wire_v1071.py'), '__name__': 'h108'}
exec(compile(harness, 'h108', 'exec'), ns)
tcp = ns['tcp']

def grid(a, ox=0., oy=0.):
    return a.shape[1], a.shape[0], .05, ox, oy, a.ravel().tolist()

class CruiseTests(unittest.TestCase):
    def setUp(self):
        self.p = CruisePlanner()
        self.room = np.zeros((60, 80), dtype=int)
        self.room[[0, -1], :] = 100
        self.room[:, [0, -1]] = 100
        self.pose = {'x': 1., 'y': 1.}
        n = self.n = tcp.TcpControlServer()
        self.messages = []
        n._push_json = self.messages.append
        n._pose_fresh = lambda: True
        n._health_ok = lambda: True
        n._switch_detection_model = lambda mode: None
        n._set_detection_runtime = lambda enabled: None
        n.robot_pose = {'x': 1., 'y': 1., 'yaw': 0.}
        n._latest_grid = grid(self.room)
        n.patrol_dwell = 0.
        n.patrol_max_points = 3
        n._cancel_goals = lambda: None
        def arrive(x, y, yaw, **kwargs):
            n.robot_pose.update(x=x, y=y, yaw=yaw)
            return True, 'arrived'
        n._send_goal_and_wait = arrive

    def test_mapping_admission_does_not_require_initial_scan(self):
        self.n._health_ok = lambda: False
        owner = self.n._reserve_task('mapping')
        self.assertTrue(self.n._resume_task(owner))
        self.n._release_task(owner)
        self.assertTrue(self.n._permit_stopped)

    def test_probability_free_space_is_patrollable(self):
        self.room[self.room == 0] = 15
        point, reason = self.p.next_point(grid(self.room), self.pose)
        self.assertIsNotNone(point)
        self.room[self.room == 15] = 26
        point, reason = self.p.next_point(grid(self.room), self.pose)
        self.assertIsNone(point)

    def test_open_room(self):
        p, reason = self.p.next_point(grid(self.room), self.pose)
        self.assertEqual(reason, 'ok')
        self.assertGreaterEqual(p['path_distance'], .4)
        self.assertEqual(self.room[int(p['y']/.05), int(p['x']/.05)], 0)

    def test_unknown_never_selected(self):
        p, _ = self.p.next_point(grid(np.full((60, 80), -1)), self.pose)
        self.assertIsNone(p)

    def test_wall_or_unknown_disconnects_rooms(self):
        for value in (-1, 100):
            self.room[:, 40] = value
            p, _ = self.p.next_point(grid(self.room), self.pose)
            self.assertLess(p['x'], 2.)

    def test_too_narrow_corridor(self):
        a = np.full((30, 100), 100)
        a[12:18, :] = 0  # 0.30m: grid/body margin leaves no robust center.
        p, _ = self.p.next_point(grid(a), {'x': 1., 'y': .75})
        self.assertIsNone(p)

    def test_wide_corridor(self):
        a = np.full((30, 100), 100)
        a[8:22, :] = 0  # 0.70m including quantization allowance.
        p, _ = self.p.next_point(grid(a), {'x': 1., 'y': .75})
        self.assertIsNotNone(p)

    def test_indoor_40cm_corridor_uses_oriented_body(self):
        for vertical in (False, True):
            a = np.full((30, 100), 100)
            a[11:19, :] = 0
            pose = {'x': 1., 'y': .75, 'yaw': 0.}
            if vertical:
                a = a.T
                pose = {'x': .75, 'y': 1., 'yaw': math.pi/2}
            p, reason = self.p.next_point(grid(a), pose)
            self.assertEqual(reason, 'ok')
            self.assertTrue(self.p.footprint_clear(a == 0, .05, 0., 0., p['x'], p['y'], p['yaw']))

    def test_oriented_body_does_not_hide_corner_or_unknown(self):
        a = np.zeros((40, 40), dtype=int)
        for occupied in (-1, 100):
            a[22, 23] = occupied  # front right corner; outside inscribed circle
            self.assertFalse(self.p.footprint_clear(a == 0, .05, 0., 0., 1., 1., 0.))
        self.assertFalse(self.p.footprint_clear(a == 0, .05, 0., 0., .1, 1., 0.))

    def test_no_repeated_success_or_failed_goal(self):
        excluded = []
        for _ in range(6):
            p, _ = self.p.next_point(grid(self.room), self.pose, excluded)
            self.assertIsNotNone(p)
            for other in excluded:
                self.assertGreaterEqual(math.hypot(p['x']-other['x'], p['y']-other['y']), .7)
            excluded.append(p)

    def test_negative_coordinates(self):
        p, _ = self.p.next_point(grid(self.room, -2., -2.), {'x': -1., 'y': -1.})
        self.assertIsNotNone(p)
        p, _ = self.p.next_point(grid(self.room), {'x': -.001, 'y': 1.})
        self.assertIsNone(p)

    def test_bad_shape_and_values(self):
        with self.assertRaises(ValueError):
            self.p.next_point((2, 2, .05, 0., 0., [0]), self.pose)
        self.room[0, 0] = 255
        with self.assertRaises(ValueError):
            self.p.next_point(grid(self.room), self.pose)

    def test_nan_and_invalid_geometry(self):
        with self.assertRaises(ValueError):
            self.p.next_point(grid(self.room), {'x': math.nan, 'y': 1.})
        with self.assertRaises(ValueError):
            CruisePlanner(radius=-1)

    def test_bounded_cruise_without_objects(self):
        self.n._cruise_points()
        self.assertEqual(self.messages[-1]['state'], 'error')  # point cap is not full coverage
        self.assertEqual(self.messages[-1]['reached'], 3)

    def test_failures_do_not_scan_or_complete(self):
        self.n._send_goal_and_wait = lambda *a, **k: (False, 'no path')
        self.n._cruise_points()
        self.assertEqual(self.messages[-1]['state'], 'error')
        self.assertEqual(self.messages[-1]['failed'], 3)
        self.assertNotIn('scanning', [m['state'] for m in self.messages])

    def test_cancel_during_leg(self):
        calls = []
        def cancel(*a, **k):
            calls.append(a)
            self.n.stop_event.set()
            return False, 'cancel'
        self.n._send_goal_and_wait = cancel
        self.n._cruise_points()
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.messages[-1]['state'], 'stopped')

    def test_success_requires_current_pose_at_goal(self):
        self.n._send_goal_and_wait = lambda *a, **k: (True, 'arrived')
        self.n._cruise_points()
        self.assertEqual(self.messages[-1]['reached'], 0)
        self.assertEqual(self.messages[-1]['state'], 'error')

    def test_health_lost_worker_cleans_up(self):
        self.n._start_nav = lambda: True
        self.n._health_ok = lambda: False
        self.n._patrol_worker('cruise')
        self.assertEqual(self.messages[-1]['state'], 'error')
        self.assertFalse(self.n.patrol_active)
        self.assertEqual(self.n.cmd_vel_pub.msgs[-1].linear.x, 0)
        self.assertEqual(self.n.model_set_pub.msgs[-1].data, 'mapping')

    def test_missing_grid_no_goals(self):
        self.n._latest_grid = None
        self.n._start_nav = lambda: True
        with mock.patch.object(self.n, '_send_goal_and_wait') as send:
            self.n._patrol_worker('cruise')
        send.assert_not_called()
        self.assertEqual(self.messages[-1]['state'], 'error')

    def test_unknown_mode_rejected(self):
        with mock.patch.object(self.n, '_admit_task') as admit:
            self.assertFalse(self.n.start_patrol('oops'))
        admit.assert_not_called()

    def test_semantic_mode_available(self):
        self.n._start_nav = lambda: True
        self.n._build_patrol_points = lambda: [{'label': 'chair'}]
        with mock.patch.object(self.n, '_patrol_points_vision') as points:
            self.n._patrol_worker('semantic')
        points.assert_called_once()

    def test_schema_separate_from_version(self):
        self.assertEqual(tcp.BRIDGE_VERSION, 'v10.8.27')
        self.assertEqual(tcp.SEMANTIC_PROJECTION_VERSION, 'v10.7.0')

    def test_no_grid_gate_fails_closed(self):
        self.n._latest_grid = None
        with mock.patch.object(tcp.time, 'sleep', lambda *a: None):
            self.assertFalse(self.n._scan_map_gate()[0])

    def test_only_ros_row_order(self):
        self.n._latest_scan = object()
        with mock.patch.object(self.n, '_mismatch_for', return_value=(.9, 10, 9, False, 'bad')) as fn:
            ratio, _ = self.n.scan_map_mismatch()
        self.assertEqual(ratio, .9)
        self.assertEqual(fn.call_count, 1)
        self.assertFalse(fn.call_args.args[-1])

    def test_lost_health_during_goal_cancels_real_wait_loop(self):
        client = self.n.move_base_client = mock.Mock()
        def lose_health(*args):
            self.n._health_ok = lambda: False
            return False
        client.wait_for_result.side_effect = lose_health
        ok, _ = tcp.TcpControlServer._send_goal_and_wait(self.n, 2., 1., timeout=5.)
        self.assertFalse(ok)
        client.cancel_goal.assert_called_once()
        self.assertEqual(client.wait_for_result.call_count, 1)

    def test_stale_pose_before_goal_sends_nothing(self):
        self.n._pose_fresh = lambda: False
        client = self.n.move_base_client = mock.Mock()
        ok, _ = tcp.TcpControlServer._send_goal_and_wait(self.n, 2., 1.)
        self.assertFalse(ok)
        client.send_goal.assert_not_called()

    def test_pose_lost_at_action_success_not_arrived(self):
        client = self.n.move_base_client = mock.Mock()
        def lose_pose(*args):
            self.n._pose_fresh = lambda: False
            return True
        client.wait_for_result.side_effect = lose_pose
        client.get_state.return_value = tcp.GoalStatus.SUCCEEDED
        ok, _ = tcp.TcpControlServer._send_goal_and_wait(self.n, 2., 1.)
        self.assertFalse(ok)
        client.cancel_goal.assert_called_once()

    def test_map_frame_rotation_and_nan_rejected(self):
        q = types.SimpleNamespace(x=0., y=0., z=0., w=1.)
        info = types.SimpleNamespace(width=2, height=2, resolution=.05,
            origin=types.SimpleNamespace(position=types.SimpleNamespace(x=0., y=0.), orientation=q))
        msg = types.SimpleNamespace(info=info, data=[0]*4,
                                    header=types.SimpleNamespace(frame_id='odom'))
        self.n._grid_cb(msg)
        self.assertIsNone(self.n._latest_grid)
        msg.header.frame_id = 'map'
        q.z = .2
        self.n._grid_cb(msg)
        self.assertIsNone(self.n._latest_grid)
        q.z = math.nan
        self.n._grid_cb(msg)
        self.assertIsNone(self.n._latest_grid)
        q.z = 0.
        self.n._grid_cb(msg)
        self.assertIsNotNone(self.n._latest_grid)

if __name__ == '__main__':
    unittest.main()
