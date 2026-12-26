# -*- coding: utf-8 -*-
"""v10.8.10 semantic target ordering and actual recovery execution."""
import math
import unittest
from unittest import mock
import test_cruise_v108 as ct
import test_safety_reliability_v107 as ft

class SemanticNavigationTests(unittest.TestCase):
    def test_ranking_uses_current_pose_and_origin_rotation(self):
        n = ct.tcp.TcpControlServer()
        n.semantic_near_weight = 1.
        n._entry_score = lambda entry: 10.
        n._pose_fresh = lambda: True
        n.nav_origin = {'x': 10., 'y': 20., 'yaw': math.pi/2}
        n.robot_pose = {'x': 10., 'y': 24., 'yaw': 0.}
        self.assertAlmostEqual(n._entry_score_near({}, 4., 0.), 10.)
        self.assertAlmostEqual(n._entry_score_near({}, 0., 0.), 6.)
        n._pose_fresh = lambda: False
        self.assertAlmostEqual(n._entry_score_near({}, 4., 0.), 6.)

    def test_old_movable_target_deprioritized_but_fixed_not_expired(self):
        n = ct.tcp.TcpControlServer()
        n.semantic_near_weight = 0.
        n._entry_score = lambda entry: 10.
        with mock.patch.object(ct.tcp.time, 'time', return_value=200000.):
            old = {'mobility': 'movable', 'timestamp': 1000.}
            new = {'mobility': 'movable', 'timestamp': 200000.}
            self.assertGreater(n._entry_score_near(new, 0., 0.), n._entry_score_near(old, 0., 0.))
            self.assertEqual(n._entry_score_near(dict(old, mobility='stable'), 0., 0.), 10.)
            self.assertEqual(n._entry_score_near(dict(new, candidate=True), 0., 0.), 9.75)

    def test_breakout_executes_and_points_toward_target(self):
        n = ft.make_frontier()
        n._reachable_field = lambda pose: (None, .1, 8, 8, {(4, 5)}, {(4, 5): 7}, None, None)
        n.breakout_target = lambda *args: (4, 5)
        n.grid_to_world = lambda x, y: (2., 3.)
        result = n._select_breakout((1., 1., 0.))
        self.assertEqual(result['kind'], 'breakout')
        self.assertAlmostEqual(result['yaw'], math.atan2(2., 1.))
        self.assertAlmostEqual(result['path_len_m'], .7)

    def test_origin_published_before_spin_and_not_replaced_after(self):
        n = ft.make_frontier()
        n.state = n.ST_INIT_SCAN
        n.init_scan = True
        pose = [1., 2., .3]
        n.get_pose = lambda: tuple(pose)
        def spin(*args):
            self.assertEqual(n.mapping_origin, {'x': 1., 'y': 2., 'yaw': .3})
            pose[2] = 1.5
            return True
        n._spin_in_place = spin
        n.step()
        self.assertEqual(n.state, n.ST_EXPLORING)
        self.assertEqual(n.mapping_origin['yaw'], .3)

if __name__ == '__main__':
    unittest.main()
