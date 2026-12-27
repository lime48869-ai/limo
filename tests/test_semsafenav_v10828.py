# -*- coding: utf-8 -*-
"""Regression tests for SemSafeNav (v10.8.28): adaptive furniture standoff,
clearance-consistent two-pass coverage, and SemCSM-AMCL bridge integration."""
import math
import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest import mock
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from visual_servo_core import adaptive_furniture_view_max, furniture_map_distance_tolerance
from cruise_planner import CruisePlanner
from task_progress import Coverage
from object_approach import approach_goals
from global_pose_seed import extract_semantic_landmarks, score_semantic_hypothesis
import test_cruise_v108 as ct


class SemSafeNavTests(unittest.TestCase):
    def test_adaptive_furniture_view_standoff_scales_with_category(self):
        self.assertAlmostEqual(adaptive_furniture_view_max(['refrigerator']), 0.70)
        self.assertGreaterEqual(adaptive_furniture_view_max(['couch']), 1.0)
        self.assertGreaterEqual(adaptive_furniture_view_max(['bed']), 1.0)
        # Vertical-FOV aware framing keeps elevated TV screens inside low-camera VFOV
        self.assertGreaterEqual(adaptive_furniture_view_max(['tv']), 1.40)
        self.assertEqual(adaptive_furniture_view_max(['unknown_widget']), 0.0)
        self.assertAlmostEqual(furniture_map_distance_tolerance(['refrigerator']), 0.35)
        self.assertGreaterEqual(furniture_map_distance_tolerance(['couch']), 0.65)
        self.assertGreaterEqual(furniture_map_distance_tolerance(['tv']), 0.70)

    def test_clearance_gated_midroute_handoff_blocks_doorway_jamb_and_cautious_mode(self):
        ok_fn = ct.tcp.midroute_clearance_ok
        # Open room -> allowed
        self.assertTrue(ok_fn({'mode': 'normal', 'motion_level': 'CLEAR', 'front_min': 1.20, 'min': 0.72}))
        # Missing health dict (legacy unit mocks) -> backward-compatible True
        self.assertTrue(ok_fn(None))
        # Doorway jamb CAUTION / tight front clearance (C3 failure mode) -> blocked
        self.assertFalse(ok_fn({'mode': 'normal', 'motion_level': 'CAUTION', 'front_min': 0.48, 'min': 0.47}))
        self.assertFalse(ok_fn({'mode': 'normal', 'motion_level': 'CLEAR', 'front_min': 0.55, 'min': 0.50}))
        self.assertFalse(ok_fn({'mode': 'normal', 'motion_level': 'CLEAR', 'front_min': 1.10, 'min': 0.30}))
        # Narrow 40-50 cm cautious doorway mode -> blocked
        self.assertFalse(ok_fn({'mode': 'cautious', 'motion_level': 'CLEAR', 'front_min': 1.50, 'min': 0.45}))

    def test_approach_goals_prefer_spacious_clearance_and_support_exclude(self):
        # 5m x 5m room at 0.05m res with target near east wall (4.4, 2.5) and a narrow side wall at y=2.0
        res = 0.05
        w = h = 100
        cells = np.zeros((h, w), dtype=np.int8)
        cells[[0, -1], :] = 100
        cells[:, [0, -1]] = 100
        cells[38:42, 60:90] = 100  # obstacle shelf south of target
        grid = (w, h, res, 0.0, 0.0, cells.ravel())
        pose = {'x': 1.5, 'y': 2.5, 'yaw': 0.0}
        goals = approach_goals(grid, pose, (4.3, 2.5), preferred=1.0, limit=3)
        self.assertTrue(goals)
        # First viewpoint should stay well clear of the shelf (y=1.9..2.1)
        self.assertGreater(goals[0][1], 2.25)
        # Excluding the first goal returns a distinct alternative
        alt = approach_goals(grid, pose, (4.3, 2.5), preferred=1.0, limit=2, exclude=[goals[0][:2]])
        self.assertTrue(alt)
        self.assertGreaterEqual(math.hypot(alt[0][0] - goals[0][0], alt[0][1] - goals[0][1]), 0.45)

    def test_idf_static_landmarks_vs_naive_movable_ablation(self):
        semap = {
            '_meta': {'coordinate_frame': 'map'},
            'refrigerator': [{'x': 4.0, 'y': 2.0, 'confidence': 0.9, 'obs_count': 10}],
            'chair': [{'x': 1.0 + 0.5 * i, 'y': 1.0, 'confidence': 0.9, 'obs_count': 10,
                       'localization_reference': False} for i in range(4)],
        }
        static_lms = extract_semantic_landmarks(semap)
        naive_lms = extract_semantic_landmarks(semap, include_movable=True, use_idf=False)
        self.assertEqual([lm['label'] for lm in static_lms], ['refrigerator'])
        self.assertEqual(len(naive_lms), 5)
        # Verify IDF attenuates a repeated static category relative to a unique fixture
        semap_dup = {
            '_meta': {'coordinate_frame': 'map'},
            'refrigerator': [{'x': 4.0, 'y': 2.0, 'confidence': 0.9, 'obs_count': 10}],
            'couch': [{'x': 1.0, 'y': 3.0, 'confidence': 0.9, 'obs_count': 10},
                      {'x': 3.0, 'y': 3.0, 'confidence': 0.9, 'obs_count': 10},
                      {'x': 5.0, 'y': 3.0, 'confidence': 0.9, 'obs_count': 10},
                      {'x': 6.0, 'y': 3.0, 'confidence': 0.9, 'obs_count': 10}],
        }
        dup_lms = extract_semantic_landmarks(semap_dup)
        w_fridge = [lm['weight'] for lm in dup_lms if lm['label'] == 'refrigerator'][0]
        w_couch = [lm['weight'] for lm in dup_lms if lm['label'] == 'couch'][0]
        self.assertAlmostEqual(w_couch, w_fridge / 2.0, places=4)
        # Confirm score_semantic_hypothesis honors IDF weights (unique fridge match beats mismatched couch)
        cells = np.zeros((100, 140), dtype=np.int16)
        obs = [
            {'label': 'refrigerator', 'bearing': 0.0, 'range': 2.0, 'confidence': 0.9},
            {'label': 'couch', 'bearing': math.pi, 'range': 2.0, 'confidence': 0.9},
        ]
        sc, matched = score_semantic_hypothesis((2.0, 2.0, 0.0), obs, dup_lms, cells, 140, 100, 0.05, 0.0, 0.0)
        self.assertEqual(matched, 1)
        self.assertGreater(sc, 0.20)  # fridge weight (1.0) dominates half-weighted couch (0.5)

    def test_clearance_consistent_coverage_excludes_unreachable_wall_slivers(self):
        # 2.5m x 2.5m room at 0.05m res with 0.20m wall border -> interior in [0.20, 2.30].
        # Wall-hugging slivers at [0.385, 0.50) are reachable at r=0.185m (registering bin 0),
        # but physically unvisitable when center-to-wall standoff is ~0.35m (0.20+0.35=0.55 > 0.50).
        res = 0.05
        w = h = 50
        a = np.zeros((h, w), dtype=np.int16)
        a[0:4, :] = 100
        a[-4:, :] = 100
        a[:, 0:4] = 100
        a[:, -4:] = 100
        grid = (w, h, res, 0.0, 0.0, a.ravel().tolist())
        pose = {'x': 1.25, 'y': 1.25, 'yaw': 0.0}
        cov_raw = Coverage()
        cov_clear = Coverage()
        planner = CruisePlanner()
        planner.next_point(grid, pose, coverage=cov_raw, coverage_clearance=0.0)
        planner.next_point(grid, pose, coverage=cov_clear, coverage_clearance=0.35)
        # Raw registers outer [0.0..0.5) border bins; clearance-consistent skips unreachable slivers
        self.assertGreater(len(cov_raw.required), len(cov_clear.required))
        self.assertGreater(len(cov_clear.required), 0)

    def test_bridge_global_seed_mode_respects_ablation_flag_and_confirms(self):
        class _FakePoseMsg(object):
            def __init__(self):
                self.header = NS(frame_id='', stamp=None)
                self.pose = NS(
                    pose=NS(position=NS(x=0.0, y=0.0, z=0.0),
                            orientation=NS(x=0.0, y=0.0, z=0.0, w=1.0)),
                    covariance=[0.0] * 36,
                )

        n = ct.tcp.TcpControlServer()
        n._cancelled = lambda: False
        n._pose_fresh = lambda: True
        n._reloc_converged = lambda: True
        n._confirm_scan_alignment = lambda: (True, 'endpoint match 92%')
        n._request_nomotion_update = lambda times=1: None
        n._wait_cancel = lambda dt: None
        n._laser_pose_in_base = lambda scan: (0.0, 0.0, 0.0)
        n._scan_age = lambda: 0.05
        n._latest_scan = NS(angle_min=-math.pi, angle_increment=0.02, range_min=0.05, range_max=8.0, ranges=[2.0] * 180)
        n._latest_grid = (10, 10, 0.05, 0.0, 0.0, [0] * 100)
        n._read_semantic_map = lambda: None

        # When mode='off', global seed must immediately return False (pure AMCL ablation)
        n.global_seed_mode = 'off'
        self.assertFalse(n._try_global_pose_seed())

        # When mode='semantic' and propose_global returns a proposal, AMCL is seeded and verified
        n.global_seed_mode = 'semantic'
        with mock.patch.object(ct.tcp, 'PoseWithCovarianceStamped', _FakePoseMsg), \
             mock.patch('global_pose_seed.propose_global',
                        return_value=({'x': 1.2, 'y': 2.3, 'yaw': 0.5}, 'accepted_semantic', 'ok')):
            self.assertTrue(n._try_global_pose_seed())
        self.assertEqual(n.reloc_quality, 'good')
        self.assertEqual(len(n.initialpose_pub.msgs), 1)
        self.assertAlmostEqual(n.initialpose_pub.msgs[0].pose.pose.position.x, 1.2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
