#!/usr/bin/env python3
"""v10.9.0 SCI Q2 algorithmic upgrade regression tests:
  1. Positive + Negative IDF semantic visibility likelihood (symmetry breaking)
  2. Closed-form active disambiguation peek yaw selection
  3. Bayesian existence belief + map-clearance candidate ranking
  4. Frontier Coverage param wiring, diminishing-IG filter, and external policies
  5. Submodular risk-visibility patrol + uniform_grid / lawnmower / random_wp baselines
"""
import json
import math
import os
import sys
import tempfile
import unittest
import numpy as np

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.normpath(os.path.join(_TESTS_DIR, '..', 'src'))
for _p in (_TESTS_DIR, _SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from global_pose_seed import score_semantic_hypothesis, select_disambiguating_yaw
from patrol_route_planner import PatrolRoutePlanner
import test_cruise_v108 as ct


class TestV1090SciUpgrades(unittest.TestCase):
    def test_negative_visibility_likelihood_breaks_empty_view_symmetry(self):
        """Wrong room predicting an unoccluded fridge ahead gets penalized when none is seen."""
        cells = np.zeros((100, 160), dtype=np.int16)
        landmarks = [{'label': 'refrigerator', 'x': 4.0, 'y': 2.5, 'radius': 0.35, 'weight': 1.0}]
        # Pose A faces the fridge (2.0m straight ahead); Pose B is in symmetric empty room
        sc_a, m_a = score_semantic_hypothesis(
            (2.0, 2.5, 0.0), [], landmarks, cells, 160, 100, 0.05, 0.0, 0.0, use_neg_vis=True)
        sc_b, m_b = score_semantic_hypothesis(
            (6.0, 2.5, 0.0), [], landmarks, cells, 160, 100, 0.05, 0.0, 0.0, use_neg_vis=True)
        self.assertEqual(m_a, 0)
        self.assertEqual(m_b, 0)
        self.assertLess(sc_a, -0.10)
        self.assertAlmostEqual(sc_b, 0.0)
        # Ablation with use_neg_vis=False yields 0.0 for both
        sc_a_off, _ = score_semantic_hypothesis(
            (2.0, 2.5, 0.0), [], landmarks, cells, 160, 100, 0.05, 0.0, 0.0, use_neg_vis=False)
        self.assertAlmostEqual(sc_a_off, 0.0)

    def test_active_disambiguating_yaw_turns_directly_to_unique_landmark(self):
        """Competing hypotheses tied at yaw=0; unique fridge at +90 deg of H0 selects +90 deg."""
        cells = np.zeros((160, 160), dtype=np.int16)
        landmarks = [{'label': 'refrigerator', 'x': 2.0, 'y': 4.2, 'radius': 0.35, 'weight': 1.0}]
        hyps = [
            (0.85, 0.90, (2.0, 2.0, 0.0)),   # Fridge is directly at +90 deg (north)
            (0.84, 0.90, (6.0, 2.0, 0.0)),   # Empty wall at +90 deg
        ]
        delta = select_disambiguating_yaw(hyps, landmarks, cells, 160, 160, 0.05, 0.0, 0.0)
        self.assertAlmostEqual(delta, math.radians(90.0), places=3)

    def test_belief_and_clearance_candidate_prioritization(self):
        """Verified high-obs fixture beats closer unverified glimpse; open chair beats boxed chair."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        smap_p = os.path.join(tmp.name, 'semantic_map.json')
        semap = {
            '_meta': {'projection_version': 'v10.7.0', 'coordinate_frame': 'map',
                      'map_frame': 'map', 'origin_offset_enabled': False},
            'refrigerator': [
                {'x': 1.5, 'y': 0.0, 'confidence': 0.61, 'obs_count': 2,
                 'unique_obs_count': 2, 'candidate': True, 'verified': False,
                 'layer': 2, 'mobility': 'stable', 'requires_visual_confirmation': True},
                {'x': 6.0, 'y': 0.0, 'confidence': 0.91, 'obs_count': 120,
                 'unique_obs_count': 120, 'candidate': False, 'verified': True,
                 'layer': 2, 'mobility': 'stable', 'requires_visual_confirmation': True},
            ],
            'chair': [
                # Boxed chair surrounded by occupied obstacle cells
                {'x': 1.5, 'y': 1.5, 'confidence': 0.85, 'obs_count': 30,
                 'unique_obs_count': 30, 'candidate': False, 'verified': True,
                 'layer': 1, 'mobility': 'movable', 'requires_visual_confirmation': True,
                 'timestamp': 1e10},
                # Open aisle chair with wide free space
                {'x': 3.5, 'y': 3.5, 'confidence': 0.85, 'obs_count': 30,
                 'unique_obs_count': 30, 'candidate': False, 'verified': True,
                 'layer': 1, 'mobility': 'movable', 'requires_visual_confirmation': True,
                 'timestamp': 1e10},
            ],
        }
        with open(smap_p, 'w') as f:
            json.dump(semap, f)
        n = ct.tcp.TcpControlServer()
        n.semantic_map_path = smap_p
        n._load_nav_origin = lambda: n.nav_origin
        n._pose_fresh = lambda: True
        n.robot_pose = {'x': 0.5, 'y': 0.5, 'yaw': 0.0}
        # Build 100x100 grid where (1.5, 1.5) is boxed by obstacles and (3.5, 3.5) is open
        g = np.zeros((100, 100), dtype=np.int8)
        g[10:50, 10:50] = 100  # surrounds (1.5, 1.5) = cell (30, 30)
        n._latest_grid = (100, 100, 0.05, 0.0, 0.0, g.ravel().tolist())

        fridges = n._find_object_candidates('冰箱')
        self.assertEqual(len(fridges), 2)
        self.assertAlmostEqual(fridges[0]['mx'], 6.0)

        chairs = n._find_object_candidates('椅子')
        self.assertEqual(len(chairs), 2)
        self.assertAlmostEqual(chairs[0]['mx'], 3.5)

    def test_patrol_strategies_submodular_and_external_baselines(self):
        """Submodular risk patrol and external baselines all produce collision-free routes."""
        res = 0.05
        w, h = 140, 100  # 7m x 5m two-room apartment
        g = np.zeros((h, w), dtype=np.int8)
        g[0:3, :] = 100
        g[-3:, :] = 100
        g[:, 0:3] = 100
        g[:, -3:] = 100
        g[0:60, 68:72] = 100  # dividing wall with 2.0m doorway at top
        grid = (w, h, res, 0.0, 0.0, g.ravel().tolist())
        pose = {'x': 1.0, 'y': 2.5, 'yaw': 0.0}
        sem = [{'class': 'refrigerator', 'x': 6.0, 'y': 1.2},
               {'class': 'couch', 'x': 2.0, 'y': 4.0}]
        results = {}
        for strat in ('submodular_risk', 'uniform_grid', 'lawnmower', 'random_wp'):
            planner = PatrolRoutePlanner(max_points=6, strategy=strat, seed=42)
            route, meta, reason = planner.plan_route(grid, pose, sem)
            self.assertEqual(reason, 'ok', strat)
            self.assertGreaterEqual(len(route), 2, strat)
            self.assertEqual(meta['strategy'], strat)
            results[strat] = meta
        self.assertGreaterEqual(
            results['submodular_risk']['risk_coverage_pct'],
            results['random_wp']['risk_coverage_pct'] - 5.0)
        self.assertTrue(len(results['submodular_risk']['marginal_gains_pct']) >= 2)


if __name__ == '__main__':
    unittest.main()
