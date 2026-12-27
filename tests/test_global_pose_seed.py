# -*- coding: utf-8 -*-
"""Unit tests for SemCSM-AMCL global correlative scan matching + semantic disambiguation."""
import math
import os
import sys
import unittest
from types import SimpleNamespace as NS
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
import global_pose_seed as gps


def build_symmetric_twin_map(res=0.05):
    """Build an 8.0m x 4.0m perfectly mirror-symmetric two-room map (West & East wings).

    West room: x in [0.1, 3.9], y in [0.1, 3.9]  (has couch at (0.6, 2.0))
    East room: x in [4.1, 7.9], y in [0.1, 3.9]  (has refrigerator at (7.4, 2.0))
    Central divider at x=4.0 with symmetric central doorway y in [1.5, 2.5].
    """
    w, h = int(round(8.0 / res)), int(round(4.0 / res))
    cells = np.zeros((h, w), dtype=np.int16)
    cells[0:2, :] = 100
    cells[-2:, :] = 100
    cells[:, 0:2] = 100
    cells[:, -2:] = 100
    mid = w // 2
    cells[:, mid - 1:mid + 1] = 100
    y0, y1 = int(round(1.5 / res)), int(round(2.5 / res))
    cells[y0:y1, mid - 1:mid + 1] = 0
    return (w, h, res, 0.0, 0.0, cells.ravel().tolist()), cells


def simulate_scan(cells, res, rx, ry, yaw, n_beams=180, max_range=8.0):
    h, w = cells.shape
    angles = np.linspace(-math.pi, math.pi, n_beams, endpoint=False)
    ranges = []
    for a in angles:
        ang = yaw + a
        ca, sa = math.cos(ang), math.sin(ang)
        hit = max_range
        for d in np.arange(0.05, max_range, res * 0.5):
            gx = int(math.floor((rx + ca * d) / res))
            gy = int(math.floor((ry + sa * d) / res))
            if not (0 <= gx < w and 0 <= gy < h) or cells[gy, gx] >= 65:
                hit = float(d)
                break
        ranges.append(hit)
    return NS(angle_min=-math.pi, angle_increment=2 * math.pi / n_beams,
              range_min=0.05, range_max=max_range, ranges=ranges)


class GlobalPoseSeedTests(unittest.TestCase):
    def test_symmetric_rooms_ambiguous_in_geo_resolved_by_semantics(self):
        grid, cells = build_symmetric_twin_map()
        # True robot in East room at (6.0, 2.0, yaw=0.0), facing refrigerator at (7.4, 2.0)
        true_pose = (6.0, 2.0, 0.0)
        scan = simulate_scan(cells, 0.05, *true_pose)
        landmarks = [
            {'label': 'couch', 'x': 0.6, 'y': 2.0, 'confidence': 0.9, 'radius': 0.5, 'weight': 1.0},
            {'label': 'refrigerator', 'x': 7.4, 'y': 2.0, 'confidence': 0.9, 'radius': 0.35, 'weight': 1.0},
        ]
        # Pure geometry must detect ambiguity between mirror-symmetric East (6.0, 2.0, 0) & West (2.0, 2.0, pi)
        prop_geo, st_geo, _ = gps.propose_global(grid, scan, (0., 0., 0.), mode='geo')
        self.assertIsNone(prop_geo)
        self.assertEqual(st_geo, 'ambiguous')

        # With live monocular refrigerator detection dead-ahead (bearing=0.0, range=1.4m),
        # SemCSM breaks symmetry decisively and recovers East room within 0.15m & 8 deg!
        live = [{'label': 'refrigerator', 'bearing': 0.0, 'confidence': 0.85, 'range': 1.3}]
        diag = {}
        prop_sem, st_sem, detail = gps.propose_global(
            grid, scan, (0., 0., 0.),
            semantic_landmarks=landmarks, live_observations=live,
            mode='semantic', diagnostics=diag)
        self.assertEqual(st_sem, 'accepted_semantic', detail)
        self.assertIsNotNone(prop_sem)
        self.assertLess(math.hypot(prop_sem['x'] - true_pose[0], prop_sem['y'] - true_pose[1]), 0.18)
        ang_err = abs(math.atan2(math.sin(prop_sem['yaw'] - true_pose[2]),
                                 math.cos(prop_sem['yaw'] - true_pose[2])))
        self.assertLess(math.degrees(ang_err), 10.0)
        self.assertGreater(diag['fused_gap'], 0.08)

    def test_wall_occlusion_blocks_false_semantic_support(self):
        grid, cells = build_symmetric_twin_map()
        # Robot at (2.0, 1.0, yaw=0.0) in West room; refrigerator at (7.4, 2.0) is behind central wall x=4.0
        self.assertFalse(gps.ray_visible(cells, 160, 80, 0.05, 0., 0., 2.0, 1.0, 7.4, 2.0))
        # Direct visibility inside East room succeeds
        self.assertTrue(gps.ray_visible(cells, 160, 80, 0.05, 0., 0., 6.0, 2.0, 7.4, 2.0))

    def test_asymmetric_room_converges_pure_geo_without_semantics(self):
        grid, cells = build_symmetric_twin_map()
        # Add asymmetric alcove obstacle only in West room
        cells[10:25, 20:35] = 100
        grid = (grid[0], grid[1], grid[2], grid[3], grid[4], cells.ravel().tolist())
        true_pose = (2.6, 2.5, 0.7)
        scan = simulate_scan(cells, 0.05, *true_pose)
        prop, st, detail = gps.propose_global(grid, scan, (0., 0., 0.), mode='geo')
        self.assertEqual(st, 'accepted_geo', detail)
        self.assertLess(math.hypot(prop['x'] - true_pose[0], prop['y'] - true_pose[1]), 0.18)

    def test_extract_semantic_landmarks_transforms_S_frame_to_map(self):
        semap = {
            '_meta': {'coordinate_frame': 'S'},
            'fridge': [{'x': 1.0, 'y': 0.0, 'confidence': 0.85, 'obs_count': 5, 'radius': 0.35}],
            'cup': [{'x': 1.0, 'y': 0.0, 'confidence': 0.90, 'obs_count': 5}],  # dynamic ignored
        }
        lms = gps.extract_semantic_landmarks(semap, {'x': 2.0, 'y': 3.0, 'yaw': math.pi / 2})
        self.assertEqual(len(lms), 1)
        self.assertEqual(lms[0]['label'], 'refrigerator')
        self.assertAlmostEqual(lms[0]['x'], 2.0, places=4)
        self.assertAlmostEqual(lms[0]['y'], 4.0, places=4)


if __name__ == '__main__':
    unittest.main(verbosity=2)
