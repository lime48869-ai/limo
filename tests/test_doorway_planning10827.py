"""Cross-check the fixed minimum entrance width at coarse planning time."""
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from types import SimpleNamespace

import numpy as np
from cruise_planner import CruisePlanner
from object_approach import approach_goals
from task_progress import Coverage

import test_safety_reliability_v107 as harness


def rooms(open_cells, bypass=False):
    cells = np.zeros((67, 85), dtype=np.int8)
    cells[[0, -1], :] = 100
    cells[:, [0, -1, 40]] = 100
    cells[25:25 + open_cells, 40] = 0
    if bypass:
        cells[47:56, 40] = 0
    return cells


def grid(cells):
    h, w = cells.shape
    return w, h, .05, 0., 0., cells.flatten()


POSE = {'x': .80, 'y': 1.45, 'yaw': 0.}
TARGET = (3.75, 1.45)


class PlanningDoors(unittest.TestCase):
    def test_forbidden_passage_cannot_add_coverage_or_furniture_goals(self):
        cells = rooms(7)
        ledger = Coverage()
        CruisePlanner().next_point(grid(cells), POSE, coverage=ledger)
        self.assertFalse(any(x >= 5 for x, y in ledger.required))
        self.assertEqual(approach_goals(grid(cells), POSE, TARGET), [])

    def test_map_exploration_field_cannot_cross_forbidden_passage(self):
        cells = rooms(7)
        field = self.field(cells)
        self.assertNotIn((66, 28), field[4])

    def test_seed_inside_forbidden_passage_cannot_jump_into_room(self):
        self.assertIsNone(self.field(rooms(7), (2.025, 1.425, 0.)))

    def test_wider_route_to_same_destination_is_available(self):
        cells = rooms(7, bypass=True)
        field = self.field(cells)
        self.assertIn((66, 28), field[4])
        self.assertNotIn((40, 28), field[4])
        self.assertTrue(approach_goals(grid(cells), POSE, TARGET))
        self.assertGreater(field[5][(66, 28)], 50)

    @staticmethod
    def field(cells, pose=(.8, 1.45, 0.)):
        node = harness.make_frontier()
        node.map = cells
        node.map_info = SimpleNamespace(resolution=.05)
        node.footprint_half_width, node.safe_extra_margin = .125, .02
        node.seed_search_radius_m = .25
        node.door_enter_min = .40
        node.world_to_grid = lambda x,y: (int(x/.05), int(y/.05))
        return node._reachable_field(pose)

    def test_exact_boundaries_and_single_sided_or_unknown_endpoints(self):
        from entry_policy import planned_opening_mask
        for count in (7, 8, 9, 10, 11):
            cells = rooms(count)
            for mat, pos in ((cells,(26,40)), (cells.T,(40,26))):
                with self.subTest(count=count, pos=pos):
                    self.assertEqual(bool(planned_opening_mask(mat,.05)[pos]), count >= 8)
        for endpoint in (-1, 0, 38):
            cells = rooms(7)
            cells[24,40] = endpoint
            self.assertTrue(planned_opening_mask(cells,.05)[28,40])

    def test_planned_opening_mask_numpy113_compat_and_strip_boundaries(self):
        from entry_policy import planned_opening_mask, forward_policy
        # Simulate Ubuntu 18.04 / NumPy 1.13.3 where np.take_along_axis does not exist.
        with mock.patch.object(np, 'take_along_axis', side_effect=AttributeError("no take_along_axis"), create=True):
            for count, expected_allowed in ((7, False), (8, True), (9, True), (10, True)):
                cells = rooms(count)
                self.assertEqual(bool(planned_opening_mask(cells, .05)[26, 40]), expected_allowed)
                self.assertEqual(bool(planned_opening_mask(cells.T, .05)[40, 26]), expected_allowed)
            # Multi-strip grid (rows > 65536 // width) exercises strip slicing and row_idx.
            wide = np.zeros((160, 500), dtype=np.int8)
            wide[:, [0, -1]] = 100
            wide[150, 200] = 100
            wide[150, 208] = 100  # 7 free cells = 0.35 m (< 0.40 m) -> blocked
            wide[152, 200] = 100
            wide[152, 209] = 100  # 8 free cells = 0.40 m (>= 0.40 m) -> allowed
            mask = planned_opening_mask(wide, .05)
            self.assertFalse(bool(mask[150, 204]))
            self.assertTrue(bool(mask[152, 204]))
        # Preserve forward_policy 40 cm / 50 cm boundaries (35 blocked, 40/45/50 cautious, 55 normal).
        for count, expected_mode in ((7, 'blocked'), (8, 'cautious'), (9, 'cautious'), (10, 'cautious'), (11, 'normal')):
            cells = rooms(count)
            mode, _ = forward_policy(grid(cells), (2.025, 1.425, 0.))
            self.assertEqual(mode, expected_mode)

    def test_cruise_and_approach_avoid_numpy115_stable_sort_alias(self):
        real_argsort = np.argsort
        def no_stable_argsort(a, *args, **kwargs):
            if kwargs.get('kind') == 'stable':
                raise ValueError("stable is an unrecognized kind of sort")
            return real_argsort(a, *args, **kwargs)
        cells = rooms(10)
        with mock.patch.object(np, 'argsort', side_effect=no_stable_argsort):
            point, reason = CruisePlanner().next_point(grid(cells), POSE)
            self.assertIsNotNone(point, reason)
            goals = approach_goals(grid(cells), POSE, TARGET)
            self.assertTrue(goals)

    def test_observation_through_door_does_not_require_body_to_cross(self):
        goals = approach_goals(grid(rooms(7)), POSE, (2.2, 1.45))
        self.assertTrue(goals)
        self.assertTrue(all(x < 2.0 for x, y, yaw in goals))


class NodeImports(unittest.TestCase):
    def test_control_nodes_resolve_real_helpers_with_a_devel_relay_first(self):
        source = Path(__file__).resolve().parents[1] / 'src'
        with tempfile.TemporaryDirectory() as tmp:
            for helper in ('entry_policy', 'motion_watchdog'):
                Path(tmp, helper + '.py').write_text('# simulated relay namespace\n', encoding='utf8')
            for node in ('cmd_vel_safety_gate', 'laser_safety_stop', 'frontier_explorer_v10'):
                with self.subTest(node=node), mock.patch.dict(sys.modules, harness.packages), mock.patch.object(
                        sys, 'path', [tmp] + list(sys.path)):
                    for helper in ('entry_policy', 'motion_watchdog'):
                        sys.modules.pop(helper, None)
                    runpy.run_path(str(source / (node + '.py')), run_name='relay_probe')
                    self.assertEqual(Path(sys.modules['motion_watchdog'].__file__).parent, source)


class MapReplay(unittest.TestCase):
    def test_relocated_pgm_is_y_flipped_and_hashes_and_rows_are_auditable(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        self.addCleanup(sys.path.pop, 0)
        from replay_observation_plan import load_grid, replay
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pgm, config, log = (folder/name for name in ('m.pgm', 'm.yaml', 'bridge.log'))
            pgm.write_bytes(b'P5\n# map_saver\n3 2\n255\n' + bytes([0, 205, 254, 254, 254, 0]))
            config.write_text('image: /home/robot/m.pgm\nresolution: 0.05\norigin: [0, 0, 0]\n'
                              'negate: 0\nfree_thresh: 0.196\noccupied_thresh: 0.65\n', encoding='utf8')
            self.assertEqual(load_grid(config)[0][-1].tolist(), [0, 0, 100, 100, -1, 0])
            query = {'pose': POSE, 'target': TARGET}
            log.write_text('[观察点10821] {}\n[观察点10821] '+ json.dumps(query)+'\n', encoding='utf8')
            rows = replay(config, log)['observations']
            self.assertEqual([r['reason'] for r in rows], ['no_logged_pose_or_target', 'pose_outside_map'])
            self.assertEqual(rows[1]['log_line'], 2)
            pgm.write_bytes(pgm.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, 'length'):
                load_grid(config)


if __name__ == '__main__':
    unittest.main()
