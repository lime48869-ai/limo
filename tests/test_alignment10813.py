import math
import unittest
from types import SimpleNamespace as NS
from unittest import mock
import numpy as np
from scan_alignment import ScanAlignment
import test_workflow10811 as wf


def room_scan():
    cells = np.zeros((80, 120), dtype=int)
    cells[[0, -1], :] = 100
    cells[:, [0, -1]] = 100
    grid = (120, 80, .05, 0., 0., cells.ravel().tolist())
    pose = {'x': 1.2, 'y': 1.3, 'yaw': .2}
    angles = np.linspace(-math.pi/2, math.pi/2, 181)
    ranges = []
    for a in angles:
        c, s = math.cos(a+pose['yaw']), math.sin(a+pose['yaw'])
        ts = [(x-pose['x'])/c for x in (.025, 5.975) if abs(c) > 1e-9]
        ts += [(y-pose['y'])/s for y in (.025, 3.975) if abs(s) > 1e-9]
        ranges.append(min(t for t in ts if t > 0))
    scan = NS(angle_min=angles[0], angle_increment=math.pi/180,
              range_min=.05, range_max=8., ranges=ranges,
              header=NS(frame_id='base_link'))
    return grid, scan, pose


class AlignmentTests(unittest.TestCase):
    def test_correct_pose_and_quarter_dynamic_returns_pass(self):
        grid, scan, pose = room_scan()
        check = ScanAlignment()
        self.assertTrue(check.check(grid, scan, pose, (0., 0., 0.))[0])
        for i in range(0, len(scan.ranges), 4):
            scan.ranges[i] *= .45
        self.assertTrue(check.check(grid, scan, pose, (0., 0., 0.))[0])

    def test_wrong_translation_and_wrong_heading_fail(self):
        grid, scan, pose = room_scan()
        for wrong in (dict(pose, x=2.4, y=2.2), dict(pose, yaw=pose['yaw']+1.)):
            self.assertFalse(ScanAlignment().check(grid, scan, wrong, (0., 0., 0.))[0])

    def test_unknown_and_sparse_evidence_fail(self):
        grid, scan, pose = room_scan()
        unknown = grid[:5] + ([-1]*9600,)
        self.assertFalse(ScanAlignment().check(unknown, scan, pose, (0., 0., 0.))[0])
        scan.ranges = [float('inf')]*181
        scan.ranges[80:85] = [1.]*5
        self.assertFalse(ScanAlignment().check(grid, scan, pose, (0., 0., 0.))[0])

    def test_laser_offset_is_applied(self):
        grid, scan, laser_world = room_scan()
        # same physical scan with base 0.8 m behind the laser
        pose = dict(laser_world, x=laser_world['x']-.8*math.cos(laser_world['yaw']),
                    y=laser_world['y']-.8*math.sin(laser_world['yaw']))
        self.assertTrue(ScanAlignment().check(grid, scan, pose, (.8, 0., 0.))[0])
        self.assertFalse(ScanAlignment().check(grid, scan, dict(pose, yaw=1.), (0., 0., 0.))[0])


class RelocationTests(unittest.TestCase):
    setUp = wf.WorkflowTests.setUp
    msg = wf.WorkflowTests.msg
    prepare_reloc = wf.WorkflowTests.prepare_reloc
    def test_unconverged_particles_accumulate_across_turns(self):
        n = self.prepare_reloc()
        n.reloc_max_attempts = 2
        n._request_global_localization = mock.Mock(return_value=True)
        spins = []
        def spin(**kw):
            self.now += .1
            n._amcl_pose_cb(self.msg(x=2.5, y=1.5, yaw=math.pi))
            spins.append(1)
            if len(spins) == 1:n.pose_cov = {'xx': .4, 'yy': .4, 'aa': .4}
        n._spin_once = spin
        self.assertTrue(n._relocalize_spin()[0])
        self.assertEqual(len(spins), 2)
        self.assertEqual(n._request_global_localization.call_count, 1)

    def test_mismatch_reinitializes_global_particles_then_succeeds_away_from_origin(self):
        n = self.prepare_reloc()
        n.reloc_max_attempts = 2
        n._request_global_localization = mock.Mock(return_value=True)
        n._confirm_scan_alignment = mock.Mock(side_effect=[
            (False, 'endpoint match 51% (91/180, distance <= 0.30m, required 60%)'),
            (True, 'aligned')])
        def spin(**kw):
            self.assertIsNone(n._pose_received)
            self.assertEqual(n.pose_cov['xx'], 9.)
            self.now += .1
            n._amcl_pose_cb(self.msg(x=2.5, y=1.5, yaw=math.pi))
        n._spin_once = spin
        self.assertTrue(n._relocalize_spin()[0])
        self.assertEqual(n._request_global_localization.call_count, 2)
        self.assertEqual(n._confirm_scan_alignment.call_count, 2)

    def test_lack_of_fresh_scan_does_not_reset_converged_particles(self):
        n = self.prepare_reloc()
        n.reloc_max_attempts = 2
        n._request_global_localization = mock.Mock(return_value=True)
        n._confirm_scan_alignment = mock.Mock(side_effect=[
            (False, '等待停稳后的不同扫描帧'), (True, 'aligned')])
        def spin(**kw):
            self.now += .1
            n._amcl_pose_cb(self.msg(x=2.5, y=1.5, yaw=math.pi))
        n._spin_once = spin
        self.assertTrue(n._relocalize_spin()[0])
        n._request_global_localization.assert_called_once()

    def test_all_alignment_attempts_fail_without_success(self):
        n = self.prepare_reloc()
        n.reloc_max_attempts = 2
        n._confirm_scan_alignment = mock.Mock(return_value=(False, 'mismatch'))
        def spin(**kw):
            self.now += .1
            n._amcl_pose_cb(self.msg())
        n._spin_once = spin
        self.assertFalse(n._relocalize_spin()[0])
        self.assertEqual(n.reloc_quality, 'poor')
        self.assertEqual(n._confirm_scan_alignment.call_count, 2)

    def test_repeated_same_scan_cannot_certify_three_frames(self):
        n = self.n
        n._scan_meta = {'id': (100., 1)}
        n._scan_map_gate = mock.Mock(return_value=(True, 'aligned'))
        n._wait_cancel = lambda dt: None
        self.assertFalse(n._confirm_scan_alignment()[0])
        n._scan_map_gate.assert_called_once()

    def test_three_fresh_frames_and_middle_mismatch(self):
        n = self.n
        n._scan_meta = {'id': (100., 1)}
        n._scan_map_gate = mock.Mock(side_effect=[(True, 'ok'), (False, 'bad')]+[(True, 'ok')]*3)
        def advance(dt):
            self.now += dt
            n._scan_meta = {'id': (self.now, 1)}
        n._wait_cancel = advance
        self.assertTrue(n._confirm_scan_alignment()[0])
        self.assertEqual(n._scan_map_gate.call_count, 5)

    def test_real_gate_and_static_laser_chain(self):
        n = self.n
        grid, scan, pose = room_scan()
        n._latest_grid = grid
        n._latest_scan = scan
        n._amcl_pose_cb(self.msg(**pose))
        n._scan_meta = {'stamp': self.now, 'received': self.now, 'age': 0.}
        self.assertTrue(n._scan_map_gate()[0])
        scan.header.frame_id = 'laser'
        self.assertFalse(n._scan_map_gate()[0])
        n._tf_cache['laser'] = {'parent': 'base_link', 'static': True,
                               't': (0., 0., 0.), 'q': (0., 0., 0., 1.)}
        self.assertTrue(n._scan_map_gate()[0])
        self.now += 2.
        self.assertFalse(n._scan_map_gate()[0])

    def test_laser_and_base_siblings_use_inverse_transform(self):
        n = self.n
        n._tf_cache = {
            'base_link': {'parent': 'base_footprint', 'static': True,
                          't': (.1, 0., 0.), 'q': (0., 0., 0., 1.)},
            'laser': {'parent': 'base_footprint', 'static': True,
                      't': (.3, 0., 0.), 'q': (0., 0., 0., 1.)}}
        scan = NS(header=NS(frame_id='/laser'))
        self.assertAlmostEqual(n._laser_pose_in_base(scan)[0], .2)
        n._tf_cache['laser'].update(static=False, received=self.now-2.)
        self.assertIsNone(n._laser_pose_in_base(scan))

    def test_warm_stack_mismatch_runs_relocalization(self):
        n = self.n
        n.nav_proc = NS(poll=lambda: None)
        n.nav_ready.set()
        n._amcl_pose_cb(self.msg())
        n._scan_map_gate = lambda: (False, 'changed pose')
        n._relocalize_spin = mock.Mock(return_value=(True, 'aligned'))
        self.assertTrue(n._start_nav_locked())
        n._relocalize_spin.assert_called_once()


if __name__ == '__main__':
    unittest.main()
