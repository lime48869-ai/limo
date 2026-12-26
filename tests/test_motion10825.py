import math
import unittest
from unittest import mock

import numpy as np

from entry_policy import forward_policy
from motion_watchdog import CommandProgress
from test_runtime10814 import odom
import test_cmd_vel_safety_gate as gt


class MotionReview(unittest.TestCase):
    def setUp(self):
        gt.Clock.now = 100.

    def take_odom(self, gate, x, y=0., yaw=0.):
        gt.Clock.now += .10
        gate._trail_cb(odom(x, y, yaw, gt.Clock.now))
        gt.health(gate)

    def narrow_gate(self):
        gate = gt.make_gate()
        gate.auto_back = .04
        gate.require_entry_policy = True
        gate.entry_monitor.evaluate = lambda *args: ('cautious', .45)
        for i in range(-10, 1):
            self.take_odom(gate, i*.01)
        gt.send(gate, 'explore', .04)
        for i in range(1, 13):
            self.take_odom(gate, i*.01)
            gt.send(gate, 'explore', .04)
        return gate

    def test_reversing_past_entry_clears_when_lookahead_still_sees_door(self):
        gate = self.narrow_gate()
        self.assertIsNotNone(gate.passage.entry)
        for i in range(59, -16, -1):
            self.assertLess(gt.send(gate, 'recovery', -.04).linear.x, 0.)
            self.take_odom(gate, i*.002)
        self.assertIsNone(gate.passage.entry)

    def test_denied_reverse_never_becomes_narrow_spin(self):
        gate = self.narrow_gate()
        gt.health(gate, rear_clear=False, rear_min=.12, spin_clear=True)
        for source in ('nav', 'explore', 'recovery'):
            out, flags = gate._make_out(source, gt.tw(-.04, .1))
            self.assertEqual((out.linear.x, out.angular.z), (0., 0.))
            self.assertIn('narrow_turn', flags)
        self.assertEqual(gate._make_out('recovery', gt.tw(0., .2))[0].angular.z, 0.)

    def test_new_local_obstacle_vetoes_old_trail_and_clear_rear_flag(self):
        gate = self.narrow_gate()
        grid = np.zeros((100, 100), dtype=np.int16)
        # Current centre at .12, with a .165m padded half-length. This cell
        # begins just behind the current footprint and lies in the reverse arc.
        grid[50, 44] = 100
        snapshot = (100, 100, .01, -.5, -.5, grid.ravel()), (.12, 0., 0.)
        with mock.patch.object(gate.entry_monitor, 'local_snapshot', return_value=snapshot):
            gt.health(gate, rear_clear=True)
            for source in ('nav', 'explore', 'recovery'):
                out, flags = gate._make_out(source, gt.tw(-.04))
                self.assertEqual(out.linear.x, 0.)
                self.assertIn('rear_local_obstacle', flags)
            grid[50, 44] = -1
            self.assertLess(gate._make_out('recovery', gt.tw(-.04))[0].linear.x, 0.)

    def test_open_room_has_positive_clearance_but_unknown_does_not(self):
        cells = np.zeros((100, 100), dtype=np.int16)
        grid = (100, 100, .02, -1., -1., cells.ravel())
        self.assertGreater(forward_policy(grid, (0., 0., 0.))[1], .50)
        cells[:40] = cells[60:] = -1
        self.assertTrue(math.isinf(forward_policy(grid, (0., 0., 0.))[1]))

    def test_cautious_fails_closed_without_entry_pose(self):
        gate = gt.make_gate()
        gate.require_entry_policy = True
        gate.entry_monitor.evaluate = lambda *args: ('cautious', .45)
        out = gt.send(gate, 'nav', .04, .1)
        self.assertEqual((out.linear.x, out.angular.z), (0., 0.))

    def test_duplicate_odom_does_not_refresh_gate(self):
        gate = gt.make_gate()
        old = odom(0., 0., 0., gt.Clock.now)
        gate._trail_cb(old)
        gt.Clock.now += .15
        gate._trail_cb(old)
        self.assertEqual(gate.swept_retreat.last[3], 100.)
        gt.Clock.now += .16
        gate._trail_cb(old)
        self.assertIsNone(gate.swept_retreat.last)

    def test_late_odom_does_not_buy_an_extra_full_freshness_window(self):
        gate = gt.make_gate()
        gate.require_entry_policy = True
        gate.entry_monitor.evaluate = lambda *args: ('cautious', .45)
        gate._trail_cb(odom(0., 0., 0., 99.75))
        self.assertGreater(gt.send(gate, 'nav', .04).linear.x, 0.)
        gt.Clock.now += .06
        self.assertEqual(gt.send(gate, 'nav', .04).linear.x, 0.)

    def test_local_costmap_with_stale_capture_is_not_current(self):
        from entry_policy import EntryMonitor
        monitor = EntryMonitor()
        local = monitor.local = EntryMonitor()
        local.map_received = 100.
        local.map_stamp = 97.
        local.escape_snapshot = mock.Mock(return_value='fresh')
        self.assertIsNone(monitor.local_snapshot(100., 100.))
        local.map_stamp = 99.9
        self.assertEqual(monitor.local_snapshot(100., 100.), 'fresh')

    def test_lateral_and_backwards_drift_do_not_count_as_forward(self):
        for dx, dy in ((-.03, 0.), (0., .03)):
            progress = CommandProgress()
            for i in range(61):
                time = i*.05
                stalled = progress.check('nav', (.04, 0.), (.04, 0.), (dx*time, dy*time, 0., time), time)
            self.assertTrue(stalled)

    def test_low_speed_pulses_cannot_reset_forward_stall(self):
        progress = CommandProgress()
        for i in range(61):
            t = i*.05
            v = .015 if i % 6 else 0.
            progress.check('nav', (v,0.), (v,0.), (0.,0.,0.,t), t)
        self.assertTrue(progress.latched)

    def test_open_area_forward_requires_recent_odom(self):
        gate = gt.make_gate()
        self.assertEqual(gt.send(gate, 'explore', .04).linear.x, 0.)
        self.take_odom(gate, 0.)
        self.assertGreater(gt.send(gate, 'explore', .04).linear.x, 0.)
        gt.Clock.now += .4
        gt.health(gate)
        self.assertEqual(gt.send(gate, 'explore', .04).linear.x, 0.)

    def test_brief_command_expiry_keeps_existing_stall_latch(self):
        progress = CommandProgress()
        for i in range(61):
            time = i*.05
            progress.check('nav', (.04, 0.), (.04, 0.), (0., 0., 0., time), time)
        self.assertFalse(progress.check(None, (0., 0.), (0., 0.), None, 3.1))
        self.assertTrue(progress.check('nav', (.04, 0.), (.04, 0.), (0., 0., 0., 3.2), 3.2))


if __name__ == '__main__':
    unittest.main()
