"""Regression cases for the bridge velocity gate and shifted rolling costmaps."""
import unittest
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np
import test_cmd_vel_safety_gate as gt
from motion_watchdog import ForwardContactGuard


def grid_message(cells, y0=0., x0=0., stamp=100., frame='map', resolution=.025):
    return NS(header=NS(frame_id=frame, stamp=NS(to_sec=lambda: stamp)),
              info=NS(width=cells.shape[1], height=cells.shape[0], resolution=resolution,
                      origin=NS(position=NS(x=x0, y=y0),
                                orientation=NS(x=0., y=0., z=0., w=1.))),
              data=cells.ravel().tolist())


class SafetyReview(unittest.TestCase):
    def setUp(self):
        gt.Clock.now = 100.
        self.g = gt.make_gate()
        self.g.swept_retreat.update(1., 1., 0., 100.)

    def test_capture_age_does_not_restart_at_delivery(self):
        gt.health(self.g, age=.28)
        self.assertGreater(gt.send(self.g, 'nav', .06).linear.x, 0.)
        gt.Clock.now += .05
        self.assertEqual(gt.send(self.g, 'nav', .06).linear.x, 0.)
        gt.health(self.g, age=.01)
        self.assertGreater(gt.send(self.g, 'nav', .06).linear.x, 0.)

    def test_health_silence_preserves_entry_without_granting_forward(self):
        gate = self.g
        gate.passage.observe('cautious', gate.swept_retreat.last, gt.Clock.now)
        gt.health(gate, healthy=False)
        self.assertEqual(gt.send(gate, 'explore', .12).linear.x, 0.)
        self.assertIsNotNone(gate.passage.entry)
        gt.health(gate)
        self.assertEqual(gt.send(gate, 'nav', .12).linear.x, .04)
        gt.permit(gate, 'stop', 2)
        self.assertIsNone(gate.passage.entry)

    def test_time_alone_does_not_clear_cautious_memory(self):
        gate = self.g
        for tick in range(250):
            now = 100. + tick * .5
            gate.passage.observe('cautious' if tick == 0 else 'unknown',
                                 (1., 1., 0., now), now)
        self.assertEqual(gate.passage.entry, (1., 1., 0.))
        self.assertFalse(gate.swept_retreat.permits(now))

    def test_odom_jump_does_not_clear_contact_but_continuous_retreat_does(self):
        for offset, angle in ((-1., 0.), (0., 1.)):
            with self.subTest(offset=offset, angle=angle):
                guard = ForwardContactGuard()
                for tick in range(25):
                    t = .05*tick
                    guard.check(.1, (0., 0., 0., t), None, t)
                self.assertEqual(guard.reason, 'forward_response_low')
                guard.check(.1, (offset, 0., angle, 1.25), None, 1.25)
                self.assertIsNotNone(guard.block_pose)
                for tick in range(1, 18):
                    t = 1.25 + tick * .05
                    guard.check(0., (offset, 0., angle+.05*tick, t), None, t)
                self.assertIsNone(guard.block_pose)

    def test_delayed_health_delivery_cannot_refresh_old_scan(self):
        gt.health(self.g, age=.01, scan_stamp=99.6)
        self.assertEqual(gt.send(self.g, 'nav', .05).linear.x, 0.)

    def apply_grid(self, width, other_wall=True, value=100, stamp=100., frame='map'):
        self.g.require_entry_policy = True
        monitor = self.g.entry_monitor
        static = np.zeros((80, 80), dtype=int)
        if other_wall:
            static[:30, :] = 100  # static wall ends at y=.75m
        # Rolling window starts .25 m to the left and .50 m above map origin.
        rolling = np.zeros((50, 80), dtype=int)
        rolling[round((.75+width-.5)/.025):, :] = value
        monitor.pose = lambda *args: (1., .75+width/2, 0.)
        with mock.patch('entry_policy.time.monotonic', return_value=100.):
            monitor.map_cb(grid_message(static))
            monitor.local_cb(grid_message(rolling, y0=.5, x0=-.25, stamp=stamp, frame=frame))
        return monitor

    def test_moved_furniture_and_static_wall_close_35cm_gate(self):
        self.apply_grid(.35)
        for source in ('nav', 'explore', 'recovery'):
            with self.subTest(source=source):
                out, flags = self.g._make_out(source, gt.tw(.1))
                self.assertEqual(out.linear.x, 0.)
                self.assertIn('entry', flags)

    def test_live_width_thresholds_and_entry_memory(self):
        for width in (.40, .45, .50):
            with self.subTest(width=width):
                self.g.passage.clear()
                monitor = self.apply_grid(width)
                self.assertEqual(monitor.evaluate(100., 100.)[0], 'cautious')
                out, _ = self.g._make_out('explore', gt.tw(.15, .3))
                self.assertEqual((out.linear.x, out.angular.z), (.04, .12))
                self.assertIsNotNone(self.g.passage.entry)

    def test_single_wall_soft_inflation_and_bad_frames_are_not_doorways(self):
        for args in ({'other_wall':False}, {'value':99}, {'stamp':95.}, {'frame':'odom'}):
            with self.subTest(args=args):
                self.assertEqual(self.apply_grid(.35, **args).evaluate(100., 100.)[0], 'normal')

    def test_unknown_saved_grid_live_walls_different_resolution(self):
        monitor = self.apply_grid(.35)
        saved = -np.ones((80, 80), dtype=int)
        local = np.zeros((100, 160), dtype=int)
        local[:20, :] = 100
        local[48:, :] = 100  # 28 cells * 0.0125 m = 0.35 m
        with mock.patch('entry_policy.time.monotonic', return_value=100.):
            monitor.map_cb(grid_message(saved))
            monitor.local_cb(grid_message(local, y0=.5, x0=-.25, resolution=.0125))
            self.assertEqual(monitor.evaluate(100., 100.)[0], 'blocked')
            local[48:, :] = 0
            monitor.local_cb(grid_message(local, y0=.5, x0=-.25, resolution=.0125))
            self.assertEqual(monitor.evaluate(100., 100.), ('normal', float('inf')))

    def test_new_local_map_invalidates_cached_width_immediately(self):
        monitor = self.apply_grid(.35, value=99)
        self.assertEqual(monitor.evaluate(100., 100.)[0], 'normal')
        rolling = np.zeros((50, 80), dtype=int)
        rolling[24:, :] = 100
        with mock.patch('entry_policy.time.monotonic', return_value=100.01):
            monitor.local_cb(grid_message(rolling, y0=.5, x0=-.25, stamp=100.01))
        self.assertEqual(monitor.evaluate(100.01, 100.01)[0], 'blocked')


if __name__ == '__main__':
    unittest.main()
