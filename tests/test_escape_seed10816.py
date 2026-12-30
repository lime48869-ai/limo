import math
import time
import unittest
from types import SimpleNamespace as NS
from unittest import mock
import numpy as np
from local_pose_seed import propose
from local_escape import body_clear, trajectory_clear, turn_choice, integrate
from task_progress import recover, RetreatAdvice
from entry_policy import EntryMonitor
from test_alignment10813 import room_scan
import test_workflow10811 as wf
import test_cmd_vel_safety_gate as gt
from test_runtime10814 import odom
from swept_retreat import SweptRetreat
import test_safety_reliability_v107 as ft


class SeedGeometry(unittest.TestCase):
    def test_find_offset_and_heading_without_exact_origin(self):
        grid, scan, actual = room_scan()
        origin = dict(actual, x=actual['x']+.35, y=actual['y']-.25, yaw=actual['yaw']+.3)
        p, detail = propose(grid, scan, (0., 0., 0.), origin)
        self.assertIsNotNone(p, detail)
        self.assertLess(math.hypot(p['x']-actual['x'], p['y']-actual['y']), .10)
        self.assertLess(abs(p['yaw']-actual['yaw']), .06)

    def test_laser_extrinsic_and_cancel(self):
        grid, scan, actual = room_scan()
        base = dict(actual, x=actual['x']-.17*math.cos(actual['yaw']),
                    y=actual['y']-.17*math.sin(actual['yaw']))
        p, detail = propose(grid, scan, (.17, 0., 0.), dict(base, x=base['x']+.2))
        self.assertIsNotNone(p, detail)
        self.assertLess(math.hypot(p['x']-base['x'], p['y']-base['y']), .10)
        self.assertIsNone(propose(grid, scan, (0., 0., 0.), base, lambda: True)[0])

    def test_unrelated_sparse_and_ambiguous_scans_rejected(self):
        grid, scan, actual = room_scan()
        scan.ranges = [float('inf')]*181
        self.assertIsNone(propose(grid, scan, (0., 0., 0.), actual)[0])
        # A single visible straight wall cannot determine along-wall position.
        scan.ranges = [1./math.cos(-math.pi/3+i*math.pi/270) for i in range(181)]
        scan.angle_min = -math.pi/3; scan.angle_increment = math.pi/270
        cells = np.zeros((100, 100), dtype=int); cells[:, 60] = 100
        g = (100, 100, .05, 0., 0., cells.ravel())
        p, detail = propose(g, scan, (0., 0., 0.), {'x': 2., 'y': 2.5, 'yaw': 0.})
        self.assertIsNone(p, detail)


class SeedRuntime(unittest.TestCase):
    setUp = wf.WorkflowTests.setUp
    msg = wf.WorkflowTests.msg
    prepare_reloc = wf.WorkflowTests.prepare_reloc

    def configure(self, feed=True):
        n = self.n
        grid, scan, pose = room_scan()
        n._latest_grid = grid
        n.nav_origin = dict(pose, x=pose['x']+.3, y=pose['y']-.2)
        n._laser_pose_in_base = lambda s: (0., 0., 0.)
        n._request_nomotion_update = lambda **kw: None
        n._cancelled = lambda: False
        n.initialpose_pub = gt.Collector()
        def step(dt):
            self.now += dt
            if feed:
                scan.header.stamp = NS(to_sec=lambda t=self.now: t)
                n._scan_cb(scan)
                n._amcl_pose_cb(self.msg(**pose))
        n._wait_cancel = step
        step(.01)
        # Use a proper covariance message; this harness's generic stub is empty.
        factory = lambda: NS(header=NS(), pose=NS(pose=NS(position=NS(), orientation=NS()), covariance=[0.]*36))
        patch = mock.patch.object(wf.ct.tcp, 'PoseWithCovarianceStamped', side_effect=factory)
        patch.start(); self.addCleanup(patch.stop)
        return n

    def test_actual_seed_publishes_and_requires_new_amcl_and_scan_callbacks(self):
        n = self.configure()
        self.assertTrue(n._try_local_pose_seed())
        self.assertEqual(len(n.initialpose_pub.msgs), 1)
        self.assertEqual(n.reloc_quality, 'good')

    def test_seed_without_post_publish_pose_cannot_pass(self):
        n = self.configure()
        n._wait_cancel = lambda dt: setattr(self, 'now', self.now+dt)
        self.assertFalse(n._try_local_pose_seed())
        self.assertEqual(len(n.initialpose_pub.msgs), 1)

    def test_successful_local_seed_skips_global_spin_failure_falls_back(self):
        n = self.prepare_reloc(); n.local_seed_enabled = True; n.origin_prior_trusted = True
        n._try_local_pose_seed = mock.Mock(return_value=True)
        n._spin_once = mock.Mock(return_value=None)
        n._request_global_localization = mock.Mock(return_value=True)
        self.assertTrue(n._relocalize_spin()[0])
        n._request_global_localization.assert_not_called(); n._spin_once.assert_not_called()
        n._try_local_pose_seed.return_value = False
        self.assertFalse(n._relocalize_spin()[0])
        n._request_global_localization.assert_called_once(); n._spin_once.assert_called_once()


def free_grid():
    cells = np.zeros((80, 80), dtype=int)
    cells[[0, -1], :] = 100; cells[:, [0, -1]] = 100
    return (80, 80, .025, 0., 0., cells.ravel())


class EscapeGeometry(unittest.TestCase):
    def test_initial_spin_then_new_heading_travel_earns_retreat(self):
        for final_yaw in (math.pi/2, math.pi, -math.pi/2):
            trail = SweptRetreat()
            for i in range(101):
                trail.update(0., 0., final_yaw*i/100, i*.05)
            self.assertIsNone(trail.updated)
            self.assertFalse(trail.permits(5.))
            for i in range(1, 101):
                trail.update(i*.002*math.cos(final_yaw), i*.002*math.sin(final_yaw), final_yaw, 5.+i*.05)
            self.assertIsNotNone(trail.updated)
            self.assertTrue(trail.permits(10.))

    def test_turning_alone_does_not_renew_old_travel_evidence(self):
        trail = SweptRetreat()
        for i in range(101):trail.update(i*.002, 0., 0., i*.05)
        stamp = trail.updated
        for i in range(1, 801):trail.update(.2, 0., i*.01, 5.+i*.05)
        self.assertEqual(trail.updated, stamp)
        self.assertFalse(trail.permits(45.))

    def test_whole_body_unknown_and_side_corner_are_checked(self):
        grid = free_grid(); p = (1., 1., 0.)
        self.assertTrue(trajectory_clear(grid, p, -.04, -.12))
        for value in (-1, 100):
            g = grid[:5]+(grid[5].copy(),)
            g[5][35*80+33] = value  # rear-left body corner, not centre line
            self.assertFalse(trajectory_clear(g, p, -.04, 0., 3.))
        self.assertFalse(trajectory_clear(grid, p, .04, 0.))

    def test_wall_pose_selects_right_instead_of_always_left(self):
        grid = free_grid()
        # Upper wall; positive yaw sweeps the front-left corner into it.
        grid[5].reshape(80, 80)[48:, :] = 100
        p = (1., 1., .3)
        self.assertTrue(body_clear(grid, p))
        self.assertEqual(turn_choice(grid, p), -.2)

    def test_stalled_left_turn_switches_right_and_verifies_motion(self):
        now = [0.]; p = [0., 0., 0.]; vel = [0., 0.]; commands = []
        def publish(v, w): vel[:] = v, w; commands.append((v, w))
        def wait(dt):
            now[0] += dt
            if vel[1] < 0.: p[2] += vel[1]*dt  # stuck left, right works
        ok = recover(lambda: False, lambda: {'healthy': True, 'spin_clear': True},
                     lambda: tuple(p), publish, wait, clock=lambda: now[0])
        self.assertTrue(ok); self.assertLess(p[2], -.75)
        self.assertTrue(any(w > 0 for v, w in commands)); self.assertEqual(commands[-1], (0., 0.))

    def test_map_advice_expiry_and_turn_bounds(self):
        advice = RetreatAdvice()
        advice.receive('{"allowed":false,"wz":0,"turn_wz":-0.2}', 10.)
        self.assertEqual(advice.merge({}, 10.1)['turn_wz'], -.2)
        self.assertNotIn('turn_wz', advice.merge({}, 10.4))
        advice.receive('{"allowed":false,"wz":0,"turn_wz":99}', 11.)
        self.assertNotIn('turn_wz', advice.merge({}, 11.1))


class EscapeGate(unittest.TestCase):
    def setUp(self):
        gt.Clock.now = 100.; self.g = gt.make_gate(); self.g.auto_back = .04
        self.g.require_entry_policy = True
        self.grid = free_grid(); self.p = [1., 1., 0.]
        m = self.g.entry_monitor
        m.escape_grid = self.grid; m.map_received = gt.Clock.now
        m.pose = lambda *args: tuple(self.p)
        self.g._trail_cb(odom(*self.p, gt.Clock.now))

    def test_fresh_map_retreat_without_trail_and_stale_map_denial(self):
        self.assertFalse(self.g.swept_retreat.permits(gt.Clock.now))
        self.assertEqual(gt.send(self.g, 'recovery', -.04).linear.x, -.04)
        gt.Clock.now += 3.1
        self.g._trail_cb(odom(*self.p, gt.Clock.now)); gt.health(self.g)
        self.assertEqual(gt.send(self.g, 'recovery', -.04).linear.x, 0.)

    def test_rear_obstacle_stop_and_unknown_override_map_permission(self):
        gt.health(self.g, rear_min=.1)
        self.assertEqual(gt.send(self.g, 'recovery', -.04).linear.x, 0.)
        gt.health(self.g)
        self.grid[5][:] = -1
        self.assertEqual(gt.send(self.g, 'recovery', -.04).linear.x, 0.)
        self.grid[5][:] = 0
        gt.permit(self.g, 'stop', 2)
        self.assertEqual(gt.send(self.g, 'recovery', -.04).linear.x, 0.)

    def test_map_retreat_is_recovery_only_and_distance_bounded(self):
        self.assertEqual(self.g._make_out('nav', gt.tw(-.04))[0].linear.x, 0.)
        self.assertTrue(self.g._map_escape_permits('recovery', -.04, 0., commit=True))
        for _ in range(55):
            gt.Clock.now += .05; self.p[0] -= .002
            self.g._trail_cb(odom(*self.p, gt.Clock.now)); gt.health(self.g)
            self.g.entry_monitor.map_received = gt.Clock.now
            allowed = self.g._map_escape_permits('recovery', -.04, 0., commit=True)
        self.assertFalse(allowed)

    def test_complete_recovery_through_real_gate_without_old_trail(self):
        start = self.p[:]; vel = [0., 0.]; advice = RetreatAdvice(); received = [0]
        def wait(dt):
            gt.Clock.now += dt
            self.p[:] = integrate(self.p, *vel, dt)
            self.g._trail_cb(odom(*self.p, gt.Clock.now))
            self.g.entry_monitor.map_received = gt.Clock.now
            gt.health(self.g, front_clear=False, spin_clear=start[0]-self.p[0] > .03)
            self.g._tick(None)
            if len(self.g.retreat_pub.msgs) > received[0]:
                received[0] = len(self.g.retreat_pub.msgs)
                advice.receive(self.g.retreat_pub.msgs[-1].data, gt.Clock.now)
        def publish(v, w):
            out = gt.send(self.g, 'recovery', v, w)
            vel[:] = out.linear.x, out.angular.z
        wait(.05)
        ok = recover(lambda: False, lambda: advice.merge(self.g.health, gt.Clock.now),
                     lambda: tuple(self.p), publish, wait, clock=lambda: gt.Clock.now)
        self.assertTrue(ok)
        self.assertGreater(start[0]-self.p[0], .06)
        self.assertGreater(abs(self.p[2]-start[2]), .75)
        self.assertEqual(vel, [0., 0.])

    def test_actual_gate_block_feedback_not_merely_laser_health(self):
        advice = RetreatAdvice()
        self.g.entry_monitor.evaluate = lambda *args: ('blocked', .35)
        # Laser says forward is clear, but the entrance policy prevents motion.
        for _ in range(26):
            gt.Clock.now += .05; gt.health(self.g, front_clear=True)
            self.assertEqual(gt.send(self.g, 'explore', .1).linear.x, 0.)
            advice.receive(self.g.retreat_pub.msgs[-1].data, gt.Clock.now)
        self.assertTrue(advice.blocked('explore', gt.Clock.now))
        self.assertFalse(advice.blocked('nav', gt.Clock.now))
        self.assertFalse(advice.blocked('explore', gt.Clock.now+.31))
        self.g.entry_monitor.evaluate = lambda *args: ('normal', 1.)
        gt.Clock.now += .15
        self.g.swept_retreat.update(0., 0., 0., gt.Clock.now)
        gt.health(self.g); gt.send(self.g, 'explore', .1)
        advice.receive(self.g.retreat_pub.msgs[-1].data, gt.Clock.now)
        self.assertFalse(advice.blocked('explore', gt.Clock.now))

    def test_forward_output_without_map_displacement_triggers_stall(self):
        ft.Clock.now = 100.
        n = ft.make_frontier()
        n._drive_integral = (100., 0., 0.)
        self.assertFalse(n._pushing_without_motion((1., 1., 0.)))
        for i in range(1, 62):
            ft.Clock.now = 100.+i*.05
            n._actual_velocity_cb(gt.tw(.04))
        self.assertTrue(n._pushing_without_motion((1., 1., .2)))
        self.assertTrue(n._pushing_without_motion((1.05, 1., .2)))
        self.assertFalse(n._pushing_without_motion((1.10, 1., .2)))

    def test_frontier_consumes_gate_feedback_and_recovers_before_goal_timeout(self):
        ft.Clock.now = 100.; n = ft.make_frontier()
        n.active_goal = True; n.goal_world = (1., 0., 0.); n.goal_kind = 'frontier'
        n._retreat_advice.receive('{"allowed":false,"wz":0,"blocked_source":"explore","blocked_for":1.1}', 100.)
        with mock.patch.object(n, '_recover_obstacle', return_value=True) as recovery:
            n._poll_goal()
            recovery.assert_called_once()
        self.assertFalse(n.active_goal)

    def test_observed_rear_obstacle_also_vetoes_historical_credit(self):
        for i in range(6): self.g.retreat_trail.update(i*.02, 0., 0., 99.75+i*.05)
        self.assertTrue(self.g.retreat_trail.permits(gt.Clock.now))
        gt.health(self.g, rear_min=.1)
        self.assertEqual(gt.send(self.g, 'recovery', -.04).linear.x, 0.)

    def test_mapping_recovery_progress_uses_raw_odom_not_slam_jump(self):
        ft.Clock.now = 100.; n = ft.make_frontier()
        n.get_pose = lambda: (99., 99., 2.)
        n._odom_cb(odom(1., 2., .3, 100.))
        seen = []
        def capture(cancelled, health, pose, *args, **kwargs):
            seen.append(pose()); return False
        with mock.patch('task_progress.recover', side_effect=capture):
            ft.FE._recover_obstacle(n)
        self.assertAlmostEqual(seen[0][0], 1.)
        self.assertAlmostEqual(seen[0][2], .3)


if __name__ == '__main__': unittest.main()
