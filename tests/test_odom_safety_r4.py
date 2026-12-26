#!/usr/bin/env python3
"""Offline ROS callback and final-output regression for odometry-dependent motion."""
import math
import unittest
from unittest import mock

import test_cmd_vel_safety_gate as gt
import test_laser_safety_stop as lt
import test_safety_reliability_v107 as ft


def sample(x=0., stamp=None, parent='odom', child='base_link'):
    msg = lt.odom(x)
    msg.header = lt.types.SimpleNamespace(stamp=gt.Stamp(gt.Clock.now if stamp is None else stamp),
                                          frame_id=parent)
    msg.child_frame_id = child
    return msg


class OdomSafetyTests(unittest.TestCase):
    def setUp(self):
        gt.Clock.now = 100.
        gt.rospy.get_param = lambda name, default=None: default

    def test_no_odom_blocks_all_automatic_motion_but_preserves_manual_control(self):
        for source in ('explore', 'nav', 'recovery', 'emergency'):
            for vx, wz in ((0., .3), (-.04, 0.), (.04, .2)):
                with self.subTest(source=source, vx=vx, wz=wz):
                    g = gt.make_gate()
                    g.auto_back = g.emergency_back = .04
                    gt.health(g, rear_clear=True)
                    out = gt.send(g, source, vx, wz)
                    self.assertEqual((out.linear.x, out.angular.z), (0., 0.))
        g = gt.make_gate()
        self.assertEqual(gt.send(g, 'manual', 0., .2).angular.z, .2)
        gt.permit(g, 'stop', 1)
        self.assertEqual(gt.send(g, 'manual', 0., .2).angular.z, 0.)

    def test_late_sample_expires_during_spin_even_if_scan_and_command_are_fresh(self):
        g = gt.make_gate()
        g._trail_cb(sample(stamp=99.75))
        self.assertEqual(gt.send(g, 'explore', 0., .2).angular.z, .2)
        gt.Clock.now += .06
        gt.health(g)
        self.assertEqual(gt.send(g, 'explore', 0., .2).angular.z, 0.)
        g._trail_cb(sample())
        self.assertEqual(gt.send(g, 'explore', 0., .2).angular.z, .2)

    def test_bad_frame_unstamped_pose_and_invalid_norm_cannot_authorize(self):
        for field, value in (('stamp', 0.), ('parent', 'map'), ('child', 'camera_link'),
                             ('norm', 1.5), ('future', .2), ('stale', -1.)):
            gt.Clock.now = 0. if field == 'stamp' else 100.
            g, l = gt.make_gate(), lt.mod.LaserSafetyStop()
            msg = sample()
            if field == 'parent':
                msg.header.frame_id = value
            elif field == 'child':
                msg.child_frame_id = value
            elif field == 'norm':
                msg.pose.pose.orientation.w = value
            elif field in ('stale', 'future'):
                msg.header.stamp = gt.Stamp(gt.Clock.now + value)
            with self.subTest(field=field):
                g._trail_cb(msg)
                l._odom_cb(msg)
                self.assertIsNone(g.swept_retreat.last)
                self.assertIsNone(l._odom_stamp)

    def test_duplicate_reordered_and_invalid_samples_do_not_renew_lease(self):
        g, l = gt.make_gate(), lt.mod.LaserSafetyStop()
        original = sample(stamp=99.95)
        for msg in (original, sample(stamp=99.90), original):
            g._trail_cb(msg)
            l._odom_cb(msg)
        self.assertAlmostEqual(l._odom_stamp, 99.95)
        self.assertAlmostEqual(g.swept_retreat.last[3], 99.95)
        gt.Clock.now += .04
        malformed = sample()
        malformed.pose.pose.orientation.w = 0.
        for msg in (malformed, original):
            g._trail_cb(msg)
            l._odom_cb(msg)
        self.assertIsNone(g.swept_retreat.last)
        self.assertIsNone(l._odom_stamp)
        msg = sample()
        g._trail_cb(msg)
        l._odom_cb(msg)
        self.assertIsNotNone(g.swept_retreat.last)
        self.assertEqual(l._odom_stamp, gt.Clock.now)

    def test_explicit_back_stops_at_measured_distance_with_front_still_blocked(self):
        cfg = {'~escape_back': True, '~escape_hold_time': .1, '~escape_back_dist': .018}
        gt.rospy.get_param = lambda name, default=None: cfg.get(name, default)
        values = [1.] * 361
        values[180] = .15
        node = lt.ready_laser(values, full=True)
        node._odom_cb(sample())
        gt.Clock.now += .11
        node._scan_cb(lt.scan(values, full=True))
        self.assertEqual(node.fsm.phase, node.fsm.BACK)
        node._cmd_vel_cb(gt.tw(-.1))
        for i in (1, 2):
            gt.Clock.now += .1
            node._odom_cb(sample(-.01*i))
            node._scan_cb(lt.scan(values, full=True))
        self.assertEqual(node.fsm.phase, node.fsm.STOP)
        self.assertEqual(node.em_pub.msgs[-1].linear.x, 0.)

    def test_stale_odom_with_fresh_scan_cannot_enable_optional_back(self):
        cfg = {'~escape_back': True, '~escape_hold_time': .1}
        gt.rospy.get_param = lambda name, default=None: cfg.get(name, default)
        values = [1.] * 361
        values[180] = .15
        node = lt.ready_laser(values, full=True)
        node._odom_cb(sample(stamp=gt.Clock.now-.25))
        gt.Clock.now += .12
        node._scan_cb(lt.scan(values, full=True))
        self.assertNotEqual(node.fsm.phase, node.fsm.BACK)
        self.assertTrue(all(msg.linear.x == 0. for msg in node.em_pub.msgs))

    def test_explorer_recovery_requires_wheel_capture_and_never_credits_slam_pose(self):
        n = ft.make_frontier()
        n.get_pose = lambda: (9., 9., 2.)
        poses = []
        def capture(cancelled, health, pose, *args, **kwargs):
            poses.append(pose())
            return False
        with mock.patch('task_progress.recover', side_effect=capture):
            ft.FE._recover_obstacle(n)
            n._odom_cb(sample(x=1.2))
            ft.FE._recover_obstacle(n)
            n._odom_cb(sample(parent='map'))
            ft.FE._recover_obstacle(n)
        self.assertEqual(poses, [None, (1.2, 0., 0.), None])

    def test_mapping_spin_requires_signed_full_measured_turn(self):
        for factor in (.75, 0., -1.):
            with self.subTest(factor=factor):
                gt.Clock.now = 100.
                n = ft.make_frontier()
                n._odom_cb(sample())
                yaw = [0.]
                def advance(dt):
                    gt.Clock.now += dt
                    yaw[0] += dt*n.cmd_pub.msgs[-1].angular.z*factor
                    msg = sample()
                    msg.pose.pose.orientation.z = math.sin(yaw[0]/2)
                    msg.pose.pose.orientation.w = math.cos(yaw[0]/2)
                    n._odom_cb(msg)
                    n.safety_health_stamp = gt.Clock.now
                    return True
                n._wait_cancelable = advance
                result = n._spin_in_place(.35, 'offline')
                if factor > 0:
                    self.assertTrue(result)
                    self.assertGreaterEqual(yaw[0], 2*math.pi-.001)
                else:
                    self.assertFalse(result)
                    self.assertLess(gt.Clock.now-100., 3.)
                self.assertEqual(n.cmd_pub.msgs[-1].angular.z, 0.)

    def test_recovery_requires_motion_in_requested_direction(self):
        from task_progress import recover
        for axis in ('forward', 'sideways', 'opposite_turn', 'jump'):
            with self.subTest(axis=axis):
                pose, cmd, now = [0., 0., 0.], [0., 0.], [1.]
                def publish(v, w):
                    cmd[:] = [v, w]
                def wait(dt):
                    now[0] += dt
                    if cmd[0] < 0. and axis in ('forward', 'sideways'):
                        index = 1 if axis == 'sideways' else 0
                        pose[index] += -cmd[0]*dt
                    if cmd[0] < 0. and axis == 'jump' and pose[0] == 0.:
                        pose[0] = -1.
                    if axis == 'opposite_turn':
                        pose[2] -= cmd[1]*dt
                ok = recover(lambda: False, lambda: {'healthy': True, 'spin_clear': True},
                             lambda: tuple(pose), publish, wait, clock=lambda: now[0])
                self.assertFalse(ok)
                self.assertEqual(cmd, [0., 0.])

    def test_partial_mapping_spin_can_continue_with_fresh_forward_map_after_budget(self):
        n = ft.make_frontier()
        n.init_scan, n.semantic_warmup_timeout = True, 0.
        n._odom_cb(sample())
        yaw = [0.]
        def advance(dt):
            gt.Clock.now += dt
            yaw[0] += .10*n.cmd_pub.msgs[-1].angular.z*dt
            n._odom_cb(gt.wheel_pose(0., 0., yaw[0], gt.Clock.now))
            n.safety_health_stamp = gt.Clock.now
            return True
        n._wait_cancelable = advance
        self.assertTrue(n._do_init_scan())
        self.assertLess(yaw[0], 2.*math.pi)
        self.assertEqual(n.cmd_pub.msgs[-1].angular.z, 0.)

    def test_bridge_recovery_credits_only_fresh_dynamic_odom_base_tf(self):
        import test_cruise_v108 as ct
        node = ct.tcp.TcpControlServer()
        node._pose_fresh = lambda: True
        node._ros_seconds = lambda: 100.
        node.robot_pose = {'x': 9., 'y': 9., 'yaw': 2.}
        node._cancel_goals = lambda: None
        node._push_json = lambda msg: None
        valid = dict(parent='odom', t=(1., 2., 0.), q=(0., 0., 0., 1.), stamp=99.98,
                     received=100., static=False)
        def capture(cancelled, health, pose, *args, **kwargs):
            self.assertIsNone(pose())
            for changes in ({'parent':'map'}, {'static':True}, {'stamp':100.2},
                            {'stamp':99.6}, {'q':(0., 0., 0., 0.)}, {'t':(math.nan, 0., 0.)}):
                node._tf_cache['base_link'] = dict(valid, **changes)
                self.assertIsNone(pose(), changes)
            node._tf_cache['base_link'] = valid
            self.assertEqual(pose(), (1., 2., 0.))
            node._tf_cache['base_link'] = dict(valid, stamp=99.96)
            self.assertIsNone(pose())
            gt.Clock.now += .29    # acquisition was already .02 s old
            node._tf_cache['base_link'] = dict(valid, received=gt.Clock.now)
            self.assertIsNone(pose())
            return False
        with mock.patch('task_progress.recover', side_effect=capture), mock.patch.object(
                ct.tcp, 'time', lt.types.SimpleNamespace(monotonic=lambda: gt.Clock.now)):
            node._recover_obstacle()


if __name__ == '__main__':
    unittest.main()

