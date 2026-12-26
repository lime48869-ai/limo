# -*- coding: utf-8 -*-
import math
import unittest
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import test_laser_safety_stop as lt
from unittest import mock
import motion_mode_manager as manager

class SparseTests(unittest.TestCase):
    def metrics(self, values, inc=math.pi/460):
        return lt.mod.scan_metrics(values, -math.pi/2, inc, math.pi/6, .1, 12.,
            min_valid_ratio=.35, min_sector_valid_ratio=.40,
            allow_zero_placeholders=True, max_missing_angle=math.radians(2.))

    def test_alternating_grid_placeholders_are_missing_not_clear(self):
        m = self.metrics([1., 0.] * 230)
        self.assertTrue(m['valid'])
        self.assertEqual(m['front_min'], 1.)
        self.assertEqual(m['zero_beams'], 230)
        self.assertFalse(m['rear_covered'])

    def test_strict_mode_rejects_any_zero(self):
        m = lt.mod.scan_metrics([1., 0.] * 230, -math.pi/2, math.pi/460, math.pi/6, .1, 12.)
        self.assertFalse(m['valid'])

    def test_all_zeros_never_clear(self):
        self.assertFalse(self.metrics([0.] * 460)['valid'])

    def test_contiguous_gap_is_quality_warning(self):
        a = [1., 0.] * 230
        a[200:220] = [0.] * 20
        self.assertTrue(self.metrics(a)['valid'])

    def test_side_gap_does_not_veto_covered_front(self):
        a = [1., 0.] * 230
        a[20:44] = [0.] * 24
        m = self.metrics(a)
        self.assertTrue(m['valid'])
        self.assertTrue(m['front_covered'])
        self.assertFalse(m['spin_covered'])
        self.assertFalse(m['rear_covered'])

    def test_side_gap_direction_reaches_real_velocity_gate(self):
        params = {'~allow_zero_placeholders': True, '~min_valid_ratio': .35,
                  '~min_sector_valid_ratio': .40}
        with mock.patch.object(lt.rospy, 'get_param', side_effect=lambda n, d=None: params.get(n, d)):
            node = lt.mod.LaserSafetyStop()
            lt.gate_tests.permit(node, 'resume', 1)
            a = [1., 0.] * 230
            a[20:44] = [0.] * 24
            for _ in range(node.recovery_frames):
                lt.Clock.now += .05
                scan = lt.scan(a)
                scan.angle_increment = math.pi/460
                node._scan_cb(scan)
            health = lt.diagnostic(node)
            self.assertTrue(health['healthy'])
            self.assertTrue(health['front_clear'])
            self.assertTrue(health['spin_clear'])
            gate = lt.gate_tests.make_gate()
            gate._health_cb(node.health_pub.msgs[-1])
            gate.swept_retreat.update(0., 0., 0., lt.Clock.now)
            out = lt.gate_tests.send(gate, 'nav', vx=.04)
            self.assertAlmostEqual(out.linear.x, .04)
            out = lt.gate_tests.send(gate, 'nav', wz=.2)
            self.assertEqual(out.angular.z, .2)
            # Front obstacle and scan timeout still stop motion.
            a[230] = .15
            lt.Clock.now += .05
            scan = lt.scan(a)
            scan.angle_increment = math.pi/460
            node._scan_cb(scan)
            self.assertFalse(lt.diagnostic(node)['front_clear'])
            lt.Clock.now += node.scan_timeout + .01
            node._health_tick(None)
            self.assertFalse(lt.diagnostic(node)['healthy'])

    def test_angular_gap_is_diagnostic_in_sparse_mode(self):
        a = [1.] * 91
        a[44:47] = [0.] * 3  # 6 degrees at coarse resolution; below max_missing_run=10.
        self.assertTrue(self.metrics(a, math.pi/90)['valid'])

    def test_ratio_is_diagnostic_in_sparse_mode(self):
        a = [1. if i % 3 == 0 else 0. for i in range(460)]
        self.assertTrue(self.metrics(a)['valid'])

    def test_corrupt_or_close_beam_not_hidden_by_sparse_profile(self):
        for value in (-1., math.nan, -math.inf, .05):
            a = [1., 0.] * 230
            a[230] = value
            self.assertFalse(self.metrics(a)['valid'])
        a = [1., 0.] * 230
        a[230] = .15
        m = self.metrics(a)
        self.assertTrue(m['valid'])
        self.assertEqual(m['front_min'], .15)

    def test_applied_mode_requires_all_services_and_echo(self):
        obj = manager.MotionModeManager.__new__(manager.MotionModeManager)
        obj._Client = object()
        good = mock.Mock()
        good.update_configuration.side_effect = lambda cfg: dict(cfg)
        obj._get_client = lambda name: good
        self.assertTrue(obj._apply('narrow'))
        obj._get_client = lambda name: None if 'local_costmap' in name else good
        self.assertFalse(obj._apply('narrow'))
        good.update_configuration.side_effect = lambda cfg: {}
        obj._get_client = lambda name: good
        self.assertFalse(obj._apply('narrow'))

    def test_task_stop_clears_narrow_and_late_ack_cannot_restore_it(self):
        node = lt.ready_laser()
        node._mode_cb(lt.String(data='narrow'))
        self.assertEqual(node.mode, 'narrow')
        lt.gate_tests.permit(node, 'stop', 2)
        self.assertEqual(node.mode, 'normal')
        node._mode_cb(lt.String(data='narrow'))
        self.assertEqual(node.mode, 'normal')
        lt.gate_tests.permit(node, 'resume', 3)
        self.assertEqual(node.mode, 'normal')

    def test_side_gap_size_and_edges_do_not_veto_rotation(self):
        params = {'~allow_zero_placeholders': True, '~min_valid_ratio': .35,
                  '~min_sector_valid_ratio': .40}
        with mock.patch.object(lt.rospy, 'get_param', side_effect=lambda n, d=None: params.get(n, d)):
            for start, end in ((0, 30), (20, 60), (430, 460)):
                node = lt.mod.LaserSafetyStop()
                lt.gate_tests.permit(node, 'resume', 1)
                a = [1., 0.] * 230
                a[start:end] = [0.] * (end-start)
                for _ in range(node.recovery_frames):
                    lt.Clock.now += .05
                    scan = lt.scan(a)
                    scan.angle_increment = math.pi/460
                    node._scan_cb(scan)
                h = lt.diagnostic(node)
                self.assertTrue(h['healthy'], h)
                self.assertTrue(h['spin_clear'])
                gate = lt.gate_tests.make_gate()
                gate._trail_cb(lt.odom(0.))
                gate._health_cb(node.health_pub.msgs[-1])
                self.assertAlmostEqual(lt.gate_tests.send(gate, 'nav', wz=.35).angular.z, .35)
                # A real side obstacle, unlike missing returns, still stops spin.
                a[80] = .1
                lt.Clock.now += .05
                scan = lt.scan(a)
                scan.angle_increment = math.pi/460
                node._scan_cb(scan)
                self.assertFalse(lt.diagnostic(node)['spin_clear'])
                gate._health_cb(node.health_pub.msgs[-1])
                self.assertEqual(lt.gate_tests.send(gate, 'nav', wz=.35).angular.z, 0.)

    def test_log_shaped_front_gaps_do_not_deadlock_gate(self):
        params = {'~allow_zero_placeholders': True, '~min_valid_ratio': .35,
                  '~min_sector_valid_ratio': .40}
        with mock.patch.object(lt.rospy, 'get_param', side_effect=lambda n,d=None:params.get(n,d)):
            node = lt.mod.LaserSafetyStop()
            lt.gate_tests.permit(node,'resume',1)
            a=[.99 if i%20<9 else 0. for i in range(470)]
            for _ in range(node.recovery_frames):
                lt.Clock.now+=.05
                scan=lt.scan(a);scan.angle_increment=math.pi/470
                node._scan_cb(scan)
            h=lt.diagnostic(node)
            self.assertTrue(h['healthy'], h)
            self.assertFalse(h['front_covered'])
            self.assertTrue(h['quality_warning'])
            gate=lt.gate_tests.make_gate();gate._health_cb(node.health_pub.msgs[-1])
            gate.swept_retreat.update(0., 0., 0., lt.Clock.now)
            out=lt.gate_tests.send(gate,'explore',vx=.08,wz=.35)
            self.assertAlmostEqual(out.linear.x,.08)
            self.assertAlmostEqual(out.angular.z,.35)
            a[240]=.15
            lt.Clock.now+=.05
            scan=lt.scan(a);scan.angle_increment=math.pi/470
            node._scan_cb(scan)
            self.assertFalse(lt.diagnostic(node)['front_clear'])
            lt.Clock.now+=node.scan_timeout+.01;node._health_tick(None)
            self.assertFalse(lt.diagnostic(node)['healthy'])

    def test_no_actual_front_returns_and_bad_geometry_still_reject(self):
        a=[1.,0.]*230;a[150:310]=[0.]*160
        self.assertFalse(self.metrics(a)['valid'])
        self.assertFalse(lt.mod.scan_metrics([1.]*100,math.pi/2,.01,math.pi/6,.1,12.,
            allow_zero_placeholders=True)['valid'])

if __name__ == '__main__':
    unittest.main()
