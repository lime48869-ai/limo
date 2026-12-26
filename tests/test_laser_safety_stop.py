# -*- coding: utf-8 -*-
"""v10.7.0 激光离线回归：回波覆盖、采集 stamp、wall 停流和真实位移 FSM。"""
import importlib.util
import json
import math
import os
import sys
import types
import unittest

import test_cmd_vel_safety_gate as gate_tests

Clock, Stamp = gate_tests.Clock, gate_tests.Stamp
String, Twist = gate_tests.String, gate_tests.Twist
rospy = gate_tests.rospy
for name in ('sensor_msgs', 'sensor_msgs.msg', 'nav_msgs', 'nav_msgs.msg'):
    sys.modules[name] = types.ModuleType(name)
sys.modules['sensor_msgs.msg'].LaserScan = type('LaserScan', (), {})
sys.modules['nav_msgs.msg'].Odometry = type('Odometry', (), {})
spec = importlib.util.spec_from_file_location('laser_safety_v107',
    os.path.join(gate_tests.HERE, '..', 'src', 'laser_safety_stop.py'))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.WallTimer = gate_tests.DummyTimer
mod.time = types.SimpleNamespace(monotonic=lambda: Clock.now)


def scan(values=None, full=False, stamp=None):
    return types.SimpleNamespace(
        ranges=list(values if values is not None else [1.0] * (361 if full else 181)),
        angle_min=-math.pi if full else -math.pi/2,
        angle_increment=math.pi/180, range_min=.05, range_max=10.0,
        header=types.SimpleNamespace(stamp=Stamp(Clock.now if stamp is None else stamp)))


def diagnostic(node):
    return json.loads(node.health_pub.msgs[-1].data)


def ready_laser(values=None, full=False):
    node = mod.LaserSafetyStop()
    gate_tests.permit(node, 'resume', 1)
    for _ in range(node.recovery_frames):
        Clock.now += .05
        node._scan_cb(scan(values, full))
    return node


def odom(x, vx=-.1, quaternion=None):
    return types.SimpleNamespace(
        header=types.SimpleNamespace(stamp=Stamp.now(), frame_id='odom'), child_frame_id='base_link',
        pose=types.SimpleNamespace(pose=types.SimpleNamespace(
            position=types.SimpleNamespace(x=x, y=0.0),
            orientation=quaternion or types.SimpleNamespace(x=0., y=0., z=0., w=1.))),
        twist=types.SimpleNamespace(twist=types.SimpleNamespace(linear=types.SimpleNamespace(x=vx))))


class LaserTests(unittest.TestCase):
    def setUp(self):
        Clock.now = 100.0
        rospy.get_param = lambda name, default=None: default

    def test_diagnostic_preserves_zero_nan_and_exact_metadata_reason(self):
        node = ready_laser()
        values = [1.0] * 181
        values[0], values[1], values[2] = 0.0, math.nan, math.inf
        Clock.now += .05
        node._scan_cb(scan(values))
        h = diagnostic(node)
        self.assertFalse(h['healthy'])
        self.assertEqual((h['zero_beams'], h['nan_beams'], h['positive_inf_beams']), (1, 1, 1))
        self.assertIn('zero=1', h['reason'])
        self.assertIn('nan=1', h['reason'])
        Clock.now += .05
        bad = scan()
        bad.angle_max = 0.0
        node._scan_cb(bad)
        self.assertIn('角度元数据不一致', diagnostic(node)['reason'])

    def test_old_forward_min_cases_and_none_not_clear(self):
        args = (-math.radians(30), math.radians(10), math.radians(30), .05, 10.)
        self.assertEqual(mod.forward_min_distance([1.] * 7, *args), 1)
        for value in (.2, .05, 10., 0., math.inf, math.nan):
            ranges = [1.] * 7
            ranges[3] = value
            expected = value if .05 <= value <= 1 else 1
            self.assertEqual(mod.forward_min_distance(ranges, *args), expected)
        self.assertIsNone(mod.forward_min_distance([0.] * 7, *args))
        self.assertEqual(mod.forward_min_distance([1, 1, 1, .2, 1, 1, 1],
                         args[0], args[1], 0., .05, 10.), .2)

    def test_low_speed_classification_and_modes(self):
        for vx, wz, expected in ((.1, 0, 'forward'), (-.1, 0, 'backward'),
                                 (.001, .3, 'forward'), (-.001, .3, 'backward'),
                                 (0, .0001, 'spin'), (0, 0, 'idle'), (math.nan, 0, 'invalid')):
            self.assertEqual(mod.motion_kind(vx, wz), expected)
        self.assertEqual(mod.active_stop_dist('forward', 'normal', .2, .12), .2)
        self.assertEqual(mod.active_stop_dist('forward', 'narrow', .2, .12), .12)
        for kind in ('idle', 'spin', 'backward'):
            self.assertIsNone(mod.active_stop_dist(kind, 'normal', .2, .12))

    def test_scan_direction_coverage_and_corner_clearance(self):
        values = [1.] * 181
        values[0] = .10  # 侧面角点危险，不在前向扇区。
        node = ready_laser(values)
        h = diagnostic(node)
        self.assertTrue(h['healthy'])
        self.assertTrue(h['front_clear'])
        self.assertFalse(h['spin_clear'])
        self.assertFalse(h['rear_clear'])
        self.assertEqual(h['valid_beams'], 181)
        self.assertEqual(h['min'], .10)
        self.assertEqual(h['spin_scope'], 'scan_covered_only')
        node = ready_laser(full=True)
        self.assertTrue(diagnostic(node)['rear_clear'])
        values = [1.] * 361
        values[0] = .1
        Clock.now += .05
        node._scan_cb(scan(values, True))
        self.assertFalse(diagnostic(node)['rear_clear'])

    def test_invalid_beams_never_restore_health(self):
        # v10.7.1：坏数据（0/负值/NaN/-inf）依然整帧判废。
        for value in (0., -.1, math.nan, -math.inf):
            node = ready_laser()
            values = [1.] * 181
            values[90] = value
            Clock.now += .05
            node._scan_cb(scan(values))
            h = diagnostic(node)
            self.assertFalse(h['healthy'], value)
            self.assertFalse(h['front_clear'], value)
            self.assertEqual(h['status'], 'INVALID', value)
            self.assertEqual(node.em_pub.msgs[-1].linear.x, 0)

    def test_single_no_return_beam_is_normal_but_not_clear(self):
        """实车 2026-10-27 根因回归：单条无回波不能让整台车永久无法运动。

        真实 YDLIDAR 每帧必有若干条 inf（玻璃/深色织物/超量程/边缘）。
        旧实现要求"每条都有回波"，导致 /safety/health 恒 INVALID，
        安全闸于是拒绝一切运动 —— 表现就是 APP 连上了但车不动。
        """
        node = ready_laser()
        values = [1.] * 181
        values[90] = math.inf
        Clock.now += .05
        node._scan_cb(scan(values))
        h = diagnostic(node)
        self.assertTrue(h['healthy'])
        self.assertEqual(h['corrupt_beams'], 0)
        # 无回波不等于净空：有效条数减少，前向最小距离仍取有效回波
        self.assertEqual(h['valid_beams'], 180)
        self.assertAlmostEqual(h['front_min'], 1.0)

    def test_mostly_no_return_beams_stay_invalid(self):
        """绝大多数无回波 = 看不见，绝不能当作畅通放行。"""
        node = ready_laser()
        values = [math.inf] * 181
        for i in range(0, 181, 20):
            values[i] = 1.0
        Clock.now += .05
        node._scan_cb(scan(values))
        h = diagnostic(node)
        self.assertFalse(h['healthy'])
        self.assertEqual(h['status'], 'INVALID')

    def test_inf_requires_explicit_option_and_nan_stays_invalid(self):
        rospy.get_param = lambda name, default=None: True if name == '~inf_is_clear' else default
        node = ready_laser([math.inf] * 181)
        self.assertTrue(diagnostic(node)['healthy'])
        self.assertTrue(diagnostic(node)['front_clear'])
        values = [math.inf] * 181
        values[90] = math.nan
        Clock.now += .05
        node._scan_cb(scan(values))
        self.assertFalse(diagnostic(node)['healthy'])

    def test_stale_independent_of_ros_time_and_consecutive_recovery(self):
        node = ready_laser()
        Clock.now += .31
        node._health_tick(None)
        self.assertEqual(diagnostic(node)['status'], 'SCAN_STALE')
        self.assertFalse(diagnostic(node)['healthy'])
        for frame in range(node.recovery_frames):
            Clock.now += .05
            node._scan_cb(scan())
            self.assertEqual(diagnostic(node)['healthy'], frame == node.recovery_frames-1)
        self.assertLessEqual(node.timer.period, .1)

    def test_collected_age_advances_only_by_wall_clock(self):
        rospy.get_param = lambda name, default=None: 1 if name == '~recovery_frames' else default
        node = mod.LaserSafetyStop()
        gate_tests.permit(node, 'resume', 1)
        node._scan_cb(scan(stamp=Clock.now-.25))
        self.assertTrue(diagnostic(node)['healthy'])
        self.assertAlmostEqual(diagnostic(node)['age'], .25)
        saved_time = rospy.Time
        rospy.Time = types.SimpleNamespace(now=lambda: self.fail('健康 tick 不得读取 ROS 时间'))
        try:
            Clock.now += .06
            node._health_tick(None)
            self.assertEqual(diagnostic(node)['status'], 'SCAN_STALE')
        finally:
            rospy.Time = saved_time

    def test_collection_stamp_replay_future_and_rollback(self):
        for stamp in (0., 99., 101., 100.):
            Clock.now = 100.
            node = ready_laser()
            Clock.now += .05
            node._scan_cb(scan(stamp=stamp))
            self.assertFalse(diagnostic(node)['healthy'])
        node = ready_laser()
        duplicate = scan()
        Clock.now += .05
        node._scan_cb(duplicate)
        Clock.now += .05
        node._scan_cb(duplicate)
        self.assertFalse(diagnostic(node)['healthy'])

    def test_bad_geometry_missing_front_and_empty_scan(self):
        for change in ({'ranges': []}, {'angle_increment': 0}, {'angle_min': math.nan},
                       {'range_min': -1}, {'angle_min': 1.5}, {'range_max': math.inf}):
            node = ready_laser()
            msg = scan()
            for key, value in change.items():
                setattr(msg, key, value)
            Clock.now += .05
            msg.header.stamp = Stamp(Clock.now)
            node._scan_cb(msg)
            self.assertFalse(diagnostic(node)['healthy'])

    def test_front_gate_not_dependent_on_final_forward_and_no_feedback_lock(self):
        values = [1.] * 181
        values[90] = .15
        node = ready_laser(values)
        self.assertEqual(node.cur_vx, 0)
        self.assertFalse(diagnostic(node)['front_clear'])
        self.assertTrue(diagnostic(node)['spin_clear'])
        count = len(node.em_pub.msgs)
        for _ in range(20):
            Clock.now += .05
            node._scan_cb(scan(values))
        self.assertEqual(node.fsm.phase, node.fsm.BLOCKED)
        self.assertEqual(len(node.em_pub.msgs), count)
        self.assertEqual(diagnostic(node)['status'], 'BLOCKED')
        node._mode_cb(String('narrow'))
        Clock.now += .05
        node._scan_cb(scan(values))
        self.assertEqual(diagnostic(node)['mode'], 'narrow')

    def test_permit_reset_keeps_stop_and_same_epoch_cannot_resume(self):
        node = ready_laser()
        node.fsm.back_count = 3
        gate_tests.permit(node, 'stop', 1)
        self.assertEqual(node.fsm.phase, node.fsm.STOP)
        self.assertEqual(node.fsm.back_count, 0)
        gate_tests.permit(node, 'resume', 1)
        self.assertTrue(node.stop_latched)
        self.assertEqual(node.em_pub.msgs[-1].linear.x, 0)
        gate_tests.permit(node, 'resume', 2)
        self.assertFalse(node.stop_latched)

    def test_fsm_default_no_auto_back_and_no_none_spin_time_reset(self):
        f = mod.EscapeFSM()
        self.assertEqual(f.phase, f.CLEAR)
        self.assertIsNone(f.emergency_vx())
        self.assertEqual(f.step(.1, 'idle', None, .1, 0), f.CLEAR)
        self.assertEqual(f.step(.1, 'forward', .2, .1, 0), f.STOP)
        self.assertEqual(f.step(.1, 'spin', None, .1, 0), f.STOP)
        self.assertEqual(f.step(.1, 'idle', None, None, 0), f.STOP)
        self.assertEqual(f.step(1, 'idle', None, .1, 0, True), f.BLOCKED)
        self.assertEqual(f.emergency_vx(), 0)
        for kind in ('idle', 'spin', 'forward', 'backward'):
            self.assertEqual(f.step(100, kind, .2, .1, .001, True), f.BLOCKED)
        self.assertEqual(f.step(.1, 'idle', None, .3, 0), f.CLEAR)

    def test_explicit_back_real_travel_count_and_timeout(self):
        f = mod.EscapeFSM(enable_back=True)
        f.step(.1, 'forward', .2, .1, 0)
        self.assertEqual(f.step(1, 'idle', None, .1, 0, False), f.BLOCKED)
        f.reset_all()
        for cycle in range(3):
            f.step(.1, 'forward', .2, .1, 0)
            self.assertEqual(f.step(.8, 'idle', None, .1, 0, True), f.BACK)
            self.assertEqual(f.emergency_vx(), -.1)
            self.assertEqual(f.step(.5, 'backward', None, .1, 0, True), f.BACK)
            for _ in range(4):
                self.assertEqual(f.step(.1, 'backward', None, .1, -.05, True), f.BACK)
            self.assertEqual(f.step(.1, 'backward', None, .1, -.05, True),
                             f.BLOCKED if cycle == 2 else f.STOP)
        self.assertEqual(f.back_count, 3)
        f.reset_all()
        f.step(.1, 'forward', .2, .1, 0)
        f.step(.8, 'idle', None, .1, 0, True)
        self.assertEqual(f.step(5, 'backward', None, .1, 0, True), f.BLOCKED)
        f.reset_all()
        f.step(.1, 'forward', .2, .1, 0)
        f.step(.8, 'idle', None, .1, 0, True)
        self.assertEqual(f.step(.1, 'backward', None, .1, -.01, False), f.STOP)

    def test_back_requires_odom_fresh_and_rejects_jump(self):
        node = ready_laser(full=True)
        node._odom_cb(odom(0))
        Clock.now += .1
        node._odom_cb(odom(-.01))
        self.assertAlmostEqual(node._travel, -.01)
        Clock.now += .1
        node._odom_cb(odom(-1.))
        self.assertAlmostEqual(node._travel, -.01)
        node._odom_cb(odom(math.nan))
        self.assertIsNone(node._odom_stamp)
        self.assertEqual(node._travel, 0)

    def test_fsm_invalid_inputs_and_parameter_bounds(self):
        f = mod.EscapeFSM()
        for values in ((math.nan, 'forward', .2, .1, 0),
                       (.1, 'forward', .2, math.nan, 0), (-1, 'forward', .2, .1, 0)):
            self.assertEqual(f.step(*values), f.STOP)
        with self.assertRaises(ValueError):
            mod.EscapeFSM(back_speed=math.nan)
        rospy.get_param = lambda name, default=None: math.nan if name == '~spin_stop_dist' else default
        with self.assertRaises(ValueError):
            mod.LaserSafetyStop()


if __name__ == '__main__':
    unittest.main()
