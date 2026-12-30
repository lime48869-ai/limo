# -*- coding: utf-8 -*-
"""v10.7.0 离线速度闸回归：真实初始化/回调/输出，ROS 和 wall 时钟均用桩。"""
import importlib.util
import json
import math
import os
import sys
import types
import unittest


class Clock:
    now = 100.0


class Stamp:
    def __init__(self, value=0.0):
        self.value = float(value)

    def to_sec(self):
        return self.value

    @staticmethod
    def now():
        return Stamp(Clock.now)


class Collector:
    def __init__(self, *args, **kwargs):
        self.msgs = []

    def publish(self, msg):
        self.msgs.append(msg)


class String:
    def __init__(self, data=''):
        self.data = data


class Twist:
    def __init__(self):
        self.linear = types.SimpleNamespace(x=0.0, y=0.0, z=0.0)
        self.angular = types.SimpleNamespace(x=0.0, y=0.0, z=0.0)


class DummyTimer:
    def __init__(self, period, callback):
        self.period, self.callback = period, callback
        self.closed = False

    def shutdown(self):
        self.closed = True


rospy = types.ModuleType('rospy')
rospy.Time = Stamp
rospy.get_param = lambda name, default=None: default
rospy.Publisher = Collector
rospy.Subscriber = lambda *args, **kwargs: None
rospy.on_shutdown = lambda callback: None
rospy.is_shutdown = lambda: False
for name in ('logwarn', 'loginfo', 'logerr', 'logwarn_throttle', 'loginfo_throttle', 'init_node', 'spin'):
    setattr(rospy, name, lambda *args, **kwargs: None)
sys.modules['rospy'] = rospy
for name in ('geometry_msgs', 'geometry_msgs.msg', 'std_msgs', 'std_msgs.msg', 'nav_msgs', 'nav_msgs.msg'):
    sys.modules[name] = types.ModuleType(name)
sys.modules['nav_msgs.msg'].Odometry = type('Odometry', (), {})
sys.modules['geometry_msgs.msg'].Twist = Twist
sys.modules['std_msgs.msg'].String = String

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('safety_gate_v107',
    os.path.join(HERE, '..', 'src', 'cmd_vel_safety_gate.py'))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.WallTimer = DummyTimer
mod.time = types.SimpleNamespace(monotonic=lambda: Clock.now)


def tw(vx=0.0, wz=0.0):
    msg = Twist()
    msg.linear.x, msg.angular.z = vx, wz
    return msg


def wheel_pose(x, y, yaw, stamp):
    ns = types.SimpleNamespace
    return ns(header=ns(frame_id='odom', stamp=Stamp(stamp)), child_frame_id='base_link',
              pose=ns(pose=ns(position=ns(x=x, y=y), orientation=ns(
                  x=0., y=0., z=math.sin(yaw/2.), w=math.cos(yaw/2.)))))


def permit(node, cmd, epoch):
    node._permit_cb(String(json.dumps({'cmd': cmd, 'epoch': epoch})))


def health(node, **changes):
    value = {'healthy': True, 'front_clear': True, 'rear_clear': False,
             'spin_clear': True, 'mode': 'normal', 'age': 0.0, 'scan_stamp': Clock.now}
    value.update(changes)
    node._health_cb(String(json.dumps(value)))


def make_gate(ready=True):
    node = mod.CmdVelSafetyGate()
    if ready:
        permit(node, 'resume', 1)
        health(node)
    return node


def send(node, source, vx=0.0, wz=0.0):
    node._cb(tw(vx, wz), {'source': source})
    node._tick(None)
    return node.pub.msgs[-1]


class GateTests(unittest.TestCase):
    def setUp(self):
        Clock.now = 100.0
        rospy.get_param = lambda name, default=None: default

    def test_default_latched_and_health_required(self):
        g = make_gate(False)
        self.assertTrue(g.stop_latched)
        self.assertTrue(g.require_safety_health)
        self.assertEqual((g.auto_back, g.emergency_back), (0.0, 0.0))
        for source in mod.PRIORITY:
            self.assertEqual(send(g, source, 0.1, 0.2).linear.x, 0.0)
        permit(g, 'resume', 1)
        self.assertEqual(send(g, 'manual', -0.1).linear.x, 0.0)
        self.assertLessEqual(g.timer.period, 0.1)

    def test_clamp_preserves_all_old_limits_except_blind_back(self):
        g = make_gate()
        cases = [('manual', -0.1, 0, -0.1, 0, set()),
                 ('manual', -0.3, 0, -0.15, 0, {'back'}),
                 ('manual', 0.5, 2, 0.2, 0.8, {'overspeed', 'angular'}),
                 ('nav', -0.3, 0, 0, 0, {'back'}),
                 ('explore', 0.3, 2, 0.2, 0.6, {'overspeed', 'angular'}),
                 ('emergency', 0.15, 9.9, 0, 0.6, {'overspeed', 'angular'})]
        for source, vx, wz, ex, ew, flags in cases:
            with self.subTest(source=source, vx=vx):
                x, w, result = g.clamp_twist(source, vx, wz)
                self.assertAlmostEqual(x, ex)
                self.assertAlmostEqual(w, ew)
                self.assertEqual(result, flags)

    def test_priority_and_expiration(self):
        g = make_gate()
        g.swept_retreat.update(0., 0., 0., Clock.now)
        for source, vx, wz in [('explore', .10, .2), ('nav', .12, .3),
                               ('recovery', .06, .1), ('manual', -.10, 0), ('emergency', 0, 0)]:
            g._cb(tw(vx, wz), {'source': source})
        expected = [(0, 0), (-.10, 0), (.06, .1), (.12, .3), (.10, .2)]
        for source, value in zip(mod.PRIORITY, expected):
            g._tick(None)
            out = g.pub.msgs[-1]
            self.assertAlmostEqual(out.linear.x, value[0])
            self.assertAlmostEqual(out.angular.z, value[1])
            g.sources[source][1] = Clock.now - .31
        g._tick(None)
        self.assertEqual(g.pub.msgs[-1].linear.x, 0)

    def test_stop_beats_emergency_and_repeated_resume(self):
        g = make_gate()
        send(g, 'emergency', 0, .4)
        permit(g, 'stop', 1)
        self.assertEqual(g.pub.msgs[-1].angular.z, 0)
        for epoch in (0, 1, 1):
            permit(g, 'resume', epoch)
            self.assertTrue(g.stop_latched)
            self.assertEqual(send(g, 'emergency', -.1, .4).angular.z, 0)
        permit(g, 'resume', 2)
        self.assertFalse(g.stop_latched)
        self.assertTrue(all(m is None for m, _ in g.sources.values()))
        self.assertEqual(send(g, 'manual', -.1).linear.x, -.1)
        permit(g, 'stop', 2)
        permit(g, 'resume', 2)
        self.assertTrue(g.stop_latched)

    def test_resume_clears_all_channels_but_duplicate_does_not(self):
        g = make_gate()
        g.swept_retreat.update(0., 0., 0., Clock.now)
        for source in mod.PRIORITY:
            send(g, source, .1, .4)
        permit(g, 'resume', 2)
        self.assertTrue(all(m is None for m, _ in g.sources.values()))
        g.swept_retreat.update(0., 0., 0., Clock.now)
        send(g, 'nav', .1)
        permit(g, 'resume', 2)
        self.assertIsNotNone(g.sources['nav'][0])

    def test_bad_permit_latches(self):
        for data in ('bad', '[]', '{"cmd":"resume","epoch":true}',
                     '{"cmd":"resume","epoch":1.0}', '{"cmd":"resume","epoch":-1}'):
            g = make_gate()
            g._permit_cb(String(data))
            self.assertTrue(g.stop_latched)
            self.assertEqual(send(g, 'manual', .1).linear.x, 0)

    def test_directional_escape_without_emergency_mixing(self):
        g = make_gate()
        g.swept_retreat.update(0., 0., 0., Clock.now)
        health(g, front_clear=False, rear_clear=False, spin_clear=True)
        self.assertEqual(send(g, 'nav', .001, .4).linear.x, 0)
        self.assertEqual(g.pub.msgs[-1].angular.z, .4)
        self.assertEqual(send(g, 'manual', -.1).linear.x, -.1)
        send(g, 'emergency')
        self.assertEqual(g.pub.msgs[-1].angular.z, 0)
        health(g, front_clear=False, spin_clear=False)
        self.assertEqual(send(g, 'emergency', 0, .4).angular.z, 0)

    def test_explicit_auto_back_still_requires_rear(self):
        for source in ('nav', 'explore', 'emergency'):
            g = make_gate()
            g.swept_retreat.update(0., 0., 0., Clock.now)
            g.auto_back = g.emergency_back = .1
            self.assertEqual(send(g, source, -.1).linear.x, 0)
            health(g, rear_clear=True)
            self.assertAlmostEqual(send(g, source, -.2).linear.x, -.1)
        g = make_gate()
        g.manual_require_rear = True
        self.assertEqual(send(g, 'manual', -.1).linear.x, 0)

    def test_health_stale_invalid_and_cache_invalidation(self):
        g = make_gate()
        send(g, 'manual', .1)
        Clock.now += .31
        g._tick(None)
        self.assertEqual(g.pub.msgs[-1].linear.x, 0)
        health(g)
        g._tick(None)
        self.assertEqual(g.pub.msgs[-1].linear.x, 0)
        for data in ('bad', '[]', '{"healthy":1}', '{"age":NaN}'):
            g._health_cb(String(data))
            self.assertEqual(send(g, 'manual', -.1, .2).linear.x, 0)
        health(g, healthy=False)
        self.assertEqual(send(g, 'emergency', 0, .2).angular.z, 0)

    def test_every_nonfinite_component_zeroes_whole_twist(self):
        for source in mod.PRIORITY:
            for axis in ('linear', 'angular'):
                for component in ('x', 'y', 'z'):
                    for value in (math.nan, math.inf, -math.inf):
                        g = make_gate()
                        msg = tw(.1, .2)
                        setattr(getattr(msg, axis), component, value)
                        g._cb(msg, {'source': source})
                        g._tick(None)
                        out = g.pub.msgs[-1]
                        self.assertEqual((out.linear.x, out.angular.z), (0, 0))
        self.assertEqual(make_gate().clamp_twist('nav', math.nan, .2)[:2], (0, 0))

    def test_pick_active_rollback_negative_and_invalid_ttl(self):
        sources = {name: (tw(), 100.0) for name in mod.PRIORITY}
        for name in mod.PRIORITY:
            self.assertEqual(mod.pick_active(sources, 100, .3), name)
            sources[name] = (None, 0)
        self.assertIsNone(mod.pick_active(sources, 100, .3))
        sources = {'manual': (tw(), 101), 'nav': (tw(), 100)}
        self.assertIsNone(mod.pick_active(sources, 100, .3))
        for ttl in (-.1, math.nan, math.inf):
            self.assertIsNone(mod.pick_active({'nav': (tw(), 100)}, 100, ttl))
        self.assertEqual(mod.pick_active({'nav': (tw(), 100)}, 100, 0), 'nav')

    def test_parameter_bounds_and_invalid_values(self):
        rospy.get_param = lambda name, default=None: (-1 if name == '~ttl' else
            9 if name in ('~manual_back', '~max_linear') else default)
        g = make_gate(False)
        self.assertEqual((g.ttl, g.manual_back, g.max_linear), (0, .15, .2))
        rospy.get_param = lambda name, default=None: math.nan if name == '~auto_back' else default
        with self.assertRaises(ValueError):
            make_gate(False)


if __name__ == '__main__':
    unittest.main()
