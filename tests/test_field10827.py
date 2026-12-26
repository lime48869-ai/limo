"""Gate feedback and navigation regressions from the single-fridge run."""
import json
import unittest
from unittest import mock

import test_cruise_v108 as ct
import test_cmd_vel_safety_gate as gt
from task_progress import RetreatAdvice


class FieldTests(unittest.TestCase):
    def exercise_pulses(self, moving):
        gt.Clock.now = 100.
        gate = gt.make_gate()
        advice = RetreatAdvice()
        x = 0.
        locked_at_zero = False
        for i in range(90):
            now = gt.Clock.now = 100. + i * .05
            if moving and i % 3 == 2:
                x += .006  # Feedback arrives after the forward pulse.
            gate.swept_retreat.update(x, 0., 0., now)
            gt.health(gate)
            speed = .12 if i % 3 == 0 else 0.
            output = gt.send(gate, 'nav', speed)
            if gate.retreat_pub.msgs:
                advice.receive(gate.retreat_pub.msgs[-1].data, now)
            if advice.forward_lock(now):
                self.assertEqual(output.linear.x, 0.)
                if speed == 0 and not advice.value['blocked_source']:
                    locked_at_zero = advice.blocked('nav', now)
        return gate, locked_at_zero

    def test_delayed_odom_during_pause_counts_as_progress(self):
        gate, locked = self.exercise_pulses(True)
        self.assertIsNone(gate.contact_guard.block_pose)
        self.assertFalse(locked)
        self.assertTrue(any(m.linear.x > 0. for m in gate.pub.msgs[-6:]))

    def test_blocked_pulses_publish_latch_even_during_zero(self):
        gate, locked = self.exercise_pulses(False)
        self.assertTrue(locked)
        self.assertEqual(gate.contact_guard.reason, 'forward_response_low')
        requested, measured = gate.contact_guard.trigger_response
        self.assertGreaterEqual(requested, .08)
        self.assertEqual(measured, 0.)

    def test_release_requires_new_explicit_clear(self):
        for kind in ('clear', 'missing_field', 'stale', 'no_updates'):
            with self.subTest(kind=kind):
                n = ct.tcp.TcpControlServer()
                clock = [100.]
                def advise(lock, stamp):
                    value = dict(allowed=False, wz=0.)
                    if lock is not None:
                        value['forward_lock'] = lock
                    n._retreat_advice.receive(json.dumps(value), stamp)
                advise('', 99.99)
                n._cancelled = lambda: False
                n._recover_obstacle = mock.Mock()
                def wait(dt):
                    clock[0] += dt
                    if kind == 'clear':
                        advise('', clock[0])
                    elif kind == 'missing_field':
                        advise(None, clock[0])
                    elif kind == 'stale':
                        advise('', clock[0] - 1.)
                n._wait_cancel = wait
                with mock.patch.object(ct.tcp.time, 'monotonic', side_effect=lambda: clock[0]):
                    if kind == 'clear':
                        n._release_forward_lock('forward_response_low')
                    else:
                        with self.assertRaises(ct.tcp.ForwardLockError):
                            n._release_forward_lock('forward_response_low')
                n._recover_obstacle.assert_called_once()

    def test_recovered_dock_waits_for_new_images_then_confirms_arrival(self):
        n = ct.tcp.TcpControlServer()
        n._health_ok = lambda: True
        clock = [100.]
        n._ros_seconds = lambda: clock[0]
        n._cancelled = lambda: clock[0] >= 105.
        def advise(reason):
            n._retreat_advice.receive(json.dumps(dict(allowed=False, wz=0.,
                forward_lock=reason)), clock[0])
        advise('forward_response_low')
        n._recover_obstacle = mock.Mock()
        def wait(dt):
            clock[0] += dt
            advise('')
        n._wait_cancel = wait
        def parse(*args):
            capture = 99.9 if clock[0] < 101. else clock[0]
            n._parsed_observation = dict(capture=capture, id=capture, target_id=2, det_age=.2)
            return True, 0., .5, False
        n._parse_latest_frame = parse
        def ranges(*args):
            distance = 1.22 if clock[0] < 101. else .60
            return distance, clock[0], distance, .01, .04
        n._paired_target_ranges = ranges
        with mock.patch.object(ct.tcp.time, 'monotonic', side_effect=lambda: clock[0]):
            ok, detail = n._visual_servo_dock('冰箱', ['refrigerator'])
        self.assertTrue(ok, detail)
        n._recover_obstacle.assert_called_once()
        self.assertGreater(clock[0], 101.)
        self.assertTrue(all(m.linear.x == 0. for m in n.cmd_vel_pub.msgs))

    def test_locked_goto_reports_reason_without_search_or_repeated_timeouts(self):
        n = ct.tcp.TcpControlServer()
        n._start_nav = lambda: True
        n._stationary_target_check = lambda cats: (True, 0.)
        n._cancelled = lambda: False
        n._recover_obstacle = mock.Mock()
        n._navigate_object_region = mock.Mock(side_effect=AssertionError)
        n._bounded_visual_search = mock.Mock(side_effect=AssertionError)
        n._push_json = mock.Mock()
        clock = [100.]
        def wait(dt):
            clock[0] += dt
            n._retreat_advice.receive(json.dumps(dict(allowed=False, wz=0.,
                forward_lock='forward_response_low')), clock[0])
        n._wait_cancel = wait
        wait(0.)
        with mock.patch.object(ct.tcp.time, 'monotonic', side_effect=lambda: clock[0]):
            n._goto_worker_vision('冰箱', (1.41, .49, 'refrigerator', {'instance_uid':'one'}))
        n._recover_obstacle.assert_called_once()
        result = n._push_json.call_args[0][0]
        self.assertEqual(result['state'], 'failed')
        self.assertIn('forward_response_low', result['message'])
        self.assertLess(clock[0], 102.)
        self.assertTrue(n.cmd_vel_pub.msgs)
        self.assertTrue(all(m.linear.x == 0. for m in n.cmd_vel_pub.msgs))


if __name__ == '__main__':
    unittest.main()
