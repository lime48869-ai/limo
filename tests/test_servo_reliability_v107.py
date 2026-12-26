# -*- coding: utf-8 -*-
"""v10.7.0 纯核心可靠性回归：无 ROS、硬件或第三方依赖。"""
import importlib.util
import inspect
import math
import os
import sys
import unittest

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src',
                     'visual_servo_core.py')
_SPEC = importlib.util.spec_from_file_location('servo_reliability_core_v107', _PATH)
core = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = core
_SPEC.loader.exec_module(core)


class ServoReliabilityTests(unittest.TestCase):
    def make(self, **kwargs):
        return core.VisualServoCore(core.ServoConfig(**kwargs)).reset(0.0)

    def evidence(self, servo, now, visual, scan=None, **kwargs):
        return servo.observe(
            kwargs.pop('seen', True), kwargs.pop('bearing', 0.0),
            kwargs.pop('distance', 0.30), now=now,
            observation_id=visual, scan_id=visual if scan is None else scan, **kwargs)

    def assert_zero(self, decision):
        self.assertEqual((decision.vx, decision.wz), (0.0, 0.0))

    def test_stopped_stream_never_docks_and_aborts(self):
        servo = self.make()
        self.evidence(servo, 0.0, 1)
        for now in (0.1, 0.2, 0.5, 1.0, 1.3):
            d = self.evidence(servo, now, 1)
            self.assertFalse(d.done)
            self.assertFalse(d.success)
            self.assert_zero(d)
            self.assertEqual(d.confirmation_duration, 0.0)
        d = self.evidence(servo, 2.0, 1)
        self.assertEqual(d.state, core.STATE_ABORT)
        self.assert_zero(d)

    def test_duplicate_holds_preserve_count_without_adding_time(self):
        servo = self.make()
        self.evidence(servo, 0.0, 1)
        self.evidence(servo, 0.2, 2)
        for now in (0.25, 0.3, 0.4):
            d = self.evidence(servo, now, 2)
            self.assertEqual(d.confirm_count, 2)
            self.assertAlmostEqual(d.confirmation_duration, 0.2)
            self.assertFalse(d.done)
            self.assert_zero(d)
        d = self.evidence(servo, 0.5, 3)
        self.assertTrue(d.success)
        self.assertAlmostEqual(d.confirmation_duration, 0.5)

    def test_both_ids_must_be_new(self):
        servo = self.make()
        self.evidence(servo, 0.0, 'v1', 's1')
        d = self.evidence(servo, 0.2, 'v2', 's1')
        self.assertEqual(d.confirm_count, 1)
        self.assert_zero(d)
        # 一对尚未消费的新视觉/新扫描可以异步汇合，但只使用一次。
        d = self.evidence(servo, 0.3, 'v2', 's2')
        self.assertEqual(d.confirm_count, 2)
        d = self.evidence(servo, 0.4, 'v2', 's3')
        self.assertEqual(d.confirm_count, 2)
        self.assert_zero(d)
        d = self.evidence(servo, 0.5, 'v3', 's3')
        self.assertTrue(d.success)

    def test_replayed_earlier_ids_are_not_new(self):
        servo = self.make(confirm_frames=4)
        self.evidence(servo, 0.0, 1)
        self.evidence(servo, 0.2, 2)
        d = self.evidence(servo, 0.4, 1)
        self.assertEqual(d.confirm_count, 2)
        self.assertAlmostEqual(d.confirmation_duration, 0.2)
        self.assert_zero(d)

    def test_noncontinuous_distance_evidence_clears(self):
        servo = self.make()
        self.evidence(servo, 0.0, 1)
        self.evidence(servo, 0.2, 2)
        bad = self.evidence(servo, 0.3, 3, distance=0.4)
        self.assertEqual(bad.confirm_count, 0)
        self.assertEqual(bad.confirmation_duration, 0.0)
        d = self.evidence(servo, 0.4, 4)
        self.assertEqual(d.confirm_count, 1)
        self.assertFalse(d.done)

    def test_noncontinuous_bearing_and_unknown_distance_clear(self):
        for bad in ({'bearing': 0.2}, {'distance': None}, {'seen': False}):
            with self.subTest(bad=bad):
                servo = self.make()
                self.evidence(servo, 0.0, 1)
                self.evidence(servo, 0.2, 2)
                d = self.evidence(servo, 0.3, 3, **bad)
                self.assertEqual(d.confirm_count, 0)
                self.assertEqual(d.confirmation_duration, 0.0)
                self.assertFalse(d.success)

    def test_even_duplicate_nonqualifying_evidence_clears(self):
        servo = self.make()
        self.evidence(servo, 0.0, 1)
        self.evidence(servo, 0.2, 2)
        d = self.evidence(servo, 0.3, 2, distance=0.4)
        self.assertEqual(d.confirm_count, 0)
        self.assert_zero(d)

    def test_too_close_is_failure_for_seen_unseen_and_memory(self):
        for seen in (True, False):
            for memory in (True, False):
                with self.subTest(seen=seen, memory=memory):
                    servo = self.make()
                    if memory:
                        self.evidence(servo, 0.0, 1, distance=0.5, fill_x=0.9)
                    d = self.evidence(servo, 0.1, 2, distance=0.239, seen=seen)
                    self.assertEqual(d.state, core.STATE_ABORT)
                    self.assertFalse(d.success)
                    self.assert_zero(d)

    def test_window_intersects_arrival_limits_and_settle_limits(self):
        servo = self.make(confirm_frames=1, confirm_min_seconds=0.0)
        d = self.evidence(servo, 0.0, 1, distance=0.245)
        self.assertFalse(d.done)
        self.assertEqual(d.confirm_count, 0)
        self.assert_zero(d)
        d = self.evidence(servo, 0.1, 2, distance=0.25)
        self.assertTrue(d.success)
        for distance in (0.27, 0.32):
            servo = self.make(arrive_min=0.27, arrive_max=0.32,
                              confirm_frames=1, confirm_min_seconds=0.0)
            self.assertTrue(self.evidence(servo, 0.0, 1, distance=distance).success)
        servo = self.make(arrive_max=0.32)
        d = self.evidence(servo, 0.0, 1, distance=0.33)
        self.assertEqual(d.confirm_count, 0)
        self.assertFalse(d.success)

    def test_near_memory_loss_only_waits_then_aborts_by_time(self):
        servo = self.make(loss_frames=1000, loss_frames_patience=1000,
                          near_memory_wait_seconds=0.6)
        self.evidence(servo, 0.0, 1, distance=0.5, fill_x=0.9)
        for now, visual in ((0.1, 2), (0.3, 3), (0.5, 4)):
            d = self.evidence(servo, now, visual, seen=False, distance=0.3)
            self.assertFalse(d.seen)
            self.assertFalse(d.success)
            self.assertEqual(d.confirm_count, 0)
            self.assert_zero(d)
        d = self.evidence(servo, 0.71, 5, seen=False)
        self.assertEqual(d.state, core.STATE_ABORT)
        self.assert_zero(d)

    def test_near_memory_duplicate_loss_also_has_short_deadline(self):
        servo = self.make(near_memory_wait_seconds=0.6)
        self.evidence(servo, 0.0, 1, distance=0.5, fill_x=0.9)
        self.evidence(servo, 0.1, 2, seen=False)
        d = self.evidence(servo, 0.71, 2, seen=False)
        self.assertEqual(d.state, core.STATE_ABORT)
        self.assert_zero(d)

    def test_unknown_distance_never_advances_or_docks(self):
        servo = self.make()
        for i in range(10):
            d = self.evidence(servo, i * 0.1, i, distance=None, bearing=0.3)
            self.assert_zero(d)
            self.assertFalse(d.success)
            self.assertEqual(d.confirm_count, 0)

    def test_terminal_states_latched_until_reset(self):
        for success in (True, False):
            servo = self.make(confirm_frames=1, confirm_min_seconds=0.0)
            final = self.evidence(servo, 0.0, 1, distance=0.3 if success else 0.1)
            for now, seen in ((0.1, False), (0.5, True), (100.0, False)):
                d = self.evidence(servo, now, now, seen=seen, distance=2.0)
                self.assertEqual(d.state, final.state)
                self.assertEqual(d.reason, final.reason)
                self.assertEqual(d.success, success)
                self.assertEqual(d.seen, seen)
                self.assertTrue(d.done)
                self.assert_zero(d)
            servo.reset(0.0)
            self.assertFalse(self.evidence(servo, 0.1, 1, distance=2.0).done)

    def test_nonfinite_inputs_fail_zero(self):
        for value in (float('nan'), float('inf'), -float('inf')):
            for field in ('now', 'bearing', 'laser_distance', 'fill_x'):
                with self.subTest(value=value, field=field):
                    servo = self.make()
                    args = dict(seen=True, bearing=0.0, laser_distance=0.3,
                                now=0.0, fill_x=0.5)
                    args[field] = value
                    d = servo.observe(**args)
                    self.assertEqual(d.state, core.STATE_ABORT)
                    self.assertFalse(d.success)
                    self.assert_zero(d)
                    self.assertTrue(math.isfinite(d.bearing))

    def test_stale_clears_and_times_out_without_rotating(self):
        servo = self.make()
        self.evidence(servo, 0.0, 1)
        self.evidence(servo, 0.2, 2)
        d = self.evidence(servo, 0.3, 3, observation_fresh=False)
        self.assertEqual(d.confirm_count, 0)
        self.assert_zero(d)
        d = self.evidence(servo, 2.21, 4, observation_fresh=False)
        self.assertEqual(d.state, core.STATE_ABORT)
        self.assert_zero(d)

    def test_target_switch_breaks_confirmation(self):
        servo = self.make()
        self.evidence(servo, 0.0, 1, target_id='A')
        self.evidence(servo, 0.2, 2, target_id='A')
        d = self.evidence(servo, 0.4, 3, target_id='B')
        self.assertEqual(d.confirm_count, 1)
        self.assertEqual(d.confirmation_duration, 0.0)
        self.assertFalse(d.success)

    def test_low_frequency_counts_real_frames_not_timer_ticks(self):
        servo = self.make()
        self.evidence(servo, 0.0, 1)
        for now in (0.1, 0.2, 0.4, 0.7):
            self.assertEqual(self.evidence(servo, now, 1).confirm_count, 1)
        d = self.evidence(servo, 0.8, 2)
        self.assertEqual(d.confirm_count, 2)
        self.assertFalse(d.done)
        for now in (0.9, 1.0, 1.2, 1.5):
            self.assertFalse(self.evidence(servo, now, 2).done)
        d = self.evidence(servo, 1.6, 3)
        self.assertTrue(d.success)
        self.assertAlmostEqual(d.confirmation_duration, 1.6)

    def test_confirmation_max_gap_resets_low_frequency_evidence(self):
        servo = self.make()
        self.evidence(servo, 0.0, 1)
        self.evidence(servo, 0.5, 2)
        d = self.evidence(servo, 1.71, 3)
        self.assertEqual(d.confirm_count, 1)
        self.assertEqual(d.confirmation_duration, 0.0)
        self.assertFalse(d.success)

    def test_fast_three_frames_are_insufficient(self):
        servo = self.make()
        for i in range(3):
            d = self.evidence(servo, i * 0.02, i)
            self.assertFalse(d.success)
        self.assertEqual(d.confirm_count, 3)
        self.assertAlmostEqual(d.confirmation_duration, 0.04)

    def test_loss_seconds_and_frames_are_both_effective(self):
        servo = self.make(loss_frames_patience=1000, loss_seconds=0.5)
        self.evidence(servo, 0.0, 1, seen=False, distance=2.0)
        d = self.evidence(servo, 0.6, 2, seen=False, distance=2.0)
        self.assertEqual(d.state, core.STATE_ABORT)
        servo = self.make(loss_frames_patience=2, loss_seconds=1000.0)
        self.evidence(servo, 0.0, 1, seen=False, distance=2.0)
        d = self.evidence(servo, 0.1, 2, seen=False, distance=2.0)
        self.assertEqual(d.state, core.STATE_ABORT)

    def test_single_supplied_id_also_deduplicates(self):
        for name in ('observation_id', 'scan_id'):
            with self.subTest(name=name):
                servo = self.make()
                servo.observe(True, 0.0, 0.3, now=0.0, **{name: 1})
                d = servo.observe(True, 0.0, 0.3, now=0.5, **{name: 1})
                self.assertEqual(d.confirm_count, 1)
                self.assertEqual(d.confirmation_duration, 0.0)
                self.assert_zero(d)

    def test_backward_time_is_zero_speed_failure(self):
        servo = self.make()
        self.evidence(servo, 0.5, 1)
        d = self.evidence(servo, 0.4, 2)
        self.assertEqual(d.state, core.STATE_ABORT)
        self.assert_zero(d)

    def test_old_signature_and_keyword_only_extensions(self):
        servo = self.make()
        d = servo.observe(True, 0.0, 0.3, 0.0, 0.2, False)
        self.assertEqual(d.confirm_count, 1)
        params = inspect.signature(servo.observe).parameters
        for name in ('observation_id', 'scan_id', 'observation_fresh', 'target_id'):
            self.assertEqual(params[name].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertEqual(params['observation_fresh'].default, True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
