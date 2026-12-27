#!/usr/bin/env python3
"""v10.8.35 regression tests: odom-stamp ForwardContactGuard, detect_interval=1,
and bounded mid-task self-relocalization for patrol and ObjectNav kidnap recovery."""
import os
import sys
import unittest
from unittest import mock

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.normpath(os.path.join(_TESTS_DIR, '..', 'src'))
for _p in (_TESTS_DIR, _SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import test_cruise_v108 as ct
from motion_watchdog import ForwardContactGuard


class TestWatchdogAndRelocV10835(unittest.TestCase):
    def test_contact_guard_low_rtf_odom_stamp_no_false_trigger(self):
        """Under simulated RTF=0.45, clean forward motion must not false-trigger."""
        guard = ForwardContactGuard()
        x = 0.0
        sim_t = 10.0
        for tick in range(40):
            wall_now = 100.0 + tick * 0.05
            # Only advance physics every 2 ticks (~0.45 RTF), matching dx to sim_dt
            if tick % 2 == 1:
                sim_dt = 0.045
                sim_t += sim_dt
                x += 0.12 * sim_dt * 0.90  # 90% of physical commanded distance
            res = guard.check(0.12, (x, 0.0, 0.0, wall_now), None, wall_now,
                              odom_stamp=sim_t)
            self.assertEqual(res, '')
        self.assertIsNone(guard.block_pose)
        self.assertEqual(guard.reason, '')

    def test_contact_guard_real_block_still_triggers_with_odom_stamp(self):
        """Genuine physical stall must still latch forward_response_low quickly."""
        guard = ForwardContactGuard()
        sim_t = 10.0
        for tick in range(30):
            wall_now = 100.0 + tick * 0.05
            sim_t += 0.04
            guard.check(0.12, (0.0, 0.0, 0.0, wall_now), None, wall_now,
                        odom_stamp=sim_t)
        self.assertEqual(guard.reason, 'forward_response_low')
        self.assertIsNotNone(guard.block_pose)

    def test_contact_guard_retreat_unlock_tolerates_brief_odom_gap(self):
        """A transient 0.7s odom gap during verified reverse retreat does not wipe block_pose."""
        guard = ForwardContactGuard()
        for tick in range(25):
            t = tick * 0.05
            guard.check(0.10, (0.0, 0.0, 0.0, t), None, t)
        self.assertEqual(guard.reason, 'forward_response_low')
        # Continuous reverse across a 0.7s jitter gap (small <=0.10m step)
        guard.check(0.0, (-0.03, 0.0, 0.0, 1.90), None, 1.90)
        self.assertIsNotNone(guard.block_pose)
        guard.check(0.0, (-0.07, 0.0, 0.0, 2.00), None, 2.00)
        self.assertIsNone(guard.block_pose)
        self.assertEqual(guard.reason, '')

    def test_runtime_tuning_aggressive_uses_interval_1(self):
        payload = ct.tcp.runtime_tuning_payload(True)
        self.assertEqual(payload['detect_interval'], 1)
        self.assertLessEqual(payload['conf_coco'], 0.45)

    def test_navigate_object_region_recovers_from_midnav_reloc_needed(self):
        n = ct.tcp.TcpControlServer()
        n.localization = 'amcl'
        n.reloc_mode = 'global'
        n.reloc_spin_enabled = True
        n.nav_goal_timeout = 30.0
        n._cancelled = lambda: False
        n._health_ok = lambda: True
        n._pose_fresh = lambda: True
        n._cancel_goals = mock.Mock()
        n._publish_zero_vel = mock.Mock()
        n._clear_costmaps = mock.Mock()
        n._relocalize_spin = mock.Mock(return_value=(True, 'reloc_ok'))

        calls = {'goals': 0, 'send': 0}
        def fake_goals(*a, **k):
            calls['goals'] += 1
            return [(1.0, 0.0, 0.0)] if calls['goals'] == 1 else [(2.0, 0.0, 0.0)]
        def fake_send(gx, gy, yaw, cats, timeout=None):
            calls['send'] += 1
            if calls['send'] == 1:
                return 'RELOC_NEEDED', '疑似绑架'
            return 'ARRIVED', 'arrived'

        n._object_approach_goals = fake_goals
        n._send_coarse_goal_and_wait = fake_send
        status, msg = n._navigate_object_region(3.0, 0.0, {}, ['refrigerator'])
        self.assertEqual(status, 'ARRIVED')
        self.assertEqual(calls['goals'], 2)
        n._relocalize_spin.assert_called_once()

    def test_try_midtask_relocalize_refuses_when_health_bad(self):
        n = ct.tcp.TcpControlServer()
        n.localization = 'amcl'
        n.reloc_mode = 'global'
        n.reloc_spin_enabled = True
        n._cancelled = lambda: False
        n._health_ok = lambda: False
        n._relocalize_spin = mock.Mock(return_value=(True, 'ok'))
        ok, _ = n._try_midtask_relocalize('patrol')
        self.assertFalse(ok)
        n._relocalize_spin.assert_not_called()


if __name__ == '__main__':
    unittest.main()
