import unittest
from types import SimpleNamespace as NS
from unittest import mock
import numpy as np
import test_safety_reliability_v107 as ft


class ReturnTests(unittest.TestCase):
    def setUp(self):
        ft.Clock.now = 100.
        self.n = ft.make_frontier()
        n = self.n
        n.map = np.zeros((60, 80), dtype=int)
        n.map_info = NS(width=80, height=60, resolution=.05,
                        origin=NS(position=NS(x=0., y=0.)))
        n.get_pose = lambda: (2., 1., 0.)
        n._remember_traversed_pose((.8, 1., 0.))
        n._remember_traversed_pose((1.4, 1., 0.))
        n._remember_traversed_pose((2., 1., 0.))

    def test_returns_to_previous_free_space_despite_current_inflation(self):
        n = self.n
        n.map[20, 42] = 100  # corner 0.1m from present centre
        cand = n._return_to_traversed_goal(n.get_pose())
        self.assertEqual(cand['kind'], 'return')
        self.assertAlmostEqual(cand['wx'], 1.4)
        next_cand = n._return_to_traversed_goal(n.get_pose())
        self.assertAlmostEqual(next_cand['wx'], .8)
        self.assertIsNone(n._return_to_traversed_goal(n.get_pose()))
        ft.Clock.now += 61
        self.assertIsNotNone(n._return_to_traversed_goal(n.get_pose()))

    def test_changed_map_obstacle_invalidates_old_destination(self):
        n = self.n
        n.map[16:25, 10:34] = 100
        self.assertIsNone(n._return_to_traversed_goal(n.get_pose()))

    def test_exhausted_budget_step_sends_return_goal(self):
        n = self.n
        n.state = n.ST_EXPLORING
        n.breakout_count = n.breakout_max_attempts
        n.rescan_done = True
        n._select_frontier = lambda p: None
        n._coverage_goal = lambda p: None
        with mock.patch.object(n, '_send_goal', return_value=True) as send:
            n.step()
        self.assertEqual(send.call_count, 1)
        self.assertEqual(send.call_args[0][0]['kind'], 'return')
        self.assertEqual(n.breakout_count, n.breakout_max_attempts)

    def test_no_exit_retries_after_interval_and_respects_cancel(self):
        n = self.n
        n._breadcrumbs = []
        n._recover_obstacle = mock.Mock(return_value=False)
        self.assertFalse(n._retry_without_frontier(n.get_pose()))
        self.assertFalse(n._retry_without_frontier(n.get_pose()))
        self.assertEqual(n._recover_obstacle.call_count, 1)
        ft.Clock.now += 11
        n._retry_without_frontier(n.get_pose())
        self.assertEqual(n._recover_obstacle.call_count, 2)
        n.cancel_event.set()
        ft.Clock.now += 11
        n._retry_without_frontier(n.get_pose())
        self.assertEqual(n._recover_obstacle.call_count, 2)

    def test_finished_coverage_does_not_start_endless_return_goals(self):
        n = self.n
        n.state = n.ST_EXPLORING
        n.breakout_count = n.breakout_max_attempts
        n.rescan_done = True
        n._select_frontier = lambda p: None
        n._coverage_goal = lambda p: None
        n._coverage.required = {(0, 0)}
        n._coverage.counts = {(0, 0): 2}
        with mock.patch.object(n, '_retry_without_frontier') as retry, \
             mock.patch.object(n, '_update_completion_tracking', return_value=None) as finish:
            n.step()
            retry.assert_not_called()
            finish.assert_called_once()

    def test_reset_forgets_old_run_and_cancel_during_recovery_sends_nothing(self):
        n = self.n
        n._return_cooldowns = [(1., 1., 200.)]
        n._reset_run()
        self.assertEqual(n._breadcrumbs, [])
        self.assertEqual(n._return_cooldowns, [])
        def recover():
            n.cancel_event.set()
            return True
        n._recover_obstacle = recover
        with mock.patch.object(n, '_send_goal') as send:
            self.assertFalse(n._retry_without_frontier(n.get_pose()))
            send.assert_not_called()


if __name__ == '__main__':
    unittest.main()
