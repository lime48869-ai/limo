import math
import unittest
from unittest import mock
from types import SimpleNamespace as NS
import numpy as np
import test_cmd_vel_safety_gate as gt
from motion_watchdog import CommandProgress, PassageMemory
from entry_policy import forward_policy, EntryMonitor
from swept_retreat import SweptRetreat
from task_progress import RetreatAdvice, recover


class MotionTests(unittest.TestCase):
    def run_monitor(self, pose, command=(.04, 0.), output=None):
        m = CommandProgress()
        result = False
        for i in range(81):
            t = i*.05
            result = m.check('explore', command, command if output is None else output,
                             tuple(pose(t))+(t,), t)
        return m, result

    def test_forward_stall_and_latch(self):
        m, result = self.run_monitor(lambda t: (0., 0., 0.))
        self.assertTrue(result)
        self.assertTrue(m.check('explore', (.04, 0.), (0., 0.), (0., 0., 0., 4.1), 4.1))

    def test_yaw_cannot_hide_forward_stall(self):
        self.assertTrue(self.run_monitor(lambda t: (0., 0., .1*t), (.04, .1))[1])

    def test_real_slow_translation_and_rotation(self):
        self.assertFalse(self.run_monitor(lambda t: (.025*t, 0., 0.))[1])
        self.assertFalse(self.run_monitor(lambda t: (0., 0., .1*t), (0., .1))[1])
        self.assertTrue(self.run_monitor(lambda t: (0., 0., 0.), (0., .1))[1])

    def test_jitter_is_not_progress(self):
        self.assertTrue(self.run_monitor(lambda t: (.002*math.sin(t*40), 0., 0.))[1])

    def test_already_blocked_output_not_physical_stall(self):
        self.assertFalse(self.run_monitor(lambda t: (0., 0., 0.), output=(0., 0.))[1])

    def test_stale_and_jump_not_collision(self):
        m = CommandProgress()
        for i in range(100):
            self.assertFalse(m.check('nav', (.1, 0.), (.1, 0.), (0., 0., 0., 0.), i*.05))
        self.assertFalse(self.run_monitor(lambda t: (math.floor(t), 0., 0.))[1])

    def test_recovery_and_manual_not_latched(self):
        for source in ('recovery', 'manual'):
            m, _ = self.run_monitor(lambda t: (0., 0., 0.))
            self.assertFalse(m.check(source, (-.04, 0.), (-.04, 0.), (0., 0., 0., 4.1), 4.1))

    def test_zero_clears_latch_after_dwell(self):
        m, _ = self.run_monitor(lambda t: (0., 0., 0.))
        m.check('explore', (0., 0.), (0., 0.), (0., 0., 0., 4.1), 4.1)
        self.assertTrue(m.latched)
        m.check('explore', (0., 0.), (0., 0.), (0., 0., 0., 4.8), 4.8)
        self.assertFalse(m.latched)

    def test_real_gate_and_consumer_receive_stall(self):
        gt.Clock.now = 100.; g = gt.make_gate(); g.auto_back = .04
        advice = RetreatAdvice()
        for i in range(85):
            gt.Clock.now = 100.+i*.05
            gt.health(g)
            msg = NS(header=NS(stamp=gt.Stamp.now(), frame_id='odom'), child_frame_id='base_link', pose=NS(pose=NS(
                position=NS(x=0., y=0.), orientation=NS(x=0., y=0., z=0., w=1.))))
            g._trail_cb(msg)
            out = gt.send(g, 'explore', .1)
        self.assertEqual(out.linear.x, 0.)
        advice.receive(g.retreat_pub.msgs[-1].data, gt.Clock.now)
        self.assertTrue(advice.blocked('explore', gt.Clock.now))
        self.assertIn('odom_stall', advice.value['blocked_reason'])
        self.assertLess(gt.send(g, 'manual', -.04).linear.x, 0.)

    def test_rotated_narrow_corridors(self):
        res = .01; yy, xx = np.indices((180, 180))
        x = (xx+.5)*res-.9; y = (yy+.5)*res-.9
        for degrees in (0, 12, 22.5, 37, 67, 90, 137):
            a = math.radians(degrees)
            cross = -x*math.sin(a)+y*math.cos(a)
            for width, expected in ((.37, 'blocked'), (.45, 'cautious'), (.60, 'normal')):
                cells = np.where(abs(cross) >= width/2., 100, 0)
                grid = (180, 180, res, -.9, -.9, cells.ravel())
                self.assertEqual(forward_policy(grid, (0., 0., a))[0], expected, (degrees, width))

    def test_unknown_is_not_invented_wall(self):
        cells = np.full((100, 100), -1, dtype=int); cells[40:60] = 0
        decision, width = forward_policy((100, 100, .02, -1., -1., cells.ravel()), (0., 0., 0.))
        self.assertEqual(decision, 'normal'); self.assertTrue(math.isinf(width))

    def test_cautious_output_turn_limit_and_entry_memory(self):
        gt.Clock.now = 100.; g = gt.make_gate(); g.require_entry_policy = True
        g.swept_retreat.last = (1., 2., .4, 100.)
        g.entry_monitor.evaluate = lambda *args: ('cautious', .45)
        out, _ = g._make_out('nav', gt.tw(.2, .6))
        self.assertEqual((out.linear.x, out.angular.z), (.04, .12))
        self.assertEqual(g.passage.entry, (1., 2., .4))
        g.entry_monitor.evaluate = lambda *args: ('blocked', .35)
        out, _ = g._make_out('nav', gt.tw(.2, .6))
        self.assertEqual((out.linear.x, out.angular.z), (0., 0.))

    def test_memory_hysteresis_and_return(self):
        p = PassageMemory()
        for i in range(21):
            p.observe('cautious', (i*.01, 0., 0., i*.1), i*.1)
        self.assertEqual(p.entry, (0., 0., 0.))
        self.assertGreater(len(p.path), 5)
        p.observe('normal', (.20, 0., 0., 2.1), 2.1)
        self.assertIsNotNone(p.entry)
        for i in range(1, 28):
            p.observe('normal', (.20-i*.01, 0., 0., 2.1+i*.1), 2.1+i*.1)
        self.assertTrue(p.complete_reverse((-.07, 0., 0., 4.8)))
        self.assertIsNone(p.entry)

    def test_reverse_permission_checks_final_capped_curvature(self):
        gt.Clock.now = 100.; g = gt.make_gate(); g.auto_back = .04
        g.swept_retreat.last = (0., 0., 0., 100.)
        g.passage.observe('cautious', g.swept_retreat.last, 100.)
        g.swept_retreat.permits = mock.Mock(return_value=True)
        out, _ = g._make_out('nav', gt.tw(-.04, .3))
        self.assertEqual((out.linear.x, out.angular.z), (-.04, .12))
        self.assertTrue(g.swept_retreat.permits.called)
        self.assertTrue(all(call.args[-1] == .12 for call in g.swept_retreat.permits.call_args_list))

    def test_swept_credit_only_earned_by_measured_travel(self):
        s = SweptRetreat(); s.narrow_mode(True)
        for i in range(51):s.update(.01*i, 0., 0., .1*i)
        self.assertAlmostEqual(s.budget, .40)
        self.assertTrue(s.permits(5., -.04, 0.))
        for i in range(1, 41):s.update(.5-.01*i, 0., 0., 5.+.1*i)
        self.assertLess(s.budget, .005)
        self.assertFalse(s.permits(9., -.04, 0.))

    def test_narrow_recovery_backtracks_and_does_not_spin_inside(self):
        state = {'t': 0., 'x': .30, 'v': 0.}; commands = []
        def publish(v, w):state['v'] = v; commands.append((v, w))
        def wait(dt):state['t'] += dt; state['x'] += state['v']*dt
        health = lambda: {'healthy': True, 'spin_clear': True, 'narrow_active': True, 'retreat_distance': .30}
        ok = recover(lambda: False, health, lambda: (state['x'], 0., 0.), publish, wait, lambda: state['t'])
        self.assertTrue(ok); self.assertLess(state['x'], .01)
        self.assertFalse(any(w != 0. for v, w in commands))
        self.assertEqual(commands[-1], (0., 0.))

    def test_failed_reverse_is_bounded(self):
        state = {'t': 0.}; commands = []
        def wait(dt):state['t'] += dt
        result = recover(lambda: False, lambda: {'healthy': True, 'spin_clear': True, 'narrow_active': True,
                         'retreat_distance': .4}, lambda: (0., 0., 0.), lambda v, w: commands.append((v,w)),
                         wait, lambda: state['t'])
        self.assertFalse(result); self.assertLess(state['t'], 2.)
        self.assertEqual(commands[-1], (0., 0.))


if __name__ == '__main__':unittest.main()
