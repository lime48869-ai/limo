import unittest
from unittest import mock
import numpy as np
from entry_policy import EntryMonitor
from test_alignment10813 import room_scan
from local_pose_seed import propose
import test_cmd_vel_safety_gate as gt
import test_workflow10811 as wf
import test_escape_seed10816 as fixtures


class Review(unittest.TestCase):
    def test_static_map_and_live_costmap_combination_expires(self):
        grid, scan, p = room_scan()
        m = EntryMonitor(); m.grid = grid; m.escape_grid = grid; m.map_received = 0.
        m.local = EntryMonitor(); m.local.escape_grid = grid; m.local.map_received = 100.
        m.local.pose = lambda *a: tuple(p[k] for k in ('x','y','yaw'))
        self.assertIsNotNone(m.escape_snapshot(100.,100.))
        self.assertIsNone(m.escape_snapshot(104.,104.))
        m.local.map_received = 104.
        m.grid = grid[:5]+([-1]*len(grid[5]),)
        self.assertTrue(np.all(m.escape_snapshot(104.,104.)[0][5] == -1))

    def test_local_peak_near_boundary_rejected(self):
        grid, scan, p = room_scan()
        result, detail = propose(grid, scan, (0.,0.,0.), dict(p,x=p['x']-.75))
        self.assertIsNone(result)
        self.assertIn('boundary',detail)

    def test_tick_exception_publishes_zero_and_clears_commands(self):
        g = gt.make_gate()
        g._cb(gt.tw(.1),{'source':'nav'})
        with mock.patch.object(g,'_make_out',side_effect=ImportError('geometry')):
            g._tick(None)
        self.assertEqual(g.pub.msgs[-1].linear.x,0.)
        self.assertTrue(all(v[0] is None for v in g.sources.values()))

    def test_caution_limits_all_auto_sources(self):
        g = gt.make_gate();gt.health(g,front_min=.45)
        for source in ('nav','explore','recovery'):
            self.assertEqual(g._make_out(source,gt.tw(.2))[0].linear.x,.08)
        gt.health(g,front_clear=False,front_min=.15)
        self.assertEqual(g._make_out('nav',gt.tw(.2))[0].linear.x,0.)

    def test_probe_does_not_modify_budget(self):
        case = fixtures.EscapeGate();case.setUp();g=case.g
        before = g._map_escape_anchor,g._map_escape_last,g._map_escape_used
        for w in (0.,-.12,.12):g._map_escape_permits('recovery',-.04,w)
        self.assertEqual(before,(g._map_escape_anchor,g._map_escape_last,g._map_escape_used))


class ServoReview(unittest.TestCase):
    setUp = wf.WorkflowTests.setUp

    def test_servo_block_feedback_stops_and_calls_recovery(self):
        n=self.n
        n._cancelled=lambda:False
        n._retreat_advice.receive('{"allowed":false,"wz":0,"blocked_source":"nav","blocked_for":1.1}',self.now)
        with mock.patch.object(n,'_recover_obstacle',return_value=True) as recovery:
            ok, reason=n._visual_servo_dock('refrigerator',['refrigerator'])
        self.assertFalse(ok);self.assertIn('拦截',reason);recovery.assert_called_once()
        self.assertEqual(n.cmd_vel_pub.msgs[-1].linear.x,0.)

if __name__=='__main__':unittest.main()
