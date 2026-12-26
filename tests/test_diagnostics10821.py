import unittest
from unittest import mock
import numpy as np
import test_cruise_v108 as ct
from object_approach import approach_goals

class Diagnostics(unittest.TestCase):
    def test_empty_and_blocked_start_distinguished(self):
        d={}
        self.assertEqual(approach_goals(None,{},(1.,1.),diagnostics=d),[])
        self.assertEqual(d['reason'],'invalid_grid')
        a=np.zeros((60,80),dtype=int)
        a[20,20]=100
        self.assertEqual(approach_goals(ct.grid(a),{'x':1.,'y':1.},(2.,1.),diagnostics=d),[])
        self.assertEqual(d['reason'],'start_clearance_blocked')
        self.assertEqual(d['start_occupancy'],100)
        approach_goals(ct.grid(a),{'x':-1.,'y':1.},(2.,1.),diagnostics=d)
        self.assertEqual(d['reason'],'pose_outside_map')

    def test_disconnected_target_and_success_report(self):
        d={};a=np.zeros((80,160),dtype=int);a[:,40]=100
        approach_goals(ct.grid(a),{'x':1.,'y':1.},(6.,1.),diagnostics=d)
        self.assertEqual(d['reason'],'no_reachable_target_ring')
        goals=approach_goals(ct.grid(a),{'x':1.,'y':1.},(1.5,2.),diagnostics=d)
        self.assertTrue(goals);self.assertEqual(d['reason'],'ok')

    def test_invalid_sensor_spin_stops_early_without_motion(self):
        n=ct.tcp.TcpControlServer();now=[100.]
        n._health={'healthy':False,'reason':'stale scan'}
        n._permit_stopped=False;n._cancelled=lambda:False
        n._wait_cancel=lambda dt: now.__setitem__(0,now[0]+dt)
        with mock.patch.object(ct.tcp.time,'monotonic',side_effect=lambda:now[0]):
            n._spin_once()
        self.assertLess(now[0],103.)
        self.assertIn('stale scan',n._reloc_sensor_failure)
        self.assertTrue(all(m.angular.z==0 for m in n.cmd_vel_pub.msgs))

if __name__=='__main__':unittest.main()
