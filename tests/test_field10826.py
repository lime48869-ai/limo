"""Forward motion and furniture docking regressions from the Nov 21 run."""
import math
import unittest
from unittest import mock
from types import SimpleNamespace as NS

import test_cruise_v108 as ct
import test_cmd_vel_safety_gate as gt
from motion_watchdog import ForwardContactGuard


class FieldTests(unittest.TestCase):
    def test_partial_motion_does_not_reset_contact_or_retry_forward(self):
        guard = ForwardContactGuard()
        for tick in range(21):
            now = tick*.05
            guard.check(.10, (.04*now, 0., 0., now), None, now)
        self.assertEqual(guard.reason, 'forward_response_low')
        self.assertFalse(guard.check(0., (.04, 0., 0., 2.), None, 2.))
        self.assertTrue(guard.check(.1, (.04, 0., 0., 2.1), None, 2.1))
        self.assertFalse(guard.check(.1, (-.06, 0., 0., 2.2), None, 2.2))

    def test_moving_object_and_static_wall_under_normal_wheel_speed(self):
        for obstacle, expected in [('moving', True), ('wall', False), ('old_scan', False)]:
            guard = ForwardContactGuard()
            for tick in range(21):
                t = tick*.05
                distance = .31-.1*t if obstacle == 'wall' else .31
                guard.check(.1, (.1*t, 0., 0., t), distance, t,
                            0. if obstacle == 'old_scan' else t)
            self.assertEqual(bool(guard.reason), expected, obstacle)

    def test_configured_contact_input_and_stale_switch_prevent_forward(self):
        gt.Clock.now = 100.
        gate = gt.make_gate()
        gate.bumper_topic = '/bumper'
        gate.swept_retreat.update(0.,0.,0.,gt.Clock.now)
        self.assertEqual(gt.send(gate,'explore',.06).linear.x, 0.)
        gate._bumper_cb(NS(data=False))
        self.assertGreater(gt.send(gate,'explore',.06).linear.x, 0.)
        gate._bumper_cb(NS(data=True))
        self.assertEqual(gt.send(gate,'explore',.06).linear.x, 0.)
        gate._bumper_cb(NS(data=False))
        self.assertEqual(gt.send(gate,'explore',.06).linear.x, 0.)

    def test_heading_compensates_image_latency_across_wrap(self):
        n = ct.tcp.TcpControlServer()
        n._heading_samples = ((10.,3.), (11.,-3.))
        n._ros_seconds = lambda:11.
        self.assertAlmostEqual(n._heading_change(10.01),2*math.pi-6.)
        self.assertEqual(n._heading_change(8.),0.)

    def test_intervening_object_cannot_satisfy_wider_fridge_standoff(self):
        n=ct.tcp.TcpControlServer()
        n._dock_map_target=(1.6,0.)
        n.robot_pose=dict(x=0., y=0., yaw=0.)
        n._pose_fresh=lambda:True
        n._health_ok=lambda:True
        t=[0.]
        n._cancelled=lambda:t[0]>9.
        n._wait_cancel=lambda dt:t.__setitem__(0,t[0]+dt)
        def parse(*args):
            n._parsed_observation=dict(capture=t[0],id=t[0],target_id=1,det_age=0.)
            return True,0.,.5,False
        n._parse_latest_frame=parse
        n._paired_target_ranges=lambda *args:(.68,t[0],.68,.01,.08)
        with mock.patch.object(ct.tcp.time,'monotonic',side_effect=lambda:t[0]):
            self.assertFalse(n._visual_servo_dock('冰箱',['refrigerator'])[0])
        self.assertTrue(all(m.linear.x==0 and m.angular.z==0 for m in n.cmd_vel_pub.msgs))

    def test_bridge_docks_on_recorded_fridge_frames(self):
        # time relative to 1795242731, signed bearing, paired and live ranges,
        # frame id, scan id, image age. Duplicate IDs may not confirm twice.
        trace = [
            (.907797,-.106901,.695250,.697250,21231,7805,.741),
            (1.489774,-.106901,.695250,.691750,21231,7805,1.321),
            (2.093730,-.099266,.696250,.684250,21251,7811,1.255),
            (2.645112,-.098311,.690250,.682250,21271,7816,1.129)]
        n = ct.tcp.TcpControlServer()
        i=[0]
        n._health_ok=lambda:True
        n._cancelled=lambda:i[0]>=len(trace)
        def row():return trace[min(i[0],len(trace)-1)]
        def parse(*args):
            _,b,_,_,frame,_,age=row()
            n._parsed_observation=dict(capture=row()[0]-age,id=frame,target_id=2,det_age=age)
            return True,b,.5,False
        n._parse_latest_frame=parse
        n._paired_target_ranges=lambda *args:(row()[2],row()[5],row()[3],.02,.08)
        n._wait_cancel=lambda dt:i.__setitem__(0,i[0]+1)
        with mock.patch.object(ct.tcp.time,'monotonic',side_effect=lambda:row()[0]):
            ok,detail=n._visual_servo_dock('冰箱',['refrigerator'])
        self.assertTrue(ok,detail)
        self.assertEqual(i[0],3)
        self.assertTrue(all(m.linear.x==0 and m.angular.z==0 for m in n.cmd_vel_pub.msgs))

if __name__=='__main__':
    unittest.main()
