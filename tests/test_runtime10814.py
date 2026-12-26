import math
import unittest
from types import SimpleNamespace as NS
from unittest import mock
import test_workflow10811 as wf
from test_alignment10813 import room_scan
import test_cmd_vel_safety_gate as gt
import test_safety_reliability_v107 as ft
from task_progress import recover, RetreatAdvice
from swept_retreat import SweptRetreat


class SubscribedLocalization(unittest.TestCase):
    setUp = wf.WorkflowTests.setUp
    msg = wf.WorkflowTests.msg

    def test_amcl_constructor_subscribes_tf_and_static_and_stationary_gate_succeeds(self):
        callbacks = {}
        def subscribe(topic, typ, callback, **kw):
            callbacks[topic] = callback
        tcp = wf.ct.tcp
        with mock.patch.object(tcp, 'TFMessage', object), \
             mock.patch.object(tcp.rospy, 'Subscriber', side_effect=subscribe):
            n = tcp.TcpControlServer()
        self.assertEqual(n.localization, 'amcl')
        self.assertIn('/tf', callbacks)
        self.assertIn('/tf_static', callbacks)
        n._ros_seconds = lambda: self.now
        grid, scan, pose = room_scan()
        n._latest_grid = grid
        scan.header.frame_id = 'laser_link'
        def transform(parent, child, x, y, yaw, stamp):
            return NS(header=NS(frame_id=parent, stamp=NS(to_sec=lambda:stamp)),
                      child_frame_id=child, transform=NS(translation=NS(x=x,y=y,z=0.),
                          rotation=NS(x=0.,y=0.,z=math.sin(yaw/2),w=math.cos(yaw/2))))
        callbacks['/tf_static'](NS(transforms=[transform('/base_link','/laser_link',0.,0.,0.,0.)]))
        callbacks['/amcl_pose'](self.msg(**pose))
        # Reproduce stopping after the spin: AMCL pose is >1.5s old, but
        # AMCL still broadcasts its map->odom transform for new scans.
        self.now += 4.
        def feed(dt):
            self.now += dt
            callbacks['/tf'](NS(transforms=[
                transform('/map','/odom',pose['x'],pose['y'],pose['yaw'],self.now+1.),
                transform('/odom','/base_link',0.,0.,0.,self.now)]))
            scan.header.stamp = NS(to_sec=lambda stamp=self.now:stamp)
            callbacks['/scan'](scan)
        feed(.01)
        n._wait_cancel = feed
        self.assertTrue(n._confirm_scan_alignment()[0])
        self.assertAlmostEqual(n.robot_pose['x'], pose['x'])
        self.now += 2.
        self.assertFalse(n._pose_fresh())  # no TF/scan arrival must expire

    def test_missing_pose_diagnostic_identifies_missing_tf(self):
        self.assertIn('odom=missing', self.n._localization_diagnostic())
        self.assertIn('base_link=missing', self.n._localization_diagnostic())


odom = gt.wheel_pose


class RetreatRuntime(unittest.TestCase):
    def feed_curve(self, gate):
        curvature = .405
        for i in range(101):
            distance = i*.002
            a = distance*curvature
            x, y = math.sin(a)/curvature, (1.-math.cos(a))/curvature
            gt.Clock.now = 100.+i*.05
            gate._trail_cb(odom(x,y,a,gt.Clock.now))
        return [x,y,a]

    def test_curved_travel_real_gate_can_retreat_then_turn(self):
        gt.Clock.now=100.
        g=gt.make_gate();g.auto_back=.04
        p=self.feed_curve(g)
        self.assertFalse(g.retreat_trail.permits(gt.Clock.now))
        self.assertTrue(g.swept_retreat.permits(gt.Clock.now))
        start=p[:];vel=[0.,0.];advice=RetreatAdvice();received=[0]
        def wait(dt):
            gt.Clock.now+=dt
            p[0]+=vel[0]*dt*math.cos(p[2]);p[1]+=vel[0]*dt*math.sin(p[2]);p[2]+=vel[1]*dt
            g._trail_cb(odom(*p,gt.Clock.now))
            distance=math.hypot(p[0]-start[0],p[1]-start[1])
            gt.health(g,front_clear=False,spin_clear=distance>.025)
            g._tick(None)
            if len(g.retreat_pub.msgs)>received[0]:
                received[0]=len(g.retreat_pub.msgs)
                advice.receive(g.retreat_pub.msgs[-1].data,gt.Clock.now)
        wait(.05)
        def publish(v,w):
            out=gt.send(g,'explore',v,w)
            vel[:]=out.linear.x,out.angular.z
        logs=[]
        self.assertTrue(recover(lambda:False,lambda:advice.merge(g.health,gt.Clock.now),lambda:tuple(p),publish,wait,
            clock=lambda:gt.Clock.now,report=lambda *a:logs.append(a)), str((p,start,logs,g.swept_retreat.budget)))
        self.assertGreater(logs[0][1],.025)
        self.assertGreater(p[2]-start[2],.75)
        self.assertEqual(vel,[0.,0.])

    def test_no_history_expired_stop_and_untraversed_heading_remain_blocked(self):
        gt.Clock.now=100.;g=gt.make_gate();g.auto_back=.04
        self.assertEqual(gt.send(g,'explore',-.04).linear.x,0.)
        p=self.feed_curve(g)
        # Measured slow in-place turn does not create a new backward route.
        for i in range(1,81):
            gt.Clock.now+=.05
            g._trail_cb(odom(p[0],p[1],p[2]+i*math.pi/160,gt.Clock.now))
        self.assertFalse(g.swept_retreat.permits(gt.Clock.now))
        gt.permit(g,'stop',2)
        self.assertEqual(g.swept_retreat.poses,[])
        self.assertFalse(g.swept_retreat.permits(gt.Clock.now))

    def test_stationary_noise_no_renewal_and_odom_discontinuity_clear(self):
        t=SweptRetreat()
        for i in range(51):t.update(i*.002,0.,0.,i*.05)
        for i in range(1,701):t.update(.1+(i%2)*.0001,0.,0.,2.5+i*.05)
        self.assertFalse(t.permits(37.5))
        t.update(2.,0.,0.,37.55)
        self.assertEqual(t.budget,0.)

    def test_near_front_does_not_cancel_available_planner_turn(self):
        ft.Clock.now=100.;n=ft.make_frontier();n.get_pose=lambda:(0.,0.,0.)
        n.active_goal=True;n.goal_world=(1.,0.,0.);n.goal_kind='frontier'
        msg=ft.String('{"healthy":true,"front_clear":false,"rear_clear":false,"spin_clear":true,"mode":"normal"}')
        with mock.patch.object(n,'_recover_obstacle',return_value=True) as recovery:
            n._safety_health_cb(msg);ft.Clock.now=100.7;n._safety_health_cb(msg)
            n._poll_goal()
            recovery.assert_not_called()
            self.assertTrue(n.active_goal)

    def test_stale_advice_cannot_invent_a_turn(self):
        advice=RetreatAdvice()
        advice.receive('{"allowed":true,"wz":-0.05}',100.)
        self.assertEqual(advice.merge({'healthy':True},100.1)['retreat_wz'],-.05)
        self.assertEqual(advice.merge({'healthy':True},100.4)['retreat_wz'],0.)
        advice.receive('{"allowed":true,"wz":99}',100.5)
        self.assertEqual(advice.merge({'healthy':True},100.5)['retreat_wz'],0.)

    def test_expired_reverse_arc_does_not_leave_an_unauthorized_spin(self):
        gt.Clock.now=100.;g=gt.make_gate();g.auto_back=.04
        gt.health(g,front_clear=False,spin_clear=False)
        with mock.patch.object(g.swept_retreat,'permits',side_effect=[True,False]):
            output, _ = g._make_out('explore',gt.tw(-.04,-.02))
        self.assertEqual((output.linear.x,output.angular.z),(0.,0.))

    def test_repeated_failed_goals_do_not_reset_raw_odom_stuck_timer(self):
        ft.Clock.now=100.;n=ft.make_frontier()
        n._odom_cb(odom(0.,0.,0.,ft.Clock.now))
        self.assertFalse(n._recovery_stalled())
        for i in range(1,6):
            ft.Clock.now=100.+i*25.
            n._recovery_calls+=1
            n._odom_cb(odom(.002*(i%2),0.,i*.2,ft.Clock.now))
            stuck=n._recovery_stalled()
        self.assertTrue(stuck)
        ft.Clock.now += .05
        n._odom_cb(odom(.2,0.,1.,ft.Clock.now))
        self.assertFalse(n._recovery_stalled())
        n._reset_run()
        self.assertIsNone(n._stuck_since)

    def test_stuck_save_is_partial_and_deduplicated(self):
        n=wf.ct.tcp.TcpControlServer()
        n.mapping_proc = object()
        with mock.patch.object(n,'_stop_mapping') as stop:
            n._fail_mapping('FAILED_STUCK');n._fail_mapping('FAILED_STUCK')
            stop.assert_called_once()
            self.assertTrue(stop.call_args.kwargs['save'])
            self.assertIn('部分地图',stop.call_args.kwargs['partial_reason'])


if __name__=='__main__':unittest.main()
