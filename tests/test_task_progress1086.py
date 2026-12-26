import unittest
import math
from unittest import mock
from task_progress import Coverage, recover
from retreat_trail import RetreatTrail

class ProgressTests(unittest.TestCase):
    def test_stationary_jitter_and_reentry(self):
        c=Coverage();c.register([.1,.6],[.1,.1])
        for _ in range(100):c.observe(.1,.1)
        self.assertEqual(c.counts[(0,0)],1)
        for x in (.45,.51,.49,.51,.49):c.observe(x,.1)
        self.assertEqual(c.counts[(0,0)],1)
        self.assertFalse(c.stats()['complete'])

    def test_two_independent_laps_and_map_expansion(self):
        c=Coverage();c.register([.1,.6,1.1],[.1,.1,.1])
        for x in (.1,.4,.7,1.,1.3,1.,.7,.4,.1,.4,.7,1.,1.3):c.observe(x,.1)
        self.assertTrue(c.stats()['complete'])
        c.register([2.1],[.1]);self.assertFalse(c.stats()['complete'])
        c.observe(200.,100.);self.assertFalse(c.stats()['complete'])

    def test_planner_completes_two_laps_from_pose_evidence(self):
        import numpy as np
        from cruise_planner import CruisePlanner
        a=np.full((30,30),100);a[1:-1,1:-1]=0
        grid=(30,30,.05,0.,0.,a.ravel().tolist())
        c=Coverage();pose={'x':.75,'y':.75,'yaw':0.};planner=CruisePlanner()
        for _ in range(160):
            c.observe(pose['x'],pose['y'])
            goal,_=planner.next_point(grid,pose,coverage=c)
            if goal is None:break
            dx,dy=goal['x']-pose['x'],goal['y']-pose['y']
            n=max(1,int(math.ceil(math.hypot(dx,dy)/.05)))
            x,y=pose['x'],pose['y']
            for i in range(1,n+1):c.observe(x+dx*i/n,y+dy*i/n)
            pose.update(x=goal['x'],y=goal['y'],yaw=goal['yaw'])
        self.assertTrue(c.stats()['complete'],c.stats())

    def test_trail_budget_rotation_expiry_and_teleport(self):
        t=RetreatTrail()
        for i in range(6):t.update(i*.02,0.,0.,i*.05)
        self.assertTrue(t.permits(.26))
        for i in range(1,6):t.update(.1-i*.02,0.,0.,.25+i*.05)
        self.assertFalse(t.permits(.51))
        for i in range(1,6):t.update(i*.02,0.,0.,.5+i*.05)
        self.assertFalse(t.permits(10.))
        t.update(1.,1.,0.,.8);self.assertFalse(t.permits(.81))
        t=RetreatTrail()
        for i in range(6):t.update(i*.02,0.,0.,i*.05)
        for i in range(1,15):t.update(.1,0.,i*.01,.25+i*.02)
        self.assertFalse(t.permits(.54))

    def run_recovery(self, blocked=False, cancel_at=100, gate_stops=False):
        now=[0.];p=[0.,0.,0.];vel=[0.,0.];commands=[]
        def publish(v,w):vel[:]=v,w;commands.append((v,w))
        def wait(dt):
            now[0]+=dt
            if not gate_stops:p[0]+=vel[0]*dt;p[2]+=vel[1]*dt
        ok=recover(lambda:now[0]>=cancel_at,
            lambda:{'healthy':True,'spin_clear':not blocked},
            lambda:tuple(p),publish,wait,clock=lambda:now[0])
        self.assertEqual(commands[-1],(0.,0.))
        return ok,now[0],p,commands

    def test_recovery_measures_actual_motion(self):
        ok,_,p,_=self.run_recovery();self.assertTrue(ok)
        self.assertGreaterEqual(abs(p[2]),.8)
        ok,elapsed,p,_=self.run_recovery(blocked=True,gate_stops=True)
        self.assertFalse(ok);self.assertLess(elapsed,2.1)

    def test_stop_interrupts_reverse_and_rotation(self):
        for when in (.2,.8,4.):
            ok,elapsed,_,_=self.run_recovery(cancel_at=when)
            self.assertFalse(ok);self.assertLess(elapsed,when+.11)

    def test_real_velocity_gate_requires_recent_trail(self):
        import test_cmd_vel_safety_gate as gt
        g=gt.make_gate();g.auto_back=.04
        self.assertEqual(gt.send(g,'nav',vx=-.04).linear.x,0.)
        now=gt.Clock.now
        for i in range(6):
            g._trail_cb(gt.wheel_pose(i*.02, 0., 0., now-.25+i*.05))
        self.assertAlmostEqual(gt.send(g,'nav',vx=-.04).linear.x,-.04)
        gt.permit(g,'stop',2)
        self.assertFalse(g.retreat_trail.permits(now))
        self.assertEqual(gt.send(g,'nav',vx=-.04).linear.x,0.)

    def test_goal_retries_keep_owner_and_are_bounded(self):
        import test_cruise_v108 as ct
        n=ct.tcp.TcpControlServer()
        n._cancelled=lambda:False;n._health_ok=lambda:True;n._pose_fresh=lambda:True
        n._recover_obstacle=mock.Mock(return_value=True);n._clear_costmaps=lambda:None
        n._send_goal_once=mock.Mock(side_effect=[(False,'OBSTACLE'),(True,'arrived')])
        self.assertTrue(n._send_goal_and_wait(1.,2.)[0])
        self.assertEqual(n._send_goal_once.call_count,2)
        n._send_goal_once=mock.Mock(return_value=(False,'OBSTACLE'))
        self.assertFalse(n._send_goal_and_wait(1.,2.)[0])
        self.assertEqual(n._send_goal_once.call_count,3)
        n._cancelled=lambda:True
        n._recover_obstacle.reset_mock();n._send_goal_and_wait(1.,2.)
        n._recover_obstacle.assert_not_called()

class MappingTests(unittest.TestCase):
    def test_obstacle_preserves_failure_target_and_cooldown(self):
        import test_safety_reliability_v107 as ft
        n=ft.make_frontier()
        n.goal_world=(1.,2.,0.);n.goal_kind='coverage';n.active_goal=True
        with mock.patch.object(n,'_register_fail') as register:
            n._safety_status_cb(ft.String('BLOCKED'))
            self.assertTrue(n.active_goal)
            self.assertEqual(n.goal_world,(1.,2.,0.))
            n._on_goal_fail(ft.gt.Stamp.now())
            register.assert_called_once()
        self.assertFalse(n.active_goal)
        self.assertEqual(n._coverage_excluded[0]['x'],1.)

    def test_coverage_required_before_complete(self):
        import test_safety_reliability_v107 as ft
        n=ft.make_frontier();n.max_displacement=3.
        class Stamp:
            def __init__(self,t):self.t=t
            def to_sec(self):return self.t
            def __sub__(self,other):return Stamp(self.t-other.t)
        n.no_frontier_since=Stamp(100.)
        n.explore_start_time=Stamp(0.)
        n._coverage.register([.1],[.1]);n._coverage.observe(.1,.1)
        self.assertNotEqual(n._update_completion_tracking(False,Stamp(200.)),n.FINISH_COMPLETE)
        n._coverage.counts[(0,0)]=2
        self.assertIsNone(n._update_completion_tracking(False,Stamp(200.)))
        self.assertEqual(n._update_completion_tracking(False,Stamp(261.)),n.FINISH_COMPLETE)

if __name__=='__main__':unittest.main()
