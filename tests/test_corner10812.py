import unittest
from unittest import mock
import test_cmd_vel_safety_gate as gt
import test_safety_reliability_v107 as ft
from retreat_trail import RetreatTrail
from task_progress import recover

class CornerRecovery(unittest.TestCase):
    def test_twenty_second_wait_then_real_gate_reverse_and_turn(self):
        gt.Clock.now=100.;g=gt.make_gate();g.auto_back=.04
        p=[.1,0.,0.];vel=[0.,0.]
        for i in range(6):
            g._trail_cb(gt.wheel_pose(i*.02, 0., 0., 99.75+i*.05))
        def wait(dt):
            gt.Clock.now+=dt;p[0]+=vel[0]*dt;p[2]+=vel[1]*dt
            g._trail_cb(gt.wheel_pose(*p, gt.Clock.now))
            gt.health(g,front_clear=False,spin_clear=p[0]<.04)
        for _ in range(440):wait(.05)
        self.assertTrue(g.retreat_trail.permits(gt.Clock.now))
        def publish(v,w):
            out=gt.send(g,'explore',v,w);vel[:]=out.linear.x,out.angular.z
        logs=[]
        ok=recover(lambda:False,lambda:g.health,lambda:tuple(p),publish,wait,
                   clock=lambda:gt.Clock.now,report=lambda *v:logs.append(v))
        self.assertTrue(ok);self.assertLess(p[0],.04);self.assertGreaterEqual(p[2],.8)
        self.assertGreater(logs[0][1],.06);self.assertEqual(vel,[0.,0.])

    def test_stationary_noise_cannot_renew_retreat_forever(self):
        t=RetreatTrail()
        for i in range(6):t.update(i*.02,0.,0.,i*.05)
        for i in range(1,641):t.update(.1+(.0001 if i%2 else 0.),0.,0.,.25+i*.05)
        self.assertFalse(t.permits(32.25))

    def test_no_trail_cannot_reverse_even_with_new_timeout(self):
        gt.Clock.now=100.;g=gt.make_gate();g.auto_back=.04
        self.assertEqual(gt.send(g,'explore',-.04).linear.x,0.)
        for i in range(6):g.retreat_trail.update(i*.02,0.,0.,99.75+i*.05)
        gt.permit(g,'stop',2)
        self.assertFalse(g.retreat_trail.permits(100.))

    def test_front_block_recovers_without_twenty_second_wait(self):
        ft.Clock.now=100.;n=ft.make_frontier();n.get_pose=lambda:(0.,0.,0.)
        n.active_goal=True;n.goal_world=(1.,0.,0.);n.goal_kind='frontier'
        with mock.patch.object(n,'_recover_obstacle',return_value=True) as recovery:
            msg=ft.String('{"healthy":true,"front_clear":false,"rear_clear":false,"spin_clear":false,"mode":"normal"}')
            n._safety_health_cb(msg);ft.Clock.now=100.7;n._safety_health_cb(msg)
            n._poll_goal();recovery.assert_called_once();self.assertFalse(n.active_goal)

if __name__=='__main__':unittest.main()
