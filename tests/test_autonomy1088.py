# -*- coding: utf-8 -*-
"""Robot-owned tasks, frontier completion and coverage route regression; no ROS."""
import json
import math
import struct
import types
import unittest
from collections import deque
from unittest import mock
import numpy as np
from task_progress import Coverage, MotionProgress
from cruise_planner import CruisePlanner
import test_cruise_v108 as ct
import test_safety_reliability_v107 as ft

class Stamp:
    def __init__(self,t):self.t=t
    def to_sec(self):return self.t
    def __sub__(self,other):return Stamp(self.t-other.t)

class AutonomyTests(unittest.TestCase):
    def setUp(self):
        self.n = ct.tcp.TcpControlServer()
        self.n._health_ok = lambda: True
        self.n._pose_fresh = lambda: True

    def test_disconnect_preserves_each_autonomous_owner(self):
        for kind in ('mapping','nav','patrol'):
            n=self.n
            owner=n._reserve_task(kind)
            self.assertTrue(n._resume_task(owner))
            with mock.patch.object(n,'stop_motion') as stop:
                n._control_disconnected()
                stop.assert_not_called()
            self.assertIs(n._task_active,owner)
            self.assertFalse(owner['cancel'].is_set())
            self.assertFalse(n._permit_stopped)
            n._release_task(owner)

    def test_disconnect_revokes_manual_commands_including_finite_motion(self):
        n=self.n; owner=n._reserve_task('motion');n._resume_task(owner)
        n._control_disconnected()
        self.assertTrue(owner['cancel'].is_set())
        self.assertTrue(n._permit_stopped)
        self.assertEqual(n.manual_vel_pub.msgs[-1].linear.x,0.)

    def test_stop_cannot_be_undone_by_disconnect_or_reconnect(self):
        n=self.n;owner=n._reserve_task('mapping');n._resume_task(owner)
        n.stop_motion();n._control_disconnected()
        n._push_task_snapshot('mapping')
        self.assertTrue(owner['cancel'].is_set());self.assertTrue(n._permit_stopped)

    def test_real_mapping_worker_survives_lost_connection(self):
        n=self.n;owner=n._reserve_task('mapping');n._resume_task(owner)
        n._start_mapping=lambda:True
        polls=[0]
        def poll():
            polls[0]+=1
            return 0 if polls[0]>2 else None
        n.mapping_proc=types.SimpleNamespace(poll=poll)
        n._wait_cancel=lambda d:n._control_disconnected()
        with mock.patch.object(n,'_request_finish_mapping') as finish, mock.patch.object(n,'_fail_mapping') as fail:
            n._mapping_task_worker()
            finish.assert_not_called();fail.assert_not_called()
        self.assertEqual(polls[0],3)

    def test_cancelled_mapping_is_not_saved_as_completed(self):
        n=self.n;n._start_mapping=lambda:True;n.stop_event.set()
        with mock.patch.object(n,'_request_finish_mapping') as finish, mock.patch.object(n,'_fail_mapping') as fail:
            n._mapping_task_worker()
            finish.assert_not_called();fail.assert_called_once()

    def test_offline_terminal_and_active_status_replayed_on_query(self):
        n=self.n
        for kind,state in (('mapping','mapping'),('nav','navigating'),('patrol','completed')):
            n.client_socket=None
            n._push_json({'type':kind,'state':state,'message':'offline state','coverage':{'pending':0}})
            # Busy rejection must not overwrite an existing task's progress.
            n._push_json({'type':kind,'state':'busy'})
            packet=[];n.client_socket=types.SimpleNamespace(sendall=packet.append)
            n.handle_command({'type':kind,'action':'status'})
            raw=packet[-1];length=struct.unpack('!I',raw[:4])[0]
            message=json.loads(raw[4:4+length].decode('utf-8'))
            self.assertEqual(message['state'],state)
            self.assertEqual(message['message'],'offline state')

    def test_nav_and_coarse_stall_trigger_bounded_recovery(self):
        for coarse in (False,True):
            n=self.n;n._cancelled=lambda:False
            now=[0.];calls=[]
            class Client:
                def send_goal(self,g):calls.append('send')
                def wait_for_result(self,d):now[0]+=1.;return False
                def cancel_goal(self):calls.append('cancel')
            n.move_base_client=Client()
            n._recover_obstacle=mock.Mock(return_value=True)
            n._clear_costmaps=lambda:None
            with mock.patch.object(ct.tcp,'time',types.SimpleNamespace(monotonic=lambda:now[0])):
                result=(n._send_coarse_goal_and_wait(1.,1.,0.,[],timeout=90.) if coarse
                        else n._send_goal_and_wait(1.,1.,timeout=90.))
            self.assertIn('20秒',result[1]);self.assertEqual(calls.count('send'),3)
            self.assertEqual(n._recover_obstacle.call_count,2)
            self.assertLess(now[0],90.)

class CompletionTests(unittest.TestCase):
    def test_small_room_two_passes_not_distance_from_origin(self):
        n=ft.make_frontier();n.max_displacement=.3
        n.explore_start_time=Stamp(0.)
        c=n._coverage;c.register([.1,.6,1.1],[.1,.1,.1])
        for x in (.1,.4,.7,1.,1.3,1.,.7,.4,.1,.4,.7,1.,1.3):c.observe(x,.1)
        self.assertTrue(c.stats()['complete'])
        self.assertIsNone(n._update_completion_tracking(False,Stamp(100.)))
        self.assertEqual(n._update_completion_tracking(False,Stamp(161.)),n.FINISH_COMPLETE)
        c.register([2.1],[.1])
        self.assertIsNone(n._update_completion_tracking(False,Stamp(162.)))
        self.assertIsNone(n.no_frontier_since)

    def test_stationary_and_cooldown_cannot_complete(self):
        n=ft.make_frontier();n.explore_start_time=Stamp(0.)
        n._coverage.register([.1],[.1])
        for _ in range(1000):n._coverage.observe(.1,.1)
        self.assertIsNone(n._update_completion_tracking(False,Stamp(200.)))
        n._coverage.counts[(0,0)]=2
        self.assertIsNone(n._update_completion_tracking(True,Stamp(300.)))
        self.assertIsNone(n.no_frontier_since)
        self.assertEqual(n._update_completion_tracking(True,Stamp(1300.)),n.FINISH_FAILED_TIMEOUT)

    def test_explorer_stall_cancels_goal_and_runs_recovery(self):
        ft.Clock.now=100.;n=ft.make_frontier()
        n.get_pose=lambda:(0.,0.,0.)
        n._recover_obstacle=mock.Mock(return_value=True)
        self.assertTrue(n._send_goal(ft.candidate()))
        n._poll_goal()
        ft.Clock.now=121.
        n._poll_goal()
        self.assertFalse(n.active_goal)
        n._recover_obstacle.assert_called_once()
        self.assertTrue(n.failed_frontiers)

    def test_motion_progress_rotation_and_small_jitter(self):
        p=MotionProgress()
        for i in range(50):self.assertFalse(p.stalled((0.,0.,i*.05),float(i)))
        p=MotionProgress()
        for i in range(20):self.assertFalse(p.stalled((.005*(i%2),0.,.01),float(i)))
        self.assertTrue(p.stalled((0.,0.,.01),20.))
        p=MotionProgress()
        for i in range(100):self.assertFalse(p.stalled((i*.01,0.,0.),float(i)))

    def test_actual_cooldown_filters_frontier_even_in_escape_mode(self):
        n=ft.make_frontier();a=np.full((40,60),-1,dtype=np.int8);a[3:37,3:40]=0
        n.map=a;n.map_info=types.SimpleNamespace(width=60,height=40,resolution=.05,
            origin=types.SimpleNamespace(position=types.SimpleNamespace(x=0.,y=0.)))
        pose=(.8,1.,0.);n.consecutive_fail=3;n._is_in_cooldown=lambda *args:(True,1.)
        self.assertIsNone(n._select_frontier(pose))
        self.assertGreater(n.last_select_diag['n_deferred'],0)
        self.assertGreater(n._coverage.stats()['regions'],0)

class CoverageRouteTests(unittest.TestCase):
    def test_two_rooms_and_door_with_bfs_route_and_map_growth(self):
        # Synthetic topology test, not a physics simulator. Follow free-cell BFS,
        # never interpolate a straight line through the separating wall.
        a=np.full((40,70),100,dtype=int);a[1:-1,1:-1]=0;a[:,35]=100;a[14:26,35]=0
        partial=a.copy();partial[:,36:]=-1;partial[:,35]=100
        planner=CruisePlanner();coverage=Coverage();pose={'x':.75,'y':.75,'yaw':0.}
        visited_right=False;expanded=False
        for leg in range(240):
            if leg==10:expanded=True
            current=a if expanded else partial
            grid=(70,40,.05,0.,0.,current.ravel().tolist())
            coverage.observe(pose['x'],pose['y'])
            goal,reason=planner.next_point(grid,pose,coverage=coverage)
            if goal is None:
                if not expanded:expanded=True;continue
                break
            free=current==0;safe=free.copy();pad=np.pad(free,4)
            for dy in range(-4,5):
                for dx in range(-4,5):
                    if math.hypot(dx,dy)*.05<=.15+.05/math.sqrt(2):
                        safe &= pad[4+dy:4+dy+40,4+dx:4+dx+70]
            start=(int(pose['x']/.05),int(pose['y']/.05))
            target=(int(goal['x']/.05),int(goal['y']/.05))
            parent={start:None};q=deque([start])
            while q and target not in parent:
                x,y=q.popleft()
                for cell in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
                    nx,ny=cell
                    if 0<=nx<70 and 0<=ny<40 and safe[ny,nx] and cell not in parent:
                        parent[cell]=(x,y);q.append(cell)
            self.assertIn(target,parent)
            path=[];cell=target
            while cell is not None:path.append(cell);cell=parent[cell]
            for x,y in reversed(path):
                coverage.observe((x+.5)*.05,(y+.5)*.05)
                visited_right |= x>35
            pose.update(x=goal['x'],y=goal['y'],yaw=goal['yaw'])
        self.assertTrue(expanded);self.assertTrue(visited_right)
        self.assertTrue(coverage.stats()['complete'],(coverage.stats(),reason,leg))
        self.assertTrue(all(coverage.counts[k]>=2 for k in coverage.required))

if __name__=='__main__':unittest.main()
