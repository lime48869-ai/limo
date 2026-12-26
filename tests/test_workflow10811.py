# -*- coding: utf-8 -*-
"""Exercise callbacks and real eligibility/planning; no _pose_fresh stub."""
import copy
import json
import math
import unittest
from types import SimpleNamespace as NS
from unittest import mock
import numpy as np
import test_cruise_v108 as ct
from object_approach import approach_goals

class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.n = ct.tcp.TcpControlServer()
        self.now = 100.
        self.n._ros_seconds = lambda: self.now
        patch = mock.patch.object(ct.tcp.time, 'monotonic', side_effect=lambda:self.now)
        patch.start();self.addCleanup(patch.stop)
        self.n._health_ok = lambda: True
        self.n._push_json = lambda data: None
        self.sent = []
        self.n.move_base_client = NS(send_goal=self.sent.append, wait_for_result=lambda t:True,
            get_state=lambda:ct.tcp.GoalStatus.SUCCEEDED, cancel_goal=lambda:None)
        self.room = np.zeros((60,80), dtype=int)
        self.room[[0,-1],:] = 100;self.room[:,[0,-1]] = 100
        self.n._latest_grid = ct.grid(self.room)

    def msg(self, stamp=None, x=1., y=1., yaw=0., frame='map'):
        stamp=self.now if stamp is None else stamp
        cov=[0.]*36;cov[0]=cov[7]=cov[35]=.02
        return NS(header=NS(frame_id=frame,stamp=NS(to_sec=lambda:stamp)),
                  pose=NS(pose=NS(position=NS(x=x,y=y), orientation=NS(x=0.,y=0.,z=math.sin(yaw/2),w=math.cos(yaw/2))),covariance=cov))

    def test_real_amcl_callback_unlocks_goal_sending(self):
        n=self.n
        self.assertFalse(n._pose_fresh())
        n._amcl_pose_cb(self.msg())
        self.assertTrue(n._pose_fresh())
        result=n._send_coarse_goal_and_wait(2.,1.,0.,[],timeout=10.)
        self.assertEqual(result[0], 'ARRIVED')
        self.assertEqual(len(self.sent),1)
        self.now+=2.
        self.assertFalse(n._pose_fresh())
        result=n._send_coarse_goal_and_wait(2.,1.,0.,[],timeout=10.)
        self.assertEqual(result[0],'FAILED')
        self.assertEqual(len(self.sent),1)

    def test_stale_invalid_wrong_frame_and_duplicate_pose_do_not_renew(self):
        n=self.n;n._amcl_pose_cb(self.msg())
        before=n._pose_received
        self.now=101.
        for msg in (self.msg(stamp=95), self.msg(x=float('nan')), self.msg(frame='odom'),self.msg(stamp=100)):
            n._amcl_pose_cb(msg)
            self.assertEqual(n._pose_received,before)
        self.now=102.;self.assertFalse(n._pose_fresh())

    def test_stationary_amcl_can_use_fresh_tf_but_not_replayed_tf(self):
        n=self.n;n._amcl_pose_cb(self.msg());self.now=110.
        n._tf_cache={'odom':{'parent':'map','t':(1.,2.,0.),'q':(0.,0.,0.,1.),'stamp':110.2,'received':110.},
                    'base_link':{'parent':'odom','t':(.3,.2,0.),'q':(0.,0.,0.,1.),'stamp':110.,'received':110.}}
        self.assertTrue(n._pose_fresh());self.assertAlmostEqual(n.robot_pose['x'],1.3)
        n._tf_cache['odom']['stamp']=99.
        self.assertFalse(n._pose_fresh())

    def prepare_reloc(self):
        n=self.n;n.reloc_max_attempts=1;n.local_seed_enabled=False
        n._load_nav_origin=lambda: n.nav_origin
        n._request_global_localization=lambda:True
        n._request_nomotion_update=lambda **kw:None
        n._wait_cancel=lambda d:None
        n._confirm_scan_alignment=lambda:(True,'mock aligned')
        return n

    def test_global_localization_accepts_pose_away_from_origin_and_facing_back(self):
        n=self.prepare_reloc();self.assertEqual(n.reloc_mode,'global')
        def spin(**kw):
            self.now+=.1;n._amcl_pose_cb(self.msg(x=2.5,y=1.5,yaw=math.pi));return None
        n._spin_once=spin
        with mock.patch.object(n,'_publish_initial_pose') as initial:
            self.assertTrue(n._relocalize_spin()[0]);initial.assert_not_called()

    def test_global_request_does_not_wait_for_pose_after_map_ready(self):
        n=self.n;calls=[]
        def wait(dt):
            self.now+=dt
            n._amcl_pose_cb(self.msg())
        n._wait_cancel=wait
        with mock.patch.object(ct.tcp,'_SrvEmpty',object), \
             mock.patch.object(ct.tcp.rospy,'wait_for_service',create=True), \
             mock.patch.object(ct.tcp.rospy,'ServiceProxy',return_value=lambda:calls.append(n._pose_received),create=True):
            self.assertTrue(n._request_global_localization())
        self.assertEqual(len(calls),1)
        self.assertIsNone(calls[0])

    def test_unconverged_global_localization_is_not_success(self):
        n=self.prepare_reloc();n._spin_once=lambda **kw:None
        self.assertFalse(n._relocalize_spin()[0])

    def test_missing_global_service_never_falls_back_to_origin(self):
        n=self.prepare_reloc();n._request_global_localization=lambda:False
        with mock.patch.object(n,'_publish_initial_pose') as initial:
            self.assertFalse(n._relocalize_spin()[0]);initial.assert_not_called()

    def test_coarse_planning_sends_reachable_goal_then_uses_another_view(self):
        n=self.n;n._amcl_pose_cb(self.msg())
        goals=n._object_approach_goals(2.8,1.,{})
        self.assertGreater(len(goals),1)
        calls=[]
        def send(x,y,yaw,cats,timeout=None):
            calls.append((x,y,yaw));return ('FAILED','blocked') if len(calls)==1 else ('HANDOFF','seen')
        n._send_coarse_goal_and_wait=send
        self.assertEqual(n._navigate_object_region(2.8,1.,{},['refrigerator'])[0],'HANDOFF')
        self.assertNotEqual(calls[0][:2],calls[1][:2])

    def test_localization_spin_finishes_before_stationary_check(self):
        n=self.n;n._localizing_global=True;n._permit_stopped=False
        n._scan_map_gate=mock.Mock(side_effect=AssertionError('must not check while rotating'))
        yaw = [3.]
        def advance(dt):
            self.now += dt
            yaw[0] += n.reloc_spin_rate*.88*dt
            n._tf_cache['base_link'] = dict(parent='odom', stamp=self.now, received=self.now,
                q=(0., 0., math.sin(yaw[0]/2), math.cos(yaw[0]/2)))
            n._amcl_pose_cb(self.msg())
        advance(0.)
        n._wait_cancel=advance
        n._spin_once()
        self.assertIsNone(n._reloc_sensor_failure)
        self.assertGreaterEqual(yaw[0]-3., n.reloc_spin_angle-.001)
        n._scan_map_gate.assert_not_called()
        self.assertEqual(n.cmd_vel_pub.msgs[-1].angular.z,0.)

    def test_no_grid_never_sends_arithmetic_goal(self):
        n=self.n;n._amcl_pose_cb(self.msg());n._latest_grid=None
        self.assertEqual(n._navigate_object_region(2.,1.,{},[])[0],'FAILED')
        self.assertEqual(self.sent,[])

    def test_obstacle_at_old_standoff_gets_other_clear_viewpoint(self):
        # Arithmetic x=target-1 would put goal in this obstacle.
        self.room[16:24,34:42]=100
        grid=ct.grid(self.room)
        goals=approach_goals(grid,{'x':.6,'y':1.,'yaw':0.},(2.9,1.))
        self.assertTrue(goals)
        for x,y,yaw in goals:
            self.assertEqual(self.room[int(y/.05),int(x/.05)],0)
            self.assertGreater(math.hypot(x-1.9,y-1.),.20)

    def test_disconnected_target_and_unknown_room_have_no_goal(self):
        self.room[:,40]=100
        self.assertEqual(approach_goals(ct.grid(self.room),{'x':1.,'y':1.},(3.5,1.)),[])
        self.assertEqual(approach_goals(ct.grid(np.full((60,80),-1)),{'x':1.,'y':1.},(2.,1.)),[])

    def semantic(self):
        self.n._load_nav_origin=lambda: self.n.nav_origin
        data={'_meta':{'projection_version':'v10.7.0'},
              'refrigerator':[{'x':2.,'y':1.,'obs_count':2,'confidence':.9,'candidate':True}],
              'chair':[{'x':2.2,'y':1.,'obs_count':20,'confidence':.9}]}
        self.n._read_semantic_map=lambda:data
        return data

    def test_adjacent_chair_does_not_erase_fridge_hint(self):
        self.semantic();cands=self.n._find_object_candidates('冰箱')
        self.assertEqual(len(cands),1);self.assertTrue(cands[0]['semantic_conflict'])

    def test_patrol_keeps_two_sofas_and_orders_from_current_pose(self):
        data=self.semantic();data.pop('refrigerator');data.pop('chair')
        data['couch']=[{'x':x,'y':1.,'obs_count':3,'confidence':.9} for x in (1.,3.)]
        self.n._amcl_pose_cb(self.msg(x=3.2))
        points=self.n._build_patrol_points()
        self.assertEqual(len(points),2);self.assertEqual(points[0]['x'],3.)

    def test_same_wall_clock_yolo_packets_do_not_use_python39_math(self):
        n=self.n
        packet={'publisher_session':'A','model_generation':1,'frame_id':1,'capture_stamp':100.,
                'capture_age_sec':0.,'detections':[],'frame_width':640}
        with mock.patch.object(ct.tcp.time,'time',return_value=1000.):
            n._yolo_detections_cb(NS(data=json.dumps(packet)))
            packet.update(frame_id=2,capture_stamp=100.01);self.now=100.01
            n._yolo_detections_cb(NS(data=json.dumps(packet)))
        self.assertEqual(len(n._yolo_history),2)
        self.assertGreater(n._yolo_history[1][0],n._yolo_history[0][0])

if __name__=='__main__':unittest.main()
