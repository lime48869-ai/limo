import json
import unittest
from types import SimpleNamespace as NS
from unittest import mock
import test_cruise_v108 as ct

class LiveHandoff(unittest.TestCase):
    def setUp(self):
        self.n=ct.tcp.TcpControlServer();self.now=100.
        self.n._ros_seconds=lambda:self.now
        for name in ('time','monotonic'):
            patch=mock.patch.object(ct.tcp.time,name,side_effect=lambda:self.now)
            patch.start();self.addCleanup(patch.stop)
        self.n._health_ok=lambda:True
        self.n._cancelled=lambda:False
        self.n._wait_cancel=lambda dt:setattr(self,'now',self.now+dt)
        self.n.vision_confirm_frames=2

    def frame(self,seq,gen=1,seen=True):
        d={'label':'refrigerator','confidence':.9,'bbox':[200,80,440,440]}
        self.n._yolo_detections_cb(NS(data=json.dumps({'publisher_session':'camera',
            'model_generation':gen,'frame_id':seq,'capture_stamp':self.now-1.1,
            'capture_age_sec':1.1,'frame_width':640,'frame_height':480,'coco_loaded':True,'coco_inference_ok':True,
            'detections':[d] if seen else []})))

    def pair(self):
        self.frame(1);self.now+=1.1;self.frame(2)

    def test_slow_inference_history_confirms_but_latest_still_must_be_fresh(self):
        self.pair()
        self.assertGreater(self.n._frame_age(self.n._yolo_history[0][0]),1.5)
        self.assertTrue(self.n._seen_streak_ok(['refrigerator'])[0])
        self.assertEqual(self.n._frames_target_seen(['refrigerator']),2)
        self.now+=.5
        self.assertFalse(self.n._seen_streak_ok(['refrigerator'])[0])
        self.assertEqual(self.n._frames_target_seen(['refrigerator']),0)

    def test_replay_and_model_change_do_not_create_streak(self):
        self.frame(1);self.frame(1)
        self.assertFalse(self.n._seen_streak_ok(['refrigerator'])[0])
        self.now+=1.1;self.frame(2,gen=2)
        self.assertFalse(self.n._seen_streak_ok(['refrigerator'])[0])
        self.assertEqual(self.n._frames_target_seen(['refrigerator']),1)

    def test_missing_latest_target_breaks_streak(self):
        self.pair();self.now+=1.1;self.frame(3,seen=False)
        self.assertFalse(self.n._seen_streak_ok(['refrigerator'])[0])

    def test_local_seed_worker_uses_current_visible_target_before_map_motion(self):
        self.pair();n=self.n;messages=[]
        n._push_json=messages.append
        n._switch_detection_model=lambda mode:None
        n._set_detection_runtime=lambda enabled:None
        n._start_nav=lambda:True
        n._reloc_seen_bearing=None
        n._visual_servo_dock=mock.Mock(return_value=(True,'live verified'))
        n._navigate_object_region=mock.Mock(side_effect=AssertionError('must not move away first'))
        n._goto_worker_vision('冰箱',(.19,.30,'refrigerator',{}))
        n._visual_servo_dock.assert_called_once()
        n._navigate_object_region.assert_not_called()
        self.assertEqual(messages[-1]['state'],'arrived')

    def test_stationary_wait_is_bounded_without_target_and_zero_motion(self):
        self.assertFalse(self.n._stationary_target_check(['refrigerator'],timeout=.5)[0])
        self.assertLess(self.now,100.8)
        self.assertTrue(all(m.angular.z==0 and m.linear.x==0 for m in self.n.cmd_vel_pub.msgs))

    def test_tracking_hysteresis_requires_lock_continuity_and_blocks_low_conf_arrival(self):
        n=self.n;hfov=1.22
        low=[{'label':'refrigerator','confidence':.44,'bbox':[300,170,420,405]}]
        high=[{'label':'refrigerator','confidence':.68,'bbox':[302,171,418,404]}]
        far=[{'label':'refrigerator','confidence':.45,'bbox':[20,170,120,405]}]
        # Cannot acquire a new target below target_confidence (0.50).
        self.assertFalse(n._select_target(low,['refrigerator'],640,hfov,('s',1,1))[0])
        # Lock on >=0.50, then maintain track across a spatially continuous 0.44 dip.
        seen,_,_=n._select_target(high,['refrigerator'],640,hfov,('s',1,2))
        self.assertTrue(seen);locked_id=n._target_binding['id']
        self.now+=.2
        seen,_,chosen=n._select_target(low,['refrigerator'],640,hfov,('s',1,3))
        self.assertTrue(seen);self.assertEqual(n._target_binding['id'],locked_id)
        self.assertAlmostEqual(chosen['confidence'],.44)
        # Discontinuous box or session change or expired lock (>2s) must not use hysteresis.
        self.assertFalse(n._select_target(far,['refrigerator'],640,hfov,('s',1,4))[0])
        self.assertFalse(n._select_target(low,['refrigerator'],640,hfov,('s',2,5))[0])
        self.now+=2.5
        self.assertFalse(n._select_target(low,['refrigerator'],640,hfov,('s',1,6))[0])
        # Inside arrival band (0.65m <= 0.70m), a 0.44 hysteresis frame must NEVER confirm DOCKED.
        n._target_binding=None
        self.now=200.0
        n._select_target(high,['refrigerator'],640,hfov,('s',1,10))
        seq=[10]
        def fake_parse(cats,hf):
            seq[0]+=1
            n._parsed_observation={'id':('s',1,seq[0]),'capture':self.now-.05,'det_age':.05,
                                   'det':low[0],'target_id':locked_id,'hysteresis':True}
            return True,0.0,0.3,False
        n._parse_latest_frame=fake_parse
        n._paired_target_ranges=lambda cap,b:(0.62,(self.now,seq[0]),0.62,0.02,0.05)
        n._heading_change=lambda *a,**k:0.0
        n._dock_map_target=None
        ok,detail=n._visual_servo_dock('refrigerator',['refrigerator'])
        self.assertFalse(ok)
        # Once verified >=0.50 inside the docking band, a brief 0.49 wobble on the same locked
        # track must not wipe confirmation into spurious stale abort.
        seq=[20]
        confs=[.51,.50,.49,.49,.50,.50]
        def fake_parse_wobble(cats,hf):
            idx=min(seq[0]-20,len(confs)-1)
            c=confs[idx];seq[0]+=1
            d={'label':'refrigerator','confidence':c,'bbox':[79,3,470,468]}
            n._parsed_observation={'id':('s',1,seq[0]),'capture':self.now-.05,'det_age':.05,
                                   'det':d,'target_id':locked_id,'hysteresis':c<.50}
            return True,0.05,0.6,False
        n._parse_latest_frame=fake_parse_wobble
        ok,detail=n._visual_servo_dock('refrigerator',['refrigerator'])
        self.assertTrue(ok,detail)

if __name__=='__main__':unittest.main()
