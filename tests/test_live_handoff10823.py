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
            'capture_age_sec':1.1,'frame_width':640,'detections':[d] if seen else []})))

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

if __name__=='__main__':unittest.main()
