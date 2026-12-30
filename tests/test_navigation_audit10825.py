"""Regressions for the same-version object-navigation review."""
import json
import math
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np
import test_cruise_v108 as ct
from test_alignment10813 import room_scan
from local_pose_seed import propose
from object_approach import approach_goals


class NavigationAudit(unittest.TestCase):
    def setUp(self):
        self.n = ct.tcp.TcpControlServer()

    def test_local_seed_finds_robot_returned_facing_backwards(self):
        grid, scan, actual = room_scan()
        origin = dict(actual, yaw=actual['yaw']+math.pi, x=actual['x']+.3)
        result, detail = propose(grid, scan, (0., 0., 0.), origin)
        self.assertIsNotNone(result, detail)
        self.assertLess(math.hypot(result['x']-actual['x'], result['y']-actual['y']), .1)
        self.assertLess(abs(result['yaw']-actual['yaw']), .07)

    def test_map_frame_not_rotated_again_and_observer_transformed_with_object(self):
        data = json.loads((Path(__file__).parent/'fixtures/semantic_map10819.json').read_text('utf8'))
        self.n._read_semantic_map = lambda: data
        self.n._load_nav_origin = lambda: None
        self.n.nav_origin = dict(x=8., y=-3., yaw=.8)
        obj = data['refrigerator'][0]
        obj.update(x=1., y=.5, last_seen_pose=dict(x=.3,y=.2))
        meta = data['_meta']
        meta.update(coordinate_frame='map', origin_offset_enabled=False)
        found = self.n._find_object('冰箱')
        self.assertEqual(found[:2], (1., .5))
        self.assertEqual(found[3]['observer_map_xy'], (.3,.2))
        meta.update(coordinate_frame='S', origin_offset_enabled=True,
                    origin_offset=dict(x=2.,y=3.,yaw=math.pi/2))
        found = self.n._find_object('冰箱')
        np.testing.assert_allclose(found[:2], (1.5,4.))
        np.testing.assert_allclose(found[3]['observer_map_xy'], (1.8,3.3))
        meta['coordinate_frame']='map'
        self.assertIsNone(self.n._find_object('冰箱'))

    def test_full_scan_wraps_right_hand_target_and_discards_invalid_returns(self):
        scan = NS(ranges=[float('inf')] * 360, angle_min=0.,
                  angle_increment=math.pi/180., range_min=.2, range_max=5.)
        scan.ranges[348:353] = [.11, .12, 1.3, 5., 6.]
        self.assertEqual(self.n._scan_median_at_bearing(scan, -math.pi/18, .05), 1.3)

    def test_camera_range_follows_capture_and_live_obstacle_is_independent(self):
        n = self.n
        n._ros_seconds = lambda: 100.
        n._heading_samples = ((99., 0.), (100., 0.))
        old = NS(ranges=[1.3]*9, angle_min=-.4, angle_increment=.1)
        live = NS(ranges=[.29]*9, angle_min=-.4, angle_increment=.1)
        with mock.patch.object(ct.tcp.time, 'monotonic', return_value=50.):
            n._scan_meta = dict(stamp=100., received=50., age=0., id=(100.,2))
            n._latest_scan = live
            n._scan_ring = [(old,dict(stamp=99.,id=(99.,1))), (live,n._scan_meta)]
            distance, ident, clearance, delta, age = n._paired_target_ranges(99.01,0.)
            self.assertEqual((distance, ident, clearance), (1.3, (99.,1), .29))
            self.assertAlmostEqual(delta, .01)
            self.assertEqual(age, 0.)
            self.assertIsNone(n._paired_target_ranges(97.,0.)[0])
            commands = []
            n.cmd_vel_pub = NS(publish=lambda t: commands.append((t.linear.x,t.angular.z)))
            def parse(*args):
                n._parsed_observation = dict(capture=99.01,det_age=.99,id=('v',1))
                return True, 0., .4, False
            n._parse_latest_frame = parse
            n._health_ok = lambda: True
            n._cancelled = lambda: len(commands) > 1
            n._wait_cancel = lambda dt: None
            self.assertFalse(n._visual_servo_dock('冰箱',['refrigerator'])[0])
            self.assertTrue(all(v == (0.,0.) for v in commands))

    def test_first_usable_frame_after_model_warmup_still_docks(self):
        n = self.n
        now = [0.]
        n._health_ok = lambda: True
        n._cancelled = lambda: now[0] > 6.
        n._wait_cancel = lambda dt: now.__setitem__(0, now[0]+dt)
        def parse(*args):
            n._parsed_observation = dict(capture=now[0],det_age=0.,id=('v',now[0]),target_id=1)
            return True,0.,.4,False
        n._parse_latest_frame = parse
        n._paired_target_ranges = lambda *a: ((.30,now[0],.30,0.,0.) if now[0] >= 3.
                                              else (None,None,None,None,float('inf')))
        with mock.patch.object(ct.tcp.time, 'monotonic', side_effect=lambda: now[0]):
            ok, detail = n._visual_servo_dock('冰箱',['refrigerator'])
        self.assertTrue(ok, detail)
        self.assertGreater(now[0], 3.)

    def test_past_rotation_sighting_alone_cannot_start_docking(self):
        n = self.n
        def localize():
            n._reloc_seen_bearing = .1
            return True
        n._start_nav=localize
        n._stationary_target_check=mock.Mock(return_value=(False,None))
        n._find_object_candidates=lambda *a: []
        n._navigate_object_region=mock.Mock(return_value=('FAILED','unreachable'))
        n._pose_dist_to=lambda *a: 8.
        n._record_target_evidence=lambda *a: None
        n._visual_servo_dock=mock.Mock()
        n._goto_worker_vision('冰箱',(4.,4.,'refrigerator',{}))
        n._stationary_target_check.assert_called_once()
        n._navigate_object_region.assert_called_once()
        n._visual_servo_dock.assert_not_called()

    def test_handoff_track_uses_continuous_box_instead_of_first_box(self):
        n=self.n
        n._ros_seconds=lambda: 100.
        good=dict(label='refrigerator',confidence=.9,bbox=[285,20,355,300])
        bad=dict(label='refrigerator',confidence=.1,bbox=[0,20,40,300])
        for i in (1,2,3):
            n._yolo_detections_cb(NS(data=json.dumps(dict(publisher_session='cam',model_generation=1,
                frame_id=i,capture_stamp=99.+.2*i,capture_age_sec=1.-.2*i,
                frame_width=640,frame_height=480,coco_loaded=True,coco_inference_ok=True,detections=[bad, good]))))
        count,bearing,capture=n._handoff_track(['refrigerator'])
        self.assertEqual(count,3)
        self.assertAlmostEqual(bearing,0.)
        self.assertAlmostEqual(capture,99.6)

    def test_observer_side_breaks_a_symmetric_view_tie(self):
        free=np.zeros((81,81),dtype=int)
        grid=(81,81,.05,0.,0.,free.ravel())
        # Start on the object coordinate to give opposite view directions equal path cost.
        pose=dict(x=2.025,y=2.025,yaw=0.)
        for dx in (-1.,1.):
            result=approach_goals(grid,pose,(2.025,2.025),observer=(2.025+dx,2.025),limit=1)
            self.assertTrue(result)
            self.assertGreater((result[0][0]-2.025)*dx,.5)


if __name__ == '__main__':
    unittest.main()
