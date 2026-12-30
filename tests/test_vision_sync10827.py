"""ROS-stub regression of capture order, angular coordinates and scan association."""
import json
import copy
import math
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest import mock

import test_cruise_v108 as bridge
import test_perception_reliability_v107 as perception


class MappingEvidence(unittest.TestCase):
    def setUp(self):
        self.case = perception.MapperReliability()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        self.mapper = self.case.mapper

    def votes(self):
        entries = self.mapper.semantic_map.get('refrigerator', [])
        return sum(e.unique_obs_count for e in entries)

    def frame(self, number, capture, session='A'):
        self.mapper._detection_cb(self.case.packet(number, capture, session))

    def test_future_frame_cannot_poison_next_valid_sequence(self):
        self.frame(500, 101.)
        self.frame(1, 100.)
        self.assertEqual(self.votes(), 1)

    def test_late_or_identical_capture_does_not_add_a_vote(self):
        self.frame(1, 100.)
        self.frame(2, 99.95)
        self.frame(3, 100.)
        self.assertEqual(self.votes(), 1)

    def test_restarted_camera_can_submit_newer_frame_but_old_session_cannot_resume(self):
        perception.Stamp.now_sec = 100.2
        self.frame(1, 100.)
        self.frame(1, 100.1, 'B')
        self.frame(2, 100.2)
        self.assertEqual(self.votes(), 2)

    def test_continuous_distinct_captures_still_add_votes(self):
        perception.Stamp.now_sec = 100.2
        self.frame(1, 100.)
        self.frame(1, 100.)
        self.frame(2, 100.2)
        self.assertEqual(self.votes(), 2)

    def test_future_scan_cannot_hide_an_available_valid_scan(self):
        m = self.mapper
        m._scan_history.clear()
        self.case.scan.header.stamp = perception.Stamp(99.92)
        m._scan_cb(self.case.scan)
        future = copy.deepcopy(self.case.scan)
        future.header.stamp = perception.Stamp(100.02)
        m._scan_cb(future)
        self.frame(1, 100.)
        self.assertEqual(self.votes(), 1)

    def test_full_0_to_359_scan_projects_right_hand_target(self):
        scan = self.case.scan
        scan.angle_min, scan.angle_max = 0., math.radians(359.)
        scan.ranges = [float('inf')] * 360
        scan.ranges[341:346] = [2.] * 5
        point = self.mapper._project_detection(self.case.det(480), 640, 480, scan, (0., 0., 0.))
        self.assertIsNotNone(point)
        self.assertAlmostEqual(point[4], math.radians(-17.5))

    def test_target_outside_partial_scan_is_unknown(self):
        scan = self.case.scan
        scan.angle_min, scan.angle_max = 0., math.radians(90.)
        scan.ranges = [2.] * 91
        self.assertIsNone(self.mapper._project_detection(
            self.case.det(480), 640, 480, scan, (0., 0., 0.)))

    def test_mapper_imports_helpers_with_catkin_devel_relay_first_on_path(self):
        src = Path(perception.SRC).resolve()
        with tempfile.TemporaryDirectory() as td:
            # catkin relay runs helper source in another globals dict.
            Path(td, 'visual_servo_core.py').write_text('relay = True\n', encoding='utf8')
            paths = [td] + [p for p in sys.path if Path(p).resolve() != src]
            with mock.patch.object(sys, 'path', paths), mock.patch.dict(sys.modules):
                sys.modules.pop('visual_servo_core', None)
                module = perception.load('mapper_in_devel', 'semantic_mapper.py')
                self.assertTrue(callable(module.SemanticMapper))


class BridgeEvidence(unittest.TestCase):
    cats = ['refrigerator']

    def setUp(self):
        self.n = bridge.tcp.TcpControlServer()
        self.now = 100.
        self.n._ros_seconds = lambda: self.now
        self.n.vision_confirm_frames = 2
        for name in ('time', 'monotonic'):
            timer = mock.patch.object(bridge.tcp.time, name, side_effect=lambda: self.now)
            timer.start()
            self.addCleanup(timer.stop)

    def frame(self, number, capture, generation=1, seen=True):
        packet = dict(publisher_session='A', model_generation=generation, frame_id=number,
                      capture_stamp=capture, capture_age_sec=max(0., self.now-capture),
                      frame_width=640, frame_height=480, coco_loaded=True, coco_inference_ok=True,
                      detections=[perception.MapperReliability.det(160)] if seen else [])
        self.n._yolo_detections_cb(NS(data=json.dumps(packet)))

    def enter(self, params):
        n = self.n
        n._push_json = mock.Mock()
        n._find_object = mock.Mock(return_value=None)
        n._record_target_evidence = mock.Mock()
        n._goto_worker_vision = mock.Mock()
        with mock.patch.object(bridge.tcp.rospy, 'get_param', side_effect=params.get):
            n._goto_worker('冰箱')

    def test_positive_future_capture_is_not_a_current_observation(self):
        self.frame(1, self.now + .02)
        self.assertEqual(len(self.n._yolo_history), 0)

    def test_future_scan_cannot_replace_current_clearance(self):
        scan = NS(header=NS(stamp=perception.Stamp(100.), seq=7), angle_min=-.1,
                  angle_increment=.1, ranges=[.28]*3)
        self.n._scan_cb(scan)
        future = copy.deepcopy(scan)
        future.header.stamp = perception.Stamp(100.02)
        future.ranges = [3.]*3
        self.n._scan_cb(future)
        self.assertEqual(self.n._scan_front_distance(), .28)

    def test_late_wheel_orientation_cannot_replace_newer_turn_measurement(self):
        def wheel(stamp, yaw):
            quat = NS(x=0., y=0., z=math.sin(yaw/2.), w=math.cos(yaw/2.))
            return NS(header=NS(stamp=perception.Stamp(stamp)), pose=NS(pose=NS(orientation=quat)))
        self.n._wheel_heading_cb(wheel(100., .2))
        self.n._wheel_heading_cb(wheel(99.9, -.3))
        self.n._wheel_heading_cb(wheel(100.02, .4))
        self.assertEqual(self.n._wheel_heading['stamp'], 100.)
        self.assertEqual(len(self.n._heading_samples), 1)

    def test_new_model_miss_does_not_resurrect_old_model_binding(self):
        self.frame(1, 100.)
        self.assertTrue(self.n._parse_latest_frame(self.cats, math.radians(70))[0])
        self.now = 100.2
        self.frame(2, 100.2, generation=2, seen=False)
        self.assertFalse(self.n._parse_latest_frame(self.cats, math.radians(70))[0])

    def test_close_delivery_times_do_not_bridge_a_gap_between_captures(self):
        self.frame(1, 98.55)
        self.now = 101.3
        self.frame(7, 101.3)
        self.assertFalse(self.n._seen_streak_ok(self.cats)[0])
        self.assertEqual(self.n._frames_target_seen(self.cats), 1)
        self.assertFalse(self.n._should_handoff_now(self.cats))

    def test_normal_installation_left_target_keeps_left_positive_bearing(self):
        self.enter({})
        self.frame(1, 100.)
        _, bearing, _, _ = self.n._parse_latest_frame(self.cats, math.radians(70))
        self.assertAlmostEqual(math.degrees(bearing), 17.5)

    def test_mirror_and_camera_yaw_propagate_from_object_goto_to_all_visual_paths(self):
        self.enter({'/semantic_mapper/image_mirrored': True,
                    '/semantic_mapper/camera_laser_yaw_deg': 5.,
                    '/semantic_mapper/laser_base_yaw': math.radians(2.)})
        self.frame(1, 100.)
        self.now = 100.2
        self.frame(2, 100.2)
        n = self.n
        for bearing in (n._parse_latest_frame(self.cats, math.radians(70))[1],
                        n._seen_streak_ok(self.cats)[1], n._handoff_track(self.cats)[1],
                        n._visual_status(self.cats)['bearing']):
            self.assertAlmostEqual(math.degrees(bearing), -10.5)
        n._scan_meta = dict(stamp=100.2, age=0., received=self.now, id=3)
        n._latest_scan = object()
        n._scan_ring = [(n._latest_scan, n._scan_meta)]
        n._scan_median_at_bearing = mock.Mock(return_value=.8)
        n._paired_target_ranges(100.2, math.radians(-10.5))
        for call in n._scan_median_at_bearing.call_args_list:
            self.assertAlmostEqual(math.degrees(call.args[1]), -12.5)

    def test_invalid_mirror_parameter_prevents_object_motion(self):
        self.enter({'/semantic_mapper/image_mirrored': 'false'})
        self.n._goto_worker_vision.assert_not_called()
        self.assertEqual(self.n._push_json.call_args.args[0]['state'], 'failed')

    def patrol(self, mode, params, points):
        n = self.n
        n._start_nav = mock.Mock(return_value=True)
        n._build_patrol_points = mock.Mock(return_value=points)
        n._cruise_points = mock.Mock()
        n._patrol_points_vision = mock.Mock()
        n._push_json = mock.Mock()
        with mock.patch.object(bridge.tcp.rospy, 'get_param', side_effect=params.get):
            n._patrol_worker(mode)

    def test_cold_semantic_patrol_honors_mirror_without_a_prior_goto(self):
        self.patrol('semantic', {'/semantic_mapper/image_mirrored': True}, [{'label':'refrigerator'}])
        self.n._patrol_points_vision.assert_called_once()
        self.frame(1, 100.)
        _, bearing, _, _ = self.n._parse_latest_frame(self.cats, math.radians(70))
        self.assertAlmostEqual(math.degrees(bearing), -17.5)

    def test_semantic_patrol_with_invalid_calibration_stops_before_localization(self):
        self.patrol('semantic', {'/semantic_mapper/camera_laser_yaw_deg': 'broken'}, [{}])
        self.n._start_nav.assert_not_called()
        self.n._patrol_points_vision.assert_not_called()
        self.assertEqual(self.n._push_json.call_args.args[0]['state'], 'error')

    def test_auto_patrol_checks_calibration_for_furniture_but_can_cruise_without_it(self):
        params = {'/semantic_mapper/laser_base_yaw': float('nan')}
        self.patrol('auto', params, [{}])
        self.n._patrol_points_vision.assert_not_called()
        self.patrol('auto', params, [])
        self.n._cruise_points.assert_called_once()

    def test_rays_are_rotated_to_each_scan_time_and_not_to_control_loop_time(self):
        n = self.n
        self.now = 100.4
        n._heading_samples = ((99.95, -.1), (100., 0.), (100.2, .2), (100.4, .4))
        n._scan_meta = dict(stamp=100.2, age=0., received=self.now, id=12)
        old_scan, n._latest_scan = object(), object()
        n._scan_ring = [(old_scan, dict(stamp=99.95, id=11)), (n._latest_scan, n._scan_meta)]
        n._scan_median_at_bearing = mock.Mock(side_effect=[.30, 1.0])
        self.assertEqual(n._paired_target_ranges(100., .1)[:3], (1., 11, .30))
        rays = {call.args[0]: call.args[1] for call in n._scan_median_at_bearing.call_args_list}
        self.assertAlmostEqual(rays[n._latest_scan], -.1)
        self.assertAlmostEqual(rays[old_scan], .2)

    def test_missing_historical_heading_cannot_confirm_delayed_ray(self):
        n = self.n
        self.now = 100.4
        scan = NS(angle_min=-.5, angle_increment=.1, ranges=[.3]*11)
        n._scan_meta = dict(stamp=100.4, age=0., received=self.now, id=12)
        n._latest_scan = scan
        n._scan_ring = [(scan, dict(stamp=100., id=11)), (scan, n._scan_meta)]
        distance, _, current, _, _ = n._paired_target_ranges(100., 0.)
        self.assertEqual(distance, .3)
        self.assertIsNone(current)


if __name__ == '__main__':
    unittest.main()
