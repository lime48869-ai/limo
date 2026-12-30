# -*- coding: utf-8 -*-
"""v10.7 感知可靠性回归：全部 ROS/设备使用桩，numpy 缺失时明确跳过 mapper。"""
import copy
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
import tempfile
import threading
import types
import unittest
from unittest import mock

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src'))
HAS_NUMPY = importlib.util.find_spec('numpy') is not None
if HAS_NUMPY:
    # 必须在任何 mock.patch.dict(sys.modules, ...) 之前导入：
    # patch.dict 退出时会把 sys.modules 恢复成进入前的快照，删掉期间新增的
    # numpy 条目，导致下一个用例再次初始化 C 扩展 ->
    # "cannot load module more than once per process"。
    import numpy  # noqa: F401
NS = types.SimpleNamespace


class Stamp:
    now_sec = 100.0

    def __init__(self, value=0.0):
        self.value = float(value)

    def to_sec(self):
        return self.value

    @classmethod
    def now(cls):
        return cls(cls.now_sec)


class Message:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class Publisher:
    def __init__(self):
        self.msgs = []

    def publish(self, msg):
        self.msgs.append(msg)


class Transform:
    def __init__(self):
        self.header = NS(frame_id='', stamp=Stamp())
        self.child_frame_id = ''
        self.transform = NS(translation=NS(x=0.0, y=0.0, z=0.0),
                            rotation=NS(x=0.0, y=0.0, z=0.0, w=1.0))


class Marker:
    ADD, CUBE, TEXT_VIEW_FACING = 0, 1, 9

    def __init__(self):
        self.header = NS(frame_id='', stamp=Stamp())
        self.pose = NS(position=NS(x=0.0, y=0.0, z=0.0), orientation=None)
        self.scale = NS(x=0.0, y=0.0, z=0.0)
        self.color = NS(r=0.0, g=0.0, b=0.0, a=0.0)


class Frame:
    shape = (480, 640, 3)

    def copy(self):
        return Frame()


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SRC, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tf_edge(parent, child, stamp=99.6, x=0.0, yaw=0.0):
    out = Transform()
    out.header.frame_id, out.child_frame_id = parent, child
    out.header.stamp = Stamp(stamp)
    out.transform.translation.x = x
    out.transform.rotation.z, out.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return out


class OfflineCase(unittest.TestCase):
    def setUp(self):
        Stamp.now_sec = 100.0
        self.params = {}
        rospy = types.ModuleType('rospy')
        rospy.Time, rospy.Duration = Stamp, Stamp
        rospy.get_param = lambda name, default=None: self.params.get(name, default)
        rospy.has_param = lambda name: name in self.params
        rospy.init_node = lambda *a, **k: None
        rospy.Subscriber = lambda *a, **k: None
        rospy.Publisher = lambda *a, **k: Publisher()
        rospy.is_shutdown = lambda: False
        for name in ('loginfo', 'logwarn', 'logerr', 'logwarn_throttle', 'loginfo_throttle'):
            setattr(rospy, name, lambda *a, **k: None)
        modules = {'rospy': rospy, 'cv2': types.ModuleType('cv2'), 'tf2_ros': None}
        packages = {
            'geometry_msgs': {'TransformStamped': Transform, 'PoseStamped': Message,
                              'Quaternion': lambda x, y, z, w: NS(x=x, y=y, z=z, w=w)},
            'tf2_msgs': {'TFMessage': Message},
            'std_msgs': {'String': Message},
            'sensor_msgs': {'Image': Message, 'CameraInfo': Message, 'LaserScan': Message},
            'nav_msgs': {'Odometry': Message},
            'visualization_msgs': {'Marker': Marker, 'MarkerArray': lambda: NS(markers=[])},
            'limo_home_guard': {'AlertEvent': Message, 'SemanticObject': Message},
        }
        for package, attrs in packages.items():
            parent, msg = types.ModuleType(package), types.ModuleType(package + '.msg')
            for key, value in attrs.items():
                setattr(msg, key, value)
            parent.msg = msg
            modules[package], modules[package + '.msg'] = parent, msg
        self.module_patch = mock.patch.dict(sys.modules, modules)
        self.module_patch.start()
        self.addCleanup(self.module_patch.stop)
        self.st = load('simple_tf_v107', 'simple_tf.py')
        self.simple_patch = mock.patch.dict(sys.modules, {'simple_tf': self.st})
        self.simple_patch.start()
        self.addCleanup(self.simple_patch.stop)
        self.ds = load('detection_v107', 'detection_server.py')
        self.mono = mock.patch.object(self.ds.time, 'monotonic', return_value=1000.0)
        self.mono.start()
        self.addCleanup(self.mono.stop)

    def server(self):
        server = self.ds.DetectionServer.__new__(self.ds.DetectionServer)
        server.model_lock = threading.RLock()
        server.frame_lock = server.detection_lock = server._runtime_lock = server.model_lock
        server._build_lock = threading.Lock()
        server.models, server.model_set = [], 'none'
        server.model_generation, server.publisher_session = 1, 'session-A'
        server.max_capture_age_sec = 1.5
        server.current_frame, server.capture_received_mono = None, None
        server.capture_stamp, server.frame_id, server._capture_epoch = 0.0, 0, 0
        server.latest_metadata, server.latest_annotated = None, None
        server.latest_detections, server.last_detect_time = [], 0
        server.fall = self.ds.FallDetector()
        server.imgsz, server.max_det, server.detect_interval = 416, 20, 1
        server.detection_pub, server.enable_alert_pub = Publisher(), False
        server.running = True
        return server


class DetectionReliability(OfflineCase):
    def test_capture_sequence_and_failure_invalidation(self):
        server = self.server()
        server._record_capture(Frame(), 99.9, 1000.0)
        self.assertEqual(server.frame_id, 1)
        frame, meta = server._frame_snapshot()
        self.assertTrue(server._commit_detection(frame, [], meta, server.fall))
        server._invalidate_capture()
        self.assertIsNone(server._frame_snapshot())
        self.assertIsNone(server._result_snapshot())
        self.assertIsNone(server.latest_metadata)
        self.assertFalse(server._commit_detection(frame, [], meta, server.fall))
        server._record_capture(Frame(), 100.0, 1000.0)
        self.assertEqual(server.frame_id, 2)

    def test_camera_read_failure_clears_actual_cache(self):
        server = self.server()
        server._maybe_publish_image = mock.Mock()
        calls = []

        def read():
            calls.append(1)
            if len(calls) == 1:
                return True, Frame()
            server.running = False
            return False, None

        server.cap = NS(read=read)
        with mock.patch.object(self.ds.time, 'sleep'):
            server.camera_loop()
        self.assertEqual(server.frame_id, 1)
        self.assertIsNone(server.current_frame)
        self.assertEqual(server._maybe_publish_image.call_args.args[1].to_sec(), 100.0)

    def test_repeated_capture_only_inferred_once(self):
        server = self.server()
        server._record_capture(Frame(), 100.0, 1000.0)
        server.run_detection = mock.Mock(return_value=(Frame(), []))
        sleeps = []

        def step(_):
            sleeps.append(1)
            if len(sleeps) >= 4:
                server.running = False

        with mock.patch.object(self.ds.time, 'sleep', side_effect=step):
            server.detection_loop()
        self.assertEqual(server.run_detection.call_count, 1)
        self.assertEqual(len(server.detection_pub.msgs), 1)

    def test_interval_tracks_acquisitions_not_loop_iterations(self):
        server = self.server()
        server.detect_interval = 3
        server._record_capture(Frame(), 100.0, 1000.0)
        server.run_detection = mock.Mock(return_value=(Frame(), []))
        steps = []

        def step(_):
            steps.append(1)
            if len(steps) <= 3:
                server._record_capture(Frame(), 100.0, 1000.0)
            else:
                server.running = False

        with mock.patch.object(self.ds.time, 'sleep', side_effect=step):
            server.detection_loop()
        self.assertEqual(server.run_detection.call_count, 1)
        self.assertEqual(server.run_detection.call_args.kwargs['frame_id'], 3)

    def test_stale_inference_rejected_for_ros_and_monotonic_age(self):
        for clock in ('ros', 'monotonic'):
            with self.subTest(clock=clock):
                server = self.server()
                server._record_capture(Frame(), 100.0, 1000.0)
                frame, meta = server._frame_snapshot()
                if clock == 'ros':
                    Stamp.now_sec = 102.0
                with mock.patch.object(self.ds.time, 'monotonic', return_value=1002.0 if clock == 'monotonic' else 1000.0):
                    self.assertFalse(server._commit_detection(frame, [], meta, server.fall))
                    self.assertIsNone(server._frame_snapshot())
                    self.assertIsNone(server.latest_annotated)
                self.assertEqual(server.detection_pub.msgs, [])
                Stamp.now_sec = 100.0

    def test_model_switch_generation_reset_and_old_result_rejected(self):
        server = self.server()
        server._get_yolo = lambda: None
        server._record_capture(Frame(), 100.0, 1000.0)
        frame, meta = server._frame_snapshot()
        old_fall = copy.copy(server.fall)
        server.fall.hits = 2
        server._build_models('mapping')
        self.assertEqual(server.model_generation, 2)
        self.assertEqual(server.fall.hits, 0)
        self.assertFalse(server._commit_detection(frame, [], meta, old_fall))
        self.assertEqual(server.detection_pub.msgs, [])

    def test_timeout_gap_breaks_pending_and_invalidates_inflight(self):
        server = self.server()
        server._record_capture(Frame(), 100.0, 998.0)
        server.fall.hits = 2
        epoch = server._capture_epoch
        server._record_capture(Frame(), 100.0, 1000.0)
        self.assertEqual(server.fall.hits, 0)
        self.assertGreater(server._capture_epoch, epoch)

    @unittest.skipUnless(HAS_NUMPY, 'numpy unavailable')
    def test_ros_image_cb_decodes_rgb8_and_clamps_future_stamp(self):
        server = self.server()
        # 2x3 rgb8 image: pixel (0,0) = R=10, G=20, B=30 -> BGR = (30, 20, 10)
        raw = bytes([10, 20, 30] * 6)
        msg = NS(height=2, width=3, encoding='rgb8', step=9, data=raw,
                 header=NS(stamp=Stamp(99.9)))
        server._ros_image_cb(msg)
        frame, meta = server._frame_snapshot()
        self.assertEqual(frame.shape, (2, 3, 3))
        self.assertEqual(tuple(int(v) for v in frame[0, 0]), (30, 20, 10))
        self.assertAlmostEqual(meta['capture_stamp'], 99.9)
        # Future header stamp (ahead of /clock) clamps safely to rospy.Time.now().
        msg_future = NS(height=2, width=3, encoding='bgr8', step=9, data=raw,
                        header=NS(stamp=Stamp(100.05)))
        server._ros_image_cb(msg_future)
        frame2, meta2 = server._frame_snapshot()
        self.assertEqual(tuple(int(v) for v in frame2[0, 0]), (10, 20, 30))
        self.assertAlmostEqual(meta2['capture_stamp'], 100.0)

    def test_schema_snapshot_and_refresh_age(self):
        server = self.server()
        server._record_capture(Frame(), 99.8, 999.8)
        frame, meta = server._frame_snapshot()
        self.assertTrue(server._commit_detection(frame, [], meta, server.fall))
        payload = json.loads(server.detection_pub.msgs[0].data)
        self.assertTrue({'timestamp', 'detections', 'danger_count', 'frame_width', 'frame_height'} <= payload.keys())
        self.assertIs(type(payload['frame_id']), int)
        self.assertIs(type(payload['model_generation']), int)
        self.assertEqual(payload['publisher_session'], 'session-A')
        self.assertAlmostEqual(payload['capture_stamp'], 99.8)
        self.assertAlmostEqual(payload['capture_age_sec'], 0.2)
        Stamp.now_sec = 100.3
        frame, detections, meta = server._result_snapshot()
        self.assertAlmostEqual(server._json_result(frame, detections, meta)['capture_age_sec'], 0.5)

    def test_fall_unique_and_normal_unknown_interrupt_pending(self):
        box = [[0, 0, 200, 50]]
        kp = [[[0.0, 0.0] for _ in range(17)]]
        kp[0][11] = kp[0][12] = [100.0, 0.0]
        conf = [[1.0] * 17]
        fall = self.ds.FallDetector(confirm_frames=3)
        fall.evaluate(box, kp, conf, frame_id=1)
        fall.evaluate(box, kp, conf, frame_id=1)
        self.assertEqual(fall.hits, 1)
        fall.evaluate(box, kp, conf, frame_id=2)
        fall.evaluate(box, kp, [[0.0] * 17], frame_id=3)
        self.assertEqual(fall.hits, 0)
        self.assertFalse(fall.fall_active)
        fall.evaluate(box, kp, conf, frame_id=4)
        upright = copy.deepcopy(kp)
        upright[0][11] = upright[0][12] = [0.0, 100.0]
        fall.evaluate(box, upright, conf, frame_id=5)
        self.assertEqual(fall.hits, 0)
        for frame_id in (6, 7, 8):
            fall.evaluate(box, kp, conf, frame_id=frame_id)
        self.assertTrue(fall.fall_active)
        self.assertFalse(fall.instance_guaranteed)

    def test_missing_pose_breaks_pending(self):
        server = self.server()
        server.fall.hits = 2
        server._parse_pose(NS(boxes=None, keypoints=None), Frame(), [], 0, frame_id=2)
        self.assertEqual(server.fall.hits, 0)

    def test_mixed_normal_or_unknown_people_interrupt_pending(self):
        fall = self.ds.FallDetector()
        box = [[0, 0, 200, 50]]
        kp = [[[0.0, 0.0] for _ in range(17)]]
        kp[0][11] = kp[0][12] = [100.0, 0.0]
        normal = copy.deepcopy(kp[0])
        normal[11] = normal[12] = [0.0, 100.0]
        for second_kp, second_conf in ((normal, [1.0] * 17), (kp[0], [0.0] * 17)):
            fall.reset()
            fall.evaluate(box, kp, [[1.0] * 17], frame_id=1)
            fall.evaluate(box * 2, [kp[0], second_kp], [[1.0] * 17, second_conf], frame_id=2)
            self.assertEqual(fall.hits, 0)
            self.assertFalse(fall.fall_active)

    def test_fresh_raw_fallback_does_not_relabel_old_detections(self):
        server = self.server()
        server._record_capture(Frame(), 99.0, 999.0)
        frame, meta = server._frame_snapshot()
        server._commit_detection(frame, [{'label': 'fire', 'danger': True}], meta, server.fall)
        server._record_capture(Frame(), 100.0, 1000.0)
        Stamp.now_sec = 100.6
        frame, detections, meta = server._result_snapshot()
        self.assertEqual(detections, [])
        self.assertEqual(meta['frame_id'], 2)
        self.assertAlmostEqual(meta['capture_stamp'], 100.0)
        self.assertIsNone(server.latest_metadata)

    def test_raw_image_uses_acquisition_stamp_not_publish_now(self):
        server = self.server()
        server.image_pub_fps, server._last_image_pub = 10.0, 0.0
        server._camera_info_msg = NS(width=640, height=480, header=NS())
        server.image_raw_pub, server.camera_info_pub = Publisher(), Publisher()
        frame = Frame()
        frame.tobytes = lambda: b'raw-frame'
        with mock.patch.object(self.ds, 'RosImage', side_effect=lambda: NS(header=NS())):
            server._maybe_publish_image(frame, Stamp(99.8))
        self.assertAlmostEqual(server.image_raw_pub.msgs[0].header.stamp.to_sec(), 99.8)
        self.assertAlmostEqual(server.camera_info_pub.msgs[0].header.stamp.to_sec(), 99.8)

    def test_runtime_capture_age_is_configurable(self):
        server = self.server()
        server._last_runtime_log = 0.0
        server._runtime_cb(Message(data=json.dumps({'max_capture_age_sec': 4.0})))
        self.assertEqual(server.max_capture_age_sec, 4.0)
        server._runtime_cb(Message(data='{"max_capture_age_sec": -1}'))
        self.assertEqual(server.max_capture_age_sec, 4.0)


class TFTimeReliability(OfflineCase):
    def buffer(self, max_age_sec=1.0):
        return self.st.SimpleTFBuffer(max_age_sec=max_age_sec)

    def test_oldest_dynamic_stamp_not_now_and_static_zero(self):
        buf = self.buffer()
        buf._tf_cb(Message(transforms=[tf_edge('map', 'odom', 99.3, 1.0),
                                       tf_edge('odom', 'base', 99.8, 2.0)]))
        buf._static_cb(Message(transforms=[tf_edge('base', 'laser', 0.0, 0.1)]))
        out = buf.lookup_transform('map', 'laser', Stamp(0))
        self.assertAlmostEqual(out.header.stamp.to_sec(), 99.3)
        self.assertAlmostEqual(out.transform.translation.x, 3.1)
        self.assertEqual(buf.lookup_transform('base', 'laser').header.stamp.to_sec(), 0.0)
        Stamp.now_sec = 10000.0
        self.assertTrue(buf.can_transform('base', 'laser'))

    def test_expired_dynamic_rejected_by_all_ros_apis(self):
        buf = self.buffer()
        buf._ingest(tf_edge('map', 'base', 98.0))
        self.assertFalse(buf.can_transform('map', 'base'))
        self.assertIsNone(buf.get_pose_2d('map', 'base'))
        with self.assertRaises(self.st.LookupException):
            buf.lookup_transform('map', 'base')
        with self.assertRaises(self.st.LookupException):
            buf.wait_for_transform('map', 'base', Stamp(0))
        # 纯数学 API 仍然不受 ROS 时间门限影响。
        self.assertTrue(buf.graph.can('map', 'base'))

    def test_monotonic_expiry_even_if_ros_clock_paused(self):
        buf = self.buffer()
        buf._ingest(tf_edge('map', 'base', 100.0))
        with mock.patch.object(self.st._clock, 'monotonic', return_value=1002.0):
            self.assertFalse(buf.can_transform('map', 'base'))

    def test_history_explicitly_rejected_before_wait(self):
        buf = self.buffer()
        buf.wait_for_transform = mock.Mock()
        with self.assertRaisesRegex(self.st.LookupException, '历史'):
            buf.lookup_transform('map', 'base', Stamp(99.0), Stamp(1.0))
        buf.wait_for_transform.assert_not_called()
        with self.assertRaisesRegex(self.st.LookupException, '历史'):
            buf.can_transform('map', 'base', Stamp(99.0))

    def test_configurable_age_and_invalid_stamps(self):
        self.params['~max_age_sec'] = 2.5
        self.assertEqual(self.st.SimpleTFBuffer().max_age_sec, 2.5)
        buf = self.buffer(3.0)
        buf._ingest(tf_edge('map', 'base', 98.0))
        self.assertTrue(buf.can_transform('map', 'base'))
        for stamp in (0.0, 101.0):
            buf._ingest(tf_edge('map', 'base', stamp))
            self.assertFalse(buf.can_transform('map', 'base'))

    def test_expired_middle_or_inverse_edge_rejected(self):
        buf = self.buffer()
        buf._ingest(tf_edge('map', 'odom', 98.0))
        buf._ingest(tf_edge('odom', 'base', 100.0))
        self.assertFalse(buf.can_transform('map', 'base'))
        self.assertFalse(buf.can_transform('base', 'map'))


@unittest.skipUnless(HAS_NUMPY, '主 runtime 没有 numpy；请用主代理提供的 venv 运行 mapper 回归')
class MapperReliability(OfflineCase):
    def setUp(self):
        super().setUp()
        self.sm = load('semantic_v107', 'semantic_mapper.py')
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.params.update({'~save_path': os.path.join(self.tmp.name, 'semantic_map.json'),
                            '~min_persist_obs': 3, '~min_obs_span_sec': 1.0,
                            '~single_obs_static_conf': 0.8, '~slam_type': 'configured-backend',
                            '~slam': 'legacy-backend'})
        self.mapper = self.sm.SemanticMapper()
        self.mapper.origin_received = True
        self.tf = Transform()
        self.tf.header.stamp = Stamp(100.0)
        self.mapper.tf_buffer = NS(lookup_transform=lambda *a: self.tf)
        self.scan = Message(header=NS(stamp=Stamp(100.0)), angle_min=-math.pi,
                            angle_max=math.pi, angle_increment=math.pi / 180,
                            ranges=[2.0] * 361, range_min=0.05, range_max=10.0)
        self.mapper._scan_cb(self.scan)

    @staticmethod
    def det(cx=320):
        return {'label': 'refrigerator', 'confidence': 0.9,
                'bbox': [cx - 30, 100, cx + 30, 400]}

    def packet(self, frame_id=1, capture=100.0, session='A', generation=1):
        return Message(data=json.dumps({'detections': [self.det()], 'frame_width': 640,
                                       'frame_height': 480, 'frame_id': frame_id,
                                       'publisher_session': session, 'model_generation': generation,
                                       'capture_stamp': capture, 'capture_age_sec': 0.0,
                                       'coco_loaded': True, 'coco_inference_ok': True}))

    def entry(self, x, timestamp=100.0, key=('A', 1, 1), yaw=0.0):
        return self.sm.SemanticObjectEntry('refrigerator', x, 0.0, 0.9, timestamp,
                                           radius=0.35, observation_key=key, obj_yaw=yaw)

    def test_scan_before_tf_is_backfilled_on_next_scan(self):
        m = self.mapper
        m._scan_history.clear()
        real_buffer = m.tf_buffer
        m.tf_buffer = None
        m._scan_cb(self.scan)
        self.assertIsNone(m._scan_history[0][2])
        m.tf_buffer = real_buffer
        Stamp.now_sec = 100.1
        newer = copy.deepcopy(self.scan)
        newer.header.stamp = self.tf.header.stamp = Stamp(100.1)
        m._scan_cb(newer)
        self.assertIsNotNone(m._scan_history[0][2])
        m._detection_cb(self.packet(capture=100.))
        self.assertAlmostEqual(m.semantic_map['refrigerator'][0].x, 2.)

    def test_delayed_detection_uses_capture_time_scan_and_pose(self):
        m = self.mapper
        Stamp.now_sec = 100.8
        self.tf.header.stamp = Stamp(100.8)
        self.tf.transform.translation.x = 5.
        newer = copy.deepcopy(self.scan)
        newer.header.stamp = Stamp(100.8)
        newer.ranges = [6.] * 361
        m._scan_cb(newer)
        m._detection_cb(self.packet(capture=100.))
        self.assertAlmostEqual(m.semantic_map['refrigerator'][0].x, 2.)
        self.assertEqual(m._diagnostics['accepted_frame'], 1)
        Stamp.now_sec = 102.
        m._detection_cb(self.packet(2, capture=100.))
        self.assertEqual(m.semantic_map['refrigerator'][0].unique_obs_count, 1)
        self.assertEqual(m._diagnostics['scan_capture_sync'], 1)

    def test_scan_and_pose_tolerances_do_not_add_to_double_tolerance(self):
        m = self.mapper
        m._scan_history.clear()
        self.tf.header.stamp = Stamp(99.8)
        m._scan_cb(self.scan)  # scan=100, TF=99.8: acceptable for scan
        Stamp.now_sec = 100.2
        m._detection_cb(self.packet(capture=100.2))  # TF->image .4: unacceptable
        self.assertEqual(m.semantic_map, {})

    def test_two_observations_retained_as_hint_not_localization_landmark(self):
        m = self.mapper
        m.single_obs_static_conf = 1.1
        m._detection_cb(self.packet())
        m._save_map()
        self.assertNotIn('refrigerator', json.loads(Path(m.save_path).read_text()))
        Stamp.now_sec = 100.6
        self.tf.header.stamp = Stamp(100.6)
        newer = copy.deepcopy(self.scan)
        newer.header.stamp = Stamp(100.6)
        m._scan_cb(newer)
        m._detection_cb(self.packet(2, 100.6))
        m._save_map()
        data = json.loads(Path(m.save_path).read_text())
        e = data['refrigerator'][0]
        self.assertTrue(e['candidate'])
        self.assertFalse(e['verified'])
        self.assertFalse(e['localization_reference'])
        self.assertEqual(e['mobility'], 'stable')
        self.assertTrue(e['requires_visual_confirmation'])
        self.assertEqual(data['_meta']['diagnostics']['projected_object'], 2)

    def test_mobile_and_transient_classification(self):
        m = self.mapper
        for name, expected in [('couch', 2), ('dining table', 2), ('chair', 1),
                               ('cup', 0), ('bottle', 0), ('person', 0)]:
            self.assertEqual(self.sm.CATEGORY_LAYER[name], expected)
        data = json.loads(self.packet().data)
        data['detections'] = [dict(self.det(), label=name) for name in ('cup', 'bottle', 'person')]
        m._detection_cb(Message(data=json.dumps(data)))
        self.assertEqual(m.semantic_map, {})
        self.assertEqual(m._diagnostics['class_or_confidence'], 3)

    def test_closest_missing_pose_does_not_hide_valid_synchronized_sample(self):
        self.mapper._scan_history.append((self.scan, 1000., None, None))
        self.mapper._detection_cb(self.packet())
        self.assertIn('refrigerator', self.mapper.semantic_map)

    def test_left_right_and_mirror_bearing(self):
        left = self.mapper._project_detection(self.det(160), 640, 480)
        right = self.mapper._project_detection(self.det(480), 640, 480)
        self.assertGreater(left[1], 0.0)
        self.assertGreater(left[4], 0.0)
        self.assertLess(right[1], 0.0)
        self.mapper.image_mirrored = True
        mirrored = self.mapper._project_detection(self.det(160), 640, 480)
        self.assertAlmostEqual(mirrored[1], right[1])

    def test_extrinsics_apply_translation_and_yaw_without_guessing(self):
        self.assertEqual(self.mapper.laser_base_x, 0.0)
        self.assertEqual(self.mapper.laser_base_yaw, 0.0)
        self.mapper.camera_laser_yaw_deg = 30.0
        self.mapper.laser_base_yaw = math.pi / 6
        self.mapper.laser_base_x, self.mapper.laser_base_y = 0.2, -0.1
        out = self.mapper._project_detection(self.det(), 640, 480)
        self.assertAlmostEqual(out[0], 1.2)
        self.assertAlmostEqual(out[1], math.sqrt(3) - 0.1)

    def test_duplicate_out_of_order_generation_and_new_session(self):
        m = self.mapper
        m._detection_cb(self.packet())
        m._detection_cb(self.packet())
        Stamp.now_sec = 100.1
        m._detection_cb(self.packet(frame_id=2, capture=100.1))
        m._detection_cb(self.packet(frame_id=1))
        entry = m.semantic_map['refrigerator'][0]
        self.assertEqual(entry.unique_obs_count, 2)
        m._detection_cb(self.packet(frame_id=3, generation=0))
        self.assertEqual(entry.unique_obs_count, 2)
        Stamp.now_sec = 100.2
        m._detection_cb(self.packet(frame_id=1, session='B', capture=100.2))
        self.assertEqual(entry.unique_obs_count, 3)
        self.assertFalse(m._entry_verified(entry))

    def test_time_sync_and_scan_tf_capture_freshness_gates(self):
        for reason in ('capture', 'scan', 'sync', 'tf', 'tf_sync', 'scan_receive'):
            with self.subTest(reason=reason):
                m = self.mapper
                m.semantic_map.clear()
                m._det_highwater.clear()
                self.scan.header.stamp, self.tf.header.stamp = Stamp(100), Stamp(100)
                capture = 100.0
                received = 1000.0
                if reason == 'capture':
                    capture = 98.0
                elif reason == 'scan':
                    self.scan.header.stamp = Stamp(98.0)
                elif reason == 'sync':
                    self.scan.header.stamp = Stamp(99.6)
                elif reason == 'tf':
                    self.tf.header.stamp = Stamp(98.0)
                elif reason == 'tf_sync':
                    self.tf.header.stamp = Stamp(99.6)
                elif reason == 'scan_receive':
                    received = 998.0
                m._scan_history.clear()
                m._scan_received_mono = received
                m._detection_cb(self.packet(capture=capture))
                self.assertEqual(m.semantic_map, {})

    def test_multiple_boxes_same_frame_only_one_vote_per_entry(self):
        data = json.loads(self.packet().data)
        data['detections'] *= 2
        self.mapper._detection_cb(Message(data=json.dumps(data)))
        entry = self.mapper.semantic_map['refrigerator'][0]
        self.assertEqual(entry.obs_count, 1)
        self.assertEqual(entry.unique_obs_count, 1)

    def test_candidate_false_verified_until_three_unique_span_std(self):
        m = self.mapper
        m._detection_cb(self.packet())
        m._save_map()
        with open(m.save_path, encoding='utf-8') as file:
            data = json.load(file)
        item = data['refrigerator'][0]
        self.assertTrue(item['candidate'])
        self.assertFalse(item['verified'])
        self.assertEqual(data['_meta']['slam'], 'configured-backend')
        self.assertEqual(data['_meta']['projection_version'], 'v10.7.0')
        self.assertIn('coordinate_convention', data['_meta'])
        for i, capture in ((2, 100.5), (3, 101.1)):
            Stamp.now_sec = capture
            self.scan.header.stamp = self.tf.header.stamp = Stamp(capture)
            m._scan_cb(self.scan)
            m._detection_cb(self.packet(i, capture))
        self.assertTrue(m._entry_verified(m.semantic_map['refrigerator'][0]))

    def test_verified_floor_cannot_be_bypassed_by_parameter_or_old_counts(self):
        m = self.mapper
        m.min_persist_obs = 1
        entry = self.entry(2.0)
        entry.obs_count, entry.first_seen = 100, 90.0
        self.assertFalse(m._entry_verified(entry))
        entry._observation_keys.add(('A', 1, 2))
        self.assertFalse(m._entry_verified(entry))
        entry._observation_keys.add(('A', 1, 3))
        self.assertTrue(m._entry_verified(entry))
        entry.position_std = m.max_position_std
        self.assertFalse(m._entry_verified(entry))

    def test_online_merge_std_checked_before_mutation(self):
        m = self.mapper
        entry = self.entry(2.0)
        m.semantic_map['refrigerator'] = [entry]
        before = copy.deepcopy(entry.__dict__)
        m._merge_or_add('refrigerator', 2.5, 0.0, 0.95, timestamp=101.0,
                        observation_key=('A', 1, 2))
        self.assertEqual(entry.__dict__, before)
        self.assertEqual(len(m.semantic_map['refrigerator']), 2)

    def test_consolidation_std_rejection_is_non_mutating(self):
        m = self.mapper
        a, b = self.entry(2.0), self.entry(2.5, 101.0, ('A', 1, 2))
        a.obs_count, b.obs_count = 2, 2
        m.semantic_map['refrigerator'] = [a, b]
        before = copy.deepcopy(a.__dict__), copy.deepcopy(b.__dict__)
        self.assertEqual(m._consolidate_clusters(), 0)
        self.assertEqual((a.__dict__, b.__dict__), before)

    def test_accepted_consolidation_updates_latest_pose_time_and_yaw(self):
        m = self.mapper
        a, b = self.entry(2.0), self.entry(2.02, 102.0, ('A', 1, 2), math.pi / 2)
        a.obs_count = b.obs_count = 2
        b.last_seen_pose, b.approach_bearing = {'x': 1.0, 'y': 0.0, 'yaw': 0.2}, 0.3
        m.semantic_map['refrigerator'] = [a, b]
        self.assertEqual(m._consolidate_clusters(), 1)
        self.assertEqual(a.timestamp, 102.0)
        self.assertEqual(a.last_seen_pose, b.last_seen_pose)
        self.assertAlmostEqual(a.yaw, math.pi / 4)
        self.assertEqual(a.approach_bearing, 0.3)
        self.assertEqual(a.region_radius, a.radius)

    def test_same_frame_instances_not_consolidated(self):
        m = self.mapper
        a, b = self.entry(2.0), self.entry(2.02)
        a.obs_count = b.obs_count = 2
        m.semantic_map['refrigerator'] = [a, b]
        self.assertEqual(m._consolidate_clusters(), 0)

    def test_spread_does_not_expand_merge_radius(self):
        entry = self.entry(2.0)
        before = self.mapper._effective_merge_radius('refrigerator', entry, 0.1)
        entry.position_std = 2.0
        after = self.mapper._effective_merge_radius('refrigerator', entry, 4.0)
        self.assertEqual(before, after)

    def test_old_map_counts_do_not_restore_verified(self):
        m = self.mapper
        with open(m.save_path, 'w', encoding='utf-8') as file:
            json.dump({'refrigerator': [{'x': 2.0, 'y': 0.0, 'confidence': 0.9,
                                         'obs_count': 100, 'verified': True}]}, file)
        m.fresh_start = False
        m._load_map()
        entry = m.semantic_map['refrigerator'][0]
        self.assertEqual(entry.unique_obs_count, 0)
        self.assertFalse(m._entry_verified(entry))

    def test_marker_converts_s_to_map_with_yaw(self):
        m = self.mapper
        m.origin = {'x': 1.0, 'y': 2.0, 'yaw': math.pi / 2}
        entry = self.entry(2.0, yaw=0.0)
        m.semantic_map['refrigerator'] = [entry]
        m._publish_markers()
        cube, text = m.marker_pub.msgs[-1].markers
        for marker in (cube, text):
            self.assertEqual(marker.header.frame_id, 'map')
            self.assertAlmostEqual(marker.pose.position.x, 1.0)
            self.assertAlmostEqual(marker.pose.position.y, 4.0)
        self.assertAlmostEqual(self.sm.SemanticMapper._quat_to_yaw(cube.pose.orientation), math.pi / 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
