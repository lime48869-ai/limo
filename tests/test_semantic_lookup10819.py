# -*- coding: utf-8 -*-
"""Actual mapper JSON -> bridge lookup -> vision worker (ROS/motion mocked)."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import test_cruise_v108 as ct

HERE = Path(__file__).parent
ns = {'__file__': str(HERE/'test_semantic_mapper_v104.py'), '__name__': 'mapper_harness'}
exec(compile((HERE/'test_semantic_mapper_v104.py').read_text('utf-8').split('passed = 0')[0],
             'mapper_harness', 'exec'), ns)
mapper_module = ns['mod']


class SemanticLookupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/'semantic_map.json'
        ns['_PARAMS'].clear()
        ns['_PARAMS'].update({'~save_path': str(self.path), '~single_obs_static_conf': .75})
        self.mapper = mapper_module.SemanticMapper()
        self.mapper._merge_or_add('refrigerator', 1.72, .15, .82,
                                  {'x': 0., 'y': 0., 'yaw': 0.},
                                  observation_key=('session', 1, 10))
        self.mapper._save_map()
        self.data = json.loads(self.path.read_text('utf-8'))
        self.n = ct.tcp.TcpControlServer()
        self.n._stationary_target_check = lambda cats: (False, None)
        self.n.semantic_map_path = str(self.path)
        self.n._load_nav_origin = lambda: self.n.nav_origin
        self.n._pose_fresh = lambda: False
        self.n.nav_origin = {'x': 0., 'y': 0., 'yaw': 0.}
        self.messages = []
        self.n._push_json = self.messages.append

    def save(self):
        self.path.write_text(json.dumps(self.data), encoding='utf-8')

    def test_actual_mapper_single_hint_roundtrip_aliases_and_patrol(self):
        e = self.data['refrigerator'][0]
        self.assertEqual(e['obs_count'], 1)
        self.assertTrue(e['candidate'])
        self.assertFalse(e['verified'])
        for query in ('冰箱', '导航到冰箱', 'refrigerator'):
            found = self.n._find_object(query)
            self.assertIsNotNone(found)
            self.assertEqual(found[:3], (1.72, .15, 'refrigerator'))
        self.assertEqual(self.n._build_patrol_points()[0]['label'], 'refrigerator')
        self.assertFalse(self.n._find_object('冰箱')[3]['verified'])

    def test_old_reader_reproduces_rejection_of_saved_single_hint(self):
        e = self.data['refrigerator'][0]
        # Exact v18 admission expression: reproduces mismatch, no ROS needed.
        old_ok = (isinstance(e, dict) and int(e.get('obs_count', 0)) >= 2
                  and float(e.get('confidence', 0)) >= self.n.target_confidence
                  and all(math.isfinite(float(e[k])) for k in ('x', 'y', 'confidence')))
        self.assertFalse(old_ok)
        self.assertTrue(self.n._semantic_entry_ok(e, 'refrigerator'))

    def test_multiframe_moderate_confidence_still_usable(self):
        self.mapper.semantic_map.clear()
        for i in range(2):
            self.mapper._merge_or_add('refrigerator', 1.72, .15, .6,
                                      {'x': 0., 'y': 0., 'yaw': 0.},
                                      timestamp=1000.+i, observation_key=('multi', 1, i))
        self.mapper._save_map()
        found = self.n._find_object('冰箱')
        self.assertIsNotNone(found)
        self.assertEqual(found[3]['unique_obs_count'], 2)
        self.assertEqual(found[3]['confidence'], .6)

    def test_single_hint_requires_evidence_not_just_label_or_verified(self):
        original = copy.deepcopy(self.data)
        for changes in ({'candidate': False}, {'verified': True}, {'confidence': .74},
                        {'mobility': 'movable'}, {'layer': 1}, {'unique_obs_count': 0},
                        {'requires_visual_confirmation': False}, {'position_std': .25}):
            with self.subTest(changes=changes):
                self.data = copy.deepcopy(original)
                self.data['refrigerator'][0].update(changes)
                self.save()
                self.assertIsNone(self.n._find_object('冰箱'))
                self.assertIn('目标类别存在', self.n._semantic_failure_hint('冰箱'))
        self.data = copy.deepcopy(original)
        self.data['chair'] = self.data.pop('refrigerator')
        self.save()
        self.assertIsNone(self.n._find_object('椅子'))

    def test_malformed_record_does_not_hide_valid_sibling(self):
        self.data['refrigerator'].insert(0, {'x': 'bad', 'obs_count': 5})
        self.save()
        self.assertIsNotNone(self.n._find_object('冰箱'))
        self.assertEqual(len(self.n._semantic_lookup['rejected']), 1)
        for broken in (None, {}, [], [{'x': float('nan'), 'y': 1., 'confidence': .9, 'obs_count': 2}]):
            self.data['refrigerator'] = broken
            self.save()
            self.assertIsNone(self.n._find_object('冰箱'))
            self.assertIn('目标类别存在', self.n._semantic_failure_hint('冰箱'))

    def test_projection_empty_missing_and_read_error_are_distinct(self):
        for meta in ({'projection_version': 'old'}, None):
            self.data['_meta'] = meta
            self.save()
            self.assertIsNone(self.n._find_object('冰箱'))
            self.assertIn('投影版本不兼容', self.n._semantic_failure_hint('冰箱'))
        self.data = {'_meta': {'projection_version': 'v10.7.0'}}
        self.save()
        self.n._find_object('冰箱')
        self.assertIn('语义地图为空', self.n._semantic_failure_hint('冰箱'))
        self.data['chair'] = []
        self.save()
        self.n._find_object('冰箱')
        self.assertIn('没有目标类别', self.n._semantic_failure_hint('冰箱'))
        self.path.write_text('{bad', encoding='utf-8')
        self.n._find_object('冰箱')
        self.assertIn('读取失败', self.n._semantic_failure_hint('冰箱'))

    def test_single_hint_reaches_coarse_navigation_but_no_false_arrival(self):
        n = self.n
        n._switch_detection_model = lambda mode: None
        n._set_detection_runtime = lambda enabled: None
        n._reloc_seen_bearing = None
        n._start_nav = mock.Mock(return_value=True)
        n._navigate_object_region = mock.Mock(return_value=('ARRIVED', 'coarse only'))
        n._visual_servo_dock = mock.Mock(return_value=(False, 'target not confirmed'))
        n._bounded_visual_search = mock.Mock(return_value=(False, None))
        n._goto_worker_vision('导航到冰箱', n._find_object('导航到冰箱'))
        n._start_nav.assert_called_once()
        n._navigate_object_region.assert_called_once()
        self.assertEqual(n._navigate_object_region.call_args.args[:2], (1.72, .15))
        n._visual_servo_dock.assert_called_once()
        self.assertFalse(any(m.get('state') == 'arrived' for m in self.messages))
        self.assertEqual(self.messages[-1]['state'], 'failed')

    def test_vision_failure_message_never_calls_existing_class_missing(self):
        self.data['refrigerator'][0]['confidence'] = .6
        self.save()
        n = self.n
        n._switch_detection_model = lambda mode: None
        n._set_detection_runtime = lambda enabled: None
        n._start_360_visual_search = lambda cats: (False, None)
        n._goto_worker_vision('冰箱', n._find_object('冰箱'))
        self.assertIn('目标类别存在', self.messages[-1]['message'])
        self.assertNotIn('没有目标类别', self.messages[-1]['message'])


if __name__ == '__main__':
    unittest.main()
