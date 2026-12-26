"""Cross-check production task entry points and on-disk map provenance."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import test_cruise_v108 as ct


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.node = ct.tcp.TcpControlServer()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.prefix = Path(self.tmp.name) / 'home_map'
        self.node.grid_map_prefix = str(self.prefix)
        self.node.semantic_map_path = str(self.prefix.with_name('semantic_map.json'))

    def test_grid_requires_both_files_from_current_session(self):
        grid, yaml = (self.prefix.with_suffix(s) for s in ('.pgm', '.yaml'))
        yaml.write_bytes(b'old')
        self.node._grid_before_save = self.node._grid_file_versions()
        grid.write_bytes(b'new-grid')
        self.assertFalse(self.node._grid_map_updated())
        yaml.write_bytes(b'')
        self.assertFalse(self.node._grid_map_updated())
        yaml.write_bytes(b'new-yaml')
        self.assertTrue(self.node._grid_map_updated())

    def test_manual_save_and_coverage_finish_use_different_metadata(self):
        for event, partial, notify in ((None, True, True), ('MANUAL_FINISH', True, False),
                                        ('COMPLETE', False, False)):
            with self.subTest(event=event):
                n = self.node
                n.mapping_proc = NS(pid=111, wait=lambda **kwargs: None)
                n.mapping_finishing = False
                n.mapping_progress = .43
                n._two_pass_explorer = True
                n._grid_map_updated = lambda: True
                n._push_mapping_state = mock.Mock()
                n.slam_type = 'gmapping'
                n.explore_cmd_pub.msgs.clear()
                with mock.patch.object(ct.tcp.os, 'killpg', create=True), mock.patch.object(
                        ct.tcp.os, 'getpgid', return_value=111, create=True), mock.patch.object(ct.tcp.time, 'sleep'):
                    n._request_finish_mapping(event)
                meta = json.loads(self.prefix.with_suffix('.meta.json').read_text('utf8'))
                self.assertEqual(meta['partial'], partial)
                self.assertEqual(meta['coverage_complete'], not partial)
                self.assertEqual(bool(n.explore_cmd_pub.msgs), notify)
                self.assertEqual(n._push_mapping_state.call_args[1]['progress'], .43 if partial else 1.)

    def test_partial_grid_write_prevents_navigation_after_restart(self):
        n = self.node
        pgm, yaml = (self.prefix.with_suffix(s) for s in ('.pgm', '.yaml'))
        pgm.write_bytes(b'old-grid')
        yaml.write_bytes(b'old-yaml')
        n._grid_before_save = n._grid_file_versions()
        pgm.write_bytes(b'new-grid-only')
        n.mapping_proc = NS(pid=111, wait=lambda **kwargs: None)
        n.slam_type = 'cartographer'
        n._bridge_save_gridmap = mock.Mock(return_value=False)
        n._bridge_save_pbstream = mock.Mock()
        with mock.patch.object(ct.tcp.os, 'killpg', create=True), mock.patch.object(
                ct.tcp.os, 'getpgid', return_value=111, create=True), mock.patch.object(ct.tcp.time, 'sleep'):
            n._stop_mapping(save=True, partial_reason='主动收尾')
        n._bridge_save_pbstream.assert_not_called()
        self.assertIs(n._saved_map_metadata()['grid_ready'], False)
        restarted = ct.tcp.TcpControlServer()
        restarted.grid_map_prefix = n.grid_map_prefix
        restarted._push_json = mock.Mock()
        with mock.patch.object(ct.tcp.subprocess, 'Popen') as spawn:
            self.assertFalse(restarted._start_nav_locked())
            spawn.assert_not_called()
        self.assertIn('未成对', restarted._push_json.call_args[0][0]['message'])

    def test_old_state_cannot_pass_as_new_or_overwrite_on_error(self):
        state = self.prefix.with_suffix('.pbstream')
        state.write_bytes(b'previous')
        for mode, ok in [('service-error', False), ('no-file', False), ('valid', True)]:
            def call(name, typ):
                def rpc(**fields):
                    code = 0
                    if name == '/write_state':
                        staged = Path(fields['filename'])
                        self.assertNotEqual(state, staged)
                        if mode != 'no-file':
                            staged.write_bytes(b'current')
                        if mode == 'service-error':
                            code = 9
                    return NS(status=NS(code=code, message='status'))
                return rpc
            with mock.patch.object(ct.tcp, '_FinishTraj', object()), mock.patch.object(ct.tcp, '_WriteState', object()), mock.patch.object(ct.tcp.rospy, 'ServiceProxy', side_effect=call, create=True), mock.patch.object(ct.tcp.rospy, 'wait_for_service', create=True), mock.patch.object(ct.tcp.time, 'sleep'):
                self.assertEqual(self.node._bridge_save_pbstream(), ok)
            self.assertEqual(state.read_bytes(), b'current' if ok else b'previous')

    def test_semantic_unavailable_blocks_leftover_furniture(self):
        n = self.node
        n._read_semantic_map = lambda: {'_meta': {'projection_version': 'v10.7.0'},
            'refrigerator': [{'x': 1., 'y': 1., 'obs_count': 3, 'confidence': .9}]}
        self.assertTrue(n._find_object_candidates('冰箱'))
        self.prefix.with_suffix('.meta.json').write_text('{"semantic_ready":false}')
        self.assertEqual(n._find_object_candidates('冰箱'), [])
        self.assertIn('本轮', n._semantic_failure_hint('冰箱'))

    def test_patrol_identity_and_target_scope(self):
        n = self.node
        n._load_nav_origin = lambda: None
        def candidates(cat):
            uid = {'refrigerator':'r1', 'fridge':'r1', 'microwave':'m1'}.get(cat)
            return [dict(mx=1., my=1., label=cat, entry={'instance_uid':uid})] if uid else []
        n._find_object_candidates = candidates
        points = n._build_patrol_points()
        self.assertEqual(len(points), 2)
        calls = []
        n._navigate_object_region = lambda *args: ('HANDOFF', '')
        def dock(*args):
            calls.append((n._dock_map_target, n._dock_map_uid))
            return True, 'confirmed'
        n._visual_servo_dock = dock
        n.patrol_dwell = 0.
        n._patrol_points_vision(points, len(points))
        self.assertEqual(calls, [((1., 1.), 'r1'), ((1., 1.), 'm1')])
        self.assertIsNone(n._dock_map_target)
        self.assertIsNone(n._dock_map_uid)

    def test_area_goal_preserves_stored_heading(self):
        n = self.node
        n._start_nav = lambda: True
        n._send_goal_and_wait = mock.Mock(return_value=(True, 'ok'))
        n._goto_area_point((.5, 1., 'start', {'area':True, 'yaw':1.2}))
        n._send_goal_and_wait.assert_called_once_with(.5, 1., 1.2)

    def test_cruise_terminal_lock_stops_before_next_waypoint(self):
        import numpy as np
        n = self.node
        n.robot_pose = dict(x=1., y=1., yaw=0.)
        n._latest_grid = ct.grid(np.zeros((60,80)))
        n._pose_fresh = n._health_ok = n._start_nav = lambda: True
        n._push_json = mock.Mock()
        n._send_goal_once = mock.Mock(return_value=(False, 'OBSTACLE'))
        n._retreat_advice.forward_lock = lambda now: 'forward_response_low'
        n._release_forward_lock = mock.Mock(side_effect=ct.tcp.ForwardLockError('未解锁'))
        n._patrol_worker('cruise')
        n._release_forward_lock.assert_called_once()
        n._send_goal_once.assert_called_once()
        self.assertEqual(n._push_json.call_args[0][0]['state'], 'error')
        self.assertFalse(n.patrol_active)


if __name__ == '__main__':
    unittest.main()
