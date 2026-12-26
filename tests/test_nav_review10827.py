"""Offline regressions for map session teardown and semantic frame/candidate handling."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import test_cruise_v108 as ct


class NavigationReview(unittest.TestCase):
    def setUp(self):
        self.node = ct.tcp.TcpControlServer()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.node.mapping_origin_path = str(self.dir/'origin.json')
        self.node.semantic_map_path = str(self.dir/'semantic_map.json')
        self.node.grid_map_prefix = str(self.dir/'home_map')

    def candidates(self, frame, reference, observations=(4,)):
        data = {'_meta': {'projection_version':'v10.7.0', 'coordinate_frame': frame, 'map_frame': reference},
                'chair': [dict(x=i+1., y=.5, confidence=.8, obs_count=n)
                          for i,n in enumerate(observations)]}
        self.node._read_semantic_map = lambda: data
        return self.node._find_object_candidates('椅子')

    def test_explicit_non_map_reference_rejected_and_slash_normalized(self):
        self.assertEqual(self.candidates('odom','odom'), [])
        self.assertIn('参考系', self.node._semantic_failure_hint('椅子'))
        self.assertEqual(self.candidates('/map', 'map')[0]['mx'], 1.)

    def test_eligible_lower_observation_count_kept_as_alternate(self):
        self.node.patrol_min_obs = 3
        self.assertEqual([c['obs_count'] for c in self.candidates('map','map',(2,5))], [5,2])

    def test_old_map_without_manifest_supported_and_invalid_flags_rejected(self):
        self.assertTrue(self.candidates('map','map'))
        (self.dir/'home_map.meta.json').write_text(json.dumps({'grid_ready':'false'}))
        self.assertFalse(self.node._saved_map_metadata()['grid_ready'])
        self.assertEqual(self.candidates('map','map'), [])

    def test_nonfinite_recorded_origin_falls_back_to_saved_semantic_origin(self):
        Path(self.node.mapping_origin_path).write_text('{"x": 0, "y": 0, "yaw": "nan"}')
        self.node._read_semantic_map = lambda: {'_meta': {'origin_offset': dict(x=1,y=2,yaw=.5)}}
        self.assertEqual(self.node._load_nav_origin(), dict(x=1., y=2., yaw=.5))

    def test_idle_or_old_finish_callback_cannot_change_active_session(self):
        n = self.node
        n.mapping_state = 'completed'
        n._exploration_status_cb(NS(data='EXPLORING'))
        self.assertEqual(n.mapping_state, 'completed')
        n.mapping_proc = object()
        old = object()
        with mock.patch.object(n, '_stop_mapping') as stop:
            n._request_finish_mapping('COMPLETE', old)
            n._fail_mapping('FAILED_TIMEOUT', old)
            stop.assert_not_called()
            self.assertFalse(n.mapping_finishing)

    def test_watcher_cannot_close_different_session_or_during_map_commit(self):
        n = self.node
        old = NS(wait=lambda:0)
        log = mock.Mock()
        n._mapping_logf = log
        n.mapping_proc = mock.Mock()
        n._watch_mapping(old)
        n.mapping_proc = old
        n.mapping_finishing = True
        n._watch_mapping(old)
        log.close.assert_not_called()
        self.assertIs(n.mapping_proc, old)

    def test_save_exception_still_terminates_and_reports_failure(self):
        n = self.node
        proc = mock.Mock()
        n.mapping_proc = proc
        n._mapping_done.clear()
        n._push_mapping_state = mock.Mock()
        with mock.patch.object(ct.tcp.time, 'sleep'), mock.patch.object(
                n, '_grid_map_updated', side_effect=OSError('disk unavailable')), mock.patch.object(
                n, '_terminate_mapping_process', return_value=True) as terminate:
            n._request_finish_mapping()
        terminate.assert_called_once_with(proc)
        self.assertEqual(n._push_mapping_state.call_args[0], ('error',))
        self.assertFalse(n._push_mapping_state.call_args[1]['saved'])
        self.assertTrue(n._mapping_done.is_set())

    def test_unreaped_process_keeps_owner_until_watcher_observes_exit(self):
        n = self.node
        proc = mock.Mock()
        proc.poll.return_value = None
        n.mapping_proc = proc
        n._mapping_done.clear()
        n._push_mapping_state = mock.Mock()
        with mock.patch.object(n, '_terminate_mapping_process', return_value=False):
            n._fail_mapping('FAILED_NO_TF')
        self.assertTrue(n._permit_stopped)
        self.assertEqual(n._push_mapping_state.call_args[0], ('error',))
        self.assertFalse(n._mapping_done.is_set())
        self.assertIs(n.mapping_proc, proc)
        proc.wait.return_value = -9
        n._watch_mapping(proc)
        self.assertTrue(n._mapping_done.is_set())
        self.assertIsNone(n.mapping_proc)
        n._push_mapping_state.assert_called_once()

    def test_grid_changed_after_timeout_is_invalidated_before_owner_release(self):
        n = self.node
        grid = self.dir/'home_map.pgm'
        grid.write_bytes(b'previous grid')
        (self.dir/'home_map.yaml').write_bytes(b'previous metadata')
        n._write_map_metadata(dict(grid_ready=True, semantic_ready=True, pbstream_ready=True))
        n._grid_before_save = n._grid_file_versions()
        n.mapping_proc = proc = mock.Mock()
        proc.poll.return_value = None
        n._mapping_done.clear()
        with mock.patch.object(n, '_terminate_mapping_process', return_value=False):
            n._fail_mapping('FAILED_NO_TF')
        self.assertFalse(n._mapping_done.is_set())
        grid.write_bytes(b'late write to the grid only')
        n._watch_mapping(proc)
        self.assertTrue(n._mapping_done.is_set())
        restored = ct.tcp.TcpControlServer()
        restored.grid_map_prefix = n.grid_map_prefix
        meta = restored._saved_map_metadata()
        self.assertFalse(meta['grid_ready'])
        self.assertFalse(meta['semantic_ready'])
        self.assertFalse(meta['pbstream_ready'])

    def test_abnormal_exit_invalidates_changed_origin_but_preserves_untouched_set(self):
        n = self.node
        for changed in (False, True):
            with self.subTest(changed=changed):
                n._write_map_metadata(dict(grid_ready=True))
                n._grid_before_save = n._grid_file_versions()
                n._other_map_files_at_start = n._other_map_file_versions()
                if changed:
                    Path(n.mapping_origin_path).write_text('{"x":1,"y":2,"yaw":0}')
                proc = mock.Mock()
                n.mapping_proc = proc
                n._watch_mapping(proc)
                self.assertEqual(n._saved_map_metadata()['grid_ready'], not changed)

    def test_kill_wait_uses_finite_budget_for_all_signals(self):
        n = self.node
        proc = mock.Mock()
        proc.wait.side_effect = ct.tcp.subprocess.TimeoutExpired('roslaunch', 5)
        with mock.patch.object(ct.tcp.os, 'getpgid', create=True, return_value=7), mock.patch.object(
                ct.tcp.os, 'killpg', create=True) as kill:
            self.assertFalse(n._terminate_mapping_process(proc))
        self.assertEqual(kill.call_count, 3)
        self.assertEqual([args[1]['timeout'] for args in proc.wait.call_args_list], [20,8,5])

    def test_owner_waits_for_metadata_and_terminal_state_after_process_exit(self):
        n = self.node
        polled = threading.Event()
        def poll():
            polled.set()
            return 0
        n._start_mapping = lambda:True
        n.mapping_proc = NS(poll=poll)
        n._mapping_done.clear()
        done = threading.Event()
        def run():
            n._mapping_task_worker()
            done.set()
        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        try:
            self.assertTrue(polled.wait(2.))
            self.assertFalse(done.wait(.1))
        finally:
            n._mapping_done.set()
            worker.join(2.)
        self.assertTrue(done.is_set())


if __name__ == '__main__':
    unittest.main()
