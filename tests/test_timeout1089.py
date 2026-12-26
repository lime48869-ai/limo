import importlib.util
import json
import math
import pathlib
import tempfile
import types
import unittest
from unittest import mock
import yaml
import test_cruise_v108 as ct
from task_progress import GoalProgress

ROOT=pathlib.Path(__file__).resolve().parents[1]
class TimeoutTests(unittest.TestCase):
    def test_timeout_routes_to_partial_save_once(self):
        n=ct.tcp.TcpControlServer();n.mapping_proc=object()
        with mock.patch.object(n,'_stop_mapping') as stop:
            n._fail_mapping('FAILED_TIMEOUT');n._fail_mapping('FAILED_TIMEOUT')
            stop.assert_called_once()
            self.assertTrue(stop.call_args.kwargs['save'])
            self.assertIn('部分地图',stop.call_args.kwargs['partial_reason'])

    def run_save(self, success):
        n=ct.tcp.TcpControlServer();events=[];messages=[];updated=[False]
        n.mapping_proc=types.SimpleNamespace(pid=123,wait=lambda **k:events.append('exit'))
        n._push_mapping_state=lambda state,**kw:messages.append(dict(state=state,**kw))
        n._grid_map_updated=lambda:updated[0]
        def grid():events.append('grid');updated[0]=success;return success
        n._bridge_save_gridmap=grid
        n._bridge_save_pbstream=lambda:events.append('pbstream')
        n.slam_type='cartographer';n.mapping_progress=.42
        with tempfile.TemporaryDirectory() as tmp:
            n.grid_map_prefix=str(pathlib.Path(tmp)/'home_map')
            n.semantic_map_path=str(pathlib.Path(tmp)/'semantic_map.json')
            pathlib.Path(n.semantic_map_path).write_text(json.dumps({'_meta': {}}))
            with mock.patch.object(ct.tcp.time,'sleep'), mock.patch.object(ct.tcp.os,'getpgid',return_value=123,create=True), mock.patch.object(ct.tcp.os,'killpg',side_effect=lambda *a:events.append('kill'),create=True):
                n._stop_mapping(save=True,partial_reason='超时，部分地图')
            metadata=pathlib.Path(n.grid_map_prefix+'.meta.json')
            if success:
                self.assertTrue(metadata.exists())
                self.assertTrue(json.loads(metadata.read_text(encoding='utf-8'))['partial'])
        self.assertLess(events.index('grid'),events.index('kill'))
        if success:
            self.assertLess(events.index('pbstream'),events.index('kill'))
        else:
            self.assertNotIn('pbstream',events)
        self.assertNotIn('finish',[m.data for m in n.explore_cmd_pub.msgs])
        return messages[-1]

    def test_timeout_saves_grid_and_pbstream_before_exit_without_complete_signal(self):
        m=self.run_save(True)
        self.assertEqual(m['state'],'completed');self.assertTrue(m['saved'])
        self.assertTrue(m['partial']);self.assertFalse(m['coverage_complete'])
        self.assertEqual(m['progress'],.42)
        self.assertFalse(m['semantic_ready'])
        self.assertIn('没有可用家具坐标', m['message'])

    def test_failed_map_write_reports_error(self):
        m=self.run_save(False)
        self.assertEqual(m['state'],'error');self.assertFalse(m['saved'])

    def test_monitor_saves_on_timeout_but_not_pose_failure(self):
        spec=importlib.util.spec_from_file_location('monitor1089',ROOT/'src/explore_monitor.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        n=mod.ExploreMonitor.__new__(mod.ExploreMonitor)
        n.map_saved=False;n.save_path='unused';n._save_map=mock.Mock()
        n._status_cb(types.SimpleNamespace(data='FAILED_TIMEOUT'))
        n._save_map.assert_called_once()
        n._save_map.reset_mock();n._status_cb(types.SimpleNamespace(data='FAILED_NO_TF'))
        n._save_map.assert_not_called()

    def test_shared_local_costmap_uses_plan_frame_and_wheel_odometry(self):
        local=yaml.safe_load((ROOT/'config/local_costmap_params.yaml').read_text(encoding='utf-8'))['local_costmap']
        self.assertEqual(local['global_frame'],'map');self.assertTrue(local['rolling_window'])
        for name in ('teb_local_planner_explore_safe.yaml','teb_local_planner_params.yaml'):
            teb=yaml.safe_load((ROOT/'config'/name).read_text(encoding='utf-8'))['TebLocalPlannerROS']
            self.assertEqual(teb['map_frame'],'map');self.assertEqual(teb['odom_topic'],'odom')
            self.assertEqual(teb['xy_goal_tolerance'],.1)

class GoalProgressTests(unittest.TestCase):
    def test_rotation_far_from_goal_no_longer_counts_as_advancing(self):
        p=GoalProgress((2.,0.,0.))
        for t in range(20):self.assertFalse(p.stalled((0.,0.,t*.2),t))
        self.assertTrue(p.stalled((0.,0.,4.),20.))

    def test_slow_translation_and_final_heading_improvement(self):
        p=GoalProgress((2.,0.,0.))
        for t in range(51):self.assertFalse(p.stalled((t*.04,0.,0.),t))
        p=GoalProgress((0.,0.,0.))
        for t in range(30):self.assertFalse(p.stalled((.1,0.,1.5-t*.05),t))

    def test_back_and_forth_dither_does_not_reset_forever(self):
        p=GoalProgress((2.,0.,0.))
        for t in range(20):self.assertFalse(p.stalled((.03*(t%2),0.,0.),t))
        self.assertTrue(p.stalled((0.,0.,0.),20.))

if __name__=='__main__':unittest.main()
