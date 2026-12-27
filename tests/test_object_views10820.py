import json
from pathlib import Path
import unittest
from unittest import mock
import test_cruise_v108 as ct


class ViewTests(unittest.TestCase):
    def setUp(self):
        n = self.n = ct.tcp.TcpControlServer()
        n._stationary_target_check = lambda cats: (False, None)
        n._cancelled = lambda: False
        n._pose_fresh = lambda: True
        n._health_ok = lambda: True
        n.robot_pose = {'x': 1., 'y': 1., 'yaw': 0.}
        n._last_object_view = (1., 1., 0.)
        n._object_approach_goals = lambda *a: [(1.,1.,0.), (2.,1.,0.), (1.,2.,0.)]
        n._send_coarse_goal_and_wait = mock.Mock(return_value=('ARRIVED', 'coarse'))
        n._visual_servo_dock = mock.Mock(return_value=(True, 'visual confirmed'))

    def test_other_view_then_visual_success(self):
        self.assertTrue(self.n._retry_object_views(.11,.30,{},'refrigerator',[])[0])
        self.assertEqual(self.n._send_coarse_goal_and_wait.call_args.args[:2], (2.,1.))
        self.n._visual_servo_dock.assert_called_once()

    def test_two_distinct_views_no_false_arrival(self):
        self.n._visual_servo_dock.return_value = (False, 'lost')
        self.assertFalse(self.n._retry_object_views(.11,.30,{},'refrigerator',[])[0])
        calls = self.n._send_coarse_goal_and_wait.call_args_list
        self.assertEqual([c.args[:2] for c in calls], [(2.,1.),(1.,2.)])
        self.assertEqual(self.n._visual_servo_dock.call_count, 2)

    def test_cancel_after_motion_does_not_start_servo(self):
        def send(*a, **k):
            self.n._cancelled = lambda: True
            return 'ARRIVED', 'cancelled concurrently'
        self.n._send_coarse_goal_and_wait.side_effect = send
        self.assertFalse(self.n._retry_object_views(.11,.30,{},'refrigerator',[])[0])
        self.n._visual_servo_dock.assert_not_called()

    def test_no_reachable_view_or_unhealthy_sends_nothing(self):
        self.n._object_approach_goals = lambda *a: []
        self.assertFalse(self.n._retry_object_views(.11,.30,{},'refrigerator',[])[0])
        self.n._send_coarse_goal_and_wait.assert_not_called()
        self.n._health_ok = lambda: False
        self.assertFalse(self.n._retry_object_views(.11,.30,{},'refrigerator',[])[0])

    def test_actual_user_map_is_readable_single_fridge_hint(self):
        data=json.loads((Path(__file__).parent/'fixtures/semantic_map10819.json').read_text('utf-8'))
        self.n._read_semantic_map = lambda: data
        self.n._load_nav_origin = lambda: self.n.nav_origin
        self.n.nav_origin = data['_meta']['origin_offset']
        found = self.n._find_object('导航到冰箱')
        self.assertIsNotNone(found)
        self.assertEqual(found[3]['confidence'], .8)
        self.assertEqual(found[3]['obs_count'], 1)
        self.assertFalse(found[3]['verified'])

    def test_worker_recovers_after_first_view_docking_fails(self):
        n=self.n
        n._switch_detection_model=lambda mode: None
        n._set_detection_runtime=lambda enabled: None
        n._start_nav=lambda: True
        n._reloc_seen_bearing=None
        n._find_object_candidates=lambda query: []
        n._navigate_object_region=lambda *args: ('ARRIVED','first view')
        n._bounded_visual_search=lambda cats: (False,None)
        n._visual_servo_dock.side_effect=[(False,'lost at first view'),(True,'confirmed at second view')]
        messages=[]
        n._push_json=messages.append
        n._goto_worker_vision('冰箱', (.11,.30,'refrigerator',{}))
        self.assertEqual(n._visual_servo_dock.call_count,2)
        n._send_coarse_goal_and_wait.assert_called_once()
        self.assertEqual(messages[-1]['state'],'arrived')

    def test_retry_view_blocks_immediate_rehandoff_until_relocated(self):
        n = self.n
        n.move_base_client = mock.Mock()
        n._cancel_goals = mock.Mock()
        n._should_handoff_now = lambda cats: True
        n._frames_target_seen = lambda cats: 2
        steps = [0]
        def wait_res(_dur):
            steps[0] += 1
            if steps[0] == 1:
                n.robot_pose = {'x': 1.10, 'y': 1.0, 'yaw': 0.}  # only 0.10m from failed origin
                return False
            if steps[0] == 2:
                n.robot_pose = {'x': 1.60, 'y': 1.0, 'yaw': 0.}  # 0.60m >= 0.45m relocated
                return False
            return True
        n.move_base_client.wait_for_result.side_effect = wait_res
        n._handoff_block_origin = (1.0, 1.0)
        try:
            status, _ = n._send_coarse_goal_once(2.0, 1.0, 0.0, ['refrigerator'], timeout=10.0)
        finally:
            n._handoff_block_origin = None
        self.assertEqual(status, 'HANDOFF')
        self.assertEqual(steps[0], 2)  # did NOT handoff at 0.0m or 0.10m, only after >=0.45m


if __name__ == '__main__': unittest.main()
