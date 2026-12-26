# -*- coding: utf-8 -*-
"""v10.7.0 跨节点/探索取消回归；只用标准库桩，不启动 ROS 或硬件。

取消用例不执行 numpy 栅格算法；缺 numpy 时仅为加载源码提供占位模块，
几何算法仍必须由原 test_frontier_v10.py 在真实 numpy 环境独立验证。
"""
import importlib.util
import json
import math
import os
import sys
import threading
import types
import unittest

import test_cmd_vel_safety_gate as gt
import test_laser_safety_stop as lt

Clock, String = gt.Clock, gt.String


class GoalStatus:
    ACTIVE, SUCCEEDED, ABORTED, REJECTED = 1, 3, 4, 5
    PREEMPTED, RECALLED, LOST = 2, 8, 9
    to_string = staticmethod(str)


class Goal:
    def __init__(self):
        self.target_pose = types.SimpleNamespace(
            header=types.SimpleNamespace(frame_id='', stamp=None),
            pose=types.SimpleNamespace(position=types.SimpleNamespace(x=0., y=0.),
                                       orientation=types.SimpleNamespace(z=0., w=1.)))


class Client:
    def __init__(self, *args):
        self.sent = []
        self.cancel_count = 0
        self.result = GoalStatus.ACTIVE
        self.on_send = None

    def wait_for_server(self, **kwargs):
        return True

    def send_goal(self, goal):
        self.sent.append(goal)
        if self.on_send:
            self.on_send()

    def cancel_goal(self):
        self.cancel_count += 1

    def get_state(self):
        return self.result


ros = types.ModuleType('rospy')
ros.Time = gt.Stamp
ros.Duration = lambda value: value
ros.get_param = lambda name, default=None: default
ros.Publisher = gt.Collector
ros.Subscriber = lambda *args, **kwargs: None
ros.is_shutdown = lambda: False
for name in ('logwarn', 'loginfo', 'logerr', 'logwarn_throttle', 'loginfo_throttle'):
    setattr(ros, name, lambda *args, **kwargs: None)
# 临时替换导入所需 ROS 包，已经加载的 gate/laser 保留各自桩引用。
previous = {}
packages = {
    'rospy': ros,
    'actionlib': types.SimpleNamespace(SimpleActionClient=Client),
    'actionlib_msgs.msg': types.SimpleNamespace(GoalStatus=GoalStatus),
    'move_base_msgs.msg': types.SimpleNamespace(MoveBaseAction=object, MoveBaseGoal=Goal),
    'nav_msgs.msg': types.SimpleNamespace(OccupancyGrid=object, Odometry=object),
    'geometry_msgs.msg': types.SimpleNamespace(Twist=gt.Twist),
    'std_msgs.msg': types.SimpleNamespace(String=String, Float32=String),
    'tf2_ros': types.SimpleNamespace(),
    'simple_tf': types.SimpleNamespace(),
}
try:
    import numpy
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False
    packages['numpy'] = types.ModuleType('numpy')
for name, value in packages.items():
    previous[name] = sys.modules.get(name)
    sys.modules[name] = value
spec = importlib.util.spec_from_file_location('frontier_cancel_v107',
    os.path.join(gt.HERE, '..', 'src', 'frontier_explorer_v10.py'))
frontier = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(frontier)
finally:
    for name, value in previous.items():
        if value is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = value
frontier.time = types.SimpleNamespace(monotonic=lambda: Clock.now)
FE = frontier.FrontierExplorerV10


def make_frontier():
    node = FE()
    node._permit_cb(String(json.dumps({'cmd': 'resume', 'epoch': 1})))
    node._recover_obstacle = lambda: False  # recovery dynamics tested with advancing clock in test_task_progress1086
    node.init_scan = False
    node._reset_run()
    node._safety_health_cb(String(json.dumps({
        'healthy': True, 'front_clear': True, 'rear_clear': False,
        'spin_clear': True, 'mode': 'normal'})))
    node._compute_coverage = lambda: 0.0
    return node


def candidate(narrow=False):
    return {'wx': 1., 'wy': 2., 'yaw': 0., 'path_len_m': 1., 'narrow': narrow}


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        Clock.now = 100.
        gt.rospy.get_param = lambda name, default=None: default
        ros.get_param = lambda name, default=None: default

    def test_initial_spin_is_optional_when_only_forward_is_available(self):
        node = make_frontier()
        node.init_scan = True
        node.safety_health['spin_clear'] = False
        node._spin_in_place = lambda *args: self.fail('must not rotate with side gaps')
        self.assertTrue(node._do_init_scan())
        node.safety_health['front_clear'] = False
        self.assertFalse(node._do_init_scan())

    def test_route_detects_narrow_door_before_wide_goal(self):
        import numpy as np
        grid = np.zeros((40, 60), dtype=int)
        grid[:, 30] = 100
        grid[16:24, 30] = 0  # .40m doorway with a wide room on either side
        _, dist = FE.flood_fill_reachable(grid, 10, 20, 60, 40)
        self.assertGreater(FE.estimate_opening_width(grid, 50, 20, .05), .5)
        self.assertAlmostEqual(FE.route_opening_width(grid, 50, 20, .05, dist), .4)
        self.assertEqual(FE.classify_opening(.4), 'narrow')

    def test_probability_grid_creates_real_frontiers(self):
        import numpy as np
        node = make_frontier()
        raw = np.full((40, 40), -1, dtype=int)
        raw[5:35, 5:35] = 15
        info = types.SimpleNamespace(width=40, height=40, resolution=.05,
            origin=types.SimpleNamespace(position=types.SimpleNamespace(x=0., y=0.)))
        node._map_cb(types.SimpleNamespace(data=raw.ravel().tolist(), info=info))
        self.assertEqual(int(np.count_nonzero(node.map == 0)), 900)
        self.assertTrue(FE.detect_frontiers(node.map, 40, 40, 5))
        raw[10, 10], raw[10, 11], raw[10, 12] = 25, 26, 100
        node._map_cb(types.SimpleNamespace(data=raw.ravel().tolist(), info=info))
        self.assertEqual(node.map[10, 10], 0)
        self.assertEqual(node.map[10, 11], 100)
        self.assertEqual(node.map[10, 12], 100)
        raw[10, 10] = 256
        node._map_cb(types.SimpleNamespace(data=raw.ravel().tolist(), info=info))
        self.assertIsNone(node.map)

    def test_denied_rescan_consumes_one_attempt(self):
        node = make_frontier()
        node.safety_health['spin_clear'] = False
        node._spin_in_place = lambda *args: self.fail('denied spin must not run')
        self.assertFalse(node._do_rescan())
        self.assertTrue(node.rescan_done)
        node.safety_health['spin_clear'] = True
        self.assertFalse(node._do_rescan())

    def test_cross_node_front_block_manual_escape_and_corner_stop(self):
        laser = lt.ready_laser([1.] * 90 + [.15] + [1.] * 90)
        gate = gt.make_gate()
        gate._trail_cb(lt.odom(0.))
        gate._health_cb(laser.health_pub.msgs[-1])
        out = gt.send(gate, 'nav', .001, .3)
        self.assertEqual((out.linear.x, out.angular.z), (0, .3))
        self.assertEqual(gt.send(gate, 'manual', -.1).linear.x, -.1)
        values = [1.] * 181
        values[0] = .10
        values[90] = .15
        Clock.now += .05
        laser._scan_cb(lt.scan(values))
        gate._health_cb(laser.health_pub.msgs[-1])
        out = gt.send(gate, 'manual', -.1, .3)
        self.assertEqual((out.linear.x, out.angular.z), (-.1, 0))

    def test_cross_node_stale_and_permit_stop_override_all_channels(self):
        laser = lt.ready_laser()
        gate = gt.make_gate()
        gate._health_cb(laser.health_pub.msgs[-1])
        gt.send(gate, 'nav', .1)
        Clock.now += .31
        laser._health_tick(None)
        gate._health_cb(laser.health_pub.msgs[-1])
        for source in gt.mod.PRIORITY:
            out = gt.send(gate, source, -.1, .3)
            self.assertEqual((out.linear.x, out.angular.z), (0, 0))
        gt.permit(gate, 'stop', 1)
        gt.permit(gate, 'resume', 1)
        self.assertTrue(gate.stop_latched)

    def test_unhealthy_commands_cannot_replay_on_recovery(self):
        gate = gt.make_gate()
        gt.health(gate, healthy=False)
        gt.send(gate, 'manual', .1)
        gt.health(gate)
        gate._tick(None)
        self.assertEqual(gate.pub.msgs[-1].linear.x, 0)

    def test_stop_during_spin_no_more_motion(self):
        node = make_frontier()
        node._odom_cb(lt.odom(0.))
        original = node.cmd_pub.publish
        stopped_at = []

        def publish(msg):
            original(msg)
            if msg.angular.z and not stopped_at:
                node._command_cb(String('stop'))
                stopped_at.append(len(node.cmd_pub.msgs))

        node.cmd_pub.publish = publish
        self.assertFalse(node._spin_in_place(.3, '取消测试'))
        self.assertEqual(node.state, node.ST_STOPPED)
        self.assertTrue(node.cancel_event.is_set())
        self.assertTrue(all(m.angular.z == 0 for m in node.cmd_pub.msgs[stopped_at[0]:]))

    def test_init_return_cannot_overwrite_stopped(self):
        node = make_frontier()
        node.init_scan = True
        node.state = node.ST_INIT_SCAN
        node.get_pose = lambda: (0., 0., 0.)
        node._spin_in_place = lambda *args: (node._stop_run() or True)
        node.step()
        self.assertEqual(node.state, node.ST_STOPPED)
        self.assertEqual(node.status_pub.msgs[-1].data, 'STOPPED')

    def test_reset_cancels_old_goal_and_clears_run_state(self):
        node = make_frontier()
        old_event, old_epoch = node.cancel_event, node.run_epoch
        node.active_goal = True
        node.goal_world = (1, 2, 0)
        node.visited_cells = {(1, 1)}
        node.failed_frontiers = [{'x': 1}]
        node.mapping_origin = {'x': 1}
        node.breakout_count = 4
        node.last_pose = (1, 1)
        node._reset_run()
        self.assertTrue(old_event.is_set())
        self.assertEqual(node.run_epoch, old_epoch+1)
        self.assertFalse(node.active_goal)
        self.assertIsNone(node.goal_world)
        self.assertIsNone(node.mapping_origin)
        self.assertIsNone(node.last_pose)
        self.assertEqual((node.visited_cells, node.failed_frontiers, node.breakout_count),
                         (set(), [], 0))
        self.assertEqual(node.move_client.cancel_count, 1)

    def test_old_init_stack_cannot_reactivate_after_new_start(self):
        node = make_frontier()
        node.init_scan = True
        node.state = node.ST_INIT_SCAN
        node.get_pose = lambda: (0., 0., 0.)
        old_event = node.cancel_event

        def restart(*args):
            node._reset_run()
            return True

        node._spin_in_place = restart
        node.step()
        self.assertTrue(old_event.is_set())
        self.assertEqual(node.state, node.ST_INIT_SCAN)
        self.assertIsNone(node.mapping_origin)

    def test_narrow_wait_cancelled_from_callback_thread(self):
        node = make_frontier()
        node.narrow_settle_time = 5.
        reached = threading.Event()
        original = node._set_motion_mode

        def set_mode(mode):
            original(mode)
            reached.set()

        node._set_motion_mode = set_mode
        results = []
        errors = []

        def run():
            try:
                results.append(node._send_goal(candidate(True)))
            except Exception as exc:
                errors.append(exc)

        worker = threading.Thread(target=run)
        worker.start()
        try:
            self.assertTrue(reached.wait(1))
            node._command_cb(String('stop'))
        finally:
            node.cancel_event.set()
            worker.join(1)
        self.assertFalse(worker.is_alive())
        self.assertFalse(errors)
        self.assertEqual(results, [False])
        self.assertFalse(node.move_client.sent)
        self.assertEqual(node.state, node.ST_STOPPED)

    def test_send_goal_reentrant_stop_clears_goal(self):
        node = make_frontier()
        node.move_client.on_send = node._stop_run
        self.assertFalse(node._send_goal(candidate()))
        self.assertEqual(node.state, node.ST_STOPPED)
        self.assertFalse(node.active_goal)
        self.assertIsNone(node.goal_world)
        self.assertGreaterEqual(node.move_client.cancel_count, 1)

    def test_max_wall_timeout_precedes_every_branch(self):
        for state, active in ((FE.ST_INIT_SCAN, False), (FE.ST_EXPLORING, True),
                              (FE.ST_EXPLORING, False)):
            node = make_frontier()
            node.state = state
            node.active_goal = active
            node.explore_start_wall = Clock.now-node.max_explore_time-1
            node.get_pose = lambda: self.fail('超时不应进入 TF 分支')
            node._do_rescan = lambda: self.fail('超时不应重扫')
            node.step()
            self.assertEqual(node.finish_status, node.FINISH_FAILED_TIMEOUT)
            self.assertEqual(node.state, node.ST_COMPLETE)
            self.assertFalse(node.active_goal)

    def test_no_tf_handles_blocked_before_polling(self):
        node = make_frontier()
        node.active_goal = True
        node.goal_world = (1, 2, 0)
        node._blocked_req = True

        def pose():
            self.assertFalse(node.active_goal)
            return None

        node.get_pose = pose
        node._poll_goal = lambda: self.fail('无TF/blocked不能先轮询旧目标')
        node.step()
        self.assertFalse(node.active_goal)
        self.assertFalse(node._blocked_req)
        Clock.now += node.no_tf_timeout+1
        node.step()
        self.assertEqual(node.finish_status, node.FINISH_FAILED_NO_TF)

    def test_breakout_success_never_refreshes_budget(self):
        node = make_frontier()
        node.breakout_count = 4
        for kind in ('breakout', 'frontier'):
            node.active_goal = True
            node.goal_kind = kind
            node.goal_world = (1., 2., 0.)
            node.move_client.result = GoalStatus.SUCCEEDED
            node._poll_goal()
            self.assertEqual(node.breakout_count, 4)
            self.assertFalse(node.active_goal)

    def test_finish_and_rescan_cannot_overwrite_stop(self):
        node = make_frontier()
        node._spin_in_place = lambda *args: (node._stop_run() or True)
        self.assertFalse(node._do_rescan())
        self.assertTrue(node.rescan_done)  # attempted spin consumes the budget, even on stop
        node._finish_exploration('旧调用返回')
        self.assertEqual(node.state, node.ST_STOPPED)
        self.assertEqual(node.status_pub.msgs[-1].data, 'STOPPED')

    def test_permit_stop_same_epoch_and_resume_needs_start(self):
        node = make_frontier()
        gt.permit(node, 'stop', 1)
        gt.permit(node, 'resume', 1)
        self.assertTrue(node.permit_stopped)
        gt.permit(node, 'resume', 2)
        self.assertFalse(node.permit_stopped)
        node.step()
        self.assertEqual(node.state, node.ST_STOPPED)
        node._command_cb(String('start'))
        self.assertEqual(node.state, node.ST_EXPLORING)

    def test_backup_default_false_rear_required_and_cancelled(self):
        node = make_frontier()
        self.assertFalse(node._back_up(.2, .1, '默认禁止'))
        self.assertTrue(all(m.linear.x == 0 for m in node.cmd_pub.msgs))
        node.escape_back = True
        self.assertFalse(node._back_up(.2, .1, '无后向覆盖'))
        node.safety_health['rear_clear'] = True
        node._stop_run()
        self.assertFalse(node._back_up(.2, .1, '本轮已取消'))

    def test_explicit_backup_stop_mid_cycle_and_actual_travel(self):
        for mode in ('stop', 'move', 'no_move'):
            node = make_frontier()
            node.escape_back = True
            node.safety_health['rear_clear'] = True
            node._odom_cb(lt.odom(0))
            cycles = [0]

            def wait(seconds):
                cycles[0] += 1
                Clock.now += seconds
                node.safety_health_stamp = Clock.now
                x = -.005 * cycles[0] if mode == 'move' else 0.
                node._odom_cb(lt.odom(x))
                if mode == 'stop' and cycles[0] == 2:
                    node._stop_run()
                    return False
                return True

            node._wait_cancelable = wait
            self.assertEqual(node._back_up(.02, .1, '实际后退与取消'), mode == 'move')
            self.assertEqual(node.cmd_pub.msgs[-1].linear.x, 0)
            if mode == 'stop':
                self.assertEqual(node.state, node.ST_STOPPED)
            if mode == 'no_move':
                self.assertGreater(cycles[0], 4)

    def test_nonfinite_goal_and_stale_health_no_motion(self):
        node = make_frontier()
        cand = candidate()
        cand['wx'] = math.nan
        self.assertFalse(node._send_goal(cand))
        self.assertFalse(node.move_client.sent)
        node.step()
        # step 清理线程 token 后，直接动作仍必须使用本轮新 token。
        self.assertTrue(node._wait_cancelable(0.0))
        Clock.now += .31
        self.assertFalse(node._send_goal(candidate()))
        self.assertFalse(node._spin_in_place(.3, '健康过期'))
        self.assertTrue(all(m.angular.z == 0 for m in node.cmd_pub.msgs))

    def test_health_fault_immediately_cancels_active_goal(self):
        for label in ('SCAN_STALE', 'INVALID', 'BLOCKED'):
            node = make_frontier()
            node.active_goal = True
            node._safety_status_cb(String(label))
            self.assertEqual(node.active_goal, label == 'BLOCKED')  # keep snapshot until main-loop accounting
            self.assertEqual(node.cmd_pub.msgs[-1].linear.x, 0)
        node = make_frontier()
        node.active_goal = True
        node._safety_health_cb(String('{"healthy":true}'))
        self.assertTrue(node._scan_fault)
        self.assertFalse(node.active_goal)


if __name__ == '__main__':
    print('真实 numpy 可用：%s；本文件只验证不使用栅格数组的取消与跨节点协议' % HAVE_NUMPY)
    unittest.main()
