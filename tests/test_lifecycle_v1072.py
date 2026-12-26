# -*- coding: utf-8 -*-
"""173928 联调回归：真实准入/取消路径，假子进程；绝不启动 ROS 或底盘。"""
import json
import os
import socket
import struct
import tempfile
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
# 复用 ROS 消息桩和真实桥导入，不执行旧测试的顶层案例/exit。
with open(os.path.join(HERE, 'test_app_wire_v1071.py'), encoding='utf-8') as stream:
    harness = stream.read().split('passed = 0')[0]
namespace = {'__file__': os.path.join(HERE, 'test_app_wire_v1071.py'), '__name__': 'harness1072'}
exec(compile(harness, 'harness1072', 'exec'), namespace)
tcp = namespace['tcp']
String = namespace['String']


class NoStartThread:
    def __init__(self, *args, **kwargs):
        pass

    def start(self):
        pass


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.node = tcp.TcpControlServer()
        self.messages = []
        self.node._push_json = self.messages.append
        self.node._cancel_goals = lambda: None
        self.node._safety_health_cb(String(json.dumps({
            'healthy': True, 'front_clear': True, 'rear_clear': False,
            'spin_clear': True, 'age': 0.0, 'mode': 'normal', 'status': 'OK'})))

    def test_mapping_admitted_resumed_then_popen_not_self_cancel(self):
        node = self.node
        owner = node._reserve_task('mapping')
        node._task_local.owner = owner
        self.assertTrue(node._resume_task(owner))
        with tempfile.TemporaryDirectory() as directory:
            node.grid_map_prefix = os.path.join(directory, 'map')
            node.mapping_log = os.path.join(directory, 'mapping.log')
            process = mock.Mock()
            process.poll.return_value = None
            try:
                with mock.patch.object(tcp.subprocess, 'Popen', return_value=process) as spawn, \
                        mock.patch.object(tcp.os, 'setsid', lambda: None, create=True), \
                        mock.patch.object(tcp.threading, 'Thread', NoStartThread):
                    self.assertTrue(node._start_mapping())
                    spawn.assert_called_once()
                    self.assertFalse(owner['cancel'].is_set())
                    self.assertFalse(node.patrol_stop_event.is_set())
                    self.assertFalse(node._cancelled())
                    self.assertEqual(node.mapping_state, 'starting')
            finally:
                if node._mapping_logf:
                    node._mapping_logf.close()
                node._task_local.owner = None

    def test_user_cancel_before_mapping_does_not_spawn(self):
        node = self.node
        owner = node._reserve_task('mapping')
        node._task_local.owner = owner
        owner['cancel'].set()
        with mock.patch.object(tcp.subprocess, 'Popen') as spawn:
            self.assertFalse(node._start_mapping())
            spawn.assert_not_called()
        node._task_local.owner = None

    def test_busy_reject_does_not_clear_old_cancel(self):
        owner = self.node._reserve_task('nav')
        owner['cancel'].set()
        self.assertIsNone(self.node._reserve_task('mapping'))
        self.assertTrue(owner['cancel'].is_set())
        self.assertEqual(self.messages[-1]['state'], 'busy')

    def test_health_failure_exposes_exact_reason(self):
        self.node._safety_health_cb(String(json.dumps({
            'healthy': False, 'front_clear': False, 'rear_clear': False,
            'spin_clear': False, 'age': 0.0, 'mode': 'normal',
            'status': 'INVALID', 'reason': 'zero=17,nan=0,有效90%'})))
        self.assertFalse(self.node._health_ok())
        self.assertIn('zero=17', self.node._health_failure_reason())
        self.assertIn('INVALID', self.node._health_failure_reason())

    def test_two_glued_and_fragmented_commands_read_independently(self):
        commands = [{'type': 'explore', 'action': 'status'},
                    {'type': 'patrol', 'action': 'status'},
                    {'type': 'explore', 'action': 'start'}]
        frames = b''.join(struct.pack('!I', len(payload)) + payload for payload in
                          [json.dumps(command).encode() for command in commands])

        class FragmentSocket:
            def __init__(self):
                self.data = frames

            def settimeout(self, value):
                pass

            def recv(self, n):
                chosen = self.data[:min(n, 2)]
                self.data = self.data[len(chosen):]
                return chosen

        connection = FragmentSocket()
        self.assertEqual([self.node._receive_command(connection) for _ in commands], commands)
        self.assertIsNone(self.node._receive_command(connection))

    def test_deadline_expiry_is_not_idle_timeout(self):
        connection = mock.Mock()
        with mock.patch.object(tcp.time, 'monotonic', return_value=10.0):
            with self.assertRaises(socket.timeout):
                self.node.recv_exact(connection, 10, deadline=9.0)
        connection.recv.assert_not_called()


if __name__ == '__main__':
    unittest.main()
