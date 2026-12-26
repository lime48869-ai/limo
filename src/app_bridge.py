#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
APP 通信桥接节点（TCP）—— 适配 Flutter APP 协议
==================================================
协议（与 elder_project_test_new 的 tcp_service.dart 完全一致）：

  控制连接（手机 -> 小车）：
    小车监听 8889，手机主动连接
    帧格式：4字节长度前缀(大端) + JSON payload
    手机发送的指令：
      {"type": "system", "action": "start", "speed": 0.3}       启动巡检
      {"type": "motion", "action": "stop"}                       急停
      {"type": "motion", "action": "forward", "distance": 1, "speed": 0.3}  前进
      {"type": "motion", "action": "backward", "distance": 1, "speed": 0.3} 后退
      {"type": "motion", "action": "left", "angle": 90}          左转
      {"type": "motion", "action": "right", "angle": 90}         右转
      {"type": "nav", "action": "goto", "target": "area_a"}      导航到区域

  图像连接（小车 -> 手机）：
    手机监听 8888，小车通过控制连接获取手机IP后主动连接
    帧格式：4字节长度前缀(大端) + 原始JPEG字节

  状态/告警推送（小车 -> 手机，控制连接上双向）：
    帧格式：4字节长度前缀(大端) + JSON
    {"type": "status", "mode": ..., "battery": ..., "pose": {...}}
    {"type": "alert", "alert_type": ..., "description": ...}

  注意：Flutter APP 端需要在 carSocket 上增加 listen 来接收推送消息。
"""

import rospy
import json
import socket
import struct
import threading
import time
import math
import cv2
import numpy as np
from cv_bridge import CvBridge, CvBridgeError

from std_msgs.msg import Float32
from geometry_msgs.msg import Twist, PoseStamped
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry, OccupancyGrid

from limo_home_guard.msg import PatrolStatus, AlertEvent
from limo_home_guard.srv import SetPatrolMode


class APPBridge:
    def __init__(self):
        rospy.init_node('app_bridge', anonymous=False)

        # ========== 参数 ==========
        self.control_port = rospy.get_param('~control_port', 8889)   # 小车监听，手机连
        self.image_port = rospy.get_param('~image_port', 8888)       # 手机监听，小车连
        self.status_interval = rospy.get_param('~status_interval', 1.0)
        self.image_fps = rospy.get_param('~image_fps', 10.0)
        self.jpeg_quality = rospy.get_param('~jpeg_quality', 60)

        # ========== 状态 ==========
        self.control_socket = None    # 控制连接服务端
        self.client_socket = None     # 已连接的手机控制socket
        self.client_ip = None         # 手机IP（用于图像回连）
        self.image_socket = None      # 图像连接（小车->手机）
        self.bridge = CvBridge()
        self.latest_image = None
        self.current_status = None
        self.current_alert = None
        self.latest_alert_type = ""

        # 运动控制状态
        self.motion_active = False
        self.motion_stop_event = threading.Event()
        self.current_odom = None

        # 锁
        self.send_lock = threading.Lock()
        self.image_lock = threading.Lock()

        # ========== ROS 发布者 ==========
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)

        # ========== ROS 订阅者 ==========
        rospy.Subscriber('/patrol_status', PatrolStatus, self._status_cb)
        rospy.Subscriber('/alert_events', AlertEvent, self._alert_cb)
        rospy.Subscriber('/detected_image', Image, self._image_cb)
        rospy.Subscriber('/odom', Odometry, self._odom_cb)

        # ========== 服务客户端 ==========
        self.set_mode_proxy = rospy.ServiceProxy('/set_patrol_mode', SetPatrolMode)

        # ========== 启动控制服务端 ==========
        self._start_control_server()

        # ========== 状态推送线程 ==========
        self.status_thread = threading.Thread(target=self._status_push_loop, daemon=True)
        self.status_thread.start()

        # ========== 图像推送线程 ==========
        self.image_thread = threading.Thread(target=self._image_push_loop, daemon=True)
        self.image_thread.start()

        rospy.loginfo("=" * 50)
        rospy.loginfo("APP 通信桥接启动")
        rospy.loginfo("  控制端口(小车监听): %d", self.control_port)
        rospy.loginfo("  图像端口(手机监听): %d (小车将回连手机IP)", self.image_port)
        rospy.loginfo("  等待手机连接...")
        rospy.loginfo("=" * 50)

    # ================================================================
    # 控制服务端（小车监听 8889，手机连过来）
    # ================================================================
    def _start_control_server(self):
        self.control_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.control_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.control_socket.bind(('0.0.0.0', self.control_port))
        self.control_socket.listen(1)
        self.control_socket.settimeout(1.0)
        t = threading.Thread(target=self._accept_loop, daemon=True)
        t.start()

    def _accept_loop(self):
        while not rospy.is_shutdown():
            try:
                conn, addr = self.control_socket.accept()
                rospy.loginfo("手机控制连接: %s", addr)
                # 如果已有连接，关闭旧的
                if self.client_socket:
                    try:
                        self.client_socket.close()
                    except Exception:
                        pass
                self.client_socket = conn
                self.client_ip = addr[0]
                # 启动图像回连
                self._connect_image()
                # 启动接收线程
                t = threading.Thread(target=self._recv_loop, args=(conn,), daemon=True)
                t.start()
            except socket.timeout:
                continue
            except Exception as e:
                rospy.logerr("接受控制连接失败: %s", str(e))
                break

    def _recv_loop(self, conn):
        """接收手机指令：4字节长度 + JSON"""
        buffer = b''
        try:
            while not rospy.is_shutdown():
                data = conn.recv(4096)
                if not data:
                    break
                buffer += data
                # 解析完整帧
                while len(buffer) >= 4:
                    length = struct.unpack('>I', buffer[:4])[0]
                    if len(buffer) < 4 + length:
                        break
                    payload = buffer[4:4 + length]
                    buffer = buffer[4 + length:]
                    try:
                        cmd = json.loads(payload.decode('utf-8'))
                        self._handle_command(cmd)
                    except json.JSONDecodeError as e:
                        rospy.logwarn("JSON解析失败: %s", str(e))
        except Exception as e:
            rospy.logerr("控制连接接收错误: %s", str(e))
        finally:
            rospy.loginfo("手机控制连接断开")
            self.client_socket = None
            self.client_ip = None
            self._close_image()
            try:
                conn.close()
            except Exception:
                pass

    # ================================================================
    # 图像回连（小车主动连手机的 8888）
    # ================================================================
    def _connect_image(self):
        """连接手机的图像接收服务端"""
        if not self.client_ip:
            return
        try:
            self._close_image()
            self.image_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.image_socket.settimeout(3.0)
            self.image_socket.connect((self.client_ip, self.image_port))
            rospy.loginfo("图像回连成功: %s:%d", self.client_ip, self.image_port)
        except Exception as e:
            rospy.logwarn("图像回连失败: %s（手机端8888端口未监听？）", str(e))
            self.image_socket = None

    def _close_image(self):
        if self.image_socket:
            try:
                self.image_socket.close()
            except Exception:
                pass
            self.image_socket = None

    def _image_push_loop(self):
        """图像推送循环：4字节长度 + 原始JPEG"""
        rate = rospy.Rate(self.image_fps)
        while not rospy.is_shutdown():
            if self.image_socket and self.latest_image is not None:
                try:
                    with self.image_lock:
                        img = self.latest_image.copy()
                    # JPEG 压缩
                    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
                    _, jpeg = cv2.imencode('.jpg', img, encode_param)
                    jpeg_bytes = jpeg.tobytes()
                    # 4字节长度前缀（大端）
                    header = struct.pack('>I', len(jpeg_bytes))
                    with self.send_lock:
                        self.image_socket.sendall(header + jpeg_bytes)
                except Exception as e:
                    rospy.logwarn_throttle(5, "图像发送失败: %s", str(e))
                    self._close_image()
            rate.sleep()

    # ================================================================
    # 指令处理
    # ================================================================
    def _handle_command(self, cmd):
        """处理手机发来的控制指令"""
        cmd_type = cmd.get('type', '')
        action = cmd.get('action', '')

        rospy.loginfo("收到指令: type=%s action=%s", cmd_type, action)

        if cmd_type == 'system':
            self._handle_system(action, cmd)
        elif cmd_type == 'motion':
            self._handle_motion(action, cmd)
        elif cmd_type == 'nav':
            self._handle_nav(action, cmd)
        else:
            rospy.logwarn("未知指令类型: %s", cmd_type)

    def _handle_system(self, action, cmd):
        if action == 'start':
            # 启动自动巡检
            rospy.loginfo("启动自动巡检，速度: %.2f", cmd.get('speed', 0.3))
            try:
                self.set_mode_proxy(1)  # MODE_AUTO_PATROL
            except Exception as e:
                rospy.logwarn("设置巡检模式失败: %s", str(e))

    def _handle_motion(self, action, cmd):
        if action == 'stop':
            # 急停：停止所有运动
            rospy.logwarn("急停!")
            self.motion_stop_event.set()
            self.motion_active = False
            # 停止底盘
            twist = Twist()
            self.cmd_vel_pub.publish(twist)
            # 取消导航目标
            try:
                self.set_mode_proxy(0)  # IDLE
            except Exception:
                pass
            return

        # 离散运动：前进/后退/左转/右转
        if self.motion_active:
            rospy.logwarn("已有运动在执行，忽略新指令")
            return

        # 先切到待机模式（停止自动巡检）
        try:
            self.set_mode_proxy(0)
        except Exception:
            pass

        self.motion_active = True
        self.motion_stop_event.clear()

        if action in ('forward', 'backward'):
            distance = float(cmd.get('distance', 1.0))
            speed = float(cmd.get('speed', 0.3))
            if action == 'backward':
                speed = -abs(speed)
                distance = -abs(distance)
            t = threading.Thread(target=self._move_linear, args=(distance, speed), daemon=True)
            t.start()

        elif action in ('left', 'right'):
            angle = math.radians(float(cmd.get('angle', 90)))
            if action == 'left':
                angle = abs(angle)
            else:
                angle = -abs(angle)
            t = threading.Thread(target=self._rotate, args=(angle,), daemon=True)
            t.start()

    def _handle_nav(self, action, cmd):
        if action == 'goto':
            target = cmd.get('target', '')
            rospy.loginfo("导航到区域: %s", target)
            # 预设区域坐标映射（需要在建图后配置）
            area_map = rospy.get_param('~nav_areas', {})
            if target in area_map:
                pos = area_map[target]
                self._navigate_to(pos['x'], pos['y'], pos.get('yaw', 0))
            else:
                rospy.logwarn("未知区域: %s，可用区域: %s", target, list(area_map.keys()))
                # 推送错误状态
                self._push_json({"type": "error", "message": "未知区域: %s" % target})

    def _move_linear(self, distance, speed):
        """直线运动指定距离（用里程计反馈）"""
        if self.current_odom is None:
            rospy.logwarn("无里程计数据，无法执行直线运动")
            self.motion_active = False
            return

        start_x = self.current_odom.pose.pose.position.x
        start_y = self.current_odom.pose.pose.position.y
        target_dist = abs(distance)
        moved = 0.0
        rate = rospy.Rate(20)

        twist = Twist()
        twist.linear.x = speed

        while not rospy.is_shutdown() and not self.motion_stop_event.is_set():
            if self.current_odom:
                cx = self.current_odom.pose.pose.position.x
                cy = self.current_odom.pose.pose.position.y
                moved = math.sqrt((cx - start_x) ** 2 + (cy - start_y) ** 2)
                if moved >= target_dist:
                    break
                self.cmd_vel_pub.publish(twist)
            rate.sleep()

        # 停止
        self.cmd_vel_pub.publish(Twist())
        self.motion_active = False
        rospy.loginfo("直线运动完成，移动 %.2fm", moved)

    def _rotate(self, angle):
        """旋转指定角度（用里程计朝向反馈）"""
        if self.current_odom is None:
            rospy.logwarn("无里程计数据，无法执行旋转")
            self.motion_active = False
            return

        # 起始朝向
        q = self.current_odom.pose.pose.orientation
        start_yaw = 2.0 * math.atan2(q.z, q.w)
        target_yaw = start_yaw + angle
        # 归一化到 [-pi, pi]
        target_yaw = math.atan2(math.sin(target_yaw), math.cos(target_yaw))

        rate = rospy.Rate(20)
        angular_speed = 0.5 if angle > 0 else -0.5
        twist = Twist()
        twist.angular.z = angular_speed

        while not rospy.is_shutdown() and not self.motion_stop_event.is_set():
            if self.current_odom:
                q = self.current_odom.pose.pose.orientation
                current_yaw = 2.0 * math.atan2(q.z, q.w)
                # 计算剩余角度
                remaining = target_yaw - current_yaw
                remaining = math.atan2(math.sin(remaining), math.cos(remaining))
                if abs(remaining) < 0.05:  # 约3度
                    break
                # 接近目标时减速
                if abs(remaining) < 0.3:
                    twist.angular.z = 0.2 * (1 if angle > 0 else -1)
                self.cmd_vel_pub.publish(twist)
            rate.sleep()

        self.cmd_vel_pub.publish(Twist())
        self.motion_active = False
        rospy.loginfo("旋转完成，目标角度 %.1f度", math.degrees(angle))

    def _navigate_to(self, x, y, yaw=0.0):
        """导航到指定坐标（通过move_base action）"""
        try:
            import actionlib
            from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
            client = actionlib.SimpleActionClient('move_base', MoveBaseAction)
            if not client.wait_for_server(rospy.Duration(5.0)):
                rospy.logerr("move_base 不可用")
                return
            goal = MoveBaseGoal()
            goal.target_pose.header.frame_id = 'map'
            goal.target_pose.header.stamp = rospy.Time.now()
            goal.target_pose.pose.position.x = x
            goal.target_pose.pose.position.y = y
            goal.target_pose.pose.orientation.z = math.sin(yaw / 2.0)
            goal.target_pose.pose.orientation.w = math.cos(yaw / 2.0)
            client.send_goal(goal)
            rospy.loginfo("导航目标已发送: (%.2f, %.2f)", x, y)
        except Exception as e:
            rospy.logerr("导航失败: %s", str(e))

    # ================================================================
    # 状态推送（控制连接上双向推送）
    # ================================================================
    def _status_push_loop(self):
        rate = rospy.Rate(1.0 / self.status_interval)
        while not rospy.is_shutdown():
            if self.client_socket and self.current_status:
                status = self.current_status
                msg = {
                    "type": "status",
                    "mode": status.mode,
                    "battery": status.battery_voltage,
                    "progress": status.patrol_progress,
                    "current_waypoint": status.current_waypoint_index,
                    "total_waypoints": status.total_waypoints,
                    "pose": {
                        "x": status.current_pose.pose.position.x if status.current_pose else 0,
                        "y": status.current_pose.pose.position.y if status.current_pose else 0,
                    },
                    "message": status.message,
                }
                self._push_json(msg)
            rate.sleep()

    def _push_json(self, data):
        """通过控制连接推送JSON：4字节长度 + JSON"""
        if not self.client_socket:
            return
        try:
            payload = json.dumps(data).encode('utf-8')
            header = struct.pack('>I', len(payload))
            with self.send_lock:
                self.client_socket.sendall(header + payload)
        except Exception as e:
            rospy.logwarn_throttle(5, "状态推送失败: %s", str(e))

    # ================================================================
    # ROS 回调
    # ================================================================
    def _status_cb(self, msg):
        self.current_status = msg

    def _alert_cb(self, msg):
        """告警事件：立即推送到手机"""
        self.current_alert = msg
        alert_type_names = {0: "fall", 1: "fire", 2: "smoke", 3: "water_leak",
                            4: "intruder", 5: "low_battery", 6: "robot_stuck"}
        type_name = alert_type_names.get(msg.alert_type, "unknown")
        rospy.logwarn("告警! type=%s desc=%s conf=%.2f", type_name, msg.description, msg.confidence)
        self._push_json({
            "type": "alert",
            "alert_type": msg.alert_type,
            "alert_name": type_name,
            "confidence": msg.confidence,
            "description": msg.description,
            "x": msg.location.point.x,
            "y": msg.location.point.y,
        })

    def _image_cb(self, msg):
        try:
            with self.image_lock:
                self.latest_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except CvBridgeError:
            pass

    def _odom_cb(self, msg):
        self.current_odom = msg

    def run(self):
        rospy.spin()


if __name__ == '__main__':
    try:
        bridge = APPBridge()
        bridge.run()
    except rospy.ROSInterruptException:
        pass
