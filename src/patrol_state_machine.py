#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
巡检状态机节点（阶段1核心）
功能：
  - 自动巡检：按航点列表依次导航，到达后停留扫描
  - 远程接管：APP控制时暂停巡检，记录位姿
  - 接管恢复：从当前位置规划到最近航点，继续巡检
  - 低电量返航：电压低于阈值时自动返回充电点
  - 状态发布：/patrol_status 话题实时发布状态

话题订阅：
  - /battery_voltage (std_msgs/Float32)  电池电压
  - /cmd_vel_remote (geometry_msgs/Twist) 远程控制指令（APP发来的）
话题发布：
  - /patrol_status (limo_home_guard/PatrolStatus) 巡检状态
  - /cmd_vel (geometry_msgs/Twist) 速度指令（接管模式下转发）
服务：
  - /set_patrol_mode (limo_home_guard/SetPatrolMode) 设置巡检模式
动作客户端：
  - move_base (move_base_msgs/MoveBaseAction)
"""

import rospy
import actionlib
import yaml
import os
import math
from enum import Enum

from std_msgs.msg import Float32, Bool
from geometry_msgs.msg import Twist, PoseStamped, Point
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from actionlib_msgs.msg import GoalStatus

# 自定义消息
from limo_home_guard.msg import PatrolStatus


class PatrolMode(Enum):
    IDLE = 0
    AUTO_PATROL = 1
    REMOTE_CONTROL = 2
    RETURNING_TO_CHARGE = 3
    EXPLORING = 4


class PatrolStateMachine:
    def __init__(self):
        rospy.init_node('patrol_state_machine', anonymous=False)

        # ========== 参数加载 ==========
        self.waypoints_file = rospy.get_param('~waypoints_file', '')
        self.linear_speed = rospy.get_param('~patrol/linear_speed', 0.3)
        self.angular_speed = rospy.get_param('~patrol/angular_speed', 0.5)
        self.waypoint_tolerance = rospy.get_param('~patrol/waypoint_tolerance', 0.3)
        self.yaw_tolerance = rospy.get_param('~patrol/yaw_tolerance', 0.3)
        self.dwell_time = rospy.get_param('~patrol/dwell_time', 3.0)
        self.max_cycles = rospy.get_param('~patrol/max_cycles', 0)
        self.rest_interval = rospy.get_param('~patrol/rest_interval', 60.0)

        self.low_voltage = rospy.get_param('~battery/low_voltage_threshold', 9.5)
        self.critical_voltage = rospy.get_param('~battery/critical_voltage_threshold', 8.8)
        self.return_pos = rospy.get_param('~battery/return_position', {'x': 0, 'y': 0, 'z': 0})

        self.remote_timeout = rospy.get_param('~remote_control/timeout', 120.0)
        self.auto_resume = rospy.get_param('~remote_control/auto_resume_patrol', True)
        self.resume_nearest = rospy.get_param('~remote_control/resume_from_nearest_waypoint', True)

        # ========== 状态 ==========
        self.mode = PatrolMode.IDLE
        self.battery_voltage = 12.0  # 初始假设满电
        self.current_waypoint_idx = 0
        self.cycle_count = 0
        self.waypoints = []
        self.current_pose = None
        self.last_remote_cmd_time = rospy.Time(0)
        self.nav_active = False
        self.nav_goal_handle = None
        self.dwell_start = None
        self.rest_start = None
        self.is_resting = False

        # 接管前的航点索引（恢复时用）
        self.patrol_waypoint_before_remote = 0

        # ========== 加载航点 ==========
        self._load_waypoints()

        # ========== move_base 动作客户端 ==========
        self.move_base_client = actionlib.SimpleActionClient('move_base', MoveBaseAction)
        rospy.loginfo("等待 move_base 服务器...")
        server_ok = self.move_base_client.wait_for_server(rospy.Duration(15.0))
        if not server_ok:
            rospy.logwarn("move_base 服务器未在15秒内响应，将在需要时重试")

        # ========== 发布者 ==========
        self.status_pub = rospy.Publisher('/patrol_status', PatrolStatus, queue_size=10)
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)

        # ========== 订阅者 ==========
        rospy.Subscriber('/battery_voltage', Float32, self._battery_cb)
        rospy.Subscriber('/cmd_vel_remote', Twist, self._remote_cmd_cb)
        rospy.Subscriber('/amcl_pose', PoseStamped, self._pose_cb)
        # LIMO 底盘状态（含电量）
        try:
            from limo_base.msg import LimoStatus
            rospy.Subscriber('/limo_status', LimoStatus, self._limo_status_cb)
        except ImportError:
            rospy.loginfo("limo_base 消息不可用，将通过 /battery_voltage 获取电量")

        # ========== 服务 ==========
        rospy.Service('/set_patrol_mode', SetPatrolMode, self._set_mode_cb)

        # ========== 状态发布定时器 ==========
        self.status_timer = rospy.Timer(rospy.Duration(0.5), self._publish_status)

        rospy.loginfo("巡检状态机初始化完成，航点数: %d", len(self.waypoints))

    # ================================================================
    # 航点加载
    # ================================================================
    def _load_waypoints(self):
        """从YAML文件加载巡检航点"""
        if not self.waypoints_file or not os.path.exists(self.waypoints_file):
            rospy.logwarn("航点文件不存在: %s，使用默认空列表", self.waypoints_file)
            rospy.logwarn("请通过 rosrun limo_home_guard record_waypoints.py 录制航点")
            return

        try:
            with open(self.waypoints_file, 'r') as f:
                data = yaml.safe_load(f)
            if data and 'waypoints' in data:
                self.waypoints = data['waypoints']
                rospy.loginfo("加载航点 %d 个", len(self.waypoints))
            else:
                rospy.logwarn("航点文件格式错误，缺少 waypoints 字段")
        except Exception as e:
            rospy.logerr("加载航点失败: %s", str(e))

    # ================================================================
    # 回调函数
    # ================================================================
    def _battery_cb(self, msg):
        self.battery_voltage = msg.data

    def _limo_status_cb(self, msg):
        """从LIMO底盘状态获取电池电压"""
        if hasattr(msg, 'battery_voltage'):
            self.battery_voltage = msg.battery_voltage

    def _remote_cmd_cb(self, msg):
        """远程控制指令回调"""
        self.last_remote_cmd_time = rospy.Time.now()
        if self.mode == PatrolMode.REMOTE_CONTROL:
            # 直接转发到底盘
            self.cmd_vel_pub.publish(msg)

    def _pose_cb(self, msg):
        self.current_pose = msg

    def _set_mode_cb(self, req):
        """设置巡检模式服务"""
        new_mode = PatrolMode(req.mode)
        old_mode = self.mode

        if new_mode == PatrolMode.REMOTE_CONTROL:
            # 进入远程接管：记录当前航点，取消导航
            self.patrol_waypoint_before_remote = self.current_waypoint_idx
            self._cancel_nav()
            self.mode = new_mode
            rospy.loginfo("进入远程接管模式，接管前航点: %d", self.current_waypoint_idx)
            return [True, "已进入远程接管模式"]

        elif new_mode == PatrolMode.AUTO_PATROL:
            if old_mode == PatrolMode.REMOTE_CONTROL and self.auto_resume:
                # 从远程接管恢复：规划到最近航点
                self._resume_patrol_after_remote()
            else:
                self.mode = new_mode
                self.current_waypoint_idx = 0
                self.cycle_count = 0
            rospy.loginfo("进入自动巡检模式")
            return [True, "已进入自动巡检模式"]

        elif new_mode == PatrolMode.RETURNING_TO_CHARGE:
            self._cancel_nav()
            self.mode = new_mode
            self._navigate_to_charge()
            return [True, "已进入返航模式"]

        elif new_mode == PatrolMode.IDLE:
            self._cancel_nav()
            self.mode = new_mode
            return [True, "已停止"]

        return [False, "未知模式"]

    # ================================================================
    # 导航控制
    # ================================================================
    def _send_goal(self, x, y, yaw=0.0):
        """发送导航目标到 move_base"""
        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = 'map'
        goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.pose.position.x = x
        goal.target_pose.pose.position.y = y
        # 简化：四元数（yaw角）
        goal.target_pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal.target_pose.pose.orientation.w = math.cos(yaw / 2.0)

        self.move_base_client.send_goal(
            goal,
            done_cb=self._nav_done_cb,
            active_cb=self._nav_active_cb,
            feedback_cb=self._nav_feedback_cb
        )
        self.nav_active = True

    def _cancel_nav(self):
        """取消当前导航"""
        if self.nav_active:
            self.move_base_client.cancel_goal()
            self.nav_active = False
            rospy.loginfo("已取消导航目标")

    def _nav_active_cb(self):
        self.nav_active = True

    def _nav_feedback_cb(self, feedback):
        pass

    def _nav_done_cb(self, status, result):
        """导航完成回调"""
        self.nav_active = False
        if status == GoalStatus.SUCCEEDED:
            rospy.loginfo("到达目标点")
            if self.mode == PatrolMode.AUTO_PATROL:
                self.dwell_start = rospy.Time.now()
            elif self.mode == PatrolMode.RETURNING_TO_CHARGE:
                rospy.loginfo("已到达充电点")
                self.mode = PatrolMode.IDLE
        elif status == GoalStatus.ABORTED:
            rospy.logwarn("导航失败（ABORTED），可能被障碍物阻挡")
            if self.mode == PatrolMode.AUTO_PATROL:
                # 跳过当前航点，尝试下一个
                rospy.logwarn("跳过航点 %d", self.current_waypoint_idx)
                self.current_waypoint_idx += 1
        elif status == GoalStatus.PREEMPTED:
            rospy.loginfo("导航被抢占（新目标或取消）")

    # ================================================================
    # 巡检逻辑
    # ================================================================
    def _resume_patrol_after_remote(self):
        """远程接管结束后恢复巡检"""
        if not self.current_pose or not self.waypoints:
            self.mode = PatrolMode.AUTO_PATROL
            self.current_waypoint_idx = self.patrol_waypoint_before_remote
            return

        if self.resume_nearest:
            # 找到离当前位置最近的航点
            nearest_idx = 0
            min_dist = float('inf')
            cx = self.current_pose.pose.position.x
            cy = self.current_pose.pose.position.y
            for i, wp in enumerate(self.waypoints):
                dx = wp['x'] - cx
                dy = wp['y'] - cy
                dist = math.sqrt(dx * dx + dy * dy)
                if dist < min_dist:
                    min_dist = dist
                    nearest_idx = i

            if min_dist > self.waypoint_tolerance:
                # 不在航点附近，先导航到最近航点
                rospy.loginfo("接管结束，导航到最近航点 %d (距离 %.2fm)", nearest_idx, min_dist)
                wp = self.waypoints[nearest_idx]
                self.current_waypoint_idx = nearest_idx
                self.mode = PatrolMode.AUTO_PATROL
                self._send_goal(wp['x'], wp['y'], wp.get('yaw', 0))
            else:
                # 已在航点附近，直接继续
                self.current_waypoint_idx = nearest_idx
                self.mode = PatrolMode.AUTO_PATROL
        else:
            self.current_waypoint_idx = self.patrol_waypoint_before_remote
            self.mode = PatrolMode.AUTO_PATROL

    def _navigate_to_charge(self):
        """导航到充电点"""
        rospy.loginfo("返航到充电点: (%.2f, %.2f)", self.return_pos['x'], self.return_pos['y'])
        self._send_goal(self.return_pos['x'], self.return_pos['y'], 0.0)

    def run(self):
        """主循环"""
        rate = rospy.Rate(10)  # 10Hz

        while not rospy.is_shutdown():
            # ---------- 低电量检测（最高优先级） ----------
            if self.battery_voltage < self.critical_voltage:
                if self.mode != PatrolMode.RETURNING_TO_CHARGE and self.mode != PatrolMode.IDLE:
                    rospy.logfatal("严重低电量! 电压: %.2fV，立即停止", self.battery_voltage)
                    self._cancel_nav()
                    self.mode = PatrolMode.IDLE
                    self.cmd_vel_pub.publish(Twist())  # 停止
            elif self.battery_voltage < self.low_voltage:
                if self.mode != PatrolMode.RETURNING_TO_CHARGE:
                    rospy.logwarn("低电量! 电压: %.2fV，开始返航", self.battery_voltage)
                    self._cancel_nav()
                    self.mode = PatrolMode.RETURNING_TO_CHARGE
                    self._navigate_to_charge()

            # ---------- 远程接管超时检测 ----------
            if self.mode == PatrolMode.REMOTE_CONTROL:
                if (rospy.Time.now() - self.last_remote_cmd_time).to_sec() > self.remote_timeout:
                    rospy.logwarn("远程控制超时 %.0fs，自动恢复巡检", self.remote_timeout)
                    if self.auto_resume:
                        self._resume_patrol_after_remote()
                    else:
                        self.mode = PatrolMode.IDLE

            # ---------- 自动巡检逻辑 ----------
            if self.mode == PatrolMode.AUTO_PATROL and self.waypoints:
                if self.is_resting:
                    # 休息中
                    if (rospy.Time.now() - self.rest_start).to_sec() >= self.rest_interval:
                        self.is_resting = False
                        rospy.loginfo("休息结束，继续巡检")
                elif self.dwell_start is not None:
                    # 航点停留扫描中
                    if (rospy.Time.now() - self.dwell_start).to_sec() >= self.dwell_time:
                        self.dwell_start = None
                        self.current_waypoint_idx += 1
                        # 检查是否完成一轮
                        if self.current_waypoint_idx >= len(self.waypoints):
                            self.cycle_count += 1
                            rospy.loginfo("完成第 %d 轮巡检", self.cycle_count)
                            if self.max_cycles > 0 and self.cycle_count >= self.max_cycles:
                                rospy.loginfo("达到最大巡检轮数 %d，停止", self.max_cycles)
                                self.mode = PatrolMode.IDLE
                            else:
                                self.current_waypoint_idx = 0
                                if self.rest_interval > 0:
                                    self.is_resting = True
                                    self.rest_start = rospy.Time.now()
                                    rospy.loginfo("开始休息 %.0f 秒", self.rest_interval)
                elif not self.nav_active:
                    # 发送下一个航点
                    if self.current_waypoint_idx < len(self.waypoints):
                        wp = self.waypoints[self.current_waypoint_idx]
                        rospy.loginfo("导航到航点 %d/%d: (%.2f, %.2f)",
                                      self.current_waypoint_idx + 1, len(self.waypoints),
                                      wp['x'], wp['y'])
                        self._send_goal(wp['x'], wp['y'], wp.get('yaw', 0))

            rate.sleep()

    # ================================================================
    # 状态发布
    # ================================================================
    def _publish_status(self, event):
        msg = PatrolStatus()
        msg.mode = self.mode.value
        msg.battery_voltage = self.battery_voltage
        msg.current_waypoint_index = self.current_waypoint_idx
        msg.total_waypoints = len(self.waypoints)
        msg.patrol_progress = (self.current_waypoint_idx / max(len(self.waypoints), 1)) if self.waypoints else 0.0
        if self.current_pose:
            msg.current_pose = self.current_pose

        # 状态文本
        if self.battery_voltage < self.critical_voltage:
            msg.status = PatrolStatus.STATUS_LOW_BATTERY
            msg.message = "严重低电量，已停止"
        elif self.battery_voltage < self.low_voltage:
            msg.status = PatrolStatus.STATUS_LOW_BATTERY
            msg.message = "低电量返航中"
        elif self.mode == PatrolMode.AUTO_PATROL:
            msg.status = PatrolStatus.STATUS_OK
            msg.message = "自动巡检中"
        elif self.mode == PatrolMode.REMOTE_CONTROL:
            msg.status = PatrolStatus.STATUS_OK
            msg.message = "远程接管中"
        elif self.mode == PatrolMode.RETURNING_TO_CHARGE:
            msg.status = PatrolStatus.STATUS_LOW_BATTERY
            msg.message = "返航充电中"
        else:
            msg.status = PatrolStatus.STATUS_OK
            msg.message = "待机"

        self.status_pub.publish(msg)


# 服务消息类型延迟导入（避免循环依赖）
from limo_home_guard.srv import SetPatrolMode


if __name__ == '__main__':
    try:
        sm = PatrolStateMachine()
        sm.run()
    except rospy.ROSInterruptException:
        pass
