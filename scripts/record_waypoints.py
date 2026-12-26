#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
巡检航点录制工具
用法：
  1. 启动导航：roslaunch limo_home_guard 02_patrol_base.launch
  2. 在RViz中用 "2D Nav Goal" 依次标记航点位置
  3. 运行本脚本录制：rosrun limo_home_guard record_waypoints.py
  4. 遥控小车到每个位置，按回车记录当前位置
  5. 按 q 回车结束录制，自动保存到 maps/patrol_waypoints.yaml
"""
import rospy
import rospkg
import yaml
import os
import math
import termios
import tty
import sys
import select
from geometry_msgs.msg import PoseWithCovarianceStamped


def record_waypoints():
    rospy.init_node('record_waypoints', anonymous=False)

    pkg_dir = rospkg.RosPack().get_path('limo_home_guard')
    save_path = os.path.abspath(os.path.expanduser(rospy.get_param('~save_path',
        os.path.join(pkg_dir, 'maps', 'patrol_waypoints.yaml'))))

    waypoints = []
    current_pose = None

    def pose_cb(msg):
        nonlocal current_pose
        current_pose = msg

    rospy.Subscriber('/amcl_pose', PoseWithCovarianceStamped, pose_cb)

    rospy.loginfo("=== 巡检航点录制工具 ===")
    rospy.loginfo("将小车遥控到目标位置，按回车记录当前位置")
    rospy.loginfo("按 q + 回车结束录制")
    rospy.loginfo("保存路径: %s", save_path)

    # 设置终端非阻塞读取
    old_settings = termios.tcgetattr(sys.stdin.fileno())
    try:
        tty.setcbreak(sys.stdin.fileno())
        while not rospy.is_shutdown():
            # 非阻塞检查输入
            if select.select([sys.stdin], [], [], 0.1)[0]:
                ch = sys.stdin.read(1)
                if ch == 'q':
                    break
                elif ch == '\n' or ch == '\r':
                    if current_pose:
                        pose = current_pose.pose.pose
                        x = pose.position.x
                        y = pose.position.y
                        q = pose.orientation
                        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
                        waypoints.append({'x': round(x, 3), 'y': round(y, 3), 'yaw': round(yaw, 3)})
                        rospy.loginfo("记录航点 %d: (%.2f, %.2f, yaw=%.2f)", len(waypoints), x, y, yaw)
                    else:
                        rospy.logwarn("未获取到当前位姿，请确保amcl已启动")
    finally:
        termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, old_settings)

    # 保存
    if waypoints:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w') as f:
            yaml.dump({'waypoints': waypoints}, f, default_flow_style=False)
        rospy.loginfo("已保存 %d 个航点到 %s", len(waypoints), save_path)
    else:
        rospy.logwarn("未记录任何航点")


if __name__ == '__main__':
    try:
        record_waypoints()
    except rospy.ROSInterruptException:
        pass
