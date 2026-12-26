#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语义加权前沿探索器（创新点1核心）
功能：
  - 从代价地图中检测前沿点（已探索与未探索区域的交界）
  - 对每个前沿点计算综合代价：距离 + 语义权重 + 信息增益
  - 语义权重来自语义标注器（床/马桶/灶台等健康高风险区域权重高）
  - 选择代价最小的前沿点作为导航目标
  - 探索完成后自动停止

代价函数：
  cost = alpha * distance + beta * (1 / semantic_weight) + gamma * (1 / information_gain)

对比基线：最近前沿（Nearest Frontier），beta=gamma=0

话题订阅：
  - /move_base/global_costmap/costmap (nav_msgs/OccupancyGrid)
  - /semantic_objects (limo_home_guard/SemanticObject)
  - /semantic_rooms (std_msgs/String)
  - /amcl_pose (geometry_msgs/PoseStamped)
话题发布：
  - /semantic_frontiers (limo_home_guard/SemanticFrontier) 候选前沿点
  - /exploration_progress (std_msgs/Float32) 探索进度
服务：
  - /set_explore_mode (limo_home_guard/SetExploreMode)
动作客户端：
  - move_base (move_base_msgs/MoveBaseAction)
"""

import rospy
import actionlib
import numpy as np
import math
import json
from collections import deque
from scipy import ndimage

from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import PoseStamped, Point
from std_msgs.msg import Float32, String, Header
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from actionlib_msgs.msg import GoalStatus

from limo_home_guard.msg import SemanticFrontier
from limo_home_guard.srv import SetExploreMode, SetExploreModeResponse


class SemanticFrontierExplorer:
    def __init__(self):
        rospy.init_node('semantic_frontier_explorer', anonymous=False)

        # 代价函数参数
        self.alpha = rospy.get_param('~frontier_cost/alpha', 0.5)
        self.beta = rospy.get_param('~frontier_cost/beta', 0.3)
        self.gamma = rospy.get_param('~frontier_cost/gamma', 0.2)

        # 前沿参数
        self.frontier_size = rospy.get_param('~frontier_size', 0.3)
        self.min_frontier_size = rospy.get_param('~min_frontier_size', 0.3)
        self.goal_tolerance = rospy.get_param('~goal_tolerance', 0.3)
        self.progress_timeout = rospy.get_param('~progress_timeout', 30.0)

        # 坐标系
        self.robot_frame = rospy.get_param('~robot_base_frame', 'base_link')
        self.map_frame = rospy.get_param('~map_frame', 'map')

        # 状态
        self.explore_mode = 0  # 0=停止, 1=最近前沿(基线), 2=语义加权(创新)
        self.costmap = None
        self.robot_pose = None
        self.semantic_objects = []  # [(x, y, weight, class)]
        self.rooms = {}
        self.nav_active = False
        self.current_goal = None
        self.goal_start_time = None
        self.explored_ratio = 0.0

        # move_base 客户端
        self.move_base = actionlib.SimpleActionClient('move_base', MoveBaseAction)
        self.move_base.wait_for_server(rospy.Duration(10.0))

        # 发布者
        self.frontier_pub = rospy.Publisher('/semantic_frontiers', SemanticFrontier, queue_size=50)
        self.progress_pub = rospy.Publisher('/exploration_progress', Float32, queue_size=10)

        # 订阅者
        rospy.Subscriber('/move_base/global_costmap/costmap', OccupancyGrid, self._costmap_cb)
        rospy.Subscriber('/semantic_objects', SemanticFrontier, self._dummy_cb)  # 占位
        rospy.Subscriber('/amcl_pose', PoseStamped, self._pose_cb)
        rospy.Subscriber('/semantic_rooms', String, self._rooms_cb)
        # 语义物体用自定义消息
        from limo_home_guard.msg import SemanticObject
        rospy.Subscriber('/semantic_objects', SemanticObject, self._semantic_object_cb)

        # 服务
        rospy.Service('/set_explore_mode', SetExploreMode, self._set_mode_cb)

        # 主循环定时器
        self.explore_timer = rospy.Timer(rospy.Duration(1.0), self._explore_loop)

        rospy.loginfo("语义加权前沿探索器启动")
        rospy.loginfo("代价函数: alpha=%.2f, beta=%.2f, gamma=%.2f", self.alpha, self.beta, self.gamma)

    def _set_mode_cb(self, req):
        self.explore_mode = req.mode
        if req.mode == SetExploreMode.MODE_STOP:
            self.move_base.cancel_goal()
            self.nav_active = False
            return SetExploreModeResponse(True, "已停止探索")
        elif req.mode == SetExploreMode.MODE_NEAREST_FRONTIER:
            return SetExploreModeResponse(True, "已切换为最近前沿模式（基线）")
        elif req.mode == SetExploreMode.MODE_SEMANTIC_WEIGHTED:
            return SetExploreModeResponse(True, "已切换为语义加权前沿模式（创新点1）")
        return SetExploreModeResponse(False, "未知模式")

    def _costmap_cb(self, msg):
        self.costmap = msg

    def _pose_cb(self, msg):
        self.robot_pose = msg

    def _rooms_cb(self, msg):
        try:
            self.rooms = json.loads(msg.data)
        except Exception:
            pass

    def _semantic_object_cb(self, msg):
        """接收语义物体，维护权重列表"""
        cls = msg.class_name.lower()
        x = msg.map_position.point.x
        y = msg.map_position.point.y
        # 从参数服务器获取权重
        weight = rospy.get_param('~semantic_weights/{}'.format(cls), 1.0)
        # 去重：距离太近的同类物体只保留一个
        for i, (ox, oy, ow, oc) in enumerate(self.semantic_objects):
            if oc == cls and math.sqrt((ox - x) ** 2 + (oy - y) ** 2) < 0.5:
                self.semantic_objects[i] = (x, y, weight, cls)
                return
        self.semantic_objects.append((x, y, weight, cls))
        # 限制列表大小
        if len(self.semantic_objects) > 200:
            self.semantic_objects = self.semantic_objects[-200:]

    def _dummy_cb(self, msg):
        pass

    def _detect_frontiers(self):
        """从代价地图中检测前沿点"""
        if self.costmap is None:
            return []

        w = self.costmap.info.width
        h = self.costmap.info.height
        res = self.costmap.info.resolution
        ox = self.costmap.info.origin.position.x
        oy = self.costmap.info.origin.position.y

        data = np.array(self.costmap.data, dtype=np.int8).reshape(h, w)

        # 已知自由空间（0-50）和未知空间（-1）
        known = data >= 0
        free = (data >= 0) & (data < 50)
        unknown = data < 0

        # 前沿：自由空间的邻居中有未知空间
        # 使用膨胀来找到自由空间与未知空间的交界
        unknown_dilated = ndimage.binary_dilation(unknown, iterations=1)
        frontier_mask = free & unknown_dilated

        # 连通域分析，聚类前沿点
        labeled, num_features = ndimage.label(frontier_mask)
        frontiers = []

        for i in range(1, num_features + 1):
            cluster = (labeled == i)
            size = np.sum(cluster)
            # 过滤太小的前沿
            min_size = int((self.min_frontier_size / res) ** 2)
            if size < min_size:
                continue

            # 前沿簇中心
            ys, xs = np.where(cluster)
            cx = np.mean(xs)
            cy = np.mean(ys)

            # 转为世界坐标
            wx = cx * res + ox
            wy = cy * res + oy

            # 信息增益：前沿簇大小（可探索的未知区域估计）
            info_gain = size * res * res  # 平方米

            frontiers.append({
                'x': wx, 'y': wy,
                'gx': int(cx), 'gy': int(cy),
                'size': size,
                'info_gain': info_gain,
            })

        return frontiers

    def _compute_semantic_weight(self, x, y, radius=2.0):
        """计算前沿点附近的语义权重"""
        if self.explore_mode != SetExploreMode.MODE_SEMANTIC_WEIGHTED:
            return 1.0

        max_weight = 1.0
        for ox, oy, ow, oc in self.semantic_objects:
            dist = math.sqrt((ox - x) ** 2 + (oy - y) ** 2)
            if dist < radius:
                # 距离衰减：越近权重越高
                distance_factor = 1.0 - dist / radius
                w = 1.0 + (ow - 1.0) * distance_factor
                max_weight = max(max_weight, w)

        # 房间级权重
        for room in self.rooms.values():
            if isinstance(room, dict) and 'center' in room:
                rc = room['center']
                if isinstance(rc, (list, tuple)) and len(rc) >= 2:
                    dist = math.sqrt((float(rc[0]) - x) ** 2 + (float(rc[1]) - y) ** 2)
                    if dist < 3.0:
                        freq = room.get('patrol_frequency', 1.0)
                        max_weight = max(max_weight, freq)

        return max_weight

    def _select_frontier(self, frontiers):
        """选择最优前沿点"""
        if not frontiers or self.robot_pose is None:
            return None

        rx = self.robot_pose.pose.position.x
        ry = self.robot_pose.pose.position.y

        candidates = []
        for f in frontiers:
            dist = math.sqrt((f['x'] - rx) ** 2 + (f['y'] - ry) ** 2)

            if self.explore_mode == SetExploreMode.MODE_NEAREST_FRONTIER:
                # 基线：只看距离
                cost = dist
                sem_weight = 1.0
            else:
                # 创新点：语义加权
                sem_weight = self._compute_semantic_weight(f['x'], f['y'])
                info_gain = max(f['info_gain'], 0.01)
                cost = (self.alpha * dist +
                        self.beta * (1.0 / sem_weight) +
                        self.gamma * (1.0 / info_gain))

            candidates.append((cost, f, dist, sem_weight))

        # 按代价排序
        candidates.sort(key=lambda x: x[0])

        # 发布所有候选前沿（用于可视化和论文数据）
        for cost, f, dist, sw in candidates[:20]:
            msg = SemanticFrontier()
            msg.position = Point(x=f['x'], y=f['y'], z=0)
            msg.distance = dist
            msg.information_gain = f['info_gain']
            msg.semantic_weight = sw
            msg.cost = cost
            msg.dominant_semantic_class = self._dominant_class_near(f['x'], f['y'])
            self.frontier_pub.publish(msg)

        if candidates:
            return candidates[0][1]
        return None

    def _dominant_class_near(self, x, y, radius=2.0):
        """找到前沿附近最主要的语义类别"""
        best_cls = ''
        best_weight = 0
        for ox, oy, ow, oc in self.semantic_objects:
            if math.sqrt((ox - x) ** 2 + (oy - y) ** 2) < radius and ow > best_weight:
                best_weight = ow
                best_cls = oc
        return best_cls

    def _send_goal(self, frontier):
        """发送导航目标"""
        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = self.map_frame
        goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.pose.position.x = frontier['x']
        goal.target_pose.pose.position.y = frontier['y']
        goal.target_pose.pose.orientation.w = 1.0

        self.move_base.send_goal(goal, done_cb=self._goal_done_cb)
        self.nav_active = True
        self.current_goal = frontier
        self.goal_start_time = rospy.Time.now()
        rospy.loginfo("导航到前沿 (%.2f, %.2f), 信息增益: %.2f m²",
                      frontier['x'], frontier['y'], frontier['info_gain'])

    def _goal_done_cb(self, status, result):
        self.nav_active = False
        if status == GoalStatus.SUCCEEDED:
            rospy.loginfo("到达前沿点")
        elif status == GoalStatus.ABORTED:
            rospy.logwarn("导航到前沿失败，跳过")
        elif status == GoalStatus.PREEMPTED:
            rospy.loginfo("导航目标被抢占")

    def _compute_explored_ratio(self):
        """计算已探索区域比例"""
        if self.costmap is None:
            return 0.0
        data = np.array(self.costmap.data)
        known = np.sum(data >= 0)
        total = len(data)
        return float(known) / total if total > 0 else 0.0

    def _explore_loop(self, event):
        """主探索循环"""
        if self.explore_mode == SetExploreMode.MODE_STOP:
            return

        # 发布探索进度
        self.explored_ratio = self._compute_explored_ratio()
        self.progress_pub.publish(Float32(data=self.explored_ratio))

        # 导航中：检查超时
        if self.nav_active:
            if self.goal_start_time and (rospy.Time.now() - self.goal_start_time).to_sec() > self.progress_timeout:
                rospy.logwarn("导航超时，取消当前目标，重新选择前沿")
                self.move_base.cancel_goal()
                self.nav_active = False
            return

        # 检测前沿
        frontiers = self._detect_frontiers()

        if not frontiers:
            rospy.loginfo_throttle(10, "未检测到前沿点，探索可能已完成 (已探索 %.1f%%)",
                                  self.explored_ratio * 100)
            if self.explored_ratio > 0.95:
                rospy.loginfo("探索完成！已探索 %.1f%%", self.explored_ratio * 100)
                self.explore_mode = SetExploreMode.MODE_STOP
            return

        # 选择最优前沿
        selected = self._select_frontier(frontiers)
        if selected:
            self._send_goal(selected)


if __name__ == '__main__':
    try:
        explorer = SemanticFrontierExplorer()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
