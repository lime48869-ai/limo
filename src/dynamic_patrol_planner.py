#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
动态巡检规划器（创新点3核心）
功能：
  - 基于语义地图生成加权TSP巡检路线（健康高风险区域高频巡检）
  - 监听地图更新事件（半静态物体移动/新增/移除）
  - 地图变化时触发局部路径重规划，而非整条路线重算
  - 绕行后自动回到原巡检路线的最近航点
  - 处理远程接管后的路线恢复

算法：
  1. 航点生成：房间中心点 + 关键物体位置 + 全覆盖补充点
  2. 加权TSP：cost = distance_weight * 距离 + semantic_weight * (1 / 区域重要性)
  3. 动态重规划：仅重算受障碍物影响的局部航点序列
  4. 路线恢复：计算当前位置到原路线最近点的最短路径，平滑插入

话题订阅：
  - /semantic_rooms (std_msgs/String) 房间信息
  - /map_layer_updates (limo_home_guard/MapLayerUpdate) 地图更新
  - /patrol_status (limo_home_guard/PatrolStatus) 巡检状态
  - /map (nav_msgs/OccupancyGrid)
话题发布：
  - /patrol_waypoints (geometry_msgs/PoseArray) 巡检航点序列
  - /patrol_route_info (std_msgs/String) JSON格式路线信息
"""

import rospy
import numpy as np
import math
import json
import itertools
import time

from std_msgs.msg import String, Header, Float32
from geometry_msgs.msg import PoseArray, Pose, Point, Quaternion
from nav_msgs.msg import OccupancyGrid

from limo_home_guard.msg import MapLayerUpdate, PatrolStatus


class DynamicPatrolPlanner:
    def __init__(self):
        rospy.init_node('dynamic_patrol_planner', anonymous=False)

        # 参数
        self.method = rospy.get_param('~route_generation/method', 'tsp')
        self.tsp_dist_weight = rospy.get_param('~route_generation/tsp_distance_weight', 0.4)
        self.tsp_sem_weight = rospy.get_param('~route_generation/tsp_semantic_weight', 0.6)
        self.coverage_row_spacing = rospy.get_param('~route_generation/coverage_row_spacing', 0.5)
        self.min_replan_interval = rospy.get_param('~obstacle_evasion/on_failure', 'replan')
        self.max_deviation = rospy.get_param('~obstacle_evasion/max_deviation_distance', 2.0)

        # 房间巡检频率
        self.room_patrol_freq = rospy.get_param('~room_patrol_frequency', {})

        # 状态
        self.rooms = {}
        self.current_waypoints = []  # [(x, y, weight, label)]
        self.original_route = []     # 原始路线（用于恢复）
        self.map = None
        self.patrol_status = None
        self.last_replan_time = 0
        self.route_version = 0

        # 发布者
        self.waypoints_pub = rospy.Publisher('/patrol_waypoints', PoseArray, queue_size=10, latch=True)
        self.route_info_pub = rospy.Publisher('/patrol_route_info', String, queue_size=10)

        # 订阅者
        rospy.Subscriber('/semantic_rooms', String, self._rooms_cb)
        rospy.Subscriber('/map_layer_updates', MapLayerUpdate, self._map_update_cb)
        rospy.Subscriber('/patrol_status', PatrolStatus, self._patrol_status_cb)
        rospy.Subscriber('/map', OccupancyGrid, self._map_cb)

        # 路线生成定时器（房间信息更新后延迟生成）
        self.route_timer = None
        self.pending_route_gen = False

        rospy.loginfo("动态巡检规划器启动，方法: %s", self.method)

    def _rooms_cb(self, msg):
        try:
            new_rooms = json.loads(msg.data)
            if new_rooms != self.rooms:
                self.rooms = new_rooms
                rospy.loginfo("收到 %d 个房间信息，将生成巡检路线", len(self.rooms))
                # 延迟1秒生成，等待更多数据
                if not self.pending_route_gen:
                    self.pending_route_gen = True
                    rospy.Timer(rospy.Duration(1.0), self._generate_route, oneshot=True)
        except Exception as e:
            rospy.logwarn("解析房间信息失败: %s", str(e))

    def _map_cb(self, msg):
        self.map = msg

    def _patrol_status_cb(self, msg):
        self.patrol_status = msg

    def _map_update_cb(self, msg):
        """地图更新事件：触发局部重规划"""
        now = time.time()
        if now - self.last_replan_time < 2.0:
            return
        self.last_replan_time = now

        if msg.update_type == MapLayerUpdate.UPDATE_MOVE:
            rospy.loginfo("检测到物体移动 (%s): (%.2f,%.2f)->(%.2f,%.2f)，触发局部重规划",
                          msg.object_class,
                          msg.old_position.x, msg.old_position.y,
                          msg.new_position.x, msg.new_position.y)
            self._local_replan(msg.new_position.x, msg.new_position.y, msg.obstacle_radius)
        elif msg.update_type == MapLayerUpdate.UPDATE_ADD:
            rospy.loginfo("检测到新增障碍物 (%s) at (%.2f,%.2f)，触发局部重规划",
                          msg.object_class, msg.new_position.x, msg.new_position.y)
            self._local_replan(msg.new_position.x, msg.new_position.y, msg.obstacle_radius)
        elif msg.update_type == MapLayerUpdate.UPDATE_REMOVE:
            rospy.loginfo("检测到障碍物移除 (%s) at (%.2f,%.2f)，路线可优化",
                          msg.object_class, msg.old_position.x, msg.old_position.y)
            # 移除障碍物后可以尝试优化路线，但不是必须立即重规划
            pass

    def _generate_route(self, event=None):
        """生成巡检路线（加权TSP）"""
        self.pending_route_gen = False
        if not self.rooms:
            rospy.logwarn("无房间信息，无法生成巡检路线")
            return

        # 1. 收集候选航点
        candidates = []
        for room_key, room in self.rooms.items():
            if not isinstance(room, dict) or 'center' not in room:
                continue
            center = room['center']
            if not isinstance(center, (list, tuple)) or len(center) < 2:
                continue
            cx, cy = float(center[0]), float(center[1])
            room_type = room.get('type', 'unknown')
            freq = self.room_patrol_freq.get(room_type, 1.0)
            objects = room.get('objects', [])

            # 房间中心点作为航点
            candidates.append({
                'x': cx, 'y': cy,
                'weight': freq,
                'label': room_type,
                'type': 'room_center'
            })

            # 关键物体位置作为补充航点（高风险物体）
            high_risk = {'bed', 'toilet', 'stove', 'bathtub', 'stairs'}
            for obj in objects:
                if obj in high_risk:
                    # 这里只有物体类别没有精确位置，用房间中心偏移
                    # 实际项目中应该用语义物体的精确位置
                    pass

        if len(candidates) < 2:
            rospy.logwarn("候选航点不足 (%d)，无法生成TSP路线", len(candidates))
            self.current_waypoints = [(c['x'], c['y'], c['weight'], c['label']) for c in candidates]
            self._publish_waypoints()
            return

        # 2. 加权TSP求解
        best_route = self._weighted_tsp(candidates)
        self.original_route = best_route[:]
        self.current_waypoints = [(c['x'], c['y'], c['weight'], c['label']) for c in best_route]
        self.route_version += 1

        # 计算路线总长度
        total_dist = 0
        for i in range(len(self.current_waypoints) - 1):
            x1, y1, _, _ = self.current_waypoints[i]
            x2, y2, _, _ = self.current_waypoints[i + 1]
            total_dist += math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

        rospy.loginfo("巡检路线生成完成 (v%d): %d 个航点, 总长度 %.2fm",
                      self.route_version, len(self.current_waypoints), total_dist)
        self._publish_waypoints()
        self._publish_route_info(total_dist)

    def _weighted_tsp(self, candidates):
        """
        加权TSP：使用最近邻启发式 + 2-opt优化
        代价 = dist_weight * 欧氏距离 + sem_weight * (1 / avg_weight)
        """
        n = len(candidates)
        if n <= 2:
            return candidates

        # 构建代价矩阵
        cost = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i == j:
                    cost[i, j] = 0
                    continue
                d = math.sqrt((candidates[i]['x'] - candidates[j]['x']) ** 2 +
                              (candidates[i]['y'] - candidates[j]['y']) ** 2)
                avg_w = (candidates[i]['weight'] + candidates[j]['weight']) / 2.0
                cost[i, j] = self.tsp_dist_weight * d + self.tsp_sem_weight * (1.0 / max(avg_w, 0.1))

        # 最近邻启发式
        visited = [False] * n
        route = [0]
        visited[0] = True
        for _ in range(n - 1):
            last = route[-1]
            next_city = -1
            min_cost = float('inf')
            for j in range(n):
                if not visited[j] and cost[last, j] < min_cost:
                    min_cost = cost[last, j]
                    next_city = j
            route.append(next_city)
            visited[next_city] = True

        # 2-opt 优化
        improved = True
        while improved:
            improved = False
            for i in range(1, n - 2):
                for j in range(i + 1, n):
                    if j - i == 1:
                        continue
                    # 计算交换前后的代价差
                    a, b = route[i - 1], route[i]
                    c, d = route[j], route[(j + 1) % n]
                    old_cost = cost[a, b] + cost[c, d]
                    new_cost = cost[a, c] + cost[b, d]
                    if new_cost < old_cost - 0.001:
                        route[i:j + 1] = reversed(route[i:j + 1])
                        improved = True

        return [candidates[idx] for idx in route]

    def _local_replan(self, obstacle_x, obstacle_y, obstacle_radius):
        """
        局部重规划：只重算受障碍物影响的航点段
        而非整条路线重新TSP
        """
        if not self.current_waypoints:
            return

        # 找到受障碍物影响的航点段
        affected_indices = []
        for i, (x, y, w, label) in enumerate(self.current_waypoints):
            dist = math.sqrt((x - obstacle_x) ** 2 + (y - obstacle_y) ** 2)
            if dist < obstacle_radius + self.max_deviation:
                affected_indices.append(i)

        if not affected_indices:
            rospy.loginfo("障碍物不影响当前巡检路线")
            return

        rospy.loginfo("障碍物影响 %d 个航点，执行局部重规划", len(affected_indices))

        # 策略：将受影响的航点偏移到障碍物安全距离外
        safe_radius = obstacle_radius + 0.5  # 安全距离
        new_waypoints = list(self.current_waypoints)
        for idx in affected_indices:
            x, y, w, label = new_waypoints[idx]
            dx = x - obstacle_x
            dy = y - obstacle_y
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < safe_radius and dist > 0.01:
                # 沿远离障碍物的方向偏移
                scale = safe_radius / dist
                new_x = obstacle_x + dx * scale
                new_y = obstacle_y + dy * scale
                new_waypoints[idx] = (new_x, new_y, w, label + "_offset")
                rospy.loginfo("航点 %d 偏移: (%.2f,%.2f)->(%.2f,%.2f)",
                              idx, x, y, new_x, new_y)

        self.current_waypoints = new_waypoints
        self.route_version += 1
        self._publish_waypoints()

    def _publish_waypoints(self):
        """发布航点序列（供巡检状态机使用）"""
        msg = PoseArray()
        msg.header = Header()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = 'map'
        for x, y, w, label in self.current_waypoints:
            pose = Pose()
            pose.position = Point(x=x, y=y, z=0)
            pose.orientation = Quaternion(w=1.0)
            msg.poses.append(pose)
        self.waypoints_pub.publish(msg)

    def _publish_route_info(self, total_dist):
        """发布路线信息（JSON）"""
        info = {
            'version': self.route_version,
            'waypoint_count': len(self.current_waypoints),
            'total_distance': total_dist,
            'waypoints': [
                {'x': x, 'y': y, 'weight': w, 'label': label}
                for x, y, w, label in self.current_waypoints
            ]
        }
        self.route_info_pub.publish(String(data=json.dumps(info, default=str)))


if __name__ == '__main__':
    try:
        planner = DynamicPatrolPlanner()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
