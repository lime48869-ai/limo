#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多层地图管理器（创新点2基础设施）
功能：
  - 维护三层地图：静态层（墙/固定家具）、半静态层（可移动家具）、动态层（人/临时物品）
  - 每个栅格维护持久性分数，根据观测时间自动升降级
  - 检测半静态物体的移动（椅子从A移到B），触发地图更新
  - 将半静态层注入 move_base 全局代价地图，实现动态路径重规划
  - 静态层用于 amcl 定位（稳定），动态层仅用于局部避障

话题订阅：
  - /map (nav_msgs/OccupancyGrid) SLAM原始地图
  - /semantic_objects (limo_home_guard/SemanticObject) 语义物体
  - /scan (sensor_msgs/LaserScan) 雷达数据（用于动态障碍物检测）
话题发布：
  - /map_static (nav_msgs/OccupancyGrid) 静态层
  - /map_semi_static (nav_msgs/OccupancyGrid) 半静态层
  - /map_dynamic (nav_msgs/OccupancyGrid) 动态层
  - /map_layer_updates (limo_home_guard/MapLayerUpdate) 地图更新事件
服务：
  - /get_map_layer (limo_home_guard/GetMapLayer) 获取指定图层
"""

import rospy
import numpy as np
import math
import time
from collections import deque

from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Point
from std_msgs.msg import Header

from limo_home_guard.msg import MapLayerUpdate, SemanticObject
from limo_home_guard.srv import GetMapLayer, GetMapLayerResponse


class Layer:
    """单图层数据"""
    def __init__(self, name, width, height, resolution, origin_x, origin_y):
        self.name = name
        self.width = width
        self.height = height
        self.resolution = resolution
        self.origin_x = origin_x
        self.origin_y = origin_y
        # 占用栅格：-1未知, 0自由, 100占用
        self.grid = np.full((height, width), -1, dtype=np.int8)
        # 持久性分数：0.0-1.0
        self.persistence = np.zeros((height, width), dtype=np.float32)
        # 最后观测时间
        self.last_observed = np.zeros((height, width), dtype=np.float64)

    def world_to_grid(self, x, y):
        gx = int((x - self.origin_x) / self.resolution)
        gy = int((y - self.origin_y) / self.resolution)
        return gx, gy

    def grid_to_world(self, gx, gy):
        x = gx * self.resolution + self.origin_x
        y = gy * self.resolution + self.origin_y
        return x, y

    def in_bounds(self, gx, gy):
        return 0 <= gx < self.width and 0 <= gy < self.height

    def to_msg(self):
        msg = OccupancyGrid()
        msg.header = Header()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = 'map'
        msg.info.width = self.width
        msg.info.height = self.height
        msg.info.resolution = self.resolution
        msg.info.origin.position.x = self.origin_x
        msg.info.origin.position.y = self.origin_y
        msg.info.origin.orientation.w = 1.0
        # int8 -> int8 list (ROS expects -1, 0-100)
        msg.data = [int(v) for v in self.grid.flatten()]
        return msg


class MultiLayerMap:
    def __init__(self):
        rospy.init_node('multi_layer_map', anonymous=False)

        # 参数
        self.resolution = rospy.get_param('~resolution', 0.05)
        self.map_width = rospy.get_param('~map_width', 400)   # 栅格数
        self.map_height = rospy.get_param('~map_height', 400)
        self.origin_x = rospy.get_param('~origin_x', -10.0)
        self.origin_y = rospy.get_param('~origin_y', -10.0)

        # 持久性参数
        self.static_threshold = rospy.get_param('~layers/static/persistence_threshold', 0.9)
        self.semi_static_threshold = rospy.get_param('~layers/semi_static/persistence_threshold', 0.5)
        self.persist_increase = rospy.get_param('~persistence/increase_per_observation', 0.05)
        self.persist_decrease = rospy.get_param('~persistence/decrease_per_miss', 0.02)
        self.move_threshold = rospy.get_param('~layers/semi_static/move_threshold', 0.3)
        self.missing_frames = rospy.get_param('~layers/semi_static/missing_frames_threshold', 30)
        self.min_replan_interval = rospy.get_param('~replanning_trigger/min_replan_interval', 2.0)

        # 可移动/静态物体类别
        self.movable_classes = set(rospy.get_param('~movable_classes', []))
        self.static_classes = set(rospy.get_param('~static_classes', []))

        # 三层地图
        self.static_layer = Layer('static', self.map_width, self.map_height,
                                  self.resolution, self.origin_x, self.origin_y)
        self.semi_static_layer = Layer('semi_static', self.map_width, self.map_height,
                                       self.resolution, self.origin_x, self.origin_y)
        self.dynamic_layer = Layer('dynamic', self.map_width, self.map_height,
                                   self.resolution, self.origin_x, self.origin_y)

        # 半静态物体追踪：key=class, value={position, persistence, missing_count}
        self.tracked_objects = {}
        # 地图更新事件队列
        self.update_events = deque()
        self.last_replan_time = 0

        # 原始SLAM地图
        self.raw_map = None

        # 发布者
        self.static_pub = rospy.Publisher('/map_static', OccupancyGrid, queue_size=1, latch=True)
        self.semi_static_pub = rospy.Publisher('/map_semi_static', OccupancyGrid, queue_size=1, latch=True)
        self.dynamic_pub = rospy.Publisher('/map_dynamic', OccupancyGrid, queue_size=1, latch=True)
        self.update_pub = rospy.Publisher('/map_layer_updates', MapLayerUpdate, queue_size=20)

        # 订阅者
        rospy.Subscriber('/map', OccupancyGrid, self._map_cb)
        rospy.Subscriber('/semantic_objects', SemanticObject, self._semantic_cb)
        rospy.Subscriber('/scan', LaserScan, self._scan_cb)

        # 服务
        rospy.Service('/get_map_layer', GetMapLayer, self._get_layer_cb)

        # 发布定时器
        self.pub_timer = rospy.Timer(rospy.Duration(1.0), self._publish_layers)
        # 持久性衰减定时器
        self.decay_timer = rospy.Timer(rospy.Duration(1.0), self._decay_persistence)

        rospy.loginfo("多层地图管理器启动，地图尺寸: %dx%d 栅格 (%.1fm x %.1fm)",
                      self.map_width, self.map_height,
                      self.map_width * self.resolution, self.map_height * self.resolution)

    def _map_cb(self, msg):
        """接收SLAM地图，初始化静态层"""
        self.raw_map = msg
        # 将SLAM地图作为静态层基础（只在首次或尺寸变化时复制）
        if msg.info.width != self.static_layer.width or msg.info.height != self.static_layer.height:
            rospy.loginfo("SLAM地图尺寸变化: %dx%d, 重新初始化图层", msg.info.width, msg.info.height)
            self._resize_layers(msg)
        # 静态层从SLAM地图更新（SLAM地图本身是相对静态的）
        self._update_static_from_slam(msg)

    def _resize_layers(self, msg):
        """根据SLAM地图调整图层尺寸"""
        w = msg.info.width
        h = msg.info.height
        res = msg.info.resolution
        ox = msg.info.origin.position.x
        oy = msg.info.origin.position.y
        for layer in [self.static_layer, self.semi_static_layer, self.dynamic_layer]:
            layer.width = w
            layer.height = h
            layer.resolution = res
            layer.origin_x = ox
            layer.origin_y = oy
            layer.grid = np.full((h, w), -1, dtype=np.int8)
            layer.persistence = np.zeros((h, w), dtype=np.float32)
            layer.last_observed = np.zeros((h, w), dtype=np.float64)

    def _update_static_from_slam(self, msg):
        """从SLAM地图更新静态层"""
        data = np.array(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        # SLAM中确定的障碍物（>50）提升静态层持久性
        mask_occ = data > 50
        mask_free = data == 0
        now = time.time()

        # 障碍物：增加持久性
        self.static_layer.persistence[mask_occ] = np.minimum(
            1.0, self.static_layer.persistence[mask_occ] + self.persist_increase)
        self.static_layer.last_observed[mask_occ] = now

        # 自由空间：降低持久性（如果之前有障碍物标记）
        decay_mask = mask_free & (self.static_layer.persistence > 0)
        self.static_layer.persistence[decay_mask] = np.maximum(
            0, self.static_layer.persistence[decay_mask] - self.persist_decrease * 0.1)

        # 持久性超过阈值的标记为静态障碍物
        self.static_layer.grid = np.where(
            self.static_layer.persistence >= self.static_threshold, 100,
            np.where(data == 0, 0, -1))

    def _semantic_cb(self, msg):
        """接收语义物体，更新半静态/动态层"""
        cls = msg.class_name.lower()
        x = msg.map_position.point.x
        y = msg.map_position.point.y
        radius = max(msg.width, msg.height, 0.2)  # 物体半径

        # 判断图层归属
        if cls in self.static_classes:
            target_layer = self.static_layer
            layer_id = MapLayerUpdate.LAYER_STATIC
        elif cls in self.movable_classes:
            target_layer = self.semi_static_layer
            layer_id = MapLayerUpdate.LAYER_SEMI_STATIC
            # 追踪可移动物体
            self._track_movable_object(cls, x, y, radius)
        else:
            target_layer = self.dynamic_layer
            layer_id = MapLayerUpdate.LAYER_DYNAMIC

        # 在目标层标记障碍物
        self._mark_obstacle(target_layer, x, y, radius, layer_id, cls)

    def _track_movable_object(self, cls, x, y, radius):
        """追踪可移动物体，检测位置变化"""
        key = cls
        now = time.time()

        if key in self.tracked_objects:
            tracked = self.tracked_objects[key]
            old_x, old_y = tracked['position']
            dist = math.sqrt((x - old_x) ** 2 + (y - old_y) ** 2)

            if dist > self.move_threshold:
                # 物体移动了！
                rospy.loginfo("检测到 %s 移动: (%.2f,%.2f) -> (%.2f,%.2f), 距离 %.2fm",
                              cls, old_x, old_y, x, y, dist)
                # 发布移动事件
                update = MapLayerUpdate()
                update.layer = MapLayerUpdate.LAYER_SEMI_STATIC
                update.update_type = MapLayerUpdate.UPDATE_MOVE
                update.old_position = Point(x=old_x, y=old_y, z=0)
                update.new_position = Point(x=x, y=y, z=0)
                update.obstacle_radius = radius
                update.object_class = cls
                update.persistence_score = tracked.get('persistence', 0.5)
                self.update_pub.publish(update)
                self.update_events.append(update)
                self._trigger_replan()

                # 清除旧位置
                self._clear_obstacle(self.semi_static_layer, old_x, old_y, radius * 1.5)

            tracked['position'] = (x, y)
            tracked['persistence'] = min(1.0, tracked.get('persistence', 0.3) + 0.05)
            tracked['last_seen'] = now
            tracked['missing_count'] = 0
        else:
            self.tracked_objects[key] = {
                'position': (x, y),
                'radius': radius,
                'persistence': 0.3,
                'last_seen': now,
                'missing_count': 0,
            }

    def _mark_obstacle(self, layer, x, y, radius, layer_id, cls=''):
        """在指定图层标记障碍物（圆形区域）"""
        gx, gy = layer.world_to_grid(x, y)
        r = int(radius / layer.resolution)
        now = time.time()

        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy <= r * r:
                    px, py = gx + dx, gy + dy
                    if layer.in_bounds(px, py):
                        layer.grid[py, px] = 100
                        layer.persistence[py, px] = min(1.0, layer.persistence[py, px] + self.persist_increase)
                        layer.last_observed[py, px] = now

    def _clear_obstacle(self, layer, x, y, radius):
        """清除指定位置的障碍物标记"""
        gx, gy = layer.world_to_grid(x, y)
        r = int(radius / layer.resolution)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy <= r * r:
                    px, py = gx + dx, gy + dy
                    if layer.in_bounds(px, py):
                        layer.grid[py, px] = 0
                        layer.persistence[py, px] = 0

    def _scan_cb(self, msg):
        """雷达数据：检测动态障碍物（人等），更新动态层"""
        # 简化实现：将雷达数据中与静态地图不符的障碍物标记为动态
        # 完整实现需要激光扫描匹配，这里只做基础的动态层衰减
        pass

    def _decay_persistence(self, event):
        """持久性衰减 + 丢失物体检测"""
        now = time.time()

        # 动态层快速衰减
        self.dynamic_layer.persistence *= 0.9
        dynamic_clear = self.dynamic_layer.persistence < 0.1
        self.dynamic_layer.grid[dynamic_clear] = np.where(
            self.raw_map is not None, 0, self.dynamic_layer.grid[dynamic_clear])

        # 半静态层慢速衰减
        self.semi_static_layer.persistence *= 0.99

        # 检查丢失的可移动物体
        for key in list(self.tracked_objects.keys()):
            tracked = self.tracked_objects[key]
            if now - tracked['last_seen'] > 1.0:  # 1秒未更新
                tracked['missing_count'] += 1
                if tracked['missing_count'] > self.missing_frames:
                    rospy.loginfo("物体 %s 长时间未出现，标记为已移除", key)
                    x, y = tracked['position']
                    self._clear_obstacle(self.semi_static_layer, x, y, tracked['radius'] * 1.5)
                    update = MapLayerUpdate()
                    update.layer = MapLayerUpdate.LAYER_SEMI_STATIC
                    update.update_type = MapLayerUpdate.UPDATE_REMOVE
                    update.old_position = Point(x=x, y=y, z=0)
                    update.object_class = key
                    self.update_pub.publish(update)
                    self._trigger_replan()
                    del self.tracked_objects[key]

    def _trigger_replan(self):
        """触发导航重规划"""
        now = time.time()
        if now - self.last_replan_time > self.min_replan_interval:
            self.last_replan_time = now
            # 通过发布空的速度消息触发move_base重新规划
            # 实际项目中可以调用move_base的clear_costmaps服务
            rospy.loginfo("触发全局路径重规划")
            try:
                import subprocess
                subprocess.Popen(['rosservice', 'call', '/move_base/clear_costmaps'])
            except Exception:
                pass

    def _publish_layers(self, event):
        """发布三层地图"""
        self.static_pub.publish(self.static_layer.to_msg())
        self.semi_static_pub.publish(self.semi_static_layer.to_msg())
        self.dynamic_pub.publish(self.dynamic_layer.to_msg())

    def _get_layer_cb(self, req):
        if req.layer == GetMapLayer.LAYER_STATIC:
            return GetMapLayerResponse(map=self.static_layer.to_msg())
        elif req.layer == GetMapLayer.LAYER_SEMI_STATIC:
            return GetMapLayerResponse(map=self.semi_static_layer.to_msg())
        else:
            return GetMapLayerResponse(map=self.dynamic_layer.to_msg())


if __name__ == '__main__':
    try:
        mlm = MultiLayerMap()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
