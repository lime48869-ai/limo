#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语义标注器
功能：
  - 订阅 YOLO 检测结果（/detected_objects）
  - 将物体投影到地图坐标系，维护语义物体列表
  - 推断房间类型（根据检测到的物体组合）
  - 发布语义地图（/semantic_map）和前沿语义权重（/frontier_semantic_weights）
  - 为创新点1（语义加权探索）和创新点3（加权TSP巡检）提供语义数据

话题订阅：
  - /detected_objects (limo_home_guard/SemanticObject)
话题发布：
  - /semantic_objects (limo_home_guard/SemanticObject) 去重合并后的物体列表
  - /semantic_rooms (std_msgs/String) JSON格式的房间信息
"""

import rospy
import yaml
import math
import json
import time
from collections import defaultdict

from std_msgs.msg import String, Header
from geometry_msgs.msg import Point
from limo_home_guard.msg import SemanticObject


class SemanticLabeler:
    def __init__(self):
        rospy.init_node('semantic_labeler', anonymous=False)

        # 加载语义权重配置
        weights_file = rospy.get_param('~semantic_weights_file', '')
        self.semantic_weights = {}
        self.room_inference = {}
        self.room_patrol_freq = {}
        self._load_config()

        # 物体数据库：key=(class, grid_x, grid_y)，value=物体信息
        self.objects = {}
        self.object_merge_distance = rospy.get_param('~merge_distance', 0.5)  # 米
        self.grid_resolution = rospy.get_param('~grid_resolution', 0.5)  # 合并用的粗网格

        # 房间推断结果
        self.rooms = {}  # {room_name: {center: (x,y), objects: set(), confidence: float}}

        # 发布者
        self.objects_pub = rospy.Publisher('/semantic_objects', SemanticObject, queue_size=50)
        self.rooms_pub = rospy.Publisher('/semantic_rooms', String, queue_size=10)

        # 订阅者
        rospy.Subscriber('/detected_objects', SemanticObject, self._object_cb)

        # 房间推断定时器
        self.room_timer = rospy.Timer(rospy.Duration(5.0), self._infer_rooms)

        rospy.loginfo("语义标注器启动，已加载 %d 个语义类别权重", len(self.semantic_weights))

    def _load_config(self):
        """加载语义权重配置"""
        try:
            # 从参数服务器读取（launch中已load yaml）
            self.semantic_weights = rospy.get_param('~semantic_weights', {})
            self.room_inference = rospy.get_param('~room_inference', {})
            self.room_patrol_freq = rospy.get_param('~room_patrol_frequency', {})
        except Exception as e:
            rospy.logwarn("加载语义权重配置失败: %s", str(e))
            # 默认权重
            self.semantic_weights = {'bed': 10, 'toilet': 10, 'stove': 9, 'sofa': 4, 'chair': 3}

    def _object_cb(self, msg):
        """接收YOLO检测结果，去重合并"""
        cls = msg.class_name.lower()
        x = msg.map_position.point.x
        y = msg.map_position.point.y

        # 粗网格键
        gx = int(x / self.grid_resolution)
        gy = int(y / self.grid_resolution)
        key = (cls, gx, gy)

        if key in self.objects:
            # 更新已有物体：加权平均位置，增加持久性
            existing = self.objects[key]
            existing['x'] = existing['x'] * 0.7 + x * 0.3
            existing['y'] = existing['y'] * 0.7 + y * 0.3
            existing['confidence'] = max(existing['confidence'], msg.confidence)
            existing['persistence_score'] = min(1.0, existing['persistence_score'] + 0.05)
            existing['last_seen'] = time.time()
            existing['count'] += 1
        else:
            # 新物体
            self.objects[key] = {
                'class': cls,
                'x': x, 'y': y,
                'confidence': msg.confidence,
                'persistence_score': 0.3,
                'persistence_layer': msg.persistence_layer,
                'last_seen': time.time(),
                'count': 1,
                'width': msg.width,
                'height': msg.height,
            }

        # 发布合并后的物体
        obj = self.objects[key]
        out = SemanticObject()
        out.header = Header()
        out.header.stamp = rospy.Time.now()
        out.header.frame_id = 'map'
        out.class_name = obj['class']
        out.confidence = obj['confidence']
        out.map_position.point = Point(x=obj['x'], y=obj['y'], z=0)
        out.width = obj['width']
        out.height = obj['height']
        out.persistence_layer = obj['persistence_layer']
        out.persistence_score = obj['persistence_score']
        self.objects_pub.publish(out)

    def _infer_rooms(self, event):
        """根据检测到的物体推断房间类型"""
        if not self.objects:
            return

        # 按位置聚类（简单的距离聚类）
        clusters = []  # 每个cluster: {center:(x,y), objects:[(cls, x, y)]}
        cluster_radius = 2.0  # 米，同一房间内物体的最大间距

        for key, obj in self.objects.items():
            if time.time() - obj['last_seen'] > 300:  # 5分钟未出现的物体不参与房间推断
                continue
            placed = False
            for cl in clusters:
                cx, cy = cl['center']
                dist = math.sqrt((obj['x'] - cx) ** 2 + (obj['y'] - cy) ** 2)
                if dist < cluster_radius:
                    cl['objects'].append(obj)
                    # 更新中心
                    n = len(cl['objects'])
                    cl['center'] = (
                        cx * (n - 1) / n + obj['x'] / n,
                        cy * (n - 1) / n + obj['y'] / n
                    )
                    placed = True
                    break
            if not placed:
                clusters.append({'center': (obj['x'], obj['y']), 'objects': [obj]})

        # 对每个聚类推断房间类型
        self.rooms = {}
        for i, cl in enumerate(clusters):
            obj_classes = set(o['class'] for o in cl['objects'])
            best_room = None
            best_score = 0
            for room_name, indicators in self.room_inference.items():
                score = len(obj_classes & set(indicators))
                if score > best_score:
                    best_score = score
                    best_room = room_name

            if best_room and best_score >= 1:
                room_key = "{}_{}".format(best_room, i)
                self.rooms[room_key] = {
                    'type': best_room,
                    'center': cl['center'],
                    'objects': list(obj_classes),
                    'confidence': best_score / max(len(self.room_inference.get(best_room, [])), 1),
                    'patrol_frequency': self.room_patrol_freq.get(best_room, 1.0),
                }

        # 发布房间信息
        rooms_json = json.dumps(self.rooms, default=str)
        self.rooms_pub.publish(String(data=rooms_json))

        if self.rooms:
            rospy.loginfo_throttle(30, "推断出 %d 个房间: %s", len(self.rooms),
                                   [(r['type'], round(r['center'][0], 1), round(r['center'][1], 1)) for r in self.rooms.values()])

    def get_semantic_weight_at(self, x, y, radius=1.0):
        """获取指定位置附近的语义权重（用于前沿探索加权）"""
        max_weight = 1.0
        for obj in self.objects.values():
            dist = math.sqrt((obj['x'] - x) ** 2 + (obj['y'] - y) ** 2)
            if dist < radius:
                w = self.semantic_weights.get(obj['class'], 1.0)
                max_weight = max(max_weight, w)
        return max_weight

    def get_room_at(self, x, y):
        """获取指定位置所属的房间类型"""
        for room in self.rooms.values():
            cx, cy = room['center']
            if math.sqrt((cx - x) ** 2 + (cy - y) ** 2) < 2.5:
                return room['type']
        return 'unknown'


if __name__ == '__main__':
    try:
        labeler = SemanticLabeler()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
