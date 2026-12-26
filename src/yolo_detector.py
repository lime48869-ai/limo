#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 检测节点
功能：
  - 订阅相机RGB图像，用YOLOv8检测物体
  - 检测类别：家具（床/椅子/沙发等）+ 异常（火灾/烟雾/摔倒/漏水）
  - 发布检测结果到 /detected_objects 话题
  - 发布带标注的图像到 /detected_image
  - 异常事件（摔倒/火灾/烟雾/漏水）发布到 /alert_events

注意：Jetson Nano 上运行 YOLOv8n 约 10-15 FPS，建议 detect_rate=3-5
话题订阅：
  - /camera/color/image_raw (sensor_msgs/Image)
  - /camera/aligned_depth_to_color/image_raw (sensor_msgs/Image)
  - /camera/color/camera_info (sensor_msgs/CameraInfo)
话题发布：
  - /detected_objects (limo_home_guard/SemanticObject[]) 用自定义消息数组
  - /detected_image (sensor_msgs/Image) 标注图像
  - /alert_events (limo_home_guard/AlertEvent) 告警事件
"""

import rospy
import cv2
import numpy as np
import math
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PointStamped, Point
from std_msgs.msg import Header

from limo_home_guard.msg import SemanticObject, AlertEvent


class YOLODetector:
    def __init__(self):
        rospy.init_node('yolo_detector', anonymous=False)

        # 参数
        self.model_path = rospy.get_param('~model_path', 'yolov8n.pt')
        self.conf_threshold = rospy.get_param('~confidence_threshold', 0.5)
        self.detect_rate = rospy.get_param('~detect_rate', 5.0)
        self.camera_topic = rospy.get_param('~camera_topic', '/camera/color/image_raw')
        self.depth_topic = rospy.get_param('~depth_topic', '/camera/aligned_depth_to_color/image_raw')
        self.camera_info_topic = rospy.get_param('~camera_info_topic', '/camera/color/camera_info')
        self.publish_semantic = rospy.get_param('~publish_semantic_objects', True)

        # 异常检测类别（这些类别触发告警）
        self.alert_classes = {
            'fire': AlertEvent.ALERT_FIRE,
            'smoke': AlertEvent.ALERT_SMOKE,
            'person_fallen': AlertEvent.ALERT_FALL,
            'fall': AlertEvent.ALERT_FALL,
            'water_pool': AlertEvent.ALERT_WATER_LEAK,
            'water': AlertEvent.ALERT_WATER_LEAK,
        }

        # 相机内参
        self.camera_intrinsics = None
        self.latest_image = None
        self.latest_depth = None
        self.bridge = CvBridge()

        # 加载模型
        self.model = None
        self._load_model()

        # 发布者
        self.objects_pub = rospy.Publisher('/detected_objects', SemanticObject, queue_size=20)
        self.image_pub = rospy.Publisher('/detected_image', Image, queue_size=5)
        self.alert_pub = rospy.Publisher('/alert_events', AlertEvent, queue_size=10)

        # 订阅者
        rospy.Subscriber(self.camera_topic, Image, self._image_cb, queue_size=1, buff_size=2**24)
        rospy.Subscriber(self.depth_topic, Image, self._depth_cb, queue_size=1, buff_size=2**24)
        rospy.Subscriber(self.camera_info_topic, CameraInfo, self._camera_info_cb)

        # 检测定时器
        self.detect_timer = rospy.Timer(rospy.Duration(1.0 / self.detect_rate), self._detect_timer_cb)

        rospy.loginfo("YOLOv8 检测节点启动，模型: %s, 检测频率: %.1f Hz", self.model_path, self.detect_rate)

    def _load_model(self):
        """加载YOLOv8模型"""
        try:
            from ultralytics import YOLO
            self.model = YOLO(self.model_path)
            # 预热
            rospy.loginfo("YOLOv8 模型加载成功，预热中...")
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            self.model(dummy, verbose=False)
            rospy.loginfo("YOLOv8 预热完成")
        except ImportError:
            rospy.logerr("ultralytics 未安装！请运行: pip3 install ultralytics")
            rospy.logerr("Jetson Nano 安装指南见 docs/PHASE0_SETUP.md")
        except Exception as e:
            rospy.logerr("YOLOv8 模型加载失败: %s", str(e))

    def _image_cb(self, msg):
        try:
            self.latest_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except CvBridgeError as e:
            rospy.logerr("图像转换失败: %s", str(e))

    def _depth_cb(self, msg):
        try:
            self.latest_depth = self.bridge.imgmsg_to_cv2(msg, '16UC1')
        except CvBridgeError as e:
            rospy.logerr("深度图转换失败: %s", str(e))

    def _camera_info_cb(self, msg):
        self.camera_intrinsics = {
            'fx': msg.K[0], 'fy': msg.K[4],
            'cx': msg.K[2], 'cy': msg.K[5],
            'width': msg.width, 'height': msg.height
        }

    def _detect_timer_cb(self, event):
        if self.model is None or self.latest_image is None:
            return

        image = self.latest_image.copy()
        img_h, img_w = image.shape[:2]

        # YOLOv8 推理
        try:
            results = self.model(image, conf=self.conf_threshold, verbose=False)
        except Exception as e:
            rospy.logerr_throttle(5, "YOLO推理失败: %s", str(e))
            return

        annotated = image.copy()

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                cls_id = int(box.cls[0])
                cls_name = self.model.names[cls_id]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # 计算物体中心像素坐标
                cx_px = (x1 + x2) // 2
                cy_px = (y1 + y2) // 2

                # 深度估计
                depth_m = self._get_depth_at(cx_px, cy_px)

                # 投影到地图坐标
                map_x, map_y = self._pixel_to_map(cx_px, cy_px, depth_m)

                # 估计物体在地图中的尺寸
                obj_w = (x2 - x1) / img_w * depth_m * 0.5  # 粗略估计
                obj_h = (y2 - y1) / img_h * depth_m * 0.5

                # 发布语义物体
                if self.publish_semantic:
                    obj_msg = SemanticObject()
                    obj_msg.header = Header()
                    obj_msg.header.stamp = rospy.Time.now()
                    obj_msg.header.frame_id = 'map'
                    obj_msg.class_name = cls_name
                    obj_msg.confidence = conf
                    obj_msg.map_position = PointStamped()
                    obj_msg.map_position.header = obj_msg.header
                    obj_msg.map_position.point = Point(x=map_x, y=map_y, z=0)
                    obj_msg.width = obj_w
                    obj_msg.height = obj_h
                    # 初始图层：根据类别判断（多层地图管理器会进一步更新持久性）
                    obj_msg.persistence_layer = self._initial_layer(cls_name)
                    obj_msg.persistence_score = 0.3
                    self.objects_pub.publish(obj_msg)

                # 异常检测
                alert_type = self.alert_classes.get(cls_name.lower())
                if alert_type is not None and conf > 0.6:
                    self._publish_alert(alert_type, cls_name, conf, map_x, map_y, image)

                # 画框
                color = self._get_color(cls_name)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                label = "{} {:.2f}".format(cls_name, conf)
                cv2.putText(annotated, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # 发布标注图像
        try:
            self.image_pub.publish(self.bridge.cv2_to_imgmsg(annotated, 'bgr8'))
        except CvBridgeError:
            pass

    def _get_depth_at(self, px, py):
        """获取指定像素的深度值（米）"""
        if self.latest_depth is None:
            return 0.0
        h, w = self.latest_depth.shape
        px = max(0, min(px, w - 1))
        py = max(0, min(py, h - 1))
        # 取周围5x5平均，减少噪声
        region = self.latest_depth[max(0, py-2):py+3, max(0, px-2):px+3]
        valid = region[region > 0]
        if len(valid) == 0:
            return 0.0
        return float(np.median(valid)) / 1000.0  # mm -> m

    def _pixel_to_map(self, px, py, depth):
        """像素坐标+深度 → 地图坐标（简化：假设相机水平朝前）"""
        if self.camera_intrinsics is None or depth <= 0:
            return 0.0, 0.0
        fx = self.camera_intrinsics['fx']
        fy = self.camera_intrinsics['fy']
        cx = self.camera_intrinsics['cx']
        cy = self.camera_intrinsics['cy']

        # 相机坐标系：x前，y左，z上（简化）
        x_cam = depth
        y_cam = -(px - cx) * depth / fx
        # z_cam = (py - cy) * depth / fy  # 高度，地面投影忽略

        # 假设相机在 base_link 前方0.1m，高度0.3m，水平安装
        map_x = x_cam + 0.1
        map_y = y_cam
        return map_x, map_y

    def _initial_layer(self, cls_name):
        """根据类别判断初始图层"""
        static = {'wall', 'door', 'refrigerator', 'stove', 'oven', 'washing_machine',
                  'water_heater', 'bathtub', 'toilet', 'sink', 'cabinet', 'bed'}
        movable = {'chair', 'table', 'dining_table', 'desk', 'trash_bin', 'suitcase',
                   'box', 'bucket', 'fan', 'floor_lamp'}
        name = cls_name.lower()
        if name in static:
            return 2  # STATIC
        elif name in movable:
            return 1  # SEMI_STATIC
        else:
            return 0  # DYNAMIC

    def _get_color(self, cls_name):
        """不同类别不同颜色"""
        name = cls_name.lower()
        if name in ('fire', 'smoke'):
            return (0, 0, 255)  # 红
        if name in ('person_fallen', 'fall'):
            return (0, 165, 255)  # 橙
        if name in ('water_pool', 'water'):
            return (255, 255, 0)  # 青
        return (0, 255, 0)  # 绿（普通物体）

    def _publish_alert(self, alert_type, cls_name, conf, x, y, image):
        """发布告警事件"""
        alert = AlertEvent()
        alert.header = Header()
        alert.header.stamp = rospy.Time.now()
        alert.header.frame_id = 'map'
        alert.alert_type = alert_type
        alert.confidence = conf
        alert.location = PointStamped()
        alert.location.header = alert.header
        alert.location.point = Point(x=x, y=y, z=0)
        alert.description = "检测到 {} (置信度 {:.2f})".format(cls_name, conf)
        try:
            alert.snapshot = self.bridge.cv2_to_imgmsg(image, 'bgr8')
        except CvBridgeError:
            pass
        self.alert_pub.publish(alert)
        rospy.logwarn("告警! 类型=%d, 类别=%s, 置信度=%.2f, 位置=(%.2f, %.2f)",
                      alert_type, cls_name, conf, x, y)


if __name__ == '__main__':
    try:
        detector = YOLODetector()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
