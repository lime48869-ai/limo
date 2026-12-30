#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检测 + 视频服务端（多模型版）
============================
一个节点按 launch 的 ~model_set 串行加载/运行多个 nano 模型，适配 Jetson Nano 4GB：

  model_set=mapping : 仅家居检测  models/coco/yolov8n.pt      （建图阶段，供语义建图）
  model_set=patrol  : 火灾 + 摔倒 models/fire/best.pt + models/fall/yolov8n-pose.pt（巡检阶段）
  model_set=all     : 三者都加载（算力紧张时不推荐）
  model_set=none    : 不加载模型，仅摄像头/视频

  - 家居：COCO80 官方权重，输出英文类名（refrigerator/couch/bed ...），danger=false
  - 火灾：自训练火焰/烟雾权重，类名含 fire/flame/smoke 关键字即归一化为 fire/smoke 并报警
  - 摔倒：YOLOv8-pose 关键点 + “人体躺倒”几何规则，连续多帧确认后输出 person_fallen

端口（协议保持不变，兼容 APP detection_service）：
  8888 检测数据：[4字节大端 JSON长度][JSON][4字节大端 图片长度][JPEG]
  8890 纯视频：  [4字节大端 图片长度][JPEG]
话题：
  /yolo_detections (std_msgs/String JSON，供 semantic_mapper)
  /alert_events    (limo_home_guard/AlertEvent，摔倒/火灾告警)

某个权重缺失时自动跳过并告警，不影响其它模型与节点启动。
"""

import os
import json
import time
import socket
import struct
import threading
import ctypes
import glob
import math
import copy
import uuid
from datetime import datetime

# ============================================================
# 自包含 OpenCV 3.4 库加载（lib/opencv34 放 .so 即可，免改系统环境）
# ============================================================
_PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_OPENCV_LIB_DIR = os.path.join(_PKG_DIR, 'lib', 'opencv34')
if os.path.isdir(_OPENCV_LIB_DIR):
    for _lib in sorted(glob.glob(os.path.join(_OPENCV_LIB_DIR, 'libopencv_*.so.3.4*'))):
        try:
            ctypes.CDLL(_lib, mode=ctypes.RTLD_GLOBAL)
        except Exception:
            pass

import cv2
import rospy

from limo_home_guard.msg import AlertEvent
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from sensor_msgs.msg import Image as RosImage, CameraInfo


# 危险类别集合（与 APP dangerLabels 一致）
DANGER_LABELS = {
    "person_fallen", "fall", "fallen",
    "fire", "flame",
    "smoke",
    "water_pool", "water",
    "intruder", "stranger",
}

# 告警类型映射（与 AlertEvent.msg 约定一致：0摔倒 1火灾 2烟雾 3漏水 4入侵）
ALERT_TYPE_MAP = {
    "person_fallen": 0, "fall": 0, "fallen": 0,
    "fire": 1, "flame": 1,
    "smoke": 2,
    "water_pool": 3, "water": 3,
    "intruder": 4, "stranger": 4,
}

# 火灾模型类名关键字 -> 归一化标签
FIRE_KEYWORDS = {
    "fire": "fire", "flame": "fire", "huozai": "fire", "明火": "fire", "火": "fire",
    "smoke": "smoke", "yanwu": "smoke", "烟雾": "smoke", "烟": "smoke",
}

# COCO-17 关键点骨架（用于画姿态）
SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 6), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


def _norm_fire_label(raw):
    low = str(raw).lower().strip()
    for kw, norm in FIRE_KEYWORDS.items():
        if kw in low:
            return norm
    return low


class FallDetector(object):
    """YOLOv8-pose 关键点 + 几何规则判定摔倒，带连续帧确认防抖。"""

    def __init__(self, trunk_angle=30.0, box_ratio=1.15,
                 confirm_frames=3, kp_conf=0.30, recover_frames=6):
        self.trunk_angle = float(trunk_angle)
        self.box_ratio = float(box_ratio)
        self.confirm_frames = int(confirm_frames)
        self.recover_frames = int(recover_frames)
        self.kp_conf = float(kp_conf)
        self.hits = 0
        self.good = 0
        self.fall_active = False
        self.last_frame_id = None
        # 没有轨迹关联，连续确认仅是场景级，不保证同一人的实例身份。
        self.instance_guaranteed = False

    def reset(self):
        self.hits = 0
        self.good = 0
        self.fall_active = False
        self.last_frame_id = None
        # 没有轨迹关联，连续确认仅是场景级，不保证同一人的实例身份。
        self.instance_guaranteed = False

    @staticmethod
    def _xy(kp, idx):
        return float(kp[idx][0]), float(kp[idx][1])

    def evaluate(self, boxes_xyxy, keypoints, kp_conf, frame_id=None):
        """返回与人数等长的列表，每个元素 True=躺倒/False=正常/None=关键点不足。"""
        results = []
        any_down = False
        for i in range(len(boxes_xyxy)):
            down = None
            try:
                kp = keypoints[i]
                conf = kp_conf[i]
                # 肩 5/6，髋 11/12
                if (float(conf[5]) > self.kp_conf and float(conf[6]) > self.kp_conf and
                        float(conf[11]) > self.kp_conf and float(conf[12]) > self.kp_conf):
                    sx = (self._xy(kp, 5)[0] + self._xy(kp, 6)[0]) / 2.0
                    sy = (self._xy(kp, 5)[1] + self._xy(kp, 6)[1]) / 2.0
                    hx = (self._xy(kp, 11)[0] + self._xy(kp, 12)[0]) / 2.0
                    hy = (self._xy(kp, 11)[1] + self._xy(kp, 12)[1]) / 2.0
                    dx, dy = hx - sx, hy - sy
                    trunk_len = math.hypot(dx, dy)
                    # 躯干与水平方向夹角（度）：站立≈90°，躺倒≈0°
                    ang = math.degrees(math.atan2(abs(dy), abs(dx))) if trunk_len > 1e-3 else 90.0
                    x1, y1, x2, y2 = [float(v) for v in boxes_xyxy[i]]
                    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
                    ratio = w / h
                    down = bool(ang < self.trunk_angle and ratio > self.box_ratio)
            except Exception:
                down = None
            results.append(down)
            if down:
                any_down = True

        # 重复/乱序采集帧不计票；正常、无人及 unknown 立即打断 pending。
        if frame_id is not None:
            if self.last_frame_id is not None and frame_id <= self.last_frame_id:
                return results
            self.last_frame_id = frame_id
        # 无实例轨迹时采用保守场景确认：混入正常/unknown 就打断 pending。
        if any_down and all(down is True for down in results):
            self.hits += 1
            self.good = 0
            if self.hits >= self.confirm_frames:
                self.fall_active = True
        else:
            self.hits = 0
            self.good += 1
            if self.good >= self.recover_frames:
                self.fall_active = False
        return results


class TemporalHazardFilter(object):
    """Consecutive-frame temporal confirmation filter for fire/smoke alerts.

    Prevents single-frame glare/false-positive alarm sirens while preserving
    sub-second alert latency on genuine persistent hazards.
    """

    def __init__(self, confirm_frames=2, recover_frames=4):
        self.confirm_frames = max(1, int(confirm_frames))
        self.recover_frames = max(1, int(recover_frames))
        self.hits = {}
        self.misses = {}
        self.active = {}
        self.last_frame_id = None

    def reset(self):
        self.hits.clear()
        self.misses.clear()
        self.active.clear()
        self.last_frame_id = None

    def update(self, seen_labels, frame_id=None):
        """Update filter for one fresh frame; return set of confirmed active labels."""
        if frame_id is not None:
            if self.last_frame_id is not None and frame_id <= self.last_frame_id:
                return set(k for k, v in self.active.items() if v)
            self.last_frame_id = frame_id
        present = set(str(lbl).lower().strip() for lbl in (seen_labels or ()))
        tracked = set(self.hits.keys()) | set(self.active.keys()) | present
        for lbl in tracked:
            if lbl in present:
                self.hits[lbl] = self.hits.get(lbl, 0) + 1
                self.misses[lbl] = 0
                if self.hits[lbl] >= self.confirm_frames:
                    self.active[lbl] = True
            else:
                self.hits[lbl] = 0
                self.misses[lbl] = self.misses.get(lbl, 0) + 1
                if self.misses[lbl] >= self.recover_frames:
                    self.active[lbl] = False
        return set(k for k, v in self.active.items() if v)


class DetectionServer(object):
    def __init__(self):
        rospy.init_node('detection_server', anonymous=False)

        # ---- 通用参数 ----
        self.model_set = str(rospy.get_param('~model_set', 'patrol')).lower()
        self.camera_index = int(rospy.get_param('~camera_index', 0))
        self.detect_port = int(rospy.get_param('~detect_port', 8888))
        self.video_port = int(rospy.get_param('~video_port', 8890))
        self.detect_interval = int(rospy.get_param('~detect_interval', 10))
        self.jpeg_quality = int(rospy.get_param('~jpeg_quality', 50))
        self.video_fps = float(rospy.get_param('~video_fps', 10.0))
        # v10.2 #40: 推理输入 640->416，Nano 4GB 上与 SLAM/导航同跑更流畅；冰箱/沙发等大件中近景仍稳定识别
        self.imgsz = int(rospy.get_param('~imgsz', 416))
        # v10.2 #40: 每帧最多检测框 50->20，家居场景同屏大件远少于此，省后处理
        self.max_det = int(rospy.get_param('~max_det', 20))
        self.save_dir = rospy.get_param('~save_dir', '/home/agilex/inspection_results')
        self.enable_alert_pub = rospy.get_param('~enable_alert_pub', True)
        self.alert_cooldown = float(rospy.get_param('~alert_cooldown', 10.0))

        # ---- 模型路径（默认包内 models/）----
        default_coco = os.path.join(_PKG_DIR, 'models', 'coco', 'yolov8n.pt')
        default_fire = os.path.join(_PKG_DIR, 'models', 'fire', 'best.pt')
        default_fall = os.path.join(_PKG_DIR, 'models', 'fall', 'yolov8n-pose.pt')
        self.model_coco = rospy.get_param('~model_coco', default_coco)
        self.model_fire = rospy.get_param('~model_fire', default_fire)
        self.model_fall = rospy.get_param('~model_fall', default_fall)
        # 兼容旧参数 ~model_path（若指向火灾模型）
        legacy = rospy.get_param('~model_path', '')
        if legacy and not rospy.has_param('~model_fire'):
            self.model_fire = legacy

        # ---- 各模型置信度 ----
        self.conf_coco = float(rospy.get_param('~conf_coco', rospy.get_param('~conf_threshold', 0.50)))
        self.conf_fire = float(rospy.get_param('~conf_fire', 0.55))
        self.conf_fall = float(rospy.get_param('~conf_fall', 0.35))
        # v10.8.30: minimum bbox area ratio for fire/smoke to suppress tiny distant glare specks
        self.fire_min_box_ratio = float(rospy.get_param('~fire_min_box_ratio', 0.003))

        # ---- 摔倒与火灾时序确认参数 ----
        self.fall = FallDetector(
            trunk_angle=float(rospy.get_param('~fall_trunk_angle', 30.0)),
            box_ratio=float(rospy.get_param('~fall_box_ratio', 1.15)),
            confirm_frames=int(rospy.get_param('~fall_confirm_frames', 3)),
            kp_conf=float(rospy.get_param('~fall_kp_conf', 0.30)),
        )
        self.hazard_filter = TemporalHazardFilter(
            confirm_frames=int(rospy.get_param('~fire_confirm_frames', 2)),
            recover_frames=int(rospy.get_param('~fire_recover_frames', 4)),
        )
        self._danger_push_event = threading.Event()
        self.save_normal_interval_sec = float(rospy.get_param('~save_normal_interval_sec', 15.0))
        self._last_normal_save = 0.0

        self._last_alert_time = {}
        os.makedirs(self.save_dir, exist_ok=True)
        rospy.loginfo("检测结果保存目录: %s", self.save_dir)

        # ---- 模型（支持运行时经 /detection/model_set 热切换，摄像头/视频不中断）----
        # 所有发布状态共享可重入锁：采集、模型代次、缓存一起验收/提交。
        self.model_lock = threading.RLock()
        self.frame_lock = self.model_lock
        self.detection_lock = self.model_lock
        self._build_lock = threading.Lock()
        self._runtime_lock = self.model_lock
        self.model_generation = 0
        self.publisher_session = uuid.uuid4().hex
        self.evidence_archive = None
        try:
            from recognition_evidence import EvidenceArchive
            evidence_root = rospy.get_param('~evidence_dir', os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'logs', 'recognition_evidence'))
            self.evidence_archive = EvidenceArchive(evidence_root,
                warn=lambda msg: rospy.logwarn_throttle(10, '[证据10822] %s', msg))
            rospy.loginfo('[证据10822] 识别证据目录: %s', evidence_root)
        except Exception as exc:
            rospy.logwarn('[证据10822] 存档不可用: %s', str(exc))

        self.max_capture_age_sec = float(rospy.get_param('~max_capture_age_sec', 1.5))
        if not math.isfinite(self.max_capture_age_sec) or self.max_capture_age_sec <= 0.0:
            raise ValueError('max_capture_age_sec 必须是有限正数')
        self.current_frame = None
        self.frame_id = 0
        self.capture_stamp = 0.0
        self.capture_received_mono = None
        self._capture_epoch = 0
        self.latest_detections = []
        self.latest_annotated = None
        self.latest_metadata = None
        self.last_detect_time = 0
        self._pending_danger_snapshot = None
        self._yolo_cls = None
        self.models = []  # [(kind, engine, conf)]
        # 模型集热切换：常驻桥在建图(mapping)/巡检(patrol)切换时发布；latch 保证后启动也能收到
        rospy.Subscriber('/detection/model_set', String, self._model_set_cb, queue_size=4)
        self._build_models(self.model_set)

        # ---- v10.6 运行时检测参数热调（仅新增；不影响模型切换/视频/端口逻辑）----
        # 订阅 /detection/runtime(std_msgs/String)，JSON 可含：
        #   detect_interval(int,钳1..60)、conf_coco(float,钳0.05..0.95)、imgsz(int)
        self._last_runtime_log = 0.0
        self.runtime_topic = rospy.get_param('~runtime_topic', '/detection/runtime')
        rospy.Subscriber(self.runtime_topic, String, self._runtime_cb, queue_size=2)

        # ---- 摄像头（video0/video1 漂移，自动探测；可选 ~image_topic 订阅 ROS 图像供仿真/回放）----
        self.image_topic = str(rospy.get_param('~image_topic', '')).strip()
        self.cap = None
        if self.image_topic:
            rospy.Subscriber(self.image_topic, RosImage, self._ros_image_cb,
                             queue_size=2, buff_size=2 ** 22)
            rospy.loginfo("图像输入模式: ROS 话题 %s（跳过 V4L2 探测）", self.image_topic)
        else:
            candidate_ids = [self.camera_index] + [i for i in (0, 1, 2) if i != self.camera_index]
            for cid in candidate_ids:
                cap = cv2.VideoCapture(cid, cv2.CAP_V4L2)
                if cap.isOpened():
                    ok_test, _ = cap.read()
                    if ok_test:
                        self.cap = cap
                        self.camera_index = cid
                        rospy.loginfo("摄像头自动探测成功: /dev/video%d", cid)
                        break
                cap.release()
            if self.cap is None:
                rospy.logerr("摄像头打开失败，已尝试 /dev/video%s", candidate_ids)
                rospy.logerr("请检查: ls /dev/video* 以及 fuser /dev/video0")
                raise RuntimeError("摄像头打开失败")
            rospy.loginfo("摄像头分辨率: %.0f x %.0f",
                          self.cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                          self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.running = True

        if self.enable_alert_pub:
            self.alert_pub = rospy.Publisher('/alert_events', AlertEvent, queue_size=10)
        self.detection_pub = rospy.Publisher('/yolo_detections', String, queue_size=10)

        # v10.4：摄像头帧额外以 ROS 话题发布（手工打包 numpy，不用 cv_bridge，
        # 规避 Melodic cv_bridge 仅 py2），供 RTAB-Map 单目视觉回环。
        self.camera_hfov = float(rospy.get_param('~camera_hfov', 70.0))
        self.image_raw_pub = rospy.Publisher('/camera/image_raw', RosImage, queue_size=2)
        self.camera_info_pub = rospy.Publisher('/camera/camera_info', CameraInfo,
                                               queue_size=2, latch=True)
        self.image_pub_fps = float(rospy.get_param('~image_pub_fps', 10.0))
        self._last_image_pub = 0.0
        self._camera_info_msg = None
        rospy.loginfo("=" * 50)

    def _load(self, yolo_cls, path, tag):
        if not path or not os.path.exists(path):
            rospy.logwarn("[%s] 模型文件不存在，已跳过: %s", tag, path)
            return None
        try:
            eng = yolo_cls(path)
            rospy.loginfo("[%s] 模型加载完成: %s 类别=%s", tag, os.path.basename(path), eng.names)
            return eng
        except Exception as e:
            rospy.logerr("[%s] 模型加载失败，已跳过: %s | %s", tag, path, str(e))
            return None

    # ---------------- 模型集热切换（视频/摄像头线程不受影响）----------------
    @staticmethod
    def _want_for(model_set):
        """model_set -> 各模型开关。
        v10.6 新增 nav（别名 objectnav）：coco 目标类 + fire + fall 三者全部加载，
        供视觉优先 ObjectNav（导航全程在线看 COCO 目标，同时保留火灾/摔倒巡检告警）。
        旧 mapping(仅coco)/patrol(仅fire+fall)/all(三者)/none(空) 语义保持不变。"""
        want = {'coco': False, 'fire': False, 'fall': False}
        ms = str(model_set).lower().strip()
        if ms == 'mapping':
            want['coco'] = True
        elif ms == 'patrol':
            want['fire'] = True
            want['fall'] = True
        elif ms in ('nav', 'objectnav'):
            # v10.6 视觉优先导航：目标类检测全程在线，火灾/摔倒巡检也保留
            want.update(coco=True, fire=True, fall=True)
        elif ms == 'all':
            want.update(coco=True, fire=True, fall=True)
        elif ms == 'none':
            pass
        else:
            rospy.logwarn("未知 model_set=%s，按 patrol 处理", ms)
            want.update(fire=True, fall=True)
        return want, ms

    def _get_yolo(self):
        if self._yolo_cls is not None:
            return self._yolo_cls
        try:
            from ultralytics import YOLO as _YOLO
            self._yolo_cls = _YOLO
        except Exception as e:
            rospy.logerr("无法导入 ultralytics，将尝试家居检测备用模型: %s", str(e))
            self._yolo_cls = None
        return self._yolo_cls if self._yolo_cls else None

    def _build_models(self, model_set):
        """串行加载，旧模型可继续推理，提交时递增代次并重置确认。"""
        with self._build_lock:
            self._build_models_serial(model_set)

    def _build_models_serial(self, model_set):
        want, ms = self._want_for(model_set)
        yolo_cls = self._get_yolo()
        new_models = []
        if yolo_cls is not None:
            if want['coco']:
                eng = self._load(yolo_cls, self.model_coco, '家居COCO')
                if eng is not None:
                    new_models.append(('coco', eng, self.conf_coco))
            if want['fire']:
                eng = self._load(yolo_cls, self.model_fire, '火灾')
                if eng is not None:
                    new_models.append(('fire', eng, self.conf_fire))
            if want['fall']:
                eng = self._load(yolo_cls, self.model_fall, '摔倒姿态')
                if eng is not None:
                    new_models.append(('fall', eng, self.conf_fall))
        if want['coco'] and not any(kind == 'coco' for kind, _, _ in new_models):
            try:
                from coco_dnn import CocoDNN
                fallback = CocoDNN(os.path.dirname(self.model_coco))
                new_models.append(('coco', fallback, self.conf_coco))
                rospy.logwarn('[检测] 家居检测已切换 OpenCV YOLOv3-tiny')
            except Exception as exc:
                rospy.logerr('[检测] 家居检测不可用，当前无法录入家具坐标: %s', exc)
        with self.model_lock:
            self.models = [(kind, engine, self.conf_coco if kind == 'coco' else conf)
                           for kind, engine, conf in new_models]
            self.model_set = ms
            self.model_generation += 1
            self.fall.reset()
            if getattr(self, 'hazard_filter', None) is not None:
                self.hazard_filter.reset()
            self._clear_detection_cache()
        rospy.loginfo("[检测] 模型集切换为 %s，加载 %d 个模型: %s",
                      ms, len(new_models),
                      [m[0] for m in new_models] if new_models else "无（仅视频）")

    def _model_set_cb(self, msg):
        target = str(msg.data).lower().strip()
        with self.model_lock:
            if target == self.model_set and (self.models or target == 'none'):
                return
        rospy.loginfo("[检测] 收到模型集切换指令: %s", target)
        # 模型加载耗时数秒，放独立线程，避免阻塞 ROS 回调与视频
        threading.Thread(target=self._build_models, args=(target,), daemon=True).start()

    # ---------------- v10.6 运行时参数热调 ----------------
    def _runtime_cb(self, msg):
        """热更新 detect_interval / conf_coco / imgsz；钳位 + 线程安全 + 节流日志。"""
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        if not isinstance(data, dict):
            return
        changed = []
        if 'detect_interval' in data:
            try:
                v = max(1, min(60, int(data['detect_interval'])))
                with self._runtime_lock:
                    self.detect_interval = v
                changed.append('detect_interval=%d' % v)
            except (TypeError, ValueError):
                pass
        if 'conf_coco' in data:
            try:
                v = max(0.05, min(0.95, float(data['conf_coco'])))
                with self._runtime_lock:
                    self.conf_coco = v
                # 同步更新已加载 coco 模型的推理置信度（predict 用 models 元组里的 conf）
                with self.model_lock:
                    self.models = [(k, e, v if k == 'coco' else c)
                                   for (k, e, c) in self.models]
                changed.append('conf_coco=%.2f' % v)
            except (TypeError, ValueError):
                pass
        if 'imgsz' in data:
            try:
                v = int(data['imgsz'])
                if v > 0:
                    with self._runtime_lock:
                        self.imgsz = v
                    changed.append('imgsz=%d' % v)
            except (TypeError, ValueError):
                pass
        if 'max_capture_age_sec' in data:
            try:
                v = float(data['max_capture_age_sec'])
                if math.isfinite(v) and v > 0.0:
                    with self._runtime_lock:
                        self.max_capture_age_sec = v
                    changed.append('max_capture_age_sec=%.2f' % v)
            except (TypeError, ValueError):
                pass
        # 节流日志（1s 内只打一次）
        if changed and time.time() - self._last_runtime_log > 1.0:
            self._last_runtime_log = time.time()
            rospy.logwarn("[检测] 运行时热调: %s", ', '.join(changed))

    def _ros_image_cb(self, msg):
        if not self.running:
            return
        try:
            import numpy as np
            h, w = int(msg.height), int(msg.width)
            if h <= 0 or w <= 0 or not msg.data:
                return
            enc = str(getattr(msg, 'encoding', 'bgr8')).lower().strip()
            buf = np.frombuffer(msg.data, dtype=np.uint8)
            channels = 1 if enc == 'mono8' else 4 if enc in ('rgba8', 'bgra8') else 3
            step = int(getattr(msg, 'step', 0)) or (w * channels)
            if buf.size < h * step:
                return
            rows = buf[:h * step].reshape(h, step)
            if enc == 'bgr8':
                frame = rows[:, :w * 3].reshape(h, w, 3).copy()
            elif enc == 'rgb8':
                frame = rows[:, :w * 3].reshape(h, w, 3)[:, :, ::-1].copy()
            elif enc == 'bgra8':
                frame = rows[:, :w * 4].reshape(h, w, 4)[:, :, :3].copy()
            elif enc == 'rgba8':
                frame = rows[:, :w * 4].reshape(h, w, 4)[:, :, [2, 1, 0]].copy()
            elif enc == 'mono8':
                gray = rows[:, :w]
                frame = np.stack([gray, gray, gray], axis=-1).copy()
            else:
                rospy.logwarn_throttle(10, "不支持的 ROS 图像编码: %s", enc)
                return
            received = time.monotonic()
            ros_now = rospy.Time.now().to_sec()
            hdr = (msg.header.stamp.to_sec()
                   if getattr(msg, 'header', None) is not None
                   and getattr(msg.header, 'stamp', None) is not None else 0.0)
            stamp = hdr if (math.isfinite(hdr) and 0.0 < hdr <= ros_now) else ros_now
            self._record_capture(frame, stamp, received)
        except Exception as exc:
            rospy.logwarn_throttle(10, "ROS 图像回调异常: %s", str(exc))

    # ---------------- 摄像头线程 ----------------
    def camera_loop(self):
        rospy.loginfo("摄像头采集线程启动")
        while self.running and not rospy.is_shutdown():
            try:
                ret, frame = self.cap.read()
            except Exception:
                ret, frame = False, None
            if not ret or frame is None:
                self._invalidate_capture()
                rospy.logwarn_throttle(5, "摄像头读取失败，重试...")
                time.sleep(0.1)
                continue
            received = time.monotonic()
            stamp = rospy.Time.now()
            self._record_capture(frame, stamp.to_sec(), received)
            self._maybe_publish_image(frame, stamp)
            time.sleep(0.01)

    def _clear_detection_cache(self):
        with self.detection_lock:
            self.latest_detections = []
            self.latest_annotated = None
            self.latest_metadata = None
            self.last_detect_time = 0

    def _invalidate_capture(self):
        with self.frame_lock:
            self.current_frame = None
            self.capture_received_mono = None
            self._capture_epoch += 1
            self._clear_detection_cache()
            self.fall.reset()
            if getattr(self, 'hazard_filter', None) is not None:
                self.hazard_filter.reset()

    def _record_capture(self, frame, stamp, received):
        with self.frame_lock:
            # 阻塞 read 返回后若与前次采集间隔过长，不能延续旧 pending。
            if (self.capture_received_mono is not None and
                    received - self.capture_received_mono > self.max_capture_age_sec):
                self._invalidate_capture()
            self.frame_id += 1
            self.current_frame = frame.copy()
            self.capture_stamp = float(stamp)
            self.capture_received_mono = received

    def _capture_age(self, metadata):
        mono_age = time.monotonic() - metadata['received_mono']
        ros_age = rospy.Time.now().to_sec() - metadata['capture_stamp']
        if (not math.isfinite(ros_age) or ros_age < 0.0 or mono_age < 0.0 or
                metadata['capture_stamp'] <= 0.0):
            return float('inf')
        return max(mono_age, ros_age)

    def _frame_snapshot(self):
        with self.frame_lock:
            if self.current_frame is None:
                return None
            meta = {'frame_id': self.frame_id, 'capture_stamp': self.capture_stamp,
                    'received_mono': self.capture_received_mono,
                    'capture_epoch': self._capture_epoch,
                    'model_generation': self.model_generation,
                    'publisher_session': self.publisher_session}
            if self._capture_age(meta) > self.max_capture_age_sec:
                self._invalidate_capture()
                return None
            return self.current_frame.copy(), meta

    def get_frame(self):
        snapshot = self._frame_snapshot()
        return snapshot[0] if snapshot is not None else None

    def _result_snapshot(self):
        with self.detection_lock:
            snapshot = self._frame_snapshot()
            if snapshot is None:
                return None
            meta = self.latest_metadata
            if (meta is not None and self.latest_annotated is not None and
                    meta['model_generation'] == self.model_generation and
                    meta['capture_epoch'] == self._capture_epoch and
                    self._capture_age(meta) <= self.max_capture_age_sec):
                return self.latest_annotated.copy(), copy.deepcopy(self.latest_detections), dict(meta)
            self._clear_detection_cache()
            self.fall.reset()
            if getattr(self, 'hazard_filter', None) is not None:
                self.hazard_filter.reset()
            frame, meta = snapshot
            return frame, [], meta

    def _json_result(self, frame, detections, meta):
        run_st = getattr(self, '_last_run_status', None)
        matched_run = (isinstance(run_st, dict)
                       and run_st.get('frame_id') == meta.get('frame_id'))
        coco_loaded = meta.get('coco_loaded')
        if coco_loaded is None and matched_run:
            coco_loaded = bool(run_st.get('coco_ran', False))
        if matched_run:
            coco_inference_ok = bool(run_st.get('coco_ok', False))
            degraded = bool(meta.get('degraded', False)) or bool(run_st.get('inference_error', False))
        else:
            coco_inference_ok = (bool(meta['coco_inference_ok']) if 'coco_inference_ok' in meta
                                 else (bool(coco_loaded) if coco_loaded is not None else None))
            degraded = bool(meta.get('degraded', False))
        return {'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'danger_count': sum(1 for d in detections if d['danger']),
                'detections': detections, 'frame_width': int(frame.shape[1]),
                'frame_height': int(frame.shape[0]), 'frame_id': int(meta['frame_id']),
                'capture_stamp': meta['capture_stamp'],
                'capture_age_sec': self._capture_age(meta),
                'coco_loaded': coco_loaded,
                'coco_inference_ok': coco_inference_ok,
                'degraded': degraded,
                'frame_invalid': bool(meta.get('frame_invalid', False)),
                'model_generation': int(meta['model_generation']),
                'publisher_session': meta['publisher_session']}

    def _build_camera_info(self, w, h):
        """针孔 CameraInfo：fx 由 HFOV 估算，像素近似方形 fx=fy，主点在图像中心。"""
        fx = (w / 2.0) / math.tan(math.radians(self.camera_hfov) / 2.0)
        cx, cy = w / 2.0, h / 2.0
        info = CameraInfo()
        info.height = h
        info.width = w
        info.distortion_model = 'plumb_bob'
        info.D = [0.0, 0.0, 0.0, 0.0, 0.0]
        info.K = [fx, 0.0, cx, 0.0, fx, cy, 0.0, 0.0, 1.0]
        info.R = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.P = [fx, 0.0, cx, 0.0, 0.0, fx, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        return info

    def _maybe_publish_image(self, frame, stamp):
        """按 image_pub_fps 节流发布 bgr8 图像与 latch 的 camera_info。"""
        now = time.monotonic()
        min_interval = 1.0 / max(1.0, self.image_pub_fps)
        if now - self._last_image_pub < min_interval:
            return
        self._last_image_pub = now
        h, w = int(frame.shape[0]), int(frame.shape[1])
        if self._camera_info_msg is None or self._camera_info_msg.width != w \
                or self._camera_info_msg.height != h:
            self._camera_info_msg = self._build_camera_info(w, h)
        info = self._camera_info_msg
        info.header.stamp = stamp
        info.header.frame_id = 'camera_link'
        img = RosImage()
        img.header.stamp = stamp
        img.header.frame_id = 'camera_link'
        img.height = h
        img.width = w
        img.encoding = 'bgr8'
        img.is_bigendian = 0
        img.step = 3 * w
        img.data = frame.tobytes()
        self.image_raw_pub.publish(img)
        self.camera_info_pub.publish(info)

    # ---------------- 检测线程 ----------------
    def detection_loop(self):
        rospy.loginfo("检测线程启动，持续发布 /yolo_detections")
        last_frame_id = 0
        last_inferred_id = 0
        while self.running and not rospy.is_shutdown():
            with self.model_lock:
                snapshot = self._frame_snapshot()
                if snapshot is not None:
                    frame, meta = snapshot
                    interval = self.detect_interval
                    models = list(self.models)
                    meta['coco_loaded'] = any(kind == 'coco' for kind, _, _ in models)
                    imgsz = self.imgsz
                    fall = copy.copy(self.fall)
                    if (self.latest_metadata is not None and
                            meta['received_mono'] - self.latest_metadata['received_mono'] >
                            self.max_capture_age_sec):
                        fall.reset()
            if snapshot is None:
                time.sleep(0.05)
                continue
            if meta['frame_id'] <= last_frame_id:
                time.sleep(0.03)
                continue
            last_frame_id = meta['frame_id']
            if meta['frame_id'] - last_inferred_id < interval:
                time.sleep(0.03)
                continue
            last_inferred_id = meta['frame_id']
            annotated, detections = self.run_detection(
                frame, models_snapshot=models, imgsz=imgsz,
                fall_detector=fall, frame_id=meta['frame_id'])
            self._commit_detection(annotated, detections, meta, fall)
            time.sleep(0.02)

    def _commit_detection(self, annotated, detections, meta, fall):
        with self.model_lock:
            if (self.current_frame is None or
                    meta['capture_epoch'] != self._capture_epoch or
                    meta['model_generation'] != self.model_generation or
                    self._capture_age(meta) > self.max_capture_age_sec):
                rospy.logwarn_throttle(10, '[检测10810] 丢弃推理结果 age=%.3f max=%.3f generation=%s',
                                       self._capture_age(meta), self.max_capture_age_sec, meta['model_generation'])
                # 拒绝旧结果，也不能让旧推理累加到新 pending 状态。
                if meta['model_generation'] == self.model_generation:
                    self.fall.reset()
                    if getattr(self, 'hazard_filter', None) is not None:
                        self.hazard_filter.reset()
                return False
            data = self._json_result(annotated, detections, meta)
            if data['capture_age_sec'] > self.max_capture_age_sec:
                self.fall.reset()
                if getattr(self, 'hazard_filter', None) is not None:
                    self.hazard_filter.reset()
                return False
            archive = getattr(self, 'evidence_archive', None)
            if archive is not None:
                try:
                    ref = archive.submit(annotated, data)
                    if ref is not None:
                        detections = copy.deepcopy(detections)
                        for index, det in enumerate(detections):
                            det['evidence'] = dict(ref, detection_index=index)
                        data['detections'] = detections
                except Exception as exc:
                    rospy.logwarn_throttle(10, '[证据10822] 提交失败: %s', str(exc))
            self.fall = fall
            self.latest_detections = detections
            self.latest_annotated = annotated
            self.latest_metadata = dict(meta)
            self.last_detect_time = time.time()
            if any(d.get('danger') for d in detections):
                self._pending_danger_snapshot = (
                    annotated.copy(), copy.deepcopy(detections), dict(meta))
            try:
                self.detection_pub.publish(String(data=json.dumps(data, ensure_ascii=False)))
                rospy.loginfo_throttle(10, '[检测10810] 发布 frame=%s age=%.3f labels=%s',
                    meta['frame_id'], data['capture_age_sec'], [d.get('label') for d in detections])
                if any(d.get('danger') for d in detections):
                    ev = getattr(self, '_danger_push_event', None)
                    if ev is not None:
                        ev.set()
                self.publish_alerts(detections)
            except Exception as e:
                rospy.logwarn_throttle(5, "发布检测结果失败: %s", str(e))
            return True

    @staticmethod
    def is_danger(label):
        return label.lower().strip() in DANGER_LABELS

    # ---------------- 多模型推理 ----------------
    def run_detection(self, frame, models_snapshot=None, imgsz=None,
                      fall_detector=None, frame_id=None):
        annotated = frame.copy()
        detections = []
        det_id = 0
        with self.model_lock:
            if models_snapshot is None:
                models_snapshot = list(self.models)
            if imgsz is None:
                imgsz = self.imgsz
        fall_detector = self.fall if fall_detector is None else fall_detector
        if not models_snapshot:
            self._last_run_status = {
                'frame_id': frame_id,
                'coco_ran': False,
                'coco_ok': False,
                'inference_error': False,
            }
            return annotated, detections

        coco_ran = False
        coco_ok = False
        inference_error = False
        for kind, model, conf in models_snapshot:
            if kind == 'coco':
                coco_ran = True
            try:
                results = model.predict(frame, imgsz=imgsz, conf=conf,
                                        iou=0.45, max_det=self.max_det, verbose=False)
                result = results[0]
                if kind == 'fall':
                    det_id = self._parse_pose(result, annotated, detections, det_id,
                                              fall_detector=fall_detector, frame_id=frame_id)
                else:
                    det_id = self._parse_boxes(kind, model, result, annotated, detections, det_id,
                                               frame_id=frame_id)
                if kind == 'coco':
                    coco_ok = True
            except Exception as e:
                inference_error = True
                rospy.logwarn_throttle(10, "[%s] 推理异常: %s", kind, str(e))
                if kind == 'fall':
                    fall_detector.evaluate([], [], [], frame_id=frame_id)
                continue

        self._last_run_status = {
            'frame_id': frame_id,
            'coco_ran': coco_ran,
            'coco_ok': coco_ok,
            'inference_error': inference_error,
        }
        return annotated, detections

    def _parse_boxes(self, kind, model, result, annotated, detections, det_id, frame_id=None):
        raw_items = []
        img_area = float(max(1, annotated.shape[0] * annotated.shape[1]))
        min_fire_ratio = float(getattr(self, 'fire_min_box_ratio', 0.003))
        if result.boxes is not None:
            for box in result.boxes:
                cls = int(box.cls[0].item())
                c = float(box.conf[0].item())
                raw_label = model.names.get(cls, str(cls)) if isinstance(model.names, dict) else model.names[cls]
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                if kind == 'fire':
                    label = _norm_fire_label(raw_label)
                    box_ratio = max(0, x2 - x1) * max(0, y2 - y1) / img_area
                    if box_ratio < min_fire_ratio:
                        continue
                else:
                    label = str(raw_label).lower().strip()
                raw_items.append((label, c, x1, y1, x2, y2))

        confirmed_fire = None
        if kind == 'fire' and getattr(self, 'hazard_filter', None) is not None:
            seen_danger = [lbl for lbl, _, _, _, _, _ in raw_items if self.is_danger(lbl)]
            confirmed_fire = self.hazard_filter.update(seen_danger, frame_id=frame_id)

        model_dets = []
        next_det_id = det_id
        for label, c, x1, y1, x2, y2 in raw_items:
            raw_danger = self.is_danger(label)
            if kind == 'fire' and confirmed_fire is not None and raw_danger:
                danger = label in confirmed_fire
            else:
                danger = raw_danger
            next_det_id += 1
            self._draw_box(annotated, x1, y1, x2, y2, "%s %.2f" % (label, c), danger)
            model_dets.append({
                "id": next_det_id, "label": label, "confidence": round(c, 2),
                "danger": danger, "bbox": [x1, y1, x2, y2],
            })
        detections.extend(model_dets)
        return next_det_id

    def _parse_pose(self, result, annotated, detections, det_id,
                    fall_detector=None, frame_id=None):
        fall_detector = self.fall if fall_detector is None else fall_detector
        boxes = result.boxes
        kpts = getattr(result, 'keypoints', None)
        if boxes is None or kpts is None:
            fall_detector.evaluate([], [], [], frame_id=frame_id)
            return det_id
        xyxy = boxes.xyxy.cpu().numpy()
        try:
            kp_xy = kpts.xy.cpu().numpy()
            kp_conf = kpts.conf.cpu().numpy()
        except Exception:
            fall_detector.evaluate([], [], [], frame_id=frame_id)
            return det_id
        downs = fall_detector.evaluate(xyxy, kp_xy, kp_conf, frame_id=frame_id)
        model_dets = []
        next_det_id = det_id
        for i, b in enumerate(xyxy):
            x1, y1, x2, y2 = [int(v) for v in b]
            c = float(boxes.conf[i].item()) if boxes.conf is not None else 0.5
            down = downs[i] if i < len(downs) else None
            # 已确认摔倒才报警；未确认时显示 person
            label = "person_fallen" if (down and fall_detector.fall_active) else "person"
            danger = label == "person_fallen"
            next_det_id += 1
            self._draw_skeleton(annotated, kp_xy[i], kp_conf[i])
            self._draw_box(annotated, x1, y1, x2, y2,
                           "%s %.2f" % (label, c), danger)
            model_dets.append({
                "id": next_det_id, "label": label, "confidence": round(c, 2),
                "danger": danger, "bbox": [x1, y1, x2, y2],
                "fall_instance_guaranteed": False,
                "fall_confirmation_scope": "scene",
            })
        detections.extend(model_dets)
        return next_det_id

    def _draw_box(self, img, x1, y1, x2, y2, text, danger):
        color = (0, 0, 255) if danger else (0, 200, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, text, (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    def _draw_skeleton(self, img, kp, conf):
        for a, b in SKELETON:
            try:
                if float(conf[a]) > self.fall.kp_conf and float(conf[b]) > self.fall.kp_conf:
                    pa = (int(kp[a][0]), int(kp[a][1]))
                    pb = (int(kp[b][0]), int(kp[b][1]))
                    cv2.line(img, pa, pb, (255, 128, 0), 2, cv2.LINE_AA)
            except Exception:
                pass
        for j in range(len(kp)):
            try:
                if float(conf[j]) > self.fall.kp_conf:
                    cv2.circle(img, (int(kp[j][0]), int(kp[j][1])), 3, (0, 255, 255), -1)
            except Exception:
                pass

    # ---------------- 告警 ----------------
    def publish_alerts(self, detections):
        if not self.enable_alert_pub:
            return
        now = time.time()
        for det in detections:
            if not det["danger"]:
                continue
            label = det["label"].lower()
            alert_type = ALERT_TYPE_MAP.get(label, -1)
            if alert_type < 0:
                continue
            last = self._last_alert_time.get(label, 0)
            if now - last < self.alert_cooldown:
                continue
            self._last_alert_time[label] = now
            alert = AlertEvent()
            alert.alert_type = alert_type
            alert.confidence = det["confidence"]
            zh = {0: "老人摔倒", 1: "明火", 2: "烟雾", 3: "漏水", 4: "入侵"}.get(alert_type, label)
            alert.description = "检测到%s(置信度%.2f)" % (zh, det["confidence"])
            alert.location = PoseStamped()
            alert.location.header.stamp = rospy.Time.now()
            self.alert_pub.publish(alert)
            rospy.logwarn("发布告警: %s (%.2f)", zh, det["confidence"])

    def _pop_pending_danger_snapshot(self):
        """Atomically pop the latest confirmed-danger frame so TCP 8888 never
        loses hazard evidence if a subsequent clean frame arrives first."""
        with self.detection_lock:
            snap = getattr(self, '_pending_danger_snapshot', None)
            if snap is None:
                return None
            self._pending_danger_snapshot = None
            return snap

    @staticmethod
    def _configure_stream_socket(sock):
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            sock.settimeout(3.0)
        except Exception:
            pass

    # ---------------- 8888 检测数据服务 ----------------
    def detect_server(self):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(('0.0.0.0', self.detect_port))
        server.listen(5)
        server.settimeout(1.0)
        rospy.loginfo("检测数据服务端启动 %d", self.detect_port)
        while self.running and not rospy.is_shutdown():
            try:
                client, addr = server.accept()
            except socket.timeout:
                continue
            except Exception as e:
                rospy.logerr("检测服务端 accept 失败: %s", str(e))
                break
            self._configure_stream_socket(client)
            rospy.loginfo("检测客户端连接: %s", addr)
            try:
                while self.running and not rospy.is_shutdown():
                    danger_snap = self._pop_pending_danger_snapshot()
                    from_pending = danger_snap is not None
                    snapshot = danger_snap if from_pending else self._result_snapshot()
                    if snapshot is None:
                        time.sleep(0.05)
                        continue
                    annotated, detections, meta = snapshot
                    has_danger = any(d.get('danger') for d in detections)
                    now_s = time.monotonic()
                    if has_danger or (now_s - getattr(self, '_last_normal_save', 0.0)
                                      >= getattr(self, 'save_normal_interval_sec', 15.0)):
                        filename = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3] + ".jpg"
                        cv2.imwrite(os.path.join(self.save_dir, filename), annotated)
                        if not has_danger:
                            self._last_normal_save = now_s
                    ok, jpg = cv2.imencode('.jpg', annotated,
                                           [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
                    if not ok:
                        continue
                    img_bytes = jpg.tobytes()
                    with self.detection_lock:
                        if not from_pending:
                            if (meta['model_generation'] != self.model_generation or
                                    meta['capture_epoch'] != self._capture_epoch or
                                    self._capture_age(meta) > self.max_capture_age_sec):
                                continue
                        data = self._json_result(annotated, detections, meta)
                        if (not from_pending) and data['capture_age_sec'] > self.max_capture_age_sec:
                            continue
                        if not math.isfinite(float(data.get('capture_age_sec', 0.0))):
                            data['capture_age_sec'] = 0.0
                        json_bytes = json.dumps(data, ensure_ascii=False, allow_nan=False).encode('utf-8')
                    client.sendall(struct.pack('!I', len(json_bytes)))
                    client.sendall(json_bytes)
                    client.sendall(struct.pack('!I', len(img_bytes)))
                    client.sendall(img_bytes)
                    ev = getattr(self, '_danger_push_event', None)
                    if ev is not None:
                        if getattr(self, '_pending_danger_snapshot', None) is None:
                            ev.wait(0.5)
                        ev.clear()
                    else:
                        time.sleep(0.5)
            except Exception as e:
                rospy.logwarn("检测连接断开: %s", str(e))
            finally:
                try:
                    client.close()
                except Exception:
                    pass

    # ---------------- 8890 纯视频服务 ----------------
    def video_server(self):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(('0.0.0.0', self.video_port))
        server.listen(5)
        server.settimeout(1.0)
        rospy.loginfo("视频流服务端启动 %d", self.video_port)
        interval = 1.0 / self.video_fps
        while self.running and not rospy.is_shutdown():
            try:
                client, addr = server.accept()
            except socket.timeout:
                continue
            except Exception as e:
                rospy.logerr("视频服务端 accept 失败: %s", str(e))
                break
            self._configure_stream_socket(client)
            rospy.loginfo("视频客户端连接: %s", addr)
            try:
                while self.running and not rospy.is_shutdown():
                    frame = self.get_frame()
                    if frame is None:
                        time.sleep(0.05)
                        continue
                    ok, jpg = cv2.imencode('.jpg', frame,
                                           [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
                    if not ok:
                        continue
                    data = jpg.tobytes()
                    client.sendall(struct.pack('!I', len(data)))
                    client.sendall(data)
                    time.sleep(interval)
            except Exception as e:
                rospy.logwarn("视频连接断开: %s", str(e))
            finally:
                try:
                    client.close()
                except Exception:
                    pass

    def start(self):
        if self.cap is not None:
            threading.Thread(target=self.camera_loop, daemon=True).start()
        threading.Thread(target=self.detection_loop, daemon=True).start()
        threading.Thread(target=self.detect_server, daemon=True).start()
        threading.Thread(target=self.video_server, daemon=True).start()
        rospy.loginfo("检测+视频服务端启动完成 | 检测端口%d 视频端口%d 间隔每%d帧 model_set=%s",
                      self.detect_port, self.video_port, self.detect_interval, self.model_set)
        rospy.spin()
        self.running = False
        if self.cap is not None:
            self.cap.release()


if __name__ == '__main__':
    try:
        DetectionServer().start()
    except rospy.ROSInterruptException:
        pass
    except Exception as e:
        rospy.logfatal("检测服务端启动失败: %s", str(e))
