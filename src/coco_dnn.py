#!/usr/bin/env python3
"""CPU furniture detector for Jetson installations with an unavailable PyTorch."""
import os
from types import SimpleNamespace

import cv2
import numpy as np


class CocoDNN:
    def __init__(self, folder):
        with open(os.path.join(folder, 'coco.names')) as names:
            aliases = {'sofa': 'couch', 'diningtable': 'dining table',
                       'tvmonitor': 'tv', 'pottedplant': 'potted plant',
                       'motorbike': 'motorcycle', 'aeroplane': 'airplane'}
            self.names = [aliases.get(name.strip(), name.strip()) for name in names]
        self.net = cv2.dnn.readNetFromDarknet(os.path.join(folder, 'yolov3-tiny.cfg'),
                                             os.path.join(folder, 'yolov3-tiny.weights'))
        layers = self.net.getLayerNames()
        self.outputs = [layers[int(i)-1] for i in np.asarray(self.net.getUnconnectedOutLayers()).ravel()]
        self.predict(np.zeros((32, 32, 3), np.uint8), conf=.5, iou=.45, max_det=1)

    def predict(self, frame, conf, iou, max_det, **kwargs):
        height, width = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1./255., (416, 416), swapRB=True)
        self.net.setInput(blob)
        by_class = {}
        for layer in self.net.forward(self.outputs):
            for row in layer:
                cls = int(np.argmax(row[5:]))
                score = float(row[5+cls])  # Darknet Region output includes objectness.
                if score < conf:
                    continue
                cx, cy, w, h = row[:4] * [width, height, width, height]
                x1, y1 = max(0, int(cx-w/2)), max(0, int(cy-h/2))
                x2, y2 = min(width, int(cx+w/2)), min(height, int(cy+h/2))
                if x2 > x1 and y2 > y1:
                    by_class.setdefault(cls, []).append(([x1, y1, x2-x1, y2-y1], score))
        boxes = []
        for cls, candidates in by_class.items():
            rects, scores = zip(*candidates)
            keep = cv2.dnn.NMSBoxes(list(rects), list(scores), conf, iou)
            for index in np.asarray(keep).ravel():
                x, y, w, h = rects[index]
                boxes.append(SimpleNamespace(cls=np.array([cls]), conf=np.array([scores[index]]),
                                             xyxy=np.array([[x, y, x+w, y+h]])))
        boxes.sort(key=lambda box: float(box.conf[0]), reverse=True)
        return [SimpleNamespace(boxes=boxes[:max_det])]
