# 家居物体检测模型（建图阶段）

放到本目录的文件名：**yolov8n.pt**

- 模型：YOLOv8n（nano），Ultralytics 官方 COCO80 预训练权重
- 作用：自动建图阶段识别家具/家电，配合激光深度投影生成语义地图 semantic_map.json
- 下载：
  - https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt
  - 或在能联网的 conda 环境里执行一次 `python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"` 会自动下载，再把文件复制到本目录
- 一键脚本：`bash scripts/download_models.sh`

OpenCV 家居备用检测模型来自 Darknet 官方 YOLOv3-tiny。主模型或 PyTorch 加载失败时使用同包权重。

- https://pjreddie.com/darknet/yolo/
- https://data.pjreddie.com/files/yolov3-tiny.weights
- https://github.com/pjreddie/darknet （cfg/yolov3-tiny.cfg 与 data/coco.names）
