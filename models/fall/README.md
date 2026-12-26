# 老人摔倒检测模型（巡检阶段，姿态估计）

放到本目录的文件名：**yolov8n-pose.pt**

- 模型：YOLOv8n-pose（nano 姿态估计），Ultralytics 官方 COCO17 关键点预训练权重
- 作用：自动巡检时估计人体肩/髋/膝关键点，由检测节点用"人体躺倒"几何规则判定摔倒，
  无需专门训练即可跑通；输出告警标签 person_fallen。
- 下载：
  - https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-pose.pt
  - 官方说明：https://docs.ultralytics.com/tasks/pose/
  - 一键脚本：`bash scripts/download_models.sh`
- 调参（在 02_patrol_base.launch 的 detection_server 节点）：
  - `fall_trunk_angle`：躯干相对水平判定为躺倒的最大角度（度，默认 30）
  - `fall_box_ratio`：人体框宽/高超过该值视为横向（默认 1.15）
  - `fall_confirm_frames`：连续命中多少帧才报警（默认 3，防抖）
- 升级路线：用摔倒数据集（UR Fall Detection 等）训练专用检测权重后替换本文件，接口不变。
