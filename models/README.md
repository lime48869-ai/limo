# 模型目录（models/）

本目录集中存放居家健康监护机器人用到的全部深度学习权重，**按用途分文件夹**。
检测节点 `detection_server.py` 按 launch 传入的 `model_set` 决定加载哪几个，互不干扰：

| 子目录 | 权重文件名 | 类型 | 用途 | 来源 |
|---|---|---|---|---|
| `coco/` | `yolov8n.pt` | YOLOv8-nano 目标检测（COCO 80 类） | **建图时**识别家具/家电，生成语义地图（冰箱、沙发、床、餐桌、马桶、电视等） | Ultralytics 官方预训练，无需自己训练 |
| `fire/` | `best.pt` | YOLOv8 目标检测（火焰/烟雾，自训练） | **巡检时**识别明火、烟雾 | 你已训练好的火焰烟雾权重，复制到这里 |
| `fall/` | `yolov8n-pose.pt` | YOLOv8-nano **姿态估计**（COCO 17 关键点） | **巡检时**估计老人姿态，用"人体躺倒"几何规则判定摔倒 | Ultralytics 官方预训练，无需自己训练 |

## 为什么用三个小模型而不是一个综合大模型

- 官方 `yolov8n.pt` / `yolov8n-pose.pt` 开箱即用，不用花时间标注训练；
- 火焰/烟雾是专用小类，用你自己训练的 `best.pt`，准确率有保证；
- Jetson Nano 4GB 算力/显存有限，检测节点**串行抽帧**运行多个 nano 模型，
  并按模式只加载需要的（建图只加载 coco，巡检只加载 fire+fall），避免显存溢出。

## 一键下载 / 放置

在小车上运行（会自动下载官方两个模型，并提示你放入火灾模型）：

```bash
cd ~/agilex_ws/src/limo_home_guard
bash scripts/download_models.sh
```

也可手动：

```bash
# 官方目标检测（家具）
wget -O models/coco/yolov8n.pt \
  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt

# 官方姿态（摔倒判定）
wget -O models/fall/yolov8n-pose.pt \
  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-pose.pt

# 火灾模型：把你训练好的权重复制为这个名字
cp /home/agilex/agilex/models/best.pt models/fire/best.pt   # 路径按实际位置改
```

> 若某个权重缺失，检测节点会打印警告并**自动跳过该模型**，不影响其它功能启动。

## 摔倒判定原理（fall/）

`yolov8n-pose.pt` 输出 COCO 17 个关键点（肩、髋、膝等）。检测节点计算：

1. 肩中点与髋中点连线（躯干）相对水平方向的倾角；
2. 人体检测框的宽高比；
3. 关键点平均置信度。

当躯干接近水平、人体框横向（宽 > 高）且连续多帧成立时，判定为 `person_fallen`
并发布 `/alert_events`（告警类型=摔倒）。阈值与连续帧数均为 launch 参数，可调。
后续若要更高准确率，可用摔倒数据集（如 UR Fall Detection）训练专用检测权重，
直接替换 `models/fall/` 下的文件即可，接口不变。
