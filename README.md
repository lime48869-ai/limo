# 当前交付 v10.8.27

本版构建标识为 `20261127-r4`。新对话先读[小车算法与维护交接](docs/小车算法与维护交接.md)，历史实车问题与本次部署步骤见[修复与部署](docs/v10.8.27_修复与部署.md)。

# 历史交付 v10.8.16

[本轮日志证据、退路及定位修复、Ubuntu部署](docs/v10.8.16_修复与部署.md)。以下为历史记录。

# 历史交付 v10.8.15

[入口策略与恢复通道修复、Ubuntu部署](docs/v10.8.15_修复与部署.md)。以下为历史记录。

# 历史交付 v10.8.14

[修复证据与Ubuntu部署](docs/v10.8.14_修复与部署.md)；[进度](docs/v10.8.14_计划与进度.md)。修复AMCL真实TF订阅、近期退路与恢复联动；实车验收待完成。

以下为历史交付记录。

# 历史交付 v10.8.13

[本轮修复与Ubuntu部署](docs/v10.8.13_修复与部署.md)；[进度](docs/v10.8.13_计划与进度.md)。修复定位匹配/重试及无前沿恢复调度，实车待验收。

以下为历史交付记录。

# 历史交付 v10.8.12

[本轮日志修复与部署](docs/v10.8.12_修复与部署.md)。旧记录保留如下。

# 历史交付 v10.8.11

请先读[自查修复与部署](docs/v10.8.11_修复与部署.md)和[进度](docs/v10.8.11_自查与进度.md)。默认AMCL全局定位及visual_first；离线通过，实车验收未执行。

以下保留历史记录。

# 历史交付 v10.8.10

本版修复建图语义采集、目标坐标排序与探索恢复异常。请先读[修复与部署](docs/v10.8.10_修复与部署.md)和[阶段进度](docs/v10.8.10_计划与进度.md)。

以下为历史版本记录。

> 正式版本v10.8.9；原始日志中的v10.6.9为此前误编号，保留历史交付用于追溯。

# 历史交付 v10.8.9

请先读[修复与部署](docs/v10.8.9_修复与部署.md)。以下为历史记录。

# 历史交付 v10.8.8

请先读[修复与部署](docs/v10.8.8_修复与部署.md)。以下为历史版本记录。

# 历史交付 v10.8.7

请先读[本版修复与部署](docs/v10.8.7_修复与部署.md)。以下保留历史说明。

# 历史交付 v10.8.6

基于v10.8.4修复，按用户要求命名。请先读[修复与部署](docs/v10.8.6_修复与部署.md)。下方为历史说明。

# 历史交付 v10.8.4

[本版部署说明](docs/v10.8.4_部署说明.md)。以下保留历史说明，以本版为准。

# 历史交付 v10.8.3

请先读[本版修复与部署](docs/v10.8.3_部署说明.md)。以下为历史说明。

# 历史交付 v10.8.2（2026-10-28）

本版修复侧向缺测误判整帧无效，入口按30/50厘米分类，并优化室内巡航选点。
请先读 [v10.8.2审查与部署](docs/v10.8.2_部署说明.md)。下方保留项目历史说明；参数以当前源码/YAML为准。

# limo_home_guard v10.8.0

2026-10-28：建图/导航修复，新增已知空地自主巡航。
入口：`./scripts/start_home_guard.sh bridge`。
部署、算法边界、检查结果见 [v10.8.0 审查与部署](docs/v10.8.0_审查与部署.md)。
旧版保留在相邻的 limo_home_guard_v10.7.1 目录。离线验证不等于实车验收。

---
以下为历史说明，版本与默认行为以本页链接的新文档为准。

# LIMO 居家健康监护机器人系统

基于松灵 LIMO 小车的室内自主导航与居家健康监护系统。核心功能：自主探索建图、半静态多层地图更新、语义加权前沿探索、持久巡检与动态重规划、YOLOv8 异常检测、手机 APP 远程接管。

## 系统架构

```
手机 APP (Flutter)
    │ TCP:8888 (控制/状态)  TCP:8889 (视频)
    ▼
Jetson Nano (LIMO 车载)
├── 2D SLAM (gmapping/cartographer)
├── 多层地图管理器 (静态/半静态/动态)
├── 语义加权前沿探索器 (创新点1)
├── 动态巡检规划器 (创新点3)
├── 巡检状态机 (自动/接管/返航)
├── YOLOv8 检测器 (摔倒/火灾/烟雾/漏水)
├── 语义标注器 (物体→地图投影/房间推断)
└── APP 通信桥接
```

## 早期版本的设计主张（历史记录）

| 编号 | 创新点 | 核心算法 | 论文方向 |
|------|--------|----------|----------|
| 1 | 语义加权前沿探索 | cost = α·距离 + β·(1/语义权重) + γ·(1/信息增益) | Sensors / IEEE RA-L |
| 2 | 时间持久性多层地图 | 静态/半静态/动态三层 + 持久性分数自动升降级 | IEEE TIM / RAS |
| 3 | 持久巡检动态重规划 | 加权TSP路线 + 局部重规划 + 路线恢复 | IEEE Access / ASC |

## 目录结构

```
limo_home_guard/
├── CMakeLists.txt
├── package.xml
├── launch/
│   ├── 01_auto_explore.launch        # 阶段0：自动探索建图
│   ├── 02_patrol_base.launch         # 阶段1：基础巡检系统
│   ├── 03_semantic_explore.launch    # 创新点1：语义加权探索
│   └── 04_full_system.launch         # 完整系统
├── src/
│   ├── patrol_state_machine.py       # 巡检状态机（核心）
│   ├── yolo_detector.py              # YOLOv8 检测节点
│   ├── app_bridge.py                 # APP TCP 通信桥接
│   ├── semantic_labeler.py           # 语义标注与房间推断
│   ├── semantic_frontier_explorer.py # 创新点1：语义加权前沿探索
│   ├── multi_layer_map.py            # 创新点2：多层地图管理器
│   ├── dynamic_patrol_planner.py     # 创新点3：动态巡检规划器
│   └── explore_monitor.py            # 探索进度监控
├── scripts/
│   ├── setup_nano.sh                 # Nano 环境一键配置
│   └── record_waypoints.py           # 巡检航点录制工具
├── config/
│   ├── semantic_weights.yaml         # 语义权重配置
│   ├── map_layers.yaml               # 多层地图参数
│   ├── patrol.yaml                   # 巡检参数
│   ├── costmap_common_params.yaml    # 代价地图公共参数
│   ├── global_costmap_params.yaml    # 全局代价地图
│   ├── local_costmap_params.yaml     # 局部代价地图
│   ├── global_costmap_explore.yaml   # 探索模式全局代价地图
│   ├── dwa_local_planner_params.yaml # DWA 局部规划器
│   └── move_base_params.yaml         # move_base 参数
├── msg/
│   ├── PatrolStatus.msg
│   ├── SemanticFrontier.msg
│   ├── SemanticObject.msg
│   ├── MapLayerUpdate.msg
│   └── AlertEvent.msg
├── srv/
│   ├── SetPatrolMode.srv
│   ├── SetExploreMode.srv
│   └── GetMapLayer.srv
├── maps/
│   └── patrol_waypoints.yaml         # 巡检航点（模板）
└── docs/
    └── PHASE0_SETUP.md               # 阶段0详细操作指南
```

## 快速开始

### 环境配置（在 LIMO 的 Jetson Nano 上执行）

```bash
# 1. 将本项目复制到 Nano
# 可以通过 U盘/网络传输，或在 Nano 上直接 git clone

# 2. 一键配置环境（约15-30分钟，包含 YOLOv8 安装）
cd ~/agilex_ws/src/limo_ros/limo_home_guard
chmod +x scripts/setup_nano.sh
./scripts/setup_nano.sh

# 3. 生效环境
source ~/.bashrc
```

### 阶段0：自动探索建图

```bash
# 启动自动探索（小车会自己走遍整个家并建图）
roslaunch limo_home_guard 01_auto_explore.launch

# 探索完成后自动保存地图到 maps/home_map.pgm + home_map.yaml
# 也可以手动保存：
rosrun map_server map_saver -f ~/agilex_ws/src/limo_ros/limo_home_guard/maps/home_map
```

### 阶段1：基础巡检

```bash
# 1. 先录制巡检航点（遥控小车到每个位置，按回车记录）
rosrun limo_home_guard record_waypoints.py

# 2. 启动基础巡检系统
roslaunch limo_home_guard 02_patrol_base.launch

# 3. 在另一个终端启动自动巡检
rosservice call /set_patrol_mode "{mode: 1}"

# 4. APP 远程接管（APP 连接后自动进入接管模式）
# 或手动切换：
rosservice call /set_patrol_mode "{mode: 2}"
```

### 创新点1：语义加权探索

```bash
# 启动语义加权探索（对比基线：最近前沿）
roslaunch limo_home_guard 03_semantic_explore.launch

# 切换探索模式
# 模式1 = 最近前沿（基线），模式2 = 语义加权（创新点1）
rosservice call /set_explore_mode "{mode: 2}"
```

### 完整系统

```bash
roslaunch limo_home_guard 04_full_system.launch mode:=patrol
```

## ROS 话题与服务

### 话题

| 话题名 | 类型 | 方向 | 说明 |
|--------|------|------|------|
| `/patrol_status` | PatrolStatus | 发布 | 巡检状态（模式/电量/进度/位姿） |
| `/cmd_vel_remote` | Twist | 订阅 | APP 远程速度指令 |
| `/detected_objects` | SemanticObject | 发布 | YOLO 检测结果（含地图坐标） |
| `/detected_image` | Image | 发布 | 带标注的检测图像 |
| `/alert_events` | AlertEvent | 发布 | 告警事件（摔倒/火灾/漏水等） |
| `/semantic_objects` | SemanticObject | 发布 | 去重合并后的语义物体 |
| `/semantic_rooms` | String | 发布 | JSON 格式房间信息 |
| `/semantic_frontiers` | SemanticFrontier | 发布 | 候选前沿点（含代价） |
| `/exploration_progress` | Float32 | 发布 | 探索进度 0.0-1.0 |
| `/map_static` | OccupancyGrid | 发布 | 静态层地图 |
| `/map_semi_static` | OccupancyGrid | 发布 | 半静态层地图 |
| `/map_dynamic` | OccupancyGrid | 发布 | 动态层地图 |
| `/map_layer_updates` | MapLayerUpdate | 发布 | 地图更新事件 |
| `/patrol_waypoints` | PoseArray | 发布 | 巡检航点序列 |

### 服务

| 服务名 | 类型 | 说明 |
|--------|------|------|
| `/set_patrol_mode` | SetPatrolMode | 设置巡检模式（0待机/1自动/2接管/3返航） |
| `/set_explore_mode` | SetExploreMode | 设置探索模式（0停止/1最近前沿/2语义加权） |
| `/get_map_layer` | GetMapLayer | 获取指定图层地图 |

## APP 通信协议

TCP 端口 8888（控制），JSON 格式，每行一条消息。

### APP → 机器人

```json
{"type": "cmd_vel", "linear_x": 0.2, "angular_z": 0.5}
{"type": "set_mode", "mode": "patrol"}
{"type": "get_status"}
{"type": "get_map"}
{"type": "start_video"}
```

### 机器人 → APP

```json
{"type": "status", "mode": 1, "battery": 11.2, "progress": 0.65, "pose": {"x": 2.1, "y": 3.4}}
{"type": "alert", "alert_type": 0, "description": "检测到 person_fallen", "confidence": 0.85}
{"type": "map", "data": "<base64 PNG>", "resolution": 0.05, "width": 400, "height": 400}
```

视频流端口 8889，JPEG base64 编码，约 10fps。

## LIMO 平台注意事项

1. **续航 40 分钟**：低电量阈值 9.5V，严重低电量 8.8V，需配置返航点坐标
2. **Nano 算力**：YOLOv8n 约 10-15 FPS，探索阶段建议降频到 2Hz
3. **不防水**：漏水检测只能视觉识别地面积水，不能驶入水中
4. **USB 2.0**：RealSense D435 在 USB2.0 下深度图限 640×480@30fps
5. **Python 版本**：Ubuntu 18.04 自带 Python3.6，YOLOv8 需 Python3.7+，setup 脚本会处理

## 论文实验设计

### 创新点1 对比实验

| 指标 | 最近前沿（基线） | 语义加权（本文） |
|------|-----------------|-----------------|
| 探索总时间 | | |
| 总路径长度 | | |
| 高风险区域首次覆盖时间 | | |
| 地图覆盖率（相同时长） | | |

实验场景：真实公寓，人为设置卧室/厨房/卫生间的语义标签，重复 5 次取平均。

### 创新点2 对比实验

| 指标 | 标准 gmapping | 朴素地图更新 | 多层地图（本文） |
|------|--------------|-------------|-----------------|
| 家具移动后定位误差 | | | |
| 路径规划成功率 | | | |
| 地图更新延迟 | | | |

实验：在公寓中移动椅子/桌子 10 次，测量各项指标。

### 创新点3 对比实验

| 指标 | 静态路线 | 全局重规划 | 局部重规划（本文） |
|------|---------|-----------|-------------------|
| 障碍物绕行成功率 | | | |
| 绕行后路线恢复时间 | | | |
| 巡检总时间 | | | |

## 常见问题

**Q: explore_lite 未安装？**
A: `sudo apt install ros-melodic-explore-lite`

**Q: YOLOv8 在 Nano 上运行很慢？**
A: 确保使用 CUDA：`pip3 install ultralytics` 会自动检测 Jetson 的 CUDA。用 `model(device='cuda:0')` 显式指定。

**Q: 小车不动？**
A: 检查手柄是否在指令模式（SWB 中间档），车灯是否为对应模式颜色。

**Q: amcl 定位漂移？**
A: 在 RViz 中用 2D Pose Estimate 重新设置初始位姿，遥控小车旋转让激光与地图重合。

## 参考文献

- Yamauchi, B. (1997). A frontier-based approach for autonomous exploration.
- Grisetti, G. et al. gmapping: OpenSLAM.
- Hess, W. et al. (2016). Real-time loop closure in 2D LIDAR SLAM (Cartographer).
- Fox, D. (1997). The dynamic window approach to collision avoidance.
- Rösmann, C. et al. (2017). Efficient trajectory optimization using a sparse model (TEB).
