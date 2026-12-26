# 阶段0：环境配置与自动探索建图 — 详细操作指南

## 0. 前置条件

- LIMO 高配版小车（已组装，电池满电）
- 笔记本电脑（用于 NoMachine 远程桌面）
- 家庭 WiFi（LIMO 和电脑连同一 WiFi）
- 约 2 小时无人打扰的时间

## 1. 连接 LIMO 远程桌面

### 1.1 给 LIMO 连 WiFi

1. 长按 LIMO 开机键开机，等待后屏幕亮起
2. 打开右侧海鸥门，将 USB 键盘鼠标插到 USB-HUB
3. 在 Ubuntu 桌面右上角点击 WiFi 图标，连接你家的 WiFi
4. 记录 LIMO 的 IP 地址（终端输入 `ifconfig`，看 wlan0 的 inet 地址）

### 1.2 NoMachine 远程连接

1. 电脑上下载安装 NoMachine：https://www.nomachine.com/download
2. 打开 NoMachine，点击 "Add"，输入 LIMO 的 IP 地址
3. 用户名：`agilex`，密码：`agx`
4. 连接成功后看到 LIMO 的 Ubuntu 桌面

## 2. 部署项目到 LIMO

### 2.1 复制项目文件

将 `limo_home_guard` 整个文件夹复制到 LIMO 的以下路径：
```
~/agilex_ws/src/limo_ros/limo_home_guard/
```

可以通过 U盘拷贝，或在电脑上用 scp：
```bash
scp -r limo_home_guard agilex@<LIMO_IP>:~/agilex_ws/src/limo_ros/
```

### 2.2 运行环境配置脚本

在 LIMO 的终端中执行：
```bash
cd ~/agilex_ws/src/limo_ros/limo_home_guard
chmod +x scripts/setup_nano.sh
./scripts/setup_nano.sh
```

这个脚本会：
- 安装 ROS 导航相关包（explore_lite, move_base, amcl 等）
- 配置 Python3 环境
- 安装 YOLOv8 (ultralytics) 并下载 yolov8n.pt 模型
- 编译 ROS 工作空间
- 配置环境变量

预计耗时 15-30 分钟（取决于网络速度）。

### 2.3 验证安装

```bash
source ~/.bashrc

# 验证 ROS 包能被找到
rospack find limo_home_guard
# 应输出: /home/agilex/agilex_ws/src/limo_ros/limo_home_guard

# 验证 explore_lite
rospack find explore_lite

# 验证 YOLOv8
python3 -c "from ultralytics import YOLO; print('YOLOv8 OK')"
```

## 3. 固件检查（可选但推荐）

确保 LIMO 底盘固件为最新版本：

1. 关机状态下**连续按两下开机键**，进入固件升级模式（开机键闪烁）
2. 等待 Nano 启动
3. 终端执行：
```bash
cd ~
chmod +x LimonTest_Nano
./LimonTest_Nano
```
4. 选择串口 ttyTHS1 → Open Serial → Load Firmware File → Start Upgrade
5. 固件下载地址：https://github.com/agilexrobotics/limo-doc

## 4. 自动探索建图

### 4.1 准备工作

1. 将 LIMO 放在家中的起始位置（建议客厅中央）
2. 确保家中地面无杂物（探索阶段小车会到处走）
3. 手柄 SWB 拨到**中间档**（指令模式，探索时不需要人遥控）
4. 确认车灯颜色：黄色=差速模式（推荐用于建图）

### 4.2 启动自动探索

```bash
# 终端1：启动自动探索
roslaunch limo_home_guard 01_auto_explore.launch
```

启动后会看到：
- RViz 窗口打开，显示雷达数据和代价地图
- 小车开始自动移动，探索未知区域
- 终端输出探索进度

### 4.3 探索过程观察

在 RViz 中可以看到：
- **黑色区域**：已探索的障碍物（墙、家具）
- **白色区域**：已探索的自由空间
- **灰色区域**：未知区域
- **蓝色/红色点**：前沿点（探索目标）

小车会自动：
1. 找到最近的前沿点
2. 导航过去
3. 到达后扫描周围，更新地图
4. 找下一个前沿点
5. 重复直到所有区域探索完毕

### 4.4 如果小车卡住

- 小车被困在角落时，探索器会在 30 秒超时后自动换目标
- 如果完全不动，用手柄遥控脱困，然后手柄切回指令模式
- 检查是否有台阶/地毯边缘（LIMO 最小离地 24mm，太高的门槛可能上不去）

### 4.5 探索完成

当探索进度 > 95% 时，探索监控节点会自动保存地图：
```
~/agilex_ws/src/limo_ros/limo_home_guard/maps/home_map.pgm
~/agilex_ws/src/limo_ros/limo_home_guard/maps/home_map.yaml
```

也可以手动保存：
```bash
# 切换到 maps 目录
cd ~/agilex_ws/src/limo_ros/limo_home_guard/maps
# 保存地图
rosrun map_server map_saver -f home_map
```

### 4.6 验证地图

```bash
# 查看地图
eog ~/agilex_ws/src/limo_ros/limo_home_guard/maps/home_map.pgm
```

检查地图是否：
- 覆盖了所有房间
- 墙壁轮廓清晰
- 没有大面积缺失（如果有，重新探索对应区域）

## 5. gmapping vs Cartographer 选择

| 特性 | gmapping | cartographer |
|------|----------|-------------|
| 计算资源 | 低 | 中 |
| 回环检测 | 弱 | 强 |
| 小空间（<50㎡） | 推荐 | 可用 |
| 大空间（>80㎡） | 可能漂移 | 推荐 |
| 长走廊 | 可能退化 | 更稳定 |

切换方法：
```bash
# 使用 cartographer（默认推荐）
roslaunch limo_home_guard 01_auto_explore.launch use_cartographer:=true

# 使用 gmapping
roslaunch limo_home_guard 01_auto_explore.launch use_cartographer:=false
```

## 6. 常见问题排查

### Q: 启动后小车不动
- 检查手柄 SWB 是否在中间档（指令模式）
- 检查车灯是否黄色常亮（差速模式）
- 终端是否有报错 `move_base is not connected`

### Q: RViz 中没有地图
- 检查 Fixed Frame 是否为 `map`
- 点击 Add → By topic → /map → Map
- 确认 gmapping/cartographer 节点正常运行

### Q: 探索进度卡在 50% 左右
- 可能有房间门关闭，小车进不去
- 手动打开所有房间门
- 或者用手柄遥控小车进入未探索区域，然后切回指令模式

### Q: 地图严重变形/重影
- 建图时速度太快，建议小车速度 < 0.3m/s
- 长走廊场景换 cartographer
- 重新建图，确保起始位置有足够特征（不要在空旷白墙前启动）

### Q: YOLOv8 安装失败
- Jetson Nano 的 PyTorch 需要特殊版本
- 参考：https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048
- 下载对应 JetPack 版本的 PyTorch wheel 手动安装
- 或者暂时不用 YOLO（阶段0不需要，阶段1才需要）

## 7. 阶段0完成标准

- [ ] LIMO 能通过 NoMachine 远程连接
- [ ] `rospack find limo_home_guard` 能找到包
- [ ] `explore_lite` 已安装
- [ ] 自动探索能启动，小车自主移动
- [ ] 家中完整地图已保存（home_map.pgm + home_map.yaml）
- [ ] 地图覆盖所有房间，墙壁清晰

完成阶段0后，进入阶段1：基础巡检系统。
