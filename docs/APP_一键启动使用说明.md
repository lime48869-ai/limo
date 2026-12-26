# 居家健康监护机器人 · 一键启动与手机 APP 使用说明

适用：松灵 LIMO（Jetson Nano 4GB / Ubuntu 18.04 / ROS Melodic / YDLIDAR X2L 前向 180°）
手机端：Flutter APP（GetX），工程 `elder_project_test_new`
机器人功能包：`limo_home_guard`，部署路径 `~/agilex_ws/src/limo_home_guard`

---

## 一、整体架构（先理解，再使用）

目标：**最终用户只在小车上双击一个桌面图标，其余全部在手机 APP 点按钮完成。**

- **常驻桥 `00_bridge`**：开机后由桌面图标启动，常驻待命，跑「底盘 + 雷达 + 检测/视频服务（8888/8890）+ TCP 控制桥（端口 8889）」。手机一连上，“小车控制”页就有实时画面、可手动遥控。
- **检测服务常驻 + 模型热切换**：检测节点（摄像头/视频/8888/8890）全程不关闭、画面不中断；待命与建图跑家居模型，巡检时由桥经 `/detection/model_set` 热切换为火灾+摔倒模型。
- **建图栈 `bridge_mapping`（桥接专用）**：APP 点“开始建图”时由桥自动拉起，物理上只含 gmapping + 自研 frontier 探索 + 语义建图 + 存图监控，**不含底盘/雷达/检测**（全部复用常驻桥，杜绝同名节点冲突顶死桥）。控制页实时画面全程常驻，状态/进度实时回传，完成自动保存（监控节点未存时桥兜底 map_saver）并通知。
- **导航/巡检栈 `bridge_nav`（桥接专用）**：APP 点“文字导航”或“开始巡检”时由桥自动拉起，只含 map_server + amcl + move_base；底盘/检测/8889 全部复用常驻桥，火灾/摔倒由常驻检测热切换提供。
- **互斥**：建图与导航不会同时运行；切换时桥会自动先收尾另一个（建图切导航会先存图）。

端口约定：

| 端口 | 用途 |
|---|---|
| 8889 | 控制桥（手机常驻连接，收发 JSON 指令/状态/告警） |
| 8888 | 检测数据（巡检结果 JSON + 抓拍 JPEG，APP“小车监控”页使用） |
| 8890 | 实时视频（“小车控制”页常驻显示，小车启动后连上即有画面） |

---

## 二、小车端一次性部署（开发者/实施人员）

### 1. 同步功能包
把本 `limo_home_guard` 整个目录覆盖到小车：
```bash
~/agilex_ws/src/limo_home_guard
```
> 纯 Python 节点，**不需要 catkin_make**；若改过 msg/srv 才需要 `cd ~/agilex_ws && catkin_make`。

### 2. 放置模型（三模型策略）
在小车上执行下载脚本（自动下载两个官方模型）：
```bash
cd ~/agilex_ws/src/limo_home_guard
bash scripts/download_models.sh
```
目录结构与文件名要求：
```
models/
├── coco/yolov8n.pt          # 家居 80 类（建图用，官方，脚本自动下载）
├── fall/yolov8n-pose.pt     # 姿态（摔倒检测，官方，脚本自动下载）
└── fire/best.pt             # 火灾/烟雾（需自行训练后手动放入）
```
- 官方模型下载地址：
  - https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt
  - https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-pose.pt
  - 发布页：https://github.com/ultralytics/assets/releases
  - 姿态说明：https://docs.ultralytics.com/tasks/pose/
- **火灾模型 `models/fire/best.pt` 需要自己训练**，类别名建议包含 `fire/flame/smoke`；暂时没有也能运行（检测服务会自动跳过该模型，不会崩）。
- 为什么用三个模型而不是一个综合模型：家居物用官方 COCO 免训练；摔倒用官方姿态模型按肩/髋关键点几何判定；火灾单独训练。各自专用、效果可控、省去训练一个大而全模型的成本。

### 3. 安装桌面图标（只需一次）
```bash
cd ~/agilex_ws/src/limo_home_guard
bash scripts/install_desktop.sh
```
安装后桌面出现“居家监护机器人”图标。若双击无反应：右键图标 → Allow Launching / 允许运行。

> 一键脚本 `scripts/start_home_guard.sh` 每次启动都会自动 `chmod +x` 所有 .py/.sh，并自动去除可能的 BOM/Windows 换行（CRLF），避免 roslaunch 启动即死。

---

## 三、日常使用（最终用户视角）

1. **小车开机，双击桌面“居家监护机器人”图标**。弹出的终端会自动进入待命状态，并打印小车 IP，例如 `192.168.1.50`。**保持该窗口开着**（关闭窗口即停止服务）。
2. 手机连同一个 WiFi，打开 APP → 底部“小车控制”页 → “设置IP”填入上面的 IP → 点“连接小车”，显示“已连接”。
3. 之后全部在手机上操作：
   - **自动建图**：点“开始建图”，小车自动探索。“小车控制”页实时画面全程常驻，“小车配置”页状态条实时显示进度；探索完成会自动保存并弹“建图完成”，也可随时点“结束保存”。
   - **文字导航**：在输入框输入“冰箱/沙发/床…”或点快捷家具芯片，小车用 amcl+move_base 自动规划路径前往；可“取消导航”。
   - **自动巡检**：点“开始巡检”，小车读取语义地图里的大件家具，逐点导航、停留检测老人摔倒/火灾烟雾，有危险立即在 APP 全局告警并语音播报；可“停止巡检”。也可设置“定时巡检”。
   - **手动遥控**：可设置速度（建议 0.2 m/s）、单次距离，手动前进/后退/左右转/停止；手动操作会自动暂停自动导航/巡检。
   - **急停**：任何时候点红色“急停”，立即停止一切运动。
   - **小车监控页**：按日期回看巡检抓拍（危险/非危险分类）。建图期间该页自动暂停拉流，节省小车资源。

---

## 四、导航使用的重要前提

- **定位方式（默认全局定位，无需摆回起点）**：每次启动导航/巡检，小车先调用 AMCL 全局定位（在整张地图均匀撒粒子），再**原地慢转 1~2 圈**让前向 180° 激光扫到四周，自动确定自己在地图中的位置；定位收敛（协方差低于阈值）后才规划路径，并在目标物体**前方约 30cm 处停车**。因此**小车可停在任意位置启动导航，不必摆回建图起点、不必对朝向**。
  - 为利于快速收敛，尽量把车停在四周特征明显处（墙面、家具、拐角）；四周过于空旷/长直走廊/对称环境可能收敛慢或收敛偏，此时 APP 会提示“定位置信度偏低，导航可能有偏差”，车会多转一圈再尝试。
  - 若你的流程能保证每次都把车**精确**停回建图起点且朝向完全一致，可在 `launch/00_bridge.launch` 把 `<param name="reloc_mode" value="global" />` 改为 `origin`（直接发初始位姿 0,0,0，定位更快，但前提不满足时反而会停错）。
  - 定位相关参数都在 `00_bridge.launch`：`reloc_max_attempts`（最多转几圈，默认 2）、`reloc_cov_xy/reloc_cov_a`（收敛协方差阈值，越小越严格）、`reloc_spin_rate`（转速 0.35 rad/s）。
- 文字导航依赖语义地图 `maps/semantic_map.json`。若提示“未找到/没有可巡检家具”，说明语义地图里没有稳定识别到该家具——请重新完整建图一次（建图时在家具前 1~2m 正对停留 1~2s、多角度观测，使同一物体被多次观测合并，避免坐标散开）。
- 首次在实车跑导航时，重点确认 move_base / DWA 相关插件在小车上齐全（见故障排查）。
- **分层验证建议**：先测区域导航“导航到客厅”（验证定位+move_base+TF 链路），再测“导航到冰箱”（验证物体坐标与 30cm 停靠）。区域点能到、物体停错=语义坐标准确性问题；区域点也乱走=定位/地图问题。

---

## 五、手机 ↔ 小车指令协议（8889，开发者参考）

帧格式：`[4 字节大端长度][JSON]`。

手机 → 车：
- `{type:system,action:start|stop}`（stop=急停）
- `{type:motion,action:forward|backward|left|right|stop,distance?,angle?,speed?}`
- `{type:mapping|explore,action:start|stop|finish|save|status}`
- `{type:nav,action:goto,target}|stop|status`
- `{type:patrol,action:start|stop|status}`

车 → 手机：
- `{type:status,mode:idle|mapping|navigating|patrolling,battery,progress,pose:{x,y}}`（1Hz）
- `{type:mapping,state:idle|starting|mapping|completed|stopping|error,progress,saved,message}`
- `{type:nav,state:starting|navigating|arrived|failed|not_found|stopped,target,label,x,y,message}`
- `{type:patrol,state:starting|ready|navigating|scanning|point_failed|completed|stopped|no_points|error,index,total,target,message}`
- `{type:alert,alert_name:fall|fire|smoke|water_leak|intruder|low_battery|robot_stuck,confidence,description}`

---

## 六、故障排查

| 现象 | 原因 / 处理 |
|---|---|
| 双击图标/roslaunch 报 `missing a '#!' declaration` 或节点 `pid -1` 启动即死 | 脚本带了 Windows BOM/CRLF。一键脚本会自动清理；也可手动 `sed -i 's/\r$//' 文件` 并确认首行是 `#!/...python3` |
| APP 连不上 8889 | 确认手机与小车同一 WiFi；桌面启动窗口里看 IP；APP“设置IP”一致；`ping` 小车 IP；`sudo ufw status` 检查防火墙 |
| 摄像头 `打开失败 /dev/video1`（有时是 video0） | 设备号会变，检测服务已自动探测 video0/1/2；`ls /dev/video*` 确认；不要让其它程序占用摄像头 |
| 导航一点就失败 / 无路径（state=4） | 确认已先建图且 `maps/home_map.yaml` 存在、move_base/DWA 已安装；观察启动时是否完成“原地旋转定位”；导航栈 amcl 与代价地图的 `transform_tolerance` 已放宽到 1.0s、控制器降到 5Hz（确认小车上是最新 bridge_nav.launch 与 config） |
| 转一圈后仍乱走/停错位置 | 全局定位未收敛：把车停到四周特征明显处再导航；看 `logs/00_bridge_*.log` 里每圈后的“协方差 xx/yy/yaw”，持续偏大可调大 `reloc_max_attempts` 或放宽 `reloc_cov_*`；能保证停回起点时改用 `reloc_mode:=origin` |
| 能到达但没停到物体前 30cm、位置偏 | 语义地图里该物体坐标准确性问题（建图漂移/单次误检）。重新完整建图，在家具前 1~2m 正对停留、多角度观测使同一物体 obs_count≥2 合并；先用“导航到客厅”等区域点验证定位链路 |
| “未找到冰箱/没有可巡检点” | 语义地图无稳定家具，重新完整建图；家具识别需多次观测（默认 obs_count≥2 才入库，单次高置信大件也会入库） |
| 摔倒/火灾不告警 | 检查对应权重是否在 `models/fall`、`models/fire`；火灾模型类名需含 fire/flame/smoke；启动日志会提示哪个模型被跳过 |
| 控制页没有实时画面 | 确认“小车控制”页显示已连接；手机与小车同一 WiFi、IP 正确；小车端检测服务在跑（一键启动日志应出现“视频流服务端启动 8890”）；摄像头未被其它程序占用 |
| `LIMO: Low battery!` | 电量低，与软件无关，充电即可 |

手动存图（应急）：
```bash
rosrun map_server map_saver -f ~/agilex_ws/src/limo_home_guard/maps/home_map
```

---

## 七、文件清单（本次对接涉及）

小车端 `limo_home_guard/`：
- `scripts/start_home_guard.sh`：一键启动（自动 chmod、清理 BOM/CRLF、检查模型、打印 IP、bridge/map/patrol 三模式）
- `scripts/install_desktop.sh`：安装桌面图标
- `scripts/download_models.sh`：下载官方模型
- `launch/00_bridge.launch`：常驻桥；`launch/bridge_mapping.launch`：APP 桥接建图（自包含）；`launch/bridge_nav.launch`：APP 桥接导航/巡检（自包含）；`launch/01_auto_explore.launch`、`launch/02_patrol_base.launch`：仅开发者手动模式（自带底盘/RViz）使用
- `src/tcp_control_server.py`：8889 常驻桥（托管建图/导航栈、文字导航、语义巡检、告警/状态）
- `src/detection_server.py`：三模型检测（家居/火灾/摔倒姿态）
- `src/semantic_mapper.py`：语义建图（室内白名单、多次观测去误检、原子落盘）
- `models/`：模型目录与说明

手机端 `elder_project_test_new/lib/`：
- `service/tcp_service.dart`：新增导航/巡检状态流与指令
- `page/tab_control.dart`：控制页（连接/常驻实时视频/文字导航/遥控）
- `service/detection_service.dart`：建图期间自动挂起拉流
- `main.dart`：建图状态联动挂起检测拉流
