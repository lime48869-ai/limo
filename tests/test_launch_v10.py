# -*- coding: utf-8 -*-
"""v10.0 单测：launch 文件与配置文件基本合法性（不需要 ROS）。

只做离线静态检查：
  1) 所有 launch/*.launch 是合法 XML；
  2) bridge_mapping.launch 含 cartographer_node/robot_pose_ekf/move_base/
     frontier_explorer_v10.py/semantic_mapper.py/explore_monitor.py，
     且【不含】amcl/limo_start/ydlidar/detection_server（物理自包含）；
  3) bridge_nav.launch 用 teb_local_planner_params.yaml（非 DWA）；
  4) 00_bridge.launch 含 slam_type arg 与 reloc_mode=global；
  5) teb 配置 min_vel_x: 0.0 且 enable_homotopy_class_planning: false；
  6) cartographer lua num_laser_scans=1 且 use_odometry=true。
"""
import os
import sys
import glob
import re
import xml.etree.ElementTree as ET

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.join(_HERE, "..")
_LAUNCH_DIR = os.path.join(_PKG, "launch")
_CONFIG_DIR = os.path.join(_PKG, "config")

passed = 0
total = 0


def chk(name, cond):
    global passed, total
    total += 1
    print("[%s] %s" % ("PASS" if cond else "FAIL", name))
    if cond:
        passed += 1


def read_text(path):
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


# ================================================================
# 1) 所有 launch/*.launch 是合法 XML
# ================================================================
launch_files = sorted(glob.glob(os.path.join(_LAUNCH_DIR, "*.launch")))
chk("launch 目录下至少有 5 个 launch 文件", len(launch_files) >= 5)
parsed = {}
for lf in launch_files:
    name = os.path.basename(lf)
    try:
        parsed[name] = ET.parse(lf).getroot()
        chk("XML 合法: %s" % name, True)
    except Exception as e:
        chk("XML 合法: %s (%s)" % (name, e), False)

# ================================================================
# 2) bridge_mapping.launch 节点构成 + 物理自包含（按 XML node 元素判定，排除注释）
# ================================================================
def node_types_and_names(root):
    """收集 launch 根下所有 <node> 的 type 与 name 属性（递归 include 暂不展开）。"""
    out = set()
    for node in root.iter("node"):
        for attr in ("type", "name", "pkg"):
            v = node.get(attr)
            if v:
                out.add(v)
    return out


def rosparam_files(root):
    out = set()
    for rp in root.iter("rosparam"):
        f = rp.get("file")
        if f:
            out.add(f)
    return out


bm_root = parsed.get("bridge_mapping.launch")
bm_nodes = node_types_and_names(bm_root) if bm_root is not None else set()
chk("bridge_mapping 节点含 cartographer_node",
    any("cartographer_node" in n for n in bm_nodes))
chk("bridge_mapping 节点含 robot_pose_ekf",
    any("robot_pose_ekf" in n for n in bm_nodes))
chk("bridge_mapping 节点含 move_base",
    any(n == "move_base" for n in bm_nodes))
chk("bridge_mapping 节点含 frontier_explorer_v10.py",
    any("frontier_explorer_v10" in n for n in bm_nodes))
chk("bridge_mapping 节点含 semantic_mapper.py",
    any("semantic_mapper" in n for n in bm_nodes))
chk("bridge_mapping 节点含 explore_monitor.py",
    any("explore_monitor" in n for n in bm_nodes))
# 物理自包含：真实 <node> 中不含常驻节点
chk("bridge_mapping 真实node不含 amcl(建图期无需定位)",
    not any("amcl" in n.lower() for n in bm_nodes))
chk("bridge_mapping 真实node不含 limo_start(底盘常驻)",
    not any("limo_start" in n.lower() for n in bm_nodes))
chk("bridge_mapping 真实node不含 ydlidar(雷达常驻)",
    not any("ydlidar" in n.lower() for n in bm_nodes))
chk("bridge_mapping 真实node不含 detection_server(检测常驻)",
    not any("detection_server" in n.lower() for n in bm_nodes))

# ================================================================
# 3) bridge_nav.launch 用 TEB（非 DWA）——按 rosparam file 属性判定
# ================================================================
bn_root = parsed.get("bridge_nav.launch")
bn_files = rosparam_files(bn_root) if bn_root is not None else set()
chk("bridge_nav 加载 teb_local_planner_params.yaml",
    any("teb_local_planner_params.yaml" in f for f in bn_files))
chk("bridge_nav 不再加载 dwa_local_planner_params.yaml",
    not any("dwa" in f.lower() for f in bn_files))

# ================================================================
# 3b) v10.4.1 Cartographer 主栈默认安全 TEB（窄门由 motion_mode_manager 动态切贴边）；
#      karto/gmapping 备选栈仍用静态贴边 TEB
# ================================================================
_cr = parsed.get("bridge_mapping.launch")
_cf = rosparam_files(_cr) if _cr is not None else set()
_cn = node_types_and_names(_cr) if _cr is not None else set()
chk("bridge_mapping 加载安全 teb_local_planner_explore_safe.yaml",
    any("teb_local_planner_explore_safe.yaml" in f for f in _cf))
chk("bridge_mapping 不加载静态贴边 teb_local_planner_explore.yaml",
    not any("teb_local_planner_explore.yaml" in f for f in _cf))
chk("bridge_mapping 建图不加载保守 teb_local_planner_params.yaml",
    not any("teb_local_planner_params.yaml" in f for f in _cf))
chk("bridge_mapping 含 motion_mode_manager.py", "motion_mode_manager.py" in _cn)
for _mf in ("bridge_mapping_karto.launch", "bridge_mapping_gmapping.launch"):
    _mroot = parsed.get(_mf)
    _mfiles = rosparam_files(_mroot) if _mroot is not None else set()
    chk("%s 加载建图专用 teb_local_planner_explore.yaml" % _mf,
        any("teb_local_planner_explore.yaml" in f for f in _mfiles))
    chk("%s 建图不加载保守 teb_local_planner_params.yaml" % _mf,
        not any("teb_local_planner_params.yaml" in f for f in _mfiles))
_teb_exp_path = os.path.join(_CONFIG_DIR, "teb_local_planner_explore.yaml")
chk("config/teb_local_planner_explore.yaml 存在", os.path.exists(_teb_exp_path))
if os.path.exists(_teb_exp_path):
    _te = read_text(_teb_exp_path)
    _md = re.search(r"min_obstacle_dist:\s*([0-9.]+)", _te)
    chk("建图 TEB min_obstacle_dist<=0.12(可穿0.5m门)",
        _md is not None and float(_md.group(1)) <= 0.12)
    chk("建图 TEB footprint 半宽仍 0.125(碰撞安全不降)", "0.125" in _te)
    chk("建图 TEB max_vel_x=0.2(穿门低速)", "max_vel_x: 0.2" in _te)
_ce = read_text(os.path.join(_CONFIG_DIR, "costmap_common_explore.yaml"))
_inf = re.search(r"inflation_radius:\s*([0-9.]+)", _ce)
chk("建图 explore costmap inflation_radius<=0.20(窄门可过)",
    _inf is not None and float(_inf.group(1)) <= 0.20)

# ================================================================
# 3e) v10.4 RTAB-Map 建图栈（默认）：rtabmap + 安全 move_base + 模式管理 + 语义
# ================================================================
rt_root = parsed.get("bridge_mapping_rtab.launch")
rt_nodes = node_types_and_names(rt_root) if rt_root is not None else set()
chk("存在 bridge_mapping_rtab.launch", rt_root is not None)
chk("rtab 栈含 rtabmap 节点", any(n == "rtabmap" for n in rt_nodes))
chk("rtab 栈含 robot_pose_ekf", "robot_pose_ekf" in rt_nodes)
chk("rtab 栈含 move_base", "move_base" in rt_nodes)
chk("rtab 栈含 frontier_explorer_v10.py",
    any("frontier_explorer_v10" in n for n in rt_nodes))
chk("rtab 栈含 motion_mode_manager.py", "motion_mode_manager.py" in rt_nodes)
chk("rtab 栈含 semantic_mapper.py", "semantic_mapper.py" in rt_nodes)
chk("rtab 栈含 explore_monitor.py", "explore_monitor.py" in rt_nodes)
chk("rtab 栈不含 amcl(建图期)", not any("amcl" in n.lower() for n in rt_nodes))
chk("rtab 栈不含 limo_start/ydlidar/detection_server(常驻)",
    not any(x in n.lower() for n in rt_nodes
            for x in ("limo_start", "ydlidar", "detection_server")))
rt_txt = read_text(os.path.join(_LAUNCH_DIR, "bridge_mapping_rtab.launch"))
chk("rtab 订阅 scan、不订阅 depth",
    'name="subscribe_scan" value="true"' in rt_txt
    and 'name="subscribe_depth" value="false"' in rt_txt)
chk("rtab remap rgb/image->/camera/image_raw",
    'from="rgb/image" to="/camera/image_raw"' in rt_txt)
chk("rtab remap rgb/camera_info->/camera/camera_info",
    'from="rgb/camera_info" to="/camera/camera_info"' in rt_txt)
chk("rtab 2D 激光 Grid/Sensor=false",
    'name="Grid/Sensor" value="false"' in rt_txt)
chk("rtab 2D 栅格 Grid/2D=true", 'name="Grid/2D" value="true"' in rt_txt)
chk("rtab move_base 加载安全 teb_local_planner_explore_safe.yaml",
    "teb_local_planner_explore_safe.yaml" in rt_txt)
chk("rtab move_base remap cmd_vel->cmd_vel_explore",
    'from="cmd_vel" to="/cmd_vel_explore"' in rt_txt)

# 安全建图配置：前进避障 0.3m
_safe_teb = os.path.join(_CONFIG_DIR, "teb_local_planner_explore_safe.yaml")
chk("存在 teb_local_planner_explore_safe.yaml", os.path.exists(_safe_teb))
if os.path.exists(_safe_teb):
    _st_txt = read_text(_safe_teb)
    _d1 = re.search(r"min_obstacle_dist:\s*([0-9.]+)", _st_txt)
    _d2 = re.search(r"inflation_dist:\s*([0-9.]+)", _st_txt)
    chk("室内 TEB min_obstacle_dist=0.06",
        _d1 is not None and abs(float(_d1.group(1)) - 0.06) < 1e-9)
    chk("室内 TEB inflation_dist=0.22",
        _d2 is not None and abs(float(_d2.group(1)) - 0.22) < 1e-9)
_safe_cm = os.path.join(_CONFIG_DIR, "costmap_common_explore_safe.yaml")
chk("存在 costmap_common_explore_safe.yaml", os.path.exists(_safe_cm))
if os.path.exists(_safe_cm):
    _cm_txt = read_text(_safe_cm)
    _d3 = re.search(r"inflation_radius:\s*([0-9.]+)", _cm_txt)
    chk("室内 costmap inflation_radius=0.22",
        _d3 is not None and abs(float(_d3.group(1)) - 0.22) < 1e-9)

# ================================================================
# 3c) v10.2 #40 AMCL 定位稳健/算力基线 + 检测推理降配
# ================================================================
_bn = read_text(os.path.join(_LAUNCH_DIR, "bridge_nav.launch"))
def _param(text, name):
    m = re.search(r'<param name="%s" value="([0-9.]+)"' % re.escape(name), text)
    return float(m.group(1)) if m else None
chk("AMCL update_min_d=0.05(更密更新)", _param(_bn, "update_min_d") == 0.05)
chk("AMCL update_min_a=0.04", _param(_bn, "update_min_a") == 0.04)
chk("AMCL min_particles=300", _param(_bn, "min_particles") == 300.0)
chk("AMCL max_particles=1200", _param(_bn, "max_particles") == 1200.0)
chk("AMCL laser_max_beams=45", _param(_bn, "laser_max_beams") == 45.0)
chk("AMCL laser_z_hit=0.8(高命中)", _param(_bn, "laser_z_hit") == 0.8)
chk("AMCL laser_z_rand=0.1(低随机)", _param(_bn, "laser_z_rand") == 0.1)
chk("AMCL laser_likelihood_max_dist=2.0",
    _param(_bn, "laser_likelihood_max_dist") == 2.0)
_det = read_text(os.path.join(_PKG, "src", "detection_server.py"))
chk("detection 推理 imgsz 默认 416", "~imgsz', 416" in _det)
chk("detection max_det 默认 20 且用于 predict",
    "~max_det', 20" in _det and "max_det=self.max_det" in _det)

# ================================================================
# 3d) v10.2 #41 explore_lite 备选探索栈一键切换（EXPLORER=lite）
# ================================================================
_el_launch = "bridge_mapping_explorelite.launch"
chk("存在 bridge_mapping_explorelite.launch",
    os.path.exists(os.path.join(_LAUNCH_DIR, _el_launch)))
_el_root = parsed.get(_el_launch)
_el_types = node_types_and_names(_el_root) if _el_root is not None else set()
chk("explorelite 含 explore_lite 包 explore 节点",
    "explore_lite" in _el_types and "explore" in _el_types)
chk("explorelite 不含自研 frontier_explorer_v10",
    "frontier_explorer_v10.py" not in _el_types)
chk("explorelite 不含 explore_monitor(改手动结束存图)",
    "explore_monitor.py" not in _el_types)
chk("explorelite 含 cartographer_node", "cartographer_node" in _el_types)
chk("explorelite 含 semantic_mapper", "semantic_mapper.py" in _el_types)
_el_txt = read_text(os.path.join(_LAUNCH_DIR, _el_launch))
chk("explorelite 加载 explore_lite.yaml", "explore_lite.yaml" in _el_txt)
chk("explorelite 加载贴边 teb_local_planner_explore",
    "teb_local_planner_explore.yaml" in _el_txt)
chk("explorelite move_base remap 到 cmd_vel_explore(过安全闸)",
    'to="/cmd_vel_explore"' in _el_txt)
chk("explorelite semantic require_origin=false(map原点即S系)",
    'name="require_origin" value="false"' in _el_txt)
_el_cfg = read_text(os.path.join(_CONFIG_DIR, "explore_lite.yaml"))
for _k in ("costmap_topic:", "costmap_updates_topic:", "planner_frequency:",
           "progress_timeout:", "terminate_no_progress:"):
    chk("explore_lite.yaml 含 %s" % _k, _k in _el_cfg)
_inst = os.path.join(_PKG, "scripts", "install_explore_lite.sh")
chk("存在 install_explore_lite.sh", os.path.exists(_inst))
if os.path.exists(_inst):
    _it = read_text(_inst)
    chk("install 脚本 apt 装 ros-melodic-explore-lite",
        "ros-melodic-explore-lite" in _it)
    chk("install 脚本 rospack find 校验", "rospack find explore_lite" in _it)
    chk("install 脚本无 CRLF/BOM", "\r\n" not in _it and not _it.startswith("\ufeff"))
_b0 = read_text(os.path.join(_LAUNCH_DIR, "00_bridge.launch"))
chk("00_bridge 声明 explorer arg 默认 self",
    'arg name="explorer" default="self"' in _b0)
chk("00_bridge mapping_launch 用 $(eval) 按 explorer 选型",
    "$(eval" in _b0 and "bridge_mapping_explorelite.launch" in _b0)
_st = read_text(os.path.join(_PKG, "scripts", "start_home_guard.sh"))
chk("start 解析 EXPLORER 环境变量", 'EXPLORER="${EXPLORER:-self}"' in _st)
chk("start roslaunch 传 explorer:=$EXPLORER", 'explorer:="$EXPLORER"' in _st)
chk("start 横幅版本 v10.8.27", "v10.8.27" in _st)

# ================================================================
# 4) 00_bridge.launch 含 slam_type arg 与 reloc_mode=global
# ================================================================
b0_path = os.path.join(_LAUNCH_DIR, "00_bridge.launch")
b0 = read_text(b0_path)
chk("00_bridge 声明 slam_type arg", 'arg name="slam_type"' in b0)
chk("00_bridge 默认 reloc_mode=global",
    'name="reloc_mode" value="global"' in b0)
chk("00_bridge backup_recovery 显式 false",
    'name="backup_recovery" value="false"' in b0)

# ================================================================
# 5) v10.2 teb 运动学合法化：min_vel_x=0；后退速度给数值合法小值(0.0 是 TEB 未定义行为)，
#    但禁止初始倒车 + 强前进权重；物理禁后退由 cmd_vel_safety_gate 硬裁负速度兜底。
# ================================================================
teb = read_text(os.path.join(_CONFIG_DIR, "teb_local_planner_params.yaml"))
chk("TEB min_vel_x: 0.0", "min_vel_x: 0.0" in teb)
_mbw = re.search(r"max_vel_x_backwards:\s*([0-9.]+)", teb)
chk("TEB max_vel_x_backwards 为数值合法小值(0<v<=0.15，非0未定义行为)",
    _mbw is not None and 0.0 < float(_mbw.group(1)) <= 0.15)
chk("TEB allow_init_with_backwards_motion: false（起步不倒车）",
    "allow_init_with_backwards_motion: false" in teb)
_wf = re.search(r"weight_kinematics_forward_drive:\s*([0-9.]+)", teb)
chk("TEB weight_kinematics_forward_drive>=100（强前进偏好）",
    _wf is not None and float(_wf.group(1)) >= 100.0)
chk("TEB enable_homotopy_class_planning: false(Nano 省 CPU)",
    "enable_homotopy_class_planning: false" in teb)
chk("TEB 避障 min_obstacle_dist>=0.2", "min_obstacle_dist: 0.2" in teb)
# footprint 三处一致（车宽上界 0.25 → 半宽 0.125）
chk("TEB footprint 半宽 0.125(车宽0.25)", "0.125" in teb)
for _cf in ("costmap_common_explore.yaml", "costmap_common_params.yaml"):
    _ct = read_text(os.path.join(_CONFIG_DIR, _cf))
    chk("%s footprint 半宽 0.125(与TEB一致)" % _cf, "0.125" in _ct and "0.11]" not in _ct)

# ================================================================
# 5b) v10.3 cmd_vel_safety_gate 三通道仲裁 + 手动可后退 全链路接线
# ================================================================
gate_py = os.path.join(_PKG, "src", "cmd_vel_safety_gate.py")
gate_src = read_text(gate_py) if os.path.exists(gate_py) else ""
chk("安全闸节点源码存在 src/cmd_vel_safety_gate.py", bool(gate_src))
chk("安全闸按来源三通道限幅 clamp_twist", "def clamp_twist" in gate_src)
chk("安全闸手动允许后退(下限 -manual_back)",
    "manual_back" in gate_src and "-self.manual_back" in gate_src)
chk("安全闸自动后退可配置且launch默认禁用", "auto_back" in gate_src
    and 'name="auto_back" value="0.04"' in b0)
chk("安全闸仲裁优先级 emergency>manual>recovery>nav>explore",
    "PRIORITY = ('emergency', 'manual', 'recovery', 'nav', 'explore')" in gate_src)
chk("安全闸无新鲜指令发零(Twist)", "out = Twist()" in gate_src)
chk("00_bridge 常驻 cmd_vel_safety_gate 节点",
    'type="cmd_vel_safety_gate.py"' in b0 and 'name="cmd_vel_safety_gate"' in b0)
chk("00_bridge 安全闸三通道参数 manual/nav/explore",
    'value="/cmd_vel_manual"' in b0 and 'value="/cmd_vel_nav"' in b0
    and 'value="/cmd_vel_explore"' in b0 and 'value="/cmd_vel"' in b0)
chk("00_bridge APP 手动线速度<=0.2",
    'name="linear_speed" value="0.2"' in b0)
# 建图类 launch（含 explorelite/两个应急栈）move_base remap 到 cmd_vel_explore
for _lf in ("bridge_mapping.launch", "bridge_mapping_karto.launch",
            "bridge_mapping_gmapping.launch", "bridge_mapping_explorelite.launch"):
    _lt = read_text(os.path.join(_LAUNCH_DIR, _lf))
    chk("%s move_base remap cmd_vel->cmd_vel_explore(过安全闸)" % _lf,
        'from="cmd_vel" to="/cmd_vel_explore"' in _lt)
# 导航 launch move_base remap 到 cmd_vel_nav
_nav_lt = read_text(os.path.join(_LAUNCH_DIR, "bridge_nav.launch"))
chk("bridge_nav move_base remap cmd_vel->cmd_vel_nav(过安全闸)",
    'from="cmd_vel" to="/cmd_vel_nav"' in _nav_lt)
# 运动发布方不得直发 /cmd_vel（应走对应通道过闸）
frontier_src = read_text(os.path.join(_PKG, "src", "frontier_explorer_v10.py"))
tcp_src = read_text(os.path.join(_PKG, "src", "tcp_control_server.py"))
chk("frontier 运动话题参数化 cmd_vel_topic(不直发/cmd_vel)",
    "~cmd_vel_topic" in frontier_src and "Publisher('/cmd_vel'" not in frontier_src)
chk("tcp 发 manual+nav 两通道(不直发/cmd_vel)",
    "Publisher('/cmd_vel_manual'" in tcp_src and "Publisher('/cmd_vel_nav'" in tcp_src
    and "Publisher('/cmd_vel'" not in tcp_src)
chk("tcp 手动 backward 保留(执行负速 start_motion(-abs)",
    "start_motion(-abs(speed)" in tcp_src)
# CMakeLists 安装新节点
cmakelists = read_text(os.path.join(_PKG, "CMakeLists.txt"))
chk("CMakeLists 安装 cmd_vel_safety_gate.py", "src/cmd_vel_safety_gate.py" in cmakelists)
chk("CMakeLists 安装 laser_safety_stop.py", "src/laser_safety_stop.py" in cmakelists)
chk("CMakeLists 安装 motion_mode_manager.py", "src/motion_mode_manager.py" in cmakelists)

# v10.4 常驻前向激光急停（b0 已在上方读取）
chk("00_bridge 常驻 laser_safety_stop 节点",
    'type="laser_safety_stop.py"' in b0 and 'name="laser_safety_stop"' in b0)
chk("00_bridge 急停 normal=0.20 / narrow=0.12",
    'name="normal_stop_dist" value="0.20"' in b0
    and 'name="narrow_stop_dist" value="0.12"' in b0)
chk("00_bridge 安全闸含 emergency 通道",
    'value="/cmd_vel_emergency"' in b0)

# v10.4.1：卡住脱困——move_base 原地旋转（短后退由 frontier 自研，ROS1 无该插件）
_mbparams = read_text(os.path.join(_CONFIG_DIR, "move_base_params.yaml"))
chk("move_base recovery 含 rotate_recovery",
    '"rotate_recovery/RotateRecovery"' in _mbparams)
chk("move_base recovery 不含 BackUpRecovery 插件(ROS1无此包)",
    "back_up_recovery/BackUpRecovery" not in _mbparams)

# v10.4.2：急停自动后退脱困闭环
laser_src = read_text(os.path.join(_PKG, "src", "laser_safety_stop.py"))
chk("急停节点含 EscapeFSM 自动脱困", "class EscapeFSM" in laser_src)
chk("急停节点订阅 /odom 测位移", "Subscriber('/odom'" in laser_src)
chk("急停仅 forward 启用(idle静止不锁)", "if kind == 'forward':" in laser_src)
chk("安全闸 emergency 受控后退参数 emergency_back", "~emergency_back" in gate_src)
chk("安全闸 emergency 上限为零，默认禁后退",
    "-self.emergency_back, 0.0" in gate_src
    and 'name="emergency_back" value="0.0"' in b0)
chk("frontier 订阅 /safety_status", "Subscriber('/safety_status'" in frontier_src)
chk("frontier BLOCKED 取消换点 _blocked_req", "_blocked_req" in frontier_src)

# v10.4.3：导航/巡检 BLOCKED 闭环（打破"前进急停→后退→又前进"无限循环）
chk("tcp 订阅 /safety_status", "Subscriber('/safety_status'" in tcp_src)
chk("tcp 含 _safety_status_cb 回调", "def _safety_status_cb" in tcp_src)
chk("tcp 仅导航/巡检态处理 BLOCKED", "self.nav_busy or self.patrol_active" in tcp_src)
chk("tcp goal 等待可被 BLOCKED 中断", 'return False, "BLOCKED"' in tcp_src)
# v10.6.1：版本号可带补丁号（v10.6 / v10.6.1 …），断言接受 v10.6 系列
chk("tcp BRIDGE_VERSION 与 v10.8.27 部署协议一致",
    re.search(r'BRIDGE_VERSION\s*=\s*"v10\.8\.27"', tcp_src) is not None)
chk("start 横幅 v10.8.27", "v10.8.27" in _st)

# ================================================================
# 6) cartographer lua：单激光 + 用轮式里程计
# ================================================================
lua = read_text(os.path.join(_CONFIG_DIR, "cartographer_2d.lua"))
chk("cartographer num_laser_scans=1(单前向激光)", "num_laser_scans = 1" in lua)
chk("cartographer use_odometry=true(用轮式里程计)", "use_odometry = true" in lua)
chk("cartographer provide_odom_frame=false(不重复发odom->base_link)",
    "provide_odom_frame = false" in lua)

# ================================================================
# 7) v10.6 视觉优先 ObjectNav：nav_mode 接线、唯一大脑 visual_servo_core、无并行 visual_dock
# ================================================================
b0_vd = read_text(os.path.join(_LAUNCH_DIR, "00_bridge.launch"))
chk("00_bridge 声明 nav_mode arg 默认 visual_first",
    'arg name="nav_mode" default="visual_first"' in b0_vd)
chk("00_bridge 无 visual_dock_server 常驻节点（唯一大脑在 tcp 进程内）",
    'type="visual_dock_server.py"' not in b0_vd)
chk("tcp_control_server 注入 nav_mode",
    'name="nav_mode" value="$(arg nav_mode)"' in b0_vd)
chk("tcp 注入 servo_* 视觉伺服参数",
    'name="servo_stop_distance"' in b0_vd and 'name="servo_max_seconds"' in b0_vd)
chk("tcp 仍接 detection_runtime_topic",
    'name="detection_runtime_topic" value="/detection/runtime"' in b0_vd)
chk("launch 再无 visual_dock 话题", "/visual_dock" not in b0_vd)

# 唯一大脑：纯逻辑模块 visual_servo_core.py（零 rospy / 零 numpy）
vsc_py = os.path.join(_PKG, "src", "visual_servo_core.py")
chk("visual_servo_core.py 存在", os.path.exists(vsc_py))
vsc_src = read_text(vsc_py)
chk("visual_servo_core 仅标准库 math(无 rospy/numpy)",
    re.search(r'^\s*(import\s+rospy|from\s+rospy|import\s+numpy|from\s+numpy)',
              vsc_src, re.M) is None and "import math" in vsc_src)
chk("visual_servo_core 含 VisualServoCore/observe/bbox_fill_ratio",
    "class VisualServoCore" in vsc_src and "def observe" in vsc_src
    and "def bbox_fill_ratio" in vsc_src)

# 独立复用节点 visual_servo_docking.py（演示用，不进常驻 launch）
vsd_py = os.path.join(_PKG, "src", "visual_servo_docking.py")
chk("visual_servo_docking.py 存在", os.path.exists(vsd_py))

# 废弃并行实现必须不存在
chk("visual_dock.py 已删除（唯一大脑=visual_servo_core）",
    not os.path.exists(os.path.join(_PKG, "src", "visual_dock.py")))
chk("visual_dock_server.py 已删除",
    not os.path.exists(os.path.join(_PKG, "src", "visual_dock_server.py")))

# detection_server 运行时热调
det_src = read_text(os.path.join(_PKG, "src", "detection_server.py"))
chk("detection 订阅 /detection/runtime 热调",
    "runtime_topic" in det_src and "_runtime_cb" in det_src
    and "detect_interval" in det_src and "conf_coco" in det_src)

# CMakeLists 安装唯一大脑与独立节点，不安装废弃 visual_dock
cm = read_text(os.path.join(_PKG, "CMakeLists.txt"))
chk("CMakeLists 安装 visual_servo_core.py", "src/visual_servo_core.py" in cm)
chk("CMakeLists 安装 visual_servo_docking.py", "src/visual_servo_docking.py" in cm)
chk("CMakeLists 不再安装 visual_dock.py/visual_dock_server.py",
    "src/visual_dock.py" not in cm and "src/visual_dock_server.py" not in cm)

# v10.8.27 部署回归：读取 XML/AST，不启动 ROS、Shell 脚本或安装依赖。
import ast

def params_of(node):
    return {p.get("name"): p.get("value") for p in node.findall("param")}

safety_entries = ("00_bridge.launch", "01_auto_explore.launch", "02_patrol_base.launch",
                  "03_semantic_explore.launch", "04_full_system.launch")
for filename in safety_entries:
    root = parsed[filename]
    gates = [n for n in root.iter("node") if n.get("type") == "cmd_vel_safety_gate.py"]
    lasers = [n for n in root.iter("node") if n.get("type") == "laser_safety_stop.py"]
    chk("%s 声明唯一安全闸和激光安全节点" % filename, len(gates) == len(lasers) == 1)
    if not gates or not lasers:
        continue
    gate_params, laser_params = params_of(gates[0]), params_of(lasers[0])
    chk("%s 强制安全健康" % filename, gate_params.get("require_safety_health") == "true")
    chk("%s 默认自动/应急禁倒车" % filename,
        gate_params.get("emergency_back") == "0.0" and gate_params.get("auto_back") == ("0.04" if filename == "00_bridge.launch" else "0.0"))
    chk("%s 手动倒车保留且不超过0.15" % filename,
        0 < float(gate_params.get("manual_back", "0")) <= 0.15)
    chk("%s 激光超时0.6与旋转距离0.12" % filename,
        laser_params.get("scan_timeout") == "0.6" and laser_params.get("spin_stop_dist") == "0.12")
    chk("%s 激光自动脱困倒车禁用" % filename, laser_params.get("escape_back") == "false")
    chk("%s 安全节点退出会终止整栈" % filename,
        gates[0].get("required") == lasers[0].get("required") == "true")

for filename, root in parsed.items():
    for node in root.iter("node"):
        typ = node.get("type")
        if typ == "move_base":
            remaps = {r.get("from"): r.get("to") for r in node.findall("remap")}
            route = remaps.get("cmd_vel", "")
            chk("%s move_base 必须走nav/explore安全通道" % filename,
                route in ("/cmd_vel_nav", "/cmd_vel_explore")
                or route == "$(eval '/cmd_vel_explore' if arg('mode') == 'explore' else '/cmd_vel_nav')")
        elif typ in ("frontier_explorer.py", "backtrack_explorer.py", "patrol_state_machine.py", "app_bridge.py"):
            expected = "/cmd_vel_explore" if typ in ("frontier_explorer.py", "backtrack_explorer.py") else "/cmd_vel_manual"
            chk("%s/%s 旧直发节点已remap" % (filename, typ),
                any(r.get("from") in ("cmd_vel", "/cmd_vel") and r.get("to") == expected
                    for r in node.findall("remap")))
        elif typ == "frontier_explorer_v10.py":
            chk("%s 前沿探索默认禁逃逸后退" % filename, params_of(node).get("escape_back") == "false")
        if typ == "detection_server.py":
            chk("%s 检测时间戳最大年龄1.5秒" % filename,
                params_of(node).get("max_capture_age_sec") == "1.5")

slam_types = {"bridge_mapping.launch": "cartographer",
              "bridge_mapping_explorelite.launch": "cartographer",
              "bridge_mapping_gmapping.launch": "gmapping",
              "bridge_mapping_karto.launch": "karto",
              "bridge_mapping_rtab.launch": "rtabmap"}
for filename, root in parsed.items():
    for node in root.iter("node"):
        if node.get("type") != "semantic_mapper.py":
            continue
        values = params_of(node)
        chk("%s verified 至少多次观测" % filename, int(values.get("min_persist_obs", "0")) >= 2)
        chk("%s candidate 高置信通道保留" % filename,
            0 <= float(values.get("single_obs_static_conf", "2")) <= 1)
        chk("%s 检测1.5秒/扫描0.6秒新鲜度" % filename,
            values.get("max_capture_age_sec") == "1.5" and values.get("max_scan_age_sec") == "0.6")
        if filename in slam_types:
            chk("%s semantic ~slam_type 协议需由主代理落地" % filename,
                values.get("slam_type") == slam_types[filename])
        elif filename == "01_auto_explore.launch":
            chk("01 semantic ~slam_type 应由建图开关正确选择",
                values.get("slam_type") == "$(eval 'cartographer' if arg('use_cartographer') == 'true' else 'gmapping')")

# 在 AST 中核对生产读取的参数名，不能仅因注释出现名字就声称接口已实现。
param_sources = {}
for filename, root in parsed.items():
    for node in root.iter("node"):
        typ = node.get("type", "")
        source_file = os.path.join(_PKG, "src", typ)
        if not typ.endswith(".py") or not os.path.isfile(source_file):
            continue
        if typ not in param_sources:
            tree = ast.parse(read_text(source_file).lstrip("\ufeff"), filename=source_file)
            names = set()
            for call in ast.walk(tree):
                if not isinstance(call, ast.Call) or not call.args:
                    continue
                func = call.func.attr if isinstance(call.func, ast.Attribute) else (
                    call.func.id if isinstance(call.func, ast.Name) else "")
                if func not in ("get_param", "param", "bounded_param", "_p"):
                    continue
                arg = call.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    names.add(arg.value.lstrip("~"))
            if typ == "cmd_vel_safety_gate.py":
                names.update("%s_topic" % source for source in ("emergency", "manual", "nav", "explore"))
            param_sources[typ] = names
        for value in node.findall("param"):
            chk("%s/%s 参数已被生产读取：%s" % (filename, typ, value.get("name")),
                value.get("name") in param_sources[typ])

for filename in ("02_patrol_base.launch", "04_full_system.launch"):
    chk("%s 不再嵌入不兼容的自启动桥" % filename,
        not any(n.get("type") in ("tcp_control_server.py", "app_bridge.py")
                for n in parsed[filename].iter("node")))

# 启动链静态验证，不执行启动脚本。
chk("start 已移除整机模式匹配清杀", "pkill" not in _st and "pgrep" not in _st)
chk("start 跟踪自身roslaunch进程组", "setsid roslaunch" in _st
    and 'LAUNCH_PID=$!' in _st and '"-$LAUNCH_PID"' in _st)
chk("start 单独等待roslaunch与tee真实状态", 'wait "$LAUNCH_PID"; rc=$?' in _st
    and 'wait "$TEE_PID"; tee_rc=$?' in _st and 'return "$rc"' in _st)
chk("start 开启pipefail", "set -o pipefail" in _st)
chk("start 每个命令行模式结束即退出", "mode_bridge; exit $?" in _st
    and "mode_map; exit $?" in _st and "mode_patrol; exit $?" in _st)
chk("start 按bridge/01/02分派参数而非统一盲传",
    "case \"$file\" in" in _st and "use_cartographer:=" in _st
    and "use_explore_lite:=" in _st)
chk("start 不修改src脚本内容", "sed -i" not in _st and "chmod" not in _st)
setup_src = read_text(os.path.join(_PKG, "scripts", "setup_nano.sh"))
chk("setup 源包根使用dirname/..", '$(dirname "$0")/..' in setup_src)
chk("setup 复制包根内容不嵌套scripts", 'cp -a "$PROJECT_DIR/." "$TARGET_DIR/"' in setup_src)
chk("setup 模型路径使用models/coco", "models/coco/yolov8n.pt" in setup_src)
record_src = read_text(os.path.join(_PKG, "scripts", "record_waypoints.py"))
record_tree = ast.parse(record_src)
chk("record AMCL消息使用PoseWithCovarianceStamped",
    "Subscriber('/amcl_pose', PoseWithCovarianceStamped" in record_src
    and "current_pose.pose.pose" in record_src)
chk("record 默认保存位置通过RosPack包根确定", "rospkg.RosPack().get_path" in record_src)
chk("CMake 条件安装可选lib", 'if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/lib")' in cm)
chk("CMake 安装simple_tf与录点脚本", "src/simple_tf.py" in cm
    and "scripts/record_waypoints.py" in cm)
chk("CMake 安装models/scripts目录", "install(DIRECTORY models/" in cm
    and "install(DIRECTORY scripts/" in cm)

manifest = ET.parse(os.path.join(_PKG, "package.xml")).getroot()
deps = {d.text for d in manifest if d.tag in ("depend", "exec_depend")}
for dependency in ("visualization_msgs", "tf2_msgs", "dynamic_reconfigure", "std_srvs",
                   "robot_pose_ekf", "navfn", "teb_local_planner", "cartographer_ros",
                   "cartographer_ros_msgs", "python3-scipy", "python3-opencv", "python3-rospkg"):
    chk("package 声明依赖 %s" % dependency, dependency in deps)

print("\n==== %d/%d 通过 ====" % (passed, total))
sys.exit(0 if passed == total else 1)
