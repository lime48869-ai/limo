# -*- coding: utf-8 -*-
"""v10.4 单测：motion_mode_manager params_for 纯逻辑（normal 安全 / narrow 蠕行）。"""
import sys
import types
import os
import importlib.util

rospy = types.ModuleType("rospy")
rospy.init_node = lambda *a, **k: None
rospy.logwarn = rospy.loginfo = rospy.logerr = lambda *a, **k: None
rospy.logwarn_throttle = rospy.loginfo_throttle = lambda *a, **k: None
rospy.spin = lambda: None
rospy.get_param = lambda n, d=None: d
rospy.Publisher = lambda *a, **k: None
rospy.Subscriber = lambda *a, **k: None
sys.modules["rospy"] = rospy

std = types.ModuleType("std_msgs")
std_msg = types.ModuleType("std_msgs.msg")
std_msg.String = type("String", (), {})
sys.modules["std_msgs"] = std
sys.modules["std_msgs.msg"] = std_msg

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "motion_mode_manager",
    os.path.join(_HERE, "..", "src", "motion_mode_manager.py"))
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

passed = 0
total = 0


def chk(name, cond):
    global passed, total
    total += 1
    print("[%s] %s" % ("PASS" if cond else "FAIL", name))
    if cond:
        passed += 1


normal = mod.params_for('normal')
narrow = mod.params_for('narrow')

# 三个 reconfigure 服务齐全
chk("normal 含3个 reconfigure 服务", len(normal) == 3)
chk("narrow 含3个 reconfigure 服务", len(narrow) == 3)

teb_n = normal['/move_base/TebLocalPlannerROS']
teb_w = narrow['/move_base/TebLocalPlannerROS']
chk("normal TEB min_obs=0.06", abs(teb_n['min_obstacle_dist'] - 0.06) < 1e-9)
chk("normal TEB inflation=0.22", abs(teb_n['inflation_dist'] - 0.22) < 1e-9)
chk("normal TEB max_vel=0.08", abs(teb_n['max_vel_x'] - 0.08) < 1e-9)
chk("narrow TEB min_obs=0.025", abs(teb_w['min_obstacle_dist'] - 0.025) < 1e-9)
chk("narrow TEB inflation=0.16", abs(teb_w['inflation_dist'] - 0.16) < 1e-9)
chk("narrow TEB max_vel=0.04", abs(teb_w['max_vel_x'] - 0.04) < 1e-9)

chk("normal costmap inflation=0.22",
    abs(normal['/move_base/global_costmap/inflation_layer']['inflation_radius'] - 0.22) < 1e-9
    and abs(normal['/move_base/local_costmap/inflation_layer']['inflation_radius'] - 0.22) < 1e-9)
chk("narrow costmap inflation=0.16",
    abs(narrow['/move_base/global_costmap/inflation_layer']['inflation_radius'] - 0.16) < 1e-9
    and abs(narrow['/move_base/local_costmap/inflation_layer']['inflation_radius'] - 0.16) < 1e-9)

# narrow 比 normal 更贴边、更慢（方向正确）
chk("narrow 裕量更小、速度更低",
    teb_w['min_obstacle_dist'] < teb_n['min_obstacle_dist']
    and teb_w['max_vel_x'] < teb_n['max_vel_x'])

# 未知模式回退 normal
chk("未知模式回退 normal", mod.params_for('xxx') is mod.NORMAL_PARAMS)

print("\n==== %d/%d 通过 ====" % (passed, total))
sys.exit(0 if passed == total else 1)
