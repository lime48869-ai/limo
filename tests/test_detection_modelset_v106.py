# -*- coding: utf-8 -*-
"""v10.6 单测：detection_server._want_for 新增 nav/objectnav 模型集（coco+fire+fall 三者）。

离线运行（无 roscore/硬件）：桩 cv2/rospy/各 ROS 消息包后 importlib 加载
detection_server.py，直接调用静态方法 _want_for，断言：
  1) _want_for('nav') 同时含 coco/fire/fall（v10.6 视觉优先导航，目标类检测全程在线）；
  2) _want_for('objectnav') 是 'nav' 的别名，同样三者全加载；
  3) mapping 仅 coco（建图/待命语义不回归）；
  4) patrol 仅 fire+fall（巡检语义不回归）；
  5) all 三者、none 全空，语义不回归。
这是 v10.5 实车根因的回归：旧代码导航全程被 patrol(无 COCO) 覆盖，根本看不到目标。
"""
import sys
import types
import os
import importlib.util

# ---- 桩 rospy（_want_for 只在未知集时 logwarn，提供 no-op 即可）----
rospy = types.ModuleType("rospy")
rospy.init_node = lambda *a, **k: None
rospy.Publisher = lambda *a, **k: types.SimpleNamespace(publish=lambda *a, **k: None)
rospy.Subscriber = lambda *a, **k: None
for _n in ("loginfo", "logwarn", "logerr", "loginfo_throttle", "logwarn_throttle",
           "is_shutdown", "get_param"):
    setattr(rospy, _n, lambda *a, **k: None)
sys.modules["rospy"] = rospy

# ---- 桩 cv2（detection_server 顶部 import cv2，测试不需要真 OpenCV）----
cv2 = types.ModuleType("cv2")
sys.modules["cv2"] = cv2


def _pkg(full, **attrs):
    m = types.ModuleType(full)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[full] = m
    return m


class _Dummy(object):
    pass


_pkg("geometry_msgs")
_pkg("geometry_msgs.msg", PoseStamped=_Dummy)
_pkg("std_msgs")
_pkg("std_msgs.msg", String=_Dummy)
_pkg("sensor_msgs")
_pkg("sensor_msgs.msg", Image=_Dummy, CameraInfo=_Dummy)
lhg = _pkg("limo_home_guard")
lhg.msg = _pkg("limo_home_guard.msg", AlertEvent=_Dummy)

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "detect_server_v106", os.path.join(_HERE, "..", "src", "detection_server.py"))
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

_want = mod.DetectionServer._want_for

passed = 0
total = 0


def chk(name, cond):
    global passed, total
    total += 1
    print("[%s] %s" % ("PASS" if cond else "FAIL", name))
    if cond:
        passed += 1


def tri(want):
    """提取 (coco, fire, fall) 布尔三元组，忽略 model_set 名。"""
    return (bool(want.get('coco')), bool(want.get('fire')), bool(want.get('fall')))


# 1) nav：三者全加载（v10.6 视觉优先导航核心回归）
w_nav, ms_nav = _want('nav')
chk("_want_for('nav') 归一化为 'nav'", ms_nav == 'nav')
chk("_want_for('nav') 同时加载 coco+fire+fall", tri(w_nav) == (True, True, True))

# 2) objectnav 是 nav 的别名（加载同样三者；归一化名保留 objectnav 也可接受）
w_alt, ms_alt = _want('objectnav')
chk("_want_for('objectnav') 归一化为小写别名", ms_alt == 'objectnav')
chk("_want_for('objectnav') 同样三者全加载", tri(w_alt) == (True, True, True))

# 3) mapping：仅 coco（不回归）
w_map, ms_map = _want('mapping')
chk("_want_for('mapping') 仅 coco", tri(w_map) == (True, False, False))

# 4) patrol：仅 fire+fall（不回归；这正是 v10.5 导航全程看不到 COCO 的根因）
w_pat, ms_pat = _want('patrol')
chk("_want_for('patrol') 仅 fire+fall（无 coco）", tri(w_pat) == (False, True, True))

# 5) all 三者、none 全空（不回归）
w_all, _ = _want('all')
chk("_want_for('all') 三者全加载", tri(w_all) == (True, True, True))
w_none, _ = _want('none')
chk("_want_for('none') 全空", tri(w_none) == (False, False, False))

# 6) 大小写/空白容错
w_mix, ms_mix = _want('  NAV ')
chk("_want_for 大小写/空白容错 -> 'nav' 三者", ms_mix == 'nav' and tri(w_mix) == (True, True, True))

print("\n==== %d/%d 通过 ====" % (passed, total))
sys.exit(0 if passed == total else 1)
