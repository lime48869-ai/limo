# -*- coding: utf-8 -*-
"""v10.6 单测：visual_servo_docking 节点胶水（视觉伺服核心的 ROS 薄包装）。

完全离线（无 roscore / 无硬件）：桩掉 rospy/std_msgs/geometry_msgs/sensor_msgs，
用 importlib 直接加载 ../src/visual_servo_docking.py，调用其回调与定时函数驱动，验证：
  1) 初始 IDLE，绝不向 /cmd_vel_nav 发任何（非零）速度；
  2) 收到 start 命令 -> 进入 ACTIVE；
  3) 喂"目标正对 + 激光0.30m"连续 M 帧 -> status 出现 DOCKED/done/success，
     且最后一次 /cmd_vel_nav 为零速；
  4) 目标偏左 -> wz>0（把左侧目标摆回车头），目标偏右 -> wz<0（符号正确）；
  5) 无目标 + 正前方激光过近 -> ABORT、零速；
  6) 收到 cancel -> IDLE、不再发速度；
  7) 无目标且无激光 -> distance 解析为 None、不报错、仍在搜索态。
"""
import os
import sys
import types
import json
import math
import importlib.util

# ----------------------------------------------------------------------------
# 桩 rospy
# ----------------------------------------------------------------------------
class _Collector(object):
    """捕获发布消息的 Publisher 桩。"""
    def __init__(self, *a, **k):
        self.msgs = []

    def publish(self, m):
        self.msgs.append(m)


class _Clock(object):
    """可控时钟（测试手动步进）。"""
    t = 0.0

    def __init__(self, t=None):
        self.t = _Clock.t if t is None else float(t)

    def to_sec(self):
        return self.t

    @staticmethod
    def now():
        return _Clock()


rospy = types.ModuleType("rospy")
rospy.init_node = lambda *a, **k: None
rospy.spin = lambda: None
rospy.Publisher = lambda *a, **k: _Collector()
rospy.Subscriber = lambda *a, **k: None
rospy.Timer = lambda *a, **k: None
rospy.Duration = lambda d: d
rospy.Time = _Clock
rospy.get_param = lambda n, d=None: d
for _n in ("loginfo", "logwarn", "logerr", "loginfo_throttle", "logwarn_throttle"):
    setattr(rospy, _n, lambda *a, **k: None)
rospy.ROSInterruptException = type("ROSInterruptException", (Exception,), {})
sys.modules["rospy"] = rospy


# ----------------------------------------------------------------------------
# 桩消息包
# ----------------------------------------------------------------------------
class _String(object):
    def __init__(self):
        self.data = ""


class _Twist(object):
    def __init__(self):
        self.linear = types.SimpleNamespace(x=0.0)
        self.angular = types.SimpleNamespace(z=0.0)


sm = types.ModuleType("std_msgs")
smsg = types.ModuleType("std_msgs.msg")
smsg.String = _String
sys.modules["std_msgs"] = sm
sys.modules["std_msgs.msg"] = smsg

gm = types.ModuleType("geometry_msgs")
gmsg = types.ModuleType("geometry_msgs.msg")
gmsg.Twist = _Twist
sys.modules["geometry_msgs"] = gm
sys.modules["geometry_msgs.msg"] = gmsg

se = types.ModuleType("sensor_msgs")
semsg = types.ModuleType("sensor_msgs.msg")
semsg.LaserScan = object
sys.modules["sensor_msgs"] = se
sys.modules["sensor_msgs.msg"] = semsg

# ----------------------------------------------------------------------------
# 加载被测节点（其顶部会自行把含 visual_servo_core.py 的目录插进 sys.path）
# ----------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "visual_servo_docking",
    os.path.join(_HERE, "..", "src", "visual_servo_docking.py"))
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)
mod.time = types.SimpleNamespace(monotonic=lambda: _Clock.t)

passed = 0
total = 0


def chk(name, cond):
    global passed, total
    total += 1
    print("[%s] %s" % ("PASS" if cond else "FAIL", name))
    if cond:
        passed += 1


# ----------------------------------------------------------------------------
# 测试辅助
# ----------------------------------------------------------------------------
def fresh_node():
    return mod.VisualServoDockingNode()


def start_cmd(cats, stop=0.3):
    return types.SimpleNamespace(data=json.dumps(
        {"cmd": "start", "target_classes": cats, "stop_distance": stop}))


def cancel_cmd():
    return types.SimpleNamespace(data=json.dumps({"cmd": "cancel"}))


def yolo_msg(label="refrigerator", cx=320.0, fw=640.0):
    w = 60.0
    bbox = [cx - w / 2, 200.0, cx + w / 2, 400.0]
    data = {"detections": [{"label": label, "confidence": 0.9, "bbox": bbox}],
            "frame_width": fw}
    return types.SimpleNamespace(data=json.dumps(data))


def yolo_empty():
    return types.SimpleNamespace(
        data=json.dumps({"detections": [], "frame_width": 640.0}))


def scan_msg(dist=0.30):
    amin = -math.pi / 2
    inc = math.radians(1.0)
    n = 181
    return types.SimpleNamespace(angle_min=amin, angle_increment=inc,
                                 ranges=[dist] * n)


def step(node, yolo=None, scan=None, dt=1.0 / 30.0):
    """喂一帧传感器（可选）并推进一个控制周期。"""
    if yolo is not None:
        node._yolo_cb(yolo)
    if scan is not None:
        node._scan_cb(scan)
    _Clock.t += dt
    node._on_timer(None)


def last_status(node):
    return json.loads(node.status_pub.msgs[-1].data)


# ----------------------------------------------------------------------------
# 1) 初始 IDLE：绝不向 /cmd_vel_nav 发任何速度
# ----------------------------------------------------------------------------
n0 = fresh_node()
chk("初始节点处于 IDLE（未收到 start）", n0.active is False)
n0.cmd_pub.msgs.clear()
for _ in range(5):
    step(n0)
chk("IDLE 期间 /cmd_vel_nav 一条都不发（不与 move_base 抢通道）",
    len(n0.cmd_pub.msgs) == 0)

# 2) 收到 start -> ACTIVE
n0._command_cb(start_cmd(["refrigerator"]))
chk("收到 start 命令后进入 ACTIVE", n0.active is True)

# ----------------------------------------------------------------------------
# 3) 目标正对 + 激光0.30m 连续 M 帧 -> DOCKED/done/success，最后零速
# ----------------------------------------------------------------------------
n1 = fresh_node()
n1._command_cb(start_cmd(["refrigerator"]))
n1.cmd_pub.msgs.clear()
n1.status_pub.msgs.clear()
for _ in range(5):
    step(n1, yolo_msg(cx=320.0), scan_msg(0.30), dt=0.2)

statuses = [json.loads(m.data) for m in n1.status_pub.msgs]
docked = [s for s in statuses if s["state"] == "DOCKED"]
chk("连续 M 帧居中+0.30m 后出现 DOCKED 状态", len(docked) > 0)
chk("DOCKED 时 done=true 且 success=true",
    len(docked) > 0 and docked[-1]["done"] is True and docked[-1]["success"] is True)
chk("DOCKED 后节点自动回到 IDLE", n1.active is False)
last_twist = n1.cmd_pub.msgs[-1]
chk("最后一次 /cmd_vel_nav 为零速（vx=0,wz=0）",
    abs(last_twist.linear.x) < 1e-9 and abs(last_twist.angular.z) < 1e-9)

# ----------------------------------------------------------------------------
# 4) 目标偏左 -> wz>0；目标偏右 -> wz<0（符号正确，把目标摆回中心）
# ----------------------------------------------------------------------------
n2 = fresh_node()
n2._command_cb(start_cmd(["refrigerator"]))
n2.cmd_pub.msgs.clear()
# 目标在图像左侧（cx=100）-> bearing>0（左正）-> 应左转 wz>0
step(n2, yolo_msg(cx=100.0), scan_msg(2.0))
wz_left = n2.cmd_pub.msgs[-1].angular.z
vx_left = n2.cmd_pub.msgs[-1].linear.x
chk("目标偏左 -> wz>0（原地左转把目标摆回车头）", wz_left > 1e-6)
chk("偏左超出可前进角 -> 只转不进（vx≈0）", abs(vx_left) < 1e-9)
# 目标在图像右侧（cx=540）-> bearing<0 -> 应右转 wz<0
step(n2, yolo_msg(cx=540.0), scan_msg(2.0))
wz_right = n2.cmd_pub.msgs[-1].angular.z
chk("目标偏右 -> wz<0（原地右转把目标摆回车头）", wz_right < -1e-6)

# ----------------------------------------------------------------------------
# 5) 无目标 + 正前方激光过近 -> ABORT、零速
# ----------------------------------------------------------------------------
n3 = fresh_node()
n3._command_cb(start_cmd(["refrigerator"]))
n3.cmd_pub.msgs.clear()
n3.status_pub.msgs.clear()
step(n3, yolo_empty(), scan_msg(0.15))   # 0.15 < hard_stop_dist 0.18
s3 = last_status(n3)
chk("无目标+正前方0.15m -> 终态 ABORT", s3["state"] == "ABORT")
chk("ABORT 为失败 success=false", s3["success"] is False)
chk("ABORT 后节点回到 IDLE", n3.active is False)
t3 = n3.cmd_pub.msgs[-1]
chk("ABORT 时 /cmd_vel_nav 为零速（不盲顶）",
    abs(t3.linear.x) < 1e-9 and abs(t3.angular.z) < 1e-9)

# ----------------------------------------------------------------------------
# 6) cancel -> IDLE、不再发速度
# ----------------------------------------------------------------------------
n4 = fresh_node()
n4._command_cb(start_cmd(["refrigerator"]))
n4.cmd_pub.msgs.clear()
step(n4, yolo_msg(cx=100.0), scan_msg(2.0))   # ACTIVE 时确实在发非零转向
chk("cancel 前 ACTIVE 正在发非零速度", n4.cmd_pub.msgs[-1].angular.z > 1e-6)
before = len(n4.cmd_pub.msgs)
n4._command_cb(cancel_cmd())
chk("收到 cancel 后回到 IDLE", n4.active is False)
chk("cancel 时补发且仅补发一帧零速",
    len(n4.cmd_pub.msgs) == before + 1 and
    abs(n4.cmd_pub.msgs[-1].linear.x) < 1e-9 and
    abs(n4.cmd_pub.msgs[-1].angular.z) < 1e-9)
step(n4)
step(n4)
chk("IDLE 后继续 tick 也不再发任何 /cmd_vel_nav",
    len(n4.cmd_pub.msgs) == before + 1)

# ----------------------------------------------------------------------------
# 7) 无目标且无激光 -> distance=None、不报错、仍在搜索态
# ----------------------------------------------------------------------------
n5 = fresh_node()
n5._command_cb(start_cmd(["refrigerator"]))
n5.status_pub.msgs.clear()
step(n5, yolo_empty(), scan=None)   # 故意不注入 /scan
s5 = last_status(n5)
chk("无目标时 status.distance 解析为 None（不报错）", s5["distance"] is None)
chk("无目标+无激光回波时仍在 SEARCH（未误判终态）", s5["state"] == "SEARCH")
chk("该帧未发非零前进速度（只原地搜索）", n5.cmd_pub.msgs[-1].linear.x < 1e-9)

# ----------------------------------------------------------------------------
# v10.7.0 采集新鲜度和去重回归：时钟、消息和发布器均为离线桩。
# ----------------------------------------------------------------------------
def captured_yolo(frame_id, generation=1, session='detector-A', age=0.0,
                  stamp=None, target_id=None):
    data = json.loads(yolo_msg().data)
    data.update(frame_id=frame_id, model_generation=generation,
                publisher_session=session, capture_age_sec=age,
                capture_stamp=_Clock.t if stamp is None else stamp)
    if target_id is not None:
        data['detections'][0]['target_id'] = target_id
    return types.SimpleNamespace(data=json.dumps(data))


def stamped_scan(dist=0.30, stamp=None):
    msg = scan_msg(dist)
    msg.header = types.SimpleNamespace(stamp=_Clock(_Clock.t if stamp is None else stamp), seq=1)
    return msg


def new_active():
    node = fresh_node()
    node._command_cb(start_cmd(['refrigerator']))
    return node


def zero_twist(node):
    msg = node.cmd_pub.msgs[-1]
    return msg.linear.x == 0.0 and msg.angular.z == 0.0


# 8) 旧消息兼容，但控制定时器不能把单次接收扩成三帧。
n6 = new_active()
step(n6, yolo_msg(), scan_msg(), dt=0.02)
for _ in range(10):
    step(n6, dt=0.04)
s6 = last_status(n6)
chk('旧消息一次接收只确认一次，定时器不伪造帧',
    s6['confirm_count'] == 1 and not s6['done'] and zero_twist(n6))
chk('重复缓存不会增长确认持续时间', s6['confirmation_duration'] == 0.0)
step(n6, dt=0.7)
chk('scan停流后距离为None、确认清零且零速',
    last_status(n6)['distance'] is None and last_status(n6)['confirm_count'] == 0 and zero_twist(n6))
step(n6, dt=1.1)
chk('视觉/scan停流最终ABORT且不成功',
    last_status(n6)['state'] == 'ABORT' and not last_status(n6)['success'] and zero_twist(n6))

# 9) 检测重复 ID 不刷新接收时刻，也不能借新扫描重复确认。
n7 = new_active()
step(n7, captured_yolo(1), stamped_scan(), dt=0.05)
_Clock.t += 0.2
step(n7, captured_yolo(2), stamped_scan(), dt=0.0)
received7 = n7._observation_received
for _ in range(4):
    _Clock.t += 0.15
    step(n7, captured_yolo(2), stamped_scan(), dt=0.0)
s7 = last_status(n7)
chk('相同视觉ID加新scan不能计第三帧', s7['confirm_count'] == 2 and not s7['done'])
chk('重复检测ID不刷新新鲜度，重复帧短时零速hold',
    n7._observation_received == received7 and zero_twist(n7))
_Clock.t += 0.65
step(n7, captured_yolo(2), stamped_scan(), dt=0.0)
chk('重复ID持续发布仍会过期，seen真实为false且确认清零',
    not last_status(n7)['seen'] and last_status(n7)['confirm_count'] == 0 and zero_twist(n7))

# 10) 接收瞬间已经过期，不能用接收时间洗白。
n8 = new_active()
step(n8, captured_yolo(1, age=2.0), stamped_scan(), dt=0.0)
chk('capture_age_sec已过期立即拒绝，不启动确认或运动',
    not last_status(n8)['seen'] and last_status(n8)['confirm_count'] == 0 and zero_twist(n8))
step(n8, captured_yolo(1, age=0.0), stamped_scan(), dt=0.0)
chk('过期帧ID重发并篡改age也不能复活', not last_status(n8)['seen'] and zero_twist(n8))
step(n8, captured_yolo(2, stamp=_Clock.t - 2.0), stamped_scan(), dt=0.0)
chk('原始capture_stamp已过期，即使声明age=0也拒绝', not last_status(n8)['seen'] and zero_twist(n8))

# 11) 激光身份与采集时间必须新鲜。
n9 = new_active()
scan9 = stamped_scan()
step(n9, captured_yolo(1), scan9, dt=0.0)
received9 = n9._scan_received
_Clock.t += 0.2
step(n9, captured_yolo(2), scan9, dt=0.0)
chk('重复scan ID不刷新scan接收时间，不增加确认',
    n9._scan_received == received9 and last_status(n9)['confirm_count'] == 1 and zero_twist(n9))
_Clock.t += 0.5
step(n9, captured_yolo(3), scan9, dt=0.0)
chk('重复scan最终过期，不能被新视觉批准成功',
    last_status(n9)['distance'] is None and last_status(n9)['confirm_count'] == 0 and zero_twist(n9))
n10 = new_active()
step(n10, captured_yolo(1), stamped_scan(stamp=_Clock.t - 1.0), dt=0.0)
chk('采集已过期scan在到达窗口也立即拒绝',
    last_status(n10)['distance'] is None and not last_status(n10)['success'] and zero_twist(n10))

# 12) 真正低频检测必须等三个采集帧，不能让30Hz计时器填充。
n11 = new_active()
step(n11, captured_yolo(1), stamped_scan(), dt=0.0)
for _ in range(3):
    step(n11, dt=0.1)
_Clock.t += 0.5
step(n11, captured_yolo(2), stamped_scan(), dt=0.0)
chk('0.8秒两次实际采集仍非成功',
    last_status(n11)['confirm_count'] == 2 and not last_status(n11)['done'])
for _ in range(3):
    step(n11, dt=0.1)
_Clock.t += 0.5
step(n11, captured_yolo(3), stamped_scan(), dt=0.0)
chk('低频三个真实采集帧通过时间和帧数双门限',
    last_status(n11)['success'] and abs(last_status(n11)['confirmation_duration'] - 1.6) < 1e-9)

# 13) 模型代次和发布会话组成身份，重新编号不会被误认为老缓存。
n12 = new_active()
step(n12, captured_yolo(10), stamped_scan(), dt=0.0)
_Clock.t += 0.2
step(n12, captured_yolo(1, generation=2), stamped_scan(), dt=0.0)
chk('新model_generation允许新的frame_id序列', last_status(n12)['confirm_count'] == 2)
_Clock.t += 0.2
step(n12, captured_yolo(1, generation=2, session='detector-B'), stamped_scan(), dt=0.0)
chk('新publisher_session的frame_id不会与旧会话碰撞', last_status(n12)['success'])

# 14) 目标身份变化及乱序消息。
n13 = new_active()
step(n13, captured_yolo(1, target_id='A'), stamped_scan(), dt=0.0)
_Clock.t += 0.2
step(n13, captured_yolo(2, target_id='A'), stamped_scan(), dt=0.0)
_Clock.t += 0.2
step(n13, captured_yolo(3, target_id='B'), stamped_scan(), dt=0.0)
chk('target_id切换打断连续确认',
    last_status(n13)['confirm_count'] == 1 and last_status(n13)['confirmation_duration'] == 0.0)
received13 = n13._observation_received
_Clock.t += 0.1
step(n13, captured_yolo(1, target_id='A'), stamped_scan(), dt=0.0)
chk('乱序frame_id不刷新缓存、不跨目标累计确认',
    n13._observation_received == received13 and last_status(n13)['confirm_count'] == 1 and zero_twist(n13))

# 15) 非有限几何输入必须诚实失败，发布JSON不含NaN。
n14 = new_active()
bad14 = json.loads(captured_yolo(1).data)
bad14['detections'][0]['bbox'][0] = float('nan')
step(n14, types.SimpleNamespace(data=json.dumps(bad14)), stamped_scan(), dt=0.0)
chk('NaN bbox导致零速ABORT，不传播NaN速度',
    last_status(n14)['state'] == 'ABORT' and not last_status(n14)['success'] and zero_twist(n14))
chk('失败状态JSON几何值被清理为null',
    last_status(n14)['bearing'] is None and last_status(n14)['distance'] is None)

# 16) ROS采集时钟暂停时，单调时间仍使缓存过期。
n15 = new_active()
step(n15, captured_yolo(1), stamped_scan(), dt=0.0)
frozen_ros = _Clock.t
rospy.Time = types.SimpleNamespace(now=lambda: _Clock(frozen_ros))
try:
    step(n15, dt=1.3)
    chk('ROS时钟停止不冻结新鲜度判定',
        not last_status(n15)['seen'] and last_status(n15)['confirm_count'] == 0 and zero_twist(n15))
    step(n15, dt=0.8)
    chk('ROS时钟停止不阻止单调时间超时ABORT', last_status(n15)['state'] == 'ABORT')
finally:
    rospy.Time = _Clock

# 17) 节点近距丢框只能等，不能凭激光成功或蠕行。
n16 = new_active()
full16 = json.loads(captured_yolo(1).data)
full16['detections'][0]['bbox'] = [0, 0, 640, 480]
step(n16, types.SimpleNamespace(data=json.dumps(full16)), stamped_scan(0.5), dt=0.0)
_Clock.t += 0.1
empty16 = json.loads(captured_yolo(2).data)
empty16['detections'] = []
step(n16, types.SimpleNamespace(data=json.dumps(empty16)), stamped_scan(0.3), dt=0.0)
chk('节点丢框记忆真实seen=false、零速、不确认成功',
    last_status(n16)['near_memory'] and not last_status(n16)['seen'] and
    last_status(n16)['confirm_count'] == 0 and not last_status(n16)['success'] and zero_twist(n16))

# 18) 非有限采集元数据及非法新任务也必须零速失败。
for field in ('capture_stamp', 'capture_age_sec', 'frame_width'):
    node18 = new_active()
    data18 = json.loads(captured_yolo(1).data)
    data18[field] = float('nan')
    step(node18, types.SimpleNamespace(data=json.dumps(data18)), stamped_scan(), dt=0.0)
    chk('非有限检测元数据%s导致零速ABORT' % field,
        last_status(node18)['state'] == 'ABORT' and not last_status(node18)['success'] and zero_twist(node18))
for field in ('stamp', 'angle_min', 'angle_increment'):
    node18 = new_active()
    scan18 = stamped_scan(stamp=float('nan')) if field == 'stamp' else stamped_scan()
    if field != 'stamp':
        setattr(scan18, field, float('nan'))
    step(node18, captured_yolo(1), scan18, dt=0.0)
    chk('非有限scan字段%s导致零速ABORT' % field,
        last_status(node18)['state'] == 'ABORT' and not last_status(node18)['success'] and zero_twist(node18))
node18 = new_active()
step(node18, yolo_msg(cx=100), scan_msg(2.0), dt=0.0)
node18._command_cb(start_cmd(['refrigerator'], stop=float('nan')))
chk('非有限start参数立即中止旧运动并零速ABORT',
    last_status(node18)['state'] == 'ABORT' and not node18.active and zero_twist(node18))

print("\n==== %d/%d 通过 ====" % (passed, total))
sys.exit(0 if passed == total else 1)
