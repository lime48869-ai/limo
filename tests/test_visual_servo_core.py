# -*- coding: utf-8 -*-
"""v10.6 单测：视觉伺服对接纯逻辑核心 visual_servo_core.VisualServoCore
（无需 roscore/硬件/ROS，纯标准库；离线运行 python3 tests/test_visual_servo_core.py）

覆盖：
  几何/取距：bbox 偏移->bearing、激光在 bearing 方向取中位、越界/无回波返回 None；
  状态机：
    1) 目标正对正前方2m -> 前进到0.3m 必然 DOCKED（闭环仿真：vx 缩短距离、wz 减小 bearing）
    2) 目标在左侧0.5rad -> 先 ALIGN(只转不进) 对正，再 APPROACH，最终 DOCKED
    3) 已居中且激光在到达带 -> 连续 M 帧 DOCKED，零速
    4) 目标持续丢失 -> 先 SEARCH 摆动(只转不进)，连续 N 帧后 ABORT(lost)，且零速
    5) 短暂丢失后重新出现 -> 不 ABORT，能继续对接成功（搜索防抖）
    6) 没看到目标但正前方激光<硬停距离 -> 安全 ABORT，不盲顶
    7) 超时 -> 诚实 ABORT(timeout)
    8) 看到目标但 bearing 方向无激光 -> 零速等待，绝不盲行或谎报到达
    9) DOCKED/ABORT 终态 vx=wz=0（安全）
   10) 目标检测挑选：同框多个目标取最靠近图像中心者；label 大小写/别名匹配
   11) 全程速度不超安全闸 nav 上限(vx<=0.20, wz<=0.60)，APPROACH 不后退
"""
import os
import sys
import math
import importlib.util

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "visual_servo_core", os.path.join(_HERE, "..", "src", "visual_servo_core.py"))
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)

VisualServoCore = core.VisualServoCore
ServoConfig = core.ServoConfig
STATE_SEARCH, STATE_ALIGN, STATE_APPROACH = core.STATE_SEARCH, core.STATE_ALIGN, core.STATE_APPROACH
STATE_DOCKED, STATE_ABORT = core.STATE_DOCKED, core.STATE_ABORT

passed = 0
total = 0


def chk(name, cond):
    global passed, total
    total += 1
    print("[%s] %s" % ("PASS" if cond else "FAIL", name))
    if cond:
        passed += 1


# ============================================================
# 几何 / 取距纯函数
# ============================================================
# 1) bbox 中心 -> bearing：中心为0，目标在图像左侧 -> bearing>0（左正，wz>0 左转靠近它）
#    v10.6.3：这三条断言本来就是【正确口径】，v10.6.2 及以前 bbox_offset_to_bearing
#    多取了一个负号，导致实车"转向与目标方位相反、越转越偏"（左右摇摆）。
#    实车证据见 00_bridge_20261015_154316.log：wz 与 bearing 同号但 |bearing| 反而增大。
b0 = core.bbox_offset_to_bearing(0.0, math.radians(70))
chk("框中心 offset=0 -> bearing=0", abs(b0) < 1e-9)
b_left = core.bbox_offset_to_bearing(-0.25, math.radians(70))
chk("目标在图像左侧 -> bearing>0（左正，转而向它）", b_left > 0)
b_right = core.bbox_offset_to_bearing(0.25, math.radians(70))
chk("目标在图像右侧 -> bearing<0（右负，转而向它）", b_right < 0)
# offset∈[-0.5,0.5]：边缘 offset=±0.5 映射到 HFOV/2=35°；offset=±0.25 映射到 17.5°
b_edge = core.bbox_offset_to_bearing(0.5, math.radians(70))
chk("offset=±0.25 -> bearing 17.5°", abs(abs(b_left) - math.radians(17.5)) < 1e-6)
chk("图像边缘 offset=±0.5 -> bearing≈HFOV/2=35°", abs(abs(b_edge) - math.radians(35)) < 1e-6)

# 2) 激光在 bearing 方向取中位
# 构造 -90..90 每1°一束，正前方0°附近距离 0.30
n = 181
amin, inc = -math.pi / 2, math.radians(1.0)
ranges = [5.0] * n
for i in range(n):
    a = amin + i * inc
    if abs(a - 0.0) <= math.radians(8):
        ranges[i] = 0.30
d_center = core.laser_distance_at_bearing(amin, inc, ranges, 0.0, math.radians(8), 0.05, 6.0)
chk("正前方 bearing=0° 激光取到 0.30m", d_center is not None and abs(d_center - 0.30) < 1e-6)
# 左侧 30° 放 0.8m
for i in range(n):
    a = amin + i * inc
    if abs(a - math.radians(30)) <= math.radians(5):
        ranges[i] = 0.80
d_left = core.laser_distance_at_bearing(amin, inc, ranges, math.radians(30), math.radians(5), 0.05, 6.0)
chk("左前方 bearing=30° 激光取到 0.80m", d_left is not None and abs(d_left - 0.80) < 1e-6)
# bearing 超出前向180°雷达（后方）-> None
chk("后方 bearing=150° 超出雷达范围 -> None",
    core.laser_distance_at_bearing(amin, inc, ranges, math.radians(150), math.radians(5), 0.05, 6.0) is None)
# 空/无有效回波
chk("空 ranges -> None", core.laser_distance_at_bearing(amin, inc, [], 0.0, 0.1) is None)
ranges_inf = [float('nan')] * n
chk("全是无效回波 -> None",
    core.laser_distance_at_bearing(amin, inc, ranges_inf, 0.0, math.radians(8), 0.05, 6.0) is None)


# ============================================================
# 闭环仿真器：按决策的 vx/wz 更新目标相对位姿（模拟差速底盘趋近）
# ============================================================
def closed_loop(start_bearing, start_dist, *, lose_after=None, never_laser=False,
                cfg=None, max_steps=400, dt=0.1, sight_fov=None):
    """返回 (final_decision, trace)。
    视觉：目标在相机视野(sight_fov)内才 seen；wz 为正(车左转)时目标 bearing 减小。
    距离：vx 前进时车与目标距离减小；目标在正前方小角内才前进有效。
    """
    c = cfg or ServoConfig()
    if sight_fov is None:
        sight_fov = math.radians(35)
    vs = VisualServoCore(c)
    vs.reset(now=0.0)
    bearing = float(start_bearing)
    dist = float(start_dist)
    trace = []
    seen_frames = 0
    for k in range(max_steps):
        now = k * dt
        seen = abs(bearing) <= sight_fov
        if lose_after is not None and seen_frames > lose_after:
            seen = False
        if seen:
            seen_frames += 1
        # 激光仅在目标大致在前方且在雷达±90°时给距离
        if never_laser or abs(bearing) > math.radians(80):
            ld = None
        else:
            ld = dist
        d = vs.observe(seen, bearing if seen else None, ld if seen else None, now=now)
        trace.append((d.state, d.vx, d.wz, bearing, dist))
        if d.done:
            return d, trace
        # 一阶运动模型：车按 wz 左转 -> bearing 减小；按 vx 前进且目标在前方 -> 距离减小
        bearing -= d.wz * dt
        # 把 bearing 归一到 [-pi,pi]
        bearing = (bearing + math.pi) % (2 * math.pi) - math.pi
        if abs(bearing) < math.radians(20) and d.vx > 0:
            dist -= d.vx * dt
        if dist < 0.05:
            dist = 0.05
    return d, trace


# 3) 目标正对、前方2m -> 必然 DOCKED
d1, tr1 = closed_loop(0.0, 2.0)
states1 = {t[0] for t in tr1}
chk("正对2m 闭环最终 DOCKED", d1.state == STATE_DOCKED and d1.success)
chk("正对2m 停靠距离落在[0.24,0.42]m", d1.distance is not None and 0.24 <= d1.distance <= 0.42)
chk("正对2m 过程包含 APPROACH", STATE_APPROACH in states1)

# 4) 目标在左侧 0.5rad -> 先 ALIGN 再 APPROACH，最终 DOCKED
d2, tr2 = closed_loop(0.5, 1.5)
align_before_approach = True
seen_approach = False
for st, vx, wz, b, ds in tr2:
    if st == STATE_ALIGN:
        if seen_approach:
            align_before_approach = False
        # ALIGN 阶段只转不进
        if abs(vx) > 1e-9:
            align_before_approach = False
    if st == STATE_APPROACH:
        seen_approach = True
chk("偏左0.5rad 先出现 ALIGN 且 ALIGN 只转不进", any(t[0] == STATE_ALIGN for t in tr2) and align_before_approach)
chk("偏左0.5rad 最终 DOCKED", d2.state == STATE_DOCKED and d2.success)
chk("偏左0.5rad 停靠距离在到达带", d2.distance is not None and 0.24 <= d2.distance <= 0.42)

# 5) 已居中 + 激光到达带：连续 M 帧 DOCKED
cfg5 = ServoConfig(confirm_frames=3)
vs5 = VisualServoCore(cfg5); vs5.reset(0.0)
ds = []
for k in range(5):
    ds.append(vs5.observe(True, 0.0, 0.30, now=k * 0.1))
chk("连续居中+0.30m 满足0.4秒后第5帧 DOCKED", ds[4].state == STATE_DOCKED and ds[4].success)
chk("DOCKED 时零速", ds[4].vx == 0.0 and ds[4].wz == 0.0)
chk("即使3帧也不能绕过最短确认时间", all(not d.done for d in ds[:4]))

# 6) 持续丢失 -> SEARCH 摆动只转不进 -> 耐性耗尽后 ABORT(lost)
#    v10.8.10：改为两级门限——loss_frames 只做"进入搜索"的观察点，
#    真正 ABORT 用 loss_frames_patience（默认 40 帧），因为 YOLO 在 Jetson 上
#    偶发漏检很常见，旧实现 10 帧(≈1s)就放弃，实车表现为"看到一次就报丢失"。
cfg6 = ServoConfig(loss_frames=8, loss_frames_patience=8)
vs6 = VisualServoCore(cfg6); vs6.reset(0.0)
out6 = []
for k in range(12):
    out6.append(vs6.observe(False, None, None, now=k * 0.1))
search_only_turn = all((not t.done) and abs(t.vx) < 1e-9 and abs(t.wz) > 0 for t in out6[:7])
chk("丢失初期 SEARCH 只转不进（不平移）", search_only_turn)
chk("连续丢失>=耐性帧 -> ABORT(lost)", out6[7].state == STATE_ABORT and not out6[7].success)
chk("ABORT(lost) 原因为'丢失'且零速", "丢失" in out6[7].reason and out6[7].vx == 0 and out6[7].wz == 0)

# 6b) 新耐性语义：默认配置下，丢 10 帧【不再】ABORT，而是继续搜索等待重捕
cfg6b = ServoConfig()
vs6b = VisualServoCore(cfg6b); vs6b.reset(0.0)
_aborted_early = False
for k in range(cfg6b.loss_frames + 2):
    _d = vs6b.observe(False, None, None, now=k * 0.1)
    if _d.done:
        _aborted_early = True
chk("6b) 默认配置下丢 10+ 帧不再立即 ABORT（仍在搜索重捕）", not _aborted_early)

# 6c) v10.8.10 核心修复：丢框后的搜索必须【朝目标最后出现的那一侧】转。
#     实车 00_bridge_20261018_203534.log：冰箱在 bearing=-23°(右)，车看到一次后丢框，
#     旧实现固定先向左(_search_dir=1.0) 搜索 -> 背离目标 -> 1 秒后 ABORT。
#     bearing 左正右负、wz>0 左转，故"朝目标转"= sign(wz)==sign(bearing)。
for _b_deg, _want in ((math.radians(-23.0), -1.0), (math.radians(18.0), 1.0)):
    _c6 = ServoConfig()
    _v6 = VisualServoCore(_c6); _v6.reset(0.0)
    # 先看到一次（建立方位记忆），随后持续丢框
    _v6.observe(True, _b_deg, 1.0, now=0.0, fill_x=0.2)
    _d6 = _v6.observe(False, None, None, now=0.1)
    _dir_ok = (abs(_d6.wz) > 1e-9) and ((_d6.wz > 0) == (_want > 0))
    chk("6c) 丢框后朝目标一侧转(bearing=%+.0f° -> wz符号%+d)"
        % (math.degrees(_b_deg), int(_want)), _dir_ok)

# 6d) 从未看到过目标时，仍应有确定的搜索方向（默认向左），不能 wz=0 卡死
_c6d = ServoConfig()
_v6d = VisualServoCore(_c6d); _v6d.reset(0.0)
_d6d = _v6d.observe(False, None, None, now=0.1)
chk("6d) 从未见目标 -> 搜索方向确定且非零(不卡死)", abs(_d6d.wz) > 1e-9)

# 6e) v10.7：stale 兼容参数改为完全零速等待，不能沿冻结方位转向。
_c6e = ServoConfig()
_v6e = VisualServoCore(_c6e); _v6e.reset(0.0)
_bg = math.radians(32.0)
_fresh = _v6e.observe(True, _bg, 0.8, now=0.0, fill_x=0.07)
_st1 = _v6e.observe(True, _bg, 0.8, now=0.1, fill_x=0.07, stale=True)
chk("6e) 新鲜帧按 kp*bearing 全速转向(基线)", abs(_fresh.wz - 0.60) < 1e-6)
chk("6e) stale 帧零转向且确认清零（防转过头）",
    _st1.wz == 0.0 and _st1.confirm_count == 0)
chk("6e) stale 帧转向严格小于新鲜帧",
    abs(_st1.wz) < abs(_fresh.wz))
chk("6e) stale 帧不前进(vx=0)", _st1.vx == 0.0)
chk("6e) stale 帧不被计为丢失", _st1.loss_count == 0)

# 6f) 连续 stale 超过 stale_max_seconds -> 零速 ABORT，不能沿旧图搜索
_c6f = ServoConfig()
_v6f = VisualServoCore(_c6f); _v6f.reset(0.0)
_v6f.observe(True, _bg, 0.8, now=0.0, fill_x=0.07)
_t = 0.1
_last = None
for _ in range(int((_c6f.stale_max_seconds + 0.5) / 0.1)):
    _t += 0.1
    _last = _v6f.observe(True, _bg, 0.8, now=_t, fill_x=0.07, stale=True)
chk("6f) 连续 stale 超时 -> 零速 ABORT（不按冻结方位搜索）",
    _last is not None and _last.state == STATE_ABORT and _last.vx == 0 and _last.wz == 0)

# 7) 短暂丢失后重现 -> 不 ABORT，能对接成功
cfg7 = ServoConfig(loss_frames=10)
c = cfg7
sight = math.radians(35)
vs7 = VisualServoCore(c); vs7.reset(0.0)
bearing, dist = 0.0, 1.2
ok7 = None
for k in range(300):
    now = k * 0.1
    # 第 20~25 帧人为丢失 5 帧（小于 loss_frames=10）
    seen = not (20 <= k <= 24)
    ld = dist if seen else None
    dd = vs7.observe(seen, bearing if seen else None, ld, now=now)
    if dd.done:
        ok7 = dd
        break
    bearing -= dd.wz * 0.1
    bearing = (bearing + math.pi) % (2 * math.pi) - math.pi
    if abs(bearing) < math.radians(20) and dd.vx > 0:
        dist -= dd.vx * 0.1
chk("短暂丢失(5帧<N=10)后重新出现仍能 DOCKED", ok7 is not None and ok7.state == STATE_DOCKED)

# 8) 没看到目标但正前方过近 -> 安全 ABORT
vs8 = VisualServoCore(ServoConfig()); vs8.reset(0.0)
d8 = vs8.observe(False, None, 0.15, now=0.0)
chk("无目标+正前方0.15m -> 安全 ABORT 不盲顶", d8.state == STATE_ABORT and d8.vx == 0.0 and d8.wz == 0.0)

# 9) 超时 -> ABORT(timeout)
cfg9 = ServoConfig(max_seconds=1.0, loss_frames=100000)
vs9 = VisualServoCore(cfg9); vs9.reset(0.0)
# 一直看不到目标，时间推到超过 max_seconds
d9 = vs9.observe(False, None, None, now=2.0)
chk("超过 max_seconds -> 诚实 ABORT(timeout)", d9.state == STATE_ABORT and "超时" in d9.reason)

# 10) 看到目标但该方向无激光 -> 零速等待，不谎报到达
cfg10 = ServoConfig(confirm_frames=3)
vs10 = VisualServoCore(cfg10); vs10.reset(0.0)
d10 = vs10.observe(True, 0.0, None, now=0.0)
chk("看到目标但无激光回波 -> APPROACH 且完全零速",
    d10.state == STATE_APPROACH and d10.vx == 0.0 and d10.wz == 0.0)
chk("无激光距离绝不 DOCKED（连续多帧也不终态）",
    all(vs10.observe(True, 0.0, None, now=0.1 * (i + 1)).state != STATE_DOCKED for i in range(5)))

# 11) 目标检测挑选：多目标取最靠近中心者；大小写
dets = [
    {"label": "chair", "confidence": 0.9, "bbox": [10, 10, 60, 200]},        # 很靠左
    {"label": "Refrigerator", "confidence": 0.8, "bbox": [300, 100, 380, 400]},  # 接近中心
    {"label": "refrigerator", "confidence": 0.95, "bbox": [560, 100, 630, 400]},  # 很靠右
]
seen, br, chosen = core.target_bearing_from_detections(dets, ["refrigerator", "fridge"], 640.0, math.radians(70))
chk("同框多个目标选最靠近中心的冰箱", seen and chosen is not None and chosen["confidence"] == 0.8)
chk("最接近中心目标 |bearing| 很小", abs(br) < math.radians(5))
seen2, _, _ = core.target_bearing_from_detections([{"label": "couch", "bbox": [0, 0, 10, 10]}], ["refrigerator"], 640.0, math.radians(70))
chk("无目标类 -> seen=False", not seen2)

# 12) 全程速度安全红线
def speed_check(trace):
    for st, vx, wz, b, ds in trace:
        if vx > 0.20 + 1e-9 or abs(wz) > 0.60 + 1e-9 or vx < -1e-9:
            return False
    return True
chk("正对闭环速度不越红线且不后退", speed_check(tr1))
chk("偏左闭环速度不越红线且不后退", speed_check(tr2))

# 13) 距离环最终能逼近 0.3m：从0.55m（near 区）也能 DOCKED 且不再过头
d13, _ = closed_loop(0.0, 0.55)
chk("从0.55m near 区也能 DOCKED", d13.state == STATE_DOCKED and d13.distance >= 0.24)

# ============================================================
# 近距视觉记忆：0.3m 时大目标占满画面、YOLO 丢框的兜底
# ============================================================
# 14) 近距记忆后丢框，即使激光0.30m也只能短时零速等待，不能成功
cfg14 = ServoConfig(confirm_frames=3)
vs14 = VisualServoCore(cfg14); vs14.reset(0.0)
r0 = vs14.observe(True, 0.0, 0.55, now=0.0, fill_x=0.85)   # 框占满，先在 0.55m
chk("近距框占满画面建立 near_memory", r0.near_memory is True)
# 之后丢框（seen=False），但激光在到达带
out14 = []
for k in range(1, 6):
    out14.append(vs14.observe(False, None, 0.30, now=0.1 * k))
d14 = out14[2]
chk("近距丢框但激光0.30m：不批准成功且确认清零",
    all(not d.success and not d.seen and d.confirm_count == 0 for d in out14))
chk("近距丢框锚定期间不转向(wz=0)、不平移", abs(d14.wz) < 1e-9 and abs(d14.vx) < 1e-9)

# 15) 建立记忆后丢框、且无激光回波 -> 原地保持不转向；连续 N 帧仍无激光 -> 诚实 ABORT，绝不谎报
cfg15 = ServoConfig(confirm_frames=3, loss_frames=6)
vs15 = VisualServoCore(cfg15); vs15.reset(0.0)
vs15.observe(True, 0.0, 0.50, now=0.0, fill_x=0.9)
hold = vs15.observe(False, None, None, now=0.1)
chk("近距丢框且无激光：原地保持不转向", hold.state == STATE_APPROACH and abs(hold.wz) < 1e-9)
last = hold
for k in range(2, 9):
    last = vs15.observe(False, None, None, now=0.1 * k)
chk("近距丢框且一直无激光：连续 N 帧诚实 ABORT（不谎报到达）",
    last.state == STATE_ABORT and not last.success and "丢失" in last.reason)

# 16) 建立记忆后丢框、激光稍远(0.50m) -> 零速等待、不转向
cfg16 = ServoConfig(loss_frames=10)
vs16 = VisualServoCore(cfg16); vs16.reset(0.0)
vs16.observe(True, 0.0, 0.50, now=0.0, fill_x=0.9)
cr = vs16.observe(False, None, 0.50, now=0.1)
chk("近距丢框但激光0.50m：零速等待，不盲行", cr.state == STATE_APPROACH and cr.vx == 0 and cr.wz == 0)

# 17) 未建立近距记忆时，丢框仍按 SEARCH 摆动（不能误触发近距记忆）
cfg17 = ServoConfig(loss_frames=20)
vs17 = VisualServoCore(cfg17); vs17.reset(0.0)
# 目标在远处(2m)、框不占满，且没到 near_distance -> 不建立记忆
r17 = vs17.observe(True, 0.0, 2.0, now=0.0, fill_x=0.2)
s17 = vs17.observe(False, None, None, now=0.1)
chk("远处未建立近距记忆：丢框走 SEARCH 摆动", r17.near_memory is False and s17.state == STATE_SEARCH and abs(s17.wz) > 0)

# 18) fill_x 比例纯函数
chk("满宽框 fill_x=1.0", abs(core.bbox_fill_ratio([0, 0, 640, 480], 640) - 1.0) < 1e-9)
chk("半宽框 fill_x=0.5", abs(core.bbox_fill_ratio([160, 0, 480, 480], 640) - 0.5) < 1e-9)
chk("非法框 fill_x=0", core.bbox_fill_ratio(None, 640) == 0.0)

# 19) 闭环：0.5m后持续丢框，必须停止并失败，不能凭记忆继续前进或成功
cfg19 = ServoConfig(confirm_frames=3)
sight19 = math.radians(35)
vs19 = VisualServoCore(cfg19); vs19.reset(0.0)
bearing, dist = 0.0, 2.0
ok19 = None
for k in range(300):
    now = k * 0.1
    # 距离 <=0.5m 后大目标占满画面，YOLO 丢框
    seen = dist > 0.50
    fill = 0.9 if (seen and dist <= 0.8) else 0.2
    ld = dist if seen else (dist if dist > 0.18 else None)
    # 丢框时仍把激光按正前方给（车已正对），这正是近距记忆场景
    dd = vs19.observe(seen, bearing if seen else None, dist, now=now, fill_x=fill)
    if dd.done:
        ok19 = dd
        break
    bearing -= dd.wz * 0.1
    bearing = (bearing + math.pi) % (2 * math.pi) - math.pi
    if abs(bearing) < math.radians(20) and dd.vx > 0:
        dist -= dd.vx * 0.1
chk("近距持续丢框闭环诚实 ABORT", ok19 is not None and ok19.state == STATE_ABORT and not ok19.success)
if ok19 is not None:
    chk("近距持续丢框停止在丢框距离，不盲行到窗口", ok19.distance is not None and 0.48 <= ok19.distance <= 0.50)

print("\n==== %d/%d 通过 ====" % (passed, total))
sys.exit(0 if passed == total else 1)
