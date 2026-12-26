# -*- coding: utf-8 -*-
"""v10.3 单测：simple_tf 纯Py3 TF 树与四元数数学。

离线运行（无 roscore/硬件）：simple_tf 在无 ROS 时自动降级，仍可加载 TFGraph 与数学函数。
喂入构造好的 TF 边，验证任意两帧变换（这是 py3 节点能拿到 map→base_link 的关键）：
  1) 四元数单位元 / yaw 构造；
  2) 平移链复合、变换求逆；
  3) 链式 map→odom→base_link 的 lookup；
  4) 含旋转（90°）的坐标变换；
  5) 分支帧（base_link→laser_link）跨树 lookup；
  6) 不通帧抛 LookupException、can 判定。
"""
import os
import math
import importlib.util

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "simple_tf", os.path.join(_HERE, "..", "src", "simple_tf.py"))
st = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(st)

passed = 0
total = 0


def chk(name, cond):
    global passed, total
    total += 1
    print("[%s] %s" % ("PASS" if cond else "FAIL", name))
    if cond:
        passed += 1


def near(a, b, tol=1e-9):
    return abs(a - b) <= tol


def yaw_quat(yaw):
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


IDT = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))

# 1) 单位四元数乘法
qid = (0.0, 0.0, 0.0, 1.0)
q = yaw_quat(0.7)
qm = st.q_multiply(qid, q)
chk("单位四元数 左乘不变", all(near(qm[i], q[i]) for i in range(4)))
qm2 = st.q_multiply(q, qid)
chk("单位四元数 右乘不变", all(near(qm2[i], q[i]) for i in range(4)))

# 2) yaw_from_quat 正反解
chk("yaw 反解 0.7", near(st.yaw_from_quat(yaw_quat(0.7)), 0.7, 1e-9))
chk("yaw 反解 -1.2", near(st.yaw_from_quat(yaw_quat(-1.2)), -1.2, 1e-9))

# 3) 平移复合：A→B (1,2,0)，B→C (3,4,0) => A→C (4,6,0)
tab = (((1.0, 2.0, 0.0), qid))
tbc = (((3.0, 4.0, 0.0), qid))
tac = st.t_compose(tab, tbc)
chk("平移复合 (1,2)+(3,4)=(4,6)",
    near(tac[0][0], 4.0) and near(tac[0][1], 6.0))

# 4) 变换求逆：T 平移(1,2,3) 无旋转，逆为(-1,-2,-3)
t = ((1.0, 2.0, 3.0), qid)
ti = st.t_inverse(t)
chk("无旋转平移求逆 (-1,-2,-3)",
    all(near(ti[0][i], (-1.0, -2.0, -3.0)[i]) for i in range(3)))
# 复合自身的逆 = 单位
back = st.t_compose(ti, t)
chk("T⊗T^-1 = 单位(平移0)", all(near(back[0][i], 0.0) for i in range(3)))
chk("T⊗T^-1 = 单位(四元数)", all(near(back[1][i], qid[i]) for i in range(4)))

# 5) 链式 map→odom→base_link（纯平移）
g = st.TFGraph()
g.set_edge('map', 'odom', (1.0, 0.0, 0.0), qid)
g.set_edge('odom', 'base_link', (0.5, 0.3, 0.0), qid)
tmb = g.lookup('map', 'base_link')
chk("链 lookup map→base=(1.5,0.3)",
    near(tmb[0][0], 1.5) and near(tmb[0][1], 0.3))

# 6) 含旋转：map→odom yaw=90°，odom→base 平移(1,0,0)
g2 = st.TFGraph()
g2.set_edge('map', 'odom', (0.0, 0.0, 0.0), yaw_quat(math.pi / 2.0))
g2.set_edge('odom', 'base_link', (1.0, 0.0, 0.0), qid)
tmb2 = g2.lookup('map', 'base_link')
# R(90°)*(1,0) = (0,1)
chk("旋转90 后 (1,0)->(0,1)",
    near(tmb2[0][0], 0.0, 1e-9) and near(tmb2[0][1], 1.0, 1e-9))
chk("旋转90 后 yaw=90°", near(st.yaw_from_quat(tmb2[1]), math.pi / 2.0, 1e-9))

# 7) 逆向 lookup：base→map。base 在 map(0,1)、朝向+90(前向=map +y)，
#    map 原点(0,0) 在 base 正后方 1m → base 系为 (-1,0)
tbm_inv = g2.lookup('base_link', 'map')
chk("逆向 lookup base→map 平移=(-1,0)",
    near(tbm_inv[0][0], -1.0, 1e-9) and near(tbm_inv[0][1], 0.0, 1e-9))

# 8) 分支帧：base_link→laser_link（前移0.12）
g2.set_edge('base_link', 'laser_link', (0.12, 0.0, 0.0), qid)
tml = g2.lookup('map', 'laser_link')
# laser 在 base 前0.12（base 朝向90，base 在 map(0,1)），base 前向=map +y
chk("分支 map→laser=(0,1.12)",
    near(tml[0][0], 0.0, 1e-9) and near(tml[0][1], 1.12, 1e-9))

# 9) 同帧 lookup = 单位
tself = g2.lookup('map', 'map')
chk("同帧 lookup 为单位",
    all(near(tself[0][i], 0.0) for i in range(3)))

# 10) 不通帧抛异常 & can 判定
g3 = st.TFGraph()
g3.set_edge('a', 'b', (0.0, 0.0, 0.0), qid)
g3.set_edge('x', 'y', (0.0, 0.0, 0.0), qid)
raised = False
try:
    g3.lookup('a', 'x')
except st.LookupException:
    raised = True
chk("不通帧抛 LookupException", raised)
chk("can 不通=False", g3.can('a', 'x') is False)
chk("can 相通=True", g3.can('a', 'b') is True)

# 11) 旋转+平移复合求逆一致性（随机-ish：yaw=60°, t=(0.4,-0.2,0)）
q60 = yaw_quat(math.pi / 3.0)
t60 = ((0.4, -0.2, 0.0), q60)
rt = st.t_compose(st.t_inverse(t60), t60)
chk("旋转平移 T⊗T^-1=单位",
    all(near(rt[0][i], 0.0, 1e-9) for i in range(3)) and
    near(rt[1][3], 1.0, 1e-9))

print("\n==== %d/%d 通过 ====" % (passed, total))
import sys
sys.exit(0 if passed == total else 1)
