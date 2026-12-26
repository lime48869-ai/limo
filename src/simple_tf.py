#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
simple_tf.py  —— 纯 Python3 的轻量 TF 监听（不依赖 tf2_ros 的 C++ 扩展）
=================================================================================
为什么必须有它（v10.3 根因修复）：
  本车自研节点（frontier_explorer / semantic_mapper / tcp_control_server）都运行在
  conda 环境 client-py38（Python 3.8）。而 ROS Melodic 官方只提供 **Python2 编译** 的
  tf2_ros（含 C++ 扩展 tf2_py/_tf2.so，装在 /opt/ros/melodic/lib/python2.7/dist-packages）。
  Python3.8 下 `import tf2_ros` 会因加载 Python2 的二进制扩展而失败：
      - rospy 是纯 Python，py3 仍可 import；
      - tf2_ros 含 C++ 扩展，py3 import 直接抛异常。
  于是现象是：Cartographer（C++ 节点）其实正常建图、正常发布 map→odom TF，但所有
  Python3 节点“听不见” TF，frontier 连续 60s 取不到 map→base_link → 误报 FAILED_NO_TF，
  表现为“手机点建图却没启动”。

本模块的做法（零编译、纯 Python、自包含）：
  直接订阅 TF 的底层话题 /tf 与 /tf_static（tf2_msgs/TFMessage，纯消息、py3 可用），
  在 Python 内自己维护整棵 TF 树，并完成任意两帧之间的变换连乘（四元数数学）。
  对外暴露与 tf2_ros.Buffer 相同的最小接口，业务节点可无缝替换：
      lookup_transform(target, source, time, timeout)
      can_transform(target, source)
      wait_for_transform(target, source, timeout)
      get_pose_2d(target='map', source='base_link') -> (x, y, yaw)

  本项目只需要“最新”的 map→base_link（用于在 /map 上选前沿、投影语义物体），
  因此 time 参数仅支持 rospy.Time(0)（最新）；不做历史时间缓冲（那是 tf2_ros 的重活，
  本场景用不到）。

离线可测：TF 树与四元数数学全部放在不依赖 ROS 的 TFGraph 类，tests 直接喂数据验证。
"""
import math
import threading
import time as _clock

try:  # ROS 可用时（车上）
    import rospy
    from tf2_msgs.msg import TFMessage
    from geometry_msgs.msg import TransformStamped
    _HAS_ROS = True
except Exception:  # 离线纯算法测试
    rospy = None
    TFMessage = None
    TransformStamped = None
    _HAS_ROS = False


# ======================================================================
# 纯数学：单位四元数与刚体变换（不依赖 ROS / numpy）
# ======================================================================
def q_multiply(a, b):
    """Hamilton 四元数乘法，q=(x,y,z,w)。返回 a⊗b。"""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def q_conjugate(q):
    """单位四元数共轭（=逆）。"""
    x, y, z, w = q
    return (-x, -y, -z, w)


def q_rotate(v, q):
    """用四元数 q 旋转向量 v=(x,y,z)：v' = q⊗(v,0)⊗q*。"""
    vq = (v[0], v[1], v[2], 0.0)
    r = q_multiply(q_multiply(q, vq), q_conjugate(q))
    return (r[0], r[1], r[2])


def t_identity():
    """单位刚体变换：(translation=(x,y,z), quat=(x,y,z,w))。"""
    return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))


def t_compose(t1, t2):
    """
    复合刚体变换 T1⊗T2：先做 T2 再做 T1。
    若 T1=T_A_B、T2=T_B_C，则结果 = T_A_C。
        t = t1 + R1·t2 ; q = q1⊗q2
    """
    (t1x, t1y, t1z), q1 = t1
    (t2x, t2y, t2z), q2 = t2
    rx, ry, rz = q_rotate((t2x, t2y, t2z), q1)
    return (
        (t1x + rx, t1y + ry, t1z + rz),
        q_multiply(q1, q2),
    )


def t_inverse(t):
    """刚体变换求逆：T_A_B -> T_B_A。"""
    (tx, ty, tz), q = t
    qinv = q_conjugate(q)
    ix, iy, iz = q_rotate((-tx, -ty, -tz), qinv)
    return ((ix, iy, iz), qinv)


def yaw_from_quat(q):
    """从四元数提取偏航角（绕 z）。"""
    x, y, z, w = q
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


# ======================================================================
# TFGraph：纯 Python 的 TF 树（无 ROS 依赖，离线可测）
# ======================================================================
class TFGraph(object):
    def __init__(self):
        # child_frame -> (parent_frame, transform T_parent_child)
        self._parent_of = {}
        self._edge = {}
        # 无向邻接表（用于 BFS 找两帧路径）
        self._neigh = {}
        self._lock = threading.RLock()

    def set_edge(self, parent, child, translation, quat):
        """登记/更新一条 T_parent_child 边。"""
        with self._lock:
            old = self._parent_of.get(child)
            self._parent_of[child] = parent
            self._edge[child] = (parent, (tuple(translation), tuple(quat)))
            self._neigh.setdefault(child, set()).add(parent)
            self._neigh.setdefault(parent, set()).add(child)
            if old is not None and old != parent:
                # 父帧发生变化（罕见），刷新邻接关系
                self._neigh[child].discard(old)
                self._neigh[old].discard(child)

    def frames(self):
        with self._lock:
            return set(self._neigh.keys())

    def _find_path(self, source, target):
        """无向图 BFS：返回从 source 到 target 的帧列表（含两端）；不通返回 None。"""
        with self._lock:
            if source == target:
                return [source]
            if source not in self._neigh or target not in self._neigh:
                return None
            prev = {source: None}
            queue = [source]
            head = 0
            while head < len(queue):
                cur = queue[head]
                head += 1
                for nb in sorted(self._neigh[cur]):
                    if nb in prev:
                        continue
                    prev[nb] = cur
                    if nb == target:
                        # 回溯
                        path = [target]
                        node = target
                        while prev[node] is not None:
                            node = prev[node]
                            path.append(node)
                        path.reverse()
                        return path
                    queue.append(nb)
            return None

    def _step_transform(self, cur, nxt):
        """
        返回 T_nxt_cur（cur 在 nxt 中的位姿）。
        边以 child->(parent, T_parent_child) 存储。
        """
        with self._lock:
            # cur 是 child、nxt 是 parent：T_nxt_cur = T_parent_child
            if cur in self._parent_of and self._parent_of[cur] == nxt:
                return self._edge[cur][1]
            # nxt 是 child、cur 是 parent：T_nxt_cur = inverse(T_cur_nxt)
            if nxt in self._parent_of and self._parent_of[nxt] == cur:
                return t_inverse(self._edge[nxt][1])
        return None

    def lookup(self, target, source):
        """
        返回 T_target_source（source 在 target 中的位姿）：(translation, quat)。
        帧不通时抛 LookupException（与 tf2 语义一致）。
        """
        path = self._find_path(source, target)
        if path is None:
            raise LookupException(
                "TF 不通: '%s' -> '%s'" % (source, target))
        # 从 source 累积到 target：result = T_cur_source
        result = t_identity()
        cur = source
        for nxt in path[1:]:
            step = self._step_transform(cur, nxt)   # T_nxt_cur
            if step is None:
                raise LookupException(
                    "TF 边缺失: '%s' -> '%s'" % (cur, nxt))
            result = t_compose(step, result)        # T_nxt_source
            cur = nxt
        return result

    def can(self, target, source):
        try:
            self.lookup(target, source)
            return True
        except Exception:
            return False


class LookupException(Exception):
    """与 tf2.LookupException 对应的本地异常。"""
    pass


# ======================================================================
# SimpleTFBuffer：ROS 包装（订阅 /tf、/tf_static），接口对齐 tf2_ros.Buffer
# ======================================================================
class SimpleTFBuffer(object):
    def __init__(self, tf_topic='/tf', static_topic='/tf_static', max_age_sec=None):
        self.graph = TFGraph()
        if not _HAS_ROS:
            raise RuntimeError("SimpleTFBuffer 需要 ROS 环境（rospy/tf2_msgs）")
        self.max_age_sec = float(rospy.get_param('~max_age_sec', 1.0)
                                 if max_age_sec is None else max_age_sec)
        if not math.isfinite(self.max_age_sec) or self.max_age_sec <= 0.0:
            raise ValueError('max_age_sec 必须是有限正数')
        # 时间信息只属于 ROS 包装；TFGraph 的纯数学 API 不变。
        self._edge_time = {}  # child -> (采集 stamp, monotonic 接收时刻, 是否静态)
        rospy.Subscriber(tf_topic, TFMessage, self._tf_cb, queue_size=200)
        rospy.Subscriber(static_topic, TFMessage, self._static_cb, queue_size=100)
        rospy.loginfo("[simple_tf] 纯Py3 TF 监听已启动: %s + %s（不依赖 tf2_ros）",
                      tf_topic, static_topic)

    def _ingest(self, transform_stamped, is_static=False):
        tr = transform_stamped.transform.translation
        rot = transform_stamped.transform.rotation
        child = transform_stamped.child_frame_id
        parent = transform_stamped.header.frame_id
        stamp = transform_stamped.header.stamp
        if not math.isfinite(stamp.to_sec()):
            raise ValueError('TF stamp 必须有限')
        with self.graph._lock:
            self.graph.set_edge(parent, child, (tr.x, tr.y, tr.z),
                                (rot.x, rot.y, rot.z, rot.w))
            self._edge_time[child] = (stamp, _clock.monotonic(), is_static)

    def _tf_cb(self, msg):
        self._ingest_message(msg, False)

    def _static_cb(self, msg):
        self._ingest_message(msg, True)

    def _ingest_message(self, msg, is_static):
        for ts in msg.transforms:
            try:
                self._ingest(ts, is_static)
            except Exception:
                # 单条坏数据不影响整棵树
                pass

    @staticmethod
    def _check_latest_time(time):
        if time is not None:
            secs = time.to_sec() if hasattr(time, 'to_sec') else float(time)
            if secs != 0.0:
                raise LookupException('simple_tf 不支持非零历史 time，仅支持最新 Time(0)')

    def _lookup_latest(self, target, source):
        with self.graph._lock:
            path = self.graph._find_path(source, target)
            if path is None:
                raise LookupException("TF 不通: '%s' -> '%s'" % (source, target))
            now_ros = rospy.Time.now().to_sec()
            now_mono = _clock.monotonic()
            oldest = None
            for cur, nxt in zip(path, path[1:]):
                child = cur if self.graph._parent_of.get(cur) == nxt else nxt
                metadata = self._edge_time.get(child)
                if metadata is None:
                    raise LookupException('TF 边缺少采集时间: %s' % child)
                stamp, received, is_static = metadata
                if is_static:
                    continue
                age = now_ros - stamp.to_sec()
                if (stamp.to_sec() <= 0.0 or not math.isfinite(age) or
                        age < 0.0 or age > self.max_age_sec or
                        now_mono - received > self.max_age_sec):
                    raise LookupException('动态 TF 已过期或时间无效: %s' % child)
                if oldest is None or stamp.to_sec() < oldest.to_sec():
                    oldest = stamp
            transform = self.graph.lookup(target, source)
            return transform, oldest if oldest is not None else rospy.Time(0)

    # ---- 对齐 tf2_ros.Buffer 的接口 ----
    def lookup_transform(self, target_frame, source_frame,
                         time=None, timeout=None):
        """
        返回 TransformStamped（语义同 tf2：source 在 target 中的位姿）。
        time 仅支持 rospy.Time(0)/None（最新）；timeout 给定时先等待帧通路。
        """
        self._check_latest_time(time)
        if timeout is not None:
            self.wait_for_transform(target_frame, source_frame, timeout)
        (translation, quat), stamp = self._lookup_latest(target_frame, source_frame)
        out = TransformStamped()
        out.header.frame_id = target_frame
        out.header.stamp = stamp
        out.child_frame_id = source_frame
        out.transform.translation.x = translation[0]
        out.transform.translation.y = translation[1]
        out.transform.translation.z = translation[2]
        out.transform.rotation.x = quat[0]
        out.transform.rotation.y = quat[1]
        out.transform.rotation.z = quat[2]
        out.transform.rotation.w = quat[3]
        return out

    def can_transform(self, target_frame, source_frame, time=None):
        self._check_latest_time(time)
        try:
            self._lookup_latest(target_frame, source_frame)
            return True
        except LookupException:
            return False

    def wait_for_transform(self, target_frame, source_frame, timeout):
        """轮询等待 target→source 通路；超时抛异常。"""
        try:
            secs = timeout.to_sec()
        except Exception:
            secs = float(timeout)
        if rospy is None:
            return
        start = _clock.monotonic()
        while not rospy.is_shutdown():
            if self.can_transform(target_frame, source_frame):
                return
            if _clock.monotonic() - start >= secs:
                raise LookupException(
                    "等待 TF 超时: '%s' -> '%s'" % (source_frame, target_frame))
            _clock.sleep(0.02)
        raise LookupException('ROS 已关闭，停止等待 TF')

    def get_pose_2d(self, target_frame='map', source_frame='base_link'):
        """便捷：返回 map→base_link 的 (x, y, yaw)；不通返回 None。"""
        try:
            (translation, quat), _ = self._lookup_latest(target_frame, source_frame)
            return (translation[0], translation[1], yaw_from_quat(quat))
        except Exception:
            return None


# ======================================================================
# 工厂：优先使用官方 tf2_ros，失败（py3 环境）自动回退 SimpleTFBuffer
# 业务节点统一调用 make_transform_buffer()，无需关心底层实现。
# ======================================================================
def make_transform_buffer():
    """
    返回 (buffer, kind)。
      kind='tf2_ros' 官方缓冲；kind='simple_tf' 纯Py3 缓冲。
    """
    try:
        import tf2_ros
        buf = tf2_ros.Buffer()
        listener = tf2_ros.TransformListener(buf)  # noqa: F841（需保活）
        return buf, 'tf2_ros', listener
    except Exception:
        buf = SimpleTFBuffer()
        return buf, 'simple_tf', None
