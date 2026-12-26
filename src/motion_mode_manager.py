#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v10.8.27 室内运动模式。
normal: TEB 边距 .06m、膨胀 .22m、速度 .08m/s。
narrow: 30~50cm 候选入口，TEB 边距 .025m、膨胀 .16m、速度 .04m/s。
车体多边形不缩小；切换须所有服务回执成功，失败恢复普通模式。
入口分类不是可通过保证；最终取决于代价地图、定位和实时激光。
"""

import rospy
from std_msgs.msg import String

CODE_VERSION = "motion_mode_manager_v10.8.27"

# ---- normal 安全配置（前进避障，配合急停0.3m）----
NORMAL_PARAMS = {
    '/move_base/TebLocalPlannerROS': {
        'min_obstacle_dist': 0.06,
        'inflation_dist': 0.22,
        'max_vel_x': 0.08,
    },
    '/move_base/global_costmap/inflation_layer': {
        'inflation_radius': 0.22,
    },
    '/move_base/local_costmap/inflation_layer': {
        'inflation_radius': 0.22,
    },
}

# ---- narrow 窄门蠕行配置（极低速、贴边，仅穿门 1~2 秒）----
NARROW_PARAMS = {
    '/move_base/TebLocalPlannerROS': {
        'min_obstacle_dist': 0.025,
        'inflation_dist': 0.16,
        'max_vel_x': 0.04,
    },
    '/move_base/global_costmap/inflation_layer': {
        'inflation_radius': 0.16,
    },
    '/move_base/local_costmap/inflation_layer': {
        'inflation_radius': 0.16,
    },
}


def params_for(mode):
    """纯逻辑：返回该模式下各 reconfigure 服务的目标参数字典。"""
    return NARROW_PARAMS if mode == 'narrow' else NORMAL_PARAMS


class MotionModeManager(object):
    def __init__(self):
        self.enable_dynrec = bool(rospy.get_param('~enable_dynamic_reconfigure', True))
        self.timeout = float(rospy.get_param('~client_timeout', 10.0))
        self.mode = 'normal'
        self.applied_pub = rospy.Publisher('/motion_mode_applied', String, queue_size=1, latch=True)
        self.applied_pub.publish(String(data='normal'))
        self._clients = {}
        self._dynrec_ok = True

        # 延迟导入 dynamic_reconfigure（py3 不可用时降级为纯告警）
        self._Client = None
        if self.enable_dynrec:
            try:
                from dynamic_reconfigure.client import Client as _C
                self._Client = _C
            except Exception as e:
                self._dynrec_ok = False
                rospy.logwarn("[模式管理] py3 无法导入 dynamic_reconfigure(%s)；"
                              "窄门参数无法切换，将保持安全配置、窄门诚实跳过", str(e))

        rospy.Subscriber('/motion_mode', String, self._mode_cb, queue_size=4)
        rospy.logwarn("=" * 16 + " %s " + "=" * 16, CODE_VERSION)
        rospy.logwarn("[模式管理] 默认 normal 安全配置 | dynamic_reconfigure=%s",
                      '启用' if self._Client is not None else '不可用')

    def _get_client(self, service_name):
        if self._Client is None:
            return None
        if service_name not in self._clients:
            try:
                self._clients[service_name] = self._Client(
                    service_name, timeout=self.timeout)
            except Exception as e:
                rospy.logwarn_throttle(5, "[模式管理] 连接 %s 失败: %s", service_name, str(e))
                return None
        return self._clients[service_name]

    def _apply(self, mode):
        target = params_for(mode)
        if self._Client is None:
            rospy.logwarn_throttle(5,
                "[模式管理] 当前模式=%s，但 dynamic_reconfigure 不可用，move_base 保持现有安全配置",
                mode)
            return False
        ok_all = True
        for service_name, cfg in target.items():
            client = self._get_client(service_name)
            if client is None:
                ok_all = False
                continue
            try:
                # Melodic 的 update_configuration 不接受 timeout（timeout 仅在 Client 构造时）
                actual = client.update_configuration(cfg)
                if any(key not in actual or abs(float(actual[key])-value) > 1e-5
                       for key, value in cfg.items()):
                    ok_all = False
            except Exception as e:
                ok_all = False
                rospy.logwarn("[模式管理] 更新 %s 失败: %s", service_name, str(e))
        return ok_all

    def _mode_cb(self, msg):
        mode = (msg.data or '').strip().lower()
        if mode not in ('normal', 'narrow') or mode == self.mode:
            return
        rospy.logwarn("[模式管理] %s -> %s：%s", self.mode, mode,
                      '贴边低速蠕行' if mode == 'narrow' else '恢复安全配置')
        # Restore the laser's normal threshold BEFORE trying a transition.
        self.applied_pub.publish(String(data='normal'))
        applied = self._apply(mode)
        if applied:
            self.mode = mode
            self.applied_pub.publish(String(data=mode))
        else:
            self._apply('normal')
            self.mode = 'normal'
            rospy.logwarn("[模式管理] 窄门参数未生效；move_base 若拒绝该目标将诚实跳过，不硬闯")


if __name__ == '__main__':
    rospy.init_node('motion_mode_manager', anonymous=False)
    try:
        MotionModeManager()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
