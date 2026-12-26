#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
探索监控节点（v8.3）
职责：监听探索节点广播的状态，探索完成（或收到手动 finish）后自动调用 map_server
      的 map_saver 把 gmapping 当前 /map 存成 home_map.pgm + home_map.yaml（栅格地图）。
说明：rviz 只是可视化，本身不产生/不保存地图；栅格地图由 gmapping 产生，必须用 map_saver 落盘。
      语义地图由 semantic_mapper 每 10s 增量保存、退出时再存最终版(semantic_map.json)，与本节点无关。
触发：
  1) frontier_explorer 判定全覆盖 -> /exploration_status = "COMPLETE"（自动）
  2) 人判断建够了，另一终端执行：
       rostopic pub -1 /explore_command std_msgs/String "data: 'finish'"
     frontier_explorer 随即广播 COMPLETE，本节点自动存图
  3) 兼容 /exploration_progress(Float32) > 0.95
"""
import rospy
import os
import subprocess
from std_msgs.msg import String, Float32


class ExploreMonitor:
    def __init__(self):
        rospy.init_node('explore_monitor', anonymous=False)
        self.map_saved = False
        # 默认路径已修正（旧版多套了一层 limo_ros，是错的）；launch 会用 $(find) 显式传入覆盖
        default_path = os.path.expanduser(
            '~/agilex_ws/src/limo_home_guard/maps/home_map')
        self.save_path = rospy.get_param('~save_path', default_path)
        self.save_timeout = float(rospy.get_param('~save_timeout', 30.0))

        rospy.Subscriber('/exploration_status', String, self._status_cb)
        rospy.Subscriber('/exploration_progress', Float32, self._progress_cb)

        rospy.loginfo("探索监控启动 | 完成后栅格地图将保存到: %s.pgm / %s.yaml",
                      self.save_path, self.save_path)
        rospy.loginfo("手动收尾命令: rostopic pub -1 /explore_command std_msgs/String \"data: 'finish'\"")

    def _status_cb(self, msg):
        s = (msg.data or '').strip().upper()
        if s == 'COMPLETE':
            rospy.loginfo("收到探索完成状态(COMPLETE)，准备保存栅格地图…")
            self._save_map()
        elif s == 'MANUAL_FINISH':
            rospy.loginfo('手动收尾，保存当前部分栅格图')
            self._save_map()
        elif s in ('FAILED_TIMEOUT', 'FAILED_STUCK'):
            rospy.logwarn('[保存1089] 探索超时或持续受困，保存当前部分栅格图；两遍覆盖未完成')
            self._save_map()
        elif s in ('FAILED_NO_TF', 'FAILED_STUCK',
                   'FAILED_NAV', 'FAILED_NARROW'):
            # v10.2 诚实失败：建图不完整时绝不自动存图，并锁死防止 progress 抖动误触发
            rospy.logerr("=" * 56)
            rospy.logerr("收到探索失败状态(%s)：本次建图不完整，【不自动保存地图】。", s)
            rospy.logerr("请按 logs/limo_mapping.log 的 [v10诊断] 行排查后重新建图。")
            rospy.logerr("=" * 56)
            self.map_saved = True
        elif s == 'STOPPED':
            rospy.logwarn("探索已手动停止(STOPPED)，不自动存图；确需存当前图可手动: "
                          "rosrun map_server map_saver -f %s", self.save_path)

    def _progress_cb(self, msg):
        rospy.loginfo_throttle(10, "探索进度: %.1f%%", msg.data * 100)
        # Save on COMPLETE or timeout; map-known percentage alone never triggers saving.

    def _save_map(self):
        if self.map_saved:
            return
        self.map_saved = True   # 先置位，避免 COMPLETE 与 progress 双触发重复调用
        # COMPLETE/latch 只来一次，这里内部重试，避免偶发 /map 未就绪就彻底不存
        last_err = ''
        for attempt in range(1, 4):
            ok, err = self._try_save_once()
            if ok:
                return
            last_err = err
            rospy.logerr("第%d次自动存图失败: %s", attempt, err)
            if attempt < 3:
                rospy.sleep(2.0)
        rospy.logerr("自动存图3次均失败(%s)，可手动执行: rosrun map_server map_saver -f %s",
                     last_err, self.save_path)

    def _try_save_once(self):
        try:
            out_dir = os.path.dirname(self.save_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            cmd = ['rosrun', 'map_server', 'map_saver', '-f', self.save_path]
            rospy.loginfo("执行: %s", ' '.join(cmd))
            # 注意：ROS Melodic 节点可能跑在系统 Python3.6，capture_output/text 是 3.7+ 参数，
            # 这里用 3.6 兼容写法（stdout/stderr PIPE + universal_newlines）。
            result = subprocess.run(cmd,
                                    stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE,
                                    universal_newlines=True,
                                    timeout=self.save_timeout)
            pgm = self.save_path + '.pgm'
            yaml = self.save_path + '.yaml'
            if result.returncode == 0 and os.path.exists(pgm):
                rospy.logwarn("=" * 56)
                rospy.logwarn("栅格地图保存成功: %s", pgm)
                rospy.logwarn("栅格地图保存成功: %s", yaml)
                rospy.logwarn("语义地图: 同目录 semantic_map.json（semantic_mapper 自动维护）")
                rospy.logwarn("=" * 56)
                return True, ''
            return False, (result.stderr or ('return=%s' % result.returncode))
        except Exception as e:
            return False, str(e)


if __name__ == '__main__':
    try:
        ExploreMonitor()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
