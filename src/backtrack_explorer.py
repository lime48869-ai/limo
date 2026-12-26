#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
回溯法自动探索建图节点（创新点 v4 — 决策点持久化的前沿引导探索）

v4 改进（解决v3的起点循环问题）：
  1. 决策点全局持久化：活跃栈 + 已完成列表，弹出的决策点不删除，标记为已完成
  2. 新决策点去重：附近0.8m内有已完成决策点就不创建新的
  3. 方向评分加入"全局已访问惩罚"：朝向已访问密集区域的方向评分降低
  4. 探索完成判定：活跃栈空 且 最近N秒无新区域被访问

算法基础：Yamauchi Frontier-Based Exploration + DFS Backtracking
"""

import rospy
import math
import numpy as np
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist


class DecisionPoint:
    def __init__(self, x, y, yaw):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.tried_directions = set()
        self.completed = False

    def distance_to(self, x, y):
        return math.sqrt((self.x - x)**2 + (self.y - y)**2)


class BacktrackExplorerV4:
    def __init__(self):
        rospy.init_node('backtrack_explorer', anonymous=False)

        # ===== 参数 =====
        self.linear_speed    = rospy.get_param('~linear_speed',      0.25)
        self.angular_speed   = rospy.get_param('~angular_speed',     0.8)
        self.obstacle_dist   = rospy.get_param('~obstacle_distance', 0.5)
        self.front_half_deg  = rospy.get_param('~front_angle',       30)
        self.grid_resolution = rospy.get_param('~grid_resolution',   0.3)
        self.decision_min_dist = rospy.get_param('~decision_min_dist', 0.8)
        self.backtrack_tol   = rospy.get_param('~backtrack_tolerance', 0.25)
        self.stall_timeout   = rospy.get_param('~stall_timeout',     15.0)
        self.completion_time = rospy.get_param('~completion_time',   30.0)  # 无新区域访问N秒后完成

        # ===== 状态 =====
        self.state = 'FORWARD'
        self.scan  = None
        self.odom  = None
        self.active_stack = []          # 活跃决策点栈
        self.completed_dps = []         # 已完成决策点列表
        self.visited_grid = set()       # 已访问栅格
        self.last_new_visit_time = rospy.Time.now()
        self.last_move_time = rospy.Time.now()
        self.start_pose = None
        self.turn_target_deg = None
        self.backtrack_target = None
        self.total_visited = 0

        # ===== 发布/订阅 =====
        self.cmd_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
        rospy.Subscriber('/scan', LaserScan, self._scan_cb)
        rospy.Subscriber('/odom', Odometry, self._odom_cb)

        self.rate = rospy.Rate(10)
        rospy.loginfo("[回溯探索 v4] 启动 | 决策点持久化+去重+前沿引导")

    # ---------- 回调 ----------
    def _scan_cb(self, msg):
        self.scan = msg

    def _odom_cb(self, msg):
        self.odom = msg

    # ---------- 工具 ----------
    def _yaw(self):
        if self.odom is None:
            return 0.0
        q = self.odom.pose.pose.orientation
        return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                          1.0 - 2.0 * (q.y * q.y + q.z * q.z))

    def _pose(self):
        if self.odom is None:
            return None
        return (self.odom.pose.pose.position.x,
                self.odom.pose.pose.position.y,
                self._yaw())

    def _grid_key(self, x, y):
        return (int(x / self.grid_resolution), int(y / self.grid_resolution))

    def _mark_visited(self, x, y):
        gx, gy = self._grid_key(x, y)
        newly = 0
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                key = (gx + dx, gy + dy)
                if key not in self.visited_grid:
                    self.visited_grid.add(key)
                    newly += 1
        if newly > 0:
            self.last_new_visit_time = rospy.Time.now()
            self.total_visited += newly

    def _visited_density(self, x, y, radius=1.5):
        """统计某点周围radius范围内已访问栅格比例"""
        gx, gy = self._grid_key(x, y)
        gr = int(radius / self.grid_resolution)
        total = 0
        visited = 0
        for dx in range(-gr, gr + 1):
            for dy in range(-gr, gr + 1):
                if dx*dx + dy*dy <= gr*gr:
                    total += 1
                    if (gx + dx, gy + dy) in self.visited_grid:
                        visited += 1
        return float(visited) / total if total > 0 else 1.0

    def _angle_to_index(self, angle_rad):
        if self.scan is None:
            return 0
        idx = int((angle_rad - self.scan.angle_min) / self.scan.angle_increment)
        return max(0, min(len(self.scan.ranges) - 1, idx))

    def _sector_min(self, center_deg, half_deg):
        if self.scan is None:
            return float('inf')
        angle_rad = center_deg * math.pi / 180.0
        if angle_rad < self.scan.angle_min or angle_rad > self.scan.angle_max:
            return float('inf')
        ranges = np.array(self.scan.ranges)
        idx_center = self._angle_to_index(angle_rad)
        half_idx = max(1, int(half_deg / 180.0 * math.pi / self.scan.angle_increment))
        lo = max(0, idx_center - half_idx)
        hi = min(len(ranges), idx_center + half_idx + 1)
        if lo >= hi:
            return float('inf')
        sector = ranges[lo:hi]
        valid = sector[(sector > 0.08) & (sector < 8.0)]
        if len(valid) == 0:
            return float('inf')
        return float(np.min(valid))

    def _sector_mean(self, center_deg, half_deg):
        if self.scan is None:
            return 0.0
        angle_rad = center_deg * math.pi / 180.0
        if angle_rad < self.scan.angle_min or angle_rad > self.scan.angle_max:
            return 0.0
        ranges = np.array(self.scan.ranges)
        idx_center = self._angle_to_index(angle_rad)
        half_idx = max(1, int(half_deg / 180.0 * math.pi / self.scan.angle_increment))
        lo = max(0, idx_center - half_idx)
        hi = min(len(ranges), idx_center + half_idx + 1)
        if lo >= hi:
            return 0.0
        sector = ranges[lo:hi]
        valid = sector[(sector > 0.08) & (sector < 8.0)]
        if len(valid) == 0:
            return 0.0
        return float(np.mean(valid))

    def _front_clear(self):
        return self._sector_min(0, self.front_half_deg) > self.obstacle_dist

    def _direction_unvisited_ratio(self, direction_deg):
        if self.odom is None:
            return 1.0
        x, y, yaw = self._pose()
        target_angle = yaw + direction_deg * math.pi / 180.0
        dist = self._sector_min(direction_deg, 20)
        if dist == float('inf'):
            dist = 3.0
        start_d = 1.0
        if dist <= start_d:
            return 0.5
        total = 0
        unvisited = 0
        d = start_d
        while d < min(dist, 3.5):
            px = x + d * math.cos(target_angle)
            py = y + d * math.sin(target_angle)
            total += 1
            if not self._grid_key(px, py) in self.visited_grid:
                unvisited += 1
            d += self.grid_resolution
        if total == 0:
            return 0.5
        return float(unvisited) / total

    def _calc_direction_score(self, direction_deg, dp):
        if direction_deg in dp.tried_directions:
            return 0.0

        # 后方方向（±180°）：雷达看不到，用已访问地图判断是否走过
        if abs(abs(direction_deg) - 180) < 10:
            return self._calc_backward_score(dp)

        min_d = self._sector_min(direction_deg, 25)
        if min_d < self.obstacle_dist * 1.2:
            return 0.0
        mean_d = self._sector_mean(direction_deg, 25)
        unvisited_ratio = self._direction_unvisited_ratio(direction_deg)
        # 全局已访问密度惩罚：方向终点附近如果已访问密集，降低评分
        x, y, yaw = self._pose()
        end_x = x + min_d * math.cos(yaw + direction_deg * math.pi / 180.0)
        end_y = y + min_d * math.sin(yaw + direction_deg * math.pi / 180.0)
        density = self._visited_density(end_x, end_y)
        density_penalty = 1.0 - 0.7 * density  # 密度越高惩罚越大
        score = min_d * (0.3 + 0.7 * unvisited_ratio) * (1.0 + mean_d / 5.0) * density_penalty
        return score

    def _calc_backward_score(self, dp):
        """后方方向评分：检查后方是否是已走过的路，以及掉头后未访问区域的比例"""
        if 180 in dp.tried_directions or -180 in dp.tried_directions:
            return 0.0
        x, y, yaw = self._pose()
        # 沿后方采样2m，检查是否有足够的已访问栅格（说明是走过的路）
        backward_angle = yaw + math.pi
        visited_count = 0
        total = 0
        d = 0.5
        while d < 2.5:
            px = x + d * math.cos(backward_angle)
            py = y + d * math.sin(backward_angle)
            total += 1
            if self._grid_key(px, py) in self.visited_grid:
                visited_count += 1
            d += self.grid_resolution
        if total == 0 or visited_count < total * 0.5:
            return 0.0  # 后方不是走过的路，不能掉头
        # 计算掉头后前方（原后方）的未访问比例
        unvisited_ratio = self._direction_unvisited_ratio(180)
        # 后方方向评分低于前方（优先探索前方），但高于0
        return 0.5 * (0.3 + 0.7 * unvisited_ratio)

    def _find_best_direction(self, dp):
        best_deg = None
        best_score = 0.0
        fallback_deg = None
        # 前方方向：-75~+75，用雷达检测
        for deg in range(-75, 76, 15):
            if deg in dp.tried_directions:
                continue
            min_d = self._sector_min(deg, 25)
            if min_d >= self.obstacle_dist * 1.2 and fallback_deg is None:
                fallback_deg = deg
            score = self._calc_direction_score(deg, dp)
            if score > best_score:
                best_score = score
                best_deg = deg
        # 后方方向：180°，用已访问地图判断
        if 180 not in dp.tried_directions and -180 not in dp.tried_directions:
            back_score = self._calc_backward_score(dp)
            if back_score > best_score:
                best_score = back_score
                best_deg = 180
        if best_deg is None:
            best_deg = fallback_deg
        return best_deg

    def _find_nearby_completed_dp(self, x, y):
        """返回附近最近的已完成决策点，没有则返回None"""
        best = None
        best_dist = float('inf')
        for dp in self.completed_dps:
            d = dp.distance_to(x, y)
            if d < self.decision_min_dist and d < best_dist:
                best_dist = d
                best = dp
        return best

    # ---------- 运动原语 ----------
    def _stop(self):
        self.cmd_pub.publish(Twist())

    def _forward(self, speed=None):
        t = Twist()
        t.linear.x = speed if speed else self.linear_speed
        self.cmd_pub.publish(t)
        self.last_move_time = rospy.Time.now()

    def _turn(self, direction):
        t = Twist()
        t.angular.z = self.angular_speed * direction
        self.cmd_pub.publish(t)

    def _navigate_to(self, target_x, target_y):
        if self.odom is None:
            return False
        x, y, yaw = self._pose()
        dx = target_x - x
        dy = target_y - y
        dist = math.sqrt(dx*dx + dy*dy)
        if dist < self.backtrack_tol:
            self._stop()
            return True
        target_yaw = math.atan2(dy, dx)
        yaw_err = self._angle_diff(target_yaw, yaw)
        t = Twist()
        if abs(yaw_err) > 0.3:
            t.angular.z = self.angular_speed * (1.0 if yaw_err > 0 else -1.0)
        else:
            t.linear.x = min(self.linear_speed * 0.8, dist * 0.5)
            t.angular.z = yaw_err * 1.5
        self.cmd_pub.publish(t)
        self.last_move_time = rospy.Time.now()
        return False

    # ---------- 主循环 ----------
    def run(self):
        while not rospy.is_shutdown():
            if self.scan is None or self.odom is None:
                self.rate.sleep()
                continue

            pose = self._pose()
            if pose is None:
                self.rate.sleep()
                continue
            x, y, yaw = pose

            if self.start_pose is None:
                self.start_pose = pose
                rospy.loginfo("[回溯探索 v4] 起始位置: (%.2f, %.2f)", x, y)

            self._mark_visited(x, y)

            # ===== 卡住检测 =====
            if (rospy.Time.now() - self.last_move_time).to_sec() > self.stall_timeout:
                rospy.logwarn("[回溯探索 v4] 卡住 %.0fs，强制回溯", self.stall_timeout)
                self._stop()
                self._start_backtrack()
                self.last_move_time = rospy.Time.now()

            # ===== 探索完成检测：无新区域访问超过N秒 =====
            if (rospy.Time.now() - self.last_new_visit_time).to_sec() > self.completion_time:
                rospy.loginfo("[回溯探索 v4] 连续 %.0f 秒无新区域，已访问 %d 栅格，探索完成！",
                              self.completion_time, self.total_visited)
                self.state = 'COMPLETE'

            # ===== 状态机 =====
            if self.state == 'FORWARD':
                if self._front_clear():
                    front_d = self._sector_min(0, self.front_half_deg)
                    speed = self.linear_speed if front_d > 1.0 else self.linear_speed * 0.5
                    self._forward(speed)
                else:
                    self._stop()
                    # 总是创建决策点；如果附近有已完成决策点，继承其已尝试方向（避免重复）
                    dp = DecisionPoint(x, y, yaw)
                    nearby = self._find_nearby_completed_dp(x, y)
                    if nearby is not None:
                        dp.tried_directions = set(nearby.tried_directions)
                        rospy.loginfo("[回溯探索 v4] 决策点 #%d @(%.2f, %.2f) 继承附近已完成点的 %d 个方向",
                                      len(self.active_stack) + 1, x, y, len(dp.tried_directions))
                    self.active_stack.append(dp)
                    rospy.loginfo("[回溯探索 v4] 决策点 #%d @(%.2f, %.2f) | 活跃栈=%d 已完成=%d",
                                  len(self.active_stack), x, y,
                                  len(self.active_stack), len(self.completed_dps))
                    self.state = 'TURNING'
                    self.turn_target_deg = None

            elif self.state == 'TURNING':
                dp = self.active_stack[-1] if self.active_stack else None
                if dp is None:
                    # 没有活跃决策点，尝试找方向继续探索
                    temp_dp = DecisionPoint(x, y, yaw)
                    best = self._find_best_direction(temp_dp)
                    if best is not None:
                        dp = temp_dp
                        self.active_stack.append(dp)
                    else:
                        self.state = 'COMPLETE'
                        continue

                if self.turn_target_deg is None:
                    self.turn_target_deg = self._find_best_direction(dp)
                    if self.turn_target_deg is not None:
                        rospy.loginfo("[回溯探索 v4] 决策点选择方向 %d°", self.turn_target_deg)

                if self.turn_target_deg is not None:
                    target_yaw = dp.yaw + self.turn_target_deg * math.pi / 180.0
                    yaw_err = self._angle_diff(target_yaw, yaw)
                    if abs(yaw_err) < 0.15:
                        self._stop()
                        dp.tried_directions.add(self.turn_target_deg)
                        self.turn_target_deg = None
                        if self._front_clear():
                            self.state = 'FORWARD'
                            rospy.loginfo("[回溯探索 v4] 对准完成，前进")
                        else:
                            continue
                    else:
                        self._turn(1.0 if yaw_err > 0 else -1.0)
                else:
                    # 所有方向已尝试，标记完成，回溯
                    dp.completed = True
                    self.completed_dps.append(dp)
                    rospy.loginfo("[回溯探索 v4] 决策点完成，回溯")
                    self._start_backtrack()

            elif self.state == 'BACKTRACKING':
                if self.backtrack_target is None:
                    self.state = 'TURNING'
                    self.turn_target_deg = None
                    continue
                reached = self._navigate_to(self.backtrack_target.x,
                                            self.backtrack_target.y)
                if reached:
                    rospy.loginfo("[回溯探索 v4] 回到决策点 @(%.2f, %.2f)",
                                  self.backtrack_target.x, self.backtrack_target.y)
                    self.backtrack_target = None
                    self.state = 'TURNING'
                    self.turn_target_deg = None

            elif self.state == 'COMPLETE':
                self._stop()
                rospy.loginfo_throttle(5, "[回溯探索 v4] 探索完成！已访问 %d 栅格，可以保存地图了。",
                                       self.total_visited)

            self.rate.sleep()

    def _start_backtrack(self):
        self.turn_target_deg = None
        if len(self.active_stack) > 0:
            self.active_stack.pop()

        if len(self.active_stack) > 0:
            self.backtrack_target = self.active_stack[-1]
            self.state = 'BACKTRACKING'
            rospy.loginfo("[回溯探索 v4] 回溯到决策点 #%d", len(self.active_stack))
        else:
            rospy.loginfo("[回溯探索 v4] 活跃栈空，在当前位置找新方向")
            self.backtrack_target = None
            self.state = 'TURNING'

    @staticmethod
    def _angle_diff(a, b):
        d = a - b
        while d > math.pi:
            d -= 2 * math.pi
        while d < -math.pi:
            d += 2 * math.pi
        return d


if __name__ == '__main__':
    try:
        node = BacktrackExplorerV4()
        node.run()
    except rospy.ROSInterruptException:
        pass
