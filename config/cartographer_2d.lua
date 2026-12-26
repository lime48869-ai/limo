-- ============================================================================
-- cartographer_2d.lua   limo_home_guard v10.0  二维 Cartographer 建图配置
-- ----------------------------------------------------------------------------
-- 适用硬件/平台：
--   * 松灵 LIMO 差速小车；Jetson Nano 4GB；Ubuntu18.04 + ROS Melodic
--   * 雷达：YDLIDAR X2L，前向 180°（angle_min=-90°/max=90°），8Hz，话题 /scan，frame laser_link
--   * 正后方为盲区，本配置只订阅单路 LaserScan，不假设后方有激光
-- TF 职责划分：
--   * map -> odom        由本 cartographer_node 发布（建图期唯一来源）
--   * odom->base_link    由 bridge_mapping.launch 内自带的 robot_pose_ekf 发布
--   * 因此 provide_odom_frame=false（绝不重复发 odom->base_link）
-- 调参方向标注：凡带 【Nano降配】 字样的项均为 Jetson Nano 4GB 省 CPU/内存而收紧；
--             实机建图漂移或拖影时可按注释方向回调。
-- 官方默认参考：/opt/ros/melodic/share/cartographer_ros/configuration_files/backpack_2d.lua
-- ============================================================================

-- 引入官方默认子模块，本文件只覆盖需要针对本车定制的字段
include "map_builder.lua"
include "trajectory_builder.lua"

options = {
  map_builder = MAP_BUILDER,
  trajectory_builder = TRAJECTORY_BUILDER,

  -- 坐标系三件套：地图系/跟踪系(机器人基坐标系)/对外发布系
  map_frame = "map",
  tracking_frame = "base_link",
  published_frame = "odom",
  odom_frame = "odom",

  -- provide_odom_frame=false：map->odom 由 cartographer 发，odom->base_link 交给 robot_pose_ekf，
  -- 避免与常驻桥/导航栈里的 ekf 重复发同一段 TF
  provide_odom_frame = false,
  publish_frame_projected_to_2d = true,

  -- 本车为差速轮式：使用轮式里程计，不使用 GPS/路标；IMU 数据不直接进 cartographer
  use_odometry = true,
  use_nav_sat = false,
  use_landmarks = false,

  -- 单激光：只有 1 路 LaserScan（X2L），无多回波/无 3D 点云
  num_laser_scans = 1,
  num_multi_echo_laser_scans = 0,
  num_subdivisions_per_laser_scan = 1,
  num_point_clouds = 0,

  -- TF 外推容差与各帧发布频率（Nano 上略放慢发布，减负）
  lookup_transform_timeout_sec = 0.2,
  submap_publish_period_sec = 0.3,
  pose_publish_period_sec = 0.05,
  trajectory_publish_period_sec = 0.3,

  -- 采样比率：建图全量使用，不降采样
  rangefinder_sampling_ratio = 1.0,
  odometry_sampling_ratio = 1.0,
  fixed_frame_pose_sampling_ratio = 1.0,
  imu_sampling_ratio = 1.0,
  landmarks_sampling_ratio = 1.0,
}

-- ----------------------------------------------------------------------------
-- 全局 MapBuilder：启用 2D 轨迹构建器
-- ----------------------------------------------------------------------------
MAP_BUILDER.use_trajectory_builder_2d = true
-- 【Nano降配】背景线程数由默认(常 4+)收紧到 2，降低并发内存与调度压力
MAP_BUILDER.num_background_threads = 2

-- ----------------------------------------------------------------------------
-- 2D 轨迹构建器：点云范围 / 累计帧 / 匹配 / 子图分辨率
-- ----------------------------------------------------------------------------
-- 【Nano降配】差速小车无可靠 6 轴 IMU 进 cartographer（IMU 已由 robot_pose_ekf 融合进 odom），
-- 关闭 IMU 纯前端，纯靠激光 + 轮速里程；若后续接了可用 IMU 可改 true
TRAJECTORY_BUILDER_2D.use_imu_data = false

-- 单激光量程对齐 YDLIDAR X2L：最近 0.1m、最远 8.0m（X2L 标称约 8m）
TRAJECTORY_BUILDER_2D.min_range = 0.1
TRAJECTORY_BUILDER_2D.max_range = 8.0
-- 打不到东西的射线按 max_range 折算成自由空间
TRAJECTORY_BUILDER_2D.missing_data_ray_length = 8.0

-- 【v10.1.3 关键修复】NumAccumulatedRangeData 由 5 改为 1：
--   X2L 为前向 180° 雷达，建图启动要原地环视一圈。若累积 5 帧才拼 1 帧，
--   环视角速度下 5 帧跨越角度过大、且 range_data_collator 会丢弃“较早的点”，
--   导致门洞/开口方向没被 raytrace 成自由通道，车所在自由域被误圈死、探索器找不到前沿。
--   改为 1 后 8Hz 每帧都参与匹配与 raytrace，环视得到的自由空间完整；
--   节点数量仍由 motion_filter（0.2m/1°）与 submap num_range_data=90 约束，Nano CPU 可控。
TRAJECTORY_BUILDER_2D.num_accumulated_range_data = 1

-- 前端自适应体素滤波（点云抽稀，Nano 上保持默认即可）
TRAJECTORY_BUILDER_2D.adaptive_voxel_filter = {
  max_length = 0.5,
  min_num_points = 200,
  max_range = 50.,
}

-- 开在线相关扫描匹配(前端先做粗相关匹配再上 Ceres)：
-- 室内低速、里程计有漂移时能显著压住累积漂移，CPU 开销可接受，故保持开启
TRAJECTORY_BUILDER_2D.use_online_correlative_scan_matching = true
TRAJECTORY_BUILDER_2D.real_time_correlative_scan_matcher = {
  linear_search_window = 0.1,
  angular_search_window = math.rad(20.),
  translation_delta_cost_weight = 1e-1,
  rotation_delta_cost_weight = 1e-1,
}

-- Ceres 扫描匹配器
TRAJECTORY_BUILDER_2D.ceres_scan_matcher = {
  occupied_space_weight = 1.,
  translation_weight = 10.,
  rotation_weight = 40.,
  ceres_solver_options = {
    use_nonmonotonic_steps = false,
    -- 【Nano降配】前端优化迭代次数收紧，减少单核占用
    max_num_iterations = 15,
    num_threads = 1,
  },
}

-- 运动滤波：移动/转动达到阈值才新增节点，避免原地抖也堆节点
TRAJECTORY_BUILDER_2D.motion_filter = {
  max_time_seconds = 0.5,
  max_distance_meters = 0.2,
  max_angle_radians = math.rad(1.),
}

-- 子图栅格分辨率：0.05m（与 move_base 代价地图 resolution 一致，便于 /map 对齐）
TRAJECTORY_BUILDER_2D.submaps.num_range_data = 90
TRAJECTORY_BUILDER_2D.submaps.grid_options_2d.grid_type = "PROBABILITY_GRID"
TRAJECTORY_BUILDER_2D.submaps.grid_options_2d.resolution = 0.05

-- ----------------------------------------------------------------------------
-- 位姿图 / 回环（POSE_GRAPH）：开回环，定期全局优化消除漂移
-- ----------------------------------------------------------------------------
-- 【Nano降配】每隔多少个节点做一次全局优化。默认 90 偏大，
-- 室内建图节点来得快，改 35 回环更勤、漂移收敛更早；CPU 吃紧可再往 50~70 调
POSE_GRAPH.optimize_every_n_nodes = 35

-- 约束(回环)搜索采样：30% 节点参与约束搜索，室内足够
POSE_GRAPH.constraint_builder.sampling_ratio = 0.3
POSE_GRAPH.constraint_builder.max_constraint_distance = 15.
POSE_GRAPH.constraint_builder.min_score = 0.55
POSE_GRAPH.constraint_builder.global_localization_min_score = 0.6

-- 回环快速相关匹配搜索窗
POSE_GRAPH.constraint_builder.fast_correlative_scan_matcher.linear_search_window = 7.
POSE_GRAPH.constraint_builder.fast_correlative_scan_matcher.angular_search_window = math.rad(30.)
POSE_GRAPH.constraint_builder.fast_correlative_scan_matcher.branch_and_bound_depth = 7

-- 【Nano降配】回环 Ceres 优化线程数收紧，避免与前端/检测抢核
POSE_GRAPH.constraint_builder.ceres_scan_matcher.ceres_solver_options.num_threads = 1

-- 后端整体优化问题的求解线程数（Nano 4GB 给 2 个，足够且不爆内存）
POSE_GRAPH.optimization_problem.ceres_solver_options.num_threads = 2
POSE_GRAPH.optimization_problem.ceres_solver_options.max_num_iterations = 20

-- v10.8.7: permit stationary bootstrap with real measured free-space rays.
-- Do not classify p=0.49 as proven free just to start exploration.
TRAJECTORY_BUILDER_2D.submaps.range_data_inserter.probability_grid_range_data_inserter.insert_free_space = true
TRAJECTORY_BUILDER_2D.submaps.range_data_inserter.probability_grid_range_data_inserter.miss_probability = 0.45

return options
