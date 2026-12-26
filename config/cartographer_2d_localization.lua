-- ============================================================================
-- cartographer_2d_localization.lua   limo_home_guard v10.5  Cartographer 纯定位配置
-- ----------------------------------------------------------------------------
-- 用途：导航/巡检期 LOCALIZATION=cartographer 时，cartographer_node 用本配置
--       加载 maps/home_map.pbstream 做纯定位（不再建图、不再扩展子图）。
-- 与 cartographer_2d.lua（建图）的差异【仅两处】，其余完全同源，保证选项都在
--       cartographer_ros Melodic apt 1.0.0 已存在：
--         1) TRAJECTORY_BUILDER.pure_localization = true   开启纯定位；
--         2) POSE_GRAPH.optimize_every_n_nodes   = 20       纯定位回环优化频率。
-- TF 职责（与建图一致）：
--   * map -> odom        由 cartographer_node 发布（纯定位模式）
--   * odom->base_link    由 bridge_nav.launch 内共用的 robot_pose_ekf 发布
--   * 因此仍保持 provide_odom_frame=false + use_odometry=true，绝不重复发 odom->base_link
-- 参考官方：cartographer_ros/configuration_files/backpack_2d_localization.lua
--       （include 基础 lua 后仅置 TRAJECTORY_BUILDER.pure_localization=true +
--        POSE_GRAPH.optimize_every_n_nodes=20）。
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

  -- 采样比率：纯定位全量使用，不降采样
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
MAP_BUILDER.num_background_threads = 2

-- ----------------------------------------------------------------------------
-- v10.5 纯定位开关：TRAJECTORY_BUILDER 顶层选项（2D 用 TRAJECTORY_BUILDER_2D 子表，
-- 但 pure_localization 是 trajectory_builder 顶层布尔，与官方 backpack_2d_localization.lua 一致）。
-- 开启后不再新建子图/不扩展地图，只把当前激光与载入的 pbstream 子图匹配，发 map->odom。
-- ----------------------------------------------------------------------------
TRAJECTORY_BUILDER.pure_localization = true

-- ----------------------------------------------------------------------------
-- 2D 轨迹构建器（与建图同源）
-- ----------------------------------------------------------------------------
TRAJECTORY_BUILDER_2D.use_imu_data = false
TRAJECTORY_BUILDER_2D.min_range = 0.1
TRAJECTORY_BUILDER_2D.max_range = 8.0
TRAJECTORY_BUILDER_2D.missing_data_ray_length = 8.0
TRAJECTORY_BUILDER_2D.num_accumulated_range_data = 1

TRAJECTORY_BUILDER_2D.adaptive_voxel_filter = {
  max_length = 0.5,
  min_num_points = 200,
  max_range = 50.,
}

TRAJECTORY_BUILDER_2D.use_online_correlative_scan_matching = true
TRAJECTORY_BUILDER_2D.real_time_correlative_scan_matcher = {
  linear_search_window = 0.1,
  angular_search_window = math.rad(20.),
  translation_delta_cost_weight = 1e-1,
  rotation_delta_cost_weight = 1e-1,
}

TRAJECTORY_BUILDER_2D.ceres_scan_matcher = {
  occupied_space_weight = 1.,
  translation_weight = 10.,
  rotation_weight = 40.,
  ceres_solver_options = {
    use_nonmonotonic_steps = false,
    max_num_iterations = 15,
    num_threads = 1,
  },
}

TRAJECTORY_BUILDER_2D.motion_filter = {
  max_time_seconds = 5.,
  max_distance_meters = 0.2,
  max_angle_radians = math.rad(1.),
}

TRAJECTORY_BUILDER_2D.submaps.num_range_data = 90
TRAJECTORY_BUILDER_2D.submaps.grid_options_2d.grid_type = "PROBABILITY_GRID"
TRAJECTORY_BUILDER_2D.submaps.grid_options_2d.resolution = 0.05

-- ----------------------------------------------------------------------------
-- 位姿图：纯定位模式按官方示例 optimize_every_n_nodes=20（建图期为 35）
-- ----------------------------------------------------------------------------
POSE_GRAPH.optimize_every_n_nodes = 20

POSE_GRAPH.constraint_builder.sampling_ratio = 0.3
POSE_GRAPH.constraint_builder.max_constraint_distance = 15.
POSE_GRAPH.constraint_builder.min_score = 0.55
POSE_GRAPH.constraint_builder.global_localization_min_score = 0.6

POSE_GRAPH.constraint_builder.fast_correlative_scan_matcher.linear_search_window = 7.
POSE_GRAPH.constraint_builder.fast_correlative_scan_matcher.angular_search_window = math.rad(30.)
POSE_GRAPH.constraint_builder.fast_correlative_scan_matcher.branch_and_bound_depth = 7

POSE_GRAPH.constraint_builder.ceres_scan_matcher.ceres_solver_options.num_threads = 1

POSE_GRAPH.optimization_problem.ceres_solver_options.num_threads = 2
POSE_GRAPH.optimization_problem.ceres_solver_options.max_num_iterations = 20

return options
