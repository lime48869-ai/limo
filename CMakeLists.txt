cmake_minimum_required(VERSION 3.0.2)
project(limo_home_guard)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  rospy
  std_msgs
  geometry_msgs
  nav_msgs
  sensor_msgs
  actionlib
  actionlib_msgs
  message_generation
  tf
  tf2_ros
  move_base
  move_base_msgs
  amcl
  map_server
  costmap_2d
  cv_bridge
  image_transport
)

## 自定义消息
add_message_files(
  FILES
  PatrolStatus.msg
  SemanticFrontier.msg
  SemanticObject.msg
  MapLayerUpdate.msg
  AlertEvent.msg
)

## 自定义服务
add_service_files(
  FILES
  SetPatrolMode.srv
  SetExploreMode.srv
  GetMapLayer.srv
)

generate_messages(
  DEPENDENCIES
  std_msgs
  geometry_msgs
  nav_msgs
  sensor_msgs
)

catkin_package(
  CATKIN_DEPENDS
    roscpp rospy std_msgs geometry_msgs nav_msgs sensor_msgs
    actionlib actionlib_msgs message_runtime tf tf2_ros
    move_base move_base_msgs amcl map_server costmap_2d
    cv_bridge image_transport
)

###########
## Build ##
###########

include_directories(${catkin_INCLUDE_DIRS})

## C++ 节点（性能关键部分，后续按需启用）
# add_executable(patrol_state_machine src/patrol_state_machine.cpp)
# target_link_libraries(patrol_state_machine ${catkin_LIBRARIES})
# add_dependencies(patrol_state_machine ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})

#############
## Install ##
#############

# 旧 app_bridge.py 已禁用：旧协议直发 /cmd_vel，不作为部署节点安装，不能共用8889。
catkin_install_python(PROGRAMS
  src/patrol_state_machine.py
  src/yolo_detector.py
  src/tcp_control_server.py
  src/coco_dnn.py
  src/detection_server.py
  src/semantic_mapper.py
  src/semantic_frontier_explorer.py
  src/multi_layer_map.py
  src/dynamic_patrol_planner.py
  src/semantic_labeler.py
  src/explore_monitor.py
  src/backtrack_explorer.py
  src/frontier_explorer.py
  src/frontier_explorer_v10.py
  src/cmd_vel_safety_gate.py
  src/laser_safety_stop.py
  src/motion_mode_manager.py
  src/simple_tf.py
  scripts/record_waypoints.py
  src/recognition_evidence.py
  src/visual_servo_core.py
  src/object_approach.py
  src/cruise_planner.py
  src/task_progress.py
  src/motion_watchdog.py
  src/local_escape.py
  src/local_pose_seed.py
  src/global_pose_seed.py
  src/patrol_route_planner.py
  src/patrol_scheduler.py
  src/entry_policy.py
  src/swept_retreat.py
  src/scan_alignment.py
  src/retreat_trail.py
  src/diagnose_scan.py
  src/visual_servo_docking.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/launch
)

install(DIRECTORY config/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/config
)

install(DIRECTORY maps/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/maps
)

# 可选的本地兼容库不存在时不阻断安装。
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/lib")
  install(DIRECTORY lib/
    DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/lib
  )
endif()

install(DIRECTORY models/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/models
)

install(DIRECTORY scripts/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/scripts
  USE_SOURCE_PERMISSIONS
  FILES_MATCHING PATTERN "*.sh" PATTERN "*.py"
)

# 已安装的第三方安装脚本也需要随包源码作为离线构建来源。
install(DIRECTORY third_party/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/third_party
  USE_SOURCE_PERMISSIONS
)

install(FILES BUILD_REVISION.txt DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
