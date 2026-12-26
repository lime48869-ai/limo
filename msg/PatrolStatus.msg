# 巡检状态消息
uint8 mode
uint8 MODE_IDLE=0
uint8 MODE_AUTO_PATROL=1
uint8 MODE_REMOTE_CONTROL=2
uint8 MODE_RETURNING_TO_CHARGE=3
uint8 MODE_EXPLORING=4
uint8 MODE_OBSTACLE_EVASION=5

uint8 status
uint8 STATUS_OK=0
uint8 STATUS_LOW_BATTERY=1
uint8 STATUS_OBSTACLE_BLOCKED=2
uint8 STATUS_ALERT_DETECTED=3
uint8 STATUS_LOST=4

float32 battery_voltage      # 电池电压
float32 patrol_progress      # 当前巡检进度 0.0-1.0
int32 current_waypoint_index # 当前航点索引
int32 total_waypoints        # 总航点数
geometry_msgs/PoseStamped current_pose  # 当前位姿
string message               # 状态描述文本
