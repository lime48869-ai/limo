# 告警事件消息
uint8 alert_type
uint8 ALERT_FALL=0          # 老人摔倒
uint8 ALERT_FIRE=1          # 火灾
uint8 ALERT_SMOKE=2         # 烟雾
uint8 ALERT_WATER_LEAK=3    # 漏水
uint8 ALERT_INTRUDER=4      # 陌生人
uint8 ALERT_LOW_BATTERY=5   # 低电量
uint8 ALERT_ROBOT_STUCK=6   # 机器人被困

float32 confidence          # 告警置信度
geometry_msgs/PoseStamped location  # 告警发生位置
string description          # 描述文本
sensor_msgs/Image snapshot  # 现场截图（可选）
std_msgs/Header header
