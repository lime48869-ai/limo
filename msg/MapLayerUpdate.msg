# 地图图层更新消息（创新点2用）
uint8 layer
uint8 LAYER_STATIC=0
uint8 LAYER_SEMI_STATIC=1
uint8 LAYER_DYNAMIC=2

uint8 update_type
uint8 UPDATE_ADD=0
uint8 UPDATE_REMOVE=1
uint8 UPDATE_MOVE=2

geometry_msgs/Point old_position  # 旧位置（MOVE时用）
geometry_msgs/Point new_position  # 新位置
float32 obstacle_radius           # 障碍物半径（米）
string object_class               # 物体类别
float32 persistence_score         # 持久性分数
