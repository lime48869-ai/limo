# 语义物体消息（YOLO检测结果 + 地图投影）
string class_name              # 物体类别（bed, chair, sofa, fire, smoke, water, person_fallen等）
float32 confidence             # 检测置信度
geometry_msgs/PointStamped map_position  # 投影到地图坐标系的位置
float32 width                  # 物体在地图中的估计宽度（米）
float32 height                 # 物体在地图中的估计高度（米）
uint8 persistence_layer        # 所属图层：0=动态, 1=半静态, 2=静态
float32 persistence_score      # 持久性分数 0.0-1.0
std_msgs/Header header
