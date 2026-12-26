# 语义前沿点消息（创新点1用）
geometry_msgs/Point position    # 前沿点在地图中的位置
float32 distance                # 到机器人的距离
float32 information_gain        # 信息增益（可探索未知区域大小）
float32 semantic_weight         # 语义权重（健康风险相关）
float32 cost                    # 综合代价 = alpha*distance + beta*(1/semantic_weight) + gamma*(1/information_gain)
string dominant_semantic_class  # 该前沿附近最主要的语义类别（如 bedroom, kitchen, bathroom）
int32 cluster_id                # 所属前沿簇ID
