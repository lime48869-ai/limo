# 火焰 / 烟雾检测模型（巡检阶段）

放到本目录的文件名：**best.pt**

- 模型：你自己训练的火焰/烟雾 YOLOv8 权重
- 作用：自动巡检时识别明火(flame/fire)、烟雾(smoke)，触发火灾告警
- 放置（小车，路径按你权重实际位置改）：
  ```bash
  cp /home/agilex/agilex/models/best.pt ~/agilex_ws/src/limo_home_guard/models/fire/best.pt
  ```
- 要求：模型类别名(names)里包含 fire/flame/smoke 之一即可被正确识别为危险；
  若类名是中文或数字，请在 `detection_server.py` 的 FIRE_KEYWORDS 中补充关键字。
- 若该文件缺失，巡检时火灾检测会被跳过并打印警告，不影响摔倒检测等其它功能。
