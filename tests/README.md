# limo_home_guard 离线单元测试

这些测试**只验证 `src/frontier_explorer.py` 的算法逻辑**（安全过滤、前沿选点、脱困、完成收尾），
用 mock 的 `rospy` 直接加载源码，**不需要 roscore、不连雷达/底盘、不会驱动小车**，在你的电脑和小车上都能跑。

## 怎么运行

```bash
# 进入功能包目录
cd ~/agilex_ws/src/limo_home_guard

# 小车上建议在 client-py38 环境（含 numpy/scipy）
conda activate client-py38

# 跑全部测试
python3 tests/run_tests.py

# 只跑某一个
python3 tests/run_tests.py test_safety_filter.py
```
全部通过会打印 `结果：8/8 个测试文件通过`，返回码 0；有用例失败返回码 1。
> Windows 开发机上同理：`python tests\run_tests.py`（需本机装有 numpy、scipy）。

## 各文件测什么

| 文件 | 用例数 | 覆盖内容 |
|---|---|---|
| `test_safety_filter.py` | 10 | 五扇区安全层、三级避障（硬停0.20/停0.28/减速0.45）、多帧取最小 |
| `test_frontier_selection.py` | 20 | 前沿打分、可达性、失败冷却、困局换区；v8.7 就近蚕食；v8.8 永久禁区不重选、激光门过滤堵方向、开阔出口、主动突围 |
| `test_frontier_v81.py` | 6 | 启动环视、目标点内缩、移除小孤立障碍抗碎裂 |
| `test_recovery_v82.py` | 7 | 开阔面包屑锚点、转向锁定、窄缝蠕行撤出 |
| `test_recovery_abort.py` | 10 | 脱困总超时、放弃目标的终极出口；v8.7 朝远目标无进展快速判死 |
| `test_finish_v83.py` | 15 | 完成连续确认、手动 finish 收尾、状态广播、**脱困中 finish 必须立即停车** |
| `test_stall_complete.py` | 12 | v8.6 自主完成：停滞+全局无"有效可达开口"才完成；核心回归=被困(连败)但仍有大开口时不许停；碎边/不可站人/不可达不算开口；最大时长兜底；增长阈值 |
| `test_tf_pose_v85.py` | 5 | v8.5 位姿优先 map->base_link TF、异常/无 TF 回退 odom、坐标系一致性 |

合计 85 个用例。

## 维护约定
- **改完 `src/frontier_explorer.py` 后，先跑 `run_tests.py` 全绿再上车测试**，避免把逻辑回归带到实车。
- 新增/修改算法行为时，在对应 `test_*.py` 里补一条用例（脚本自带极简 mock，无需引入 pytest/gtest）。
- 测试通过相对路径 `../src/frontier_explorer.py` 加载源码，整个包拷到任意路径/任意机器都能跑，不要在测试里写死绝对路径。
- 这些是**纯 Python 离线测试，不参与 `catkin_make`**，也不影响正常 roslaunch 运行。
