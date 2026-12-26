# -*- coding: utf-8 -*-
"""v8 选点层单测：free连通域可达性过滤、失败冷却指数退避、困局检测与强制换区"""
import sys, math, types
import numpy as np

CLOCK = {"t": 0.0}
class Stamp:
    def __init__(self, t=0.0): self.t = float(t)
    def to_sec(self): return self.t
    def __sub__(self, o): return Stamp(self.t - o.t)
    @staticmethod
    def now(): return Stamp(CLOCK["t"])

rospy = types.ModuleType("rospy")
class _Any:
    def __init__(self,*a,**k): pass
rospy.init_node=lambda *a,**k:None
rospy.Publisher=lambda *a,**k:types.SimpleNamespace(publish=lambda t:None)
rospy.Subscriber=lambda *a,**k:None
class _Rate:
    def sleep(self): pass
rospy.Rate=lambda hz:_Rate()
rospy.Time=Stamp
rospy.get_param=lambda n,d=None:d
_logs=[]
rospy.loginfo=lambda *a,**k:_logs.append(a)
rospy.logwarn=lambda *a,**k:_logs.append(a)
rospy.logerr=lambda *a,**k:_logs.append(a)
def _th(n,*a,**k): pass
rospy.logwarn_throttle=_th; rospy.loginfo_throttle=_th
sys.modules["rospy"]=rospy
for mod in ["nav_msgs","nav_msgs.msg","sensor_msgs","sensor_msgs.msg","geometry_msgs","geometry_msgs.msg","std_msgs","std_msgs.msg"]:
    sys.modules[mod]=types.ModuleType(mod)
sys.modules["std_msgs.msg"].String=sys.modules["std_msgs.msg"].Float32=_Any
sys.modules["nav_msgs.msg"].OccupancyGrid=_Any; sys.modules["nav_msgs.msg"].Odometry=_Any
sys.modules["sensor_msgs.msg"].LaserScan=_Any
class Twist:
    def __init__(self): self.linear=types.SimpleNamespace(x=0.0); self.angular=types.SimpleNamespace(z=0.0)
sys.modules["geometry_msgs.msg"].Twist=Twist

import importlib.util
import os as _os
_FE = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src", "frontier_explorer.py")
spec = importlib.util.spec_from_file_location("fe", _FE)
fe=importlib.util.module_from_spec(spec); spec.loader.exec_module(fe)

passed=0; total=0
def chk(name, cond, extra=""):
    global passed,total; total+=1
    if cond: passed+=1; print(f"[PASS] {name} {extra}")
    else: print(f"[FAIL] {name} {extra}")

def new_robot():
    CLOCK["t"]=0.0
    r=fe.FrontierExplorerV8() if hasattr(fe,"FrontierExplorerV8") else fe.FrontierExplorerV7()
    r._cmd=lambda lin,ang: None
    return r

# ---------- 构造合成地图：左房/右房被一道墙隔开，互不通 ----------
def split_rooms_map():
    h=w=40; res=0.1; origin=-2.0
    m=np.full((h,w), -1, dtype=np.int8)
    m[10:29, 0:19]=0      # 左房 free
    m[:, 19:21]=100       # 竖墙 occupied
    m[10:29, 21:40]=0     # 右房 free（与左房不连通）
    info=types.SimpleNamespace(resolution=res, width=w, height=h,
        origin=types.SimpleNamespace(position=types.SimpleNamespace(x=origin,y=origin,z=0)))
    return m, info

# T1 可达性：机器人在左房，左房前沿可达、墙后右房前沿不可达
r=new_robot()
m,info=split_rooms_map(); r.map=m; r.map_info=info
r._update_reachability(-1.1,-0.1)     # 机器人在左房(格9,19)
f_left ={'x':-1.1,'y':-1.0,'size':5,'gx':np.array([5,6,7]),'gy':np.array([10,10,10])}
f_right={'x':1.1,'y':-1.0,'size':5,'gx':np.array([30,31,32]),'gy':np.array([10,10,10])}
chk("同连通域前沿可达", r._frontier_reachable(f_left)==True)
chk("墙后(另一连通域)前沿判为不可达", r._frontier_reachable(f_right)==False,
    f"L={r.robot_reach_label}")

# T2 集成：_select_goal 只会选左房前沿，绝不选墙后右房
r.last_map_time=Stamp(-999)
r._pose=lambda:(-1.1,-0.1,0.0)
r.min_frontier_dist=0.2; r.goal_max_dist=20.0
g=r._select_goal()
chk("选点结果落在机器人可达的左房(wx<-0.1)", g is not None and g['x'] < -0.1,
    f"选中x={None if g is None else round(g['x'],2)}")

# T3 失败冷却：指数退避、临时非永久、第3次长期屏蔽
r=new_robot()
f1=r._add_cooldown(1.0,0.0,0.0)
chk("首次失败计数=1", f1==1)
chk("冷却期内(10s<45s)被屏蔽", r._in_cooldown(1.1,0.0,10.0)==True)
chk("冷却过后(46s>45s)可再选(没建完还会回来)", r._in_cooldown(1.1,0.0,46.0)==False)
f2=r._add_cooldown(1.05,0.0,46.0)
chk("同区域再次失败计数=2 冷却翻倍90s", f2==2 and r._cooldown_secs(2)==90.0)
chk("翻倍冷却期内屏蔽", r._in_cooldown(1.0,0.0,80.0)==True)
f3=r._add_cooldown(1.0,0.0,140.0)
chk("第3次失败转长期屏蔽", f3==3 and r._cooldown_secs(3)==float('inf') and r._in_cooldown(1,0,99999)==True)
chk("ignore可强制忽略冷却(最终兜底级)", r._in_cooldown(1,0,10.0,ignore=True)==False)

# T4 困局检测：连续3次失败都在小区域 -> 形成困局；分散则不形成
r=new_robot()
for p in [(0,0),(0.5,0.3),(0.2,-0.4)]: r._record_fail(*p)
chk("连续3次困在2.5m内 -> 形成困局区", r.stuck_region is not None)
r2=new_robot()
for p in [(0,0),(5,0),(10,0)]: r2._record_fail(*p)
chk("失败点分散 -> 不误判困局", r2.stuck_region is None)

# T5 困局逃逸打分：离困局中心远的前沿得分更高（战略性离开）
r.stuck_region={'x':0.0,'y':0.0}
near={'x':1.0,'y':0.0,'size':20,'gx':np.array([1]),'gy':np.array([1])}
far ={'x':8.0,'y':0.0,'size':20,'gx':np.array([1]),'gy':np.array([1])}
s_near=r._score_frontier(near,0,0,0,True)
s_far =r._score_frontier(far ,0,0,0,True)
chk("困局期远处前沿得分高于近处", s_far>s_near, f"近{s_near:.2f} 远{s_far:.2f}")

# T6 到达困局外前沿 -> 清除困局与失败记忆
esc=r._note_goal_reached(8.0,0.0)
chk("走出困局区后清除困局状态", esc and r.stuck_region is None and len(r.fail_goals)==0)

# T7(v8.7) 就近蚕食：近(1.2m)小簇 与 远(2.8m)超大簇并存，正常模式必须选近的(旧逻辑会被大簇信息增益带到远点)
r=new_robot()
def mock_select(robot, fronts, pose=(0.0,0.0,0.0)):
    robot.last_map_time=Stamp(-999)
    robot._pose=lambda: pose
    robot._update_reachability=lambda *a: None
    robot._detect_frontiers=lambda: fronts
    robot._travel_point=lambda f:(f['x'],f['y'])
    robot._free_ratio=lambda x,y:0.9
    robot._frontier_reachable=lambda f:True
    return robot._select_goal()
def frpt(x,y,size): return {'x':float(x),'y':float(y),'size':size,
                            'gx':np.array([1]),'gy':np.array([1])}
g=mock_select(r,[frpt(1.2,0.0,10), frpt(2.8,0.0,300)])
chk("就近蚕食:有近有远选近的", g is not None and abs(g['x']-1.2)<0.01,
    f"选中x={None if g is None else round(g['x'],2)}")

# T8(v8.7) 困局逃逸近距上限：3m内不同方向点 与 5m外超大幽灵点并存，逃逸不得选超过escape_max(3.5)的远点
r=new_robot()
r.stuck_region={'x':0.0,'y':0.0}     # 进入困局逃逸；困局区半径region_radius=2.5
g=mock_select(r,[frpt(3.0,0.0,50), frpt(5.0,0.0,300)])
chk("困局逃逸不选>escape_max的幽灵远点", g is not None and abs(g['x']-3.0)<0.01,
    f"选中x={None if g is None else round(g['x'],2)}")

# T9(v8.8) 永久判死点(fails≥3)即便在困局逃逸/级3兜底(忽略冷却+可达性)也绝不再选
r=new_robot()
r.stuck_region={'x':-5.0,'y':-5.0}     # 困局中心放远处，候选点不在困局区内
r.goal_cooldowns=[{'x':1.0,'y':0.0,'t0':-9999.0,'fails':3}]  # 永久冷却(冷却-1s)
g=mock_select(r,[frpt(1.0,0.0,200)])
chk("永久判死点任何等级都不重选", g is None, f"竟选中={None if g is None else (round(g['x'],2),round(g['y'],2))}")

# T10(v8.8) 激光物理门：近距两个候选，左前方激光堵死(0.2m)、右前方开阔(2m)，必须选开阔方向、过滤物理堵方向
r=new_robot()
r.scan=object()
r._laser_clear_toward=lambda wx,wy,x,y,yaw: (0.2 if wy>0 else 2.0)
g=mock_select(r,[frpt(1.2,0.6,200), frpt(1.2,-0.6,50)])
chk("近距激光堵死方向被过滤,选开阔方向", g is not None and g['y']<0,
    f"选中y={None if g is None else round(g['y'],2)}")

# T11(v8.8) 环视/行进记录最开阔出口：更大净空才覆盖，更小净空不覆盖
r=new_robot(); r.scan=object()
r.safety.path_clearance=lambda heading_bias=0.0,lookahead=None: 1.5
r._update_open_exit(0.3)
ok1=abs(r.open_exit_yaw-0.3)<1e-6 and abs(r.open_exit_clear-1.5)<1e-6
r.safety.path_clearance=lambda heading_bias=0.0,lookahead=None: 0.5
r._update_open_exit(1.0)
ok2=abs(r.open_exit_yaw-0.3)<1e-6   # 0.5<1.5 不应覆盖
chk("开阔出口只记录净空最大的航向", ok1 and ok2, f"yaw={r.open_exit_yaw},clr={round(r.open_exit_clear,2)}")

# T12(v8.8) 地图有可达开口却被激光门/冷却连续挡住选不到 -> 5s后主动朝开阔出口脱困，不原地停着
r=new_robot(); r.scan=object(); r.open_exit_yaw=1.0
r._pose=lambda:(0.0,0.0,0.0); r._yaw=lambda:0.0
r._select_goal=lambda:None
r._detect_frontiers=lambda:[{'gx':np.array([1]),'gy':np.array([1])}]
r._frontier_reachable=lambda f:True
CLOCK["t"]=0.0; r._state_select(); ok_a=(r.recover_level==0)
CLOCK["t"]=6.0; r._state_select(); ok_b=(r.recover_level==1)
chk("激光门挡死但地图有开口->5s主动突围", ok_a and ok_b, f"lv={r.recover_level}")

print(f"\n==== {passed}/{total} 通过 ====")
sys.exit(0 if passed==total else 1)
