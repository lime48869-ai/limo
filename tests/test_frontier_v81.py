# -*- coding: utf-8 -*-
"""v8.1 单测：前沿目标点内缩、可达性抗桌椅腿碎裂(移除小障碍块,但不穿连续墙)"""
import sys, math, types
import numpy as np

CLOCK={"t":0.0}
class Stamp:
    def __init__(s,t=0):s.t=float(t)
    def to_sec(s):return s.t
    def __sub__(s,o):return Stamp(s.t-o.t)
    @staticmethod
    def now():return Stamp(CLOCK["t"])
rospy=types.ModuleType("rospy")
class _Any:
    def __init__(s,*a,**k):pass
rospy.init_node=lambda *a,**k:None
rospy.Publisher=lambda *a,**k:types.SimpleNamespace(publish=lambda t:None)
rospy.Subscriber=lambda *a,**k:None
rospy.Rate=lambda h:types.SimpleNamespace(sleep=lambda:None)
rospy.Time=Stamp;rospy.get_param=lambda n,d=None:d
for x in ["loginfo","logwarn","logerr"]:setattr(rospy,x,lambda *a,**k:None)
rospy.loginfo_throttle=lambda *a,**k:None;rospy.logwarn_throttle=lambda *a,**k:None
sys.modules["rospy"]=rospy
for mod in ["nav_msgs","nav_msgs.msg","sensor_msgs","sensor_msgs.msg","geometry_msgs","geometry_msgs.msg","std_msgs","std_msgs.msg"]:
    sys.modules[mod]=types.ModuleType(mod)
sys.modules["std_msgs.msg"].String=sys.modules["std_msgs.msg"].Float32=_Any
sys.modules["nav_msgs.msg"].OccupancyGrid=_Any;sys.modules["nav_msgs.msg"].Odometry=_Any
sys.modules["sensor_msgs.msg"].LaserScan=_Any;sys.modules["geometry_msgs.msg"].Twist=_Any
import importlib.util
import os as _os
_FE = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src", "frontier_explorer.py")
spec = importlib.util.spec_from_file_location("fe", _FE)
fe=importlib.util.module_from_spec(spec);spec.loader.exec_module(fe)

passed=0;total=0
def chk(name,cond,extra=""):
    global passed,total;total+=1
    if cond:passed+=1;print(f"[PASS] {name} {extra}")
    else:print(f"[FAIL] {name} {extra}")
def info(res=0.05,h=40,w=40,origin=-1.0):
    return types.SimpleNamespace(resolution=res,width=w,height=h,
        origin=types.SimpleNamespace(position=types.SimpleNamespace(x=origin,y=origin,z=0)))
def robot():
    CLOCK["t"]=0;r=fe.FrontierExplorerV7();r._cmd=lambda l,a:None;return r

# T1 目标点内缩：前沿贴在上边界(gy=10)，内缩点应明显进入free内部(gy更大、离障碍≥inset)
r=robot()
m=np.full((40,40),-1,dtype=np.int8); m[10:30,5:25]=0
r.map=m;r.map_info=info()
r._update_reachability(-0.5,0.0)
f={'x':0,'y':0,'size':20,'gx':np.arange(5,25),'gy':np.full(20,10)}   # 上边缘前沿
tx,ty=r._travel_point(f)
tgx,tgy=(tx+1)/0.05,(ty+1)/0.05
chk("目标点从边界向free内部内缩≥0.25m", tgy>=10+5, f"边界gy=10 内缩点gy={tgy:.1f}")
gx2,gy2=r._world_to_grid(tx,ty)
chk("内缩点本身离障碍≥goal_inset(EDT>=9格)", r.free_edt[gy2,gx2]>=9, f"EDT={r.free_edt[gy2,gx2]:.1f}")

# T2 抗碎裂：桌椅腿=孤立小障碍块立在free地面上 -> 视为可贴边穿过,左右连通可达
r=robot()
m=np.full((40,40),-1,dtype=np.int8)
m[10:30,0:19]=0; m[10:30,19:22]=0; m[10:30,22:40]=0
for yy in range(10,30,2): m[yy,20]=100     # 中间一列每隔1行一根1格"桌腿"
r.map=m;r.map_info=info();r._update_reachability(-0.5,0.0)
f_right={'x':1,'y':0,'size':9,'gx':np.arange(30,39),'gy':np.full(9,10)}
chk("桌椅腿细缝被桥接->另一侧前沿可达", r._frontier_reachable(f_right)==True, f"label={r.robot_reach_label}")

# T3 连续厚墙(大障碍块)保留 -> 另一侧不可达，不会穿墙
r=robot()
m=np.full((40,40),-1,dtype=np.int8)
m[10:30,0:19]=0; m[10:30,19:22]=100; m[10:30,22:40]=0   # 3列连续墙=60格大块
r.map=m;r.map_info=info();r._update_reachability(-0.5,0.0)
chk("连续厚墙仍判为不可达(不穿墙)", r._frontier_reachable(f_right)==False)

# T4 集成：选点返回的是内缩导航点(带bx/by原始边界)，且落在可达free内
r=robot()
m=np.full((60,80),-1,dtype=np.int8); m[5:55,5:75]=0     # 3.5m×2.5m房间
inf4=types.SimpleNamespace(resolution=0.05,width=80,height=60,
      origin=types.SimpleNamespace(position=types.SimpleNamespace(x=-2,y=-2,z=0)))
r.map=m;r.map_info=inf4;r._update_reachability(0,0)
r.last_map_time=Stamp(-999);r._pose=lambda:(0.0,0.0,0.0)
r.min_frontier_dist=0.3;r.goal_max_dist=20.0
g=r._select_goal()
chk("选点返回内缩导航点且记录原始边界bx/by", g is not None and 'bx' in g,
    "" if g is None else f"导航({g['x']:.2f},{g['y']:.2f}) 边界({g['bx']:.2f},{g['by']:.2f})")
if g is not None:
    gx2,gy2=r._world_to_grid(g['x'],g['y'])
    chk("内缩导航点确实落在free内部", r.map[gy2,gx2]==0 and r.free_edt[gy2,gx2]>=9, f"EDT={r.free_edt[gy2,gx2]:.1f}")

print(f"\n==== {passed}/{total} 通过 ====")
sys.exit(0 if passed==total else 1)
