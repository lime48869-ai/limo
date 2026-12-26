# -*- coding: utf-8 -*-
"""v8.2 单测：开阔锚点记录/选择、Lv3朝来路锚点撤出、Lv1转向锁定、窄缝蠕行"""
import sys, math, types
import numpy as np

CLOCK={"t":0.0}
class Stamp:
    def __init__(s,t=0.0):s.t=float(t)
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
rospy.loginfo=rospy.logwarn=rospy.logerr=lambda *a,**k:None
rospy.loginfo_throttle=rospy.logwarn_throttle=lambda *a,**k:None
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

class FakeScan:
    def __init__(s,obs):
        s.angle_min=-math.pi/2;s.angle_max=math.pi/2;s.angle_increment=math.radians(1.0)
        n=int((s.angle_max-s.angle_min)/s.angle_increment)+1;r=np.full(n,8.0)
        for ad,dist in obs:
            i=int((math.radians(ad)-s.angle_min)/s.angle_increment)
            for d in range(-2,3):
                if 0<=i+d<n:r[i+d]=dist
        s.ranges=r
passed=0;total=0
def chk(n,c,e=""):
    global passed,total;total+=1
    if c:passed+=1;print(f"[PASS] {n} {e}")
    else:print(f"[FAIL] {n} {e}")
def robot(obs=()):
    CLOCK["t"]=0.0;r=fe.FrontierExplorerV7()
    for _ in range(3):r.safety.push_scan(FakeScan(list(obs)))
    r.cmds=[];r._cmd=lambda l,a:r.cmds.append((round(l,3),round(a,3)))
    return r

# T1 开阔锚点：只在足够开阔时记录、按间隔稀疏
r=robot([])
r._record_open_anchor(0,0,1.5)
r._record_open_anchor(0.1,0,1.5)     # 间隔<0.5，不新增
r._record_open_anchor(0.6,0,1.5)     # 间隔够，新增
r._record_open_anchor(1.2,0,0.4)     # 不够开阔，不记
chk("开阔锚点只记开阔点且按0.5m稀疏", len(r.open_anchors)==2, f"{r.open_anchors}")

# T2 撤出锚点选择：太近(<0.8)/太远(>3.5)排除，取合适范围内最近
r=robot([])
r.open_anchors=[(0.3,0.0),(1.5,0.0),(5.0,0.0)]
g=r._pick_retreat_goal(0,0)
chk("撤出锚点取0.8~3.5m内最近点", g is not None and abs(g[0]-1.5)<1e-6, f"{g}")

# T3 Lv3 朝身后来路锚点整体转向(不被VFH±70°限制)，转向方向恒定不抖
r=robot([])
r.open_anchors=[(-1.5,0.0)]          # 来路在车身后方(-x)，车当前朝+x(yaw=0)
r.current_goal={'x':3.0,'y':0.0}
r.recover_level=2;r.recover_start_time=Stamp(0);r.recover_total_start=Stamp(0);r.recover_enter_pose=(0,0)
CLOCK["t"]=1.0;r._enter_recover(0,0)  # 升到Lv3并选锚点
chk("Lv3选中身后开阔锚点", r.retreat_goal is not None and abs(r.retreat_goal[0]+1.5)<1e-6, f"{r.retreat_goal}")
turns=[]
for _ in range(6):
    CLOCK["t"]+=0.2;r._recover(0,0,0.0);turns.append(r.cmds[-1])
chk("Lv3整体转向对准来路(原地转、方向恒定)", all(l==0.0 and a>0 for l,a in turns), f"{turns[:3]}")

# T4 Lv1 转向锁定：前方堵、左侧空，连续多帧锁定同一转向，不逐帧左右跳
r=robot([(0,0.22),(-35,0.22)])       # 正前/右前堵
r.current_goal={'x':3.0,'y':0.0}
r.recover_level=0
CLOCK["t"]=0.0;r._enter_recover(0,0)  # 进Lv1
dirs=[]
for _ in range(8):
    CLOCK["t"]+=0.2;r._recover(0,0,0.0);dirs.append(r.lv1_escape_dir)
chk("Lv1转向方向锁定不逐帧跳变", len(set(dirs))==1 and dirs[0]!=0, f"{set(dirs)}")

# T5 窄缝蠕行：Lv2 净空0.26(在0.24~0.28之间)应以蠕行速度前进，而非原地转
r=robot([(0,0.26)])
r.current_goal={'x':3.0,'y':0.0}
r.recover_level=1;r.recover_start_time=Stamp(0);r.recover_total_start=Stamp(0);r.recover_enter_pose=(0,0)
CLOCK["t"]=6.0;r._enter_recover(0,0)  # 升到Lv2并锁定沿墙方向
CLOCK["t"]=7.0;r._recover(0,0,0.0)
lin,ang=r.cmds[-1]
chk("Lv2窄缝以蠕行速度0.06前移(不被0.28锁死)", abs(lin-0.06)<1e-6, f"cmd={r.cmds[-1]}")

# T6 硬底线：净空0.18<蠕行线0.24，Lv2只转向不前进(绝不撞)
r=robot([(0,0.18)])
r.current_goal={'x':3.0,'y':0.0}
r.recover_level=1;r.recover_start_time=Stamp(0);r.recover_total_start=Stamp(0);r.recover_enter_pose=(0,0)
CLOCK["t"]=6.0;r._enter_recover(0,0)
CLOCK["t"]=7.0;r._recover(0,0,0.0)
chk("净空<0.24硬底线只转向不前进", r.cmds[-1][0]==0.0, f"cmd={r.cmds[-1]}")

print(f"\n==== {passed}/{total} 通过 ====")
sys.exit(0 if passed==total else 1)
