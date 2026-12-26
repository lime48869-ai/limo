# -*- coding: utf-8 -*-
"""v7.1 脱困状态机单测：Lv4/总超时终极出口、Lv4转向迟滞（根治结尾左右摇摆卡死）"""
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
rospy.loginfo=rospy.logwarn=rospy.logerr=lambda *a,**k:None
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

class FakeScan:
    def __init__(self, obs, spread=2):
        self.angle_min=-math.pi/2; self.angle_max=math.pi/2
        self.angle_increment=math.radians(1.0)
        n=int((self.angle_max-self.angle_min)/self.angle_increment)+1
        r=np.full(n,8.0)
        for ang_deg,dist in obs:
            idx=int((math.radians(ang_deg)-self.angle_min)/self.angle_increment)
            for d in range(-spread,spread+1):
                if 0<=idx+d<n: r[idx+d]=dist
        self.ranges=r

passed=0; total=0
def chk(name, cond, extra=""):
    global passed,total; total+=1
    if cond: passed+=1; print(f"[PASS] {name} {extra}")
    else: print(f"[FAIL] {name} {extra}")

def new_robot(obs=()):
    CLOCK["t"]=0.0
    r=fe.FrontierExplorerV7()
    for _ in range(3): r.safety.push_scan(FakeScan(list(obs)))
    r.cmds=[]
    r._cmd=lambda lin,ang: r.cmds.append((round(lin,3),round(ang,3)))
    return r

def start_recover(r, level, x=0.0, y=0.0, yaw=0.0):
    CLOCK["t"]=0.0
    r.recover_level=level
    r.recover_start_time=Stamp(0.0); r.recover_total_start=Stamp(0.0)
    r.recover_enter_pose=(x,y); r.clear_since=None
    r.current_goal={'x':5.0,'y':0.0}
    if level>=4:
        r.uturn_start_yaw=math.pi-yaw      # 掉头目标=start+pi，对准后|err|≈0
        r.lv4_escape_dir=0; r.lv4_forward_since=None

# T1: Lv4 掉头后 15s 仍无法离开(>lv4_max_dur14) -> 终极放弃，回SELECT_GOAL换目标
r=new_robot([(0,0.2)])
start_recover(r,4,x=3.3,y=-0.1,yaw=0.0)
CLOCK["t"]=15.0
r._recover(3.3,-0.1,0.0)
chk("Lv4超时放弃当前目标", r.current_goal is None and r.state=='SELECT_GOAL' and r.recover_level==0)
chk("放弃时冷却该前沿+标记不可达", len(r.goal_cooldowns)==1 and len(r.deadend_blacklist)==1)

# T2: 脱困总超时(任意级别,这里Lv2,total=41>40) -> 同样兜底放弃，不会一直升级卡死
r=new_robot([(0,0.2)])
start_recover(r,2,x=1.0,y=0.0)
CLOCK["t"]=41.0
r._recover(1.0,0.0,0.0)
chk("脱困总超时兜底放弃(任意级别)", r.current_goal is None and r.state=='SELECT_GOAL', f"lvl={r.recover_level}")

# T3: Lv4对准但前方堵，连续多帧 -> 避让方向一旦锁定就恒定，角速度不再左右跳变
r=new_robot([(0,0.2),(-30,0.25)])   # 正前/右前堵，左侧空，应锁定左转
start_recover(r,4,x=0.0,y=0.0,yaw=0.0)
CLOCK["t"]=1.0
angs=[]
for _ in range(8):
    r._recover(0.0,0.0,0.0)
    angs.append(r.lv4_escape_dir)
turn=[a for (lin,a) in r.cmds]
chk("Lv4避让方向锁定不反复(迟滞)", len(set(angs))==1 and angs[0]==1, f"dirs={set(angs)}")
chk("锁定后每帧转向同号(不左右摇摆)", all(a>0 for a in turn) and len(turn)==8, f"turn={turn[:4]}")

# T4: Lv4掉头未对准阶段，转向方向由err唯一确定，不会因VFH每帧重选而抖动
r=new_robot([])
start_recover(r,4,x=0.0,y=0.0,yaw=0.0)   # start_yaw=pi，当前yaw=0其实已对准；改成未对准
r.uturn_start_yaw=0.0                    # 目标朝向=pi，当前yaw=0，err=pi>0.2 -> 正向掉头
CLOCK["t"]=1.0
r._recover(0.0,0.0,0.0)
chk("Lv4掉头中只朝一个方向转", r.cmds[-1][0]==0.0 and r.cmds[-1][1]>0, f"cmd={r.cmds[-1]}")

# T5(v8.7): 远目标 + 已脱困到Lv2 + 21s仅接近0.2m(<0.5) -> 判定幽灵/不可达，提前放弃，不空耗40s
r=new_robot([])
r.current_goal={'x':3.0,'y':0.0}; r.goal_start_dist=3.0; r.goal_start_time=Stamp(0.0)
r.recover_level=2; r.recover_enter_pose=None
CLOCK["t"]=21.0
ab=r._check_goal_no_progress(0.2,0.0)
chk("远目标Lv2无进展->提前放弃", ab and r.current_goal is None and r.state=='SELECT_GOAL')

# T6(v8.7): 同样21s但已接近1.0m(≥0.5) -> 正在有效绕障逼近，不放弃
r=new_robot([])
r.current_goal={'x':3.0,'y':0.0}; r.goal_start_dist=3.0; r.goal_start_time=Stamp(0.0)
r.recover_level=2; r.recover_enter_pose=None
CLOCK["t"]=21.0
chk("朝目标有实质接近->不放弃", r._check_goal_no_progress(1.0,0.0)==False and r.current_goal is not None)

# T7(v8.7): 还在Lv1(仅原地找向)阶段，即使无进展也不提前判死，给转向/沿墙机会
r=new_robot([])
r.current_goal={'x':3.0,'y':0.0}; r.goal_start_dist=3.0; r.goal_start_time=Stamp(0.0)
r.recover_level=1; r.recover_enter_pose=None
CLOCK["t"]=21.0
chk("Lv1阶段不启用快速判死", r._check_goal_no_progress(0.2,0.0)==False and r.current_goal is not None)

# T8(v8.7): 临门一脚的近目标(≤1.5m)不启用快速判死，避免误杀
r=new_robot([])
r.current_goal={'x':1.2,'y':0.0}; r.goal_start_dist=1.2; r.goal_start_time=Stamp(0.0)
r.recover_level=2; r.recover_enter_pose=None
CLOCK["t"]=21.0
chk("近目标不启用快速判死", r._check_goal_no_progress(0.0,0.0)==False and r.current_goal is not None)

print(f"\n==== {passed}/{total} 通过 ====")
sys.exit(0 if passed==total else 1)
