# -*- coding: utf-8 -*-
"""v7 几何安全层单测：验证 footprint 通道净空、急停不僵死、避让选向"""
import sys, math, types
import numpy as np

rospy = types.ModuleType("rospy")
class _Any:
    def __init__(self,*a,**k): pass
rospy.init_node=lambda *a,**k:None
rospy.Publisher=lambda *a,**k:types.SimpleNamespace(publish=lambda t:None)
rospy.Subscriber=lambda *a,**k:None
class _Rate:
    def sleep(self): pass
rospy.Rate=lambda hz:_Rate()
rospy.Time=types.SimpleNamespace(now=lambda:types.SimpleNamespace(to_sec=lambda:0.0))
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
SF=fe.SafetyFilter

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

def make(obs):
    sf=SF(lambda:None)
    for _ in range(3): sf.push_scan(FakeScan(obs))
    return sf

passed=0; total=0
def chk(name, cond, extra=""):
    global passed,total; total+=1
    if cond: passed+=1; print(f"[PASS] {name} {extra}")
    else: print(f"[FAIL] {name} {extra}")

# 1. 斜侧点(-55°,0.32，横向0.262>半宽0.22，在车体通道外) + 正前0.6空 -> 直行能走
sf=make([(-55,0.32),(0,0.60)])
sl,sa,st=sf.filter(0.2,0.0)
chk("斜侧障碍不挡直行(几何投影)", st=="FREE" and sl>0.1, f"->lin{sl:.2f} {st}")

# 2. 正前0.15在通道内 -> EMERGENCY 且保留转向(不返回0,0僵死)
sf=make([(0,0.15)])
sl,sa,st=sf.filter(0.2,0.0)
chk("正前0.15急停且不锁转向", st=="EMERGENCY" and sl==0.0 and abs(sa)>0.05, f"->({sl:.2f},{sa:.2f}) {st}")

# 3. 正前0.25 -> STOP
sf=make([(0,0.25)]); sl,sa,st=sf.filter(0.2,0.0)
chk("正前0.25停止前进", st=="STOP" and sl==0.0, f"->{st}")

# 4. 正前0.40 -> SLOW 减速
sf=make([(0,0.40)]); sl,sa,st=sf.filter(0.2,0.0)
chk("正前0.40减速", st=="SLOW" and abs(sl-0.1)<1e-6, f"->lin{sl:.2f} {st}")

# 5. 正前1m -> FREE 全速
sf=make([(0,1.0)]); sl,sa,st=sf.filter(0.2,0.0)
chk("正前1m正常", st=="FREE" and abs(sl-0.2)<1e-6, f"->{st}")

# 6. 急停避让方向：正前堵+左侧堵(45°,0.2)+右侧空 -> 应向右转(ang<0)
sf=make([(0,0.15),(40,0.2),(50,0.2)])
sl,sa,st=sf.filter(0.2,0.0)
chk("左堵右空时向右避让", sa< -0.05, f"->ang{sa:.2f} {st}")

# 7. 原地旋转(lin=0)即使正前贴墙也不拦 -> 一定能转身
sf=make([(0,0.10)]); sl,sa,st=sf.filter(0.0,0.4)
chk("原地转向永不被拦", abs(sa-0.4)<1e-6 and sl==0.0, f"->({sl:.2f},{sa:.2f}) {st}")

# 8. 窄门：两侧0.2在车宽外(±60°,横向0.173<0.22? 0.2sin60=0.173<0.22 在内) -> 通道净空判正前
#    改为门柱在±70°(横向0.2*sin70=0.188<0.22 仍内)，验证门柱纵向0.2cos70=0.068很近会被算入->停
sf=make([(-70,0.2),(70,0.2),(0,1.0)])
clr=sf.path_clearance()
chk("斜门柱按几何投影计入通道", clr<0.3, f"净空{clr:.2f}")

# 9. VFH：正前0.35堵、右前-30°0.25堵、左前30°1.5空 -> 选正角（障碍需在车体半宽外才转得开）
sf=make([(0,0.35),(-30,0.25),(30,1.5)])
ang,d=sf.best_escape_dir()
chk("VFH选左侧可通行方向", ang is not None and ang>0, f"角度{ang} d{d:.2f}")

# 10. 通道净空：正前0.6、两侧贴墙(±85°,0.12，横向0.119<0.22? 0.12sin85=.119内,纵向.01<0.02被滤) -> 视为可走
sf=make([(-85,0.12),(85,0.12),(0,0.6)])
clr=sf.path_clearance()
chk("正侧贴身但正前空可前进", clr>0.5, f"净空{clr:.2f}")

print(f"\n==== {passed}/{total} 通过 ====")
sys.exit(0 if passed==total else 1)
