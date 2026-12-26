# -*- coding: utf-8 -*-
"""v8.3 单测：完成判定连续确认(防冷却期误判)、手动finish收尾、状态广播与幂等"""
import sys, math, types
import numpy as np

class Stamp:
    def __init__(s,t=0.0):s.t=float(t)
    def to_sec(s):return s.t
    def __sub__(s,o):return Stamp(s.t-o.t)
    @staticmethod
    def now():return Stamp(0.0)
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
sys.modules["nav_msgs.msg"].OccupancyGrid=_Any;sys.modules["nav_msgs.msg"].Odometry=_Any
sys.modules["sensor_msgs.msg"].LaserScan=_Any;sys.modules["geometry_msgs.msg"].Twist=_Any
class _Msg:
    def __init__(s,data=None):s.data=data
sys.modules["std_msgs.msg"].String=_Msg;sys.modules["std_msgs.msg"].Float32=_Msg
import importlib.util
import os as _os
_FE = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src", "frontier_explorer.py")
spec = importlib.util.spec_from_file_location("fe", _FE)
fe=importlib.util.module_from_spec(spec);spec.loader.exec_module(fe)

passed=0;total=0
def chk(n,c,e=""):
    global passed,total;total+=1
    if c:passed+=1;print(f"[PASS] {n} {e}")
    else:print(f"[FAIL] {n} {e}")
def robot():
    buf={'status':[],'prog':[]}
    def mkpub(topic,cls,**k):
        if topic=='/exploration_status': return types.SimpleNamespace(publish=lambda m:buf['status'].append(m.data))
        if topic=='/exploration_progress': return types.SimpleNamespace(publish=lambda m:buf['prog'].append(m.data))
        return types.SimpleNamespace(publish=lambda m:None)
    fe.rospy.Publisher=mkpub
    r=fe.FrontierExplorerV7()
    r.status=buf['status'];r.progress=buf['prog']
    r._stop=lambda:None
    return r

# T1 启动即广播 EXPLORING
r=robot()
chk("启动广播EXPLORING", r.status and r.status[0]=='EXPLORING', f"{r.status}")

# T2 手动finish -> COMPLETE+进度1.0，且幂等(重复不报错/不多发完成)
r._command_cb(_Msg('finish'))
n_after_first=len(r.status)
chk("手动finish进入COMPLETE", r.finished and r.state=='COMPLETE' and 'COMPLETE' in r.status)
chk("finish时进度置1.0", 1.0 in r.progress)
r._command_cb(_Msg('finish'))
chk("重复finish幂等", len(r.status)==n_after_first)

# T3 连续确认：无可达前沿时，need-1 次不收工，第 need 次才完成，防冷却期误判
r=robot();r.complete_need=3
r._select_goal=lambda:None;r._detect_frontiers=lambda:[];r._frontier_reachable=lambda f:True
for i in range(2):
    r._state_select();chk(f"第{i+1}次无前沿不急于完成", not r.finished)
r._state_select()
chk("连续3次无可达前沿才判定完成", r.finished and r.state=='COMPLETE', f"confirm={r.complete_confirm}")

# T4 中途出现可达前沿 -> 确认计数清零，不会因前面的空窗累积而提前完成
r=robot();r.complete_need=3
calls={"n":0}
def det():
    calls["n"]+=1
    return [{}] if calls["n"]==3 else []   # 第3次选点时冒出一个可达前沿
r._select_goal=lambda:None;r._detect_frontiers=det;r._frontier_reachable=lambda f:True
for _ in range(2):r._state_select()       # confirm 累积到2
chk("两次空窗confirm=2", r.complete_confirm==2)
r._state_select()                         # 第3次有可达前沿 -> 清零
chk("出现可达前沿立即清零计数", r.complete_confirm==0 and not r.finished)
for _ in range(2):r._state_select()       # 再空2次(累计2)仍不完成
chk("清零后需重新连续3次(此时2次不完成)", not r.finished)
r._state_select()
chk("重新连续3次后才完成", r.finished)

# T5 一旦能选到前沿，计数也清零并进入ROTATE
r=robot();r.complete_confirm=2
r._select_goal=lambda:{'x':1.0,'y':0.0}
r._state_select()
chk("选到前沿清零并转ROTATE", r.complete_confirm==0 and r.state=='ROTATE' and r.current_goal is not None)

# T6 回归(实车bug)：finish 时若正处脱困(recover_level>0)，必须清掉脱困态；
#    且唯一速度出口 _cmd 在 finished 后无论收到什么运动请求都只返回 STOP，车不会继续走
r=robot(); r.recover_level=3; r.backtrack_target=(1.0,0.0); r.retreat_goal=(2.0,0.0)
r._command_cb(_Msg('finish'))
chk("finish清掉脱困/回退中间态", r.recover_level==0 and r.backtrack_target is None
    and r.retreat_goal is None and r.state=='COMPLETE')
chk("finished后_cmd只发停(返回STOP)", r._cmd(0.2,0.5)=='STOP')
chk("finished后_cmd反向请求也只发停", r._cmd(-0.2,-0.5)=='STOP')

print(f"\n==== {passed}/{total} 通过 ====")
sys.exit(0 if passed==total else 1)
