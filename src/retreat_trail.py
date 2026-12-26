#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Short odometry-confirmed straight retreat allowance, not rear sensing."""
import math
class RetreatTrail:
    def __init__(self):
        self.clear()
    def clear(self):
        self.last=None
        self.budget=0.
        self.heading=None
        self.refresh_xy=None
        self.updated=-1e9
    def update(self,x,y,yaw,now):
        if not all(math.isfinite(v) for v in (x,y,yaw,now)):
            self.clear();return
        if self.last:
            px,py,pa,pt=self.last
            d=math.hypot(x-px,y-py)
            angle=abs(math.atan2(math.sin(yaw-pa),math.cos(yaw-pa)))
            turned = (self.heading is not None and abs(math.atan2(
                math.sin(yaw-self.heading),math.cos(yaw-self.heading)))>.08)
            if not 0<now-pt<=.5 or d>.10 or angle>.05 or turned:
                self.clear()
            else:
                signed=(x-px)*math.cos(pa)+(y-py)*math.sin(pa)
                lateral=abs(-(x-px)*math.sin(pa)+(y-py)*math.cos(pa))
                if lateral>.015:self.clear()
                elif signed>0:
                    if self.heading is None:self.heading=pa
                    self.budget=min(.10,self.budget+signed)
                    if self.refresh_xy is None:self.refresh_xy=(px,py)
                    forward=(x-self.refresh_xy[0])*math.cos(pa)+(y-self.refresh_xy[1])*math.sin(pa)
                    if forward >= .02-1e-9:
                        self.updated=now
                        self.refresh_xy=(x,y)
                else:self.budget=max(0.,self.budget+signed)
        self.last=(x,y,yaw,now)
    def permits(self,now):
        return (self.last is not None and 0<=now-self.last[3]<=.3
                and 0<=now-self.updated<=30. and self.budget>.005)
