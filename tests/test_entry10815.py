import unittest
import math
import pathlib
import xml.etree.ElementTree as ET
import numpy as np
from types import SimpleNamespace as NS
from unittest import mock
from entry_policy import forward_policy
import test_cmd_vel_safety_gate as gt
import test_safety_reliability_v107 as ft

def corridor(width):
    res=.025
    cells=np.zeros((80,100),dtype=int)
    cells[:20,:]=100
    cells[20+round(width/res):,:]=100
    return (100,80,res,0.,0.,cells.ravel().tolist()), (1.,.5+width/2,0.)

class PolicyTests(unittest.TestCase):
    def test_width_bands(self):
        for width,expected in ((.30,'blocked'),(.35,'blocked'),(.40,'cautious'),(.45,'cautious'),(.50,'cautious'),(.60,'normal')):
            self.assertEqual(forward_policy(*corridor(width))[0],expected,str(width))

    def test_gate_blocks_all_automatic_forward_sources_but_allows_recovery_back(self):
        gt.Clock.now=100.;g=gt.make_gate();g.auto_back=.04;g.require_entry_policy=True
        g.entry_monitor.evaluate=lambda *args:forward_policy(*corridor(.35))
        for source in ('nav','explore','recovery'):
            output,_=g._make_out(source,gt.tw(.1,0.))
            self.assertEqual(output.linear.x,0.)
        for i in range(6):
            g.retreat_trail.update(i*.02,0.,0.,99.75+i*.05)
            g.swept_retreat.update(i*.02,0.,0.,99.75+i*.05)
        self.assertEqual(g._make_out('recovery',gt.tw(-.04,0.))[0].linear.x,-.04)
        g.entry_monitor.evaluate=lambda *args:forward_policy(*corridor(.45))
        self.assertEqual(g._make_out('explore',gt.tw(.1,0.))[0].linear.x,.04)

    def test_planner_cannot_overwrite_recovery_and_manual_stop_still_wins(self):
        gt.Clock.now=100.;g=gt.make_gate();g.auto_back=.04
        for i in range(6):
            g._trail_cb(gt.wheel_pose(i*.02, 0., 0., 99.75+i*.05))
        gt.send(g,'recovery',-.04)
        for _ in range(20):
            out=gt.send(g,'explore',.15,.35)
            self.assertEqual(out.linear.x,-.04)
            self.assertEqual(out.angular.z,0.)
        self.assertEqual(gt.send(g,'manual',0.).linear.x,0.)
        gt.permit(g,'stop',2)
        self.assertEqual(gt.send(g,'recovery',-.04).linear.x,0.)

    def test_every_mapping_candidate_kind_passes_route_check(self):
        ft.Clock.now=100.;n=ft.make_frontier()
        grid,pose=corridor(.35)
        n.map=np.array(grid[5]).reshape(grid[1],grid[0])
        n.map_info=NS(resolution=grid[2],width=grid[0],height=grid[1],origin=NS(position=NS(x=0.,y=0.)))
        n.get_pose=lambda:pose
        for kind in ('frontier','coverage','breakout','return'):
            self.assertFalse(n._send_goal({'wx':1.5,'wy':pose[1],'yaw':0.,'path_len_m':.5,'kind':kind}))
        self.assertEqual(n.move_client.sent,[])

    def test_deployed_gate_nodes_enable_policy(self):
        root=pathlib.Path(__file__).resolve().parents[1]
        count=0
        for path in (root/'launch').glob('*.launch'):
            for node in ET.parse(path).iter('node'):
                if node.get('type')=='cmd_vel_safety_gate.py':
                    count+=1
                    self.assertTrue(any(p.get('name')=='require_entry_policy' and p.get('value')=='true' for p in node.findall('param')),str(path))
        self.assertGreaterEqual(count,5)

if __name__=='__main__':unittest.main()
