import unittest
import numpy as np
from types import SimpleNamespace as NS
from entry_policy import EntryMonitor
from local_escape import trajectory_clear,turn_choice
import test_safety_reliability_v107 as ft

def message(cells):
    return NS(header=NS(frame_id='map',stamp=NS(to_sec=lambda: 100.)),data=cells.ravel().tolist(),info=NS(
        width=cells.shape[1],height=cells.shape[0],resolution=.025,
        origin=NS(position=NS(x=0.,y=0.),orientation=NS(x=0.,y=0.,z=0.,w=1.))))

class CostmapTests(unittest.TestCase):
    def test_soft_inflation_is_not_a_second_physical_wall(self):
        m=EntryMonitor();cells=np.full((80,80),80)
        m.local_cb(message(cells))
        self.assertTrue(trajectory_clear(m.local.escape_grid,(1.,1.,0.),0.,.2))
        # The same values on a raw occupancy map are NOT converted to free.
        m.map_cb(message(cells))
        self.assertFalse(trajectory_clear(m.escape_grid,(1.,1.,0.),0.,.2))

    def test_lethal_and_unknown_still_block_body(self):
        for value in (100,-1):
            cells=np.full((80,80),80);cells[40,40]=value
            m=EntryMonitor();m.local_cb(message(cells))
            self.assertFalse(trajectory_clear(m.local.escape_grid,(1.,1.,0.),0.,.2))

    def test_roomy_left_exit_beats_preferred_right(self):
        cells=np.zeros((120,120),dtype=int)
        cells[:38,40:]=100
        grid=(120,120,.025,0.,0.,cells.ravel())
        self.assertEqual(turn_choice(grid,(1.,1.2,0.),preferred=-1),.2)

    def test_warmup_uses_unique_fresh_frames(self):
        import json
        ft.Clock.now=100.;n=ft.make_frontier()
        d=dict(capture_stamp=100.,capture_age_sec=.1,publisher_session='s',model_generation=1,frame_id=1)
        n._semantic_frame_cb(ft.String(json.dumps(d)));n._semantic_frame_cb(ft.String(json.dumps(d)))
        self.assertEqual(len(n._semantic_frames),1)
        d['frame_id']=2;d['capture_stamp']=90.
        n._semantic_frame_cb(ft.String(json.dumps(d)))
        self.assertEqual(len(n._semantic_frames),1)

if __name__=='__main__':unittest.main()
