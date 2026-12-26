import math
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest import mock
import numpy as np
from scan_alignment import ScanAlignment
from object_approach import approach_goals
import test_alignment10813 as at

class MapReplay(unittest.TestCase):
    def setUp(self):
        with np.load(Path(__file__).parent/'fixtures/map10820.npz') as f:
            a=f['values'];self.a=a
            self.grid=(a.shape[1],a.shape[0],float(f['res']),float(f['ox']),float(f['oy']),a.ravel().tolist())
            self.target=tuple(float(v) for v in f['target'])

    def test_recorded_pose_reproduces_start_clearance_failure(self):
        diag={}
        goals=approach_goals(self.grid,{'x':-2.84,'y':-.16,'yaw':.30},self.target,diagnostics=diag)
        self.assertEqual(goals,[])
        self.assertEqual(diag['start_occupancy'],0)
        self.assertEqual(diag['reason'],'start_clearance_blocked')

    def test_body_conflict_rejected_in_localization_not_accepted_as_valid(self):
        # Logs round pose to two decimals. Check perturbations within rounding.
        for dx in (-.004,0.,.004):
            for dy in (-.004,0.,.004):
                ok,reason=ScanAlignment().check(self.grid,NS(),
                    {'x':-2.84+dx,'y':-.16+dy,'yaw':.30},(0.,0.,0.))
                self.assertFalse(ok)
                self.assertIn('footprint overlaps',reason)

    def test_actual_map_has_observation_goals_from_two_valid_locations(self):
        for pose in ({'x':0.,'y':0.,'yaw':0.}, {'x':1.184,'y':.276,'yaw':.11}):
            diag={}
            self.assertEqual(len(approach_goals(self.grid,pose,self.target,diagnostics=diag)),3)
            self.assertEqual(diag['reason'],'ok')

    def test_body_rejection_enters_existing_global_retry(self):
        harness=at.RelocationTests();harness.setUp()
        self.addCleanup(harness.doCleanups)
        n=harness.prepare_reloc();n.reloc_max_attempts=2
        bad={'x':-2.84,'y':-.16,'yaw':.30}
        _,reason=ScanAlignment().check(self.grid,NS(),bad,(0.,0.,0.))
        n._confirm_scan_alignment=mock.Mock(side_effect=[(False,reason),(True,'new hypothesis confirmed')])
        n._request_global_localization=mock.Mock(return_value=True)
        def spin(**kwargs):
            harness.now+=.1;n._amcl_pose_cb(harness.msg())
        n._spin_once=spin
        self.assertTrue(n._relocalize_spin()[0])
        self.assertEqual(n._request_global_localization.call_count,2)
        self.assertEqual(n._confirm_scan_alignment.call_count,2)

if __name__=='__main__':unittest.main()
