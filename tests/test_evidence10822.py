import json
import tempfile
import threading
from pathlib import Path
import unittest
import numpy as np
from recognition_evidence import EvidenceArchive,record_selection
import test_semantic_lookup10819 as sl
import test_perception_reliability_v107 as perception
from unittest import mock

class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.packet={'publisher_session':'session-A','model_generation':1,'frame_id':7,'capture_stamp':100.,
                     'detections':[{'label':'chair','confidence':.9,'bbox':[1,2,10,12]}]}

    def test_image_metadata_and_selection_link(self):
        archive=EvidenceArchive(self.root,encoder=lambda f,d:b'fake-jpeg')
        ref=archive.submit(np.zeros((16,16,3)),self.packet);archive.jobs.join()
        self.assertEqual(Path(ref['image']).read_bytes(),b'fake-jpeg')
        data=json.loads(Path(ref['metadata']).read_text('utf-8'))
        self.assertEqual(data['frame_id'],7);self.assertEqual(data['status'],'ready')
        entry={'instance_uid':'chair-A','evidence':[dict(ref,detection_index=0)]}
        page=Path(record_selection(self.root,'导航到椅子',(1.,2.,'chair',entry)))
        self.assertIn('../'+Path(ref['image']).name,page.read_text('utf-8'))
        self.assertEqual(json.loads(page.with_suffix('.json').read_text('utf-8'))['instance_uid'],'chair-A')

    def test_failed_write_not_marked_ready_and_quota_keeps_old_files(self):
        warnings=[]
        archive=EvidenceArchive(self.root,max_bytes=1,encoder=lambda f,d:b'jpeg',warn=warnings.append)
        ref=archive.submit(np.zeros((2,2)),self.packet);archive.jobs.join()
        self.assertFalse(Path(ref['metadata']).exists());self.assertTrue(warnings)
        self.assertIsNone(archive.submit(np.zeros((2,2)),self.packet))

    def test_mapper_entry_keeps_detection_reference_through_save(self):
        fixture=sl.SemanticLookupTests();fixture.setUp();self.addCleanup(fixture.doCleanups)
        m=fixture.mapper;m.semantic_map.clear()
        m._project_detection=lambda *a,**k:(1.,2.,1.,{'x':0.,'y':0.,'yaw':0.},0.,0.)
        m._publish_markers=lambda:None
        m._process_detections([{'label':'refrigerator','confidence':.9,'bbox':[1,2,10,12],
            'evidence':{'image':'frame.jpg','metadata':'frame.json','detection_index':0}}],16,16,
            timestamp=100.,observation_key=('session',1,1))
        m._save_map()
        data=json.loads(fixture.path.read_text('utf-8'))['refrigerator'][0]
        self.assertTrue(data['instance_uid'])
        self.assertEqual(data['evidence'][0]['image'],'frame.jpg')
        self.assertEqual(data['evidence'][0]['bbox'],[1,2,10,12])
        self.assertEqual(data['evidence'][0]['detection_index'],0)

    def test_old_map_has_explicit_missing_evidence_page(self):
        page=Path(record_selection(self.root,'椅子',(1.,2.,'chair',{})))
        self.assertIn('没有历史图片证据',page.read_text('utf-8'))

    def test_selection_identifies_run_task_and_missing_or_bad_references(self):
        refs = [None, 'bad', {'image': 'x.jpg'}, {'image': 'lost.jpg', 'metadata': 'lost.json'},
                {'image': '../escape.jpg', 'metadata': 'escape.json'}, {}]
        entry = {'instance_uid': 'chair-A', 'evidence': refs}
        page = Path(record_selection(self.root, '椅子', (1., 2., 'chair', entry),
                                     'attempt', run_id='run-B', task_id='nav-1'))
        record = json.loads(page.with_suffix('.json').read_text('utf-8'))
        self.assertEqual((record['run_id'], record['task_id'], record['stage']),
                         ('run-B', 'nav-1', 'attempt'))
        self.assertEqual([x['status'] for x in record['evidence_files']],
                         ['invalid', 'invalid', 'invalid', 'missing', 'invalid', 'unverified'])
        text = page.read_text('utf-8')
        for value in ('run-B', 'nav-1', '缺失'):
            self.assertIn(value, text)
        self.assertNotIn('<img', text)

    def test_malformed_evidence_container_does_not_hide_map_selection(self):
        for refs in (None, 1, 'frame.jpg', {'bad': 'value'}):
            with self.subTest(refs=refs):
                entry = {'evidence': refs}
                page = Path(record_selection(self.root, '椅子', (1., 2., 'chair', entry)))
                record = json.loads(page.with_suffix('.json').read_text('utf-8'))
                self.assertIn('evidence_files', record)
                self.assertNotIn('<img', page.read_text('utf-8'))

    def test_copied_evidence_tree_links_match_frame_without_reading_image(self):
        nested = self.root / 'frames'
        nested.mkdir()
        image = nested / 'seat #1.jpg'
        sidecar = image.with_suffix('.json')
        image.write_bytes(b'image bytes not decoded by selector')
        sidecar.write_text(json.dumps(dict(self.packet, status='ready')), encoding='utf-8')
        refs = [
            {'image': prefix + 'frames/seat #1.jpg', 'metadata': prefix + 'frames/seat #1.json',
             'detection_index': 0, 'frame_id': frame_id}
            for prefix, frame_id in [('', 7), ('/old/recognition_evidence/', 7),
                                     ('Z:/moved/recognition_evidence/', 7), ('', 8)]
        ]
        page = Path(record_selection(self.root, '椅子', (1., 2., 'chair', {'evidence': refs})))
        record = json.loads(page.with_suffix('.json').read_text('utf-8'))
        self.assertEqual([x['status'] for x in record['evidence_files']],
                         ['available', 'available', 'available', 'unverified'])
        self.assertEqual(page.read_text('utf-8').count('src="../frames/seat%20%231.jpg"'), 3)
        sidecar.unlink()
        page = Path(record_selection(self.root, '椅子', (1., 2., 'chair', {'evidence': refs[:1]})))
        self.assertNotIn('<img', page.read_text('utf-8'))

    def test_bridge_selection_retains_originating_run_and_task_after_worker_returns(self):
        fixture = sl.SemanticLookupTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        server = fixture.n
        found = (1., 2., 'chair', {'instance_uid': 'chair-A', 'last_seen_pose': {'x': 1.}})
        jobs = []
        with mock.patch('recognition_evidence.submit_selection', side_effect=lambda job: jobs.append(job) or True), \
             mock.patch.object(sl.ct.tcp.rospy, 'get_param', return_value=str(self.root)), \
             mock.patch.object(sl.ct.tcp.rospy, 'loginfo') as info:
            for run_id, task_id in [('first', 'nav-1'), ('second', 'patrol-1')]:
                server._session_log_id = run_id
                server._task_local.owner = {'id': task_id}
                server._record_target_evidence('椅子', found, 'attempt')
            server._task_local.owner = None
            found[3]['instance_uid'] = 'different-chair'
            found[3]['last_seen_pose']['x'] = 99.
            self.assertFalse((self.root / 'navigation').exists())
            for job in jobs:
                job()
            rows = sorted((json.loads(p.read_text('utf-8')) for p in (self.root/'navigation').glob('*.json')),
                          key=lambda r: r['run_id'])
            pairs = [(r['run_id'], r['task_id']) for r in rows]
            self.assertEqual(pairs, [('first', 'nav-1'), ('second', 'patrol-1')])
            self.assertTrue(all(r['instance_uid'] == 'chair-A' and r['entry']['last_seen_pose']['x'] == 1.
                                for r in rows))
            self.assertEqual([call.args[1:3] for call in info.call_args_list if 'page=' in call.args[0]], pairs)

    def test_bridge_archive_error_and_full_queue_only_warn(self):
        fixture = sl.SemanticLookupTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        server = fixture.n
        found = (1., 2., 'chair', {'instance_uid': 'chair-A'})
        server._session_log_id = 'run-C'
        server._task_local.owner = {'id': 'nav-4'}
        jobs = []
        with mock.patch('recognition_evidence.submit_selection', side_effect=lambda job: jobs.append(job) or False), \
             mock.patch('recognition_evidence.record_selection', side_effect=OSError('disk full')), \
             mock.patch.object(sl.ct.tcp.rospy, 'logwarn') as warn:
            server._record_target_evidence('椅子', found)
            jobs[0]()  # Exercise the separate writer failure without involving a real disk.
            self.assertEqual([call.args[1:3] for call in warn.call_args_list],
                             [('run-C', 'nav-4'), ('run-C', 'nav-4')])
            self.assertIn('队列已满', warn.call_args_list[0].args[0])
            self.assertIn('保存失败', warn.call_args_list[1].args[0])

    def test_slow_evidence_io_does_not_block_caller_and_queue_is_bounded(self):
        from recognition_evidence import submit_selection, _selection_jobs
        release, started = threading.Event(), threading.Event()
        def slow_write():
            started.set()
            release.wait(3)
        self.assertTrue(submit_selection(slow_write))
        try:
            self.assertTrue(started.wait(1))
            for _ in range(_selection_jobs.maxsize):
                self.assertTrue(submit_selection(lambda: None))
            self.assertFalse(submit_selection(lambda: None))
        finally:
            release.set()
            _selection_jobs.join()

    def test_detector_commit_attaches_matching_frame_and_box_reference(self):
        h=perception.OfflineCase();h.setUp();self.addCleanup(h.doCleanups)
        server=h.server();server._record_capture(perception.Frame(),99.9,1000.)
        frame,meta=server._frame_snapshot()
        server.evidence_archive=mock.Mock()
        ref={'image':'f.jpg','metadata':'f.json','frame_id':meta['frame_id']}
        server.evidence_archive.submit.return_value=ref
        det={'label':'chair','confidence':.9,'bbox':[1,2,10,12],'danger':False}
        self.assertTrue(server._commit_detection(frame,[det],meta,server.fall))
        data=server.evidence_archive.submit.call_args.args[1]
        self.assertEqual(data['frame_id'],meta['frame_id'])
        self.assertEqual(server.latest_detections[0]['evidence']['detection_index'],0)
        self.assertEqual(server.latest_detections[0]['evidence']['image'],'f.jpg')
        server._invalidate_capture()
        server.evidence_archive.submit.reset_mock()
        self.assertFalse(server._commit_detection(frame,[det],meta,server.fall))
        server.evidence_archive.submit.assert_not_called()

if __name__=='__main__':unittest.main()
