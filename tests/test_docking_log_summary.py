import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from summarize_docking_log import summarize


class DockingLogTests(unittest.TestCase):
    def test_terminal_rows_preserve_task_identity_and_missing_fields(self):
        lines = ['[INFO] start',
                 'NAV107 {"task_id":"nav-2","state":"ABORT","target":1}',
                 'NAV107 {"state":',
                 'NAV107 {"task_id":"nav-2","state":"DOCKED","visual_track_id":2,"map_instance_uid":"u"}',
                 'NAV107 {"task_id":"nav-3","state":"APPROACH"}']
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / 'bridge.log'
            path.write_text('\n'.join(lines), encoding='utf8')
            result = summarize(path)
        rows = result['terminal_diagnostic_rows']
        self.assertEqual([r['task'] for r in rows], ['nav-2', 'nav-2'])
        self.assertEqual([r['visual_track_id'] for r in rows], [1, 2])
        self.assertIsNone(rows[0]['map_instance_uid'])
        self.assertEqual(rows[1]['map_instance_uid'], 'u')
        self.assertEqual(result['malformed_lines'], [3])
        self.assertEqual(result['diagnostic_rows_by_state']['APPROACH'], 1)


if __name__ == '__main__':
    unittest.main()
