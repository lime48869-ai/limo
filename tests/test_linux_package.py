import pathlib
import unittest
class LinuxFiles(unittest.TestCase):
    def test_entrypoints_are_lf_without_bom(self):
        root = pathlib.Path(__file__).resolve().parents[1]
        for folder in ('src', 'scripts'):
            for p in (root / folder).iterdir():
                if p.suffix in ('.py', '.sh'):
                    data = p.read_bytes()
                    self.assertNotIn(b'\r', data, str(p))
                    self.assertFalse(data.startswith(b'\xef\xbb\xbf'), str(p))
if __name__ == '__main__':
    unittest.main()
