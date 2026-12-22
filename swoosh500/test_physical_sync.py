import unittest
from .physical_sync import audit
class SyncTest(unittest.TestCase):
 def test_offsets(self):
  base=[i*20_000_000 for i in range(10)];r=audit([[t+j*100_000 for t in base] for j in range(4)]);self.assertEqual(r['matched'],9);self.assertEqual(r['maxSkewNs'],300_000);self.assertFalse(r['syncCertified'])
 def test_bad_offset(self):
  base=[i*20_000_000 for i in range(10)];r=audit([base,base,base,[t+5_000_000 for t in base]]);self.assertEqual(r['matched'],0)
