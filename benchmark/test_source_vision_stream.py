import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent/'source_vision'))
from full_stereo import chunks
from audio_sync import estimate,offset_function

class StreamTests(unittest.TestCase):
    def test_overlap(self):
        rows=list(chunks(iter(range(1009)),size=500,overlap=3))
        self.assertEqual([x for r,l,n in rows for x in r[l:l+n]],list(range(1009)))
        self.assertEqual(rows[1][0][0],497)
    def test_sync(self):
        rng=np.random.default_rng(42);a=rng.random(20000)*100
        b=np.r_[np.zeros(17),a[:-17]]
        anchors=estimate(a,b,hz=100,max_offset=1,window=10,spacing=20)
        self.assertTrue(anchors)
        self.assertTrue(all(abs(x['offset']-.17)<.011 for x in anchors))
        self.assertAlmostEqual(offset_function(anchors)(anchors[0]['t']),.17,places=2)
    def test_empty(self):
        self.assertEqual(estimate(np.zeros(500),np.zeros(500)),[])
        self.assertEqual(offset_function([])(1),0)
if __name__=='__main__':unittest.main()
