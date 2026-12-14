import unittest,numpy as np
from source_clock_track_first import audio_curve,fit_clock,at,scan
from mono_tracks import generate
from test_mono_stereo import camera,CAL
class Tests(unittest.TestCase):
 def test_audio(self):
    rng=np.random.default_rng(42);a=rng.uniform(0,100,10000);b=np.r_[np.zeros(17),a[:-17]]
    q=audio_curve(a,b,50,maxlag=1);self.assertTrue(q['accepted']);self.assertAlmostEqual(q['offset'],.17)
 def test_clock_holdout(self):
    rows=[dict(t=100+i*180,offset=.025+i*.001,accepted=True) for i in range(12)]
    q=fit_clock(rows);self.assertTrue(q['accepted']);self.assertAlmostEqual(at(q,100),.025)
    rows[3]['offset']+=.2;self.assertFalse(fit_clock(rows)['accepted'])
 def test_no_evidence(self):
    self.assertFalse(scan([],[],CAL)['accepted']);self.assertFalse(fit_clock([])['accepted'])
 def test_visual(self):
    A=generate(camera(0,50),budget=8);B=generate(camera(1,60000/1001,.02),budget=8)
    q=scan(A,B,CAL,0,.08);self.assertGreater(q['score'],0);self.assertLessEqual(abs(q['offset']-.02),.04)
if __name__=='__main__':unittest.main()
