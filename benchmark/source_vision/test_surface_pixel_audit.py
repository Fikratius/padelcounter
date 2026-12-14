import unittest,json,tempfile
from pathlib import Path
import numpy as np
from surface_pixel_audit import ballistic,fit,project,R,transients
class SurfaceTest(unittest.TestCase):
    def test_smooth_two_views(self):
        cal=json.loads((Path(__file__).resolve().parents[2]/'research/padelvic-pilot/calibration.json').read_text())
        t=np.linspace(0,.3,16);q=[4,5,-2,8,1.8,0]
        xyz,_=ballistic(t,q,0);a,b=[project(c,xyz) for c in cal]
        rows=[(float(s),dict(xyz=p.tolist(),a=u.tolist(),b=v.tolist(),clockResidual=0)) for s,p,u,v in zip(t,xyz,a,b)]
        z=fit(rows,cal,0)
        self.assertLess(z['rmsPixel'],1e-5);self.assertFalse(z['confirmed'])
    def test_bounce_continuity(self):
        q=[4,5,0,2,.1,2,.5,.5]
        p,contacts=ballistic(np.array([.1,.1+2/9.81]),q,2)
        self.assertTrue(np.allclose(p[:,2],R));self.assertEqual(len(contacts),2)
    def test_silence(self):
        from scipy.io import wavfile
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'silence.wav';wavfile.write(p,22050,np.zeros(22050,dtype=np.int16))
            self.assertEqual(transients(p,0)['status'],'silent_or_empty_audio')
if __name__=='__main__':unittest.main()
