import tempfile,json,unittest
from pathlib import Path
from .physical_capture import validate,digest
class CaptureTest(unittest.TestCase):
 def test_bundle_and_tamper(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);cams=[]
   for i in range(4):
    c={'id':f'C{i+1}','serial':str(i)}
    for k in ('video','timestamps','calibration'):
     f=p/f'{i}-{k}';f.write_text(json.dumps([{'frame':j,'capture_ns':100+j*20,'arrival_ns':101+j*20} for j in range(3)]) if k=='timestamps' else '{}');c[k]={'path':f.name,'sha256':digest(f)}
    cams.append(c)
   (p/'capture.json').write_text(json.dumps({'schema':'swoosh-physical-capture-v1','source':'physical','match_id':'test','clock_domain':'shared_monotonic_ns','cameras':cams}));r=validate(p);self.assertEqual(r['overlap_ns'],40);self.assertFalse(r['trainingEligible']);(p/'0-video').write_text('tampered');self.assertRaises(ValueError,validate,p)
