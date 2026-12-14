import unittest,numpy as np,torch
from ball_appearance_crops import crop,label_candidates
from ball_appearance_train import Encoder,groups,tensor
class Tests(unittest.TestCase):
 def test_crop_and_unknown(self):
    a=np.zeros((80,80,3),np.uint8);a[40,40]=255
    q=crop(a,[40,40]);self.assertEqual(q.shape,(25,25,3));self.assertEqual(q[12,12,0],255)
    self.assertEqual(label_candidates([[40,40,4],[45,40,4],[65,40,4]],(40,40)).tolist(),[1,-1,0])
 def test_groups(self):
    d=dict(group=np.array([1,1,2,2,3,3]))
    for g,tr,te in groups(d):self.assertNotIn(g,d['group'][tr]);self.assertTrue(np.all(d['group'][te]==g))
 def test_encoder(self):
    for c in (3,9):
        a,b=Encoder(c)(torch.zeros(4,c,25,25));self.assertEqual(a.shape,(4,));self.assertEqual(b.shape,(4,32));self.assertTrue(torch.isfinite(b).all())
if __name__=='__main__':unittest.main()
