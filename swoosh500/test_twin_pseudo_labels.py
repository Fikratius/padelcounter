import unittest
import numpy as np
from swoosh500.twin_pseudo_labels import select

class Selection(unittest.TestCase):
    def test_unknown_and_ambiguous_excluded(self):
        channels=[[[20,20,4,1],[None,None,None,0]] for _ in range(4)]
        samples=dict(available=np.ones(8,bool),index=np.array([0,0,0,4]),xy=np.array([[20,20],[50,50],[26,20],[50,50]]))
        keep,y=select(samples,channels)
        self.assertEqual(keep.tolist(),[True,True,False,False])
        self.assertEqual(y.tolist(),[1,0])
    def test_mono_excluded(self):
        channels=[[[20,20,4,1]]]+[[[None,None,None,0]] for _ in range(3)]
        keep,y=select(dict(available=np.ones(4,bool),index=np.array([0]),xy=np.array([[20,20]])),channels)
        self.assertFalse(keep.any())

if __name__=='__main__': unittest.main()
