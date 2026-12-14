import unittest,numpy as np
from ball_appearance_stress import render
class Tests(unittest.TestCase):
 def test_diameter(self):
    bg=np.zeros((25,25,3),np.uint8);a,t=render(bg,2,42);b,u=render(bg,10,42)
    self.assertEqual(a.shape,bg.shape);self.assertEqual(t.shape,(2,25,25,3));self.assertGreater(int(b.sum()),int(a.sum())*5);self.assertGreater(int(t.sum()),0)
    self.assertTrue(np.array_equal(a,render(bg,2,42)[0]))
if __name__=='__main__':unittest.main()
