import unittest
import numpy as np
from .plai_native import appearance, packets, source


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.dot = '190 210 80 5 4 12 200 90 110 82 22 50 4 63 9 5 0'
        self.scene = dict(source='PLAI',calibrationCertified=False,offline=True,
                          synthetic=True,physicalCapture=False,scoreEligible=False,
                          positions=[[i/30,None] for i in range(30)],provenance=[None]*30)

    def test_mask_exclusion_and_pixel_centres(self):
        ids, xy, a = packets(['0 '+self.dot.replace('210','30'),
                              '1 '+self.dot,'2 '+self.dot.replace('210','658')],3)
        self.assertEqual(list(ids), [1])
        np.testing.assert_allclose(xy,[[404.75,39.75]])
        f = appearance(a)
        a[:,1]+=20
        np.testing.assert_array_equal(f,appearance(a))

    def test_no_gaps_in_input(self):
        for lines in (['0 '+self.dot,'2'],['0 '+self.dot],['0 '+self.dot+' 3','1'],
                      ['0 '+self.dot.replace('210','nan'),'1']):
            with self.assertRaises(ValueError):
                packets(lines,2)

    def test_guard_scene(self):
        t, xyz = source(self.scene)
        self.assertEqual(len(t),30)
        self.assertTrue(np.isnan(xyz).all())
        for change in (dict(offline=False),dict(scoreEligible=True),dict(physicalCapture=True),
                       dict(nativeRecovery={}),dict(provenance=[])):
            with self.assertRaises(ValueError):
                source(dict(self.scene,**change))

    def test_slow_support_needs_measured_coherent_motion(self):
        from .plai_native import distant_motion
        idx=np.arange(9)
        xy=np.column_stack([idx*.8,idx*.12])
        prob=np.full(9,.85)
        np.testing.assert_array_equal(distant_motion(idx,xy,prob),
                                      [False]*3+[True]*3+[False]*3)
        for dt,dot,p in [(idx*2,xy,prob),(idx,xy*0,prob),(idx,xy,prob*.3)]:
            self.assertFalse(distant_motion(dt,dot,p).any())
        xy[4,0]+=6
        self.assertFalse(distant_motion(idx,xy,prob).any())
