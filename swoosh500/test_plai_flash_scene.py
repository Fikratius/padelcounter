"""Synthetic masked contact fits, empty frames and scene constraints."""
import unittest
import numpy as np

from swoosh500.plai_flash_scene import Camera, POSE, project, contact, reconstruct, merge, landmark_rms


class SceneTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(POSE)
        self.t = np.arange(-8,9)/30
        self.xyz = self.flight()

    def flight(self, outgoing=(1.7,5.,3.4), floor=(5.,6.,.035)):
        t = self.t
        world = (np.array(floor)+np.minimum(0,t[:,None])*[2.,6.,-4.5]
                 +np.maximum(0,t[:,None])*outgoing)
        world[:,2] -= 4.905*t*t
        return world

    def rays(self, xyz):
        return self.camera.rays(project(self.camera,xyz))

    def test_floor_contact_and_geometry(self):
        self.assertLess(landmark_rms(self.camera),2.2)
        xyz,rms,sigma,impact = contact(self.camera,self.t,self.rays(self.xyz))
        np.testing.assert_allclose(xyz,self.xyz,atol=1e-4)
        np.testing.assert_allclose(impact,[5.,6.,.035],atol=1e-4)
        self.assertLess(rms,.001)
        self.assertLess(sigma,1.15)

    def test_reject_reversal_outlier_and_side_glass(self):
        for xyz in (self.flight(outgoing=(1.,-6.,3.)),
                    self.flight(floor=(10.5,6.,.035)),
                    self.flight(outgoing=(1.7,5.,7.))):
            self.assertIsNone(contact(self.camera,self.t,self.rays(xyz)))
        rays = self.rays(self.xyz)
        rays[4,0] += .08
        self.assertIsNone(contact(self.camera,self.t,rays))

    def test_invisible_contact_does_not_add_a_dot(self):
        pts = self.t-self.t[0]+.066
        tracks = [dict(frame=i,t=i/30,x=x,y=y,provenance='source_candidate',scoreEligible=False)
                  for i,(x,y) in enumerate(project(self.camera,self.xyz)) if i!=8]
        candidate = dict(frame=8,t=8/30,bounceSide='near',
                         supportFrames=[p['frame'] for p in tracks],
                         provenance='source_floor_candidate',scoreEligible=False)
        scene = reconstruct(pts,tracks,[candidate])
        self.assertTrue(scene['synthetic'] and scene['offline'])
        self.assertFalse(scene['scoreEligible'] or scene['physicalCapture'])
        self.assertEqual(scene['coverage']['sourcePositions'],16)
        self.assertIsNone(scene['positions'][8][1])
        np.testing.assert_allclose([t for t,_ in scene['positions']],pts)
        self.assertEqual(reconstruct(pts,tracks,[])['coverage']['sourcePositions'],0)
        with self.assertRaises(ValueError):
            reconstruct(pts,tracks,[dict(candidate,supportFrames=[8])])

    def test_empty_or_untrusted_input(self):
        pts = np.arange(22)/30
        self.assertEqual(reconstruct(pts,[],[])['coverage']['sourcePositions'],0)
        invalid = dict(frame=0,t=0.,x=420.,y=220.,scoreEligible=True,provenance='source_candidate')
        for item in [invalid,dict(invalid,x=222.,y=117.,scoreEligible=False),
                     dict(invalid,scoreEligible=False,provenance='inferred')]:
            with self.assertRaises(ValueError):
                reconstruct(pts,[item],[])
        with self.assertRaises(ValueError):
            reconstruct([0,.033,.033],[],[])

    def test_depth_disagreement_discards_forecasts(self):
        ids = np.arange(len(self.t))
        competing = [(ids,self.xyz,0.,.1), (ids,self.xyz+[0,2,0],0.,.1)]
        self.assertEqual(merge(self.t,competing),{})


if __name__=='__main__':
    unittest.main()
