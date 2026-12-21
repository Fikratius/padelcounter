"""Regression tests at the geometry, video/truth and detector boundaries."""
import json
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np
import torch

from .detector import SCHEMA, BallNet, best, infer, tracks
from .calibrate import fit
from .optics import Rig
from .pari import sample_ball, sample_people
from .physics import make_episode
from .players import floor_at
from .proposals import extract
from .render import frame_ball, render_episode


class PixelTest(unittest.TestCase):
    def test_only_validation_can_calibrate(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/'v').mkdir()
            rows=[dict(id=k,split=s) for k,s in [('x','train'),('v','val'),('y','test')]]
            (p/'index.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            (p/'v/video.json').write_text(json.dumps(dict(width=1280,height=800)))
            labels=[[[640,400,4,1,'visible']]*100 for _ in range(4)]
            (p/'v/truth.json').write_text(json.dumps(dict(channels=labels)))
            rows[1]['frames']=[[[641/1280,401/800,.995],[0,0,0],[.5,402/800,.9],[0,0,0]]]*100
            path=p/'tracks.jsonl'
            path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            g=fit(p,path)['groups']
            self.assertEqual(g['mesh_high'],dict(n=100,sigmaPx=1.))
            self.assertEqual(g['mesh'],dict(n=0,sigmaPx=1.))
            self.assertAlmostEqual(g['direct']['sigmaPx'],2**.5)
            rows[0]['split']='val'
            path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaises((ValueError,KeyError)):
                fit(p,path)

    def test_one_side_and_calibration(self):
        for mount in (-1,1):
            cams = Rig(mount=mount).channels(42,True)
            for i,c in enumerate(cams):
                self.assertEqual(c.side, -mount if i<2 else mount)
                self.assertAlmostEqual((c.o[1]-10)*mount,.015 if i<2 else .075)
                self.assertAlmostEqual(c.o[2],.76)
                self.assertAlmostEqual(abs(c.o[0]-5),.06)
                for u,v in [(3,3),(640,400),(1278,798)]:
                    p = c.o+np.array(c.unproject(u,v))*3
                    np.testing.assert_allclose(c.project(p)[0], [u,v], atol=.002)
                p = np.array([4.3,10+c.side*7.,0.])
                estimation = floor_at(c.spec(),*c.project(p)[0],1280,800)
                np.testing.assert_allclose(estimation,p[:2],atol=.001)
        with self.assertRaises(ValueError):
            Rig(mount=0)

    def test_no_lens_fold_or_artificial_mesh(self):
        c,_,d,_ = Rig().channels()
        c.k1 = -.02
        uv,z = c.project([2.208,10.848,.76])
        self.assertGreater(z,0)
        self.assertGreater(max(abs(uv)),1280)
        self.assertEqual(d.transmission(640,400),1)
        self.assertEqual(c.transmission(640,400),0)
        self.assertTrue(np.all(d.mask()==d.mask(.01)))
        self.assertFalse(np.all(c.mask()==c.mask(.01)))
        # A strip 65 mm above the nominal sensor may lie outside its FOV.
        # Also test a higher (still under-tape) mounting tolerance.
        a,tape = Rig(z=.80).channels()[0].mask(with_tape=True)
        self.assertGreater(tape.max(),0)
        self.assertLess(a[np.unravel_index(tape.argmax(),a.shape)],10)
        self.assertEqual(d.mask(with_tape=True)[1].max(),0)

    def test_edge_and_occlusion(self):
        c = Rig().channels()[2]
        img = np.zeros((c.h,c.w),np.uint8)
        depth = np.full(img.shape,np.inf)
        mask = np.full_like(img,255)
        p = c.o+np.array(c.unproject(.1,400))*3
        def draw(shift):
            return frame_ball(img,depth,mask,c,p,np.zeros(3),220,shift)
        self.assertTrue(.40<draw((0,0))[3]<.70)
        self.assertEqual(draw((-1,0))[4],'fov')
        depth.fill(1.)
        self.assertEqual(draw((0,0))[4],'actor')
        self.assertEqual(draw((0,0))[3],0.)

    def test_pari_gaps_never_become_ball_tracks(self):
        a,b = [1.,2.,3.],[2.,3.,4.]
        self.assertEqual(sample_ball([(0,a),(.034,b),(.066,None),(.1,b),(.25,b)],
                                     [-.1,0,.017,.05,.09,.13,.28]),
                         [None,a,[1.5,2.5,3.5],None,None,None,None])
        feet = sample_people([(0,[[2,18],[7,17],[2,5],[6,4]])],np.array([0,.6]))
        self.assertEqual(feet[0],[[2,2],[7,3],[2,15],[6,16]])
        self.assertEqual(feet[1],[[5,10]]*4)

    def test_no_detection_sentinel_and_one_candidate(self):
        s = dict(index=np.array([0,0,1]),xy=np.array([[4,4],[12,18],[9,9]]),
                 available=np.array([True,False,True,True]))
        prob = np.array([.6,.9,.98])
        frame = tracks(s,dict(width=24,height=36),prob,best(s,prob),.7)[0]
        self.assertEqual(frame,[[.5,.5,.9]]+[[-1,-1,0]]*3)

    def test_compressed_replay_without_labels_and_bad_clock(self):
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        scene = make_episode(910,'blocked',50)
        for key in ('feet','xyz'):
            scene[key]=scene[key][:20]
        with tempfile.TemporaryDirectory() as tmp:
            root = render_episode(Path(tmp)/'e',scene,-1,640,True)
            (root/'truth.json').rename(Path(tmp)/'labels.json')
            clocks = json.loads((root/'clock.json').read_text())
            clocks[0][5][1] = .7
            clocks[1][6][2] = False
            (root/'clock.json').write_text(json.dumps(clocks))
            x = extract(root)
            self.assertEqual(len(x['available']),80)
            self.assertTrue(len(x['patches']))
            self.assertFalse(x['available'][20])
            self.assertFalse(x['available'][25])
            self.assertFalse(np.isin(x['index'],[20,24,25,29]).any())
            model = Path(tmp)/'ball.pt'
            torch.save(dict(schema=SCHEMA,model=BallNet().state_dict(),threshold=.5),model)
            path = Path(tmp)/'feet.json'
            r = infer(root,model,path)
            self.assertEqual(json.loads(path.read_text()),[[0,[]],[10,[]]])
            self.assertFalse(r['scoreEligible'])
            self.assertEqual(np.shape(r['frames']),(20,4,3))
            clocks[2][4][0] = 3.
            (root/'clock.json').write_text(json.dumps(clocks))
            with self.assertRaisesRegex(ValueError,'invalid exposure'):
                extract(root)


if __name__=='__main__':
    unittest.main()
