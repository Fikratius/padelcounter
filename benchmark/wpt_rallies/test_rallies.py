"""Integrity checks and failure cases; no large media or network required."""
import json
import unittest

import av
import numpy as np

from benchmark.wpt_rallies import audit,context,detector,extract,rallies,recheck,sequence
from benchmark.wpt_rallies.rallies import HERE


class RallyTests(unittest.TestCase):
    def test_mask(self):
        frame=av.VideoFrame(1920,1080,'yuv420p')
        for k,p in enumerate(frame.planes):
            np.frombuffer(p,np.uint8).fill(100+k)
        clean=extract.planes(frame)
        for k,p in enumerate(frame.planes):
            scale=1 if k==0 else 2
            a=np.frombuffer(p,np.uint8).reshape(-1,p.line_size)
            a[:256//scale,:512//scale]=250
        np.testing.assert_array_equal(clean,extract.planes(frame))
        self.assertTrue(all(np.all(b[:128,:256]==128) for b in clean))

    def test_frozen_inputs(self):
        for line in (HERE/'frozen.sha256').read_text().splitlines():
            digest,path=line.split('  ')
            self.assertEqual(rallies.sha(HERE.parents[1]/path),digest)
        model=detector.restore(HERE/'weights/detector.json')
        q=detector.detect(model,np.zeros((1,12,16,16,5),'uint8'),np.zeros((1,12,2)))
        self.assertEqual(q.shape,(1,12,3))

    def test_motion_and_gaps(self):
        q=np.zeros((110,4))
        q[1:30,2]=480000
        q[55,2]=490000
        self.assertEqual(recheck.stable_cuts(q).tolist(),[55])
        a=np.full((10,3),5.,float)
        a[:,1]=np.arange(10)+5
        a[3:5,0]=-1
        obs,filled=recheck.connect(a)
        self.assertTrue(np.isnan(obs[3:5]).all())
        np.testing.assert_allclose(filled[:,0],a[:,1])
        a[3:7,0]=-1
        self.assertTrue(np.isnan(recheck.connect(a)[1][3:7]).all())

    def test_assignment_by_time(self):
        r=[dict(end=90),dict(end=120),dict(end=360)]
        t=[dict(from_s=2,to_s=3,team=0),dict(from_s=12,to_s=13,team=1)]
        self.assertEqual(rallies.align(r,t),[(0,0),(2,1)])
        self.assertEqual(rallies.align(r,[dict(q,team=1-q['team']) for q in t]),[(0,0),(2,1)])

    def test_no_ad(self):
        self.assertIsNone(sequence.best_path([.9]*3,1))
        self.assertIsNone(sequence.best_path([.9]*15,2))
        self.assertIsNone(sequence.best_path([None]*5,1))
        self.assertEqual(sequence.best_path([.9]*4,1),(0,0,0,0))
        self.assertEqual(sequence.best_path([.9,.1,.9,.1,.9,.1,.1],1),(0,1,0,1,0,1,1))

    def test_no_reference_for_reconstruction(self):
        motion=json.loads((HERE/'motion.json').read_bytes())
        chosen=sequence.revise(motion)
        old=json.loads((HERE/'sequence.json').read_bytes())
        self.assertEqual(chosen['clips'],old['clips'])
        self.assertTrue(chosen['offlineOnly'])
        self.assertEqual(chosen['changeOfEnds'][1]['status'],'ambiguous_restart')
        self.assertFalse(chosen['scoreEligible'])
        self.assertFalse(any('reference' in b for b in chosen['clips']))
        self.assertEqual([(c['start'],c['end']) for c in chosen['clips']],
                         [(c['start'],c['end']) for c in motion['clips']])

    def test_comparison(self):
        doc=audit.compare_archives()
        self.assertEqual(doc,json.loads((HERE/'audit.json').read_bytes()))
        self.assertEqual(doc['correctScorePrefix'],5)
        self.assertEqual(doc['comparisons']['predictions']['counts']['correct'],59)
        row=doc['comparisons']['sequence']
        self.assertEqual(row['counts'],dict(correct=67,wrong=23,skip=2,gap=2,unmatched=1))
        self.assertEqual(row['proposalsWithoutPoint'],3)
        self.assertFalse(row['orderedWinnersExact'])
        self.assertFalse(doc['complete'])
        ref=json.loads(audit.REFERENCE.read_bytes())
        altered=json.loads((HERE/'sequence.json').read_bytes())
        with self.assertRaises(ValueError):
            audit.compare(dict(altered,videoSha256='0'*64),ref)

    def test_colours(self):
        a=np.zeros((1,2,16,16,5),'uint8')
        a[0,0,:,:,0]=170
        a[0,0,:,:,2]=90
        self.assertEqual(recheck.background_penalty(a).tolist(),[[12.,0.]])
        self.assertEqual(context.contextual(np.zeros((0,90,160,3)),None),None)
