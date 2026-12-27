"""Bounded inference must agree with the earlier short-clip path."""
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np
import torch

from benchmark.twin import long_match
from benchmark.twin.detector import BallNet, best, scores, tracks
from benchmark.twin.proposals import extract
from swoosh500.plai_twin_full import END, check_report, prepare


class WholeTrial(TestCase):
    def test_batch_boundary_does_not_clear_history(self):
        torch.manual_seed(902)
        torch.set_num_threads(1)
        net = BallNet()
        count = 33
        meta = dict(height=120,width=180,fps=50,count=count,
                    cameras=[dict(name='C'+str(k+1),side=1 if k>=2 else -1) for k in range(4)])
        def frames(root,k,meta,times):
            for i in range(count):
                im = np.zeros((120,180),np.uint8)
                for x in (25,70,115):
                    cv2.circle(im,(x+i,50+k),3,220,-1)
                yield i,None if i == 17 else im
        import json
        with tempfile.TemporaryDirectory() as tmp, \
                patch('benchmark.twin.proposals.decode',side_effect=frames), \
                patch.object(long_match,'decode',side_effect=frames):
            root = Path(tmp)
            (root/'clock.json').write_text(json.dumps([[]]*4))
            (root/'video.json').write_text(json.dumps(meta))
            samples = extract(root)
            p = scores(net,samples['patches'])
            ref = tracks(samples,meta,p,best(samples,p),0)
            parts = [long_match.channel(root,k,meta,[],net,0,batch=7)[0] for k in range(4)]
            actual = np.stack(parts,axis=1).round(7)
            self.assertGreater((actual[:,:,2]>0).sum(),60)
            np.testing.assert_allclose(actual,ref,atol=1e-7)
            self.assertFalse(actual[17:19,:,2].any())

    def test_exclusive_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/'out'
            with self.assertRaisesRegex(ValueError,'locked PLAI'):
                prepare(Path(__file__),Path('unused'),dest)
            self.assertFalse(dest.exists())

    def test_terminal_deadline_and_snapshot_audit(self):
        board = dict(status='review',sets=[0,0],games=[0,0],displayPoints=['0','15'],
                     pointCount=1,nearTeam=0,pendingIds=['p2'])
        report = dict(frames=139072,first=0,last=END-.2,scoreEligible=False,
                      points=[dict(id='p1')],board=board)
        events = [dict(seq=1,kind='start',published=0,scoreEligible=False),
                  dict(seq=2,kind='point',pointId='p1',published=40,scoreEligible=False),
                  dict(seq=3,kind='status',published=END,scoreEligible=False,**board)]
        check_report(report,events)
        with self.assertRaises(ValueError):
            check_report(dict(report,frames=139071),events)
        with self.assertRaises(ValueError):
            check_report(report,[*events[:-1],dict(events[-1],published=END+.02)])
        with self.assertRaises(ValueError):
            check_report(report,[*events[:-1],dict(events[-1],status='live')])


class ReviewTest(TestCase):
    def test_event_coverage_keeps_misses_and_unknowns(self):
        from .plai_twin_review import compare, simulate
        labels = [dict(t=t, kind='point', confidence='high', side='near') for t in (5,25,45)]
        labels.append(dict(t=55, kind='first_fault', confidence='high', side='near'))
        dense = [dict(estimateAt=t+.05, nearProbability=p) for t,p in [(5,.9),(25,.2),(45,None)]]
        events = [dict(t=t, availableAt=t+2, side=s) for t,s in [(5,'near'),(24,None),(55,'far')]]
        result = compare(events,dense,labels)
        self.assertEqual(result['known'],3)
        self.assertEqual(result['timeGiven']['answered'],2)
        self.assertEqual(result['timeGiven']['correct'],1)
        self.assertEqual(result['automatic']['matched'],2)
        self.assertEqual(result['automatic']['answered'],1)
        self.assertEqual(simulate(events, change_ends=False)['pointCount'],1)
        self.assertEqual(simulate(events, change_ends=True)['status'],'paused')

    def test_invalid_seal(self):
        from .plai_twin_review import forecast
        with self.assertRaisesRegex(ValueError,'digest mismatch'):
            forecast(Path(__file__), '0'*64)
