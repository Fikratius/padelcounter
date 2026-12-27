"""CPU smoke and separation checks for the optional four-camera experiment."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmark.twin.pari import reconstruct
from .plai_twin_outcome import MODEL, TRAIN, fit, predict, windows
from .plai_twin_trial import command, trial


def packet(i, side):
    t = i/50
    rays = [] if not side else [dict(readyAt=t+.2,provenance='input_ray',side=side,
                                      direction=[side,0,0],camera=str(side)+':0')]
    return dict(t=t,readyAt=t+.2,candidates=rays)


class Trial(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def make(self, code, start, side, count=231):
        d = self.root/f'rig-{code}-{start}'
        d.mkdir(exist_ok=True)
        stream = d/'optical.jsonl'
        with stream.open('w') as f:
            print(json.dumps(dict(clockId='twin-pixels',schema='swoosh-rays-v1',fps=50,
                                  start=start,matchId=f'plai-{code}-{start}')),file=f)
            for i in range(count):
                print(json.dumps(packet(start*50+i,side)),file=f)
        return stream

    def test_near_far_mirror_and_empty_observations(self):
        pos = list(windows(self.make('a',0,1)))
        neg = list(windows(self.make('b',0,-1)))
        self.assertEqual(len(pos),3)
        np.testing.assert_array_equal(pos[-1][2],-neg[-1][2])
        self.assertAlmostEqual(pos[0][1]-pos[0][0],1.4)
        model=dict(schema=MODEL,scoreEligible=False,coefficients=[0.]*21)
        self.assertTrue(all(row['nearProbability'] is None for row in predict(model,self.make('c',0,0))))

    def test_bad_timing_and_label_injection(self):
        f = self.make('a',0,-1)
        clean = f.read_text().splitlines()
        for field, value in (('winner',1),('t',100),('readyAt',100)):
            sample = json.loads(clean[1])
            sample[field] = value
            f.write_text('\n'.join([clean[0],json.dumps(sample),*clean[2:]]))
            with self.assertRaises(ValueError):
                list(windows(f))

    def test_no_219_in_fit_or_future_in_prefix(self):
        for code,start in TRAIN:
            near = code == '154'
            self.make(code,start,-1 if near else 1)
            (self.root/f'456242{code}.json').write_text(json.dumps([
                dict(t=start+2.934,side='near' if near else 'far',confidence='high')]))
        (self.root/'456242219.json').write_text('reference must stay closed')
        model = fit(self.root,self.root)
        self.assertEqual(model['trainingPoints'],3)
        self.assertNotIn('219',model['training'])
        f = self.make('219',150,-1,211)
        first = list(predict(model,f))
        self.assertGreater(first[0]['nearProbability'],.5)
        with f.open('a') as stream:
            for i in range(211,251):
                print(json.dumps(packet(7500+i,1)),file=stream)
        self.assertEqual(first,list(predict(model,f))[:1])
        self.make('152',330,1).write_text(f.read_text())
        with self.assertRaises(ValueError):
            fit(self.root,self.root)

    def test_unexpected_mp4_rejected_before_reconstruction(self):
        with patch('swoosh500.plai_twin_trial.archived',return_value=Path(__file__)), \
             patch('swoosh500.plai_twin_trial.render') as render:
            with self.assertRaisesRegex(ValueError,'video bytes'):
                trial(self.root,self.root,self.root/'pose.json',self.root/'results')
            render.assert_not_called()

    def test_source_identity_and_partial_score_exit(self):
        raw = dict(start=0,end=.1,positions=[[0,None]],source='PLAI')
        scene = reconstruct(raw,[])
        self.assertEqual(scene['kind'],'plai_reconstruction')
        self.assertIsNone(scene['winner'])
        self.assertFalse(scene['physicalCapture'])
        self.assertEqual(scene['coverage']['withBall'],0)
        command(['-e','process.exitCode=2'],self.root/'record.json',allow_partial=True)
        with self.assertRaises(FileExistsError):
            command(['-e','process.exitCode=2'],self.root/'record.json',allow_partial=True)
