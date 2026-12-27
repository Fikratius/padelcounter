import json
from pathlib import Path
import unittest
import numpy as np

from . import plai_transfer as tr


class Transfer(unittest.TestCase):
    @staticmethod
    def fixture():
        t = np.arange(1300*6)/6
        raw = np.column_stack([(t%30<15).astype(float)*30,(t%30<13).astype(float)*5])
        return raw,[dict(t=i) for i in range(615,1200,30)]

    def test_folds_and_no_winner_supervision(self):
        raw,labels = self.fixture()
        model = tr.fit(raw,labels)
        self.assertEqual([row['weakEnds'] for row in model['folds']],[10,10])
        self.assertFalse(model['winnerLabels'])
        self.assertEqual(tr.fit(raw,[dict(p,side='far',score='40') for p in labels]),model)
        self.assertGreater(len(tr.infer(raw,model)),5)
        with self.assertRaises(ValueError):
            tr.infer(raw,dict(model,sourceSha256=tr.PINS[tr.TEST][0]))
        with self.assertRaises(ValueError):
            tr.fit(raw,labels[::-1])
        with self.assertRaises(ValueError):
            tr.fit(raw,[dict(t=500),*labels])
        with self.assertRaises(ValueError):
            tr.fit(raw,labels[:3])
        with self.assertRaises(ValueError):
            tr.fit(raw*0,labels)

    def test_extended_folds_cover_long_break(self):
        t = np.arange(2450*6)/6
        x = np.column_stack([t%30<15,t%30<13]).astype(float)
        labels = [dict(t=i) for i in range(615,2400,30) if not 2090<i<2290]
        model = tr.fit(x,labels,extended=True)
        self.assertEqual(len(model['folds']),5)
        self.assertEqual(sum(m['weakEnds'] for m in model['folds']),len(labels))

    def test_pinned_fit_and_tampering(self):
        self.assertEqual(tr.sha(tr.LONG_FROZEN),tr.LONG_SHA)
        self.assertEqual(json.loads(tr.LONG_FROZEN.read_bytes())['weakStops'],57)
        path = tr.FROZEN
        self.assertEqual(tr.sha(path),tr.FROZEN_SHA)
        model = json.loads(path.read_bytes())
        self.assertEqual(model['sourceSha256'],tr.PINS[tr.SOURCE][0])
        self.assertEqual(len(model['weights']),99)
        with self.assertRaisesRegex(ValueError,'changed'):
            tr.predict(None,1,model,'0'*64)
        for c,h in [([10],30),([],25)]:
            with self.assertRaises(ValueError):
                tr.signals(([],[],c,h))
