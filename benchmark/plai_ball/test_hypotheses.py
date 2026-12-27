import hashlib
import json
import unittest

from .hypotheses import assess, possibilities


class PossibleEnds(unittest.TestCase):
    def setUp(self):
        # Straight sets, change ends after odd games, first team wins each game.
        self.rules = dict(format='golden',setsToWin=2)
        self.points = []
        near = True
        for game in range(12):
            for _ in range(4):
                self.points.append(dict(side='near' if near else 'far', t=len(self.points),team=None))
            if game%2==0:
                near = not near

    def test_early_exact_or_unfinished(self):
        self.assertEqual(possibilities(self.points,self.rules)['exactEnd'],1)
        self.assertEqual(possibilities(self.points[:-1],self.rules)['unfinished'],1)
        self.assertEqual(possibilities(self.points+[dict(side='far',t=48)],self.rules)['earlyEnd'],1)
        self.points[-1]['side'] = None
        before = json.dumps(self.points)
        self.assertEqual(possibilities(self.points,self.rules),
                         dict(unknown=1,assignments=2,earlyEnd=0,exactEnd=1,unfinished=1))
        self.assertEqual(json.dumps(self.points),before)

    def test_seal_before_enumerating(self):
        doc = dict(schema='plai-blind-prediction-v1', method='plai-joint-v1', duration=55,
                   videoSha256='f'*64, complete=False, rules=self.rules, audioUsed=False, overlayMasked=True,
                   manual=False, referenceProvided=False, continuous=True, cuts=[], flight=dict(openTail=False))
        for p in self.points[:4]:
            p['side']=None
        raw = json.dumps(dict(doc,points=self.points)).encode()
        digest = hashlib.sha256(raw).hexdigest()
        self.assertEqual(assess(raw,digest)['assumptions']['golden']['assignments'],16)
        with self.assertRaises(ValueError):
            assess(raw+b' ',digest)
        for p in self.points[:13]:
            p['side']=None
        with self.assertRaises(ValueError):
            possibilities(self.points,self.rules)
