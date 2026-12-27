"""Synthetic private OCR invariants only, no forecast passed to the decoder."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from . import point_audit as p


def state(games=(2,2), points=('0','0')):
    return (),games,points


class Transitions(unittest.TestCase):
    def test_both_rows_golden_and_gaps(self):
        x,y,z = state(),state(points=('0','15')),state(points=('15','15'))
        events,_ = p._changes([x]*4+[y]*4+[z]*4)
        self.assertEqual(events,[dict(t=2,team=1),dict(t=4,team=0)])
        self.assertEqual(p._winner(state(points=('40','40')),state((2,3))),1)
        for seq in ([x]*4+[z]*4,[x]*4+[None]*3+[y]*4,[x]*4+[z]+[y]*4,
                    [x]*4+[y]*2):
            self.assertFalse(p._changes(seq)[0])

    def test_set_reset_and_tie_break(self):
        before = state((5,3),('40','15'))
        self.assertEqual(p._winner(before,((6,3),(0,0),('0','0'))),0)
        self.assertIsNone(p._winner(before,((6,2),(0,0),('0','0'))))
        self.assertEqual(p._winner(state((6,6),('3','5')),state((6,6),('4','5'))),0)
        self.assertIsNone(p._state([('6','6'),('7','5'),('0','0')]))

    def test_blanks_require_both_neighbors(self):
        x,y,z = state(points=('40','30')),state((3,2),None),state((3,2),('15','0'))
        self.assertFalse(p._changes([x]*3+[y]*4)[0])
        events,stats = p._changes([x]*3+[y]*4+[z]*4)
        self.assertEqual(stats['blankResets'],1)
        self.assertEqual(len(events),2)
        self.assertIsNone(p._state([('2','1'),('','15'),('','')]))

    def test_anchored_decode_and_visible_zero(self):
        duration=210
        f=np.zeros((duration*p.HZ,p.H,p.W),np.uint8)
        rng=np.random.default_rng(8)
        examples={}
        for label in p.ANCHORS:
            shape = rng.random((20,15*len(label)))>.5
            shape[[0,-1],:] = shape[:,[0,-1]] = True
            examples[label]=shape.astype(np.uint8)*234

        def put(start,end,col,row,label):
            x,y = p.COLS[col],p.ROWS[row]
            glyph=examples[label]
            left=x-glyph.shape[1]//2
            f[start:end,y-10:y+10,left:left+glyph.shape[1]]=glyph

        for label,samples in p.ANCHORS.items():
            for k,c,r in samples:
                t=round(duration*k*p.HZ/21)
                put(t-1,t+2,c,r,label)
        for r in (0,1):
            put(0,12,0,r,'1')
            put(0,6,1,r,'0')
            put(6,12,1,r,'0' if r else '15')
        f[3]=0  # isolated missing frame
        with patch.object(p,'DURATION',duration):
            events,stats=p.decode(f,duration)
            self.assertEqual(events,[dict(t=3,team=0)])
            self.assertFalse(stats['scoreEligible'])
            self.assertFalse(p.decode(np.zeros_like(f),duration)[0])
        json.dumps(stats)
