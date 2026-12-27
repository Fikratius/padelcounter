"""Synthetic OCR and privacy controls. No real score labels or video assets."""
from pathlib import Path
import tempfile
import json
import unittest
from unittest.mock import patch

import numpy as np
from . import coverage as c


class Coverage(unittest.TestCase):
    def test_dimmed_scores_and_unwitnessed_boundaries(self):
        rng = np.random.default_rng(21)
        duration = 210
        frames = np.full((420,c.audit.H,c.audit.W),35,np.uint8)
        shapes = {k:rng.random((20,14*len(k)))>.45 for k in c.audit.ANCHORS}
        def paint(i,j,col,row,label,peak=250):
            x,y = c.audit.COLS[col],c.audit.ROWS[row]
            w = 7*len(label)
            frames[i:j,y-10:y+10,x-w:x+w] = np.where(shapes[label],peak,35)

        for k,refs in c.audit.ANCHORS.items():
            for sample,col,row in refs:
                t=round(sample*duration*2/21)
                paint(t,t+1,col,row,k)
        for row in (0,1):
            paint(0,12,0,row,'0',165)
            paint(0,6,1,row,'0')
            paint(6,12,1,row,'15' if row else '0')
        with patch.object(c.audit,'DURATION',duration):
            events,stats=c.decode(frames,duration)
            self.assertEqual(events,[dict(t=3,team=1)])
            self.assertFalse(stats['terminalTieGraphicCompatible'])
            self.assertFalse(stats['scoreCertified'])
            json.dumps(stats)
            with self.assertRaises(ValueError):
                c.decode(np.zeros_like(frames),duration)

    def test_no_missing_forecast_before_crops(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(c.audit,'crops') as crops:
            manifest=Path(folder)/'manifest.json'
            manifest.write_text('{"forecasts":{}}')
            with self.assertRaises(ValueError):
                c.review(Path(folder)/'test.mp4',manifest)
            crops.assert_not_called()
