"""Synthetic end-to-end score and leakage regressions without real media."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import plai_score as run


class Score(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.video = self.root/'recording.mp4'
        self.video.write_bytes(b'synthetic')
        self.pin = run.sha(self.video)
        self.out = self.root/'private'
        self.rules = dict(format='golden',setsToWin=2)
        self.s = np.zeros((180,12,3),np.float32)
        self.s[:,:,0] = -100.
        self.mini = np.zeros((36,90,160,3),np.uint8)

    def test_source_rejected_before_decode(self):
        with patch.object(run.pixels,'extract') as extract, self.assertRaises(ValueError):
            run.process(self.video,self.out,self.rules)
        extract.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_only_one_decode_no_reference_closed_outputs(self):
        stream = self.s,self.mini,[],30
        with patch.dict(run.PINS,{'fixture':(self.pin,6,0)}), \
                patch.object(run,'probe',return_value=(6,180)), \
                patch.object(run.pixels,'extract',return_value=stream) as extract, \
                patch('benchmark.plai_review.audit.crops',side_effect=AssertionError('reference leak')):
            report = run.process(self.video,self.out,self.rules,compare=True)
            extract.assert_called_once()
            with self.assertRaises(FileExistsError):
                run.process(self.video,self.out,self.rules)
        self.assertEqual(report,json.loads((self.out/'manifest.json').read_bytes()))
        self.assertEqual(set(report['forecasts']),set(run.COMPARISON))
        self.assertEqual(report['viewerSha256'],run.sha(self.out/'rally.html'))
        for method,meta in report['forecasts'].items():
            forecast = self.out/(method+'.json')
            self.assertEqual(forecast.stat().st_mode&0o777,0o600)
            self.assertEqual(run.sha(forecast),meta['predictionSha256'])
            row = json.loads(forecast.read_bytes())
            self.assertFalse(row['audioUsed'] or row['referenceProvided'] or row['scoreCertified'])
            self.assertEqual(row['wallMask'],[.65,0,.35,.15])
            self.assertEqual(row['points'],[])

    def test_identity_and_clock_rechecked(self):
        def swap(*args):
            self.video.write_bytes(b'swapped')
            return self.s,self.mini,[],30
        with patch.dict(run.PINS,{'fixture':(self.pin,6,0)}), \
                patch.object(run,'probe',return_value=(6,180)), \
                patch.object(run.pixels,'extract',side_effect=swap),self.assertRaises(ValueError):
            run.process(self.video,self.out,self.rules)
        self.assertFalse(self.out.exists())

    def test_projection_conforms_to_both_end_policies(self):
        votes = [dict(t=i+1,side='near') for i in range(10)]
        for change in (True,False):
            card = run.scorecard.build(votes,self.rules,change_ends=change)
            track = run.project(votes,self.rules,[],change_ends=change)
            self.assertEqual([p['team'] for p in track],[p['winnerTeam'] for p in card['timeline']])
            self.assertEqual(track[4]['team'],int(change))
