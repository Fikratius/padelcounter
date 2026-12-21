"""Synthetic temporal controls. No real rally timestamps or winners."""
import unittest
from pathlib import Path
import json

import cv2 as cv
import numpy as np

from padelvic_game import analyze


class ServiceSearch(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[2] / 'research/padelvic-pilot/calibration.json'
        self.camera = {k:np.asarray(v) for k,v in json.loads(path.read_text())[0].items()}

    def run_search(self, *, shift=0, reverse=False, formation=True, split=False, offset=0, x_speed=4):
        t = np.arange(-20, 51) / 50
        elapsed = np.maximum(0, t)
        xyz = np.column_stack((3 + x_speed*elapsed, 17.5 - 14*elapsed, 1 + 3.8*elapsed - 4.905*np.square(elapsed)))
        xyz[:, 2] = np.maximum(.15, xyz[:, 2])
        if reverse:
            xyz = xyz[::-1].copy()
        c = self.camera
        uv = cv.projectPoints(xyz, c['r'], c['t'], c['K'], c['D'])[0][:, 0]
        stamps = shift + 2 + t
        mono = np.column_stack((stamps, uv + offset, np.where(split & (t > .45), 2, 1)))
        sensor = np.column_stack((stamps, xyz))
        people = [(3.5, 18), (7.5, 13), (2, 1.5), (8, 1.5)] if formation else []
        samples = [(shift+i/10, people) for i in range(60)]
        return analyze(samples, sensor, mono, c, shift, shift+6)

    def test_motion_without_ending_cannot_score(self):
        result = self.run_search()
        self.assertEqual(len(result['serves']), 1)
        p = result['serves'][0]
        self.assertAlmostEqual(p['t'], 2, delta=.08)
        self.assertIsNone(p['conditionalWinnerSide'])
        self.assertFalse(p['scoreEligible'])
        self.assertIsNone(result['officialScore'])
        later = self.run_search(shift=41)['serves'][0]
        self.assertAlmostEqual(later['t'] - p['t'], 41)

    def test_missing_or_inconsistent_evidence(self):
        for args in [dict(reverse=True), dict(formation=False), dict(split=True), dict(offset=30), dict(x_speed=-1)]:
            with self.subTest(**args):
                self.assertEqual(self.run_search(**args)['serves'], [])


if __name__ == '__main__':
    unittest.main()
