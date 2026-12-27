"""Synthetic appearance controls. No recorded imagery or ground-truth scores."""
import json
import unittest

import numpy as np

from .ends import analyse


def scene(colours, swaps=(), hidden=(), blink=False):
    # Twelve blocks. Only the 2 Hz samples are materialised in the fixture.
    mini = np.zeros((12*90,90,160,3),np.uint8)
    for i,f in enumerate(mini[::3]):
        block = i//30
        if block in hidden or (blink and i%2):
            continue
        first, second = colours[::-1] if block in swaps else colours
        x = 72 if blink else 71+16*(i%2)
        width = 16 if blink else 4
        f[54:58,x:x+width] = (150,*first)
        f[31:34,x:x+width] = (120,*second)
    return mini


class CourtEnds(unittest.TestCase):
    def test_distinct_moving_apparel_does_not_require_specific_colours(self):
        for colours in (((75,165),(165,75)), ((193,199),(63,61))):
            report = analyse(scene(colours),[],30)
            self.assertTrue(report['fixedEndsLikely'])
            self.assertFalse(report['switchLikely'] or report['teamMappingVerified'] or report['scoreEligible'])
            self.assertEqual(report['testedBlocks'],8)
            self.assertEqual(report['confidence'],1.)
            json.dumps(report,allow_nan=False)

    def test_reversal_requires_both_signatures(self):
        colours = ((75,165),(165,75))
        report = analyse(scene(colours,swaps=(7,8,9)),[],30)
        self.assertTrue(report['switchLikely'])
        self.assertFalse(report['fixedEndsLikely'])
        self.assertEqual((report['stableBlocks'],report['reversedBlocks']),(5,3))
        report = analyse(scene(colours,swaps=(7,)),[],30)
        self.assertFalse(report['switchLikely'] or report['fixedEndsLikely'])

    def test_missing_interval_is_not_evidence(self):
        report = analyse(scene(((75,165),(165,75)),hidden=(6,7)),[],30)
        self.assertEqual((report['uncertainBlocks'],report['longestUnclearRun']),(2,2))
        self.assertEqual(report['confidence'],.75)
        self.assertFalse(report['fixedEndsLikely'] or report['switchLikely'])

    def test_identical_apparel_and_flashing_signs(self):
        for clip in (scene(((75,165),(75,165))), scene(((75,165),(165,75)),blink=True)):
            report = analyse(clip,[],30)
            self.assertEqual(report['reason'],'indistinct_foreground')

    def test_camera_cut_short_recording_and_masks(self):
        clip = scene(((75,165),(165,75)))
        self.assertEqual(analyse(clip,[100],30)['reason'],'camera_cut')
        self.assertEqual(analyse(clip[:500],[],30)['reason'],'short_recording')
        clip[:] = 0
        clip[::2,20:38,48:55] = [150,75,165]
        clip[::2,20:28,105:111] = [120,165,75]
        self.assertFalse(analyse(clip,[],30)['fixedEndsLikely'])
