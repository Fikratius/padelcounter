"""Synthetic timing invariants. No rally labels or real match accuracy claims."""
import json
import unittest

import numpy as np

from . import tempo


def fixture():
    scores = np.full((300,12,3),-8.,np.float32)
    scores[:,0] = [9,900,400]  # persistent glare should never become a flight
    for first,last in ((20,64),(110,159),(260,299)):
        for i in range(first,last+1):
            scores[i,1] = [2,760+7*(i-first),420]
    mini = np.zeros((60,90,160,3),np.uint8)
    # Only the near court is active. The far court remains entirely quiet.
    mini[1::2,52:61,78:85,0] = 100
    mini[34:50] = 0  # rest before the final, unfinished flight
    return scores,mini


class Tempo(unittest.TestCase):
    def test_one_active_half_can_bridge_a_dropout(self):
        scores,mini = fixture()
        windows,stats,values = tempo.segment(scores,mini,[],30)
        self.assertEqual(windows,[(20,159,0)])
        self.assertTrue(stats['openTail'])
        self.assertEqual((stats['bridgedGaps'],stats['truncatedBouts']),(1,1))
        self.assertEqual(values.shape,(60,2))
        self.assertFalse(values[:,1].any())
        self.assertEqual(tempo.segment(scores,mini,[],30000/1001)[0],windows)
        json.dumps(stats,allow_nan=False)

    def test_rest_separates_measured_endpoints(self):
        scores,mini = fixture()
        mini[13:23] = 0
        windows,stats,_ = tempo.segment(scores,mini,[],30)
        self.assertEqual(windows,[(20,64,0),(110,159,0)])
        self.assertEqual((stats['bridgedGaps'],stats['activityFits']),(0,1))

    def test_cut_resets_motion_and_censors_truncated_flight(self):
        scores,mini = fixture()
        windows,stats,values = tempo.segment(scores,mini,[72],30)
        self.assertEqual(windows,[(110,159,72)])
        self.assertEqual(stats['truncatedBouts'],2)
        self.assertFalse(values[15].any())
        windows,stats,_ = tempo.segment(scores[:250],mini[:50],[72],30)
        self.assertFalse(stats['openTail'])

    def test_noise_and_no_flight_are_not_points(self):
        scores,mini = fixture()
        self.assertEqual(tempo.segment(scores,mini*0,[],30)[0],[])
        self.assertEqual(tempo.segment(scores,mini//40,[],30)[0],[])
        scores[:,1] = [-8,950,450]
        self.assertEqual(tempo.segment(scores,mini,[],30)[1]['supportedFrames'],0)
        with self.assertRaises(ValueError):
            tempo.segment(scores,mini[:-3],[],30)
        with self.assertRaises(ValueError):
            tempo.segment(scores,mini,[-1],30)

    def test_duration_fit_changes_only_ambiguous_gaps(self):
        short = tempo._centres(np.log([.3,.35,.4,1.1,1.2,1.3]),3)
        long = tempo._centres(np.log([1.6,1.8,2,5,6,7]),3)
        ticks = np.arange(60)*5
        for model, expected in ((short,False),(long,True)):
            self.assertEqual(tempo._join(ticks,np.full(60,.55),20,65,30,model),expected)
            self.assertFalse(tempo._join(ticks,np.zeros(60),20,65,30,model))
            self.assertFalse(tempo._join(ticks,np.ones(60),20,180,30,model))
        self.assertIsNone(tempo._centres(np.zeros(50),3))

    def test_fit_is_per_scene(self):
        obs = np.zeros(750,bool)
        for start in (0,52,104,156,310,464,618):
            obs[start:start+40] = True
        values = np.zeros((150,2))
        values[10:140,1] = 28
        _,stats = tempo._scene(obs,values,np.arange(150)*5,30)
        self.assertEqual(stats['gapFits'],1)
        self.assertEqual(stats['activityFits'],1)
