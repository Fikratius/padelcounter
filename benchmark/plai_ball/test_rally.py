"""Negative controls and measured motion under occlusion."""
import unittest

import numpy as np

from . import drive, rally


class Rally(unittest.TestCase):
    def test_keep_flight_ignore_brighter_spare(self):
        s = np.zeros((90,12,3),np.float32)
        s[:,:,0] = -100.
        s[:,0] = [8,700,465]
        s[27:44,1,0] = 1.
        s[27:44,1,1] = 900
        s[27:44,1,2] = 390+np.arange(17)*18
        s[33,1,0] = -100
        clean,speed = drive.moving(s,30)
        self.assertEqual(speed[33],0)
        self.assertEqual(speed[32],18)
        self.assertEqual(speed[34],18)
        self.assertTrue(np.all(clean[:,0,0][clean[:,0,1]==700]<0))
        self.assertFalse(speed[:27].any() or speed[44:].any())
        self.assertEqual(s[32,0,0],8)

    def test_fit_motion_without_point_labels(self):
        t = np.arange(1080)
        moving = t%60<9
        power = np.column_stack([moving*40,moving*10])
        score,fit = rally.latent(power,moving)
        self.assertTrue(fit)
        self.assertGreater(score[moving].mean(),.8)
        self.assertLess(score[(t%60)==33].mean(),.1)
        self.assertFalse(rally.latent(power,moving*0)[1])

    def test_no_flight_from_stationary_or_empty_view(self):
        s = np.zeros((100,12,3),np.float32)
        s[:,0] = [8,720,500]
        for implementation in (drive,rally):
            w,stats,values,clean = implementation.segment(
                s,np.zeros((20,90,160,3),np.uint8),[65],30)
            self.assertEqual(w,[])
            self.assertFalse(stats['openTail'])
            self.assertFalse((clean[:,:,0]>=0).any())

    def test_direction_does_not_force_a_winner(self):
        s = np.zeros((12,12,3),np.float32)
        s[:,:,0] = -100
        s[:,0,0] = 3
        row = dict(side=None,nearVote=.51,ballNearVote=.5,reason='weak_vote')
        for y,dy,side in ((500,14,'far'),(370,-16,'near'),(850,-10,None),(300,0,None)):
            s[:,0,2] = y+dy*np.arange(12)
            out, = drive.classify([row],[(0,11,0)],s,30)
            self.assertEqual(out['side'],side)
        self.assertIsNone(row['side'])
