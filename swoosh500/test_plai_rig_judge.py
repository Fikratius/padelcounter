"""Checks for the net judge, independent of archived match data."""
import importlib.util
import unittest
from .plai_rig_judge import Dot, clusters, decide, dots, double, fuse, moving


def ball(t, y, z, sign=None, x=4):
    side = 1 if y > 10 else -1
    return Dot(t, side, (side*.9, .09, (z-.76)/5), True,
               dict(xyz=[x, y, z], travelSign=sign))


def tail():
    # Two floor turns separated by half a second.
    return [ball(i/20, 13+i*.12, .04+.019*min(abs(i-4), abs(i-14))**2)
            for i in range(19)]


def feed(track, until):
    frames = {round(q.t*20):q for q in track}
    return [(i/20, i/20+.34, frames.get(i)) for i in range(until)]


class JudgeTest(unittest.TestCase):
    def test_turns_and_winner(self):
        self.assertEqual(double(tail()).t, .7)
        decision, = clusters(feed(tail(), 90))
        self.assertEqual(decision['evidence'], 'two_floor_turns')
        self.assertEqual(decision['side'], 'near')
        self.assertFalse(decision['scoreEligible'])
        self.assertGreaterEqual(decision['availableAt'], decision['t']+2.2)

    def test_no_future_or_eof_flush(self):
        self.assertEqual(list(clusters(feed(tail(), 50))), [])
        first = list(clusters(feed(tail(), 80)))
        future = [ball(6+i/20, 5, 1+i*.05) for i in range(8)]
        self.assertEqual(list(clusters(feed(tail()+future, 200)))[:1], first)

    def test_return_overrides_earlier_bounces(self):
        ongoing = tail()+[ball(1.3+i/20, 7-i*.1, 2+i*.05) for i in range(9)]
        self.assertIsNone(decide(ongoing, 4.3)['side'])

    def test_gap_and_intervening_hit(self):
        self.assertIsNone(double(tail()[:7]+tail()[11:]))
        q = tail()
        q[9] = ball(.45, 14.1, .52, -1)
        self.assertIsNone(double(q))
        q[9] = ball(.45, 7, .52)
        self.assertIsNone(double(q))

    def test_highlight_and_rolling_spare(self):
        self.assertFalse(moving([ball(i/20, 5+i*.02, .05) for i in range(10)]))
        self.assertFalse(moving([Dot(i/20, 1, (.9, i*.01, .16), False, None)
                                 for i in range(20)]))
        self.assertFalse(moving(tail()[:2]))

    def test_serve_dying_in_net(self):
        rows = [ball(i/20, 1.8+.5*i, .7, 1) for i in range(17)]
        result = decide(rows, 4.)
        self.assertTrue(result['serve'])
        self.assertEqual(result['evidence'], 'possible_first_fault')
        self.assertIsNone(result['side'])
        self.assertEqual(list(fuse([result], [dict(t=1., availableAt=3., side='far')], 9)), [])

    def test_incomplete_cannot_use_late_reaction(self):
        row = dict(t=4., availableAt=6.55, side=None, raysTicks=8, evidence='lost_high')
        reaction = dict(t=5., availableAt=9.2, side='near', nearProbability=.7)
        self.assertEqual(list(fuse([row], [reaction], 10.7)), [])
        self.assertEqual(list(fuse([row], [dict(reaction, availableAt=11.)], 20)), [])
        call, = fuse([row], [reaction], 11)
        self.assertEqual((call['t'], call['side'], call['availableAt']), (5., 'near', 10.8))

    def test_rearm(self):
        decision = decide(tail(), 4)
        self.assertEqual(len(list(fuse([decision, dict(decision,t=3.)], [], 8.))), 1)

    def test_packet_isolation(self):
        header = dict(schema='swoosh-rays-v1', matchId='A', clockId='twin-pixels',
                      fps=30, mountSide=1, firstServerSide=1, nearTeam=0, start=0,
                      format='golden', setsToWin=2)
        rows = [dict(t=i/30, readyAt=i/30+.2, candidates=[]) for i in range(30)]
        def run(h, frames):
            return list(dots(iter([h]+frames)))
        self.assertEqual(run(header, rows), run(dict(header, matchId='B', firstServerSide=-1,
                                                    nearTeam=1), rows))
        with self.assertRaises(ValueError):
            run(header, rows[1:])
        with self.assertRaises(ValueError):
            run(header, [dict(rows[0], winner='near')])
        with self.assertRaises(ValueError):
            run(dict(header, xyz=[]), rows)

    @unittest.skipUnless(importlib.util.find_spec('av') and importlib.util.find_spec('cv2'),
                         'Video dependencies not installed')
    def test_disjoint_continuous_drills(self):
        from .plai_rig_drill import series
        train, a = series()
        test, b = series(True)
        self.assertNotEqual(a, b)
        for scene, reference in ((train, a), (test, b)):
            self.assertEqual(len(scene['xyz']), len(scene['feet']))
            self.assertEqual(len(reference['labels']), 20)
            self.assertEqual({q['side'] for q in reference['labels']}, {'near','far'})
            self.assertEqual(sum(q['kind']=='serve' for q in scene['events']), 20)
            self.assertIsNone(scene['winner'])
            self.assertFalse(scene['scoreEligible'])
