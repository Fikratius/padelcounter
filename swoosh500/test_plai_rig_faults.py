"""Service ambiguity checks with hand-built bearings, no reference results."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .plai_rig_bounce import Sample
from .plai_rig_faults import eligible, review, veto


def sample(t, side, slope, angle=.12):
    return Sample(t=t, side=side, slope=slope, azimuth=angle, ids=('sensor',))


def event(t=3., kind='angular_double_bounce'):
    return dict(t=t, firstTurn=t-.8, availableAt=t+1.9, side='near',
                evidence=kind, scoreEligible=False)


def packets():
    header = dict(schema='swoosh-rays-v1', matchId='a', clockId='twin-pixels',
                  fps=30, mountSide=1, firstServerSide=-1, nearTeam=0,
                  start=0., format='golden', setsToWin=2)
    yield header
    for i in range(180):
        rays = []
        if 30 <= i <= 40:
            d = (-1, 0., .1+(i-30)*.05)
            rays.append(dict(camera='-1:0', side=-1, origin=[.015,-.06,.76],
                             direction=[v/math.hypot(*d) for v in d], angularSigma=.002,
                             observationId=str(i), provenance='input_ray', readyAt=i/30+.2))
        yield dict(t=i/30, readyAt=i/30+.2, candidates=rays)


class ServiceChecks(unittest.TestCase):
    def test_pair_needs_prior_motion(self):
        q = event()
        self.assertEqual(veto(q, []), 'unresolved_service_pair')
        # A still actor is not a crossing.
        self.assertTrue(veto(q, [sample(1+i/30, -1, .2) for i in range(15)]))
        # A valid approach can be observed by a single camera.
        self.assertIsNone(veto(q, [sample(1+i/30, -1, .6-i*.05) for i in range(8)]))
        self.assertIsNone(veto(q, [sample(1+i/30, 1, .6-i*.05) for i in range(8)]))

    def test_near_net_tail(self):
        rows = [sample(2.5+i/30, 1, -.47) for i in range(15)]
        for kind in ('low_after_return', 'uncleared_net', 'net_approach'):
            q = event(kind=kind)
            self.assertEqual(veto(q, rows), 'isolated_ball_at_net')
            exchange = [sample(1+i/30, -1, .05*i) for i in range(7)]
            self.assertIsNone(veto(q, exchange+rows))
        # Vetoes do not recast wall decisions.
        self.assertIsNone(veto(event(kind='glass_before_floor'), rows))

    def test_stationary_drop(self):
        rows = [sample(2+i/30, 1, -.094+(.013 if i > 0 else .016)*abs(i))
                for i in range(-6, 7)]
        q = event(kind='uncleared_net')
        self.assertEqual(veto(q, rows), 'service_drop_without_exchange')
        self.assertIsNone(veto(q, [sample(.4+i/30,-1,.06*i) for i in range(7)]+rows))

    def test_publication_is_not_retroactive(self):
        # The arc at 1s cannot validate a pair before it. It can support a later one.
        events = [event(.95), event()]
        with TemporaryDirectory() as tmp:
            f = Path(tmp)/'rays.jsonl'
            f.write_text(''.join(json.dumps(x)+'\n' for x in packets()))
            self.assertEqual(eligible(f, events), [events[1]])
            self.assertEqual([r for e,r in review(f, events)], ['unresolved_service_pair', None])
            self.assertEqual(events, [event(.95), event()])

    def test_reject_oracle_and_bad_calls(self):
        with TemporaryDirectory() as tmp:
            f = Path(tmp)/'rays.jsonl'
            rows = list(packets())
            f.write_text(''.join(json.dumps(x)+'\n' for x in rows))
            with self.assertRaises(ValueError):
                eligible(f, [dict(event(),scoreEligible=True)])
            rows[2]['truth'] = 'near'
            f.write_text(''.join(json.dumps(x)+'\n' for x in rows))
            with self.assertRaises(ValueError):
                eligible(f, [event()])


if __name__ == '__main__':
    unittest.main()
