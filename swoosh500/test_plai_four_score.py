"""The scorer has access to optical packets only."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .plai_four_score import groups, judge, proposal
from .test_plai_rig_judge import feed, tail


class Arbitration(unittest.TestCase):
    def setUp(self):
        self.group, = groups(feed(tail(), 90))
        self.hit = dict(start=0., t=.8, availableAt=3.3, evidence='glass_before_floor',
                        side='far', scoreEligible=False)
        self.arc = dict(t=.7, firstTurn=.2, availableAt=2.6, evidence='angular_double_bounce',
                        side='near', scoreEligible=False)

    def test_no_eof(self):
        self.assertFalse(list(groups(feed(tail(), 50))))
        self.assertEqual(list(groups(feed(tail(), 200))), [self.group])

    def test_release_and_group_boundary(self):
        q = self.group
        self.assertEqual(proposal(q, [self.hit], [self.arc]), self.hit)
        for hit in (dict(self.hit, availableAt=8.), dict(self.hit, start=.05)):
            e = proposal(q, [hit], [self.arc])
            self.assertEqual(e['evidence'], 'angular_double_bounce')
            self.assertEqual(e['availableAt'], q['availableAt'])
        self.assertEqual(proposal(q, [], [dict(self.arc, availableAt=88.)]), q)

    def test_no_assumption_of_second_serve(self):
        self.assertIsNone(proposal(dict(self.group, evidence='possible_first_fault'),
                                   [self.hit], [self.arc]))
        self.assertIsNone(proposal(dict(self.group, weakServe=True), [], [self.arc]))

    def test_packet_and_no_manual_results(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'stream'
            header = dict(schema='swoosh-rays-v1', matchId='unseen', clockId='twin-pixels',
                          fps=30, mountSide=1, firstServerSide=1, nearTeam=0, start=0,
                          format='golden', setsToWin=2)
            rows = [dict(t=i/30, readyAt=i/30+.2, candidates=[]) for i in range(130)]
            path.write_text('\n'.join(map(json.dumps, [header]+rows)))
            self.assertEqual(judge(path, Path(tmp)/'a')['events'], 0)
            rows[-1]['winner'] = 'near'
            path.write_text('\n'.join(map(json.dumps, [header]+rows)))
            with self.assertRaises(ValueError):
                judge(path, Path(tmp)/'b')
