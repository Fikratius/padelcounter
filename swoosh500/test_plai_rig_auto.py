import unittest
from .plai_rig_auto import startup


def rows(sides, players=False, fps=30):
    for i,s in enumerate(sides):
        yield dict(readyAt=(i+1)/fps, candidates=[dict(side=j) for j in s],
                   players=dict(players=[dict(observed=players)]))


class StartupTests(unittest.TestCase):
    def test_exposure_votes_once_and_requires_both_sides(self):
        self.assertEqual(startup(rows([[-1,-1]]*30+[[1,1]]*5),30),(None,None))
        self.assertEqual(startup(rows([[-1,1]]*30),30),(None,None))
        self.assertEqual(startup(rows([[-1],[1]]*6),30),('flight',.4))

    def test_rates_and_player_precedence(self):
        self.assertEqual(startup(rows([[-1],[1]]*6,fps=50),50),(None,None))
        self.assertEqual(startup(rows([[-1],[1]]*10,fps=50),50),('flight',.4))
        self.assertEqual(startup(rows([[-1],[1]]*7,True),30),('exchange',1/30))

    def test_latch_ignores_future(self):
        def packets():
            yield from rows([[1],[-1]]*6)
            raise AssertionError('read past first two-sided flight')
        self.assertEqual(startup(packets(),30)[0],'flight')

    def test_wait_one_player_packet_before_committing_to_flight(self):
        def packets():
            yield from rows([[1], [-1]] * 6)
            yield dict(readyAt=.43, candidates=[])
            yield dict(readyAt=.5, candidates=[], players=dict(
                readyAt=.5, players=[dict(observed=True)]))
            raise AssertionError('read past the first released player observation')
        self.assertEqual(startup(packets(), 30, wait_for_players=True), ('exchange', .5))

    def test_pending_vote_expires_and_cannot_use_a_late_pose(self):
        def packets():
            yield from rows([[1], [-1]] * 6)
            yield dict(readyAt=.6, candidates=[], players=dict(
                readyAt=.61, players=[dict(observed=True)]))
            raise AssertionError('read past the single player period')
        self.assertEqual(startup(packets(), 30, wait_for_players=True), ('flight', .6))
        short = rows([[1], [-1]] * 6)
        self.assertEqual(startup(short, 30, wait_for_players=True), (None, None))

    def test_absent_player_channel_keeps_the_original_clock(self):
        stream = [dict(readyAt=q['readyAt'], candidates=q['candidates'])
                  for q in rows([[1], [-1]] * 6)]
        self.assertEqual(startup(stream, 30, wait_for_players=True), ('flight', .4))
