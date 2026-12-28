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
