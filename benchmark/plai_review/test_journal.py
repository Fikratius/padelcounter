"""Only synthetic sequences and aggregate assertions. No private video required."""
import json
import unittest

from . import journal as j


def stable(*sequence):
    return [s for s in sequence for _ in range(4)]


A = ((),(0,0),('15','0'))
B = ((),(0,0),('0','15'))
BOTH = ((),(0,0),('15','15'))
BLANK = ((),(0,0),None)


class Journal(unittest.TestCase):
    def test_no_inventions(self):
        empty = j._aggregate(stable(A,BOTH),False,[])
        self.assertEqual(empty['optimalPaths'],0)
        gap = j._aggregate(stable(BLANK,BOTH),False,[])
        self.assertEqual(gap['conditionalPoints'],0)
        self.assertEqual(gap['blankPointColumns'],1)
        self.assertFalse(gap['reachesLastDisplay'])
        self.assertEqual(j._aggregate(stable(j.ZERO)+[A]*2+stable(BOTH),False,[])['conditionalPoints'],0)

    def test_ambiguity_and_rollback(self):
        d = j._aggregate(stable(BLANK,A,j.ZERO,A,BOTH),False,[])
        self.assertEqual(d['adjacentRollbacks'],1)
        self.assertEqual(d['optimalPaths'],2)
        self.assertEqual(d['ambiguousTimes'],1)
        self.assertEqual(d['ambiguousRows'],0)
        self.assertEqual(d['unanimousEvents'],1)
        d = j._aggregate(stable(j.ZERO,A,B,BOTH),False,[])
        self.assertEqual(d['optimalPaths'],2)
        self.assertEqual(d['ambiguousRows'],2)
        self.assertEqual(d['ambiguousTimes'],1)
        self.assertEqual(d['unanimousEvents'],0)

    def test_observed_legal_set_and_tentative_terminal_only(self):
        state = ((0,0),(0,0),('0','0'))
        series = [BLANK]
        for team in [0]*24+([0]*4+[1]*4)*6+[0]*6:
            state = j.point.advance(state,team,golden=True)
            prior = (6,0) if state[0][0] else ()
            points = None if state[1]==(0,0) and state[2]==('0','0') else state[2]
            series.append((prior,state[1],points))
        frames = stable(*series)+[None]*10
        for graphic in [False,True]:
            report = j._aggregate(frames,graphic,[])
            self.assertEqual(report['conditionalPoints'],78+int(graphic))
            self.assertEqual(report['ordinaryDisplaySteps'],78)
            self.assertEqual(report['insertedPoints'],0)
            self.assertEqual(report['conditionalFinalStep'],graphic)
            self.assertFalse(report['complete'] or report['scoreCertified'])
        self.assertFalse(j._aggregate(stable(*series),True,[])['conditionalFinalStep'])

    def test_forecasts_do_not_select_path_or_leak_events(self):
        points = [dict(t=1.789,side='near',team=0),dict(t=5.123,side='far',team=1)]
        doc = dict(duration=300.,points=points,cuts=[],changeEnds=False,method='plai-rally-v1')
        states = stable(BLANK,A,j.ZERO,A,BOTH)
        d = j._aggregate(states,False,[doc,dict(doc,points=[])])
        self.assertEqual(d.pop('reports')[1]['allPathRanges']['timeMatches'],[0,0])
        comparison = j._aggregate(states,False,[doc])
        self.assertEqual(comparison.pop('reports')[0]['allPathRanges']['timeMatches'],[2,2])
        self.assertEqual(d,comparison)
        raw = json.dumps(j._aggregate(states,False,[doc]))
        for word in ('1.789','5.123','"team"','"t"','"points"','"side"','"timeline"','"games"'):
            self.assertNotIn(word,raw)
