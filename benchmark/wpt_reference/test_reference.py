import json
import unittest

from . import verify as v


class WptReference(unittest.TestCase):
    def test_journal(self):
        self.assertEqual(v.verify(), dict(states=93,points=90,gaps=2,complete=False))

    def test_rules(self):
        self.assertEqual(v.step('1:0 40:40',1),'1:1 0:0')
        self.assertEqual(v.step('5:4 40:0',0),'6:4 0:0 0:0')
        self.assertEqual(v.step('6:4 0:0 40:30',0),'6:4 1:0 0:0')
        rows = [[60,90,'0:0 0:0'],[105,150,'0:0 0:30']]
        points,gaps = v.derive(rows,[['0:0',60,0]])
        self.assertFalse(points)
        self.assertEqual(len(gaps),1)
        with self.assertRaises(ValueError):
            v.derive(rows,[['0:0',60,1]])

    def test_end_windows(self):
        source = json.loads((v.D/'FinalM.json').read_text(encoding='utf8'))
        manual = json.loads((v.D/'FinalM-ends.json').read_text(encoding='utf8'))
        self.assertEqual(manual['videoSha256'],v.SHA)
        self.assertFalse(manual['complete'] or manual['scoreEligible'] or manual['causesCertified'])
        self.assertEqual(len(manual['points']),15)
        for s,m in zip(source['points'][:15],manual['points'],strict=True):
            self.assertEqual([s['team'],s['nearTeam'],s['frame']],
                             [m['team'],m['nearTeam'],m['displayFrame']])
            a,b = m['frameWindow']
            self.assertTrue(a < b <= min(s['frame'],m['nextEditCandidateFrame']))
            self.assertAlmostEqual(m['t'],(a+b)/60,delta=.00051)
        self.assertEqual(manual['skipped'][0]['displayFrame']/30,source['gaps'][0]['to_s'])
        candidate = manual['repeatCandidates'][0]
        a,b = candidate['serveWindowStarts']
        self.assertTrue(a<candidate['cutFrame']<b)
        self.assertFalse(candidate['awardBetween'])
        self.assertFalse(any(a<=q['frame']<=b for q in source['points']))
