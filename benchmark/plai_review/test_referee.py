"""Private fixture tests for seal ordering, row ambiguity and abstention coverage."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import referee as r


class Referee(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.video = root/'confidential.mp4'
        self.video.write_bytes(b'synthetic')
        self.pin = r.audit.sha(self.video)
        self.start(patch.dict(r.PINS,{r.TEST:(self.pin, r.audit.DURATION, 0)}))
        points = [dict(t=116.25,side='near',team=0),dict(t=152.5,side=None,team=None),
                  dict(t=180.,side='near',team=None)]
        rules = dict(format='golden',setsToWin=2)
        self.doc = dict(schema='plai-blind-prediction-v1',method='plai-joint-v1',
                        videoSha256=self.pin, duration=r.audit.DURATION, rules=rules,
                        mask=[0,0,.35,.28],wallMask=[.65,0,.35,.15],overlayMasked=True,referenceProvided=False,
                        audioUsed=False,sourceIdentityVerified=True,manual=False,
                        teamMappingVerified=False,complete=False,scoreCertified=False,
                        scoreEligible=False,points=points,cuts=[],scorecard=r.build(points,rules))
        self.a,self.b = root/'a.json',root/'b.json'
        self.first = self.write(self.a)
        self.second = self.write(self.b,method='plai-react-v1')
        self.crops = self.start(patch.object(r.audit,'crops',return_value=object()))
        events = [dict(t=115.25,team=0),dict(t=154.,team=1),
                  dict(t=185.,team=1),dict(t=299.,team=0)]
        self.start(patch.object(r.point_audit,'decode',return_value=(events,dict(localTransitions=4))))
        self.start(patch.object(r.audit,'review',return_value=(events,events,dict(localTransitions=4))))

    def start(self, mock):
        self.addCleanup(mock.stop)
        return mock.start()

    def write(self,path,**updates):
        path.write_text(json.dumps({**self.doc,**updates}))
        return r.audit.sha(path)

    def test_cli_aggregate_only(self):
        args = ['referee',str(self.video),'--prediction',str(self.a),'--sha256',self.first,
                '--prediction',str(self.b),'--sha256',self.second]
        with patch('sys.argv',args),patch('sys.stdout',new_callable=io.StringIO) as stream:
            r.main()
        raw = stream.getvalue()
        self.assertEqual(len(raw.splitlines()),1)
        for term in (self.pin,self.first,str(self.video),'116.25','"timeline"','"team"','"points"'):
            self.assertNotIn(term,raw)
        result = json.loads(raw)
        self.assertFalse(result['scoreCertified'] or result['referenceVerified'])
        self.crops.assert_called_once()
        first,second = result['reports']
        self.assertEqual(second['method'],'plai-react-v1')
        self.assertEqual(first['minusOneToPlusFiveSeconds'],3)
        self.assertEqual(first['unmatchedTransitions'],1)
        self.assertEqual(first['numericControl']['shifts'],20)
        self.assertEqual(first['strictTeams']['matchedTeams'],1)
        self.assertEqual(first['conditionalTeams']['matchedTeams'],2)
        self.assertEqual(first['conditionalTeams']['fractionOfTransitions'],.5)
        self.assertEqual(first['strictTeams']['team0Top']['agree'],1)
        self.assertEqual(first['strictTeams']['team0Bottom']['disagree'],1)

    def test_preflight_all_seals_source_and_timeline(self):
        for key,value in (('audioUsed',True),('method','unknown'),('sourceIdentityVerified',False),
                          ('wallMask',None),('wallMask',[.65,0,.35,.11]),('changeEnds',0),
                          ('mask',[0,0,.3,.2]),('videoSha256','0'*64),('scorecard',{})):
            seal = self.write(self.b,**{key:value})
            with self.assertRaises(ValueError):
                r.review(self.video,[(self.a,self.first),(self.b,seal)])
        with self.assertRaises(ValueError):
            r.review(self.video,[(self.a,self.first),(self.b,self.second)])
        self.video.write_bytes(b'wrong source')
        with self.assertRaises(ValueError):
            r.review(self.video,[(self.a,self.first)])
        self.crops.assert_not_called()

    def test_fixed_serve_hypothesis_both_assignments_and_cuts(self):
        points = self.doc['points']
        for cuts, count in (([],2),([170.],1)):
            card = r.build(points,self.doc['rules'],cuts,change_ends=False)
            seal = self.write(self.b,method='plai-rally-v1',changeEnds=False,cuts=cuts,scorecard=card)
            result = r.review(self.video,[(self.b,seal)])['reports'][0]
            self.assertFalse(result['changeEnds'])
            self.assertEqual(result['fixedEnds'],dict(verified=False,matchedSides=count,
                                                      nearTopAgree=1,nearBottomAgree=count-1))

    def test_fixed_mapping_requires_corresponding_scorecard(self):
        seal = self.write(self.b,changeEnds=False)
        with self.assertRaisesRegex(ValueError,'conditional timeline'):
            r.review(self.video,[(self.b,seal)])
        self.crops.assert_not_called()

    def test_tampering_during_review(self):
        self.crops.side_effect=lambda *_:self.a.write_text('changed')
        with self.assertRaises(ValueError):
            r.review(self.video,[(self.a,self.first)])

    def test_one_to_one_no_time_adjustment_by_winner(self):
        two = [dict(t=10.,team=0),dict(t=11.,team=1)]
        self.assertEqual(r._pair(two,[9.]),[(1,0)])
        self.assertEqual(r._pair(two,[]),[])
        self.assertIsNone(r._coverage([],[],[])['fractionOfTransitions'])
