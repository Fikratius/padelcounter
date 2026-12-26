"""Offline tests of review logic only. No fabricated match is scored."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from . import audit as a


class TestAudit(unittest.TestCase):
    def test_legal_transition_and_unknowns(self):
        x=(0,(0,0),('0','0'))
        y=(0,(0,0),('15','0'))
        z=(0,(0,0),('30','0'))
        self.assertEqual(a.changes([x]*3+[None]+[y]*3)[0],[dict(t=2)])
        for batch in ([x]*2+[y]*3, [x]*3+[None]*3+[y]*3, [x]*3+[z]*3,
                      [x]*3+[z]+[y]*3, [x]*3+[(1,*y[1:])]*3):
            self.assertEqual(a.changes(batch)[0],[])

    def test_visual_change_and_flicker(self):
        x=np.zeros((a.H,a.W),np.uint8)
        for col in a.COLS[:2]:
            for row in a.ROWS:
                x[row-8:row+8,col-6:col+6]=230
        y=x.copy()
        y[a.ROWS[0]-5:a.ROWS[0]+5,a.COLS[0]-4:a.COLS[0]+4]=0
        self.assertEqual(a.visual_changes(np.stack([x]*5+[y]*5))[0],[dict(t=2.5)])
        self.assertEqual(a.visual_changes(np.stack([x]*5+[y]+[x]*5))[0],[])
        self.assertIsNotNone(a.glyph(x,0,0))
        self.assertIsNone(a.glyph(y,2,0))

    def test_no_bank_and_ambiguous_templates(self):
        frames=np.zeros((210,a.H,a.W),np.uint8)
        events,visual,stats=a.review(frames,105.)
        self.assertFalse(stats['templateBankComplete'])
        self.assertEqual((events,visual,stats['readableSamples']),([],[],0))
        shape=np.zeros((32,32),bool)
        self.assertIsNone(a.identify((16,shape),{'0':np.array([shape]),'1':np.array([shape])}))

    def test_one_to_one_timing_ignores_team(self):
        events=[dict(t=2.),dict(t=10.),dict(t=20.)]
        points=[dict(t=2.,team=None),dict(t=2.5,team=1),dict(t=5.,team=0),dict(t=21.1,team=1)]
        self.assertEqual(a.compare_times(events,points),
                         dict(predictionWindows=4,withinOneSecond=1,minusOneToPlusFiveSeconds=2))
        self.assertEqual(a.compare_times(events,points),
                         a.compare_times(events,[dict(t=p['t']) for p in points]))

    def test_time_control(self):
        points = [dict(t=3,team=0),dict(t=33,team=1)]
        self.assertIsNone(a.timing_control([],points,420))
        out = a.timing_control([dict(t=4),dict(t=35)],points,420)
        self.assertEqual(out['observed'],2)
        self.assertEqual(out['shifts'],20)
        self.assertEqual(out['shiftMax'],0)

    def test_all_seals_before_shared_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp)/'test.mp4'
            video.write_bytes(b'video')
            a1, a2 = (Path(tmp)/name for name in ('one.json','two.json'))
            doc = dict(schema='plai-blind-prediction-v1', rules=dict(format='golden',setsToWin=2),
                       videoSha256=a.sha(video), duration=a.DURATION, complete=False,
                       overlayMasked=True, manual=False, referenceProvided=False)
            for path, t in [(a1,25.), (a2,5.)]:
                path.write_text(json.dumps(dict(doc, points=[dict(t=t,team=None)])))
            with patch.object(a,'crops') as decode, patch.object(a,'review',return_value=([dict(t=5.)],[],{})):
                with self.assertRaises(ValueError):
                    a.audit_many(video,{a1:a.sha(a1), a2:'0'*64},'456242219')
                decode.assert_not_called()
                results = a.audit_many(video,{a1:a.sha(a1),a2:a.sha(a2)},'456242219')
                self.assertEqual([r['withinOneSecond'] for r in results], [0,1])
                decode.assert_called_once()

    def test_seal_video_binding_and_private_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            video=Path(tmp)/'video.mp4'
            video.write_bytes(b'test')
            forecast=Path(tmp)/'pred.json'
            doc=dict(schema='plai-blind-prediction-v1',rules=dict(format='advantage',setsToWin=2),
                     videoSha256=a.sha(video),duration=a.DURATION,points=[dict(team=0,t=123.5)],
                     complete=False,overlayMasked=True,manual=False,referenceProvided=False)
            forecast.write_text(json.dumps(doc))
            digest=a.sha(forecast)
            with patch.object(a,'crops') as decode, patch.object(a,'review',return_value=([dict(t=123.5)],[],{})):
                for seal,source in [('0'*64,'456242219'),(digest,'456242681'),(digest,'456242152')]:
                    with self.assertRaises(ValueError):
                        a.audit(video,forecast,seal,source)
                video.write_bytes(b'changed')
                with self.assertRaises(ValueError):
                    a.audit(video,forecast,digest,'456242219')
                video.write_bytes(b'test')
                forecast.write_text(json.dumps(dict(doc,overlayMasked=False)))
                with self.assertRaises(ValueError):
                    a.audit(video,forecast,a.sha(forecast),'456242219')
                decode.assert_not_called()
                forecast.write_text(json.dumps(doc))
                result=a.audit(video,forecast,digest,'456242219')
                self.assertEqual(result['withinOneSecond'],1)
                self.assertFalse(result['scoreEligible'] or result['referenceVerified'])
                for private in [str(video),digest,doc['videoSha256'],'123.5','"team"','"points"']:
                    self.assertNotIn(private,json.dumps(result))
                self.assertEqual(a.sha(forecast),digest)
                decode.side_effect=lambda *_: forecast.write_bytes(b'changed')
                with self.assertRaises(ValueError):
                    a.audit(video,forecast,digest,'456242219')
