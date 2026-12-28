import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .plai_recoil_eval import evaluate


class ContactEvalTest(unittest.TestCase):
    def test_requires_correct_contact_winner_and_unique_time(self):
        with TemporaryDirectory() as folder:
            labels = [dict(t=t, play=kind, side='far', kind='point', seed=i, confidence='high')
                      for i, (t, kind) in enumerate([(10,'glass'), (20,'net'), (30,'net'),
                                                      (40,'net'), (41,'net')])]
            ref = Path(folder)/'ref'
            ref.write_text(json.dumps(dict(labels=labels, bounds=[0,60])))
            events = Path(folder)/'calls'
            with events.open('w') as f:
                for time, side, evidence in [(10,'far','glass_before_floor'),
                                              (20,'near','uncleared_net'),
                                              (30,'far','lost_flight'),
                                              (40,'far','uncleared_net'),
                                              (50,'far','uncleared_net')]:
                    print(json.dumps(dict(t=time, side=side, evidence=evidence,
                                          availableAt=time+3, scoreEligible=False)), file=f)
            digest = hashlib.sha256(events.read_bytes()).hexdigest()
            result = evaluate(events, digest, ref)
            self.assertEqual(result['correct'], 2)
            self.assertEqual(result['contacts']['glass'], dict(known=1, proposed=1, correct=1))
            self.assertEqual(result['contacts']['net'], dict(known=4, proposed=3, correct=0))
            with self.assertRaises(ValueError):
                evaluate(events, '0'*64, ref)
