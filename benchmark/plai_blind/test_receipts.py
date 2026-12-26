"""Check the aggregate experiment receipts, not the performance of the scorer."""
import json
from pathlib import Path
import unittest

from swoosh500.plai_cpu_series import plan


class Receipts(unittest.TestCase):
    def test_real_input_accounting_and_controls(self):
        p = Path(__file__).resolve().parents[2]/'research/plai-blind-dec27/experiments.json'
        r = json.loads(p.read_bytes())
        self.assertFalse(r['scoreCertified'] or r['independentReference'] or r['heldOutMatchPass'])
        sources = {row['source']:row for row in r['runs']}
        originals = plan()['originals']
        self.assertEqual(set(originals), set(sources))
        for key, item in sources.items():
            self.assertEqual(item['videoSha256'], originals[key])
            self.assertRegex(item['predictionSha256'], '^[0-9a-f]{64}$')
            self.assertAlmostEqual(item['samples'],item['seconds']*6,delta=1.5)
            self.assertEqual(item['windows'],item['sideVotes']+item['weak'])
            self.assertLessEqual(item['projectedPointPrefix'],item['sideVotes'])
        for item in r['replication']['tracks']:
            self.assertEqual(item['windows'],sources[item['source']]['windows'])
            self.assertLessEqual(item['sideCues'],item['terminalTracks'])
            self.assertLessEqual(item['terminalTracks'],item['trackWindows'])
        timing = r['timingOnly']
        for mode, result in timing['comparisons'].items():
            item = sources[timing['source']] if mode=='baseline' else r['ablations'][mode]
            for kind,total in [('numeric',timing['localTransitions']),('visual',timing['visualChanges'])]:
                c = result[kind]
                self.assertLessEqual(c['withinOneSecond'],c['observed'])
                self.assertLessEqual(c['observed'],min(total,item['windows']))
                self.assertLessEqual(c['shiftMin'],c['shiftMedian'])
                self.assertLessEqual(c['shiftMedian'],c['shiftMax'])
                self.assertLessEqual(c['shiftsMeetingOrExceedingObserved'],c['shifts'])
        self.assertFalse(timing['referenceVerified'])
