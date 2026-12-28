"""Offline prospective split and video provenance checks."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import plai_rig_split as split


class TestSplit(unittest.TestCase):
    def test_plan_only(self):
        plan = split.manifest()
        self.assertEqual(plan, split.manifest())
        for key in ('independentTest', 'scoreEligible', 'submitted', 'paidFallback',
                    'audioUsed', 'schedulerChanged', 'trainingPerformed'):
            self.assertFalse(plan[key])
        self.assertTrue(plan['cpuOnly'] and plan['requireMaskedVideo'])
        self.assertEqual(plan['maxChargeUsd'], 0)
        rows = plan['rows']
        self.assertEqual(len({r['source'] for r in rows}), 10)
        self.assertEqual([r['role'] for r in rows], ['train']*6+['validation']*2+['test']*2)
        self.assertEqual([r['source'][-3:] for r in rows if r['developmentReplay']], ['164', '219'])
        self.assertEqual([r['source'][-3:] for r in rows if r['winnerTraining']], ['152', '154', '232'])
        self.assertEqual([r['source'][-3:] for r in rows[6:]], ['234', '455', '190', '681'])
        self.assertFalse(any(r['originalVideoSha256'] for r in rows[6:]))
        self.assertTrue(all(r['controlExportSha256'] for r in rows[6:8]))
        self.assertFalse(rows[4]['dailyTraining'])
        self.assertEqual(rows[4]['skipVisualPrefixSeconds'], 60)

    def test_exclusions_before_open(self):
        for key in (*split.VALIDATION, *split.TEST, 'bogus'):
            with self.assertRaisesRegex(ValueError, 'Outside'):
                split.verify_training_video(None, key)
        for key in set(split.TRAIN)-set(split.SUPERVISED):
            with self.assertRaisesRegex(ValueError, 'Outside'):
                split.verify_training_video(None, key, winner=True)

    def test_bytes_and_unique_pins(self):
        pins, daily, evaluation = split._originals()
        key = daily[0]
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/(key+'.mp4')
            path.write_bytes(b'fixture')
            with self.assertRaisesRegex(ValueError, 'Unexpected original video'):
                split.verify_training_video(path, key)
            with patch.object(split, '_originals', return_value=(pins, daily, evaluation)):
                pins[key] = (hashlib.sha256(b'fixture').hexdigest(), *pins[key][1:])
                self.assertEqual(split.verify_training_video(path, key, winner=True)['source'], key)
                pins[daily[1]] = (pins[key][0], *pins[daily[1]][1:])
                with self.assertRaisesRegex(ValueError, 'Invalid video pins'):
                    split.manifest()

    def test_modified_detector(self):
        with patch.object(split, '_digest', return_value='0'*64):
            with self.assertRaisesRegex(ValueError, 'provenance'):
                split.manifest()
