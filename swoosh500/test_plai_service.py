"""Service geometry is a withholding heuristic, never an official decision."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .plai_from_video import digest
from .plai_service import service_risk, fence_turn, run


def part(x=540, far=False):
    y = np.linspace(270, 90, 31)
    return np.column_stack((np.arange(31)/30, np.full(31, x), y[::-1] if far else y))


class Service(unittest.TestCase):
    def test_landing(self):
        b = dict(t=.9, x=510, y=98, bounceSide='far')
        self.assertEqual(service_risk(part(), 1., [b]), 'possible_service_fault')
        self.assertIsNone(service_risk(part(), 1., [dict(b, x=400)]))
        self.assertIsNone(service_risk(part(x=400), 1., [b]))
        self.assertEqual(service_risk(part(), 1., [dict(b, x=400, y=80)]),
                         'possible_service_fault')

    def test_far_server(self):
        b = dict(t=.9, x=404, y=367, bounceSide='near')
        self.assertEqual(service_risk(part(far=True), 1., [b]), 'possible_service_fault')
        self.assertIsNone(service_risk(part(far=True), 1., [dict(b, y=312)]))
        self.assertEqual(service_risk(part(), 1., [dict(b, t=2.)]), 'short_unreturned')

    def test_longer_exchange(self):
        full = np.vstack((part(), part(far=True)+[1.1, 0, 0]))
        self.assertIsNone(service_risk(full, 2.2, []))
        self.assertEqual(service_risk(full[:9], 1., []), 'sparse_activity')
        self.assertEqual(service_risk(part()+[0, 0, 180], 1., []), 'single_half')

    def test_projected_crossing_is_ambiguous(self):
        a = part()
        a[:, 2] = 110
        self.assertFalse(fence_turn(a, .3))
        a[10:, 1] += np.arange(21)*4
        self.assertTrue(fence_turn(a, .3))
        a[10:, 1] += 150
        self.assertFalse(fence_turn(a, .3))

    def test_reject_changes_after_seal(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            meta = dict(role='end_view_only', physicalCapture=False, audioUsed=False,
                        scoreEligible=False, outputs={})
            for name in ('events.jsonl', 'track.jsonl', 'bounces.jsonl'):
                (root/name).write_text('')
                meta['outputs'][name] = digest(root/name)
            (root/'summary.json').write_text(json.dumps(meta))
            result = run(root, root/'ok')
            self.assertIsNone(result['last'])
            self.assertFalse(result['scoreEligible'])
            (root/'track.jsonl').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                run(root, root/'changed')
