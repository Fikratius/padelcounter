"""Synthetic net approaches under a stereo-to-mono transition."""

import math
import unittest
from dataclasses import replace

from .plai_mesh_cutoff import recover
from .plai_rig_exchange import Bearing
from .test_plai_rig_exchange import tape
from .test_plai_stereo_plane import flight


def rally(side, z=0.83):
    prior = [
        Bearing(t + i / 30, -side, 8 + i, 12 + 3 * i)
        for t in (0.1, 1.1)
        for i in range(7)
    ]
    rows = flight(side, (1.2, 0.2, z), (-10, 1, -1.4))
    rows[-1] = replace(rows[-1], depth=math.nan, lateral=math.nan, height=math.nan)
    return prior + rows


class MeshCutoffTests(unittest.TestCase):
    def test_mirror_directions_and_hypothetical_height(self):
        for side in (1, -1):
            rows = rally(side)
            [event] = recover(tape(rows))
            self.assertEqual(event["side"], "near" if side > 0 else "far")
            self.assertAlmostEqual(event["t"], 2.12)
            self.assertAlmostEqual(
                event["estimatedHeight"], 0.83 - 1.4 * 0.12 - 4.905 * 0.12**2
            )
            self.assertFalse(event["confirmed"] or event["scoreEligible"])
            self.assertFalse(list(recover(tape(rows, through=3.96))))
            self.assertEqual(event["availableAt"], 4.2)
            self.assertEqual(
                list(recover(tape(rows + [Bearing(4.1, side, 1, 24)]))), [event]
            )

    def test_mono_tail_cannot_jump_away_from_the_stereo_flight(self):
        for side in (-1, 1):
            rows = rally(side)
            for changed in [{"az": -72}, {"pitch": 50}]:
                bad = rows[:-1] + [replace(rows[-1], **changed)]
                self.assertFalse(list(recover(tape(bad))))
            # A second compatible ray must not conceal an earlier switch.
            broken = replace(rows[-1], t=1.99, az=75)
            self.assertFalse(list(recover(tape(rows + [broken]))))

    def test_veto_crossback_and_sustained_later_activity(self):
        rows = rally(1)
        brief = [Bearing(3.2 + i / 30, -1, 21, 4) for i in range(4)]
        self.assertTrue(list(recover(tape(rows + brief))))
        for reply in [
            [Bearing(2.5, -1, 1, 3)],
            [Bearing(3.6, -1, 3, 23)],
            brief + [Bearing(3.4, -1, 23, 3)],
        ]:
            self.assertFalse(list(recover(tape(rows + reply))))

    def test_first_fault_low_pass_legal_clearance_and_identity_jump(self):
        rows = rally(-1)
        for bad in [
            rows[-9:],
            rows[7:],
            [replace(p, pitch=1) for p in rows],
            rally(-1, 1.4),
            rally(-1, 0.2),
            rows[:-3] + [replace(rows[-3], depth=5)] + rows[-2:],
            rows[:-3] + [replace(rows[-3], depth=math.nan)] + rows[-2:],
        ]:
            self.assertFalse(list(recover(tape(bad))))
