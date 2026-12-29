"""Only use a completed reaction window with a supported deep descent."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .plai_convergence import recover
from .plai_rig_exchange import Bearing, winner
from .test_plai_rig_exchange import tape


class ConvergenceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.optical = Path(temp.name) / "test.jsonl"
        self.drive = [
            Bearing(0.8 + i / 30, 1, 15, 10 - i, 6 + i * 0.2, 2, 2 - i * 0.16)
            for i in range(7)
        ]

    def players(self, side, *, observed=True, delay=0, both=False):
        rows = [{}]
        for i in range(14):
            t = 1 + i / 5
            pair = [
                {"xy": [x, 10 + 4 * s], "side": s, "observed": observed}
                for s in ([side, -side] if both else [side])
                for x in [2, 5 - i * 0.15]
            ]
            packet = {
                "t": t,
                "readyAt": t + 0.2 + delay,
                "players": pair[:: (-1 if i % 2 else 1)],
            }
            rows.append({"t": t, "readyAt": t + 0.2, "players": packet})
        self.optical.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def test_symmetric_order_independent_and_causal(self):
        for s in (1, -1):
            self.players(-s)
            drive = [replace(p, side=s) for p in self.drive]
            [q] = recover(tape(drive), self.optical)
            self.assertEqual(q["side"], winner(s))
            self.assertAlmostEqual(q["availableAt"], 4.4)
            self.assertFalse(q["confirmed"] or q["scoreEligible"])
            self.assertEqual(
                [q],
                list(recover(tape(drive + [Bearing(4.3, 1, 15, 20)]), self.optical)),
            )
            self.assertFalse(list(recover(tape(drive, through=4.1), self.optical)))

    def test_no_call_from_player_motion_alone_or_late_packets(self):
        for opts in [{"both": True}, {"observed": False}, {"delay": 2.5}]:
            self.players(-1, **opts)
            self.assertFalse(list(recover(tape(self.drive), self.optical)))
        self.players(-1)
        for rows in [
            self.drive[-3:],
            self.drive + [Bearing(3, 1, 15, 30)],
            [replace(p, depth=6) for p in self.drive],
        ]:
            self.assertFalse(list(recover(tape(rows), self.optical)))

    def test_partner_approach_overlaps_the_last_supported_crossing(self):
        for side in (-1, 1):
            arc = [Bearing(1 + i / 30, -side, 20, 25 - i) for i in range(9)]
            entry = [Bearing(3.6 + i / 30, side, 10, 4 - i) for i in range(10)]
            rows = []
            for i in range(29):
                at = 1 + i / 5
                positions = [
                    {"xy": [x, 10 - 5 * side], "side": -side, "observed": True}
                    for x in [1, 1 + max(1.3, 5.5 - i * 0.17)]
                ]
                packet = {"players": positions, "t": at, "readyAt": at + 0.2}
                rows.append({"t": at, "readyAt": at + 0.2, "players": packet})
            self.optical.write_text("".join(json.dumps(v) + "\n" for v in [{}] + rows))
            [q] = recover(tape(arc + entry), self.optical)
            self.assertEqual(q["evidence"], "regroup_after_attack")
            self.assertEqual(q["side"], winner(side))
            self.assertFalse(q["confirmed"] or q["scoreEligible"])
            for track in (
                entry,
                arc + entry[:4],
                arc + entry + [Bearing(6, -side, 20, 22)],
            ):
                self.assertFalse(list(recover(tape(track), self.optical)))
            self.assertFalse(
                list(recover(tape(arc + entry, through=7.0), self.optical))
            )
