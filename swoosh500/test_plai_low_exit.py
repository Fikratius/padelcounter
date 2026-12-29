"""Synthetic low edge exits, reversals and response checks."""

import unittest
from dataclasses import replace

from .plai_low_exit import WAIT, recover
from .plai_rig_exchange import Bearing
from .test_plai_rig_exchange import tape


class LowExitTests(unittest.TestCase):
    def setUp(self):
        self.exchange = [Bearing(i / 30, 1, 22 + i, 12 + i) for i in range(14)]
        self.edge = [Bearing(1 + i / 30, -1, 49 + i * 3, 9 - i) for i in range(11)]

    def test_mirrored_motion_and_full_reply_window(self):
        for side in (1, -1):
            for sign in (1, -1):
                rows = [
                    replace(q, side=side * q.side, az=sign * q.az)
                    for q in self.exchange + self.edge
                ]
                end = rows[-1].t
                [call] = recover(tape(rows))
                self.assertEqual(call["side"], "far" if side > 0 else "near")
                self.assertFalse(call["scoreEligible"] or call["confirmed"])
                self.assertGreaterEqual(call["availableAt"], end + WAIT)
                self.assertFalse(list(recover(tape(rows, through=end + WAIT - 0.1))))
                self.assertEqual(
                    list(
                        recover(tape(rows + [Bearing(end + WAIT + 0.1, side, 10, 30)]))
                    ),
                    [call],
                )

    def test_short_roll_but_no_reply(self):
        rows = self.exchange + self.edge
        roll = [Bearing(1.9 + i / 30, -1, 78 - i, -3) for i in range(4)]
        self.assertEqual(list(recover(tape(rows + roll))), list(recover(tape(rows))))
        for response in (
            [Bearing(2, -1, 75, 20)],
            [replace(q, side=1) for q in roll],
            [replace(q, az=-q.az) for q in roll],
            [Bearing(2 + i / 30, -1, 78 - i, -3) for i in range(9)],
        ):
            self.assertFalse(list(recover(tape(rows + response))))

    def test_edge_drop_needs_motion_and_rally_context(self):
        drop = [replace(p, az=70, pitch=4 - 2 * i) for i, p in enumerate(self.edge)]
        [call] = recover(tape(self.exchange + drop))
        self.assertEqual(call["side"], "far")
        for rows in (
            self.edge,
            self.exchange + self.edge[-4:],
            self.exchange + [replace(p, az=78, pitch=0) for p in self.edge],
            self.exchange + [replace(p, az=80 - p.az * 0.25) for p in self.edge],
            self.exchange
            + self.edge[:-3]
            + [replace(p, az=-p.az) for p in self.edge[-3:]],
            [replace(p, pitch=3) for p in self.exchange] + self.edge,
        ):
            self.assertFalse(list(recover(tape(rows))))

    def test_one_sided_outbound_flight_requires_a_low_sweep(self):
        approach = [replace(p, side=-1, depth=6) for p in self.exchange]
        lift = [replace(p, pitch=p.pitch + 3) for p in self.edge]
        self.assertFalse(list(recover(tape(approach + lift))))
        self.assertFalse(
            list(recover(tape(approach + lift[:-1] + [replace(lift[-1], pitch=-1)])))
        )
        skid = [replace(p, pitch=p.pitch - 6) for p in self.edge]
        [q] = recover(tape(approach + skid))
        self.assertEqual(q["side"], "far")
