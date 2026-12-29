"""No match-specific times, identifiers, or score annotations."""

from dataclasses import replace
from unittest import TestCase

from .plai_exchange_tail import recover
from .plai_rig_exchange import Bearing
from .test_plai_rig_exchange import tape


def drive():
    return [Bearing(i / 30, -1, 5 + i, 5 + 2.5 * i, 5 - 0.4 * i) for i in range(11)] + [
        Bearing(0.5 + i / 30, 1, 23 - i, 15 - 1.8 * i, 2 + 0.5 * i) for i in range(11)
    ]


def sweep():
    return [Bearing(i / 30, -1, -10 + i, 15) for i in range(21)] + [
        Bearing(1 + i / 30, 1, 12 + i * 5, 23 - 1.5 * i) for i in range(14)
    ]


def high():
    return (
        [Bearing(i / 30, -1, 12 + i, 15 + 2 * i) for i in range(12)]
        + [Bearing(1 + i / 30, 1, 38 - i, 38 - 3 * i) for i in range(6)]
        + [Bearing(1.6 + i / 30, -1, 25 - i, 6 - i) for i in range(3)]
    )


class ExchangeTailTests(TestCase):
    def test_mirrored_endings_not_backdated_or_flushed_at_eof(self):
        for source, kind, wait in [
            (drive, "unanswered_deep_drive", 1.75),
            (sweep, "stranded_wide_sweep", 2.3),
            (high, "interrupted_high_return", 2),
        ]:
            for side in (1, -1):
                rows = [replace(p, side=side * p.side, az=-p.az) for p in source()]
                [event] = recover(tape(rows))
                self.assertEqual(event["side"], "near" if side > 0 else "far")
                self.assertEqual(event["evidence"], kind)
                self.assertFalse(event["confirmed"] or event["scoreEligible"])
                self.assertGreaterEqual(event["availableAt"], event["t"] + wait)
                self.assertFalse(
                    list(recover(tape(rows, through=event["t"] + wait - 0.1)))
                )
                self.assertEqual(
                    [event], list(recover(tape(rows + [Bearing(5, side, 0, 27)])))
                )
                self.assertFalse(
                    list(recover(tape(rows + [Bearing(2.4, -side, 0, 27)])))
                )

    def test_a_drop_requires_both_depth_tracks_and_no_reversal(self):
        rows = drive()
        for side in (-1, 1):
            mono = [
                replace(p, depth=float("nan")) if p.side == side else p for p in rows
            ]
            self.assertFalse(list(recover(tape(mono))))
        rows[-2] = replace(rows[-2], depth=2)
        self.assertFalse(list(recover(tape(rows))))

    def test_an_isolated_edge_or_high_ray_is_not_an_exchange(self):
        rows = sweep()
        self.assertFalse(list(recover(tape(rows[-14:]))))
        self.assertFalse(list(recover(tape(rows[:-7] + rows[-1:]))))
        self.assertFalse(list(recover(tape(high()[:-3]))))
        self.assertFalse(list(recover(tape(high() + [Bearing(1.71, -1, 22, 16)]))))
