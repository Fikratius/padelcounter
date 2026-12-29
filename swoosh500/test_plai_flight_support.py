import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import plai_flight_support as support
from .plai_rig_exchange import Bearing, Tape


def film(rows, end=9):
    tape = Tape.__new__(Tape)
    tape.rows = rows
    tape.stamps = [r.t for r in rows]
    tape.times = [i / 30 for i in range(30 * end)]
    tape.ready = [x + 0.2 for x in tape.times]
    return tape


class LateTrackingTests(unittest.TestCase):
    def test_require_both_pairs_and_packet_release(self):
        def packet(t, ready, people):
            return {
                "readyAt": t + 0.2,
                "players": {
                    "readyAt": ready,
                    "players": [{"observed": s is not None, "side": s} for s in people],
                },
            }

        rows = [
            packet(1, 1.3, [-1, -1, 1, 1]),
            packet(1.2, 1.4, [-1, -1, 1, None]),
            packet(1.4, 1.6, [-1, -1, -1, 1]),
            packet(2, 2, [-1, -1, 1, 1]),
        ]
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "optical"
            p.write_text("".join(json.dumps(q) + "\n" for q in rows))
            self.assertEqual(list(support.formations(p)), [1.3, 2.2])

    def test_no_future_or_stale_formation(self):
        times = [1, 1.2, 1.4, 1.6]
        self.assertFalse(support.settled(times, 1.59))
        self.assertTrue(support.settled(times, 1.6))
        self.assertFalse(support.settled(times, 2.1))
        self.assertFalse(support.settled([1.5, 1.52, 1.54, 1.56], 1.6))

    def test_closed_deadline_and_visible_crossing(self):
        for side in (-1, 1):
            q = {
                "t": 1.0,
                "availableAt": 2.2,
                "evidence": "steep_stop",
                "side": "far" if side < 0 else "near",
            }
            rise = [
                Bearing(1.5 + i / 30, side, 12, p) for i, p in enumerate([8, 14, 20])
            ]
            reply = Bearing(2, -side, 12, 8)
            self.assertFalse(support.rising_reply(film(rise), q))
            tape = film(rise + [reply])
            self.assertFalse(support.rising_reply(tape, dict(q, availableAt=2.19)))
            self.assertTrue(support.rising_reply(tape, q))
            self.assertFalse(
                support.rising_reply(tape, dict(q, evidence="wide_rebound"))
            )

    def test_real_exchange_and_measured_range_required(self):
        q = {
            "t": 5,
            "start": 1,
            "availableAt": 7,
            "halves": 4,
            "depthTicks": 6,
            "evidence": "low_after_return",
            "side": "near",
        }
        times = [4.2, 4.4, 4.6, 4.8]
        with patch.object(support, "candidates", return_value=[q]) as find:
            self.assertFalse(list(support.supplemental(None, None, [], 0)))
            find.assert_not_called()
            self.assertEqual(
                list(support.supplemental(None, None, times, 0)),
                [dict(q, latePlayers=True)],
            )
            self.assertFalse(list(support.supplemental(None, None, times, 1.1)))
            for change in (
                {"serve": True},
                {"weakServe": True},
                {"depthTicks": 0},
                {"halves": 2},
                {"start": 3},
                {"evidence": "lost_flight"},
            ):
                find.return_value = [dict(q, **change)]
                self.assertFalse(list(support.supplemental(None, None, times, 0)))

    def test_low_reappearance_requires_complete_owner_consistent_tail(self):
        q = {"t": 5, "start": 1, "availableAt": 7, "side": "far"}
        before = [Bearing(4.5, -1, 45, -10)]
        same = [Bearing(4.9 + i / 30, -1, 40, -7 - 2 * i) for i in range(5)]
        with patch.object(support, "hypothesis", return_value=(-1, "steep_stop", 1.75)):
            self.assertEqual(support.low_tail(film(before + same), q)["t"], 4.5)
            self.assertIsNone(
                support.low_tail(film(before + same), dict(q, availableAt=6))
            )
            self.assertIsNone(support.low_tail(film(before + same, end=6), q))
            for last in [Bearing(5.2, 1, 40, -10), Bearing(5.2, -1, 40, 9)]:
                self.assertIsNone(support.low_tail(film(before + same + [last]), q))


class LobReleaseTests(unittest.TestCase):
    def setUp(self):
        self.event = {
            "t": 2,
            "availableAt": 4.5,
            "evidence": "interrupted_return",
            "height": 0.65,
            "toward": 4,
            "motionPeak": 1.5,
        }
        self.reply = [Bearing(4.6 + i / 30, 1, 16, 30 - 4 * i) for i in range(6)]

    def test_wait_even_when_the_extra_second_is_empty(self):
        from .plai_reply import review_lobs

        kept, rejected = review_lobs(film([]), [self.event], [])
        self.assertEqual(kept[0]["availableAt"], 5.5)
        self.assertEqual(rejected, [])
        self.assertEqual(review_lobs(film([], end=5), [self.event], []), ([], []))

    def test_visible_reply_vetoes_without_using_future_frames(self):
        from .plai_reply import review_lobs

        kept, rejected = review_lobs(film(self.reply), [self.event], [])
        self.assertEqual(kept, [])
        self.assertEqual(rejected[0]["reason"], "rally_continues")
        self.assertEqual(rejected[0]["availableAt"], 5.5)
        late = [Bearing(5.5 + i / 30, 1, 16, 30 - 4 * i) for i in range(6)]
        self.assertEqual(len(review_lobs(film(late), [self.event], [])[0]), 1)

    def test_preserve_contact_or_later_stop(self):
        from .plai_reply import review_lobs

        for change in (
            {"impact": True},
            {"height": 0.3},
            {"motionPeak": 2.4},
            {"toward": 0},
        ):
            event = dict(self.event, **change)
            self.assertEqual(review_lobs(film(self.reply), [event], []), ([event], []))
