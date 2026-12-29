"""Synthetic decisions and real exposure deadlines, without scores as input."""

import unittest
from dataclasses import replace

from .plai_reply import guard, late_reply, resolve, retry, wide
from .test_plai_phases import flight
from .test_plai_rig_exchange import tape


class ReplyTests(unittest.TestCase):
    def setUp(self):
        self.crossing = flight(0.2, 12, 1)
        self.skid = [replace(p, az=80) for p in flight(0.9, 9, -1, -13, -1)]
        self.e = {
            "t": 4,
            "start": 0.1,
            "availableAt": 5.9,
            "evidence": "lost_flight",
            "side": "near",
        }

    def test_lateral_loss_needs_transfer_and_enough_time(self):
        self.assertEqual(list(wide(tape(self.skid))), [])
        rows = self.crossing + self.skid
        self.assertEqual(list(wide(tape(rows, through=3))), [])
        [event] = list(wide(tape(rows)))
        self.assertEqual(event["side"], "far")
        self.assertFalse(event["scoreEligible"])
        self.assertGreaterEqual(event["availableAt"], event["t"] + 2.1)
        [other] = list(wide(tape([replace(p, side=-p.side, az=-p.az) for p in rows])))
        self.assertEqual(other["side"], "near")

    def test_lob_and_falling_tail_are_tentative(self):
        lob = [replace(p, az=-50) for p in flight(0.9, 12, -1, 15, 40)]
        tail = [
            replace(p, az=20 + 5 * i) for i, p in enumerate(flight(0.9, 12, -1, 27, 6))
        ]
        for group, kind in ((lob, "high_wide_exit"), (tail, "falling_wide_exit")):
            rows = self.crossing + group
            [event] = list(wide(tape(rows)))
            self.assertEqual(event["evidence"], kind)
            self.assertFalse(event["confirmed"])
            self.assertEqual(list(wide(tape(rows + flight(2, 7, 1)))), [])
            self.assertEqual([event], list(wide(tape(rows + flight(6, 7, 1)))))

    def test_wait_before_credit_and_no_eof_award(self):
        hint = flight(5.5, 2, 1, 8, 14)
        self.assertEqual(guard(tape(hint, through=6), self.e), (None, None))
        q, reason = guard(tape(hint), self.e)
        self.assertIsNone(reason)
        self.assertGreaterEqual(q["availableAt"], 6.6)
        self.assertEqual(
            guard(tape(hint + flight(7, 8, -1, 18, 28)), self.e), (q, None)
        )
        reply = hint + flight(6, 8, -1, 18, 28)
        kept, removed = resolve(tape(reply), [self.e], [], [])
        self.assertEqual(kept, [])
        self.assertEqual(removed[0]["reason"], "rally_continues")
        self.assertEqual(removed[0]["availableAt"], q["availableAt"])

    def test_extra_wait_is_causal_and_requires_motion(self):
        sparse = tape([], through=8)
        delayed, reason = late_reply(sparse, self.e)
        self.assertIsNone(reason)
        self.assertAlmostEqual(delayed["availableAt"], 6.9)
        self.assertEqual(delayed["initialDeadline"], self.e["availableAt"])
        self.assertEqual(late_reply(tape([], through=6.5), self.e), (None, None))
        for rows in (
            flight(6, 7, 1, 1, 5),
            flight(6, 7, 1, 26, 27),
            flight(7, 7, 1, 10, 39),
        ):
            self.assertEqual(late_reply(tape(rows), self.e), (delayed, None))
        for side in (-1, 1):
            resumed = flight(6, 7, side, 10, 39)
            self.assertEqual(
                late_reply(tape(resumed), self.e), (delayed, "rally_continues")
            )
            # A later shot is still eligible if the earlier one is vetoed.
            other = dict(self.e, t=6.6, availableAt=8, evidence="uncleared_net")
            kept, no = resolve(
                tape(resumed), [self.e], [other], [], wait_for_reply=True
            )
            self.assertEqual(kept, [other])
            self.assertEqual(no[0]["reason"], "rally_continues")

    def test_no_extra_wait_on_dense_evidence_or_explicit_contacts(self):
        self.assertEqual(late_reply(tape(flight(4.5, 10, 1)), self.e), (self.e, None))
        hit = dict(self.e, evidence="glass_before_floor")
        self.assertEqual(late_reply(tape([]), hit), (hit, None))

    def test_only_weak_early_exchange_waits_for_a_late_lob(self):
        from .rig_input import acquisition

        e = dict(self.e, evidence="low_after_return", early=True, halves=4)
        kept, held = resolve(tape([]), [e], [], [])
        self.assertFalse(held)
        self.assertEqual(kept[0]["initialDeadline"], e["availableAt"])
        self.assertAlmostEqual(kept[0]["availableAt"], 6.9)
        self.assertEqual(resolve(tape([], through=6.5), [e], [], []), ([], []))
        reply = tape(flight(6.1, 8, 1, 32, 4))
        kept, held = resolve(reply, [e], [], [])
        self.assertFalse(kept)
        self.assertEqual(held[0]["reason"], "rally_continues")
        for flag in (
            {"halves": 3},
            {"early": False},
            {"serve": True},
            {"confirmed": True},
            {"scoreEligible": True},
        ):
            event = dict(e, **flag)
            self.assertEqual(resolve(reply, [event], [], []), ([event], []))
        with acquisition("bench"):
            self.assertEqual(resolve(reply, [e], [], []), ([e], []))

    def test_feed_and_duplicate(self):
        record = tape(self.crossing + self.skid)
        [event] = list(wide(record))
        feed = dict(self.e, start=2.9)
        self.assertEqual(guard(record, feed)[1], "short_transfer")
        flat = dict(self.e, start=1.5, evidence="lateral_low")
        self.assertEqual(guard(tape([]), flat, 1)[1], "low_feed")
        self.assertIsNone(guard(tape([]), flat)[1])
        kept, discarded = resolve(record, [self.e], [event], [])
        self.assertEqual(kept, [event])
        self.assertEqual(discarded[0]["reason"], "same_exchange")

    def test_a_short_opposite_reply_keeps_the_later_real_candidate(self):
        inferred = dict(self.e, evidence="quiet_after_exchange", availableAt=6.8)
        actual = dict(
            self.e, t=5.5, availableAt=8, side="far", evidence="partial_return"
        )
        skipped = dict(actual, reason="same_exchange")
        early = flight(4, 2, 1, 10, 4) + flight(5.3, 4, -1, 12, 9)
        events, rejected = retry(tape(early), [inferred], [skipped])
        self.assertEqual(events, [actual])
        self.assertEqual(rejected, [dict(inferred, reason="rally_continues")])
        for unrelated in (flight(7, 5, -1, 12, 9), flight(5.3, 4, 1, 12, 9)):
            self.assertEqual(
                retry(tape(unrelated), [inferred], [skipped]), ([inferred], [skipped])
            )
