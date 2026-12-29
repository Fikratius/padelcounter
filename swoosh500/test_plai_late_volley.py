"""Causal timeout and exchange controls for weak midcourt endings."""

import unittest
from dataclasses import replace

from .plai_late_volley import filter_volley
from .plai_rig_exchange import Bearing
from .test_plai_rig_exchange import tape


def trial(side):
    launch = [Bearing(1.3 + i / 30, -side, -10, 15) for i in range(6)]
    incoming = [
        Bearing(
            2 + (i - 8) / 30, side, -12, 17 - 2 * i, 3 + 0.14 * i, -1, 1.4 - 0.08 * i
        )
        for i in range(9)
    ]
    high = [
        Bearing(4 + i / 30, -side, 5, 28 + i, 3.2 - i * 0.7, 0.1, 2.5) for i in range(2)
    ]
    across = [Bearing(4.5 + i / 30, side, 30 + i * 2, 25) for i in range(7)]
    event = {
        "t": 2,
        "availableAt": 3.9,
        "evidence": "lost_flight",
        "early": True,
        "side": "near" if side > 0 else "far",
        "scoreEligible": False,
    }
    return event, launch + incoming, high, across


class LateVolleyTest(unittest.TestCase):
    def test_wait_is_chosen_before_the_high_reply(self):
        for side in (-1, 1):
            e, rows, high, across = trial(side)
            delay = dict(e, initialDeadline=3.9, availableAt=5.0)
            rejection = dict(delay, reason="rally_continues", check="delayed_overhead")
            self.assertEqual(filter_volley(tape(rows), [e], []), ([delay], []))
            full = rows + high + across
            for n in (4.8, 9):
                self.assertEqual(
                    filter_volley(tape(full, through=n), [e], []), ([], [rejection])
                )
            for next_rows in [rows, full]:
                kept, removed = filter_volley(tape(next_rows, through=4.75), [e], [])
                self.assertFalse(kept)
                self.assertEqual(removed[0]["check"], "incomplete_volley_window")
                self.assertLess(removed[0]["availableAt"], 5)
            self.assertNotIn("initialDeadline", e)

    def test_insufficient_overhead_or_unreleased_high_return(self):
        e, rows, high, across = trial(1)
        for after in (
            high,
            across,
            high + across[:3],
            high + [replace(p, pitch=6) for p in across],
            [replace(p, depth=2) for p in high] + across,
            high + [replace(p, t=p.t + 0.4) for p in across],
        ):
            kept, removed = filter_volley(tape(rows + after), [e], [])
            self.assertFalse(removed)
            self.assertEqual(kept[0]["availableAt"], 5)

    def test_no_wait_on_confirmed_serve_or_other_tracks(self):
        e, rows, high, across = trial(1)
        for key in (
            "manual",
            "scoreEligible",
            "confirmed",
            "impact",
            "serve",
            "weakServe",
        ):
            event = dict(e, **{key: True})
            self.assertEqual(
                filter_volley(tape(rows + high + across), [event], []), ([event], [])
            )
        for track in (
            rows[6:],
            rows + [Bearing(3.1, 1, 2, 4)],
            rows[:-1] + [replace(rows[-1], height=0.2)],
        ):
            self.assertEqual(
                filter_volley(tape(track + high + across), [e], []), ([e], [])
            )

    def test_delayed_call_never_retracts_an_earlier_publication(self):
        e, rows, high, across = trial(-1)
        for at in (4.8, 5.0, 5.1):
            later = dict(e, early=False, t=4.5, availableAt=at)
            kept, removed = filter_volley(tape(rows), [e, later], [])
            self.assertEqual(kept[-1], later)
            if at <= 5.0:
                self.assertEqual(kept, [later])
                self.assertEqual(removed[0]["reason"], "same_exchange")
                self.assertEqual(removed[0]["availableAt"], 5.0)
            else:
                self.assertEqual([e["availableAt"] for e in kept], [5.0, 5.1])
                self.assertFalse(removed)
            self.assertEqual(
                filter_volley(tape(rows + high + across), [e, later], [])[0], [later]
            )


class LateGroundTest(unittest.TestCase):
    @staticmethod
    def exchange(side):
        up = [Bearing(2 - i / 30, side, 16, 37 - 5 * i) for i in reversed(range(4))]
        reply = [
            Bearing(3.5, side, 18, 21, 3, 1, 2),
            Bearing(3.55, side, 20, 16, 3.5, 1.3, 1.8),
        ]
        ground = [Bearing(4.5 + i / 30, side, 25 - 3 * i, -30 - i) for i in range(4)]
        event = {
            "evidence": "quiet_after_exchange",
            "t": 2.0,
            "side": "near" if side > 0 else "far",
            "availableAt": 4.8,
        }
        return event, up, reply, ground

    def test_delay_changes_event_and_publication_only_with_low_trace(self):
        for side in (-1, 1):
            e, up, reply, ground = self.exchange(side)
            kept, removed = filter_volley(tape(up + reply + ground), [e], [])
            self.assertFalse(removed)
            self.assertEqual(
                kept,
                [
                    dict(
                        e,
                        t=4.5,
                        initialEnd=2,
                        initialDeadline=4.8,
                        availableAt=6.2,
                        evidence="low_trace_after_reply",
                    )
                ],
            )
            for alternative in (
                [],
                ground[:3],
                [replace(p, pitch=-10) for p in ground],
                ground + [Bearing(5, -side, 10, 8)],
            ):
                kept, removed = filter_volley(tape(up + reply + alternative), [e], [])
                self.assertFalse(kept)
                self.assertEqual(removed[0]["check"], "late_descending_reply")

    def test_eof_and_unreleased_evidence(self):
        e, up, reply, ground = self.exchange(1)
        rows = up + reply + ground
        self.assertFalse(filter_volley(tape(rows, 5.9), [e], [])[0])
        later = rows + [Bearing(6.1, -1, 10, 10)]
        self.assertEqual(
            filter_volley(tape(rows), [e], []), filter_volley(tape(later), [e], [])
        )
        for early in [
            dict(e, availableAt=3.7),
            dict(e, confirmed=True),
            dict(e, manual=True),
        ]:
            self.assertEqual(filter_volley(tape(rows), [early], []), ([early], []))
        self.assertEqual(
            filter_volley(tape(up + reply[:1] + ground), [e], []), ([e], [])
        )

    def test_delayed_proposal_cannot_backdate_an_award(self):
        e, up, reply, ground = self.exchange(-1)
        intervening = {"t": 4.8, "availableAt": 5.7, "evidence": "observed"}
        kept, removed = filter_volley(tape(up + reply + ground), [e, intervening], [])
        self.assertEqual(kept, [intervening])
        self.assertEqual(removed[0]["reason"], "same_exchange")
