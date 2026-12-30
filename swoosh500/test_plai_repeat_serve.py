"""Synthetic quartet trajectories, without labels or a match clock."""

import unittest
from dataclasses import replace

from .plai_repeat_serve import filter_replays
from .plai_rig_exchange import Bearing


class Tape:
    def __init__(self, rows):
        self.rows = rows
        self.times = [p.t for p in rows] + [10]
        self.ready = [t + 0.2 for t in self.times]

    def through(self, start, end):
        return [p for p in self.rows if start <= p.t <= end]


def candidate(t, evidence, ready=10.2):
    return {"t": t, "start": 0, "evidence": evidence, "availableAt": ready}


def broken_cross(side=1, rate=30):
    def approach(at, start):
        return [
            Bearing(at + i / rate, side, -5, 15 + i, start - 0.2 * i, -0.2, 1.4)
            for i in range(5)
        ]

    first = approach(1, 2.4)
    second = approach(1.7, 2.2)
    tip = [
        Bearing(
            2.2 + i / rate, -side, -10, -15 - i, 0.6 + 0.02 * i, -0.1, 0.6 - 0.02 * i
        )
        for i in range(3)
    ]
    return first + second + tip, candidate(tip[-1].t, "low_after_return")


def service_setup(side=1, lane=1, rate=30):
    drop = [
        Bearing(1 + i / rate, side, lane * 12, -i, 7, lane * 1.5, 0.5 - 0.1 * i)
        for i in range(4)
    ]
    launch = [
        Bearing(
            1.7 + i / rate,
            side,
            lane * (8 - 4 * i),
            3 + i,
            6.5 - 0.5 * i,
            lane * (1 - 0.25 * i),
            1.1,
        )
        for i in range(10)
    ]
    receive = [
        Bearing(2.15 + i / rate, -side, lane * (-60 + i), 3 - i) for i in range(10)
    ]
    rise = [
        Bearing(
            5 + i / rate, side, lane * 12, -4 + 0.5 * i, 7, lane * 1.5, 0.2 + 0.1 * i
        )
        for i in range(5)
    ]
    return drop + launch + receive + rise, candidate(receive[-1].t, "lost_flight")


class RepeatServiceTests(unittest.TestCase):
    def assert_kept(self, rows, event):
        self.assertEqual(filter_replays(Tape(rows), [event], []), ([event], []))

    def assert_removed(self, rows, event, reason):
        self.assertEqual(
            filter_replays(Tape(rows), [event], []),
            ([], [dict(event, reason="one_side_handling", check=reason)]),
        )

    def test_transfer_stops_short_or_has_supported_reply(self):
        for side in (-1, 1):
            for rate in (30, 50):
                rows, e = broken_cross(side, rate)
                self.assert_removed(rows, e, "unresolved_net_cross")
                self.assert_kept(rows[5:], e)
                self.assert_kept(rows + [Bearing(3, -side, 15, 10, 3, 1, 1.3)], e)
                self.assert_kept(rows[:-1] + [replace(rows[-1], depth=2)], e)
                self.assert_kept(rows[:-1] + [replace(rows[-1], height=0.95)], e)
                # Same two bursts, compatible with a single approach.
                continuous = [replace(p, depth=p.depth - 0.75) for p in rows[5:10]]
                self.assert_kept(rows[:5] + continuous + rows[10:], e)

    def test_same_flank_after_a_diagonal_service(self):
        for side in (-1, 1):
            for lane in (-1, 1):
                for rate in (30, 50):
                    rows, e = service_setup(side, lane, rate)
                    self.assert_removed(rows, e, "same_box_reset")
                    opposite = [replace(q, lateral=-q.lateral) for q in rows[-5:]]
                    self.assert_kept(rows[:-5] + opposite, e)
                    self.assert_kept(rows[4:], e)
                    self.assert_kept(rows[:-5], e)
                    self.assert_kept(
                        rows[:-5] + [replace(q, depth=4) for q in rows[-5:]], e
                    )
                    reply = Bearing(3, -side, 2, 14, 2.5, 0, 1.5)
                    self.assert_kept(rows[:-5] + [reply] + rows[-5:], e)
                    # A diagonal delivery with observed receiver depth is protected.
                    rows[-6] = replace(rows[-6], depth=4, height=0.2, lateral=-lane)
                    self.assert_kept(rows, e)

    def test_no_lookahead_and_no_implicit_flush(self):
        rows, e = service_setup()
        deadline = rows[-2].t + 0.2
        self.assert_kept(rows, dict(e, availableAt=deadline - 0.03))
        at = dict(e, availableAt=deadline)
        self.assert_removed(rows, at, "same_box_reset")
        self.assert_removed(
            rows + [Bearing(6, -1, 18, 16, 3, 1, 2)], at, "same_box_reset"
        )
        rows, e = broken_cross()
        self.assert_kept(rows, dict(e, availableAt=e["t"] + 1.6))

    def test_preserve_contact_flags_and_other_decisions(self):
        for rows, e in (service_setup(), broken_cross()):
            for flags in (
                {"confirmed": True},
                {"scoreEligible": True},
                {"start": None},
                {"evidence": "uncleared_net"},
            ):
                self.assert_kept(rows, {**e, **flags})
        prior = {"availableAt": 0.5, "reason": "short_transfer"}
        rows, e = service_setup()
        later = candidate(8, "lost_flight")
        kept, removed = filter_replays(Tape(rows), [e, later], [prior])
        self.assertEqual(kept, [later])
        self.assertEqual(removed[0], prior)
        self.assertEqual(removed[1]["availableAt"], e["availableAt"])
        self.assertNotIn("reason", e)

    def test_projected_net_after_backcourt_handling(self):
        for side in (-1, 1):
            for fps in (30, 50):
                setup = [
                    Bearing(i / fps, side, 0, -3, 8.5 - i / fps, 1, 0.4)
                    for i in range(int(1.2 * fps))
                ]
                launch = [
                    Bearing(1.4 + i / fps, side, 0, 5, 6 - 12 * i / fps, 1, 1.1)
                    for i in range(int(0.3 * fps))
                ]
                rows = setup + launch
                e = dict(
                    candidate(1.75, "uncleared_net"), method="below_tape_projection"
                )
                self.assert_removed(rows, e, "backcourt_setup")
                self.assert_kept(setup[fps:] + launch, e)
                self.assert_kept([replace(p, height=1.5) for p in setup] + launch, e)
                self.assert_kept([replace(p, depth=4) for p in setup] + launch, e)
                self.assert_kept(setup[:4] + setup[-4:] + launch, e)
                self.assert_kept(rows + [Bearing(2, -side, 0, 1, 3, 0, 1)], e)
                self.assert_kept(rows, dict(e, availableAt=2))
                self.assert_kept(rows, dict(e, confirmed=True))
                self.assert_kept(rows, dict(e, impact="net"))
                self.assert_kept(rows, dict(e, method="stereo"))
