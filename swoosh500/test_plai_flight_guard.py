"""Independent mirrored bearing fixtures. No match files or score labels."""

from dataclasses import replace
from math import atan2, degrees, hypot
import unittest

from .plai_flight_guard import FLIGHT_WAIT, refine
from .plai_rig_exchange import Bearing
from .plai_rig_flight import decide
from .test_plai_rig_exchange import tape


def phases(s=1, offset=0):
    def ray(t, side, depth, lateral, z):
        pitch = degrees(atan2(z - 0.76, hypot(depth, lateral)))
        az = degrees(atan2(lateral, depth))
        return Bearing(t + offset, side, az, pitch, depth, lateral, z)

    # One ballistic diagonal with an unobserved interval around the net.
    def serve(t):
        x = 6 - 15 * t
        return ray(
            1.0 + t,
            -s if x > 0 else s,
            abs(x),
            1 - 2.5 * t,
            0.7 + 3.1 * t - 4.905 * t * t,
        )

    hit = [serve(i / 30) for i in range(9)]
    low = [serve(i / 30) for i in range(15, 25)]
    # First returned bearing is still in flight when the low timeout expires.
    reply = [
        ray(3.7 + i / 30, -s, 3.5 + 0.15 * i, 1.3, 3.0 - 0.2 * i) for i in range(8)
    ]
    drive = [ray(5.0 + i / 30, s, 3.0 - 0.25 * i, 0.4, 2.2) for i in range(6)]
    return hit + low, reply, drive


class FlightGuardTests(unittest.TestCase):
    def replay(self, rows, through=9):
        t = tape(rows, through=through)
        return refine(t, decide(t))

    def test_hold_then_release_on_both_halves(self):
        for side, label in ((1, "near"), (-1, "far")):
            launch, reply, drive = phases(side)
            rows = launch + reply + drive
            raw = decide(tape(rows))
            self.assertEqual(raw[0]["evidence"], "low_stop")
            self.assertLess(raw[0]["availableAt"], reply[0].t + 0.2)
            self.assertEqual(self.replay(launch, through=3.7), [])
            calls = self.replay(rows)
            self.assertEqual(len(calls), 1)
            event = calls[0]
            self.assertEqual(event["evidence"], "high_drive_no_cross_seen")
            self.assertEqual(event["side"], label)
            self.assertEqual(event["heldLowAt"], launch[-1].t)
            self.assertEqual(event["returnAt"], reply[0].t)
            self.assertEqual(event["t"], drive[-1].t)
            self.assertEqual(
                event["availableAt"], tape(rows).release(drive[-1].t + FLIGHT_WAIT)
            )
            self.assertFalse(event["confirmed"] or event["scoreEligible"])

    def test_original_survives_a_quiet_interval_with_a_new_clock(self):
        launch, _, _ = phases()
        raw = decide(tape(launch))
        expected = dict(
            raw[0], availableAt=tape(launch).release(launch[-1].t + FLIGHT_WAIT)
        )
        self.assertEqual(self.replay(launch), [expected])

    def test_no_replacement_from_prep_missing_stereo_or_one_return(self):
        launch, reply, drive = phases()
        prep = [replace(p, depth=7.0, height=0.4) for p in reply]
        mono = [replace(p, depth=float("nan")) for p in drive]
        for rows in (reply, prep + drive, reply + mono):
            self.assertEqual(self.replay(launch + rows), [])

    def test_no_drive_on_a_return_or_unfinished_confirmation(self):
        launch, reply, drive = phases()
        rows = launch + reply + drive
        self.assertEqual(self.replay(rows, through=7.7), [])
        self.assertEqual(
            self.replay(rows + [replace(p, t=p.t + 2.0) for p in reply]), []
        )

    def test_only_first_stereo_reception_waits(self):
        launch, _, _ = phases()
        wrong_box = [replace(p, lateral=1.0) for p in launch]
        preceding = [replace(p, t=p.t - 1.0) for p in launch[:5]]
        for rows in (wrong_box, preceding + launch):
            baseline = decide(tape(rows))
            self.assertTrue(baseline)
            self.assertEqual(self.replay(rows), baseline)

    def test_future_does_not_change_a_published_decision(self):
        launch, reply, drive = phases(offset=0.5)
        rows = launch + reply + drive
        result = self.replay(rows)
        self.assertTrue(result)
        self.assertEqual(
            self.replay(rows + [replace(p, t=p.t + 4.6) for p in reply]), result
        )
        # Every prefix agrees with the full replay up to its ready clock.
        cached = decide(tape(rows))
        for i in range(30, 270):
            t = tape([p for p in rows if p.t <= i / 30], through=i / 30)
            emitted = [e for e in result if e["availableAt"] <= t.ready[-1]]
            self.assertEqual(refine(t, decide(t)), emitted)
            self.assertEqual(refine(t, cached), emitted)

    def test_arrival_clock_and_last_exposure_are_respected(self):
        launch, reply, drive = phases()
        rows = launch + reply + drive
        t = tape(rows)
        t.ready = [at + 0.32 for at in t.times]
        calls = refine(t, decide(t))
        deadline = t.release(drive[-1].t + FLIGHT_WAIT)
        self.assertEqual(calls[0]["availableAt"], deadline)
        final = deadline - 0.32
        # A late reappearance that includes the confirmation exposure
        # invalidates even a drive that looked terminal one tick earlier.
        extra = [replace(reply[0], t=final - i / 30) for i in range(3)]
        self.assertEqual(self.replay(rows + extra), [])


if __name__ == "__main__":
    unittest.main()
