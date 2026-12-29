"""Synthetic, mirrored airborne shots with observed player positions."""

import json
import math
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .plai_rear_flight import recover
from .plai_rig_exchange import Bearing
from .test_plai_rig_exchange import tape
from .test_plai_wing import arc


def _lob(side, speed=12):
    # The default last shot travels from -4 m at 12 m/s. At 10 m depth it is
    # still 2.17 m high. Samples around the net and the wall are absent.
    def point(i):
        dt = i / 30
        y = -4 + speed * dt
        h = 3.6 + 4.5 * dt - 4.905 * dt**2
        pitch = math.degrees(math.atan2(h - 0.76, abs(y)))
        return Bearing(2 + dt, -side if y < 0 else side, 0, pitch, abs(y), 0, h)

    incoming = arc(0.2, -side, (-23, -10), (11, 25), (4, 1), 6)
    reply = arc(0.7, side, (-15, -10), (30, 11), (1, 6))
    launch = [point(i) for i in range(-8, 1)]
    descent = [point(i) for i in range(24, 34)]
    return incoming + reply + launch + descent


class RearFlightTest(unittest.TestCase):
    def _players(self, side, *, drift=0, offset=0, late=False):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "optical.jsonl"
        with path.open("w") as f:
            print("{}", file=f)
            for i in range(8):
                t = 2.6 + 0.2 * i
                xy = [[5 + offset + drift * i, 10 + side * 8.6], [2, 10 + side * 4]]
                pair = [{"side": side, "observed": True, "xy": q} for q in xy]
                pose = {"players": pair, "t": t, "readyAt": t + (4 if late else 0.2)}
                print(json.dumps({"t": t, "readyAt": t + 0.2, "players": pose}), file=f)
        return path

    def test_symmetric_provisional_decision_after_complete_wait(self):
        for side in (1, -1):
            rows = _lob(side)
            optical = self._players(side)
            (e,) = recover(tape(rows), optical)
            self.assertEqual(e["side"], "far" if side > 0 else "near")
            self.assertAlmostEqual(e["t"], 3.1)
            self.assertGreaterEqual(e["availableAt"], 5.5)
            self.assertLessEqual(e["availableAt"], 5.5 + 1 / 30)
            self.assertFalse(e["scoreEligible"] or e["confirmed"])
            self.assertFalse(list(recover(tape(rows, through=5.25), optical)))
            later = rows + [Bearing(5.45, -side, 55, 15)]
            self.assertEqual(list(recover(tape(later), optical)), [e])

    def test_later_exchange_cannot_backdate_pose_packets(self):
        path = self._players(1)
        rows = [json.loads(line) for line in path.read_text().splitlines()[1:]]
        for row in rows:
            row["readyAt"] += 4
        path.write_text("{}\n" + "\n".join(map(json.dumps, rows)))
        lob = _lob(1)
        self.assertFalse(list(recover(tape(lob), path)))
        two = lob + [replace(p, t=p.t + 7) for p in lob]
        self.assertFalse(list(recover(tape(two), path)))

    def test_serve_reply_floor_and_receiver_motion(self):
        rows = _lob(1)
        optical = self._players(1)
        for bad in (
            rows[6:],
            _lob(1, speed=9),
            rows[:-3] + [replace(p, pitch=-4) for p in rows[-3:]],
            rows + [Bearing(3.65, 1, 8, -5)],
            rows + [Bearing(5, -1, 20, 12)],
            rows[:-5] + [replace(p, depth=math.nan) for p in rows[-5:]],
        ):
            self.assertFalse(list(recover(tape(bad), optical)))
        for invalid in ({"drift": 0.3}, {"offset": 1.2}, {"late": True}):
            self.assertFalse(list(recover(tape(rows), self._players(1, **invalid))))

    def test_reject_low_free_flight_or_bounce_between_high_segments(self):
        rows = _lob(-1)
        optical = self._players(-1)
        for heights in ((0.5, 0.72, 0.85, 0.9), (0.8, 0.3, 0.2, 0.6)):
            marks = [
                Bearing(2.1 + 0.1 * i, -1, 0, 0, 5, 0, h) for i, h in enumerate(heights)
            ]
            self.assertFalse(list(recover(tape(rows + marks), optical)))

    def test_separate_slow_marker_cannot_be_the_high_shot(self):
        rows = _lob(1)
        optical = self._players(1)
        marks = [
            Bearing(2.05 + 0.09 * i, 1, 0, 0, 5, 0, h)
            for i, h in enumerate((0.52, 0.53, 0.56, 0.60, 0.89))
        ]
        self.assertEqual(
            list(recover(tape(rows + marks), optical)),
            list(recover(tape(rows), optical)),
        )
