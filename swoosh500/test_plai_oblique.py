"""Mirrored, synthetic diagonal shots with partial stereo overlap."""

import unittest
from dataclasses import replace

from .plai_oblique import recover
from .plai_rig_exchange import Bearing
from .test_plai_rig_exchange import tape
from .test_plai_stereo_plane import flight
from .test_plai_wing import arc


def _rally(side, height=0.86, lateral=1.1):
    a = arc(0.1, -side, (-10, -6), (6, 17), (4, 2), 5)
    b = arc(0.55, side, (-5, 13), (15, 8), (2, 4), 5)
    c = arc(1.05, -side, (12, 21), (10, 25), (5, 2), 5)
    shot = flight(side, (0.42, lateral, height), (-13, 7, -6))
    mono = [Bearing(p.t, side, p.az, p.pitch) for p in shot[-3:]]
    return a + b + c + shot[:-3] + mono


class ObliqueTest(unittest.TestCase):
    def test_both_halves_and_release_clock(self):
        for side in (1, -1):
            rows = _rally(side)
            (q,) = recover(tape(rows))
            dt = 0.42 / 13
            self.assertAlmostEqual(q["t"], 2 + dt)
            self.assertAlmostEqual(q["estimatedHeight"], 0.86 - 6 * dt - 4.905 * dt**2)
            self.assertAlmostEqual(q["availableAt"], 4.2)
            self.assertEqual(q["side"], "near" if side == 1 else "far")
            self.assertFalse(q["confirmed"] or q["scoreEligible"])
            self.assertEqual(list(recover(tape(rows, through=3.95))), [])
            after = rows + [Bearing(4.1, -side, -18, 20)]
            self.assertEqual(list(recover(tape(after))), [q])

    def test_no_serve_pass_high_crossing_glint_or_live_reply(self):
        rows = _rally(1)
        for bad in (
            rows[5:],
            rows[:5] + rows[-9:],
            _rally(1, height=1.25),
            _rally(-1, lateral=2.3),
            rows[:-2] + [replace(rows[-2], az=-45), rows[-1]],
            rows + [Bearing(3, -1, 30, 20)],
            rows + [Bearing(2.4, 1, -20, 5)],
        ):
            self.assertEqual(list(recover(tape(bad))), [])

    def test_detached_mark_requires_repeated_player_and_incompatible_flight(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        rows = _rally(1)
        for i in (-5, -4):
            p = rows[i]
            rows[i] = Bearing(p.t, p.side, p.az, p.pitch)
        rise = arc(3, -1, (5, 6), (-0.4, 2.2), (6, 6), 6)
        rise = [replace(p, t=3 + i / 30) for i, p in enumerate(rise)]
        later = [Bearing(3.73 + i / 30, -1, 5, 2) for i in range(3)]
        replay = tape(rows + rise + later)
        self.assertFalse(list(recover(replay)))
        with TemporaryDirectory() as tmp:
            optical = Path(tmp) / "rays.jsonl"

            def poses(x):
                with optical.open("w") as f:
                    print("{}", file=f)
                    for q in rise + later:
                        player = {"observed": True, "side": -1, "xy": [x, 4]}
                        pose = {"t": q.t, "readyAt": q.t + 0.2, "players": [player]}
                        print(
                            json.dumps({"readyAt": q.t + 0.2, "players": pose}), file=f
                        )

            poses(5.5)
            self.assertEqual(len(list(recover(replay, optical))), 1)
            faster = [
                replace(p, height=p.height + i * 0.04) for i, p in enumerate(rise)
            ]
            self.assertFalse(list(recover(tape(rows + faster + later), optical)))
            poses(3)
            self.assertFalse(list(recover(replay, optical)))
