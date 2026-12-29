"""Synthetic rays for a high shot descending after a blind interval."""

import json
import math
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .plai_rig_exchange import Bearing, bearing, winner
from .plai_wall_arrival import recheck
from .test_plai_wall_gap import tape


def arrival(glass=False, half=1, sign=1, rate=30, vertical=None):
    rows = [Bearing(2 + i / rate, -half, 20, 2) for i in range(5)]
    rows += [Bearing(3 + i / rate, half, 20, 13 + i * 2) for i in range(6)]
    rays = {}
    # Back glass and side wall arrivals with different speeds and angles.
    x, y, z, vx, vy, vz = (
        (1.5, 2, 2.1, 6, 17, 0) if glass else (2, 3, 2.6, 7.4, 16, -2.5)
    )
    if vertical is not None:
        vz = vertical
    for i in range(round(rate * (0.3 if glass else 0.2)) + 1):
        u = i / rate
        dt = -math.expm1(-0.22 * u) / 0.22
        t = 4 + u
        rays[t] = []
        for j, w in enumerate((-0.06, 0.06)):
            v = (
                half * (y + vy * dt),
                sign * (x + vx * dt) - w,
                z + vz * dt - 9.81 * (u - dt) / 0.22 - 0.76,
            )
            rays[t].append(
                {
                    "side": half,
                    "origin": [0, w, 0.76],
                    "direction": [a / math.hypot(*v) for a in v],
                    "observationId": str(j),
                    "camera": f"{half}:{j}",
                }
            )
        rows.append(bearing(t, rays[t]))
    for i in range(10):
        t = 4 + (0.6 if glass else 0.45) + i / rate
        rows.append(Bearing(t, half, sign * (25 if glass else 18 - i), 1))
    event = {
        "t": rows[-1].t,
        "start": rows[0].t,
        "availableAt": 7.5,
        "evidence": "angular_double_bounce" if glass else "lost_flight",
        "side": winner(half),
    }
    return rows, rays, event


def decide(rows, rays, event):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "optical.jsonl"
        with path.open("w") as stream:
            print("{}", file=stream)
            for t, candidates in rays.items():
                print(json.dumps({"t": t, "candidates": candidates}), file=stream)
        feed = tape(rows, 8.0)
        feed.times = sorted(feed.times + [7.3])
        feed.ready = [t + 0.2 for t in feed.times]
        return recheck(path, feed, [event])[0]


class ArrivalReview(unittest.TestCase):
    def test_glass_or_side_at_both_rates(self):
        for glass in (True, False):
            for rate in (30, 50):
                for half in (-1, 1):
                    for sign in (-1, 1):
                        rows, rays, e = arrival(glass, half, sign, rate)
                        result = decide(rows, rays, e)
                        kind = "glass" if glass else "side"
                        self.assertEqual(
                            result["evidence"], f"projected_{kind}_before_floor"
                        )
                        self.assertEqual(result["side"], winner(-half))
                        self.assertEqual(result["priorEvidence"], e["evidence"])
                        self.assertEqual(result["wallFitCount"], 6)
                        self.assertLess(result["wallAt"], e["t"])
                        self.assertFalse(result["confirmed"] or result["scoreEligible"])
                        for key in ("t", "availableAt", "start"):
                            self.assertEqual(result[key], e[key])

    def test_reject_floor_first_missing_support_or_unrelated_tail(self):
        rows, rays, e = arrival(vertical=-6)
        self.assertIs(decide(rows, rays, e), e)
        rows, rays, e = arrival()
        mono = [replace(q, depth=math.nan) for q in rows]
        self.assertIs(decide(mono, rays, e), e)
        abroad = rows[:-10] + [replace(q, az=32) for q in rows[-10:]]
        self.assertIs(decide(abroad, rays, e), e)
        self.assertIs(decide(rows[5:], rays, e), e)
        rays.pop(min(rays))
        self.assertIs(decide(rows, rays, e), e)

    def test_protect_stronger_calls_and_wait_for_deadline(self):
        rows, rays, e = arrival()
        for key in ("confirmed", "scoreEligible", "serve", "weakServe"):
            q = {**e, key: True}
            self.assertIs(decide(rows, rays, q), q)
        early = {**e, "availableAt": 6.1}
        self.assertIs(decide(rows, rays, early), early)
        reply = Bearing(6, -1, 20, 12, depth=2)
        self.assertIs(decide(rows + [reply], rays, e), e)
        self.assertEqual(
            decide(rows + [replace(reply, t=7.4)], rays, e), decide(rows, rays, e)
        )
