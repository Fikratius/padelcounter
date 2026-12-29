"""Synthetic masked-lens crossings with no match or player metadata."""

import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from .plai_hidden_wall import recover
from .plai_rig_contact import R
from .plai_rig_exchange import Bearing, bearing


def drive(rate=30, half=1, sign=1, deflect=True, vz=-1.5, wx=6.0):
    rows = [Bearing(2 + i / rate, half, 8 + i, 7 + i, 4, 0, 1.5) for i in range(7)]
    rays = {}
    launch = [-0.1 + (i - 5) / rate for i in range(6)]
    incoming = [0.1 + i / rate for i in range(1 + round(0.10 * rate))]
    after = [0.30 + i / rate for i in range(1 + round(0.17 * rate))]
    for u in launch + incoming + after:
        dt = -math.expm1(-0.22 * u) / 0.22
        x, y, z = 3.5 + wx * dt, half * 12 * dt, 2.4 + vz * dt - 9.81 * (u - dt) / 0.22
        if deflect and x > 5 - R:
            x = 5 - R - 0.85 * (x - (5 - R))
        vec = (y, x * sign, z - 0.76)
        rays[3 + u] = [
            {
                "camera": "0",
                "side": half if u > 0 else -half,
                "origin": [0.0, 0.0, 0.76],
                "direction": [v / math.hypot(*vec) for v in vec],
                "observationId": "test",
            }
        ]
        rows.append(bearing(3 + u, rays[3 + u]))
    rows += [Bearing(4 + i / rate, half, 15, -3) for i in range(4)]
    return rows, rays


def tape(rows, end=6):
    return SimpleNamespace(
        rows=rows,
        release=lambda t: t + 0.2 if t <= end else None,
        through=lambda t0, t1: [p for p in rows if t0 <= p.t <= t1],
    )


def decide(rows, rays, end=6):
    with tempfile.TemporaryDirectory() as root:
        optical = Path(root) / "optical.jsonl"
        with optical.open("w") as stream:
            print("{}", file=stream)
            for t, r in sorted(rays.items()):
                print(json.dumps({"t": t, "candidates": r}), file=stream)
        return recover(optical, tape(rows, end))


class HiddenSide(unittest.TestCase):
    def test_reflection_after_blind_zone_from_either_half(self):
        for half in (1, -1):
            for sign in (-1, 1):
                for rate in (30, 50):
                    rows, rays = drive(rate, half, sign)
                    (call,) = decide(rows, rays)
                    self.assertEqual(call["side"], "near" if half == -1 else "far")
                    self.assertEqual(call["wallFitCount"], 6)
                    self.assertAlmostEqual(call["t"], 3.25, places=2)
                    self.assertAlmostEqual(call["wallHeightM"], 1.73, places=2)
                    self.assertFalse(call["confirmed"] or call["scoreEligible"])
                    self.assertAlmostEqual(call["availableAt"], 5.55)
                    self.assertLess(call["t"], call["availableAt"])

    def test_floor_first_no_turn_or_absent_rays(self):
        for params in ({"vz": -10}, {"deflect": False}, {"wx": 1.0}):
            self.assertEqual(decide(*drive(**params)), [])
        rows, rays = drive()
        rays.pop(min(rays))
        self.assertEqual(decide(rows, rays), [])

    def test_no_result_on_a_lone_blip_service_or_cut_recording(self):
        rows, rays = drive()
        self.assertEqual(decide(rows, rays, end=5.34), [])
        self.assertEqual(decide(rows[7:], rays), [])
        self.assertEqual(decide(rows[:-4], rays), [])
        self.assertEqual(decide([q for q in rows if q.t < 3.36 or q.t > 4], rays), [])

    def test_no_sustained_reply_and_only_exposed_bearings(self):
        rows, rays = drive()
        reply = Bearing(4.5, -1, 15, 12)
        self.assertEqual(decide(rows + [reply], rays), [])
        self.assertEqual(decide(rows + [replace(reply, side=1)], rays), [])
        self.assertEqual(
            decide(rows + [replace(reply, t=5.37)], rays), decide(rows, rays)
        )
