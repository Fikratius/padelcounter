"""Analytic post-bounce trajectories with just one lens per half."""

import json
import unittest
from math import expm1, hypot
from pathlib import Path
from tempfile import TemporaryDirectory

from .plai_mono_skip import recover
from .plai_rig_exchange import Tape
from .test_plai_mono_reply import HEADER


def flight(side=1, wing=1, fps=30, lens=0):
    def travel(t):
        return -expm1(-0.22 * t) / 0.22

    vz = 9.81 * (0.6 - travel(0.6)) / (0.22 * travel(0.6))
    for i in range(5 * fps + 1):
        t = i / fps
        row = {"t": t, "readyAt": t + 0.2, "candidates": []}
        half = side
        dt = t - 3
        if 1 <= t < 1.25:
            position = (4 - 8 * (t - 1), 0.5, 2)
        elif 2 <= t < 2.5:
            half = -side
            position = (5 - 8 * (t - 2), 1, 1.8)
        elif -0.3 <= dt < 0:
            position = (2.7 + 7 * dt, 0.25 + 2 * dt, 0.0325 - 5 * dt)
        elif 0 <= dt <= 0.60001:
            w = travel(dt)
            position = (
                2.7 + 6 * w,
                0.25 + 2 * w,
                0.0325 + vz * w - 9.81 * (dt - w) / 0.22,
            )
        else:
            position = None
        if position:
            x, y, z = position
            origin = (0.015 if half < 0 else 0.075, 0.06 if lens else -0.06, 0.76)
            v = (x * half - origin[0], y * wing - origin[1], z - origin[2])
            row["candidates"] = [
                {
                    "camera": f"{half}:{lens}",
                    "side": half,
                    "origin": origin,
                    "direction": [d / hypot(*v) for d in v],
                    "angularSigma": 0.003,
                    "observationId": str(i),
                    "readyAt": t + 0.2,
                    "provenance": "input_ray",
                }
            ]
        if i % (fps // 5) == 0:
            people = [
                {"side": side, "observed": True, "xy": [x, 10 + side * 3]}
                for x in (2, 8)
            ]
            row["players"] = {"t": t, "readyAt": t + 0.2, "players": people}
        yield row


def run(rows, fps=30):
    with TemporaryDirectory() as d:
        path = Path(d) / "optical.jsonl"
        with path.open("w") as f:
            for r in [dict(HEADER, fps=fps), *rows]:
                print(json.dumps(r), file=f)
        return list(recover(Tape(path), path))


class MonoSkipTest(unittest.TestCase):
    def test_range_held_out_ray_and_release(self):
        for fps in (30, 50):
            for side in (-1, 1):
                for lens in (0, 1):
                    rows = list(flight(side, -side, fps, lens))
                    (event,) = run(rows, fps)
                    self.assertEqual(event["side"], "near" if side == 1 else "far")
                    self.assertAlmostEqual(event["t"], 3.6, delta=0.01)
                    self.assertAlmostEqual(event["estimatedDepthM"], 6.07, delta=0.03)
                    self.assertFalse(event["scoreEligible"] or event["confirmed"])
                    prefix = [r for r in rows if r["readyAt"] <= event["availableAt"]]
                    self.assertEqual(run(prefix, fps), [event])
                    self.assertFalse(run(prefix[:-1], fps))

    def test_inconsistent_terminal_ray_or_broken_identity(self):
        for fault in ("late", "lens", "gap", "noisy"):
            rows = list(flight())
            if fault == "late":
                rows[108]["candidates"][0]["direction"] = (0.8, 0.6, 0)
            if fault == "lens":
                c = rows[108]["candidates"][0]
                c["camera"] = "1:1"
                c["origin"] = (0.075, 0.06, 0.76)
            if fault == "gap":
                for r in rows[95:103]:
                    r["candidates"] = []
            if fault == "noisy":
                rows[100]["candidates"][0]["angularSigma"] = 0.02
            self.assertFalse(run(rows), fault)

    def test_exchange_and_unreachable_landing_required(self):
        for fault in ("isolated", "players", "reply"):
            rows = list(flight())
            if fault == "isolated":
                for r in rows[:50]:
                    r["candidates"] = []
            if fault == "players":
                for r in rows:
                    if r.get("players"):
                        r["players"]["players"][0]["xy"] = [6.4, 16]
            if fault == "reply":
                rows[125]["candidates"] = [
                    dict(
                        rows[69]["candidates"][0],
                        observationId="later",
                        readyAt=rows[125]["readyAt"],
                    )
                ]
            self.assertFalse(run(rows), fault)
