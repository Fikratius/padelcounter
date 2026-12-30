"""Synthetic monocular deflections with a two-camera late sighting."""

import json
import unittest
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory

from .plai_mono_reply import recover
from .plai_rig_exchange import Tape

HEADER = {
    "schema": "swoosh-rays-v1",
    "matchId": "masked-rig",
    "clockId": "twin-pixels",
    "fps": 30,
    "mountSide": 1,
    "firstServerSide": 1,
    "nearTeam": 0,
    "start": 0,
    "format": "golden",
    "setsToWin": 2,
}


def stream(side=1, wing=1, fps=30, model="deflection"):
    rows = []
    lens = int(wing > 0)
    for i in range(6 * fps + 1):
        t = i / fps
        row = {"t": t, "readyAt": t + 0.2, "candidates": []}
        rows.append(row)

        def observe(half, depth, lateral, z, lenses=(0, 1), *, row=row, i=i):
            for k in lenses:
                origin = (0.015 if half < 0 else 0.075, 0.06 if k else -0.06, 0.76)
                delta = (
                    depth * half - origin[0],
                    lateral * wing - origin[1],
                    z - origin[2],
                )
                row["candidates"].append(
                    {
                        "camera": f"{half}:{k}",
                        "side": half,
                        "direction": [d / hypot(*delta) for d in delta],
                        "origin": origin,
                        "angularSigma": 0.003,
                        "provenance": "input_ray",
                        "observationId": f"{i}/{k}",
                        "readyAt": row["readyAt"],
                    }
                )

        dt = t - 3.0
        if 1 <= t < 1.3:
            observe(side, 4.6 - 6 * (t - 1), 1, 1.3 + 1.5 * (t - 1))
        if 1.8 <= t < 2:
            observe(-side, 2 + 4 * (t - 1.8), 1.25, 1.7)
        if abs(dt) < 0.22:
            depth = 6 + (7 if dt < 0 else 6) * dt
            lateral = 4.9675 + (2 if dt < 0 else -1.5) * dt
            z = 1.8 - (6.5 if dt < 0 else 4.8) * dt - 4.905 * dt**2
            if model == "free":
                depth, lateral, z = (
                    6 + 7 * dt,
                    4.5 + 2 * dt,
                    1.8 - 6.5 * dt - 4.905 * dt**2,
                )
            elif model == "floor":
                depth, lateral, z = (
                    6 + 7 * dt,
                    4.5 + 2 * dt,
                    0.0325 + (-6.5 if dt < 0 else 4.8) * dt - 4.905 * dt**2,
                )
            observe(side, depth, lateral, z, (lens,))
        if 0.27 <= dt < 0.36:
            observe(
                side,
                6 + 6 * dt,
                4.9675 - 1.5 * dt,
                max(0.04, 1.8 - 4.8 * dt - 4.905 * dt**2),
            )
        if i % (fps // 5) == 0:
            players = [
                {"xy": [5 + x * wing, 10 + side * 6], "side": side, "observed": True}
                for x in (-2, 1)
            ]
            row["players"] = {"t": t, "readyAt": t + 0.2, "players": players}
    return rows


def run(rows, fps=30):
    with TemporaryDirectory() as temp:
        path = Path(temp) / "optical.jsonl"
        with path.open("w") as f:
            for q in [dict(HEADER, fps=fps), *rows]:
                print(json.dumps(q), file=f)
        return list(recover(Tape(path), path))


class MonoReplyTest(unittest.TestCase):
    def test_mirror_and_release_clock(self):
        for fps in (30, 50):
            for side in (-1, 1):
                for sign in (-1, 1):
                    rows = stream(side, sign, fps)
                    (call,) = run(rows, fps)
                    self.assertEqual(call["side"], "far" if side == 1 else "near")
                    self.assertAlmostEqual(call["t"], 3, delta=0.04)
                    self.assertFalse(call["confirmed"] or call["scoreEligible"])
                    prefix = [r for r in rows if r["readyAt"] <= call["availableAt"]]
                    self.assertEqual(run(prefix, fps), [call])
                    self.assertFalse(run(prefix[:-1], fps))

    def test_smooth_flight_or_floor_bounce(self):
        for model in ("free", "floor"):
            self.assertFalse(run(stream(model=model)), model)

    def test_prior_stroke_defenders_and_late_sighting(self):
        for missing in ("prior", "late", "players", "reachable", "delayed"):
            rows = stream()
            for r in rows:
                if (
                    missing == "prior"
                    and r["t"] < 2
                    or missing == "late"
                    and r["t"] > 3.25
                ):
                    r["candidates"] = []
                if missing == "players":
                    r.pop("players", None)
                if "players" in r:
                    if missing == "reachable":
                        r["players"]["players"][0]["xy"] = [9.8, 16]
                    if missing == "delayed":
                        r["players"]["readyAt"] += 3
            self.assertFalse(run(rows), missing)

    def test_mixed_rays_and_renewed_play(self):
        for kind in ("lens", "reply", "noise"):
            rows = stream()
            if kind == "lens":
                rows[90]["candidates"][0]["camera"] = "1:0"
                rows[90]["candidates"][0]["origin"] = (0.075, -0.06, 0.76)
            if kind == "noise":
                rows[90]["candidates"][0]["angularSigma"] = 0.02
            if kind == "reply":
                ray = rows[55]["candidates"][0]
                rows[120]["candidates"] = [
                    dict(ray, observationId="return", readyAt=4.2)
                ]
            self.assertFalse(run(rows), kind)
