"""End to end check of the no-player startup path with synthetic rays."""

import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from . import plai_reply
from .test_plai_post_rebound import arc


def optical_rows():
    yield {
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
    play = arc(0, 20, 2, range(22, 5, -1), side=-1)
    crest = arc(1, 59, 2.5, [8, 9, 12, 14, 15, 12, 8, 4, 1])
    sample = {round(q.t * 30): q for q in play + crest}
    for i in range(121):
        rays = []
        t = i / 30
        if i in sample:
            q = sample[i]
            az, el = map(math.radians, (q.az, q.pitch))
            rays.append(
                {
                    "camera": f"{q.side}:0",
                    "side": q.side,
                    "origin": [0.015, -0.06, 0.76],
                    "direction": [
                        q.side * math.cos(az) * math.cos(el),
                        math.sin(az) * math.cos(el),
                        math.sin(el),
                    ],
                    "angularSigma": 0.004,
                    "observationId": str(i),
                    "provenance": "input_ray",
                    "readyAt": t + 0.2,
                }
            )
        yield {"t": t, "readyAt": t + 0.2, "candidates": rays}


class FlightStartupTests(unittest.TestCase):
    def test_no_player_tracks_and_latch(self):
        summary = {"mode": "flight", "forecastSha256": "0" * 64}
        with TemporaryDirectory() as tmp:
            optical = Path(tmp) / "rays.jsonl"
            optical.write_text("".join(json.dumps(r) + "\n" for r in optical_rows()))
            for name, deadline, expected in [("allowed", 1, 1), ("late", 3.9, 0)]:
                dest = Path(tmp) / name
                plai_reply.refine(optical, dest, summary, [], [], deadline)
                events = list(
                    map(json.loads, (dest / "events.jsonl").read_text().splitlines())
                )
                phases = list(
                    map(json.loads, (dest / "phases.jsonl").read_text().splitlines())
                )
                self.assertEqual(len(events), expected)
                self.assertEqual(
                    [q["at"] for q in phases if q["phase"] == "point"],
                    [q["availableAt"] for q in events],
                )
                if events:
                    self.assertEqual(events[0]["evidence"], "post_crest")
                    self.assertEqual(events[0]["side"], "near")
