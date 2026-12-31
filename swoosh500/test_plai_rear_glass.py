"""Test an optically occluded turn without depending on simulator files."""

import unittest
from math import hypot

from .plai_rear_glass import merge, recover


def _shot(side=1, *, stationary=False, lateral_jump=False, crossing=False):
    cam = f"{side}:0"
    tracks = {cam: {}}
    rows = []
    for i in range(14, 51):
        t = i / 30
        dt = (i - 32) / 30
        if abs(i - 32) <= 2:
            rows.append({"t": t, "readyAt": t + 0.2, "candidates": []})
            continue
        x = 9.9675 + dt * (9 if dt < 0 or crossing else -5.5)
        if stationary:
            x = 8.8
        y = 1 + 0.8 * dt + (1.75 if lateral_jump and dt > 0 else 0)
        z = 1.85 - 4.905 * dt**2
        ray = x * side - 0.015, y + 0.06, z - 0.76
        obs = f"{i}/C1"
        candidate = {
            "direction": [u / hypot(*ray) for u in ray],
            "origin": [0.015, -0.06, 0.76],
            "camera": cam,
            "side": side,
            "observationId": obs,
        }
        rows.append({"t": t, "readyAt": t + 0.2, "candidates": [candidate]})
        if abs(i - 32) > 6:
            tracks[cam][i] = {
                "t": t,
                "depth": x,
                "readyAt": t + 0.3,
                "observationId": obs,
            }
    return tracks, rows


class RearGlassTest(unittest.TestCase):
    def test_both_ends_and_lost_diameter(self):
        for side in (1, -1):
            tracks, rows = _shot(side)
            (event,) = recover(tracks, 3, rows)
            self.assertAlmostEqual(event["t"], 32 / 30)
            self.assertEqual(event["surface"], "rear_glass")
            self.assertEqual(event["side"], side)
            self.assertFalse(event["observed"])
            self.assertFalse(event["scoreEligible"])
            self.assertIn("28/C1", event["supportIds"])
            self.assertNotIn("32/C1", event["supportIds"])
            self.assertGreater(event["before"][0] * side, 0)
            self.assertLess(event["after"][0] * side, 0)

    def test_deadline(self):
        tracks, rows = _shot()
        (event,) = recover(tracks, 3, rows)
        release = event["availableAt"]
        self.assertFalse(list(recover(tracks, release - 0.001, rows)))
        suffix = [{"t": 2.5, "readyAt": 2.7, "candidates": []}]
        self.assertEqual(list(recover(tracks, release, rows + suffix)), [event])

    def test_no_positive_turn(self):
        for flag in ("stationary", "crossing", "lateral_jump"):
            tracks, rows = _shot(**{flag: True})
            self.assertFalse(list(recover(tracks, 3, rows)), flag)

    def test_wrong_identity_or_late_depth(self):
        for invalid in ({"observationId": "spare"}, {"readyAt": 4}):
            tracks, rows = _shot()
            for i, sample in tracks["1:0"].items():
                if i > 32:
                    sample.update(invalid)
            self.assertFalse(list(recover(tracks, 3, rows)))

    def test_missing_glass_bearings(self):
        tracks, rows = _shot()
        cropped = [row for row in rows if abs(round(30 * row["t"]) - 32) > 10]
        self.assertFalse(list(recover(tracks, 3, cropped)))

    def test_opposite_side_between_legs(self):
        tracks, rows = _shot()
        apex = next(r for r in rows if round(30 * r["t"]) == 32)
        apex["candidates"] = [
            {
                "direction": [-1, 0, 0],
                "origin": [0, 0, 0.76],
                "camera": "-1:1",
                "side": -1,
                "observationId": "32/C4",
            }
        ]
        self.assertFalse(list(recover(tracks, 3, rows)))

    def test_deferred_fallback_and_no_duplicates(self):
        tracks, rows = _shot()
        (event,) = recover(tracks, 3, rows)
        weak = {**event, "t": event["t"] - 0.21, "availableAt": event["t"] + 0.35}
        floor = {**weak, "surface": "floor"}
        self.assertEqual(list(merge([weak, floor], tracks, 3, rows)), [event, floor])
        self.assertEqual(list(merge([weak, floor], tracks, 2, rows)), [floor])
        (fallback,) = merge([weak], tracks, 3, [])
        self.assertGreaterEqual(fallback["availableAt"], event["availableAt"])
        self.assertFalse(
            list(merge([weak], tracks, fallback["availableAt"] - 0.001, []))
        )


class SeparationTest(unittest.TestCase):
    def test_a_tangent_is_only_logged_and_cannot_change_the_score_input(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from . import plai_metric_contacts as metric

        proposed = {"surface": "rear_glass", "method": "rear_tangent"}
        with (
            TemporaryDirectory() as tmp,
            patch.object(metric, "extract", return_value=({}, 3)),
            patch.object(metric, "contacts", side_effect=[[], [proposed]]),
        ):
            path = Path(tmp) / "contacts.jsonl"
            _, contacts, info = metric.journal(None, None, path, rows=iter(()))
            self.assertEqual(contacts, [])
            self.assertEqual(info["rearTangent"], 1)
            self.assertEqual(path.read_bytes(), b"")
            self.assertEqual(
                json.loads((Path(tmp) / "rear-candidates.jsonl").read_bytes()),
                proposed,
            )
