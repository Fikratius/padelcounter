"""Isolated-lens geometry, timing, identity and provisional scoring guards."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from . import plai_metric_contacts as metric
from . import plai_metric_review as judge
from . import swoosh
from .plai_net_return import low_return


def ray(i, depth, height, side=1):
    return {
        "t": i / 30,
        "readyAt": i / 30 + 0.3,
        "camera": f"{side}:0",
        "observationId": f"{i}/{side}",
        "side": side,
        "depth": depth,
        "lateral": 0,
        "height": height,
        "method": "apparent_area",
        "observed": False,
        "scoreEligible": False,
    }


def contact(t, surface="floor"):
    return {
        "t": t,
        "availableAt": t + 0.44,
        "side": 1,
        "camera": "1:0",
        "surface": surface,
    }


class Clock:
    def __init__(self, end=100):
        self.ready = [end]

    def release(self, t):
        if t + 0.2 <= self.ready[-1]:
            return t + 0.2

    def through(self, a, b):
        return []


class SurfaceTests(TestCase):
    def test_normals_on_both_halves(self):
        for k in (1, -1):
            self.assertEqual(
                metric.classify((k * 9.95, 0, 1), (8 * k, 0, 0), (-5 * k, 0, 0)),
                "rear_glass",
            )
            self.assertEqual(
                metric.classify((k * 3, -4.94, 0.8), (0, -8, 0), (0, 4, 0)), "side_wall"
            )
            self.assertEqual(
                metric.classify((k * 4, 0, 0.04), (1, 2, -5), (1, 2, 3)), "floor"
            )
            self.assertEqual(
                metric.classify((k * 0.1, 0, 0.7), (-8 * k, 0, -1), (2 * k, 0, -1)),
                "net",
            )

    def test_clipping_high_crossing_and_stroke(self):
        self.assertIsNone(metric.classify((9.967, 0, 1), (8, 0, 0), (0, 0, 0)))
        self.assertIsNone(metric.classify((0.1, 0, 1.1), (-8, 0, 0), (2, 0, 0)))
        self.assertIsNone(metric.classify((0.1, 0, 0.5), (-8, 0, 0), (-6, 0, 0)))
        self.assertEqual(
            metric.classify((3, 0, 1), (8, 0, 0), (-9, 0, 2)), "possible_stroke"
        )

    def test_gap_fit_uses_both_sides_and_waits(self):
        track = {}
        for i in range(20, 41):
            if 29 <= i <= 31:
                continue
            dt = i / 30 - 1
            track[i] = ray(
                i, 5 + 2 * dt, 0.033 + (-5 if dt < 0 else 3) * dt - 4.905 * dt * dt
            )
        (e,) = metric.occluded(track)
        self.assertEqual(e["surface"], "floor")
        self.assertAlmostEqual(e["t"], 1)
        self.assertEqual(e["gapFrames"], 3)
        self.assertFalse(e["observed"])
        self.assertFalse(e["scoreEligible"])
        self.assertFalse(list(metric.contacts({"a": track}, e["availableAt"] - 0.01)))
        self.assertIn(e, list(metric.contacts({"a": track}, e["availableAt"])))
        self.assertFalse(
            list(metric.occluded({i: q for i, q in track.items() if i < 29 or i > 34}))
        )
        for i, q in track.items():
            if i > 31:
                q["lateral"] = 1.5
        self.assertFalse(list(metric.occluded(track)))

    def test_rear_blind_interval_requires_matching_flights(self):
        track = {}
        for i in range(20, 41):
            if 27 <= i <= 33:
                continue
            dt = i / 30 - 1
            track[i] = ray(
                i, 9.9675 + (10 if dt < 0 else -7) * dt, 1.3 - 4.905 * dt * dt
            )
        (event,) = metric.occluded(track)
        self.assertEqual(event["surface"], "rear_glass")
        self.assertAlmostEqual(event["t"], 1)
        self.assertAlmostEqual(event["availableAt"], 38 / 30 + 0.3)
        for q in track.values():
            q["depth"] -= 1.6
        self.assertFalse(list(metric.occluded(track)))

    def test_net_blind_strip_demands_low_return_and_no_reception(self):
        incoming = {
            i: ray(i, 0.0325 + 12 * (1 - i / 30), 0.54 - 4.905 * (1 - i / 30) ** 2)
            for i in range(23, 29)
        }
        tracks = {"a": incoming}
        self.assertTrue(list(metric.approaches(incoming)))
        self.assertFalse(list(low_return(tracks, 3)))
        tracks["b"] = {
            i: ray(i, 0.0325 + 2 * (i / 30 - 1), 0.12) for i in range(40, 45)
        }
        (event,) = low_return(tracks, 3)
        self.assertAlmostEqual(event["t"], 1)
        self.assertFalse(list(low_return(tracks, event["availableAt"] - 0.01)))
        self.assertEqual(event["surface"], "net")
        self.assertFalse(list(judge._proposals(Clock(), tracks, [event], 0)))
        tracks["opposite"] = {i: ray(i, 2, 1.5, -1) for i in (35, 36)}
        self.assertFalse(list(low_return(tracks, 3)))

    def test_identity_support_clock_and_input(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "optical"
            log = Path(tmp) / "area"
            rows = [{"fps": 30, "clockId": "twin-pixels", "start": 0}]
            samples = [ray(i, 4, 0.7) for i in range(3)]
            for r in samples:
                rows.append({"t": r["t"], "readyAt": r["t"] + 0.2, "candidates": [r]})
            src.write_text("".join(json.dumps(q) + "\n" for q in rows))
            q = dict(samples[1], supportIds=["0/1", "2/1"])
            log.write_text(json.dumps(q))
            self.assertEqual(metric.extract(log, src)[0]["1:0"][1], q)
            log.write_text(json.dumps(dict(q, supportIds=["0/1", "removed"])))
            self.assertFalse(metric.extract(log, src)[0])
            for bad in [
                {"readyAt": 0},
                {"observed": True},
                {"side": -1},
                {"method": "scene"},
            ]:
                log.write_text(json.dumps(dict(q, **bad)))
                with self.assertRaises(ValueError):
                    metric.extract(log, src)

    def test_judge_requires_virtual_pixels_and_identity(self):
        for args in [
            {"optical": Path("optical")},
            {"pixels": Path("pixels"), "keep_raw_rays": True},
            {"pixels": Path("pixels"), "phase_only": True},
        ]:
            with self.assertRaisesRegex(ValueError, "filtered virtual"):
                swoosh.run(None, None, metric_contacts=True, **args)


class ReviewTests(TestCase):
    def test_wall_after_floor_is_live_and_does_not_reset_count(self):
        a, b, wall = contact(1), contact(1.6), contact(1.3, "rear_glass")
        track = {}
        for i in range(30, 49):
            dt = i / 30 - 1
            track[i] = ray(i, 9.96 - 3 * abs(dt - 0.3), 0.033 + 4.905 * dt * (0.6 - dt))
        tracks = {"1:0": track}
        self.assertIsNone(judge._ending(wall, [a], tracks))
        self.assertEqual(judge._ending(b, [a, wall], tracks), "metric_second_floor")
        self.assertIsNone(
            judge._ending(b, [a, contact(1.3, "possible_stroke")], tracks)
        )
        tracks["other"] = {38: ray(38, 4, 0.6, -1)}
        self.assertIsNone(judge._ending(b, [a, wall], tracks))

    def test_weak_call_during_wall_return(self):
        flight = {"a": {i: ray(i, 9 - (i - 42) * 0.32, 1.6) for i in range(42, 51)}}
        q = {"t": 1.4, "availableAt": 3.5, "evidence": "quiet_after_exchange"}
        contacts = [contact(0.9), contact(1.3, "rear_glass")]
        self.assertEqual(judge._veto(q, flight, contacts), "live_wall_return")
        self.assertIsNone(judge._veto(dict(q, availableAt=1.6), flight, contacts))
        self.assertIsNone(judge._veto(dict(q, confirmed=True), flight, contacts))

    def test_held_ball_never_retroactively_awards(self):
        q = {
            "t": 1.0,
            "availableAt": 3.5,
            "side": "near",
            "halves": 4,
            "evidence": "low_after_return",
        }
        tracks = {"a": {i: ray(i, 4, 2) for i in range(22, 31)}}
        self.assertIsNone(judge._defer(Clock(4), q, tracks, []))
        self.assertGreater(judge._defer(Clock(), q, tracks, [])["availableAt"], 5)
        tracks["a"].update(
            {i: ray(i, 2 + (i - 113) * 0.35, 1.4) for i in range(113, 121)}
        )
        new = judge._defer(Clock(), q, tracks, [contact(4.25)])
        self.assertEqual(new["t"], 4.25)
        self.assertGreater(new["availableAt"], 6.25)
        self.assertEqual(new["side"], q["side"])
        self.assertIsNone(judge._defer(Clock(6), q, tracks, [contact(4.25)]))

    def test_net_recovery_cannot_double_count(self):
        q = {"t": 3, "availableAt": 5, "side": "far", "evidence": "lost_flight"}
        later = dict(
            q, t=3.2, availableAt=5.6, metricContact=3.2, evidence="metric_net_return"
        )
        kept, removed = judge.review(Clock(), {}, [], [q], [later])
        self.assertEqual(kept, [q])
        self.assertEqual(removed[0]["metricReason"], "already_scored")
