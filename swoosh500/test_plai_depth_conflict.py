import unittest
from math import expm1, hypot

from .plai_causal_depth import DRAG, CausalDepth, G
from .plai_depth_conflict import GravityConflict


def arc(t, side):
    travel = -expm1(-DRAG * t) / DRAG
    pos = [
        side * (3 + travel),
        0.7 - 1.2 * travel,
        0.15 + 2.7 * travel - G * (t - travel) / DRAG,
    ]
    f = 1 - DRAG * travel
    return pos, [side * f, -1.2 * f, 2.7 * f - G * travel]


def ray(side, lens, point):
    origin = [0.015, 0.06 * lens, 0.76]
    a = [x - o for x, o in zip(point, origin)]
    return {
        "direction": [v / hypot(*a) for v in a],
        "origin": origin,
        "camera": lens,
        "side": side,
        "angularSigma": 0.002,
    }


def episode(side=-1, fps=30, mirror=1):
    t = 0.42
    (x, y, z), v = arc(t, side)
    result = {
        "t": t,
        "side": side,
        "depth": abs(x),
        "lateral": y,
        "height": z,
        "velocity": v,
        "method": "gravity_only",
    }
    frames = []
    for i in range(round(fps * 0.1) + 1):
        h = i / fps
        low = ray(side, mirror, arc(h, side)[0])
        high = ray(side, -mirror, [side * (6 - 10 * h), -2 + 14 * h, 1.5 + 3 * h])
        frames.append((h, [high, low]))
    return frames, result


def ambiguous(frames, result):
    tracker = GravityConflict()
    for t, rays in frames:
        tracker.observe(t, rays)
    return tracker.ambiguous(result, DRAG, G)


class ConflictTest(unittest.TestCase):
    def test_persistent_opposite_elevations_on_both_halves(self):
        for side in (-1, 1):
            for mirror in (-1, 1):
                for fps in (30, 50):
                    frames, result = episode(side, fps, mirror)
                    self.assertTrue(ambiguous(frames, result))
                    self.assertFalse(ambiguous(frames[:2], result))
                    for method in ("stereo_history", "crossed"):
                        self.assertFalse(ambiguous(frames, dict(result, method=method)))

    def test_future_or_stale_pair_cannot_change_identity(self):
        frames, result = episode()
        self.assertFalse(ambiguous([(t + 1, r) for t, r in frames], result))
        tracker = GravityConflict()
        for t, rays in frames:
            tracker.observe(t, rays)
        tracker.observe(1, [])
        self.assertFalse(tracker.ambiguous(result, DRAG, G))

    def test_one_motionless_or_unrelated_branch_is_not_enough(self):
        for reason in (
            "static",
            "opposite_half",
            "different_mount",
            "one_lens",
            "unrelated",
            "uncertain",
        ):
            frames, result = episode()
            for _, (high, low) in frames:
                if reason == "static":
                    high["direction"] = frames[0][1][0]["direction"]
                if reason == "opposite_half":
                    high["side"] *= -1
                if reason == "different_mount":
                    high["origin"][2] += 0.4
                if reason == "one_lens":
                    high["camera"] = low["camera"]
                if reason == "uncertain":
                    low["angularSigma"] = 0.07
            if reason == "unrelated":
                result["lateral"] += 0.5
            self.assertFalse(ambiguous(frames, result), reason)


class StreamTest(unittest.TestCase):
    def test_competing_rays_before_the_fit_only_veto_the_ambiguous_stream(self):
        for fps in (30, 50):
            for side in (-1, 1):
                frames, _ = episode(side, fps)
                overlap = dict(frames)
                guarded, control = CausalDepth(), CausalDepth()
                accepted = []
                for i in range(round(fps * 0.5) + 1):
                    t = i / fps
                    rays = overlap.get(t, [ray(side, 1, arc(t, side)[0])])
                    for r in rays:
                        lens = int(r["camera"] > 0)
                        r.update(
                            camera=f"{side}:{lens}",
                            observationId=f"{i}/{lens}",
                            provenance="input_ray",
                            readyAt=t + 0.2,
                        )
                    frame = {"t": t, "readyAt": t + 0.2, "candidates": rays}
                    self.assertIsNone(guarded.push(frame))
                    # Both streams have identical fit support. The control
                    # has no earlier observations of competing objects.
                    if t in overlap:
                        frame = {**frame, "candidates": []}
                    result = control.push(frame)
                    if result:
                        accepted.append(result["method"])
                self.assertEqual(set(accepted), {"gravity_only"})
