import copy
import unittest

import numpy as np

from .plai_competing import flight, refine
from .plai_flash_scene import POSE, Camera, project


def example(mirror=False):
    cam = Camera(POSE)
    clock = np.arange(52) / 30
    frames = [[] for _ in clock]
    positions = [[float(t), None] for t in clock]
    tags = [None] * len(clock)
    scene = {
        "positions": positions,
        "provenance": tags,
        "coverage": {
            "renderedPositions": 24,
            "estimatedDepths": 7,
            "gravityAnchors": 17,
        },
    }
    gravity = np.array([0.0, 0.0, 4.905])
    start = np.array([7.4, 2.5, 1.15])
    v = np.array([0.55, 14.0, 3.25])
    impact = start + v * clock[22] - gravity * clock[22] ** 2

    def point(p):
        return np.array([10 - p[0], p[1], p[2]]) if mirror else p

    def add(i, q):
        x, y = project(cam, q[None, :])[0]
        frames[i].append([x, y, 0.83])

    for i in range(22):
        if i not in (8, 9, 10):
            add(i, point(start + clock[i] * v - clock[i] ** 2 * gravity))
    for i in range(14, 21):
        p = point(np.array([8.5, 7.3 - 0.08 * (i - 14), 0.28]))
        add(i, p)
        positions[i][1] = p.tolist()
        tags[i] = "bearing_with_depth_prior"
    for i in range(26, 52):
        h = clock[i] - clock[22]
        p = point(impact + h * np.array([-1.4, -8.8, 4.8]) - h * h * gravity)
        add(i, p)
        if i >= 35:
            positions[i][1] = p.tolist()
            tags[i] = "gravity_anchor"
    people = [
        [0.0, [point(start)[:2].tolist()]],
        [clock[22], [point(impact)[:2].tolist()]],
    ]
    return cam, scene, frames, people


class TestCompeting(unittest.TestCase):
    def test_recovers_only_observed_dots_and_keeps_the_secondary(self):
        for mirrored in (False, True):
            cam, s, frames, people = example(mirrored)
            old = copy.deepcopy(s)
            spare = refine(cam, s, frames, people)
            self.assertEqual(spare, {i: old["positions"][i][1] for i in range(14, 21)})
            for i, (_, p) in enumerate(s["positions"]):
                if not frames[i]:
                    self.assertIsNone(p)
                else:
                    self.assertIsNotNone(p)
                    uv = project(cam, np.array([p]))[0]
                    self.assertLess(np.linalg.norm(uv - frames[i][0][:2]), 0.1)
            self.assertEqual(old["positions"][35:], s["positions"][35:])
            self.assertEqual(
                s["coverage"]["renderedPositions"], sum(bool(row) for row in frames)
            )
            self.assertEqual(refine(cam, s, frames, people), {})

    def test_rejects_ambiguous_or_unsupported_switches(self):
        for reason in (
            "no_receiver",
            "no_server",
            "no_anchors",
            "duplicate",
            "broken_return",
            "high",
            "fast",
            "anchor",
            "missing",
        ):
            with self.subTest(reason=reason):
                cam, s, frames, people = example()
                if reason == "no_receiver":
                    people.pop()
                if reason == "no_server":
                    people.pop(0)
                if reason == "no_anchors":
                    s["provenance"][35:] = ["bearing_with_depth_prior"] * 17
                if reason == "duplicate":
                    frames[32].append(frames[32][0])
                if reason == "broken_return":
                    s["positions"][40][1][2] += 0.5
                if reason == "high":
                    s["positions"][18][1][2] = 1.2
                if reason == "fast":
                    s["positions"][18][1][1] += 0.4
                if reason == "anchor":
                    s["provenance"][18] = "gravity_anchor"
                if reason == "missing":
                    frames[11].clear()
                before = copy.deepcopy(s)
                self.assertEqual(refine(cam, s, frames, people), {})
                self.assertEqual(before, s)

    def test_flight_requires_constrained_depth_and_all_dots(self):
        cam, _, frames, _ = example()
        ids = np.array([i for i in range(22) if frames[i]])
        xy = np.array([frames[i][0][:2] for i in ids])
        self.assertIsNotNone(flight(cam, ids, xy))
        self.assertIsNone(flight(cam, ids, xy * 0 + xy[0]))
        xy[4] += [0, 12]
        self.assertIsNone(flight(cam, ids, xy))

    def test_inconsistent_clock_rejected(self):
        cam, s, frames, people = example()
        s["positions"][12][0] += 0.005
        with self.assertRaises(ValueError):
            refine(cam, s, frames, people)
