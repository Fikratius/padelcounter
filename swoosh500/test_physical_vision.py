"""Analytic optical checks. No recorded device images or reference scores."""

import io
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from . import physical_vision as vision
from . import rig_input
from .physical_stream import live_capture
from .plai_rig_exchange import Tape, bearing
from .test_physical_stream import calibration, group


def sensor(i):
    side = -1 if i < 2 else 1
    edge = i % 2 * 2 - 1
    angle = np.radians(25)
    a, b = side * np.cos(angle), edge * np.sin(angle)
    return {
        **calibration(i),
        "K": [[448, 0, 640], [0, 400, 400], [0, 0, 1]],
        "R": [[-b, 0, a], [a, 0, b], [0, -1, 0]],
        "distortion": [-0.02, 0.001, -0.0001, 0.0003, 0],
        "origin": [
            (0.015 if side < 0 else 0.075) + edge * 0.004,
            edge * 0.06,
            0.76 + 0.003 * edge,
        ],
    }


def image(lens, point):
    xyz = lens.R.T @ (np.asarray(point) - lens.origin)
    uv, _ = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), lens.K, lens.D)
    return uv.ravel()


class Geometry(unittest.TestCase):
    def setUp(self):
        self.cams = [sensor(i) for i in range(4)]
        self.lenses = [vision.Lens(i, c) for i, c in enumerate(self.cams)]

    def test_skewed_stereo_rig_recovers_metric_position_on_both_halves(self):
        for side in (-1, 1):
            target = [side * 8.0, 0.7, 1.35]
            pair = [
                l.ray(image(l, target), 0, 0.01) for l in self.lenses if l.side == side
            ]
            with rig_input.acquisition("bench"):
                q = bearing(0, pair)
                self.assertEqual(q.side, side)
                np.testing.assert_allclose(
                    [q.depth, q.lateral, q.height], [8.0, 0.7, 1.35], atol=1e-5
                )
            self.assertTrue(np.isnan(bearing(0, pair).depth))

    def test_rejects_swaps_and_invalid_calibration(self):
        for key, value in [
            ("R", self.cams[1]["R"]),
            ("R", np.eye(3)),
            ("origin", [0, 0, 0]),
            ("origin", [-0.004, -0.06, 0.76]),
            ("score", [15, 0]),
            ("distortion", [np.nan] * 5),
            ("K", np.zeros((3, 3))),
        ]:
            with self.assertRaises(ValueError):
                vision.Lens(0, {**self.cams[0], key: value})

    def test_observation_clock_and_source_isolation(self):
        g = group(0)
        fake = [image(l, [-7.0, 0.2, 0.9]) for l in self.lenses[:2]] + [None, None]
        stream, clocks = io.StringIO(), io.StringIO()
        with patch.object(vision, "Detector", return_value=lambda images: fake):
            stats = vision.observe(
                live_capture(self.cams, [g, group(1)]), stream, clocks, "bench"
            )
        self.assertEqual(stats["sameHalfPairs"], 1)
        header, packet, second = map(json.loads, stream.getvalue().splitlines())
        self.assertEqual(packet["candidates"], [])
        self.assertEqual(len(second["candidates"]), 2)
        self.assertEqual(
            packet["readyAt"], (max(g.arrival_ns) - min(g.capture_ns)) / 1e9
        )
        self.assertEqual(
            json.loads(clocks.getvalue().splitlines()[0])["capture_ns"],
            list(g.capture_ns),
        )
        with TemporaryDirectory() as tmp:
            journal = Path(tmp) / "rays"
            journal.write_text(stream.getvalue())
            with rig_input.acquisition("bench"):
                self.assertFalse(rig_input.valid_clock(header, training=True))
                self.assertEqual(len(Tape(journal).rows), 1)
            for name in (None, "other"):
                with self.assertRaises(ValueError):
                    if name is None:
                        Tape(journal)
                    else:
                        with rig_input.acquisition(name):
                            Tape(journal)
            self.assertTrue(rig_input.simulated())

    def test_late_arrival_never_publishes_a_partial_run(self):
        g = group(0)
        late = replace(g, arrival_ns=tuple(t + 400_000_000 for t in g.capture_ns))
        with TemporaryDirectory() as tmp, patch.object(vision, "Detector"):
            dest = Path(tmp) / "bad"
            with self.assertRaisesRegex(ValueError, "deadline"):
                vision.score_capture(live_capture(self.cams, [late]), Path(tmp), dest)
            self.assertEqual(list(Path(tmp).iterdir()), [])
            self.assertTrue(rig_input.simulated())
