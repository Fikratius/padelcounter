"""The runtime infers a ball peak locally, without a supplied impact time."""

import unittest

import cv2
import numpy as np

from .plai_racket import choose, peaks


class RacketTests(unittest.TestCase):
    def test_ball_within_broader_bright_object(self):
        previous = np.full((140, 170), 55, np.uint8)
        current = previous.copy()
        cv2.circle(current, (80, 84), 26, 177, -1)
        cv2.circle(current, (82, 86), 2, 248, -1)
        self.assertIn((82, 86), list(peaks(current, [previous, previous])))
        self.assertEqual(list(peaks(current, [current, current])), [])
        self.assertEqual(list(peaks(current, [])), [])

    def test_stationary_or_disjoint_spare_is_not_promoted(self):
        primary = (0, 0, 0)
        self.assertEqual(choose([], primary, [(15, 23, 0.998)]), primary)
        history = [(11, 16, 0.92), (16, 21, 0.90)]
        self.assertEqual(
            choose(history, primary, [(16, 21, 0.999), (168, 21, 0.999)]), primary
        )
        original = (21, 26, 0.6)
        self.assertEqual(
            choose(history, primary, [(16, 21, 0.999), original]), original
        )
        self.assertEqual(
            choose(history, (21, 26, 0.92), [(21, 27, 0.999)]), (21, 26, 0.92)
        )

    def test_missing_frame_resets_history_and_no_self_feedback(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from . import plai_racket as racket

        image = np.zeros((400, 640), np.uint8)
        packets = [image] * 7 + [None] + [image] * 4
        data = np.tile([-1.0, -1.0, 0.0], (len(packets), 1))
        data[1] = [12 / 640, 40 / 400, 0.92]
        data[6] = [18 / 640, 40 / 400, 0.92]
        meta = {
            "width": 640,
            "height": 400,
            "fps": 30,
            "count": len(packets),
            "mount": 1,
        }
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "pixels"
            root.mkdir()
            for name in (
                "video.json",
                "clock.json",
                "C1.mp4",
                "C2.mp4",
                "C3.mp4",
                "C4.mp4",
            ):
                (root / name).touch()
            with (
                patch(
                    "benchmark.twin.proposals.decode", return_value=enumerate(packets)
                ),
                patch.object(racket, "patches", return_value=[(22, 40, 0.94)]),
            ):
                output = racket.refine_channel(root, 0, meta, [], data)
            np.testing.assert_allclose(output[2], [22 / 640, 40 / 400, 0.94])
            self.assertEqual(data[2, 2], 0)
            self.assertEqual(output[5, 2], 0.0)
            self.assertEqual(output[6, 2], 0.92)
            self.assertFalse(output[7:, 2].any())
            (root / "truth.json").touch()
            with self.assertRaises(ValueError):
                racket.refine_channel(root, 0, meta, [], data)


class CompetitionTests(unittest.TestCase):
    def test_dimmer_live_flight_and_brighter_moving_spare(self):
        recent = [(40, 20, 0.91), (45, 25, 0.97)]
        live, spare = (50, 30, 0.68), (34, 39, 0.999)
        for peaks_ in ([live, spare], [spare, live]):
            self.assertEqual(choose(recent, (-1, -1, 0), peaks_), live)
        good = (50, 30, 0.92)
        self.assertEqual(choose(recent, good, [spare]), good)

    def test_two_plausible_turns_do_not_force_a_switch(self):
        prior = [(45, 25, 0.97)]
        absent = (-1, -1, 0)
        a, b = (57, 28, 0.96), (40, 31, 0.92)
        for alternatives in ([a, b], [b, a]):
            self.assertEqual(choose(prior, absent, alternatives), absent)


class FlightTests(unittest.TestCase):
    def test_motion_lock_survives_two_wrong_primary_detections(self):
        from .plai_racket import Flight

        flight = Flight()
        for x in (10, 18, 26):
            flight.update((x, 40, 0.91), [])
        for i in range(5):
            primary = (68 - 7 * i, 52, 0.99)
            ball = (34 + 8 * i, 40, 0.71)
            self.assertEqual(flight.update(primary, [primary, ball]), ball)

    def test_no_generated_centers_and_no_stale_lock(self):
        from .plai_racket import Flight

        flight = Flight()
        for x in (10, 18, 26):
            flight.update((x, 40, 0.92), [])
        missing = (-1, -1, 0)
        for _ in range(3):
            self.assertEqual(flight.update(missing, []), missing)
        self.assertEqual(flight.update(missing, [(58, 40, 0.98)]), missing)
