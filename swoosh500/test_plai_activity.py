"""Synthetic checks for the silent end-camera activity veto."""
import io
import unittest

import numpy as np

from . import plai_activity as activity


def stats(far=0, near=0, run=0, sprint=0, spread=0):
    return dict(far=far, near=near, run=run, sprint=sprint, spread=spread)


class ActivityTests(unittest.TestCase):
    def test_masked_input_clock_and_both_masks(self):
        blank = bytes([16])*activity.BYTES
        x = activity.decode(io.BytesIO(blank*2), 2)
        self.assertEqual(x.shape, (2, 4, 7))
        self.assertFalse(x.any())
        for i in [0, 380]:
            unsafe = bytearray(blank)
            unsafe[i] = 200
            with self.assertRaises(ValueError):
                activity.decode(io.BytesIO(unsafe), 1)
        with self.assertRaises(ValueError):
            activity.decode(io.BytesIO(blank[:-1]), 1)
        with self.assertRaises(ValueError):
            activity.decode(io.BytesIO(blank*2), 1)

    def test_small_high_speed_particle_is_not_a_player(self):
        frames = np.zeros((6, 4, 7))
        frames[:, 0, :] = [.01, 1, 1, 1, 5., 4., 0.]
        self.assertEqual(activity.activity(frames)["run"], 0)
        frames[:, 0, :2] = [.5, 4]
        result = activity.activity(frames)
        self.assertEqual((result["far"], result["near"], result["sprint"]), (6, 0, 6))

    def test_veto_only_continued_two_sided_chase(self):
        before = stats(4, 6, 8, 2)
        chase = stats(3, 5, 7, 4, 2)
        self.assertEqual(activity.reason(before, chase, 7., 3), "continued_chase")
        self.assertIsNone(activity.reason(before, stats(0, 6, 6, 4), 7., 3))
        self.assertIsNone(activity.reason(before, stats(), 7., 3))

    def test_short_flight_depends_on_response(self):
        self.assertEqual(activity.reason(stats(0, 4, 4), stats(), 1.4, 1), "brief_exchange")
        self.assertIsNone(activity.reason(stats(3, 4, 5, 2), stats(), 1.4, 1))
        self.assertEqual(activity.reason(stats(0, 2, 2), stats(), 3., 1), "unanswered")

    def test_no_future_activity_or_track(self):
        e = dict(t=4., availableAt=6.3, side="near", scoreEligible=False)
        pixels = [dict(frame=i, readyFrame=i+12, x=460., y=180.-i,
                       scoreEligible=False, provenance="source_candidate") for i in range(10)]
        x = np.zeros((60, 4, 7))
        # Last usable sample is at 37/6 seconds. Next frame is not available.
        x[38:, :, :] = [.5, 8., 6., 4., 2., 1., 0.]
        expected = list(activity.filter_events([e], pixels, x[:38], 190))
        future = [dict(p, frame=p["frame"]+221, readyFrame=p["readyFrame"]+221) for p in pixels]
        actual = list(activity.filter_events([e], pixels+future, x, 300))
        self.assertEqual(actual, expected)
        self.assertEqual(actual[0]["side"], "near")
        self.assertFalse(actual[0]["scoreEligible"])
        self.assertEqual(actual[0]["activity"]["after"]["sprint"], 0)

    def test_clock_validation(self):
        e = dict(t=4., availableAt=6.3, side="near", scoreEligible=False)
        x = np.zeros((60, 4, 7))
        with self.assertRaises(ValueError):
            list(activity.filter_events([e], [], x[:-1], 300))
        with self.assertRaises(ValueError):
            list(activity.filter_events([dict(e, scoreEligible=True)], [], x, 300))
        with self.assertRaises(ValueError):
            list(activity.filter_events([e, e], [], x, 300))


if __name__ == "__main__":
    unittest.main()
