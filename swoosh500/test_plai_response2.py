"""Clock, causality and court-symmetry checks using synthetic input only."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import plai_response2 as model


def stream(n=140):
    rng = np.random.default_rng(83)
    t = np.arange(n)/5
    x = rng.random((n, 2, 38))
    stereo = np.array([[8., -2., 2., .6], [8.2, -4., 1., .2], [8.5, 2., 2., 1.]])
    angular = np.array([[8.1, -1., 2.], [8.5, 1., .3]])
    return t, t+.54, x, stereo, angular


class ResponseTest(unittest.TestCase):
    def test_flipping_halves_flips_response_but_not_timing(self):
        t, ready, x, st, mo = stream()
        for mode in (model.SHORT, model.EXTENDED):
            a = model.features((t, ready, x, st, mo), mode)
            b = model.features((t, ready, x[:, ::-1], st*[1, -1, 1, 1], mo*[1, -1, 1]), mode)
            for key in ("ball", "timing", "active", "ready"):
                np.testing.assert_array_equal(a[key], b[key])
            for key in ("response", "cue"):
                np.testing.assert_array_equal(a[key], -b[key])

    def test_prefix_does_not_change_with_future_packets(self):
        raw = stream()
        t, ready, x, st, mo = raw
        for mode in (model.SHORT, model.EXTENDED):
            a = model.features(raw, mode)
            b = model.features((t[:100], ready[:100], x[:100], st, mo), mode)
            for key in a:
                np.testing.assert_array_equal(a[key][:len(b[key])], b[key])

    def test_delay_rearming_and_no_eof_flush(self):
        for mode, lag in ((model.SHORT, 3.34), (model.EXTENDED, 5.54)):
            row = model.features(stream(240), mode)
            n = len(row["t"])
            timing = np.zeros(n)
            timing[[30, 59, 100, -1]] = .85
            margin = np.zeros(n)
            margin[32] = .2
            events = list(model.proposals(row, (timing, np.ones(n), margin), mode))
            self.assertEqual([e["side"] for e in events], ["near", None])
            for e in events:
                self.assertAlmostEqual(e["availableAt"]-e["t"], lag)
                self.assertFalse(e["scoreEligible"])
            row["active"][:] = False
            self.assertEqual(list(model.proposals(row, (timing, np.ones(n), margin), mode)), [])

    def test_angular_motion_alone_is_not_a_stereo_flight(self):
        ts = np.arange(50)/5
        stereo = np.empty((0, 4))
        angular = np.array([[.02, 1., .4], [.04, 1., .6]])
        counts = model.flight_bins(ts, stereo, angular)
        self.assertEqual(np.count_nonzero(counts[:, :, :9]), 0)
        self.assertEqual(counts[0, 1, 9], 2)
        self.assertAlmostEqual(model.terminal_cue(.5, stereo, angular), .4)
        self.assertEqual(model.terminal_cue(3., stereo, angular), 0.)

    def test_no_inputs_beyond_release(self):
        t = np.array([[1.25, 1., .2]])
        self.assertEqual(model.terminal_cue(0., np.empty((0, 4)), t), 0.)
        self.assertEqual(model.terminal_cue(.1, np.empty((0, 4)), t), .4)

    def test_synthetic_stereo_and_monocular_sequences(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"optical.jsonl"
            with path.open("w") as f:
                print(json.dumps(dict(mountSide=1)), file=f)
                for i in range(8):
                    rays = []
                    point = np.array([2.+.1*i, .3+.05*i, .9])
                    for cam in range(2 if i < 6 else 1):
                        origin = np.array([.075, .12*cam-.06, .76])
                        d = point-origin
                        rays.append(dict(side=1, camera=f"1:{cam}", readyAt=i/50+.2,
                                         provenance="input_ray", origin=origin.tolist(),
                                         direction=(d/np.linalg.norm(d)).tolist()))
                    print(json.dumps(dict(t=i/50, readyAt=i/50+.36, candidates=rays)), file=f)
            stereo, angular = model.flights(path)
            self.assertEqual(len(stereo), 4)
            self.assertEqual(len(angular), 7)
            self.assertLess(stereo[-1, 0], angular[-1, 0])


if __name__ == "__main__":
    unittest.main()
