"""Rechecks must be causal and preserve physical and service vetoes."""

import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from . import plai_pause as pause
from .test_plai_terminal import leg


class TestPause(TestCase):
    def test_release_features_independent_of_future(self):
        a = np.random.default_rng(42).integers(0, 3, size=(700, 2, 25))
        t, x, y = pause.design(a)
        for end in (15, 101, 200, 587):
            u, b, s = pause.design(a[:end])
            np.testing.assert_array_equal(t[: len(u)], u)
            np.testing.assert_array_equal(x[: len(u)], b)
            np.testing.assert_array_equal(y[: len(u)], s)

    def test_model_swaps_winners_but_preserves_pause(self):
        a = np.random.default_rng(52).random((420, 2, 25))
        model = pause.load_model()
        score, near = pause.infer(model, *pause.design(a)[1:])
        reverse, far = pause.infer(model, *pause.design(a[:, ::-1])[1:])
        np.testing.assert_allclose(score, reverse)
        np.testing.assert_allclose(near + far, 1)
        self.assertGreater(np.ptp(near), 0.01)

    def test_corrupted_weights_refused(self):
        with tempfile.TemporaryDirectory() as root:
            bad = Path(root) / "replacement.json"
            bad.write_bytes(b"{}")
            with patch.object(pause, "MODEL", bad), self.assertRaises(ValueError):
                pause.load_model()

    def setUp(self):
        self.out = leg(110, 1, [(3 + i * 0.3, 1) for i in range(11)])
        self.event = {
            "t": 4.0,
            "start": 1.5,
            "side": "near",
            "half": 1,
            "reason": "rally_continues",
            "evidence": "lost_flight",
            "availableAt": 6.0,
            "scoreEligible": False,
            "uniqueStop": True,
        }

    def test_no_inbound_short_late_or_conflicting_leg(self):
        inbound = leg(110, 1, [(8 - i * 0.3, 1) for i in range(11)])
        self.assertTrue(pause._outbound({1: self.out}, 4, 1, 8))
        self.assertFalse(pause._outbound({1: inbound}, 4, 1, 8))
        self.assertFalse(pause._outbound({1: self.out, 2: inbound}, 4, 1, 8))
        self.assertFalse(pause._outbound({1: self.out}, 4, 1, 4))
        self.assertFalse(pause._outbound({1: self.out}, 4, -1, 8))
        self.assertFalse(
            pause._outbound(
                {1: {i: r for i, r in self.out.items() if i > 116}}, 4, 1, 8
            )
        )

    def test_observed_crossing_prevents_recovery(self):
        inc = leg(130, 1, [(5 - i * 0.6, 1.6) for i in range(8)])
        out = leg(140, -1, [(1 + i * 0.6, 1.6 - i * 0.05) for i in range(6)])
        self.assertFalse(pause._outbound({1: self.out | inc, -1: out}, 4, 1, 10))

    def calls(self, stop=11, score=0.6, near=0.7, seen=True, **kwargs):
        tape = SimpleNamespace(
            ready=[stop], release=lambda t: t + 0.2 if t + 0.2 <= stop else None
        )
        votes = np.array([4.2]), np.array([score]), np.array([near]), np.full(330, seen)
        with patch.object(pause, "predict", return_value=votes):
            return list(
                pause.recheck(
                    None, tape, {1: self.out}, [dict(self.event, **kwargs)], 1
                )
            )

    def test_both_votes_and_measurements_required(self):
        self.assertFalse(self.calls(score=0.48))
        self.assertFalse(self.calls(near=0.35))
        self.assertFalse(self.calls(seen=False))
        self.assertFalse(self.calls(stop=8.49))
        self.assertFalse(self.calls(stop=9, availableAt=9.1))
        (q,) = self.calls(availableAt=9.1)
        self.assertEqual(q["availableAt"], 9.1)
        self.assertEqual(q["side"], "near")
        self.assertFalse(q["confirmed"] or q["scoreEligible"])
        self.assertEqual(self.calls(stop=8.5)[0]["availableAt"], 8.5)

    def test_vetoes_cannot_be_appealed(self):
        for flag in (
            "weakServe",
            "serve",
            "manual",
            "confirmed",
            "impact",
            "metricReason",
            "scoreEligible",
        ):
            with self.subTest(flag=flag):
                self.assertFalse(self.calls(**{flag: True}))
        self.assertFalse(self.calls(reason="service_formation_reset"))
        self.assertFalse(self.calls(side="far"))
        self.assertFalse(self.calls(uniqueStop=False))
        self.assertFalse(self.calls(evidence="low_after_return"))
