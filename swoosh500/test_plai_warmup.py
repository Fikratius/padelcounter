"""Prefix-only protection for straight practice before doubles."""

import json
import tempfile
import unittest
from pathlib import Path

from .plai_warmup import filter_warmup


def packets(lane=1, double_at=100, observed=True, cross=False, exchange=True):
    for i in range(180):
        t = i / 5
        side = 1 if exchange and int(t) % 2 else -1
        sign = -lane if cross and side > 0 else lane
        player_list = []
        for half in (-1, 1):
            player_list.append(
                {
                    "side": half,
                    "observed": observed,
                    "xy": [5 + lane * 2, 10 + half * 5],
                }
            )
            if double_at <= t < double_at + 1:
                player_list.append(
                    {
                        "side": half,
                        "observed": True,
                        "xy": [5 - lane * 2, 10 + half * 5],
                    }
                )
        yield {
            "t": t,
            "readyAt": t + 0.2,
            "players": {"t": t, "readyAt": t + 0.2, "players": player_list},
            "candidates": [
                {
                    "side": side,
                    "camera": f"{side}:0",
                    "observationId": str(i),
                    "direction": [side * 0.8, sign * 0.6, 0],
                }
            ],
        }


class WarmupTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "rays.jsonl"
        self.call = {"t": 15, "availableAt": 17, "evidence": "low_after_return"}

    def check_calls(self, events, removed=(), **settings):
        with self.path.open("w") as output:
            for row in [{}, *packets(**settings)]:
                print(json.dumps(row), file=output)
        return filter_warmup(self.path, events, removed)

    def test_mirror_and_publication_clock(self):
        late = dict(self.call, t=33, availableAt=35)
        previous = {"availableAt": 19}
        for lane in (-1, 1):
            # The later setup must not erase the earlier practice rejection.
            kept, removed = self.check_calls(
                [late, self.call], [previous], lane=lane, double_at=17
            )
            self.assertEqual(kept, [late])
            self.assertEqual(
                removed,
                [
                    dict(
                        self.call,
                        reason="one_side_handling",
                        check="warmup_before_doubles",
                    ),
                    previous,
                ],
            )
            self.assertNotIn("reason", self.call)

    def test_occlusion_and_single_signals_are_inconclusive(self):
        for settings in (
            {"observed": False},
            {"cross": True},
            {"exchange": False},
            {"double_at": 1},
        ):
            self.assertEqual(
                self.check_calls([self.call], **settings), ([self.call], [])
            )

    def test_explicit_points_and_service_are_untouched(self):
        events = [
            dict(self.call, **{key: True})
            for key in (
                "manual",
                "confirmed",
                "scoreEligible",
                "impact",
                "serve",
                "weakServe",
            )
        ]
        events.append(dict(self.call, evidence="quiet_after_exchange"))
        self.assertEqual(self.check_calls(events), (events, []))
