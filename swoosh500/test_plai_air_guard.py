"""Synthetic trajectories for the provisional airborne disappearance check."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .plai_air_guard import filter_airborne
from .plai_rig_exchange import Bearing
from .test_plai_rig_exchange import tape


class AirGuardTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.optical = Path(folder.name) / "optical.jsonl"
        self.event = {"start": 0, "t": 4, "availableAt": 5, "evidence": "lost_flight"}
        self.rejection = dict(
            self.event, reason="airborne_uncertain", check="no_low_or_receiver"
        )
        self.high = [
            Bearing(3.8 + i / 10, 1, 0, 12 - i * 2, 4, 0, 1.6 - i * 0.15)
            for i in range(3)
        ]

    def evaluate(self, high, packet=None, **flags):
        with self.optical.open("w") as stream:
            print("{}", file=stream)
            if packet:
                print(json.dumps(packet), file=stream)
        return filter_airborne(
            tape(high), self.optical, [dict(self.event, **flags)], []
        )

    def test_wall_limits_a_shallow_downward_ray_on_either_half(self):
        for side in (-1, 1):
            for azimuth in (-80, 80):
                with self.subTest(side=side, azimuth=azimuth):
                    inward = Bearing(2, side, 0, -3)
                    wide = Bearing(2, side, azimuth, -3)
                    self.assertEqual(
                        self.evaluate(self.high + [inward]), ([self.event], [])
                    )
                    self.assertEqual(
                        self.evaluate(self.high + [wide]), ([], [self.rejection])
                    )

    def test_contact_needs_observed_player_and_both_deadlines(self):
        foot = {"observed": True, "xy": [5, 14], "side": 1}
        players = {"t": 4, "readyAt": 4.2, "players": [foot]}
        packet = {"t": 4, "readyAt": 4.2, "players": players}
        self.assertEqual(self.evaluate(self.high, packet), ([self.event], []))
        for wrong in [
            dict(packet, readyAt=5.1),
            dict(packet, players=dict(players, readyAt=5.1)),
            dict(packet, players=dict(players, players=[dict(foot, observed=False)])),
            dict(packet, players=dict(players, players=[dict(foot, side=-1)])),
            dict(packet, players=dict(players, players=[dict(foot, xy=[9, 14])])),
        ]:
            self.assertEqual(self.evaluate(self.high, wrong), ([], [self.rejection]))

    def test_lookback_is_clipped_to_exchange_and_disappearance(self):
        for at in (0.9, 4.1):
            self.assertEqual(
                self.evaluate(self.high + [Bearing(at, 1, 0, -12)]),
                ([], [self.rejection]),
            )
        for flags in [{"start": 3}, {"end": 2.5}]:
            rows = self.high + [Bearing(2.9, 1, 0, -12)]
            if "end" in flags:
                rows += [Bearing(2 + i / 10, -1, 0, 7) for i in range(3)]
            self.assertEqual(
                self.evaluate(rows, **flags), ([], [dict(self.rejection, **flags)])
            )

    def test_unchanged_when_not_applicable(self):
        for flags in [
            {"start": None},
            {"manual": True},
            {"confirmed": True},
            {"impact": "net"},
            {"scoreEligible": True},
            {"availableAt": 4.1},
            {"evidence": "angular_double_bounce"},
        ]:
            self.assertEqual(
                self.evaluate(self.high, **flags), ([dict(self.event, **flags)], [])
            )
        self.assertEqual(self.evaluate(self.high[:2]), ([self.event], []))

    def test_stable_release_order_and_no_mutation(self):
        prior = {"t": 1.8, "availableAt": 2.3}
        later = {"t": 5, "availableAt": 6}
        self.optical.write_text("{}\n")
        self.assertEqual(
            filter_airborne(
                tape(self.high), self.optical, [self.event], [prior, later]
            ),
            ([], [prior, self.rejection, later]),
        )
        self.assertNotIn("reason", self.event)
