"""Synthetic net-camera returns and observed player formations."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .plai_rig_exchange import Bearing
from .plai_service_reset import filter_resets
from .test_plai_rig_exchange import tape


def formation(t, side, lane, depth):
    feet = [
        (side, 5 - 2 * lane, 3),
        (side, 5 + 2 * lane, depth),
        (-side, 3, 7),
        (-side, 7, 8),
    ]
    players = [{"side": s, "observed": True, "xy": [x, 10 + s * d]} for s, x, d in feet]
    return {
        "t": t,
        "readyAt": t + 0.2,
        "players": {"t": t, "readyAt": t + 0.2, "players": players},
    }


def trial(side=-1, lane=1, *, switch=False):
    rows = [formation(t, side, lane, 8) for t in (1.4, 1.6, 1.8)]
    rows.extend(formation(t, side, lane, 4) for t in (2.6, 2.8))
    rows.extend(formation(t, side, -lane if switch else lane, 8) for t in (4.8, 5, 5.2))
    ball = [
        Bearing(2 + i / 10, side, angle * lane, 4, depth, x * lane, 1.1)
        for i, (depth, x, angle) in enumerate(
            ((7, 1.5, 12), (6, 0.8, 8), (4, 0.2, 3), (3, -0.4, -8))
        )
    ]
    ball.extend(
        Bearing(2.7 + i / 10, -side, -12 * lane, 3 - i * 2, 4 + i, -lane, 0.9 - i * 0.2)
        for i in range(4)
    )
    return rows, ball


class ServiceResetTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.optical = Path(folder.name) / "optical.jsonl"
        self.event = {
            "start": 2.0,
            "t": 3.0,
            "availableAt": 5.4,
            "evidence": "lateral_low",
            "weakServe": True,
            "halves": 2,
        }
        self.rejection = dict(
            self.event, reason="one_side_handling", check="service_box_reset"
        )

    def evaluate(self, rows, ball, *, through=7):
        with self.optical.open("w") as stream:
            for packet in [{}, *rows]:
                print(json.dumps(packet), file=stream)
        return filter_resets(self.optical, tape(ball, through), [self.event], [])

    def test_same_boxes_on_both_halves_and_both_diagonals(self):
        for side in (-1, 1):
            for lane in (-1, 1):
                with self.subTest(side=side, lane=lane):
                    self.assertEqual(
                        self.evaluate(*trial(side, lane)), ([], [self.rejection])
                    )
                    self.assertEqual(
                        self.evaluate(*trial(side, lane, switch=True)),
                        ([self.event], []),
                    )
        self.assertNotIn("check", self.event)

    def test_stale_observations_cannot_confirm_a_repeat(self):
        rows, ball = trial()
        rows[-1]["players"]["t"] = rows[-2]["t"]
        self.assertEqual(self.evaluate(rows, ball), ([self.event], []))

    def test_deadline_applies_to_both_packet_clocks(self):
        for nested in (True, False):
            rows, ball = trial()
            packet = rows[-1]["players"] if nested else rows[-1]
            packet["readyAt"] = self.event["availableAt"] + 0.01
            rows.append(formation(5.6, -1, 1, 8))
            self.assertEqual(self.evaluate(rows, ball), ([self.event], []))

    def test_hidden_player_or_missing_advance_cannot_prove_a_reset(self):
        rows, ball = trial()
        self.assertEqual(self.evaluate(rows[:3] + rows[5:], ball), ([self.event], []))
        rows[-1]["players"]["players"][-1]["observed"] = False
        self.assertEqual(self.evaluate(rows, ball), ([self.event], []))

    def test_live_reply_and_late_reply(self):
        for side in (-1, 1):
            rows, ball = trial(side)
            reply = [Bearing(3.4 + i / 30, side, 10, 15) for i in range(5)]
            self.assertEqual(self.evaluate(rows, ball + reply), ([self.event], []))
            late = [Bearing(5.3 + i / 30, side, 10, 15) for i in range(5)]
            self.assertEqual(self.evaluate(rows, ball + late), ([], [self.rejection]))
            self.assertEqual(self.evaluate(rows, ball, through=4.9), ([self.event], []))

    def test_first_reply_sample_counts_when_event_tick_has_no_ray(self):
        rows, ball = trial()
        # Move the estimated stop one exposure past the final receiver ray.
        self.event["t"] += 1 / 30
        self.assertEqual(
            self.evaluate(rows, ball), ([], [dict(self.rejection, t=self.event["t"])])
        )
        reply = [Bearing(3.4 + i / 30, -1, 10, 15) for i in range(4)]
        self.assertEqual(self.evaluate(rows, ball + reply), ([self.event], []))
