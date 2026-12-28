"""Synthetic ball and player observations only."""

import json
import tempfile
import unittest
from pathlib import Path

from .plai_between import filter_feeds, handling


def history(side=-1, speed=0.4, high=False):
    rows = []
    for i in range(106):
        t = i / 30
        ray = {
            "side": side,
            "camera": f"{side}:0",
            "observationId": str(i),
            "direction": [side, 0, 0.8 if high else 0.1],
        }
        row = {"t": t, "readyAt": t + 0.2, "candidates": [ray]}
        if i % 6 == 0:
            players = [
                {"side": s, "xy": [x, 10 + s * (1 + speed * t)], "observed": True}
                for s in (-1, 1)
                for x in (2, 8)
            ]
            row["players"] = {
                "t": t,
                "readyAt": t + 0.2,
                "players": players[:: 1 if i % 12 else -1],
            }
        rows.append(row)
    return rows


def call():
    return {
        "start": 0,
        "t": 3.5,
        "availableAt": 5.5,
        "evidence": "low_after_return",
        "side": "near",
        "scoreEligible": False,
    }


class BetweenTests(unittest.TestCase):
    def test_weak_stationary_pass_and_contact_protection(self):
        for side in (-1, 1):
            rows = history(side)
            self.assertEqual(handling(rows, call()), "walking")
            for overrides in ({"evidence": "uncleared_net"}, {"start": -8}):
                self.assertIsNone(handling(rows, dict(call(), **overrides)))
        self.assertIsNone(handling(history(speed=2.4), call()))
        self.assertIsNone(handling(history(high=True), call()))

    def test_missing_or_not_yet_visible(self):
        rows = history()
        for row in rows:
            if "players" in row:
                row["players"]["readyAt"] = 6
        self.assertIsNone(handling(rows, call()))
        for row in rows:
            row.pop("players", None)
        self.assertIsNone(handling(rows, call()))
        self.assertIsNone(handling(history()[:8], call()))

    def test_same_half_partner_moves_forward_as_server_retreats(self):
        for side in (-1, 1):
            rows = history(side)
            for row in rows:
                t = row["t"]
                if "players" not in row:
                    continue
                dt = max(0, t - 2)
                row["players"]["players"] = [
                    {"observed": True, "side": side, "xy": [x, 10 + side * z]}
                    for x, z in [(1, 6 - 2 * dt), (7, 6 + dt)]
                ]
            self.assertEqual(handling(rows, call()), "partner_handoff")
            rows[-1]["candidates"] = [
                dict(rows[-1]["candidates"][0], side=-side, direction=[-side, 0, 0.1])
            ]
            self.assertIsNone(handling(rows, call()))

    def test_prefix_is_unchanged_by_future_packets_and_inputs_are_immutable(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "packets"
            path.write_text(
                "{}\n" + "".join(json.dumps(row) + "\n" for row in history())
            )
            e = call()
            result = filter_feeds(path, [e], [])
            self.assertEqual(
                result, ([], [dict(e, reason="low_feed", check="walking")])
            )
            with path.open("a") as f:
                for row in history(high=True):
                    print(
                        json.dumps(dict(row, t=row["t"] + 4, readyAt=row["t"] + 4.2)),
                        file=f,
                    )
            self.assertEqual(filter_feeds(path, [e], []), result)
            self.assertEqual(e, call())
