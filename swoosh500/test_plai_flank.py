"""Synthetic wide trajectories with independently mirrored defender and flank."""

import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .plai_flank import recover
from .test_plai_rig_exchange import tape
from .test_plai_wing import arc, previous


def _rays(sign=1):
    return previous(1) + arc(
        2.6, -1, (70 * sign, 45 * sign), (26, 15), (math.nan, math.nan), 7
    )


def _players(side=1, sign=1, *, stationary=False, jump=False, unobserved=False, deep=False):
    for i in range(10, 33):
        t = i / 5
        offset = min(4, max(1.5, 1.5 + (t - 2.8) * 2.5))
        if stationary:
            offset = 4
        if jump and i == 16:
            offset = -1
        depth = 6 if deep else 3
        players = [
            {"xy": [5 + sign * offset, 10 + side * 6], "side": side, "observed": not unobserved},
            {"xy": [5 - sign * 2, 10 + side * 6], "side": side, "observed": True},
            {"xy": [3, 10 - side * depth], "side": -side, "observed": True},
            {"xy": [7, 10 - side * depth], "side": -side, "observed": True},
        ]
        packet = {"t": t, "readyAt": t + 0.2, "players": players[::1 if i % 2 else -1]}
        yield {"t": t, "readyAt": t + 0.2, "players": packet}


def _run(rows, players, through=8):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "packets.jsonl"
        path.write_text("{}\n" + "".join(json.dumps(r) + "\n" for r in players))
        return list(recover(tape(rows, through=through), path))


class FlankTest(unittest.TestCase):
    def test_mirrors_and_unordered_pairs(self):
        for side in (-1, 1):
            for sign in (-1, 1):
                (q,) = _run(_rays(sign), _players(side, sign))
                self.assertEqual(q["side"], "near" if side == 1 else "far")
                self.assertEqual(q["evidence"], "flank_pursuit")
                self.assertAlmostEqual(q["availableAt"], 6.4)
                self.assertLess(q["t"], q["availableAt"])
                self.assertFalse(q["confirmed"] or q["scoreEligible"])

    def test_pursuit_needs_matching_flank_and_observations(self):
        for kwargs in (
            {"stationary": True}, {"jump": True}, {"sign": -1},
            {"unobserved": True}, {"deep": True},
        ):
            self.assertEqual(_run(_rays(), _players(**kwargs)), [])
        self.assertEqual(_run(_rays()[8:], _players()), [])

    def test_wait_for_real_release_and_veto_replies(self):
        (q,) = _run(_rays(), _players())
        self.assertEqual(_run(_rays(), _players(), through=6.1), [])
        delayed = list(_players())
        for row in delayed:
            if row["t"] >= 4:
                row["players"]["readyAt"] = q["availableAt"] + 0.1
        self.assertEqual(_run(_rays(), delayed), [])
        for reply in (
            arc(4, 1, (48, 64), (18, 21), (math.nan, math.nan), 6),
            arc(5, -1, (2, 8), (18, 25), (3, 2), 2),
        ):
            self.assertEqual(_run(_rays() + reply, _players()), [])
        later = arc(6.4, 1, (2, 10), (18, 11), (3, 4))
        self.assertEqual(_run(_rays() + later, _players()), [q])
