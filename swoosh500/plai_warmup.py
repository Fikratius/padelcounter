"""Suppress tentative stops in a sustained straight-line practice exchange."""

import json
from collections import deque
from itertools import pairwise
from pathlib import Path

from .plai_phases import bursts
from .plai_rig_bounce import sample

WINDOW = 15.0


def _practice(players, rays, end):
    shots = [p for p in rays if end - WINDOW <= p.t <= end]
    if not shots or shots[-1].t - shots[0].t < 12 or end - shots[-1].t > 0.4:
        return False
    # Count supported passages, not single glints or double-counted stereo.
    groups = [g for g in bursts(shots) if len(g) >= 4]
    if (
        sum(
            a[-1].side != b[0].side and b[0].t - a[-1].t < 1
            for a, b in pairwise(groups)
        )
        < 6
    ):
        return False
    # The two optical axes use the same lateral sign in the rig frame.
    lane = 1 if sum(p.azimuth > 0 for p in shots) > len(shots) / 2 else -1
    if sum(lane * p.azimuth > 0.05 for p in shots) < 0.9 * len(shots):
        return False
    poses = [(t, pair) for t, pair in players if end - WINDOW <= t <= end]
    # Require positive observations of two players facing each other in
    # that lane. Missing bodies or a sparse detector alone prove nothing.
    aligned = [
        t
        for t, pair in poses
        if 2 <= sum(map(len, pair)) <= 3
        and all(any(lane * (x - 5) > 0.5 for x in half) for half in pair)
    ]
    return len(aligned) >= max(30, 0.65 * len(poses)) and aligned[-1] - aligned[0] >= 8


def filter_warmup(optical: Path, calls: list, removed: list):
    """Latch doubles once both separated pairs persist on the observed court."""
    kept, excluded = [], list(removed)
    players, rays, doubles = deque(), deque(), deque()
    ordered = sorted(calls, key=lambda e: e["availableAt"])
    if not any(e.get("evidence") == "low_after_return" for e in ordered):
        return ordered, sorted(excluded, key=lambda e: e["availableAt"])
    with optical.open() as stream:
        next(stream)
        rows = map(json.loads, stream)
        row = next(rows, None)
        for index, event in enumerate(ordered):
            if event.get("evidence") != "low_after_return" or any(
                event.get(k)
                for k in (
                    "manual",
                    "confirmed",
                    "scoreEligible",
                    "serve",
                    "weakServe",
                    "impact",
                )
            ):
                kept.append(event)
                continue
            deadline = event["availableAt"]
            while row and row["readyAt"] <= deadline:
                t = row["t"]
                packet = row.get("players")
                if packet and packet["readyAt"] <= row["readyAt"] and packet["t"] == t:
                    pair = tuple(
                        [
                            p["xy"][0]
                            for p in packet["players"]
                            if p.get("observed") is True and p["side"] == s
                        ]
                        for s in (-1, 1)
                    )
                    players.append((t, pair))
                    if all(len(xs) == 2 and abs(xs[0] - xs[1]) >= 2 for xs in pair):
                        doubles.append(t)
                        while doubles[0] < t - 1:
                            doubles.popleft()
                        if len(doubles) >= 4 and t - doubles[0] >= 0.5:
                            return kept + ordered[index:], sorted(
                                excluded, key=lambda e: e["availableAt"]
                            )
                ray = sample(t, row["candidates"])
                if ray:
                    rays.append(ray)
                while players and players[0][0] < t - WINDOW - 5:
                    players.popleft()
                while rays and rays[0].t < t - WINDOW - 5:
                    rays.popleft()
                row = next(rows, None)
            if _practice(players, rays, event["t"]):
                excluded.append(
                    dict(
                        event, reason="one_side_handling", check="warmup_before_doubles"
                    )
                )
            else:
                kept.append(event)
    return kept, sorted(excluded, key=lambda e: e["availableAt"])
