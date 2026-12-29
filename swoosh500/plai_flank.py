"""Provisional wide finish when stereo fails at the edge of a virtual lens.

A wide monocular arc identifies a flank but cannot establish net crossing,
the landing half, or contact with a surface. Require a prior exchange, a
deep defender moving out to that flank and staying there, both opponents
holding forward positions, and an observed interval without a live reply.
Only observed positions from the same released four-camera packets count.
"""

import json
from collections import deque
from itertools import pairwise
from statistics import median

from .plai_phases import bursts
from .plai_rig_exchange import winner

WAIT = 3.2


def _traces(tape):
    for group in bursts(tape.rows):
        first, last = group[0], group[-1]
        if len(group) < 6 or abs(first.az) < 50:
            continue
        sign = 1 if first.az > 0 else -1
        if (
            any(p.depth > 0 or sign * p.az < 30 for p in group)
            or abs(first.az) - min(abs(p.az) for p in group) < 10
            or max(p.pitch for p in group) < 10
        ):
            continue
        prior = tape.through(first.t - 6, first.t)[:-1]
        if sum(p.depth > 0 for p in prior) < 5:
            continue
        arcs = [
            g for g in bursts(prior) if len(g) >= 4 and max(p.pitch for p in g) > 15
        ]
        if len({g[0].side for g in arcs}) != 2:
            continue
        t = last.t
        at = tape.release(t + WAIT)
        if at is None:
            continue
        # Short unpaired glints near a post may survive. A stereo sighting
        # or a sustained track anywhere requires the normal reply review.
        tail = tape.through(t, t + WAIT)[1:]
        if any(len(g) >= 5 for g in bursts(tail)) or any(p.depth > 0 for p in tail):
            continue
        yield arcs[0][0].t, t, at, sign


def _pursuit(samples):
    """Find the first arrival at the outer 1.5 m, supported by a later stop."""
    prior = [s for s in samples if -1 <= s[0] < -0.2]
    chase = [s for s in samples if -0.2 <= s[0] < 1]
    hold = [s for s in samples if 1 <= s[0] <= 2.4]
    if len(prior) < 3 or len(chase) < 3 or len(hold) < 5:
        return
    # An abrupt change of player assignment is not a sprint.
    if any(
        not 0 < b[0] - a[0] <= 0.6 or abs(b[1] - a[1]) > 6 * (b[0] - a[0]) + 0.4
        for a, b in pairwise(prior + chase + hold)
    ):
        return
    before = median(r[1] for r in prior)
    after = median(r[1] for r in hold)
    if (
        after - before > 1.5
        and after > 3.5
        and before < median(r[1] for r in chase) < after
        and all(r[1] >= 3 and r[2] >= 4 and r[3] >= 3.5 for r in hold)
    ):
        return next(r[0] for r in chase + hold if r[0] >= 0 and r[1] >= 3.5)


def _sides(window, t, at, sign):
    samples = {1: [], -1: []}
    for row in window:
        packet = row["players"]
        if (
            row["readyAt"] > at
            or packet["readyAt"] > at
            or not t - 1 <= packet["t"] <= t + WAIT
        ):
            continue
        for side in (1, -1):
            pair = [
                (sign * (p["xy"][0] - 5), abs(p["xy"][1] - 10))
                for p in packet["players"]
                if p["observed"] and p["side"] == side
            ]
            if len(pair) == 2:
                (x, z), (other, depth) = sorted(pair, reverse=True)
                samples[side].append((packet["t"] - t, x, z, x - other, max(z, depth)))
    for side, track in samples.items():
        arrival = _pursuit(track)
        if arrival is None:
            continue
        forward = {s[0] for s in samples[-side] if 0.5 <= s[0] <= 2.5 and s[4] < 4.5}
        if len(forward) >= 3 and max(forward) - min(forward) >= 0.35:
            yield side, t + arrival


def recover(tape, optical):
    traces = list(_traces(tape))
    if not traces:
        return
    window = deque()
    with optical.open() as stream:
        next(stream)
        rows = map(json.loads, stream)
        row = next(rows, None)
        for start, t, at, sign in traces:
            while row is not None and row["t"] <= t + WAIT:
                if row.get("players") and row["t"] >= t - 1:
                    window.append(row)
                row = next(rows, None)
            while window and window[0]["t"] < t - 1:
                window.popleft()
            sides = list(_sides(window, t, at, sign))
            if len(sides) == 1:
                side, end = sides[0]
                yield {
                    "start": start,
                    "t": end,
                    "availableAt": at,
                    "side": winner(side),
                    "evidence": "flank_pursuit",
                    "confidence": "review",
                    "scoreEligible": False,
                    "confirmed": False,
                }
