"""Check for a deep, falling ball and a subsequent approach between partners.

Use distances within unordered *observed* pairs. Neither player proximity
alone nor disappearance at the end of a video is a terminal event.
"""

import json
import math
from collections import deque
from itertools import pairwise
from statistics import median

from .plai_phases import bursts
from .plai_rig_exchange import winner

WAIT = 3.2


def _closing(samples):
    if len(samples) < 6 or samples[-1][0] - samples[0][0] < 1:
        return False
    if any(not 0 < b[0] - a[0] <= 0.61 for a, b in pairwise(samples)):
        return False
    early = median(d for t, d in samples[:3])
    late = median(d for t, d in samples[-3:])
    return early >= 2.25 and late < 1.8 and early - late >= 0.8


def _distances(window, t, deadline, side):
    for row in window:
        packet = row["players"]
        if not (
            t <= row["t"] <= t + WAIT
            and t <= packet["t"] <= t + WAIT
            and row["readyAt"] <= deadline
            and packet["readyAt"] <= deadline
        ):
            continue
        pair = [
            p["xy"] for p in packet["players"] if p["observed"] and p["side"] == side
        ]
        if len(pair) == 2:
            yield packet["t"], math.dist(*pair)


def _drives(tape):
    for group in bursts(tape.rows):
        t = group[-1].t
        st = [p for p in group if t - p.t <= 0.4 and p.depth > 0]
        if (
            len(st) < 4
            or t - st[-1].t > 0.1
            or any(b.t - a.t > 0.14 for a, b in pairwise(st))
        ):
            continue
        a, b = st[0], st[-1]
        if not (
            a.pitch <= 18
            and a.height >= 1.2
            and b.height < 1.5
            and b.depth > 6
            and b.depth - a.depth >= 0.5
            and a.height - b.height >= max(0.65, 2 * (b.t - a.t))
        ):
            continue
        ready = tape.release(t + WAIT)
        tail = tape.through(t, t + WAIT)[1:]
        if ready is None or len(tail) > 3 or any(p.pitch > 12 for p in tail):
            continue
        yield group[0].t, t, ready, b.side


def recover(tape, optical):
    window = deque()
    with optical.open() as f:
        next(f)
        packets = map(json.loads, f)
        row = next(packets, None)
        for start, t, ready, side in _drives(tape):
            while row is not None and row["t"] <= t + WAIT:
                if row.get("players") and row["t"] >= t:
                    window.append(row)
                row = next(packets, None)
            while window and window[0]["t"] < t:
                window.popleft()
            if _closing(list(_distances(window, t, ready, -side))) and not _closing(
                list(_distances(window, t, ready, side))
            ):
                yield {
                    "start": start,
                    "t": t,
                    "availableAt": ready,
                    "side": winner(side),
                    "evidence": "deep_drive_partners",
                    "confidence": "review",
                    "confirmed": False,
                    "scoreEligible": False,
                }
