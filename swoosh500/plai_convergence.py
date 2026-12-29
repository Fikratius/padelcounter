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


def _distances(window, t, deadline, side, *, lookback=0):
    for row in window:
        packet = row["players"]
        if not (
            t - lookback <= row["t"] <= t + WAIT
            and t - lookback <= packet["t"] <= t + WAIT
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


def _rallies(tape):
    """Require a preceding attack and a sustained last track on the other half."""
    for group in bursts(tape.rows):
        last = group[-1]
        t = last.t
        if len(group) < 8 or tape.through(t, t + WAIT)[1:]:
            continue
        ready = tape.release(t + WAIT)
        if ready is None:
            continue
        high = [
            p for p in tape.through(t - 6, t) if p.side != last.side and p.pitch > 10
        ]
        if len(high) >= 4 and max(p.pitch for p in high) >= 18:
            yield high[0].t, t, ready, last.side


def _regroup(samples, t):
    """A previously split pair moves together across the end of play.

    Compare repeated observations, not single frames or player IDs. This
    behavior supports a direction already suggested by the last exchange.
    """
    if len(samples) < 10 or any(b[0] <= a[0] for a, b in pairwise(samples)):
        return False
    for i, (at, _) in enumerate(samples):
        if at < t + 0.8:
            continue
        prior = [d for s, d in samples[:i] if at - 3.6 <= s < at - 1.5]
        now = [d for s, d in samples[: i + 1] if at - 0.6 <= s]
        if (
            len(prior) >= 4
            and len(now) >= 3
            and median(prior) >= 3.25
            and median(now) <= 1.6
        ):
            return True
    return False


def recover(tape, optical):
    candidates = [(q, "deep_drive_partners") for q in _drives(tape)]
    candidates.extend((q, "regroup_after_attack") for q in _rallies(tape))
    if not candidates:
        return
    window = deque()
    with optical.open() as f:
        next(f)
        packets = map(json.loads, f)
        row = next(packets, None)
        seen = set()
        for (start, t, ready, side), kind in sorted(
            candidates, key=lambda item: item[0][1]
        ):
            if t in seen:
                continue
            while row is not None and row["t"] <= t + WAIT:
                if row.get("players") and row["t"] >= t - 3:
                    window.append(row)
                row = next(packets, None)
            while window and window[0]["t"] < t - 3:
                window.popleft()
            regroup = kind == "regroup_after_attack"
            responses = []
            for half in (-side, side):
                samples = list(
                    _distances(window, t, ready, half, lookback=3 if regroup else 0)
                )
                responses.append(_regroup(samples, t) if regroup else _closing(samples))
            if responses == [True, False]:
                seen.add(t)
                yield {
                    "start": start,
                    "t": t,
                    "availableAt": ready,
                    "side": winner(side),
                    "evidence": kind,
                    "confidence": "review",
                    "confirmed": False,
                    "scoreEligible": False,
                }
