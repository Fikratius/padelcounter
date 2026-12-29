"""Provisional outcomes for high returns that disappear above a receiver.

Keep a projected glass strike distinct from a receiver letting a lob go.
The latter is circumstantial and has no contact estimate. Virtual input only.
"""

import json
from itertools import pairwise
from statistics import median

from .plai_phases import bursts
from .plai_rig_exchange import winner
from .plai_wall_review import _hypotheses


def _lift(launch, fall):
    """A deep service bounce, high lift away from the baseline, then a descent."""
    tip = launch[-1]
    if not 1 < fall[0].t - tip.t < 2.4 or not 0.12 < fall[-1].t - fall[0].t < 0.65:
        return False
    recent = [p for p in launch if p.depth > 0 and tip.t - p.t <= 0.35]
    if (
        len(recent) < 4
        or tip.pitch < 25
        or recent[-1].t < tip.t - 0.08
        or recent[0].depth - recent[-1].depth < 0.85
        or recent[-1].height < 3
        or recent[-1].height - recent[0].height < 0.65
        or any(q.pitch < p.pitch - 1 for p, q in pairwise(recent))
    ):
        return False
    # Require both the feed into the hitter's half and a visible floor turn.
    incoming = [p for p in launch if tip.t - 1.4 <= p.t < recent[0].t and p.depth > 0]
    if len(incoming) < 5:
        return False
    bottom = min(incoming, key=lambda p: p.pitch)
    if not (
        bottom.pitch < -1.5
        and bottom.height < 0.75
        and bottom.depth > 4
        and incoming[0].height - bottom.height > 0.4
        and incoming[-1].depth > 6
        and incoming[-1].t > bottom.t + 0.08
        and incoming[-1].pitch > bottom.pitch + 1.5
    ):
        return False
    descent = [p for p in fall if p.depth > 0]
    return (
        len(descent) >= 3
        and min(p.height for p in descent) > 1
        and fall[-1].pitch > 6
        and fall[0].pitch - fall[-1].pitch > 8
        and all(q.pitch <= p.pitch + 1 and q.t - p.t < 0.11 for p, q in pairwise(fall))
    )


def _glass_candidate(launch, fall):
    first, last = fall[0], fall[-1]
    if not (0.08 < first.t - launch[-1].t <= 0.5 and 0.3 < last.t - first.t < 0.85):
        return False
    stereo = [p for p in fall if p.depth > 0]
    return (
        len(stereo) >= 10
        and first.pitch > 20
        and -2.5 < last.pitch < 4
        and stereo[-1].depth > 8
        and stereo[-1].height > 0.3
        and stereo[-1].depth - stereo[0].depth > 4
        and all(q.pitch < p.pitch and q.t - p.t < 0.1 for p, q in pairwise(fall))
        and launch[-1].pitch > 25
    )


def _glass(launch, fall, rays):
    # Only long prefixes reaching the receiving baseline are informative.
    groups = [
        (n, m, paths)
        for n, m, paths in _hypotheses(launch + fall, rays, bridge=True)
        if n >= 6 and fall[n - 1].depth >= 6 and m >= 4
    ]
    if len({n for n, _, _ in groups}) < 2 or len({m for _, m, _ in groups}) < 2:
        return
    hits = [p for _, _, paths in groups for p in paths]
    types, times, heights = zip(*hits, strict=True)
    if (
        set(types) != {"glass_before_floor"}
        or max(times) - min(times) > 0.1
        or max(abs(t - fall[-1].t) for t in times) > 0.15
        or median(heights) < 0.35
    ):
        return
    return median(times), median(heights)


def recover(tape, optical):
    windows = []
    for before, fall in pairwise(bursts(tape.rows)):
        if len(fall) < 5 or fall[0].pitch < 25 or before[-1].side == fall[0].side:
            continue
        launch = [p for p in before if p.t >= before[-1].t - 1.5]
        if len(launch) < 5:
            continue
        last = fall[-1]
        # The end of the observed burst must be fixed by the release time.
        ready = tape.release(last.t + 2.5)
        if ready is None or tape.through(last.t, last.t + 0.45)[1:]:
            continue
        base = {
            "t": last.t,
            "start": launch[0].t,
            "availableAt": ready,
            "side": winner(-last.side),
            "confirmed": False,
            "scoreEligible": False,
            "confidence": "review",
        }
        if _lift(launch, fall) and not tape.through(last.t, last.t + 1.6)[1:]:
            yield {**base, "evidence": "unanswered_high_return"}
        elif _glass_candidate(launch, fall):
            tail = tape.through(last.t, last.t + 1.9)[1:]
            if any(p.side != last.side for p in tail):
                continue
            windows.append((launch, fall, base))
    if not windows:
        return
    wanted = {p.t for launch, fall, _ in windows for p in launch + fall}
    rays = {}
    with optical.open() as stream:
        next(stream)
        for row in map(json.loads, stream):
            if row["t"] in wanted:
                rays[row["t"]] = row["candidates"]
            if len(rays) == len(wanted):
                break
    for launch, fall, base in windows:
        hit = _glass(launch, fall, rays)
        if hit:
            t, h = hit
            yield {
                **base,
                "t": t,
                "evidence": "high_return_back_glass",
                "wallHeightM": h,
            }
