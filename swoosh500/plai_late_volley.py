"""Hold a provisional midcourt disappearance for a possible overhead reply."""

from bisect import bisect_right
from itertools import pairwise

from .plai_phases import bursts

WAIT = 2.8


def _arrival(tape, event):
    """Choose the extra wait using only packets available at the first deadline."""
    if (
        event.get("evidence") != "lost_flight"
        or not event.get("early")
        or any(
            event.get(k)
            for k in (
                "manual",
                "confirmed",
                "scoreEligible",
                "impact",
                "serve",
                "weakServe",
            )
        )
    ):
        return
    n = bisect_right(tape.ready, event["availableAt"])
    t = event["t"]
    if not n or not t + 1 <= tape.times[n - 1] < t + WAIT:
        return
    groups = list(bursts(tape.through(t - 1.5, tape.times[n - 1])))
    if len(groups) < 2:
        return
    launch, incoming = groups[-2:]
    tip = incoming[-1]
    if (
        not t - 0.05 <= tip.t <= t
        or len(launch) < 4
        or len(incoming) < 7
        or launch[-1].side == tip.side
        or incoming[0].t - launch[-1].t > 0.5
        or min(launch[-1].pitch, incoming[0].pitch) < 10
        or not -5 < tip.pitch < 3
    ):
        return
    stereo = [p for p in incoming if p.depth > 0]
    if (
        len(stereo) >= 3
        and tip.t - stereo[-1].t < 0.1
        and 3 < stereo[-1].depth < 6
        and 0.5 < stereo[-1].height < 1.3
        and stereo[-1].depth - stereo[0].depth > 0.7
        and all(a.depth < b.depth and a.height > b.height for a, b in pairwise(stereo))
    ):
        return tip.side, tape.times[n - 1]


def _overhead(rows, side):
    """A high approach to the net and a moving elevated trace across it."""
    for a, b in pairwise(bursts(rows)):
        if (
            a[0].side == side
            or b[0].side != side
            or b[0].t - a[-1].t > 0.7
            or len(b) < 5
            or min(p.pitch for p in b[:5]) < 15
            or max(p.az for p in b) - min(p.az for p in b) < 4
        ):
            continue
        high = [p for p in a if p.depth > 0 and p.height > 1.8 and p.pitch > 15]
        if any(u.depth - v.depth > 0.5 and v.t - u.t < 0.12 for u, v in pairwise(high)):
            return True
    return False


def filter_volley(tape, calls, removed):
    """Delay both outcomes. A truncated observation window never awards a point."""
    pending, rejected = [], list(removed)
    for event in calls:
        candidate = _arrival(tape, event)
        if candidate:
            side, through = candidate
            stop = event["t"] + WAIT
            release = tape.release(stop)
            if release is None:
                # Audit only. EOF cannot trigger a point or a phase transition.
                rejected.append(
                    dict(
                        event,
                        reason="airborne_uncertain",
                        check="incomplete_volley_window",
                        initialDeadline=event["availableAt"],
                        availableAt=tape.ready[-1],
                    )
                )
                continue
            event = dict(
                event, initialDeadline=event["availableAt"], availableAt=release
            )
            later = [p for p in tape.through(through, stop) if p.t > through]
            if _overhead(later, side):
                rejected.append(
                    dict(event, reason="rally_continues", check="delayed_overhead")
                )
                continue
        pending.append((event["availableAt"], candidate is not None, event))
    # Resolve on the publication clock. A delayed decision cannot cancel an
    # earlier release. Prefer the unmodified decision on an exact tie.
    kept = []
    for at, _, event in sorted(pending, key=lambda item: item[:2]):
        if kept and (at <= kept[-1]["availableAt"] or event["t"] <= kept[-1]["t"]):
            rejected.append(dict(event, reason="same_exchange"))
        else:
            kept.append(event)
    return kept, sorted(rejected, key=lambda q: q["availableAt"])
