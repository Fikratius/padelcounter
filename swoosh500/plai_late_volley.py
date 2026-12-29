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


def _high_return(tape, event):
    """A rising exit followed by a descending stereo reply contradicts quiet."""
    if event.get("evidence") != "quiet_after_exchange" or any(
        event.get(k)
        for k in (
            "manual",
            "confirmed",
            "scoreEligible",
            "impact",
            "serve",
            "weakServe",
        )
    ):
        return
    t = event["t"]
    n = bisect_right(tape.ready, event["availableAt"])
    if not n or not t + 1 <= tape.times[n - 1] < t + 4:
        return
    up = tape.through(t - 0.25, t)[-4:]
    if (
        len(up) < 4
        or up[-1].t < t - 0.05
        or up[-1].pitch < 30
        or up[-1].pitch - up[0].pitch < 10
        or any(
            a.side != b.side or a.pitch >= b.pitch or b.t - a.t > 0.07
            for a, b in pairwise(up)
        )
    ):
        return
    side = up[-1].side
    late = [p for p in tape.through(t, tape.times[n - 1]) if p.t > t]
    if any(p.side != side for p in late):
        return
    for a, b in pairwise(late):
        if (
            a.t - t > 0.5
            and b.t - a.t < 0.1
            and a.depth > 0
            and b.depth - a.depth > 3 * (b.t - a.t)
            and a.height > b.height > 1.2
            and a.pitch > b.pitch > 5
            and abs(b.az - a.az) < 10
        ):
            return b


def _ground_trace(tape, reply, end):
    """A steep downwards view bounds range even without a second camera.

    At 25 degrees below horizontal, the horizontal range above
    the floor is at most 1.7 m for a 0.76 m lens. Require lateral motion there, then quiet.
    The observation time is provisional, not the inferred time of impact.
    """
    later = [p for p in tape.through(reply.t, end) if p.t > reply.t]
    groups = [g for g in bursts(later) if len(g) >= 3]
    if len(groups) != 1 or any(p.side != reply.side or p.pitch > 5 for p in later):
        return
    low = groups[0]
    if (
        not 0.25 <= low[0].t - reply.t <= 1.5
        or end - low[-1].t < 0.8
        or low[-1].t - low[0].t < 0.08
        or len(low) < 4
        or max(p.pitch for p in low) > -25
        or any(p.depth > 2 for p in low)
        or abs(low[-1].az - low[0].az) < 6
    ):
        return
    direction = low[-1].az - low[0].az
    if all(
        b.t - a.t <= 0.08 and (b.az - a.az) * direction > 0 for a, b in pairwise(low)
    ):
        return low[0].t


def filter_volley(tape, calls, removed):
    """Delay both outcomes. A truncated observation window never awards a point."""
    pending, rejected = [], list(removed)
    for event in calls:
        reply = _high_return(tape, event)
        if reply is not None:
            end = event["t"] + 4
            at = tape.release(end)
            when = _ground_trace(tape, reply, end) if at is not None else None
            late = dict(
                event,
                initialDeadline=event["availableAt"],
                availableAt=tape.ready[-1] if at is None else at,
            )
            if when is None:
                rejected.append(
                    dict(late, reason="rally_continues", check="late_descending_reply")
                )
            else:
                pending.append(
                    (
                        at,
                        True,
                        dict(
                            late,
                            t=when,
                            initialEnd=event["t"],
                            evidence="low_trace_after_reply",
                        ),
                    )
                )
            continue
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
