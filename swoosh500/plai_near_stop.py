"""Distinguish a stopped exchange from a ball still in flight.

Virtual journal only. All calls are provisional. Judge the attacking side
from a measured arrival, never from the team due to serve.
"""

import json
from bisect import bisect_right
from itertools import pairwise
from math import hypot

from .plai_phases import bursts
from .plai_rig_exchange import winner

WAIT = 4.0


def _stereo(rows):
    return [p for p in rows if p.depth > 0]


def _pending(tape, q):
    """Select the extended wait on the original release clock."""
    kind = q.get("evidence")
    if kind not in {"quiet_after_exchange", "angular_floor_tail"} or any(
        q.get(k)
        for k in (
            "serve",
            "weakServe",
            "impact",
            "manual",
            "confirmed",
            "scoreEligible",
        )
    ):
        return
    i = bisect_right(tape.ready, q["availableAt"])
    t = q["t"]
    if not i or not t + 1 <= tape.times[i - 1] < t + WAIT:
        return
    groups = list(bursts(tape.through(t - 0.75, tape.times[i - 1])))
    if not groups:
        return
    g = groups[-1]
    if not g[0].t <= t <= g[-1].t <= t + 0.5:
        return
    stereo = _stereo(g)
    if kind == "quiet_after_exchange":
        # The disappearing ball is descending towards the receivers, still
        # above net height, with no visible floor turn.
        if (
            len(stereo) >= 3
            and t - 0.1 <= stereo[-1].t <= t
            and stereo[-1].height > 1.1
            and stereo[-1].depth < 4
            and stereo[-1].depth - stereo[0].depth > 0.5
            and stereo[0].height - stereo[-1].height > 0.2
            and all(
                a.depth < b.depth and a.height > b.height for a, b in pairwise(stereo)
            )
        ):
            return "airborne_arrival", g[-1].side
    elif q.get("early") and q.get("monoTarget"):
        # The angular floor turn has stereo support on both legs of a
        # single deep bounce. A second bounce is not established.
        a = [p for p in stereo if p.t < t]
        b = [p for p in stereo if p.t > t]
        if (
            a
            and len(b) >= 2
            and min(p.depth for p in stereo) > 5
            and max(p.height for p in a) > 2
            and b[0].height < 0.8
            and b[-1].height - b[0].height > 0.15
        ):
            return "deep_first_turn", g[-1].side


def _renewed(group, kind, side):
    pins = _stereo(group)
    if kind == "airborne_arrival":
        # A fresh high flight back to this half, not a low hand-off.
        return (
            group[0].side == side
            and len(pins) >= 5
            and group[0].pitch > 20
            and pins[0].height > 2
            and pins[-1].height < 1.2
            and pins[-1].depth - pins[0].depth > 1.5
            and pins[-1].t - pins[0].t > 0.2
        )
    if group[0].side == side or len(pins) < 2:
        return False
    # Opposite half sees the bouncing reply and another rising drive.
    low = min(group, key=lambda p: p.pitch)
    return (
        low.pitch < -8
        and low.t - group[0].t > 0.1
        and group[-1].pitch > 10
        and group[-1].t - low.t > 0.3
        and abs(low.az - group[-1].az) > 10
        and any(
            low.t < a.t < b.t and b.t - a.t < 0.1 and a.depth - b.depth > 0.4
            for a, b in pairwise(pins)
        )
    )


def filter_replies(tape, calls, removed):
    """Extend both successful and rejected calls. Never retract a published point."""
    pending, rejected = [], list(removed)
    for event in calls:
        needs = _pending(tape, event)
        if needs:
            kind, side = needs
            stop = event["t"] + WAIT
            at = tape.release(stop)
            changed = dict(
                event,
                initialDeadline=event["availableAt"],
                availableAt=tape.ready[-1] if at is None else at,
            )
            if at is None:
                rejected.append(
                    dict(
                        changed,
                        reason="airborne_uncertain",
                        check="incomplete_reply_window",
                    )
                )
                continue
            later = tape.through(event["t"] + 0.5, stop)
            if any(_renewed(g, kind, side) for g in bursts(later)):
                rejected.append(dict(changed, reason="rally_continues", check=kind))
                continue
            event = changed
        pending.append((event["availableAt"], needs is not None, event))
    kept = []
    for at, _, event in sorted(pending, key=lambda q: q[:2]):
        if kept and (at <= kept[-1]["availableAt"] or event["t"] <= kept[-1]["t"]):
            rejected.append(dict(event, reason="same_exchange"))
        else:
            kept.append(event)
    return kept, sorted(rejected, key=lambda q: q["availableAt"])


RESET_WAIT = 3.0


def _short(a, b, c):
    # Diagonal delivery and a falling oblique attempt back towards the
    # post. Monocular tail is not enough to certify contact with the net.
    if (
        a[-1].side == b[0].side
        or b[-1].side != c[0].side
        or b[0].t - a[-1].t > 0.3
        or not 0.36 < c[0].t - b[-1].t < 1
        or len(c) < 3
        or _stereo(c)
    ):
        return
    left = _stereo([p for p in a if p.t >= a[-1].t - 0.5])
    right = _stereo(b)
    if len(left) < 5 or len(right) < 5:
        return
    i, j = left[0], left[-1]
    k, m = right[0], right[-1]
    if (
        i.depth > 4
        and j.depth < 2
        and k.depth < 3
        and 3 < m.depth < 6.6
        and j.height > 0.9
        and m.height < 0.4
        and k.height - m.height > 0.4
        and i.lateral * m.lateral < 0
        and j.depth + k.depth < 40 * (k.t - j.t)
        and abs(c[0].az) > 40
        and c[0].az * m.lateral > 0
        and abs(c[-1].az) - abs(c[0].az) > 5
        and c[0].pitch - c[-1].pitch > 3
        and c[0].pitch > 15
        and all(
            x.az * y.az > 0
            and abs(x.az) < abs(y.az)
            and x.pitch > y.pitch
            and y.t - x.t < 0.1
            for x, y in pairwise(c)
        )
    ):
        return i, m


def _deep(a, b):
    # Low bounce out to the corner after a volley close to a post.
    if (
        len(a) < 3
        or len(b) < 12
        or a[-1].side == b[0].side
        or b[0].t - a[-1].t > 0.35
        or a[-1].pitch < 20
        or abs(a[-1].az) < 45
        or a[-1].az * b[0].az <= 0
        or abs(b[0].az) - abs(b[-1].az) < 25
    ):
        return
    pins = _stereo(b)
    if len(pins) < 5:
        return
    turn = min(b, key=lambda p: p.pitch)
    if (
        turn.pitch < -4
        and b[-1].pitch - turn.pitch > 3
        and pins[0].t > turn.t
        and pins[-1].depth > 8
        and pins[-1].depth - pins[0].depth > 1.5
        and all(
            p.depth > 5
            and p.height < 0.7
            and abs(p.lateral) > 3
            and p.lateral * b[0].az > 0
            for p in pins
        )
    ):
        return pins[0], pins[-1]


def _reset(tape, tip, deep):
    """Keep any disconnected cross-court feed separate from the winning flight."""
    stop = tip.t + RESET_WAIT
    at = tape.release(stop)
    if at is None:
        return
    groups = list(bursts(tape.through(tip.t, stop)[1:]))
    if not groups or groups[0][0].t - tip.t < 0.36:
        return
    if deep and groups[0][0].side == tip.side:
        # Reject a continuous reply. Allow an angular discontinuity followed
        # by a slow, low feed that starts near the middle of the net.
        jump = groups.pop(0)
        if (
            _stereo(jump)
            or not any(
                abs(y.az - x.az) > 30 and y.t - x.t < 0.05 for x, y in pairwise(jump)
            )
            or not groups
        ):
            return
        feed = groups.pop(0)
        pins = _stereo(feed)
        if (
            feed[0].side == tip.side
            or len(pins) < 5
            or max(abs(p.pitch) for p in feed) > 13
            or not (
                pins[0].depth < 2
                and abs(pins[0].lateral) < 1
                and max(p.depth for p in pins) < 4
                and 0 < pins[-1].depth - pins[0].depth < 8 * (pins[-1].t - pins[0].t)
            )
        ):
            return
    if len(groups) < 2 or any(
        p.side == tip.side
        or abs(p.pitch) > 10
        or abs(p.az) > 15
        or p.depth < 5
        or p.height > 1.5
        for g in groups
        for p in g
    ):
        return
    pins = [_stereo(g) for g in groups]
    if any(len(g) < 2 for g in pins):
        return
    return at, pins


def _players(optical, start, stop, at):
    with optical.open() as stream:
        next(stream)
        for row in map(json.loads, stream):
            if row["t"] > stop or row["readyAt"] > at:
                break
            pack = row.get("players")
            if pack and start <= pack["t"] <= stop and pack["readyAt"] <= at:
                yield pack["t"], [p for p in pack["players"] if p["observed"]]


def _distances(rows, p):
    for t, players in rows:
        if abs(t - p.t) <= 0.11:
            yield (
                t,
                [
                    hypot(x - 5 - p.lateral, y - 10 - p.side * p.depth)
                    for v in players
                    if v["side"] == p.side
                    for x, y in [v["xy"]]
                ],
            )


def _near(rows, p):
    return any(min(dist, default=10) < 1.5 for _, dist in _distances(rows, p))


def _support(rows, first, last, pickups, deep):
    if deep:
        # Both measured defenders out of reach, on two distinct frames.
        times = set()
        for p in (first, last):
            frames = list(_distances(rows, p))
            if not frames or any(len(ds) != 2 or min(ds) < 1.8 for _, ds in frames):
                return False
            times.update(t for t, _ in frames)
        if len(times) < 2:
            return False
    elif not (_near(rows, first) and _near(rows, last)):
        return False
    # At least two separate sequences co-located with a player at the
    # opposite baseline, inconsistent with following the winning flight.
    return pickups[-1][0].t - pickups[0][-1].t > 0.35 and all(
        any(_near(rows, p) for p in g) for g in pickups
    )


def recover(tape, optical):
    groups = list(bursts(tape.rows))
    for a, b, c in zip(groups, groups[1:], groups[2:]):
        for deep in (False, True):
            pair = _deep(a, b) if deep else _short(a, b, c)
            if not pair:
                continue
            tip = b[-1] if deep else c[-1]
            reset = _reset(tape, tip, deep)
            if not reset:
                continue
            at, pickups = reset
            first, last = pair
            rows = list(_players(optical, first.t - 0.12, tip.t + RESET_WAIT, at))
            if _support(rows, first, last, pickups, deep):
                yield {
                    "start": a[0].t,
                    "t": tip.t,
                    "availableAt": at,
                    "side": winner(tip.side),
                    "evidence": "deep_unreached_reset"
                    if deep
                    else "short_return_reset",
                    "confirmed": False,
                    "scoreEligible": False,
                    "confidence": "review",
                }
