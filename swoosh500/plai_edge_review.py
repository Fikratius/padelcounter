"""Provisional four-lens review of an interrupted flight at the court edge.

Use stereo for coarse range support only. A low trace at the edge of a
single lens is weak evidence of a crossing. A brief gap before a deep low
return is compatible with an out lob, never proof of glass contact.
"""

from bisect import bisect_right
from itertools import pairwise

from .plai_phases import bursts
from .plai_rig_exchange import winner


def _post(approach, tail):
    """A drive sweeps towards a post, followed by a low angular stall."""
    last = approach[-1]
    return (
        0 < tail[0].t - last.t < 0.9
        and abs(last.az) >= 50
        and abs(last.az) - abs(approach[0].az) > 15
        and last.pitch > 10
        and all(
            p.az * last.az > 0 and abs(p.az) > 60 and p.pitch < 7 and not (p.depth > 0)
            for p in tail
        )
        and max(p.az for p in tail) - min(p.az for p in tail) < 10
    )


def _lob(group):
    """Look for a deep descending arc, a blind interval, then a low return."""
    for i, p in enumerate(group[:-6]):
        if not (p.depth > 5 and p.height > 2 and p.pitch > 10):
            continue
        high = [
            v for v in group[i:] if v.t - p.t <= 0.3 and v.height > 2 and v.depth > 5
        ]
        if (
            len(high) < 2
            or max(v.depth for v in high) < 6
            or high[-1].pitch >= p.pitch - 1
        ):
            continue
        # A visible floor-first bounce supersedes the missing-contact guess.
        transition = [v for v in group[i:] if v.t - p.t < 1.15]
        if any(v.height < 0.45 and v.depth < 9 for v in transition if v.t - p.t < 0.45):
            continue
        if not any(
            b.t - a.t >= 0.18 and a.pitch > 0 and b.pitch < 5
            for a, b in pairwise(transition)
        ):
            continue
        low = [v for v in group[i:] if v.t - p.t >= 0.4]
        stereo = [v for v in low if v.depth > 0]
        if (
            len(low) >= 6
            and len(stereo) >= 2
            and min(v.depth for v in stereo) > 4
            and max(v.pitch for v in low) < 8
            and min(v.pitch for v in low) < 0
            and max(abs(v.az - p.az) for v in low) < 15
        ):
            return True
    return False


def _guess(groups):
    a, b = groups[-2:]
    if _post(a, b):
        if a[0].side != b[0].side and max(p.pitch for p in b) < 0:
            return a[0].side, "post_low_switch"
        if (
            a[0].side == b[0].side
            and len(groups) >= 3
            and groups[-3][0].side != a[0].side
        ):
            return a[0].side, "post_low_stop"
    if a[0].side == b[0].side and len(groups) >= 3 and b[0].t - a[-1].t < 1.2:
        a, b = groups[-3], a + b
    if a[0].side != b[0].side and a[-1].pitch > 18 and b[0].t - a[-1].t < 2 and _lob(b):
        return a[0].side, "deep_lob_fall"


def _review(tape, event):
    if (
        event.get("evidence")
        not in {"lost_flight", "low_after_return", "interrupted_return"}
        or "start" not in event
        or any(
            event.get(k)
            for k in (
                "confirmed",
                "scoreEligible",
                "impact",
                "serve",
                "weakServe",
                "manual",
            )
        )
    ):
        return event
    t = event["t"]
    n = bisect_right(tape.ready, event["availableAt"])
    if not n or tape.times[n - 1] < t + 1.5:
        return event
    deadline = tape.times[n - 1]
    rows = tape.through(max(t - 5, event["start"]), deadline)
    groups = [a for a in bursts(rows) if len(a) >= 4]
    for j, b in enumerate(groups[1:], 1):
        end = b[-1].t
        if not (t - 2 <= end <= t + 3 and end <= deadline - 1.5):
            continue
        # Ignore a subsequent loose roll, but veto a resumed exchange.
        if any(
            c[0].t - end < 1.8
            and (c[0].side != b[0].side or max(p.pitch for p in c) > 5)
            for c in groups[j + 1 :]
        ):
            continue
        hit = _guess(groups[: j + 1])
        if not hit:
            continue
        half, reason = hit
        if event["side"] != winner(-half):
            continue
        # A delayed player stop may reveal a post after the original call's
        # contact estimate. Never advance the publication clock. For a lob,
        # date the finish to the falling ball instead of a later pickup.
        finish = min(t, end) if reason == "deep_lob_fall" else t
        return dict(
            event,
            t=finish,
            end=finish,
            priorT=t,
            priorEvidence=event["evidence"],
            side=winner(half),
            evidence=reason,
            edgeTailAt=end,
            confirmed=False,
            confidence="review",
            scoreEligible=False,
        )
    return event


def recheck(tape, calls):
    kept = []
    for event in calls:
        reviewed = _review(tape, event)
        if kept and reviewed["t"] - kept[-1]["t"] < 4:
            reviewed = event
        kept.append(reviewed)
    return kept


def recover(tape):
    """Wide descent followed by a detached low roll towards the centre.

    Require a prior exchange across both halves. A serve into the side
    fence or an uninterrupted legal rebound can otherwise look similar.
    """
    for a in bursts(tape.rows):
        x, y = a[0], a[-1]
        if not (
            0.8 < y.t - x.t < 2
            and len(a) >= 14
            and abs(x.az) > 30
            and abs(x.az) - abs(y.az) > 12
            and x.pitch > 7
            and min(p.pitch for p in a) < 0
            and y.pitch < 4
        ):
            continue
        stereo = [p for p in a if p.depth > 0]
        if len(stereo) < 5 or not any(
            abs(p.lateral) > 3.5 and p.depth > 5 for p in stereo
        ):
            continue
        past = tape.through(x.t - 4, x.t)[:-1]
        if (
            len(past) < 14
            or sum(p.side != x.side for p in past) < 5
            or sum(p.side == x.side and p.pitch > 10 for p in past) < 4
            or max(p.pitch for p in past) < 20
        ):
            continue
        deadline = y.t + 2.8
        at = tape.release(deadline)
        if at is None:
            continue
        after = [g for g in bursts(tape.through(y.t, deadline)[1:]) if len(g) >= 3]
        if (
            not after
            or after[0][0].t - y.t >= 1.5
            or abs(after[0][0].az) >= abs(y.az)
            or any(g[0].side != x.side or max(p.pitch for p in g) > 5 for g in after)
        ):
            continue
        yield {
            "t": y.t,
            "start": past[0].t,
            "availableAt": at,
            "side": winner(-x.side),
            "evidence": "side_retreat",
            "confirmed": False,
            "confidence": "review",
            "scoreEligible": False,
        }


def detached_pickup(tape, players, event):
    """Veto a new torso-level track disconnected from the preceding low ball.

    The optical journal reports observed feet in court metres. Require two
    separate sightings of a player at the new track and a jump across the
    field of view. This cannot determine which team won the earlier rally.
    """
    from bisect import bisect_left
    from math import hypot

    if event.get("evidence") != "lost_flight" or any(
        event.get(key)
        for key in (
            "confirmed",
            "scoreEligible",
            "impact",
            "serve",
            "weakServe",
            "manual",
        )
    ):
        return False
    t = event["t"]
    ready = event["availableAt"]
    limit = bisect_right(tape.ready, ready)
    if not limit or tape.times[limit - 1] < t:
        return False
    rows = tape.through(max(t - 1.5, event.get("start", t)), t)
    if len(rows) < 10 or t - rows[-1].t > 0.05:
        return False
    side = rows[-1].side
    i = len(rows) - 1
    while i and rows[i - 1].side == side and rows[i].t - rows[i - 1].t < 0.1:
        i -= 1
    tail = rows[i:]
    if (
        i < 4
        or len(tail) < 6
        or tail[-1].t - tail[0].t < 0.17
        or not 0.12 < tail[0].t - rows[i - 1].t < 0.45
        or abs(tail[0].az - rows[i - 1].az) < 40
        or any(q.side != side or q.pitch > 3 for q in rows[i - 4 : i])
        or any(b.t - a.t > 0.1 for a, b in pairwise(rows[i - 4 : i]))
        or any(not (p.depth > 0 and 1 < p.height < 1.95) for p in tail)
        or max(p.height for p in tail) - min(p.height for p in tail) > 0.16
        or max(p.depth for p in tail) - min(p.depth for p in tail) > 0.8
    ):
        return False
    first = bisect_left(players, tail[0].t - 0.08, key=lambda q: q["t"])
    last = bisect_right(players, t + 0.08, key=lambda q: q["t"])
    sightings = []
    for packet in players[first:last]:
        if packet["readyAt"] > ready:
            continue
        q = min(tail, key=lambda p: abs(p.t - packet["t"]))
        if abs(q.t - packet["t"]) > 0.08:
            continue
        if any(
            p["observed"]
            and p["side"] == side
            and hypot(p["xy"][0] - 5 - q.lateral, p["xy"][1] - 10 - side * q.depth)
            < 1.0
            for p in packet["players"]
        ):
            sightings.append(packet["t"])
    return len(sightings) >= 2 and sightings[-1] - sightings[0] >= 0.15
