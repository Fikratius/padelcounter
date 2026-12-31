"""Extra provisional endings from the quartet's delayed metric stream.

An inactive interval never awards a point by itself. A measured return
towards the same half can contradict an apparent winner. These proposals
do not assert an observed glass, racket or net contact.
"""

import math
from itertools import groupby
from statistics import median

from .plai_metric_contacts import FPS, xyz
from .plai_rig_exchange import winner


def _legs(tracks):
    """Collapse overlapping lenses. Break the track on ambiguity or a jump."""
    run = []
    for i in sorted({i for track in tracks.values() for i in track}):
        pts = [lens[i] for lens in tracks.values() if i in lens]
        q = pts[0]
        if len(pts) > 1:
            if (
                len(pts) != 2
                or q["side"] != pts[1]["side"]
                or math.dist(xyz(q), xyz(pts[1])) > 1
            ):
                if run:
                    yield run
                    run = []
                continue
            q = dict(q)
            for key in ("depth", "height", "lateral"):
                q[key] = (q[key] + pts[1][key]) / 2
        if run:
            p = run[-1]
            dt = q["t"] - p["t"]
            if (
                q["side"] != p["side"]
                or dt > 0.075
                or math.dist(xyz(q), xyz(p)) > 36 * dt + 0.16
            ):
                yield run
                run = []
        run.append(q)
    if run:
        yield run


def _velocity(rows, key):
    last = rows[-1]
    return median((last[key] - p[key]) / (last["t"] - p["t"]) for p in rows[:-1])


def _cross(a, b):
    """Require matching normal and lateral speed across the net blind strip."""
    p, q = a[-1], b[0]
    dt = q["t"] - p["t"]
    if p["side"] == q["side"] or not 0 < dt <= 0.45 or max(p["depth"], q["depth"]) > 3:
        return False
    speed = (p["depth"] + q["depth"]) / dt
    tangent = (q["lateral"] - p["lateral"]) / dt
    if not 4.5 <= speed <= 38 or min(p["height"], q["height"]) < 0.88:
        return False
    inc, out = a[-4:], b[:4][::-1]
    if not all(
        0.6 * speed < v < 1.6 * speed
        for v in (-_velocity(inc, "depth"), _velocity(out, "depth"))
    ):
        return False
    if any(abs(_velocity(z, "lateral") - tangent) > 3.5 for z in (inc, out)):
        return False
    # Short receiving clips need a well-resolved drive. Slower shots require
    # a long arc and a measured descent on the other side.
    fast = (
        speed >= 15
        and b[-1]["depth"] - q["depth"] > 1
        and b[-1]["height"] < q["height"]
    )
    arc = (
        len(b) >= 15
        and b[-1]["depth"] - q["depth"] > 2.5
        and max(p["height"] for p in b) - b[-1]["height"] > 0.45
    )
    return (fast or arc) and abs(
        _velocity(inc, "height") - _velocity(out, "height") - 9.81 * dt
    ) < (6 if fast else 9)


def _deep(leg, back):
    """Descending towards glass above the floor, then a measured reversal."""
    p = leg[-1]
    t = p["t"]
    if (
        len(leg) < 5
        or p["depth"] < 8.75
        or p["height"] < 0.8
        or max(q["height"] for q in leg) < 2
        or p["depth"] - leg[0]["depth"] < 1.6
    ):
        return False
    last = leg[-6:]
    vx = _velocity(last, "depth")
    vy = _velocity(last, "lateral")
    vz = median(
        (p["height"] - q["height"]) / (t - q["t"]) - 4.905 * (t - q["t"])
        for q in last[:-1]
    )
    if not 5 < vx < 35 or vz > -2:
        return False
    dt = max(0, (10 - 0.0325 - p["depth"]) / vx)
    if dt > 0.16 or not 0.20 < p["height"] + vz * dt - 4.905 * dt * dt < 2.95:
        return False
    if len(back) < 5 or back[0]["t"] - t > 0.5 or back[0]["side"] != p["side"]:
        return False
    return (
        back[0]["depth"] >= 8
        and back[0]["depth"] - back[-1]["depth"] >= 0.65
        and all(
            abs(q["lateral"] - p["lateral"] - vy * (q["t"] - t)) <= 0.7 for q in back
        )
    )


def _mesh(e, after):
    """Approach, speed loss, reversal and a lingering low ball on one half."""
    s = e["side"]
    incoming, outgoing = -s * e["before"][0], s * e["after"][0]
    if not (
        abs(e["position"][0]) < 1.2
        and e["position"][2] < 1.25
        and incoming > 4
        and 0 < outgoing < 0.6 * incoming
    ):
        return False
    return (
        len({q["t"] for q in after}) >= 6
        and all(
            q["side"] == s and q["depth"] < 3.5 and q["height"] < 1.10 for q in after
        )
        and min(q["height"] for q in after) < 0.8
    )


def _tail(tracks, t):
    for track in tracks.values():
        for i in range(math.ceil((t + 0.1) * FPS), math.floor((t + 3) * FPS) + 1):
            if i in track:
                yield track[i]


def _proposal(t, at, before, losing_side, evidence):
    return {
        "t": t,
        "availableAt": at,
        "side": winner(losing_side),
        "evidence": evidence,
        "start": before[0].t,
        "metricEnding": True,
        "scoreEligible": False,
        "confirmed": False,
        "confidence": "review",
    }


def end_proposals(tape, tracks, contacts, latched):
    """Use only the 30 Hz validated tracks from plai_metric_contacts.extract.

    The metric delay is 0.30 s. Releasing at capture t+3.2 plus the 0.20 s
    optical delay covers all metric samples through t+3.0, including the
    two samples required to establish the end of a leg. Never flush at EOF.
    """
    legs = [leg for leg in _legs(tracks) if len(leg) >= 3]
    for j, leg in enumerate(legs):
        p = leg[-1]
        t, side = p["t"], p["side"]
        at = tape.release(t + 3.2)
        if at is None or at < latched:
            continue
        crossed = j > 0 and _cross(legs[j - 1], leg)
        if p["depth"] < 8.75 and not crossed:
            continue
        before = tape.through(t - 5, t)
        after = tape.through(t + 0.05, t + 3)
        if (
            any(q.side != side for q in after)
            or sum(q.side != side for q in before) < 5
        ):
            continue
        later = list(_tail(tracks, t))
        if any(q["side"] != side or q["readyAt"] > at for q in later):
            continue
        if (
            p["depth"] >= 8.75
            and j + 1 < len(legs)
            and all(q.pitch < 15 for q in after)
        ):
            back = [q for q in legs[j + 1] if q["t"] <= t + 0.65]
            # An apparent glass-first lob loses for the striking side.
            if _deep(leg, back) and not any(
                e["surface"] == "floor"
                and e["side"] == side
                and t - 1.5 < e["t"] < t
                and e["availableAt"] <= at
                for e in contacts
            ):
                yield _proposal(t, at, before, -side, "deep_no_reply")
                continue
        if crossed and len(after) <= 12 and all(q["height"] <= 2 for q in later):
            seq = (
                r[0]["side"]
                for r in legs[max(0, j - 40) : j + 1]
                if r[0]["t"] > t - 6 and len(r) >= 4
            )
            if sum(1 for _ in groupby(seq)) >= 3:
                yield _proposal(t, at, before, side, "unanswered_crossing")
    for e in contacts:
        if e["surface"] != "possible_stroke":
            continue
        t, s = e["t"], e["side"]
        at = tape.release(t + 3.2)
        if at is None or at < max(latched, e["availableAt"]):
            continue
        before = tape.through(t - 5, t - 0.1)
        after = tape.through(t + 0.1, t + 3)
        if (
            sum(q.side != s for q in before) < 3
            or len(before) < 18
            or any(q.side != s or q.pitch > 12 for q in after)
        ):
            continue
        later = list(_tail(tracks, t))
        if all(q["readyAt"] <= at for q in later) and _mesh(e, later):
            yield _proposal(t, at, before, s, "low_blocked_return")
