"""Revisit only provisional losses contradicted by a short phase window.

All times are seconds on the virtual quartet clock. Positions are metres
from the net and court centre. No review or simulator truth is used.
"""

import itertools
import math
from bisect import bisect_left

from .plai_metric_contacts import xyz
from .plai_metric_review import _runs, floor_pair
from .plai_phases import smaller_half
from .plai_rig_exchange import winner


def _pairs(poses, side, start, stop, at):
    """Yield distinct, released 5 Hz observations of the two teammates."""
    first = bisect_left(poses, start, key=lambda r: r["t"])
    previous = -math.inf
    for i in range(first, len(poses)):
        row = poses[i]
        if row["t"] > stop:
            break
        packet = row["players"]
        stamp = packet["t"]
        if (
            stamp <= previous
            or not start <= stamp <= stop
            or max(row["readyAt"], packet["readyAt"]) > at
        ):
            continue
        players = [
            (p["xy"][1] - 10, p["xy"][0] - 5)
            for p in packet["players"]
            if p["side"] == side and p["observed"]
        ]
        previous = stamp
        yield stamp, players


def _unreachable_floor(poses, side, leg, at):
    """A low rebound beyond reach, with both defenders still well in front."""
    if len(leg) < 9 or leg[-1]["t"] - leg[0]["t"] < 0.3:
        return False
    floor = min(leg, key=lambda r: r["height"])
    t = floor["t"]
    if not (
        floor["depth"] >= 7
        and floor["height"] < 0.12
        and leg[0]["height"] - floor["height"] > 0.25
        and leg[-1]["t"] - t > 0.18
        and 0.12 < leg[-1]["height"] < 0.38
        and max(p["height"] for p in leg if p["t"] > t) - floor["height"] > 0.13
    ):
        return False
    spot = xyz(floor)[:2]
    if any(
        math.dist(xyz(p)[:2], spot) > 0.65 or p["height"] > 0.4
        for p in leg
        if p["t"] > t
    ):
        return False
    seen = []
    for stamp, players in _pairs(poses, side, t - 0.4, t + 0.65, at):
        if any(
            math.dist(p, spot) < 4 or abs(p[0]) > floor["depth"] - 3 for p in players
        ):
            return False
        if len(players) == 2:
            seen.append(stamp)
    return len(seen) >= 4 and seen[0] < t and seen[-1] >= t + 0.4


def _blocked_reply(leg):
    """Measured descent towards the net well below its top."""
    a, b = leg[0], leg[-1]
    return (
        0 < b["depth"] <= 1.6
        and b["height"] < 0.8
        and a["height"] > b["height"] + 0.2
        and a["depth"] - b["depth"] > 1.5
        and all(a["depth"] > b["depth"] for a, b in itertools.pairwise(leg))
    )


def _drive(r, side):
    """A fast, descending reception is inconsistent with a rolling spare."""
    a, b = r[0], r[-1]
    return (
        len(r) >= 8
        and a["side"] == side
        and a["depth"] < 3
        and a["height"] > 1.2
        and a["height"] - b["height"] > 0.6
        and b["depth"] > 5
        and b["depth"] - a["depth"] > 7 * (b["t"] - a["t"])
        and all(p["depth"] < q["depth"] for p, q in itertools.pairwise(r))
    )


def _double(poses, tracks, contacts, q, side, at):
    """Both angular turns must have independent range support in the same lens."""
    t = q["t"]
    first = q.get("firstTurn")
    if first is None or not 0.22 < t - first < 1.6:
        return False
    floors = [
        c
        for c in contacts
        if c["availableAt"] <= at
        and c["surface"] == "floor"
        and c["side"] == side
        and first - 0.08 <= c["t"] <= t + 0.08
    ]
    if not (
        len(floors) == 2
        and abs(floors[0]["t"] - first) < 0.08
        and abs(floors[1]["t"] - t) < 0.08
        and floor_pair(*floors, tracks, contacts)
    ):
        return False
    # Confirm a hard drive by the attacking team at the net. A server or a
    # player waiting deep would also be compatible with a pre-service feed.
    for leg in _runs(tracks, max(q["start"], t - 3.5), first - 0.15, at):
        if not _drive(leg, side) or leg[-1]["depth"] < 7 or leg[-1]["height"] > 0.5:
            continue
        hit = leg[0]["t"]
        team = [
            s
            for s, p in _pairs(poses, -side, hit - 0.6, hit + 0.6, at)
            if len(p) == 2 and all(abs(x) < 5 for x, _ in p)
        ]
        if len(team) >= 3 and team[0] < hit < team[-1]:
            return True
    return False


def _reason(q, side, tape, tracks, contacts, poses, at):
    t = q["t"]
    after = tape.through(t + 0.06, t + 2.2)
    if q["evidence"] == "angular_double_bounce":
        if (
            q["reason"] == "one_side_handling"
            and all(p.side == side and p.pitch < 0 and p.t < t + 0.6 for p in after)
            and _double(poses, tracks, contacts, q, side, at)
        ):
            return "drive_double_bounce"
        return
    if (
        q.get("halves", 0) < 3
        or q.get("half") != side
        or smaller_half(tape.through(max(t - 10, q["start"]), t)) < 5
    ):
        return
    if len(after) > 6 or any(len(r) >= 5 for r in _runs(tracks, t + 0.06, t + 2.2, at)):
        return
    tails = [
        r
        for r in _runs(tracks, t - 0.6, t + 0.04, at)
        if len(r) >= 5 and r[-1]["side"] == side and r[-1]["t"] >= t - 0.1
    ]
    if q["reason"] == "rally_continues":
        # A low rebound can be followed by a physically separate glint.
        # Require a full quiet gap and reject any transfer or rising arc.
        if any(p.side != side or p.t < t + 0.6 for p in after) or any(
            b.pitch > a.pitch + 2 for a, b in itertools.pairwise(after)
        ):
            return
        if any(_unreachable_floor(poses, side, r, at) for r in tails):
            return "unreachable_floor"
        return
    if any(p.pitch > 0 for p in after) or sum(p.side != side for p in after) > 1:
        return
    if not any(
        _drive(r, side) for r in _runs(tracks, max(q["start"], t - 2.5), t - 0.4, at)
    ):
        return
    if any(_blocked_reply(r) for r in tails):
        return "low_reply_after_drive"
    if any(
        min(p["depth"] for p in r) > 8 and max(p["height"] for p in r) < 1.4
        for r in tails
    ):
        return "deep_loss_after_drive"


def recheck(tape, tracks, contacts, poses, excluded, latched):
    """Keep the original side and timestamp. Never advance the release clock."""
    for q in excluded:
        if (
            q.get("evidence")
            not in {"lost_flight", "low_after_return", "angular_double_bounce"}
            or q.get("reason") not in {"one_side_handling", "rally_continues"}
            or q.get("scoreEligible") is not False
            or q.get("side") not in ("near", "far")
            or any(
                q.get(k)
                for k in (
                    "metricReason",
                    "manual",
                    "confirmed",
                    "impact",
                    "serve",
                    "weakServe",
                )
            )
        ):
            continue
        t = q["t"]
        if t < latched or q["start"] >= t:
            continue
        clock = tape.release(t + 2.5)
        if clock is None or q["availableAt"] > tape.ready[-1]:
            continue
        at = max(clock, q["availableAt"])
        side = 1 if q["side"] == winner(1) else -1
        reason = _reason(q, side, tape, tracks, contacts, poses, at)
        if not reason:
            continue
        yield {
            "t": t,
            "availableAt": at,
            "side": q["side"],
            "start": q["start"],
            "evidence": reason,
            "previousReason": q["reason"],
            "previousEvidence": q["evidence"],
            "halves": q.get("halves", 0),
            "metricEnding": True,
            "confirmed": False,
            "scoreEligible": False,
            "confidence": "review",
        }
