"""Adjudicate metric evidence before the provisional scoreboard is updated.

Inputs come exclusively from the four isolated lens streams. The photometric
measurements have a separate delay. A glass turn after a floor contact is
live play. A predicted intersection with the net is never proof on its own.
"""

import itertools
import json
import math
from collections import Counter

from .plai_metric_contacts import FPS, journal, xyz
from .plai_phases import WEAK, timeline
from .plai_reception import elevated
from .plai_rig_auto import startup
from .plai_rig_exchange import Tape, winner
from .plai_rig_judge import write
from .plai_rig_opening import gate
from .plai_service_setup import reason as setup_reason
from .plai_terminal import end_proposals


def _runs(tracks, start, end, deadline):
    """Separate lenses and cut on gaps or implausible displacement."""
    for track in tracks.values():
        run = []
        for i in range(
            max(0, math.ceil(start * FPS - 1.0e-7)), math.floor(end * FPS + 1.0e-7) + 1
        ):
            r = track.get(i)
            if not r or r["readyAt"] > deadline + 1.0e-8:
                continue
            if run:
                last = run[-1]
                gap = r["t"] - last["t"]
                if gap > 0.075 or math.dist(xyz(r), xyz(last)) > 36 * gap + 0.16:
                    yield run
                    run = []
            run.append(r)
        if run:
            yield run


def _flight(run):
    if len(run) < 5 or max(q["height"] for q in run) < 1.05:
        return False
    a, b = run[0], run[-1]
    delta = math.dist(xyz(a), xyz(b))
    return max(1.35, 4.5 * (b["t"] - a["t"])) < delta < 32 * (b["t"] - a["t"])


def _armed(tracks, t, at):
    # Collapse multiple views of the same leg. Require a measured reply
    # and a further transfer to avoid treating two service tries as a rally.
    legs = sorted(
        (r[0]["t"], r[0]["side"]) for r in _runs(tracks, t - 7, t, at) if _flight(r)
    )
    seq = []
    for stamp, half in legs:
        if seq and stamp - seq[-1][0] > 2.4:
            seq.clear()
        if seq and seq[-1][1] == half:
            seq.pop()
        seq.append((stamp, half))
    if len(seq) >= 3 and t - seq[-1][0] <= 1.9:
        return seq[0][0]


def floor_pair(a, b, tracks, contacts):
    """Two separate low turns on one side with a continuous measured arc."""
    if a["surface"] != "floor" or b["surface"] != "floor" or a["side"] != b["side"]:
        return False
    t, u = a["t"], b["t"]
    if not 0.22 < u - t < 1.6 or b["availableAt"] < a["availableAt"]:
        return False
    side = a["side"]
    if any(
        t < e["t"] < u
        and e["availableAt"] <= b["availableAt"]
        and (e["side"] != side or e["surface"] not in ("rear_glass", "side_wall"))
        for e in contacts
    ):
        return False
    # Distinct balls, a hidden racket return and unsupported gaps all
    # invalidate a second bounce. Horizontal changes at glass are allowed.
    if (
        a.get("gapFrames")
        or b.get("gapFrames")
        or a["camera"] != b["camera"]
        or a["camera"] not in tracks
    ):
        return False
    track = tracks[a["camera"]]
    arc = [
        track[i]
        for i in range(round(t * FPS), round(u * FPS) + 1)
        if i in track and track[i]["readyAt"] <= b["availableAt"]
    ]
    if len(arc) < 5 or arc[0]["side"] != side:
        return False
    if abs(arc[0]["t"] - t) > 0.04 or abs(arc[-1]["t"] - u) > 0.04:
        return False
    if any(
        q["side"] != side and t < q["t"] < u and q["readyAt"] <= b["availableAt"]
        for other in tracks.values()
        for i in range(round(t * FPS), round(u * FPS) + 1)
        if (q := other.get(i))
    ):
        return False
    if any(
        q["t"] - p["t"] > 0.105
        or math.dist(xyz(q), xyz(p)) > 30 * (q["t"] - p["t"]) + 0.18
        for p, q in itertools.pairwise(arc)
    ):
        return False
    if max(p["height"] for p in arc) < 0.14:
        return False
    return bool(
        all(
            abs(p["height"] - (0.033 + 4.905 * (p["t"] - t) * (u - p["t"]))) < 0.24
            for p in arc
        )
    )


def _ending(e, earlier, tracks):
    kind = e["surface"]
    if kind == "net":
        return (
            "metric_net_return"
            if e.get("method") == "same_side_return"
            else "metric_net_turn"
        )
    if kind == "floor":
        prior = [p for p in earlier if p["surface"] == "floor" and p["t"] < e["t"]]
        if prior and floor_pair(prior[-1], e, tracks, earlier):
            return "metric_second_floor"
    return None


def _settled(e, tracks, contacts, at):
    """A diminishing sequence can support a stop across a short occlusion.

    This is weaker than a continuous two-bounce proof. Require two observed
    turns and matching horizontal direction before and after the missing frames.
    """
    if e["surface"] != "floor" or e.get("gapFrames"):
        return
    priors = [
        p for p in contacts if p["availableAt"] <= at and e["t"] - 1.2 < p["t"] < e["t"]
    ]
    if not priors:
        return
    a = priors[-1]
    if a["surface"] != "floor" or a["side"] != e["side"] or a.get("gapFrames"):
        return
    u, t = a["t"], e["t"]
    dt = t - u
    if not 0.28 < dt < 1 or e["after"][2] > a["after"][2] + 0.6:
        return
    if max(a["after"][2], e["after"][2]) > 3.8:
        return
    displacement = [(x - y) / dt for x, y in zip(e["position"][:2], a["position"][:2])]
    if not 0.8 < math.hypot(*displacement) < 8:
        return
    for vel in (a["after"][:2], e["before"][:2]):
        if (
            math.dist(displacement, vel) > 2.5
            or sum(i * j for i, j in zip(vel, displacement)) <= 0
        ):
            return
    samples = sorted(
        (q for r in _runs(tracks, u, t, at) for q in r), key=lambda q: q["t"]
    )
    # Refuse another ball, a high return or a large gap between cameras.
    if not samples or samples[0]["t"] > u + 0.01 or samples[-1]["t"] < t - 0.01:
        return
    if any(r["t"] - q["t"] > 0.20 + 1.0e-7 for q, r in itertools.pairwise(samples)):
        return
    for p, q in itertools.pairwise(samples):
        interval = q["t"] - p["t"]
        if (
            interval > 0.04
            and math.dist(
                xyz(q)[:2], [x + v * interval for x, v in zip(xyz(p), displacement)]
            )
            > 0.46
        ):
            return
    for q in samples:
        dtq = q["t"] - u
        if (
            q["side"] != a["side"]
            or abs(q["height"] - (0.033 + 4.905 * dtq * (t - q["t"]))) > 0.34
        ):
            return
        if (
            math.dist(
                xyz(q)[:2], [p + v * dtq for p, v in zip(a["position"], displacement)]
            )
            > 0.85
        ):
            return
    return u


def _proposals(tape, tracks, contacts, latched):
    for j, e in enumerate(contacts):
        evidence = _ending(e, contacts[:j], tracks)
        first = _settled(e, tracks, contacts[:j], e["availableAt"])
        if not evidence and first is not None:
            evidence = "metric_settling_floor"
        if not evidence:
            continue
        t = e["t"]
        at = tape.release(t + 2.2)
        if at is None or at < max(e["availableAt"], latched):
            continue
        start = _armed(tracks, t if first is None else first, at)
        if start is None:
            continue
        if any(_flight(r) for r in _runs(tracks, t + 0.15, t + 1.95, at)):
            continue
        if any(p.side != e["side"] for p in tape.through(t + 0.05, t + 1.4)):
            continue
        yield {
            "start": start,
            "t": t,
            "availableAt": at,
            "evidence": evidence,
            "metricContact": t,
            "side": winner(e["side"]),
            "scoreEligible": False,
            "confirmed": False,
            "confidence": "review",
        }


def _veto(event, tracks, contacts):
    if any(event.get(k) for k in ("confirmed", "scoreEligible", "impact", "manual")):
        return
    t = event["t"]
    at = event["availableAt"]
    kind = event["evidence"]
    if event.get("metricEnding") and "previousEvidence" in event:
        kind = event["previousEvidence"]
    if kind == "pass_before_collection":
        kind = "low_after_return"
    if kind == "outbound_after_pause":
        kind = "lost_flight"
    if kind not in WEAK | {
        "quiet_after_exchange",
        "projected_net_stop",
        "delayed_peak",
        "angular_floor_tail",
        "side_before_floor",
        "diagonal_no_return",
    }:
        return
    known = [
        e for e in contacts if e["availableAt"] <= at and t - 1.1 <= e["t"] <= t + 0.45
    ]
    # A first bounce followed by a wall return does not terminate play.
    for e in known:
        if e["surface"] not in ("rear_glass", "side_wall"):
            continue
        if any(
            a["surface"] == "floor" and a["side"] == e["side"] and a["t"] < e["t"]
            for a in known
        ) and any(_flight(r) for r in _runs(tracks, e["t"] + 0.05, at - 0.3, at)):
            return "live_wall_return"
    # Reject supposed net stops when the terminal flight was deep instead.
    if kind == "projected_net_stop":
        end = [p for r in _runs(tracks, t - 0.18, t + 0.15, at) for p in r]
        if len(end) >= 4 and min(p["depth"] for p in end) > 4:
            return "deep_not_net"
    # The previous flight is still being exchanged above tape height.
    if kind in WEAK | {"quiet_after_exchange", "delayed_peak", "side_before_floor"}:
        tail = [
            r
            for r in _runs(tracks, t + 0.16, min(t + 1.55, at - 0.30), at)
            if _flight(r)
        ]
        if any(
            len(r) >= 7
            and min(p["height"] for p in r) > 0.8
            and max(p["height"] for p in r) > 1.45
            and max(p["depth"] for p in r) - min(p["depth"] for p in r) > 1.55
            for r in tail
        ):
            return "metric_flight_continues"
    if kind in ("angular_double_bounce", "angular_floor_tail"):
        # A perspective reversal in midair is not a floor turn.
        rows = [p for r in _runs(tracks, t - 0.30, t + 0.12, at) for p in r]
        if (
            len({q["t"] for q in rows}) >= 7
            and min(p["height"] for p in rows) > 0.40
            and not any(e["surface"] == "floor" for e in known)
        ):
            return "elevated_turn"


def _defer(tape, q, tracks, contacts):
    """Allow a high ball hidden at a possible hit to reappear.

    Hold only weak low-return decisions contradicted by metric height.
    A low terminal bounce and a new wait for a reply are both required
    before replacing the old timestamp. A floor turn alone is insufficient.
    """
    if (
        q["evidence"] != "low_after_return"
        or q.get("serve")
        or q.get("halves", 0) < 3
        or any(q.get(k) for k in ("confirmed", "scoreEligible", "impact", "manual"))
    ):
        return q
    t = q["t"]
    high = [
        r
        for r in _runs(tracks, t - 0.40, t + 0.10, q["availableAt"])
        if len(r) >= 6 and r[-1]["t"] >= t - 0.15
    ]
    if not high or min(p["height"] for r in high for p in r) < 1.35:
        return q
    # Once the hold starts the original publication time is no longer
    # possible, even if the clip ends or no qualifying return is found.
    at = tape.release(t + 4.3)
    if at is None:
        return None
    at = max(at, q["availableAt"])
    deadline = at
    for e in contacts:
        if not (
            t + 0.2 < e["t"] < t + 3.9
            and e["availableAt"] <= at
            and e["surface"] == "floor"
        ):
            continue
        if winner(e["side"]) != q["side"]:
            continue
        if not any(
            _flight(r) and r[0]["side"] == e["side"]
            for r in _runs(tracks, max(t + 0.1, e["t"] - 1), e["t"], at)
        ):
            continue
        end = tape.release(e["t"] + 2.2)
        if end is None:
            return None
        deadline = end = max(deadline, end)
        if any(_flight(r) for r in _runs(tracks, e["t"] + 0.15, end - 0.30, end)):
            continue
        if (
            sum(p.side != e["side"] for p in tape.through(e["t"] + 0.05, end - 0.30))
            >= 2
        ):
            continue
        return dict(
            q,
            previousT=t,
            previousDeadline=q["availableAt"],
            t=e["t"],
            end=e["t"],
            evidence="metric_terminal_floor",
            metricContact=e["t"],
            availableAt=end,
        )
    return dict(q, previousDeadline=q["availableAt"], availableAt=deadline)


def _waiting_for_serve(poses, t, at):
    """Three distinct 5 Hz packets with four observed players, three deep."""
    from bisect import bisect_left

    from .plai_service_setup import _formation

    first = bisect_left(poses, t, key=lambda p: p["t"])
    held = []
    front = None
    for i in range(first, len(poses)):
        row = poses[i]
        if row["t"] > t + 2.5:
            break
        packet = row["players"]
        stamp = packet["t"]
        if (
            not t < stamp <= min(t + 2.5, at)
            or max(row["readyAt"], packet["readyAt"]) > at
        ):
            continue
        if held and stamp <= held[-1]:
            continue
        pose = _formation(packet)
        if pose is None or pose[2] < 5.5:
            held.clear()
            continue
        if held and (stamp - held[-1] > 0.21 or pose[0] != front):
            held.clear()
        front = pose[0]
        held.append(stamp)
        if len(held) >= 3 and stamp - held[0] >= 0.39:
            return True
    return False


def _handling_reason(event, tracks, poses):
    """Hold weak stops that may be ball collection after the actual point.

    A slow exchange cannot identify a spare with certainty. Withhold the
    provisional result only with sustained range support. Never infer slow
    motion from a gap or duplicate frames from two lenses.
    """
    if event.get("evidence") not in {
        "low_after_return",
        "lost_flight",
        "outbound_after_pause",
    }:
        return
    if "metricContact" in event or any(
        event.get(key) for key in ("confirmed", "scoreEligible", "impact", "manual")
    ):
        return
    t, at = event["t"], event["availableAt"]
    if at < t + 0.3:
        return
    runs = [r for r in _runs(tracks, t - 4, t, at) if len(r) >= 5]
    stamps = {q["t"] for r in runs for q in r}
    if len(stamps) < 15 or max(stamps) < t - 1:
        return
    # Compare overlapping windows within a lens, not just the two ends of
    # a returning flight. A fast leg in any view protects a possible rally.
    if max(stamps) - min(stamps) >= 0.8 and all(
        math.dist(xyz(a), xyz(b)) <= 5 * (b["t"] - a["t"])
        for r in runs
        for a, b in zip(r, r[4:])
    ):
        return "slow_ball_handling"

    # A deep, extended same-side tail can already be the receiver collecting
    # a dead ball. Require a sustained reset and reject even brief contrary
    # range evidence close to the net or on the opposite half.
    if event["evidence"] != "low_after_return":
        return
    tail = list(_runs(tracks, t - 2.5, t, at))
    if any(q["side"] != event.get("half") or q["depth"] < 2 for r in tail for q in r):
        return
    points = [q for r in tail if len(r) >= 5 for q in r]
    times = {q["t"] for q in points}
    if (
        len(times) >= 15
        and max(times) - min(times) >= 2
        and max(times) >= t - 0.2
        and len({q["t"] for q in points if q["depth"] >= 8}) >= 3
        and _waiting_for_serve(poses, t, at)
    ):
        return "deep_ball_collection"


def _before_collection(q, tracks):
    """Separate an earlier passing shot from a subsequent pickup.

    Only used to retime an existing vetoed weak decision. An isolated lob,
    pass, or service bounce is insufficient. Require alternating measured
    flights, a descending drive from the net and a second deep descent on
    that half. This is a timing estimate, not two observed floor contacts.
    """
    from .plai_terminal import _legs

    t, at, side = q["t"], q["availableAt"], q.get("half")
    if (
        q.get("evidence") != "low_after_return"
        or q.get("scoreEligible") is not False
        or q.get("halves", 0) < 3
        or side not in (-1, 1)
        or q.get("side") != winner(side)
        or any(
            q.get(k) for k in ("serve", "weakServe", "impact", "confirmed", "manual")
        )
        or "start" not in q
    ):
        return
    lo = max(t - 5, q["start"])
    fragment = {
        lens: {
            i: tr[i]
            for i in range(math.ceil(lo * FPS), round(t * FPS) + 1)
            if i in tr and tr[i]["readyAt"] <= at
        }
        for lens, tr in tracks.items()
    }
    legs = [r for r in _legs(fragment) if len(r) >= 3]
    for inc, leg in reversed(list(itertools.pairwise(legs))):
        a, b = leg[0], leg[-1]
        entry = a["t"] - inc[-1]["t"]
        if (
            a["side"] != side
            or a["depth"] > 2.5
            or a["height"] < 0.9
            or b["height"] > 0.55
            or b["depth"] - a["depth"] < 1.5
            or len(leg) < 5
            or not 4.5 <= (b["depth"] - a["depth"]) / (b["t"] - a["t"]) <= 32
            or inc[-1]["side"] == side
            or inc[-1]["depth"] > 3
            or inc[-1]["height"] < 0.9
            or inc[0]["depth"] <= inc[-1]["depth"]
            or not 0 < entry <= 0.45
            or not 4.5 <= (inc[-1]["depth"] + a["depth"]) / entry <= 36
            or abs(inc[-1]["lateral"] - a["lateral"]) > 10 * entry + 0.4
            or _armed(tracks, b["t"], at) is None
        ):
            continue
        # A reply on the other half or a new approach to the net breaks
        # the link between the run-down and the pickup, even in one lens.
        if any(
            x["side"] != side or x["depth"] < 2 or x["height"] > 2.5
            for tr in fragment.values()
            for x in tr.values()
            if x["t"] > b["t"]
        ):
            return
        for deep in legs:
            if deep[0]["t"] <= b["t"] or len(deep) < 5:
                continue
            p = min(deep, key=lambda x: x["height"])
            dt = p["t"] - b["t"]
            if (
                0.25 <= dt <= 1.25
                and t - p["t"] >= 0.4
                and 7 <= p["depth"] <= 10
                and 0 <= p["height"] <= 0.8
                and deep[0]["height"] - p["height"] >= 0.35
                and p["depth"] > deep[0]["depth"]
                and 2 <= (p["depth"] - b["depth"]) / dt <= 20
                and abs(p["lateral"] - b["lateral"]) <= 5 * dt + 0.4
            ):
                return {
                    "t": p["t"],
                    "availableAt": at,
                    "start": q["start"],
                    "side": q["side"],
                    "half": side,
                    "halves": q["halves"],
                    "evidence": "pass_before_collection",
                    "collectionAt": t,
                    "metricEnding": True,
                    "scoreEligible": False,
                    "confirmed": False,
                    "confidence": "review",
                }


def _outgoing_clearance(run):
    """Short ballistic projection only from a sustained approach to the net."""
    if len(run) < 7:
        return False
    a, b = run[0], run[-1]
    dt = b["t"] - a["t"]
    advance = a["depth"] - b["depth"]
    if not (b["depth"] <= 1 and advance >= 1.8 and 4 < advance / dt < 30):
        return False
    if any(p["depth"] <= q["depth"] for p, q in itertools.pairwise(run)):
        return False
    ahead = b["depth"] * dt / advance
    if ahead > 0.15:
        return False
    vy = (b["lateral"] - a["lateral"]) / dt
    vz = (b["height"] - a["height"]) / dt - 4.905 * dt
    # Reject merged tracks and a possible stroke inside the fitted arc.
    for p in run:
        u = p["t"] - b["t"]
        predicted = (
            b["depth"] - advance * u / dt,
            b["lateral"] + vy * u,
            b["height"] + vz * u - 4.905 * u * u,
        )
        if math.dist(predicted, (p["depth"], p["lateral"], p["height"])) > 0.30:
            return False
    return (
        abs(b["lateral"] + vy * ahead) < 4.6
        and b["height"] + vz * ahead - 4.905 * ahead**2 > 1.10
    )


def _wide_exit(run, earlier, later):
    """Check a descending wide shot against its approach from across the net."""
    if len(run) < 3 or len(later) < 2:
        return False
    a, b = run[0], run[-1]
    if not (
        abs(b["lateral"]) >= 4.9
        and b["height"] >= 0.35
        and abs(a["lateral"]) < 4.65
        and a["height"] > b["height"]
        and b["depth"] > a["depth"] + 0.5
    ):
        return False
    # The boundary can be clipped. Require subsequent rays turning inwards
    # and a compatible incoming shot across the blind zone of the net rig.
    az = math.degrees(math.atan2(b["lateral"], b["depth"]))
    if (
        sum(p.side == b["side"] and 0 < p.az / az < 0.85 and p.pitch < 0 for p in later)
        < 2
    ):
        return False
    for leg in earlier:
        if len(leg) < 5 or leg[-1]["side"] == a["side"]:
            continue
        x, y = leg[0], leg[-1]
        dt = a["t"] - y["t"]
        if not (0 < dt <= 0.35 and y["depth"] < 1.5 and x["depth"] > y["depth"] + 1):
            continue
        speed = (a["depth"] + y["depth"]) / dt
        if not 5 < speed < 30:
            continue

        def arc(u, speed=speed, y=y, dt=dt):
            return (
                a["side"] * (speed * u - y["depth"]),
                y["lateral"] + (a["lateral"] - y["lateral"]) * u / dt,
                y["height"]
                + (a["height"] - y["height"]) * u / dt
                + 4.905 * u * (dt - u),
            )

        if arc(y["depth"] / speed)[2] > 1 and all(
            math.dist(arc(p["t"] - y["t"]), xyz(p)) < 0.4 for p in [*leg, *run]
        ):
            return True
    return False


def _terminal_side(q, tape, tracks, contacts):
    """Reconsider tentative last-half votes, never certify an inferred impact."""
    if any(
        q.get(k)
        for k in (
            "confirmed",
            "manual",
            "impact",
            "scoreEligible",
            "serve",
            "metricContact",
        )
    ):
        return q
    kind = q["evidence"]
    if kind not in {"quiet_after_exchange", "stranded_wide_sweep", "low_after_return"}:
        return q
    t, at = q["t"], q["availableAt"]
    if at < t + 1.6 or any(
        t - 0.45 <= e["t"] <= t + 1.2 and e["availableAt"] <= at for e in contacts
    ):
        return q
    later = [p for p in tape.through(t + 0.06, t + 1.2) if tape.release(p.t) <= at]
    if len(later) > 5 or any(len(r) >= 3 for r in _runs(tracks, t + 0.06, t + 1.2, at)):
        return q
    for run in _runs(tracks, t - 0.45, t + 0.04, at):
        b = run[-1]
        if b["t"] < t - 0.05 or winner(b["side"]) != q["side"]:
            continue
        if kind == "low_after_return":
            if q.get("halves", 0) < 3 or not _wide_exit(
                run, _runs(tracks, t - 0.8, run[0]["t"] - 0.01, at), later
            ):
                continue
            basis = "wide_before_floor"
        elif len(later) <= 2 and _outgoing_clearance(run):
            basis = "outgoing_clearance"
        else:
            continue
        return dict(
            q,
            side=winner(-b["side"]),
            previousSide=q["side"],
            sideReview=basis,
            sideCamera=b["camera"],
        )
    return q


def _slow_feed(event, tracks):
    """Withhold a possible hand-off. Vertical bounce speed is not shot pace."""
    if event.get("evidence") not in {"deep_reception", "angular_double_bounce"}:
        return
    if any(
        event.get(k)
        for k in ("confirmed", "manual", "serve", "impact", "scoreEligible")
    ):
        return
    t, at = event["t"], event["availableAt"]
    receiving = -1 if event["side"] == "far" else 1
    stamps = set()
    for leg in _runs(tracks, t - 3, t + 0.1, at):
        for a, b in zip(leg, leg[5:]):
            if math.hypot(a["depth"] - b["depth"], a["lateral"] - b["lateral"]) > 6 * (
                b["t"] - a["t"]
            ):
                return
            if a["side"] == receiving and b["depth"] > a["depth"]:
                stamps.add((a["t"], a["depth"]))
                stamps.add((b["t"], b["depth"]))
    times = {s for s, _ in stamps}
    if (
        len(times) >= 24
        and max(times) >= t - 0.15
        and max(times) - min(times) >= 1
        and any(d < 3.5 and s < t - 0.8 for s, d in stamps)
        and any(d > 6 and s >= t - 0.2 for s, d in stamps)
    ):
        return "slow_deep_feed"


def _possible_service_fault(event, tape, poses):
    """A wide sweep can be a first serve into the net. Count neither try here."""
    from bisect import bisect_left

    from .plai_service_setup import _formation

    if event.get("evidence") != "stranded_wide_sweep" or any(
        event.get(k) for k in ("confirmed", "manual", "impact", "scoreEligible")
    ):
        return
    t, at = event["t"], event["availableAt"]
    server = -1 if event["side"] == "far" else 1
    if at < t + 2:
        return
    rays = tape.through(t - 1.6, t + 0.6)
    if len(rays) < 10 or any(p.side != server or tape.release(p.t) > at for p in rays):
        return
    if rays[-1].pitch >= 0 or max(p.pitch for p in rays) < 5:
        return
    # Observe the same pair serving, stepping forward, then resetting.
    start = bisect_left(poses, t - 2, key=lambda r: r["t"])
    ready, step, reset = set(), set(), set()
    for i in range(start, len(poses)):
        row = poses[i]
        if row["t"] > t + 2.5:
            break
        packet = row["players"]
        if max(row["readyAt"], packet["readyAt"]) > at:
            continue
        pose = _formation(packet)
        if pose is None:
            continue
        s = packet["t"] - t
        side, front, deep = pose
        if side != server or front > 5:
            return
        if -2 <= s <= -0.5 and deep >= 6.95:
            ready.add(s)
        if -0.5 < s < 1 and deep < 6:
            step.add(s)
        if 1 <= s <= 2.5 and deep >= 6:
            reset.add(s)
    if (
        len(ready) >= 3
        and len(step) >= 2
        and len(reset) >= 3
        and max(reset) - min(reset) >= 0.39
    ):
        return "possible_service_fault"


def review(tape, tracks, contacts, calls, extras, *, poses=None):
    rejected = []
    result = []
    updates = []
    for event in calls:
        q = _defer(tape, event, tracks, contacts)
        if q is None:
            rejected.append(
                dict(
                    event,
                    reason="unresolved_contact",
                    metricReason="truncated_hold",
                    availableAt=tape.ready[-1],
                )
            )
        else:
            updates.append(q)
    for q in sorted([*updates, *extras], key=lambda q: q["availableAt"]):
        cause = _veto(q, tracks, contacts)
        if not cause and poses is not None and "metricContact" not in q:
            setup = (
                setup_reason(q, poses)
                or _handling_reason(q, tracks, poses)
                or _slow_feed(q, tracks)
                or _possible_service_fault(q, tape, poses)
            )
            if setup == "deep_ball_collection":
                earlier = _before_collection(q, tracks)
                if earlier and not setup_reason(earlier, poses):
                    q = earlier
                    cause = _veto(q, tracks, contacts)
                    setup = None
            if setup:
                rejected.append(dict(q, reason="service_setup", metricReason=setup))
                continue
        if cause:
            rejected.append(
                dict(
                    q,
                    reason="rally_continues"
                    if cause != "elevated_turn"
                    else "unresolved_contact",
                    metricReason=cause,
                )
            )
        elif result and (
            (
                q["t"] - result[-1]["t"] < 4
                and any(
                    "metricContact" in item or item.get("metricEnding")
                    for item in (q, result[-1])
                )
            )
            or q["t"] <= result[-1]["t"]
            or q["availableAt"] <= result[-1]["availableAt"]
        ):
            rejected.append(
                dict(q, reason="same_exchange", metricReason="already_scored")
            )
        else:
            if poses is not None:
                q = _terminal_side(q, tape, tracks, contacts)
            result.append(q)
    return result, rejected


def apply(optical, area, prior, dest, log, *, continuity=False):
    """Rebuild phases on the release clock. No change to the scoring rules."""
    from .swoosh import checked, sha

    info = json.loads((prior / "summary.json").read_bytes())
    if info["opticalSha256"] != sha(optical) or info["scoreEligible"] is not False:
        raise ValueError("Metric review requires corresponding simulated observations")
    calls = checked(prior / "events.jsonl", info["forecastSha256"])
    excluded = checked(prior / "excluded.jsonl", info["excludedSha256"])
    poses = [] if continuity else None

    def packets():
        with optical.open() as f:
            next(f)
            for packet in map(json.loads, f):
                if packet.get("players"):
                    poses.append(packet)
                yield packet

    tracks, contacts, stats = journal(
        area, optical, log, rows=packets() if continuity else None
    )
    with optical.open() as f:
        h = json.loads(next(f))
        mode, latched = startup(
            map(json.loads, f), h["fps"], wait_for_players=continuity
        )
    tape = Tape(optical)
    # Match plai_reception.judge: a low cross-court ball before the
    # athletes appear may be a spare. Keep the original latch time.
    if mode == "flight" and not elevated(tape, latched):
        mode = "exchange"
    if mode != info["mode"] or latched is None:
        raise ValueError("Startup policy changed")
    appeals = ()
    if continuity and mode == "exchange":
        from .plai_metric_recheck import recheck as metric_recheck
        from .plai_pause import recheck

        appeals = itertools.chain(
            recheck(optical, tape, tracks, excluded, latched),
            metric_recheck(tape, tracks, contacts, poses, excluded, latched),
        )
    extras, _, _ = gate(
        optical,
        sorted(
            itertools.chain(
                _proposals(tape, tracks, contacts, latched),
                end_proposals(tape, tracks, contacts, latched) if continuity else (),
                appeals,
            ),
            key=lambda q: q["availableAt"],
        )
        if mode == "exchange"
        else [],
    )
    kept, removed = review(tape, tracks, contacts, calls, extras, poses=poses)
    excluded = sorted(excluded + removed, key=lambda q: q["availableAt"])
    states = list(timeline(tape, kept, excluded))
    stats.update(
        beforeSha256=info["forecastSha256"],
        rangeSha256=sha(area),
        checks=Counter(r["metricReason"] for r in removed),
        recovered=Counter(
            e["evidence"] for e in kept if "metricContact" in e or e.get("metricEnding")
        ),
    )
    dest.mkdir()
    info.update(
        metricContacts=stats,
        events=len(kept),
        reasons=Counter(e["reason"] for e in excluded),
        forecastSha256=write(dest / "events.jsonl", kept),
        phaseSha256=write(dest / "phases.jsonl", states),
        excludedSha256=write(dest / "excluded.jsonl", excluded),
    )
    (dest / "summary.json").write_text(json.dumps(info, indent=2))
