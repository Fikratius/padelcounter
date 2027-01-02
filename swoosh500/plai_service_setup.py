"""Conservative service-setup veto on tentative visual point endings."""

from bisect import bisect_left


def _formation(packet):
    """Use only four actual detections, two per end. Return server half and depth."""
    observed = [p for p in packet["players"] if p["observed"]]
    if len(observed) != 4:
        return None
    ends = {1: [], -1: []}
    for p in observed:
        side = p["side"]
        if side not in ends:
            return None
        depth = (p["xy"][1] - 10.0) * side
        if not 0 <= depth <= 10.0:
            return None
        ends[side].append(depth)
    if len(ends[1]) != 2:
        return None
    front_half = min(ends, key=lambda side: min(ends[side]))
    front, server = sorted(ends[front_half])
    return front_half, front, min(server, *ends[-front_half])


def reason(event, rows):
    """Suppress weak visual endings if all players stay in service formation.

    Consult only observations already released when the event was proposed.
    Missing detections are never counted as evidence of a stationary player.
    """
    if (
        event.get("confirmed")
        or event.get("scoreEligible")
        or event.get("impact")
        or event.get("halves", 0) > 4
    ):
        return None

    t = event["t"]
    deadline = event["availableAt"]
    first = bisect_left(rows, t - 4, key=lambda r: r["t"])
    seen = set()
    before, after, poses = [], [], []
    for i in range(first, len(rows)):
        row = rows[i]
        if row["t"] > t + 3:
            break
        packet = row.get("players")
        if not packet or row["readyAt"] > deadline or packet["readyAt"] > deadline:
            continue
        stamp = packet["t"]
        if not t - 4 <= stamp <= min(t + 3, deadline) or stamp in seen:
            continue
        pose = _formation(packet)
        if pose is not None:
            seen.add(stamp)
            poses.append(packet)
            (before if stamp <= t else after).append((stamp, *pose))

    for side in (-1, 1):
        # The forward player must stay on the same team. Give the server
        # leeway to step in and then return behind the service line (6.95 m).
        entry = [
            s
            for s, h, front, deep in before
            if s >= t - 2 and h == side and front <= 5 and deep >= 6
        ]
        reset = [
            s for s, h, front, deep in after if h == side and front <= 5 and deep >= 6
        ]
        if (
            entry
            and len(reset) >= 3
            and len(reset) >= 0.8 * len(after)
            and max(reset) - min(reset) >= 0.39
            and max(reset) - min(entry) >= 1.0
            and sum(
                h == side and front <= 5 and deep >= 6.4 for _, h, front, deep in after
            )
            >= 2
        ):
            return "service_formation_reset"

        # A lofted hand-off can trigger an apparent high exit just as the
        # real serve starts. Require sustained setup before this weak cue.
        if event.get("evidence") == "high_wide_exit":
            held = [
                s
                for s, h, front, deep in before
                if h == side and front <= 5 and deep >= 6.4
            ]
            if (
                len(held) >= 10
                and len(held) >= 0.6 * len(before)
                and max(held) >= t - 0.5
                and max(held) - min(held) >= 3
            ):
                return "loft_during_service_setup"
    return _restart(event, before, after, poses)


def _sustained(samples, count, span):
    return len(samples) >= count and max(samples) - min(samples) >= span - 1e-6


def _waiting_midcourt(poses, side, start, t):
    """Weak quiet ending with both pairs still arranged for the serve.

    A partner can wait halfway between the net and the service line. Check
    their lateral position too, so active movement at a fixed depth cannot
    look like a motionless formation. Only full observed packets are passed.
    """
    before, after, lateral, depth = [], [], [], []
    for packet in poses:
        stamp = packet["t"]
        if not start <= stamp <= t + 2.5:
            continue
        people = [p for p in packet["players"] if p["observed"]]
        pair = sorted(
            ((p["xy"][1] - 10) * side, p["xy"][0]) for p in people if p["side"] == side
        )
        receiving = [p["xy"] for p in people if p["side"] == -side]
        (front, x), (server, _) = pair
        if not (
            4 <= front <= 6
            and server >= 6.95
            and all((10 - y) * side >= 6 for _, y in receiving)
            and min(v[0] for v in receiving) < 5 < max(v[0] for v in receiving)
        ):
            return False
        (before if stamp <= t else after).append(stamp)
        lateral.append(x)
        depth.append(front)
    return (
        _sustained(before, 10, 2)
        and max(before) >= t - 0.4
        and _sustained(after, 10, 2)
        and min(after) <= t + 0.4
        and max(lateral) - min(lateral) < 1
        and max(depth) - min(depth) < 1
    )


def _restart(event, before, after, poses):
    """Review two weak stops which can also occur between service attempts.

    All packets have four measured players and have cleared the deadline.
    Missing players, a late pose or the absence of a reply alone never vote.
    """
    if (
        event.get("manual")
        or event.get("scoreEligible") is not False
        or "metricContact" in event
        or event.get("side") not in ("near", "far")
    ):
        return
    t = event["t"]
    start = event.get("start", t)
    if start >= t:
        return
    winner = 1 if event["side"] == "far" else -1
    if event.get("evidence") == "quiet_after_exchange":
        if not event.get("serve") and _waiting_midcourt(poses, winner, start, t):
            return "waiting_midcourt"
        # The receiver may step inside the line briefly and step back.
        # Require the *same* net partner throughout, and several separate
        # deep resets after the apparent finish, not a single still image.
        entry = [r for r in before if r[0] >= max(t - 2, start)]
        reset = [r for r in after if r[0] <= t + 2.5]
        if not all(
            h == winner and front <= 4.5 and deep >= 5.5
            for _, h, front, deep in entry + reset
        ):
            return
        a = [s for s, _, _, deep in entry if deep >= 6.5]
        b = [s for s, _, _, deep in reset if deep >= 6.5]
        if (
            _sustained(a, 5, 1)
            and max(a) >= t - 0.5
            and _sustained(b, 5, 1)
            and max(b) >= t + 1.5
        ):
            return "held_service_formation"
    if event.get("evidence") == "diagonal_no_return":
        low = event.get("lowAt")
        if low is None or not start < low < t or t - start > 3.5:
            return
        # In a cross-court hand-off both sending players stay deep while
        # the receiving pair is already setting up to serve. Do not vote
        # for a true diagonal serve from a team with a net partner.
        active = [r for r in before if start - 0.5 <= r[0] <= low]
        if not all(
            h == -winner and 5.5 <= front <= 6.5 and deep >= 6.9
            for _, h, front, deep in active
        ):
            return
        held = [s for s, *_ in active]
        if not _sustained(held, 5, 0.75) or min(held) > start or max(held) < low - 0.65:
            return
        later = [r for r in before if r[0] > low]
        stable = [
            s
            for s, h, front, deep in later
            if h == -winner and front >= 5 and deep >= 6
        ]
        if (
            _sustained(stable, 3, 0.4)
            and len(stable) >= 0.75 * len(later)
            and all(
                h == -winner and front >= 4.5 and deep >= 6
                for _, h, front, deep in later
            )
            and max(stable) >= t - 0.5
        ):
            return "deep_cross_court_handoff"
