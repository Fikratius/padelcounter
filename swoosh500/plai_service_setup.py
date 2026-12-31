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
    before, after = [], []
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
    return None
