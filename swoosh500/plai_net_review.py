"""Flag apparent net losses that conflict with paired player observations.

In a virtual reconstruction a deeply misplaced trajectory can travel from
behind both players towards the net. Its loss at the tape is not enough to
assign that side a fault. No raw video, reference or player identity enters.
"""

import json
from bisect import bisect_left, bisect_right
from itertools import pairwise


def _arriving(rows):
    """The ball disappears while still approaching the receivers above the net."""
    tail = [q for q in rows if rows[-1].t - q.t <= 0.25]
    return (
        len(tail) >= 4
        and tail[-1].t - tail[0].t >= 0.1
        and tail[-1].depth - tail[0].depth > 0.4
        and all(
            p.side == tail[0].side and 0 < p.depth < 3 and p.height > 1 for p in tail
        )
        and all(a.depth < b.depth and a.pitch > b.pitch for a, b in pairwise(tail))
    )


def conflict(tape, players, event):
    """Provisional veto only. A contradiction cannot identify a winner."""
    if (
        event["evidence"] not in {"low_after_return", "one_sided_disappearance"}
        or event.get("scoreEligible")
        or event.get("confirmed")
        or event.get("serve")
        or event.get("weakServe")
    ):
        return False
    t, ready = event["t"], event["availableAt"]
    n = bisect_right(tape.ready, ready)
    if not n or tape.times[n - 1] < t + 1.0:
        return False
    rows = tape.through(t - 0.6, t)
    if not rows or t - rows[-1].t > 0.05:
        return False
    side = rows[-1].side
    if event["side"] != ("far" if side < 0 else "near"):
        return False
    if event["evidence"] == "one_sided_disappearance":
        return _arriving(rows)
    if rows[-1].pitch >= 0:
        return False
    # End of a smooth, descending flight towards the tape.
    i = len(rows) - 1
    while i and (
        rows[i - 1].side == side
        and rows[i].t - rows[i - 1].t < 0.13
        and rows[i - 1].pitch > rows[i].pitch
        and abs(rows[i - 1].az) < abs(rows[i].az)
    ):
        i -= 1
    track = rows[i:]
    stereo = [p for p in track if p.depth > 0]
    if (
        len(stereo) < 5
        or stereo[0].depth < 5
        or stereo[0].height < 2
        or stereo[0].depth - stereo[-1].depth < 2
        or track[-1].t - track[0].t < 0.35
        or abs(track[-1].az) < 45
    ):
        return False
    # At least two contemporaneous sightings of both players. They are
    # well in front of the high source. A service or overhead
    # from either player could not launch that arc at its observed start.
    first = stereo[0]
    positions = []
    lo = bisect_left(players, first.t - 0.2, key=lambda q: q["t"])
    hi = bisect_right(players, first.t + 0.2, key=lambda q: q["t"])
    for q in players[lo:hi]:
        if abs(q["t"] - first.t) > 0.2 or q["readyAt"] > ready:
            continue
        pair = [
            abs(p["xy"][1] - 10)
            for p in q["players"]
            if p["observed"] and p["side"] == side
        ]
        if len(pair) == 2:
            positions.append(max(pair))
    return len(positions) >= 2 and first.depth - max(positions) > 1.5


def filter_net(optical, tape, calls, removed, *, guard_pickups=False):
    """Only for validated virtual recordings. Do not flip speculative winners."""
    from .plai_edge_review import detached_pickup

    players = []
    with optical.open() as stream:
        for row in map(json.loads, stream):
            packet = row.get("players")
            if packet:
                ready = max(row["readyAt"], packet["readyAt"])
                players.append(dict(packet, readyAt=ready))

    keep, reject = [], list(removed)
    for event in calls:
        if conflict(tape, players, event):
            reject.append(dict(event, reason="unsupported_net_loss"))
        elif guard_pickups and detached_pickup(tape, players, event):
            reject.append(
                dict(event, reason="airborne_uncertain", check="detached_pickup")
            )
        else:
            keep.append(event)
    return keep, sorted(reject, key=lambda q: q["availableAt"])
