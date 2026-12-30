"""Withhold a weak disappearance if neither low play nor a receiver is supported.

Virtual quartet only. A line of sight that can reach low enough protects
the proposal even if its depth is unknown. This check never supplies a
bounce, a hit or a winning side.
"""

from bisect import bisect_right
from math import cos, radians, sin, tan

from .plai_near_stop import _near, _players


def _possibly_low(p):
    """Bound the descent in the court, allowing 10 cm for lens offsets."""
    if p.pitch >= 0:
        return False
    az = radians(p.az)
    # Reciprocal horizontal distance to the first possible wall.
    inverse = max(abs(cos(az)) / 10.1, abs(sin(az)) / 5.1)
    return -tan(radians(p.pitch)) >= (0.76 - 0.40) * inverse


def _unsupported(tape, optical, event):
    if event.get("evidence") not in {
        "lost_flight",
        "low_after_return",
        "delayed_peak",
        "interrupted_return",
    }:
        return False
    if event.get("start") is None or any(
        event.get(k) for k in ("manual", "confirmed", "scoreEligible", "impact")
    ):
        return False
    at = event["availableAt"]
    end = min(event["t"], event.get("end", event["t"]))
    i = bisect_right(tape.ready, at)
    if not i or tape.times[i - 1] < end:
        return False
    arc = tape.through(max(event["start"], end - 3), end)
    if len(arc) < 3 or any(_possibly_low(p) for p in arc):
        return False
    points = [p for p in arc if p.depth > 0 and p.t >= end - 1.4]
    if not points:
        return True
    players = list(_players(optical, end - 1.51, end + 0.11, at))
    return not any(_near(players, p) for p in points)


def filter_airborne(tape, optical, calls, removed):
    kept, rejected = [], list(removed)
    for event in calls:
        if _unsupported(tape, optical, event):
            rejected.append(
                dict(event, reason="airborne_uncertain", check="no_low_or_receiver")
            )
        else:
            kept.append(event)
    return kept, sorted(rejected, key=lambda e: e["availableAt"])
