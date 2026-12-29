"""Flag short stereo-to-stereo or stereo-to-ray jumps in quartet packets.

Distance gates are heuristics, not measurements of ball speed. A conflict
implicates both ends of a link. Neither observation is deleted, corrected or
used to change a score. Run with an optical JSONL path to emit JSONL on stdout.
"""

import argparse
import json
from math import dist, hypot, inf, isfinite
from pathlib import Path

from .plai_ray_range import RangeTracker
from .plai_rig_exchange import bearing

MAX_GAP = 0.2
SPEED_MPS = 45.0
MARGIN_M = 0.7


def _distance(point, ray):
    """Minimum distance to the forward half-line, in the net coordinate frame."""
    origin, direction = ray["origin"], ray["direction"]
    dot = sum((x - o) * d for x, o, d in zip(point, origin, direction, strict=True))
    scale = max(0.0, dot / sum(d * d for d in direction))
    return dist(point, [o + scale * d for o, d in zip(origin, direction, strict=True)])


def conflicts(rows):
    """Consume time-ordered raw observations, reporting conflicts on release."""
    check = RangeTracker()
    previous = None
    last_t = last_ready = -inf
    for row in rows:
        t, ready, rays = row["t"], row["readyAt"], row["candidates"]
        if (
            not isfinite(t)
            or not isfinite(ready)
            or not 0 <= t <= ready
            or t <= last_t
            or ready < last_ready
        ):
            raise ValueError("Invalid acquisition or release clock")
        check._check(rays, t, ready)
        if any(
            abs(hypot(*r["direction"]) - 1) > 0.001
            or r["camera"] not in (str(r["side"]) + ":0", str(r["side"]) + ":1")
            for r in rays
        ):
            raise ValueError("Invalid quartet ray")
        last_t, last_ready = t, ready
        if not rays:
            continue
        b = bearing(t, rays)
        xyz = (
            (b.side * b.depth, b.lateral, b.height) if b and isfinite(b.depth) else None
        )
        ids = [q["observationId"] for q in rays]
        if previous and t - previous[0] <= MAX_GAP + 1e-8:
            stamp, point, support = previous
            bound = MARGIN_M + SPEED_MPS * (t - stamp)
            # If several bearings disagree, flag only when all are out of reach.
            gap = dist(point, xyz) if xyz else min(_distance(point, r) for r in rays)
            if gap > bound:
                yield {
                    "t": t,
                    "readyAt": ready,
                    "fromT": stamp,
                    "fromIds": support,
                    "toIds": ids,
                    "method": "stereo_to_stereo" if xyz else "stereo_to_ray",
                    "distanceM": gap,
                    "limitM": bound,
                    "ambiguous": True,
                    "scoreEligible": False,
                }
        # A flagged pair remains available for checking the next link.
        if xyz:
            previous = t, xyz, ids


def review(path):
    with path.open() as stream:
        header = json.loads(next(stream))
        if header.get("schema") != "swoosh-rays-v1" or header.get("fps") not in (
            30,
            50,
        ):
            raise ValueError("Expected quartet optical stream")
        yield from conflicts(map(json.loads, stream))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("optical", type=Path)
    for conflict in review(cli.parse_args().optical):
        print(json.dumps(conflict, allow_nan=False))
