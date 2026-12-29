"""Causal reachability checks on the virtual cameras' released observations.

An impossible stereo jump can be depth noise. Require two recent stereo
anchors before dropping any observation. Keep angularly consistent rays
and never change a player, timestamp, origin or direction.
"""

import argparse
import json
from math import dist, hypot, inf, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from . import rig_input
from .plai_ray_conflict import MARGIN_M, MAX_GAP, SPEED_MPS, _distance
from .plai_ray_range import RangeTracker
from .plai_rig_exchange import bearing
from .plai_rig_judge import HEADER


def _limit(dt):
    return MARGIN_M + SPEED_MPS * dt


def _drop(previous, rays, xyz, t):
    at, point, prior = previous
    limit = _limit(t - at)
    offsets = [_distance(point, ray) for ray in rays]
    distance = dist(point, xyz) if xyz else min(offsets)
    if distance <= limit:
        return None
    bad = []
    if all(offset > limit for offset in offsets):
        bad = rays
    elif xyz and distance > 2 * limit and t - at <= 0.08:
        # A depth jump plus one stable sightline and one diverging ray.
        # Compare direction changes from the same lens, never across lenses.
        changes = [
            dist(prior[r["camera"]], r["direction"]) if r["camera"] in prior else inf
            for r in rays
        ]
        if min(changes) < 0.035 and 0.07 < max(changes) < inf:
            bad = [rays[changes.index(max(changes))]]
    return distance, limit, bad


def clean(source: Path, dest: Path) -> dict:
    """Write a new optical journal, returning counts and per-conflict evidence."""
    if not rig_input.simulated():
        raise ValueError("Reachability filtering requires virtual quartet packets")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=dest.parent) as directory:
        stage = Path(directory) / "optical.jsonl"
        report = _write(source, stage)
        # Publish only a complete journal. Never replace an existing output.
        dest.hardlink_to(stage)
        return report


def _write(source, dest):
    report = {
        "schema": "quartet-ray-identity-v1",
        "frames": 0,
        "conflicts": 0,
        "removedRows": 0,
        "removedObservations": 0,
        "audit": [],
        "scoreEligible": False,
    }
    previous = support = None
    last_ready = -inf
    check = RangeTracker()
    with source.open("rb") as stream, dest.open("xb") as out:
        first = next(stream, b"")
        head = json.loads(first)
        if (
            not isinstance(head, dict)
            or set(head) != HEADER
            or head["schema"] != "swoosh-rays-v1"
            or not rig_input.valid_clock(head)
            or head["fps"] not in (30, 50)
            or head["mountSide"] != 1
            or not isfinite(head["start"])
            or head["start"] < 0
        ):
            raise ValueError("Expected four virtual cameras")
        out.write(first)
        for i, raw in enumerate(stream):
            row = json.loads(raw)
            t, ready, rays = row["t"], row["readyAt"], row["candidates"]
            if (
                not isfinite(ready)
                or not isfinite(t)
                or set(row) - {"t", "readyAt", "candidates", "players"}
                or not abs(t - head["start"] - i / head["fps"]) < 1e-6
                or not t <= ready <= t + 0.361
                or ready < last_ready
            ):
                raise ValueError("Invalid quartet row or clock")
            check._check(rays, t, ready)
            if any(
                abs(hypot(*r["direction"]) - 1) > 0.001
                or r["side"] * r["direction"][0] <= 0
                or r["camera"] not in (str(r["side"]) + ":0", str(r["side"]) + ":1")
                or rig_input.height_error(r["origin"][2])
                for r in rays
            ):
                raise ValueError("Invalid quartet ray")
            report["frames"] += 1
            last_ready = ready
            b = bearing(t, rays)
            if b is None:
                out.write(raw)
                continue
            xyz = (b.side * b.depth, b.lateral, b.height) if isfinite(b.depth) else None
            if previous and t - previous[0] > MAX_GAP + 1e-8:
                previous = support = None
            conflict = _drop(previous, rays, xyz, t) if previous else None
            if conflict:
                distance, limit, bad = conflict
                if support is None:
                    bad = []
                ids = [r["observationId"] for r in bad]
                report["conflicts"] += 1
                report["audit"].append(
                    {
                        "t": t,
                        "readyAt": ready,
                        "fromT": previous[0],
                        "supportT": support,
                        "distanceM": distance,
                        "limitM": limit,
                        "toIds": [r["observationId"] for r in rays],
                        "removedIds": ids,
                        "reason": (
                            "unreachable" if len(bad) == len(rays) else "diverging_lens"
                        )
                        if bad
                        else "ambiguous",
                    }
                )
                if bad:
                    row["candidates"] = [
                        r for r in rays if r["observationId"] not in ids
                    ]
                    raw = (
                        json.dumps(row, separators=(",", ":"), allow_nan=False).encode()
                        + b"\n"
                    )
                    report["removedRows"] += 1
                    report["removedObservations"] += len(ids)
                elif xyz:
                    # Neither end is trusted for subsequent suppressions.
                    support = previous = None
            elif xyz:
                support = previous[0] if previous and t - previous[0] <= 0.08 else None
                previous = t, xyz, {r["camera"]: r["direction"] for r in rays}
            out.write(raw)
    if not report["frames"]:
        raise ValueError("Empty optical journal")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path)
    print(json.dumps(clean(**vars(cli.parse_args())), allow_nan=False))
