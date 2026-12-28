"""Optional masked native-resolution extension of a PLAI 164 deep-court scene.

Only the renderer may consume this offline geometry. Re-render the quartet
before any inference. The local range model is fitted to earlier estimates
within the clip. Its validation checks agreement, not physical ground truth.
"""

import argparse
import json
from pathlib import Path
import numpy as np

from . import plai_native as native
from .plai_blue_court import geometry, project
from .plai_scene_extend import check_rays

FRAMES = 9000


def packets(lines):
    """Convert native crop (600,190,720,360) pixel centres to the blue court."""
    ids, xy, raw = native.packets(lines, FRAMES)
    xy[:, 1] += 190 / 2
    x, y = xy.T
    # Validate the actual input mask in native crop coordinates. The first
    # unmasked pixel can project a quarter pixel into the downsampled mask.
    # Discard it instead of retaining it or failing the entire recording.
    u, v = raw[:, 1:3].T
    if np.any(((u < 88) & (v < 130)) | ((u >= 632) & (v < 2))) or np.any(
        raw[:, 5] <= 0
    ):
        raise ValueError("Invalid or masked native component")
    keep = ~(((x < 344) & (y < 160)) | ((x >= 616) & (y < 96)))
    return ids[keep], xy[keep], raw[keep]


def isolated(obs):
    """Require six observations with low motion in the surrounding pixels."""
    ids, xy, features, confidence = obs
    if len(ids) < 6:
        raise ValueError("Insufficient native observations")
    dt = np.diff(ids)
    velocity = np.diff(xy, axis=0) / dt[:, None]
    speed = np.linalg.norm(velocity, axis=1)
    broken = (dt > 2) | (speed > 32)
    change = np.linalg.norm(np.diff(velocity, axis=0), axis=1)
    broken[1:] |= (change > 1.45 + 0.22 * np.maximum(speed[1:], speed[:-1])) & ~broken[
        :-1
    ]
    keep = np.zeros(len(ids), bool)
    for run in np.split(np.arange(len(ids)), np.flatnonzero(broken) + 1):
        if len(run) < 6:
            continue
        start, end = run[0], run[-1]
        travel = np.linalg.norm(xy[end] - xy[start])
        if travel < 13 or travel / (ids[end] - ids[start]) < 1.28:
            continue
        # Columns of native.appearance. Reject shoes, clothing and large patches.
        size, noise, active = np.median(features[run][:, [4, 11, 14]], axis=0)
        if (
            size <= 52
            and noise <= 3
            and active <= 3
            and np.median(confidence[run]) >= 0.76
        ):
            keep[run] = True
    return tuple(v[keep] for v in obs)


def recover(cam, ts, xyz, tags, raw):
    obs = isolated(native.centres(cam, xyz, tags, raw))
    if len(obs[0]) < 120:
        raise ValueError("Insufficient isolated observations")
    updates, _ = native.reconstruct(cam, ts, xyz, tags, obs)
    # Validate against the measured native centres before any projection of
    # retained positions into the image. Never use old projections as new dots.
    pixels = np.full((len(ts), 2), np.nan)
    pixels[obs[0]] = obs[1]
    added = np.full_like(xyz, np.nan)
    for i, point in updates.items():
        if np.isfinite(xyz[i, 0]) or not np.isfinite(point).all() or point[1] < 10:
            raise ValueError("Invalid native extension")
        added[i] = point
    return updates, pixels, check_rays(cam, added, pixels)


def validate(cam, ts, xyz, tags, raw):
    """Hide every fourth ten-second block before fitting both models."""
    distances, errors, far = [], [], []
    for k in range(4):
        hide = np.arange(len(ts)) // 300 % 4 == k
        masked = xyz.copy()
        masked[hide] = np.nan
        updates, pixels, _ = recover(cam, ts, masked, tags, raw)
        keys = [i for i in updates if hide[i] and np.isfinite(xyz[i, 0])]
        if not keys:
            continue
        far.extend(xyz[keys, 1] > 10)
        distances.extend(np.linalg.norm(xyz[keys] - [updates[i] for i in keys], axis=1))
        errors.extend(np.linalg.norm(project(cam, xyz[keys]) - pixels[keys], axis=1))
    if not errors:
        raise ValueError("No hidden overlap")
    return dict(
        independentTruth=False,
        hiddenFar=int((xyz[:, 1] > 10).sum()),
        recoveredFar=int(sum(far)),
        overlap=len(errors),
        withinTwoPixels=int((np.array(errors) < 2).sum()),
        medianMetres=float(np.median(distances)),
        p90Metres=float(np.quantile(distances, 0.9)),
    )


def extend(scene, raw, verify=False):
    ts, xyz = native.source(scene)
    tags = np.array(scene["provenance"], object)
    if (
        len(ts) != FRAMES
        or np.max(abs(ts - np.arange(FRAMES) / 30)) > 1e-6
        or scene.get("audioUsed") is not False
        or not set(tags) <= {None, "gravity_anchor", "area_and_motion", "motion_prior"}
        or any((tag is None) == np.isfinite(row[0]) for tag, row in zip(tags, xyz))
    ):
        raise ValueError("Expected the original silent deep-court scene")
    cam, rms = geometry()
    if not abs(scene["landmarkRmsPx"] - rms) < 1e-3:
        raise ValueError("Unexpected camera geometry")
    check = validate(cam, ts, xyz, tags, raw) if verify else None
    updates, _, error = recover(cam, ts, xyz, tags, raw)
    for i, point in updates.items():
        xyz[i] = point
        tags[i] = "native_far"
    coverage = dict(
        scene["coverage"],
        renderedPositions=int(np.isfinite(xyz[:, 0]).sum()),
        estimatedDepths=scene["coverage"]["estimatedDepths"] + len(updates),
        far=int((xyz[:, 1] > 10).sum()),
        deep=int((xyz[:, 1] > 12).sum()),
        nativeAdded=len(updates),
        maxReprojectionPx=error,  # Only the newly recovered measurements.
    )
    positions = [
        [float(t), r.tolist() if np.isfinite(r[0]) else None] for t, r in zip(ts, xyz)
    ]
    return dict(
        scene, positions=positions, provenance=list(tags), coverage=coverage
    ), check


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("scene", "spots", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--check", type=Path)
    args = cli.parse_args()
    with args.spots.open() as stream:
        result, audit = extend(
            json.loads(args.scene.read_bytes()), packets(stream), bool(args.check)
        )
    with args.output.open("x") as dest:
        json.dump(result, dest, allow_nan=False, separators=(",", ":"))
    if args.check:
        with args.check.open("x") as dest:
            json.dump(audit, dest, allow_nan=False, indent=2)
    print(json.dumps(result["coverage"]))
