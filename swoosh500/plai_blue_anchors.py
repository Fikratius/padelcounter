"""Produce a five-minute gravity-only scene for plai_deep_court.

Use this on masked PLAI blue-court clips with too few moving anchors to
fit the local depth model in plai_blue_court. Keep its camera, player
extraction and gravity fit. Do not fit any depth model or extend a flight.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .plai_blue_court import geometry, players
from .plai_depth_prior import motion
from .plai_flash import LAG
from .plai_flash_scene import gravity, merge
from .plai_scene_extend import check_rays, measurements

FRAMES = 9000
FPS = 30
FIELDS = {
    "frame",
    "t",
    "x",
    "y",
    "readyFrame",
    "appearance",
    "provenance",
    "scoreEligible",
}


def candidates(rows):
    """Accept only packets produced by plai_flash track on this clock."""
    for row in rows:
        if (
            not isinstance(row, dict)
            or set(row) != FIELDS
            or type(row["frame"]) is not int
            or type(row["readyFrame"]) is not int
            or not row["frame"] + LAG == row["readyFrame"] < FRAMES
            or any(
                type(row[k]) not in (int, float) or not math.isfinite(row[k])
                for k in ("x", "y", "t", "appearance")
            )
            or not 0 <= row["appearance"] <= 1
            or (row["x"] < 340 and row["y"] < 155)
            or (row["x"] >= 620 and row["y"] < 90)
        ):
            raise ValueError("Expected a masked flash candidate")
        yield row


def positions(cam, rows):
    scene = dict(
        source="PLAI",
        offline=True,
        physicalCapture=False,
        scoreEligible=False,
        synthetic=True,
        calibrationCertified=False,
        positions=[[float(t), None] for t in np.arange(FRAMES) / FPS],
    )
    pts, xyz, pixels = measurements(scene, candidates(rows), cam)
    ids = np.flatnonzero(np.isfinite(pixels[:, 0]))
    if len(ids) < 200:
        raise ValueError("Too few observed rays")
    xy = pixels[ids]
    anchors = merge(pts[ids], gravity(cam, ids, pts[ids], xy, cam.rays(xy)))
    if not anchors:
        raise ValueError("No consistent gravity anchors")
    provenance = [None] * FRAMES
    for j, point in anchors.items():
        i = ids[j]
        xyz[i] = point
        scene["positions"][i][1] = xyz[i].tolist()
        provenance[i] = "gravity_anchor"
    # This count is diagnostic. No training occurs even above the local fit threshold.
    moving = motion(ids, xy)[-1]
    scene.update(
        provenance=provenance,
        coverage=dict(
            frames=FRAMES,
            observations=len(ids),
            gravityAnchors=len(anchors),
            movingAnchors=int((moving & np.isfinite(xyz[ids, 0])).sum()),
            estimatedDepths=0,
            renderedPositions=len(anchors),
            maxReprojectionPx=check_rays(cam, xyz, pixels),
        ),
    )
    return scene


def run(video, track, output):
    camera, rms = geometry()
    with track.open() as src:
        scene = positions(camera, map(json.loads, src))
    # players validates silence, masks, frame count and cadence before we publish.
    scene.update(
        people=players(camera, video),
        audioUsed=False,
        landmarkRmsPx=rms,
        start=0,
        end=FRAMES // FPS,
        calibrationCertified=False,
    )
    with output.open("x") as out:
        json.dump(scene, out, allow_nan=False, separators=(",", ":"))
    print(json.dumps(scene["coverage"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("video", "track", "output"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
