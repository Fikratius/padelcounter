"""Reconstruct one intact 30 Hz masked PLAI recording for the 2+2 renderer.

Use static landmarks and a frozen appearance model. Derive range from local
free flights. Never send the scene, input video or source times to the judge.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import plai_flash
from .plai_blue_court import positions
from .plai_intake_scene import geometry
from .plai_native_identity import clean, recover
from .plai_quartet import digest
from .plai_sparse_recover import stabilize
from .plai_sparse_scene import _people, _pin


def frames(path, *, people_only=False):
    """Decode exactly one native exposure per tick, rejecting missed ticks."""
    import av

    with av.open(
        str(path), format="mov", options={"protocol_whitelist": "file"}
    ) as reader:
        if len(reader.streams) != 1 or len(reader.streams.video) != 1:
            raise ValueError("Expected one silent video track")
        stream = reader.streams.video[0]
        if (stream.width, stream.height) != (960, 540) or stream.average_rate != 30:
            raise ValueError("Expected a 960x540 image at 30 Hz")
        stream.codec_context.thread_count = 2
        count = 0
        for frame in reader.decode(stream):
            if (
                (frame.width, frame.height) != (960, 540)
                or frame.time is None
                or abs(frame.time - count / 30) > 0.001
            ):
                raise ValueError("Broken video clock or resolution")
            count += 1
            if people_only:
                # The first pass checked every mask. No resampling of unneeded frames.
                if (count - 1) % 4 == 0:
                    yield frame, None
                continue
            image = frame.reformat(format="yuv444p")
            planes = [
                np.frombuffer(
                    plane, dtype=np.uint8, count=image.height * plane.line_size
                ).reshape(image.height, plane.line_size)[:, : image.width]
                for plane in image.planes
            ]
            for mask in (planes[0][:153, :337], planes[0][:83, 623:]):
                if mask.mean() > 18 or mask.max() > 48:
                    raise ValueError("Missing display masks")
            yield frame, planes
        if not count or count != stream.frames:
            raise ValueError("Partial recording")


def observe(path, cam, model, *, spots=None):
    """Stream planar pixels to the existing candidate detector, without raw dumps."""
    import cv2

    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        binary = root / "flash"
        packets = root / "packets.txt"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                str(Path(plai_flash.__file__).with_suffix(".cpp")),
                "-o",
                str(binary),
            ],
            check=True,
        )
        sample = []
        with (
            packets.open("xb") as output,
            subprocess.Popen(
                [str(binary)], stdin=subprocess.PIPE, stdout=output
            ) as proc,
        ):
            count = 0
            for i, (frame, yuv) in enumerate(frames(path)):
                if i % 450 == 0:
                    sample.append(frame.to_ndarray(format="bgr24"))
                for plane in yuv:
                    proc.stdin.write(memoryview(np.ascontiguousarray(plane)))
                count += 1
        if proc.returncode:
            raise ValueError("Missing pixel packets")
        with packets.open() as stream:
            candidates = plai_flash.scored(model, stream)
            if spots is not None:
                # Keep competing detections only for offline net ranging.
                spots.extend(candidates)
                candidates = spots
            tracks = list(plai_flash.track(candidates))
        with packets.open() as stream:
            if sum(1 for _ in stream) != count:
                raise ValueError("Temporal detector lost a frame")
    bg = np.median(sample, axis=0).astype("uint8")
    people = []
    for frame, _ in frames(path, people_only=True):
        people.append(_people(cam, frame.to_ndarray(format="bgr24"), bg))
    ts = np.arange(len(people)) * 4 / 30
    return tracks, [[float(t), p] for t, p in zip(ts, stabilize(ts, people))], count


def run(
    video,
    model,
    marks,
    output,
    *,
    guard_identity=False,
    net_plane=False,
    measured_flights=False,
    observed_continuity=False,
):
    if observed_continuity:
        measured_flights = True
        net_plane = True
    marks_pin = digest(marks)
    config = json.loads(marks.read_bytes())
    if set(config) != {"marks", "videoSha256", "appearanceSha256"}:
        raise ValueError("Expected only static landmarks and two file hashes")
    for key, path in [("videoSha256", video), ("appearanceSha256", model)]:
        _pin(path, config[key])
    cam, rms = geometry(config["marks"])
    spots = [] if net_plane or measured_flights else None
    tracks, people, n = observe(video, cam, json.loads(model.read_bytes()), spots=spots)
    options = {"metric_contacts": True} if measured_flights else {}
    scene = positions(cam, tracks, n, **options)
    if guard_identity:
        filtered = clean(tracks)
        skipped = {r["frame"] for r in tracks} - {r["frame"] for r in filtered}
        alternate = positions(cam, filtered, n, **options) if skipped else scene
        recover(cam, scene, alternate, skipped)
    if net_plane:
        from .plai_competing import refine as keep_flight
        from .plai_net_plane import refine

        refine(cam, scene, spots, people)
        keep_flight(cam, scene, spots, people)
    if measured_flights:
        from .plai_measured_gap import refine as fill_measured

        fill_measured(cam, scene, spots)
    if observed_continuity:
        from .plai_observed_bridge import refine as bridge
        from .plai_observed_tail import refine as extend

        bridge(cam, scene, spots)
        extend(cam, scene, spots)
    scene.update(
        people=people,
        audioUsed=False,
        overlayMasked=True,
        wallMasked=True,
        start=0,
        end=n / 30,
        landmarkRmsPx=rms,
        marksSha256=marks_pin,
        videoSha256=config["videoSha256"],
        appearanceSha256=config["appearanceSha256"],
    )
    _pin(marks, marks_pin)
    _pin(video, config["videoSha256"])
    _pin(model, config["appearanceSha256"])
    with output.open("x") as stream:
        json.dump(scene, stream, separators=(",", ":"), allow_nan=False)
    return scene["coverage"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "model", "marks", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument(
        "--guard-identity",
        action="store_true",
        help="Offline only. Recover measured neighbours of isolated off-track flashes.",
    )
    cli.add_argument(
        "--net-plane",
        action="store_true",
        help="Recover observed net approaches and drops from competing source detections",
    )
    cli.add_argument(
        "--measured-flights",
        action="store_true",
        help="Fit court-height turns and confirm short flight extensions on observed pixels",
    )
    cli.add_argument(
        "--observed-continuity",
        action="store_true",
        help="Require additional observed source rays around short occlusions "
        "(enables --net-plane and --measured-flights)",
    )
    print(json.dumps(run(**vars(cli.parse_args()))))
