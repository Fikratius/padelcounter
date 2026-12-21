"""Synchronized 2x2 preview of a rendered episode, using only video and optional detector output.

python -m benchmark.twin.review EPISODE preview.mp4 [--tracks tracks.jsonl]
python -m benchmark.twin.review EPISODE frame.png --tick 80 [--tracks tracks.jsonl]
"""
import argparse
from contextlib import ExitStack
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np


NAMES = ("C1", "C2", "C3", "C4")
W, H = 640, 400


def load_tracks(path, episode, spec):
    """No label or event fields are used. One normalized detection per camera."""
    match = None
    with Path(path).open(encoding="utf-8") as src:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row["id"]) != episode:
                continue
            if match is not None:
                raise ValueError(f"duplicate episode {episode} in tracks")
            for key in ("fps", "mount"):
                if key in row and row[key] != spec[key]:
                    raise ValueError(f"inconsistent {key} for {episode}")
            match = np.asarray(row["frames"], dtype=np.float64)
    if match is None:
        raise ValueError(f"missing detector tracks for {episode}")
    if match.shape != (spec["count"], 4, 3) or not np.isfinite(match).all():
        raise ValueError("expected one [u,v,prob] per frame and camera")
    missing = (match == [-1, -1, 0]).all(-1)
    valid = (match >= 0).all(-1) & (match <= 1).all(-1) & (match[..., 2] > 0)
    if not (missing | valid).all():
        raise ValueError("invalid normalized coordinates or probability")
    return match


def draw(tile, i, detection, tick, fps):
    u, v, p = detection
    accent = (230, 215, 83) if i < 2 else (131, 242, 188)
    ink = (22, 21, 14)
    aa = cv2.LINE_AA
    font = cv2.FONT_HERSHEY_DUPLEX
    # Draw only inside this camera's tile, including at the frame edges.
    cv2.rectangle(tile, (9, 9), (194, 35), ink, -1)
    cv2.rectangle(tile, (9, 9), (12, 35), accent, -1)
    cv2.putText(tile, NAMES[i], (20, 28), font, .5, accent, 1, aa)
    cv2.putText(tile, "MESH" if i < 2 else "DIRECT", (57, 28), font, .45, (221, 225, 228), 1, aa)
    cv2.putText(tile, f"{p:.2f}" if p else "--", (141, 28), font, .5,
                (90, 237, 255) if p else (144, 151, 155), 1, aa)
    if i == 0:
        cv2.rectangle(tile, (W-202, 9), (W-10, 35), ink, -1)
        cv2.putText(tile, f"SIM  {tick:04d}   {tick/fps:.3f}s", (W-193, 28),
                    font, .46, (221, 225, 228), 1, aa)
    if p:
        x = min(W-1, round(u*W))
        y = min(H-1, round(v*H))
        # Hollow reticle leaves small balls unobscured. No extrapolation.
        for color, thickness in ((ink, 4), ((65, 227, 255), 2)):
            cv2.circle(tile, (x, y), 14, color, thickness, aa)
            for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                cv2.line(tile, (x+dx*17, y+dy*17), (x+dx*22, y+dy*22), color, thickness, aa)


def decode_segment(container,stream,start,fps):
    if start:
        container.seek(int(Fraction(start,fps)/stream.time_base),stream=stream,backward=True)
    for frame in container.decode(stream):
        if frame.pts is None or frame.time*fps>=start-.25:
            yield frame


def compose(sources, spec, tracks=None, tick=None, start=0, stop=None):
    """Decode by video PTS, preserving rendered blackout frames and exposure skew."""
    with ExitStack() as stack:
        decoders = []
        if tick is not None:
            start,stop = tick,tick+1
        if stop is None:
            stop = spec['count']
        for source in sources:
            container = stack.enter_context(av.open(str(source)))
            stream = container.streams.video[0]
            if (stream.codec_context.width, stream.codec_context.height) != (spec["width"], spec["height"]):
                raise ValueError(f"resolution mismatch in {source}")
            stream.codec_context.thread_count = 1
            decoders.append(decode_segment(container,stream,start,spec['fps']))
        for index in range(start,stop):
            mosaic = np.empty((2*H, 2*W, 3), np.uint8)
            for i, decoder in enumerate(decoders):
                frame = next(decoder, None)
                if frame is None or frame.pts is None or abs(frame.time * spec["fps"] - index) > .25:
                    raise ValueError(f"missing or unsynchronized {NAMES[i]} at tick {index}")
                x, y = (i % 2)*W, (i // 2)*H
                tile = mosaic[y:y+H, x:x+W]
                gray = cv2.resize(frame.to_ndarray(format="gray"), (W, H), interpolation=cv2.INTER_AREA)
                cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR, dst=tile)
                if tracks is not None:
                    draw(tile, i, tracks[index, i], index, spec["fps"])
            yield index, mosaic
        if stop==spec['count'] and any(next(decoder, None) is not None for decoder in decoders):
            raise ValueError("unexpected extra frames beyond video.json count")


def review(episode, output, tracks=None, tick=None, start=0, stop=None):
    episode, output = Path(episode), Path(output)
    sources = [episode / f"{name}.mp4" for name in NAMES]
    spec = json.loads((episode / "video.json").read_text())
    fps, count = spec["fps"], spec["count"]
    if stop is None:
        stop = count
    if not 0<=start<stop<=count or tick is not None and (start!=0 or stop!=count):
        raise ValueError('use --tick or a valid [--start, --stop) range')
    if fps not in (30, 50, 100) or not isinstance(count, int) or count <= 0:
        raise ValueError("invalid capture clock")
    if any((c["name"], c["mesh"]) != (name, i < 2)
           for i, (name, c) in enumerate(zip(NAMES, spec["cameras"], strict=True))):
        raise ValueError("expected C1 C2 through mesh and C3 C4 direct")
    if output.resolve() in {p.resolve() for p in sources}:
        raise ValueError("refusing to overwrite an input video")
    ext = output.suffix.lower()
    if tick is None and ext != ".mp4":
        raise ValueError("expected output.mp4 or use --tick for stills")
    if tick is not None and (not 0 <= tick < count or ext not in (".png", ".jpg", ".jpeg")):
        raise ValueError(f"expected a PNG or JPEG with --tick from 0 to {count-1}")
    data = load_tracks(tracks, episode.name, spec) if tracks else None
    output.parent.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    with TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / output.name
        frames = compose(sources, spec, data, tick, start, stop)
        if tick is None:
            with av.open(str(target), "w", options={"movflags": "+faststart"}) as dest:
                stream = dest.add_stream("libx264", rate=fps)
                codec = stream.codec_context
                codec.width, codec.height = 2*W, 2*H
                codec.thread_count = 2
                codec.pix_fmt = "yuv420p"
                codec.options = {"preset": "veryfast", "crf": "17", "g": str(fps)}
                for index, image in frames:
                    frame = av.VideoFrame.from_ndarray(image, format="bgr24")
                    frame.pts = index-start
                    frame.time_base = Fraction(1, fps)
                    for packet in stream.encode(frame):
                        dest.mux(packet)
                for packet in stream.encode():
                    dest.mux(packet)
        else:
            for _, image in frames:
                if not cv2.imwrite(str(target), image):
                    raise OSError(f"could not write image {output}")
        target.replace(output)
    print(output, f"{2*W}x{2*H}", f"{stop-start} frames at {fps} fps" if tick is None else f"tick {tick}",
          "detector overlay" if data is not None else "clean")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tracks", type=Path, help="detector JSONL with id matching episode folder")
    parser.add_argument("--tick", type=int, help="zero-based frame number for PNG/JPEG output")
    parser.add_argument("--start",type=int,default=0,help="first tick in video preview")
    parser.add_argument("--stop",type=int,help="first excluded tick in video preview")
    review(**vars(parser.parse_args()))
