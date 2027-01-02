"""One private 30 Hz test excerpt from the next unseen PLAI recording.

The order, offset and length are fixed before playback. No audio, score,
quality-of-play filters, automatic labels or training. Only masked frames
and recording provenance are retained.
"""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from .plai_intake_probe import (
    eligible,
    inspect,
    notebook,
    receive,
    selected,
    silent_copy,
)
from .plai_native_review import downsample

SECONDS = 180
WINDOWS = (SECONDS, 600)


def check_window(seconds):
    """The duration is chosen before intake, never from observed rallies."""
    if type(seconds) is not int or seconds not in WINDOWS:
        raise ValueError("Expected a preselected 180 or 600 second excerpt")
    return seconds


def candidates(catalog, after, seen):
    """Continue after the last intake, without revisiting reserved or seen IDs."""
    pool = [selected(catalog, i) for i in range(len(catalog) - 14)]
    if after not in pool or not set(seen).issubset(pool):
        raise ValueError("Cursor or seen source outside the review pool")
    start = pool.index(after) + 1
    return [s for s in pool[start:] + pool[: start - 1] if s not in seen][:8]


def window(frames, start, count):
    first = None
    n = 0
    for frame in frames:
        if frame.time is None:
            raise ValueError("Missing exposure time")
        if frame.time < start:
            if first is not None:
                raise ValueError("Source clock moved backward")
            continue
        if first is None:
            first = frame.time
            if first - start > 0.04:
                raise ValueError("Requested first exposure missing")
        if abs(frame.time - first - n / 30) > 0.003:
            raise ValueError("Broken 30 Hz clock")
        yield n, first, frame
        n += 1
        if n == count:
            return
    raise ValueError("Incomplete excerpt")


class DarkWindow(ValueError):
    """The entire fixed excerpt is effectively black below the display masks."""


def exposed(image):
    """Check luma on the masked, downsized picture, irrespective of motion."""
    import numpy as np

    plane = image.planes[0]
    y = np.frombuffer(plane, dtype=np.uint8).reshape(image.height, plane.line_size)
    # Ignore padding and both display regions. Even a dim, empty court
    # should show a small fraction of visible lines, walls or playing area.
    field = y[168:, : image.width]
    return np.count_nonzero(field >= 60) >= 0.01 * field.size


def extract(video, movie, seconds, *, window_seconds=SECONDS):
    import av

    check_window(window_seconds)
    start = int(0.20 * seconds)
    with (
        av.open(
            str(video), format="mov", options={"protocol_whitelist": "file"}
        ) as src,
        av.open(str(movie), "w", format="mp4") as out,
    ):
        track = src.streams.video[0]
        if len(src.streams) != 1 or (track.width, track.height) != (1920, 1080):
            raise ValueError("Expected silent 1080p source")
        track.codec_context.thread_count = 2
        src.seek(int(start / track.time_base), stream=track)
        writer = out.add_stream("libx264", rate=30)
        writer.width, writer.height, writer.pix_fmt = 960, 540, "yuv420p"
        writer.options = {"crf": "20", "preset": "veryfast", "threads": "2"}
        visible = 0
        for n, first, frame in window(src.decode(track), start, 30 * window_seconds):
            image = downsample(frame)
            if n % 30 == 0:
                visible += int(exposed(image))
            image.pts = n
            for packet in writer.encode(image):
                out.mux(packet)
        for packet in writer.encode():
            out.mux(packet)
    if not visible:
        raise DarkWindow("No exposed court area in the fixed one-second samples")
    with movie.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return {
        "first": first,
        "end": first + window_seconds,
        "exposedSamples": visible,
        "frames": n + 1,
        "fps": 30,
        "overlayMasked": True,
        "wallMasked": True,
        "maskedSha256": digest,
    }


def run(root, after, seen, catalog, *, window_seconds=SECONDS):
    check_window(window_seconds)
    order = candidates(catalog, after, seen)
    report = {
        "after": after,
        "seen": list(seen),
        "order": order,
        "downloaded": False,
        "windowSeconds": window_seconds,
        "training": False,
        "audioUsed": False,
        "automaticLabels": False,
        "attempts": [],
    }
    transfers = 0
    for source in order:
        if transfers == 2:
            break
        print("Review candidate", source, flush=True)
        status = {"source": source}
        report["attempts"].append(status)
        if eligible(source) is False:
            status["status"] = "duration"
            continue
        transfers += 1
        with tempfile.TemporaryDirectory() as tmp:
            raw, silent, movie = (
                Path(tmp) / s for s in ("source.mp4", "silent.mp4", "masked.mp4")
            )
            if not receive(raw, source):
                status["status"] = "unavailable"
                continue
            try:
                silent_copy(raw, silent)
                info = inspect(silent)
                excerpt = extract(
                    silent, movie, info["seconds"], window_seconds=window_seconds
                )
            except (ValueError, TypeError, IndexError, OSError) as exc:
                status.update(status="invalid_media", error=type(exc).__name__)
                continue
            with (
                movie.open("rb") as inp,
                (root / ("masked" + source + ".mp4")).open("xb") as out,
            ):
                shutil.copyfileobj(inp, out)
            status["status"] = "sampled"
            report.update(info, source=source, downloaded=True, **excerpt)
            break
    with (root / "unseen.json").open("x") as f:
        json.dump(report, f, allow_nan=False)
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("after")
    p.add_argument("output", type=Path)
    p.add_argument("--seen", action="append", default=[])
    p.add_argument("--window-seconds", type=int, choices=WINDOWS, default=SECONDS)
    p.add_argument(
        "--refresh-queue",
        action="store_true",
        help="Refresh the public channel after exhausting the pinned catalogue",
    )
    args = p.parse_args()
    book = notebook(
        unseen=(args.after, args.seen),
        review_seconds=args.window_seconds,
        refresh_queue=args.refresh_queue,
    )
    with args.output.open("x") as stream:
        json.dump(book, stream)
