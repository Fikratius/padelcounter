"""Build a private CPU notebook for one short recording from an accepted intake.

Preserve the continuous 30 Hz prefix, including non-play. Export a single silent
half-resolution MP4 with both displays masked before scaling. Report breaks. No scores, court
labels or detector weights enter the notebook. No schedule or auto-training.
"""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from .plai_intake_probe import notebook, receive, selected, silent_copy


def validate(source, pin, catalog):
    if source not in {selected(catalog, i) for i in range(len(catalog) - 14)}:
        raise ValueError("Not a review source")
    if len(pin) != 64 or any(c not in "0123456789abcdef" for c in pin):
        raise ValueError("Expected SHA-256 of the silent source")


def downsample(frame):
    """Black out both native rectangles on a private copy of all three planes."""
    import av
    from fractions import Fraction

    if (frame.width, frame.height) != (1920, 1080):
        raise ValueError("Geometry changed within recording")
    raw = frame.to_ndarray(format="yuv420p").copy()
    y = raw[:1080]
    y[:320, :688] = y[:192, 1232:] = 16
    for uv in raw[1080:].reshape(2, 540, 960):
        uv[:160, :344] = uv[:96, 616:] = 128
    clean = av.VideoFrame.from_ndarray(raw, format="yuv420p")
    image = clean.reformat(
        width=960, height=540, format="yuv420p", interpolation="BILINEAR"
    )
    image.time_base = Fraction(1, 30)
    return image


def masked(video, output, pin):
    import av

    with video.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != pin:
            raise ValueError("The source differs from the first intake")
    with av.open(
        str(video), format="mov", options={"protocol_whitelist": "file"}
    ) as reader:
        track = reader.streams.video[0]
        if (
            len(reader.streams) != 1
            or (track.width, track.height) != (1920, 1080)
            or not 750 <= float(track.duration * track.time_base) <= 1200
        ):
            raise ValueError("Expected a silent 12.5 to 20 minute PLAI recording")
        duration = float(track.duration * track.time_base)
        track.codec_context.thread_count = 2
        with av.open(str(output), "w", format="mp4") as out:
            writer = out.add_stream("libx264", rate=30)
            writer.width, writer.height, writer.pix_fmt = 960, 540, "yuv420p"
            writer.options = {"crf": "20", "preset": "veryfast", "threads": "2"}
            count = 0
            first = stop = None
            for frame in reader.decode(track):
                if not count:
                    first = frame.time
                if frame.time is None or first is None:
                    raise ValueError("Missing source clock")
                if count >= 36000 or abs(frame.time - first - count / 30) > 0.003:
                    stop = frame.time
                    break
                f = downsample(frame)
                f.pts = count
                for packet in writer.encode(f):
                    out.mux(packet)
                count += 1
                if count % 3000 == 0:
                    print("Masked exposures", count, flush=True)
            for packet in writer.encode():
                out.mux(packet)
            if not count:
                raise ValueError("Empty recording")
    info = dict(
        first=first,
        frames=count,
        firstExcluded=stop,
        end=first + count / 30,
        duration=duration,
        audioUsed=False,
        overlayMasked=True,
        wallMasked=True,
        videoSha256=pin,
    )
    print("Native coverage", info, flush=True)
    return info


def run(root, source, pin, catalog):
    validate(source, pin, catalog)
    with tempfile.TemporaryDirectory() as tmp:
        raw, silent, movie = (
            Path(tmp) / name for name in ("source.mp4", "silent.mp4", "masked.mp4")
        )
        if not receive(raw, source):
            raise ValueError("Video unavailable")
        silent_copy(raw, silent)
        info = masked(silent, movie, pin)
        with (root / "native.json").open("x") as f:
            json.dump(info, f, allow_nan=False)
        with (
            movie.open("rb") as inp,
            (root / ("masked" + source + ".mp4")).open("xb") as out,
        ):
            shutil.copyfileobj(inp, out)


def build(report):
    catalog = json.loads(
        (Path(__file__).parent / "kaggle/plai-ten-v2/catalog.json").read_bytes()
    )
    source, pin = report["source"], report["videoSha256"]
    validate(source, pin, catalog)
    if (
        report.get("downloaded") is not True
        or report.get("audioUsed") is not False
        or not 750 <= report["seconds"] <= 1200
    ):
        raise ValueError("Expected a short, silent intake")
    return notebook(native_review=(source, pin))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("intake", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    book = build(json.loads(args.intake.read_bytes()))
    with args.output.open("x") as f:
        json.dump(book, f)
