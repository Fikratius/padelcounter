"""Inspect locally staged MP4/MOV recordings. No source media is copied."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from fractions import Fraction
from pathlib import Path

from swoosh500.screen import ScreenError, probe

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "plai-private-intake-v1"
DEFAULT_ROI = (0.0, 0.0, .301, .235)  # court_video.planes privacy mask


def private_path(path):
    path = Path(path).expanduser().resolve()
    if path.is_relative_to(ROOT) or any((p / ".git").exists() for p in (path, *path.parents)):
        raise ValueError("use a private path outside any repository")
    return path


def parse_roi(text):
    roi = tuple(float(x) for x in text.split(","))
    if len(roi) != 4:
        raise ValueError("expected x,y,width,height")
    x, y, w, h = roi
    if not (0 <= x < x+w <= 1 and 0 <= y < y+h <= 1):
        raise ValueError("invalid normalized crop")
    return roi


def save_private(path, write):
    # NamedTemporaryFile creates files with mode 0600, including on failure.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            write(f)
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


class Sheets:
    """Two bounded canvases. Keep only one decoded frame at a time."""

    def __init__(self, n, roi):
        from PIL import Image
        self.roi, self.entries = roi, []
        self.cols = min(3, n)
        self.images = {}
        for kind, w, h in [("view", 512, 288), ("overlay", 400, 176)]:
            canvas = Image.new("RGB", (w*self.cols, (h+24)*math.ceil(n/self.cols)), "#101821")
            self.images[kind] = canvas, w, h

    def add(self, frame, seconds, rotation):
        from PIL import ImageDraw, ImageOps
        if self.entries and self.entries[-1]["pts"] >= frame.pts:
            return
        i = len(self.entries)
        # Scale before converting to RGB. Review crops can contain private
        # scoreboard text. They never serve as an input to the detector.
        scale = min(1., 1600/max(frame.width, frame.height))
        image = frame.to_image(width=max(1, round(frame.width*scale)),
                               height=max(1, round(frame.height*scale)))
        if rotation:
            image = image.rotate(rotation, expand=True)
        x, y, w, h = self.roi
        crop = image.crop((int(x*image.width), int(y*image.height),
                           math.ceil((x+w)*image.width), math.ceil((y+h)*image.height)))
        for kind, source in [("view", image), ("overlay", crop)]:
            canvas, width, height = self.images[kind]
            tile = ImageOps.contain(source, (width, height))
            left, top = i%self.cols*width, i//self.cols*(height+24)
            canvas.paste(tile, (left+(width-tile.width)//2, top+(height-tile.height)//2))
            ImageDraw.Draw(canvas).text((left+9, top+height+4), f"{i+1:02}   {seconds:9.3f} s    PTS {frame.pts}", fill="white")
        gray = image.resize((64, 36)).convert("L")
        self.entries.append({"pts": frame.pts, "seconds": round(seconds, 6),
                             "dark": gray.getextrema()[1] < 24,
                             "fingerprint": hashlib.sha256(gray.tobytes()).hexdigest()})

    def save(self, directory, digest):
        files = {}
        for kind, (canvas, _, _) in self.images.items():
            name = f"{digest}-{kind}.jpg"
            save_private(directory/name, lambda out: canvas.save(out, "JPEG", quality=86))
            files[kind] = name
        return files


def inspect(path, n, roi, full):
    import av
    meta = probe(path)  # Shared bounded ffprobe check and stream selection.
    if "mov" not in meta["container"].split(","):
        raise ScreenError("unexpected_container")
    duration, fps = meta["duration_s"], meta["fps"]
    if not fps or not math.isfinite(duration) or not math.isfinite(fps):
        raise ScreenError("invalid_time_base")
    full = full or duration <= 120
    flags = set()
    if abs(meta["width"]/meta["height"]-16/9) > .01:
        flags.add("unsupported_end_camera_aspect")
    if meta["rotation"]:
        flags.add("rotation_requires_normalization")
    opts = {"protocol_whitelist": "file", "enable_drefs": "0", "use_absolute_path": "0"}
    with av.open(str(path), format="mov", options=opts) as container:
        stream = container.streams[meta["stream_index"]]
        if stream.type != "video" or stream.time_base != Fraction(meta["time_base"]):
            raise ScreenError("stream_mismatch")
        stream.codec_context.thread_count = 1
        if stream.index != container.streams.video[0].index or len(container.streams.video) != 1:
            flags.add("select_video_stream")
        tb = float(stream.time_base)
        origin = stream.start_time
        if origin is None:
            origin = 0
            flags.add("unknown_time_origin")
        if origin:
            flags.add("nonzero_time_origin")
        count = min(n, max(1, int(duration*fps)))
        sheets = Sheets(count, roi)
        targets = [max(0, duration-1.5/fps)*i/max(1, count-1) for i in range(count)]
        checked = gaps = missing = 0
        shortest = longest = None
        samples = []
        for target in ([0] if full else targets):
            if not full and target:
                container.seek(origin+int(target/tb), stream=stream, backward=True, any_frame=False)
            previous = first = None
            size = attempts = 0
            for frame in container.decode(stream):
                attempts += 1
                if not full and attempts > 1200:
                    flags.add("seek_budget_exceeded")
                    break
                if frame.pts is None:
                    missing += 1
                    continue
                seconds = (frame.pts-origin)*tb
                if not full and seconds < target-1e-7:
                    continue
                if first is None:
                    first = seconds
                    if abs(first-target) > max(.15, 3/fps):
                        flags.add("late_window_start")
                if frame.is_corrupt:
                    flags.add("corrupt_frame")
                if (frame.width, frame.height) != (meta["width"], meta["height"]):
                    flags.add("resolution_change")
                if previous is not None:
                    step = frame.pts-previous
                    if step <= 0:
                        raise ScreenError("nonmonotonic_pts")
                    shortest = step if shortest is None else min(step, shortest)
                    longest = step if longest is None else max(step, longest)
                    if step*tb > max(.15, 3/fps):
                        gaps += 1
                previous = frame.pts
                checked += 1
                size += 1
                if full:
                    if targets and seconds >= targets[0]-1e-7:
                        sheets.add(frame, seconds, meta["rotation"])
                        while targets and seconds >= targets[0]-1e-7:
                            targets.pop(0)
                elif size == 1:
                    sheets.add(frame, seconds, meta["rotation"])
                if not full and size >= 8:
                    break
            if previous is None:
                flags.add("missing_window")
                continue
            samples.append({"first_s": round(first, 6), "last_s": round((previous-origin)*tb, 6),
                            "decoded": size})
        if not checked or not sheets.entries:
            raise ScreenError("no_decodable_frames")
        if full and abs(samples[-1]["last_s"]+1/fps-duration) > max(.15, 3/fps):
            flags.add("duration_mismatch")
        if full and stream.frames and checked+missing != stream.frames:
            flags.add("frame_count_mismatch")
        if missing:
            flags.add("missing_pts")
        if gaps:
            flags.add("time_gaps")
        if meta["vfr"] or (shortest is not None and longest-shortest > 1):
            flags.add("variable_cadence")
        if checked < 2:
            flags.add("insufficient_frames")
        if all(r["dark"] for r in sheets.entries):
            flags.add("dark_samples")
        if len({r["fingerprint"] for r in sheets.entries}) == 1 and len(sheets.entries) > 1:
            flags.add("unchanged_samples")
        clock = dict(mode="full" if full else "sampled", checked_frames=checked,
                     declared_frames=stream.frames or None, missing_pts=missing, gaps=gaps,
                     min_step_pts=shortest, max_step_pts=longest, windows=samples)
        return dict(metadata=meta, clock=clock, samples=sheets.entries, flags=sorted(flags),
                    status="technical_review" if flags else "visual_review"), sheets


def intake(inputs, out, *, tiles=12, full=False, roi=DEFAULT_ROI, against=None):
    import av
    if not 2 <= tiles <= 24:
        raise ValueError("expected 2 to 24 tiles")
    directory = private_path(out)
    known = {}
    if against:
        old = json.loads(private_path(against).read_text())
        if old.get("schema") != SCHEMA:
            raise ValueError("incompatible intake manifest")
        for item in old["files"]:
            if item["status"] in ("technical_review", "visual_review"):
                known[item["sha256"]] = "previous"
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    data = dict(schema=SCHEMA, private=True, scoreboard_roi=roi, files=[],
                scoreEligible=False, trainingEligible=False, fullMatchVerified=False)
    for index, raw in enumerate(inputs, 1):
        item = {"index": index, "file": Path(raw).name, "status": "rejected"}
        data["files"].append(item)
        try:
            path = Path(raw).expanduser()
            if path.is_symlink() or not path.is_file() or path.suffix.lower() not in {".mp4", ".mov"}:
                raise ScreenError("local_mp4_or_mov_required")
            path = private_path(path)
            before = path.stat()
            with path.open("rb") as src:
                digest = hashlib.file_digest(src, "sha256").hexdigest()
            item.update(sha256=digest, bytes=before.st_size)
            if digest in known:
                item.update(status="duplicate", duplicate_of=known[digest])
            else:
                info, sheets = inspect(path, tiles, roi, full)
                after = path.stat()
                if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
                    raise ScreenError("source_changed")
                info["sheets"] = sheets.save(directory, digest)
                item.update(info)
                known[digest] = index
                del sheets
        except (OSError, av.error.FFmpegError, ValueError, OverflowError) as err:
            item["error"] = str(err) if isinstance(err, ScreenError) else "media_check_failed"
        # Retain the completed prefix if a later large input fails.
        save_private(directory/"manifest.json",
                     lambda out: out.write((json.dumps(data, indent=2, allow_nan=False)+"\n").encode()))
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path, help="new private directory outside Git")
    p.add_argument("--against", type=Path, help="earlier private manifest.json")
    p.add_argument("--tiles", type=int, default=12, help="2 to 24 frames per sheet")
    p.add_argument("--score-roi", type=parse_roi, default=DEFAULT_ROI, help="normalized x,y,w,h")
    p.add_argument("--full", action="store_true", help="decode every frame instead of sampling long videos")
    args = p.parse_args()
    try:
        result = intake(args.files, args.out, tiles=args.tiles, full=args.full,
                        roi=args.score_roi, against=args.against)
    except (ValueError, OSError) as err:
        p.error(str(err))
    for r in result["files"]:
        print(r["index"], r["status"], r.get("error", ""), *r.get("flags", []))
    return 2 if any(r["status"] == "rejected" for r in result["files"]) else 0
