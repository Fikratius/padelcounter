"""Input bridge for a 50 Hz, 1280 × 800 monochrome net rig.

Only the hardware driver knows the exposure and arrival clocks. Keep them
separate from container PTS and from Python's time of receipt. Never pair
a stale frame, create a missing exposure or convert a simulation to real data.
"""

import argparse
import json
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, closing
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .physical_capture import digest, validate

WIDTH, HEIGHT, FPS = 1280, 800, 50
PERIOD = 1_000_000_000 // FPS
CAMERAS = ("C1", "C2", "C3", "C4")
RAW = {".raw", ".raw8"}
FORMATS = {".mkv": "matroska", ".avi": "avi", ".mp4": "mov"}


@dataclass(frozen=True)
class FrameSet:
    """C1, C2 look through mesh, C3, C4 have a direct view. Times are ns."""

    capture_ns: tuple[int, ...]
    arrival_ns: tuple[int, ...]
    images: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class Capture:
    calibration: tuple[dict, ...]
    report: dict
    _source: Callable[[], Iterator[FrameSet]]
    fps: int = FPS
    width: int = WIDTH
    height: int = HEIGHT

    def frames(self) -> Iterator[FrameSet]:
        """Consume in order. The caller must discard a run on any failure."""
        last = None
        with closing(self._source()) as groups:
            for group in groups:
                if not isinstance(group, FrameSet) or len(group.images) != 4:
                    raise ValueError("Expected a driver quartet")
                _clock(group.capture_ns, group.arrival_ns, last)
                last = tuple(group.capture_ns), tuple(group.arrival_ns)
                if any(
                    not isinstance(image, np.ndarray)
                    or image.dtype != np.uint8
                    or image.shape != (HEIGHT, WIDTH)
                    for image in group.images
                ):
                    raise ValueError("Expected four monochrome uint8 images")
                if any(
                    np.shares_memory(a, b) for a, b in combinations(group.images, 2)
                ):
                    raise ValueError("Aliased camera buffers")
                yield group
        if last is None:
            raise ValueError("Empty capture")


def _clock(times, arrivals, last):
    if len(times) != 4 or len(arrivals) != 4:
        raise ValueError("Missing camera time")
    for i, (t, a) in enumerate(zip(times, arrivals, strict=True)):
        if type(t) is not int or type(a) is not int or not 0 <= t <= a:
            raise ValueError("Invalid shared monotonic timestamps")
        if last and (abs(t - last[0][i] - PERIOD) > PERIOD // 10 or a < last[1][i]):
            raise ValueError("Missing exposure, out-of-order packet or wrong rate")
    if max(times) - min(times) >= 1_000_000:
        raise ValueError("Exposure skew must be below one millisecond")


def _report(calibration, mode):
    if len(calibration) != 4:
        raise ValueError("Four calibrations required")
    serials = []
    for name, cam in zip(CAMERAS, calibration, strict=True):
        serial = cam.get("serial")
        if (
            cam.get("schema") != "swoosh-camera-v1"
            or cam.get("id") != name
            or not isinstance(serial, str)
            or not serial.strip()
            or serial in serials
            or (cam.get("width"), cam.get("height")) != (WIDTH, HEIGHT)
        ):
            raise ValueError("Invalid physical camera registry")
        serials.append(serial)
    return {
        "source": "physical",
        "mode": mode,
        "cameraSerials": serials,
        "fps": FPS,
        "width": WIDTH,
        "height": HEIGHT,
        "audioUsed": False,
        "scoreCertified": False,
        "calibrationCertified": False,
        "syncCertified": False,
        "trainingEligible": False,
    }


def live_capture(calibration, provider: Iterable[FrameSet]) -> Capture:
    """Connect a trigger-ordered iterable from a board driver, without buffering."""
    calibration = tuple(calibration)

    def stream():
        yield from provider

    return Capture(calibration, _report(calibration, "live"), stream)


def _decode(path, rows):
    """One exposure per file frame. Hardware sidecars are always required."""
    ext = path.suffix.lower()
    with path.open("rb") as f:
        if ext in RAW:
            for _ in rows:
                buf = f.read(WIDTH * HEIGHT)
                if len(buf) != WIDTH * HEIGHT:
                    raise ValueError("Truncated RAW8 exposure")
                yield np.frombuffer(buf, dtype=np.uint8).reshape(HEIGHT, WIDTH)
            if f.read(1):
                raise ValueError("Unclocked RAW8 exposure")
            return
        import av

        with av.open(f, mode="r", format=FORMATS[ext]) as movie:
            if len(movie.streams) != 1 or len(movie.streams.video) != 1:
                raise ValueError("Exactly one silent video track per camera")
            frames = movie.decode(video=0)
            first = previous = None
            for row in rows:
                frame = next(frames, None)
                if (
                    frame is None
                    or (frame.width, frame.height) != (WIDTH, HEIGHT)
                    or frame.pts is None
                    or not frame.time_base
                ):
                    raise ValueError("Invalid native exposure or missing PTS")
                pts = round(frame.pts * frame.time_base * 1_000_000_000)
                if first is None:
                    first = pts
                elapsed = row["capture_ns"] - rows[0]["capture_ns"]
                if (previous is not None and pts <= previous) or abs(
                    pts - first - elapsed
                ) > PERIOD // 10:
                    raise ValueError("Container timing disagrees with exposure sidecar")
                previous = pts
                yield frame.to_ndarray(format="gray")
            if next(frames, None) is not None:
                raise ValueError("Unclocked video exposure")


def open_capture(root: Path) -> Capture:
    """Verify local file integrity. Hashes do not establish device provenance."""
    root = Path(root).resolve()
    manifest = root / "capture.json"
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("Missing local capture.json")
    data = manifest.read_bytes()
    meta = json.loads(data)
    if set(meta) != {"schema", "source", "clock_domain", "match_id", "cameras"}:
        raise ValueError("Unexpected capture metadata")
    report = validate(root)
    if report["manifest_sha256"] != sha256(data).hexdigest():
        raise ValueError("Changed capture manifest")
    paths, clocks, calibration = [], [], []
    for cam in meta["cameras"]:
        if set(cam) != {"id", "serial", "video", "timestamps", "calibration"}:
            raise ValueError("Unexpected sensor metadata")
        for key in ("video", "timestamps", "calibration"):
            if set(cam[key]) != {"path", "sha256"}:
                raise ValueError("Unexpected artifact fields")
        video = root / cam["video"]["path"]
        rows = json.loads((root / cam["timestamps"]["path"]).read_bytes())
        if any(
            set(q) != {"frame", "capture_ns", "arrival_ns"}
            or type(q["frame"]) is not int
            for q in rows
        ):
            raise ValueError("Expected exposure timestamps only")
        lens = json.loads((root / cam["calibration"]["path"]).read_bytes())
        if lens.get("serial") != cam["serial"]:
            raise ValueError("Mismatched camera serial")
        ext = video.suffix.lower()
        if ext not in RAW and ext not in FORMATS:
            raise ValueError("Unsupported recording format")
        if ext in RAW and video.stat().st_size != len(rows) * WIDTH * HEIGHT:
            raise ValueError("Unexpected RAW8 size")
        paths.append(video)
        clocks.append(rows)
        calibration.append(lens)
    if len({cam["video"]["sha256"] for cam in meta["cameras"]}) != 4:
        raise ValueError("Duplicated camera recording")
    report.update(_report(calibration, "recorded"))

    def times():
        for rows in zip(*clocks, strict=True):
            yield (
                tuple(r["capture_ns"] for r in rows),
                tuple(r["arrival_ns"] for r in rows),
            )

    last = None
    worst = 0
    for captured, arrived in times():
        _clock(captured, arrived, last)
        worst = max(worst, max(captured) - min(captured))
        last = captured, arrived
    report["maxSkewNs"] = worst

    def stream():
        with ExitStack() as stack:
            readers = [
                stack.enter_context(closing(_decode(p, rows)))
                for p, rows in zip(paths, clocks, strict=True)
            ]
            for when, *images in zip(times(), *readers, strict=True):
                yield FrameSet(*when, tuple(images))
        if validate(root)["manifest_sha256"] != report["manifest_sha256"]:
            raise ValueError("Capture changed during replay")

    return Capture(tuple(calibration), report, stream)


def inspect_capture(root):
    """Exercise all four decoders, including their final frame counts."""
    source = open_capture(root)
    count = sum(1 for _ in source.frames())
    return {**source.report, "decodedQuartets": count}


def pack(root: Path, match_id: str) -> dict:
    """Register a single hardware recording. Never infer missing sidecars."""
    root = Path(root)
    entries = set(root.iterdir())
    if len(entries) != len(CAMERAS) * 3 or any(
        p.is_symlink() or not p.is_file() for p in entries
    ):
        raise ValueError("Expected exactly four local camera files and eight sidecars")
    cameras = []
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        for name in CAMERAS:
            files = [
                p
                for p in entries
                if p.stem == name and p.suffix.lower() in RAW | FORMATS.keys()
            ]
            if len(files) != 1:
                raise ValueError(f"Expected one recording for {name}")
            lens = root / f"{name}.calibration.json"
            timestamps = root / f"{name}.timestamps.json"
            if lens not in entries or timestamps not in entries:
                raise ValueError("Missing calibration or exposure timestamps")
            record = {"id": name, "serial": json.loads(lens.read_bytes())["serial"]}
            for key, path in (
                ("video", files[0]),
                ("timestamps", timestamps),
                ("calibration", lens),
            ):
                (stage / path.name).hardlink_to(path)
                record[key] = {"path": path.name, "sha256": digest(path)}
            cameras.append(record)
        meta = {
            "schema": "swoosh-physical-capture-v1",
            "source": "physical",
            "match_id": match_id,
            "clock_domain": "shared_monotonic_ns",
            "cameras": cameras,
        }
        manifest = stage / "capture.json"
        manifest.write_text(json.dumps(meta, indent=2))
        result = inspect_capture(stage)
        (root / "capture.json").hardlink_to(manifest)
        return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument(
        "--pack",
        metavar="MATCH_ID",
        help="Register C1–C4 hardware files with their timestamp and calibration sidecars",
    )
    args = cli.parse_args()
    print(
        json.dumps(
            pack(args.root, args.pack)
            if args.pack is not None
            else inspect_capture(args.root),
            indent=2,
        )
    )
