"""Provisional four-lens scoring for measured, synchronised net captures.

Run python -m swoosh500.physical_vision RECORDING --assets ASSETS --output NEW.
For drivers, supply live_capture(calibration, provider) to score_capture.
Only provisional observations are produced. The lens model is OpenCV pinhole
with Brown distortion. R maps (right, down, forward) into (court length,
lateral, up), a left-handed metric frame centred on the net.
"""

import argparse
import hashlib
import json
import tempfile
import time
from collections import deque
from math import cos, dist
from pathlib import Path

import cv2
import numpy as np

from . import rig_input, swoosh
from .physical_stream import FPS, HEIGHT, WIDTH, Capture, open_capture
from .plai_rig_pixels import WEIGHTS

BALLNET = "e68c7458dea479caef5825f6c64d651d6746176ece2c9e2ec0a5f5c9308d79c5"


class Lens:
    def __init__(self, i, calibration):
        if set(calibration) != {
            "schema",
            "id",
            "serial",
            "width",
            "height",
            "K",
            "R",
            "origin",
            "distortion",
        }:
            raise ValueError("Expected intrinsic and extrinsic calibration only")
        self.side = -1 if i < 2 else 1
        self.name = f"{self.side}:{i % 2}"
        sign = 2 * (i % 2) - 1
        self.K, self.D, self.R, o = (
            np.array(calibration[key], dtype=float, copy=True)
            for key in ("K", "distortion", "R", "origin")
        )
        if any(
            a.shape != shape or not np.isfinite(a).all()
            for a, shape in zip(
                (self.K, self.D, self.R, o), ((3, 3), (5,), (3, 3), (3,)), strict=True
            )
        ):
            raise ValueError("Invalid calibration dimensions or values")
        k = self.K
        if (
            not np.allclose(k[2], (0, 0, 1))
            or k[0, 1] != 0
            or k[1, 0] != 0
            or not 0 < k[0, 2] < WIDTH
            or not 0 < k[1, 2] < HEIGHT
            or not 250 < k[0, 0] < 800
            or not 250 < k[1, 1] < 800
        ):
            raise ValueError("Expected calibrated wide-angle pinhole intrinsics")
        if (
            not np.allclose(self.R.T @ self.R, np.eye(3), atol=1e-5)
            or np.linalg.det(self.R) > 0
            or self.R[0, 2] * self.side < 0.75
            or self.R[1, 2] * sign < 0.12
            or self.R[2, 1] > -0.98
            or o[0] <= 0
            or abs(o[2] - 0.76) > 0.01
            or abs(o[1] - sign * 0.06) > 0.02
            or abs(o[0] - (0.015 if i < 2 else 0.075)) > 0.02
        ):
            raise ValueError("Lens axes, pose or camera order outside rig envelope")
        self.origin = o.tolist()
        # Player silhouettes use rectified, centred images at 5 Hz only.
        target = k.copy()
        target[0, 2], target[1, 2] = WIDTH / 2, HEIGHT / 2
        self.maps = cv2.initUndistortRectifyMap(
            k, self.D, None, target, (WIDTH, HEIGHT), cv2.CV_16SC2
        )
        right, down, forward = self.R[[1, 0, 2]].T
        self.formation = {
            "side": self.side,
            "r": right,
            "up": -down,
            "f": forward,
            "o": o[[1, 0, 2]] + [5, 10, 0],
            "fx": k[0, 0],
            "fy": k[1, 1],
            "k1": 0.0,
        }

    def ray(self, uv, tick, ready):
        pt = np.asarray(uv, float).reshape(1, 1, 2)
        norm = cv2.undistortPointsIter(
            pt,
            self.K,
            self.D,
            None,
            None,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 1e-8),
        )
        cam = np.r_[norm.ravel(), 1.0]
        if not np.isfinite(cam).all():
            return
        projected, _ = cv2.projectPoints(cam, np.zeros(3), np.zeros(3), self.K, self.D)
        if not np.linalg.norm(projected - pt) < 0.25:
            return
        d = self.R @ cam / np.linalg.norm(cam)
        if self.side * d[0] <= 0:
            return
        return {
            "camera": self.name,
            "side": self.side,
            "origin": self.origin,
            "direction": d.tolist(),
            "angularSigma": 1.5 / min(self.K[0, 0], self.K[1, 1]),
            "observationId": f"{tick}/{self.name}",
            "provenance": "input_ray",
            "readyAt": ready,
        }


class Detector:
    """Batch the four contemporaneous images, never future ticks."""

    def __init__(self):
        import torch

        from benchmark.twin.detector import SCHEMA, BallNet

        if swoosh.sha(WEIGHTS) != BALLNET:
            raise ValueError("Unexpected BallNet weights")
        state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        if state["schema"] != SCHEMA:
            raise ValueError("Expected the frozen ball detector")
        self.net = BallNet()
        self.net.load_state_dict(state["model"])
        self.threshold = state["threshold"]
        self.frames = [deque(maxlen=3) for _ in range(4)]
        self.previous = [deque(maxlen=4) for _ in range(4)]

    def __call__(self, images):
        from benchmark.twin.detector import scores
        from benchmark.twin.proposals import candidates

        proposals = []
        for i, frame in enumerate(images):
            proposals.extend(
                (i, (u, v), crop) for u, v, crop in candidates(frame, self.frames[i])
            )
            # A driver may reuse its DMA buffers on the next trigger.
            self.frames[i].append(frame.copy())
        best = [(0.0, None)] * 4
        if proposals:
            probabilities = scores(self.net, np.stack([p[2] for p in proposals]))
            for (i, xy, _), p in zip(proposals, probabilities, strict=True):
                if p >= self.threshold and p > best[i][0]:
                    best[i] = p, xy
        for history, (p, uv) in zip(self.previous, best, strict=True):
            keep = uv is not None and (
                p >= 0.95
                or any(
                    old >= 0.90 and 0.7 <= dist(pos, uv) <= 4000 * lag / FPS
                    for lag, (old, pos) in enumerate(reversed(history), 1)
                )
            )
            history.append((p, uv))
            yield uv if keep else None


def _line(stream, data):
    stream.write(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")


def observe(capture, optical, clocks, match_id, progress=None):
    """Reject missing frames and drift instead of repairing clocks by interpolation."""
    from benchmark.twin.players import Formation, merge

    lenses = [Lens(i, c) for i, c in enumerate(capture.calibration)]
    for left, right in (lenses[:2], lenses[2:]):
        if not 0.10 <= right.origin[1] - left.origin[1] <= 0.14:
            raise ValueError("Expected a nominal 120 mm stereo baseline")
    history = deque(maxlen=FPS // 10)
    detector = Detector()
    formation = Formation(
        {
            "width": WIDTH,
            "height": HEIGHT,
            "fps": FPS,
            "cameras": [l.formation for l in lenses],
        }
    )
    _line(
        optical,
        {
            "schema": "swoosh-rays-v1",
            "matchId": match_id,
            "clockId": rig_input.CLOCK,
            "fps": FPS,
            "mountSide": 1,
            "firstServerSide": 1,
            "nearTeam": 0,
            "start": 0,
            "format": "golden",
            "setsToWin": 2,
        },
    )
    worst = 0
    count = seen = pairs = 0
    for i, group in enumerate(capture.frames()):
        if not i:
            start = min(group.capture_ns)
        t = i / FPS
        if max(abs((ns - start) / 1e9 - t) for ns in group.capture_ns) > 0.005:
            raise ValueError("Exposure clock drift above 5 ms")
        ready = max(t, (max(group.arrival_ns) - start) / 1e9)
        if ready > t + 0.36:
            raise ValueError("Delivery outside judge deadline")
        worst = max(worst, max(group.capture_ns) - min(group.capture_ns))
        _line(
            clocks,
            {
                "frame": i,
                "capture_ns": group.capture_ns,
                "arrival_ns": group.arrival_ns,
            },
        )
        rays = []
        for k, (lens, uv) in enumerate(
            zip(lenses, detector(group.images), strict=True)
        ):
            if uv is not None:
                ray = lens.ray(uv, i, ready)
                if ray:
                    rays.append(ray)
            if not i % formation.step:
                formation.push(
                    k, i, cv2.remap(group.images[k], *lens.maps, cv2.INTER_LINEAR)
                )
        # As in the virtual rig, a simultaneous partner cannot corroborate
        # the first glint. Only preceding ticks on the same half qualify.
        raw = rays
        rays = [
            r
            for r in raw
            if any(
                r["side"] == p["side"]
                and np.dot(r["direction"], p["direction"]) > cos(0.25)
                for frame in history
                for p in frame
            )
        ]
        history.append(raw)
        packet = {"t": t, "readyAt": ready, "candidates": rays}
        if not i % formation.step:
            players = [
                {"xy": xy, "observed": True, "side": s}
                for s in (-1, 1)
                for xy in merge(formation.output.pop((i, s), []))
            ]
            packet["players"] = {"t": t, "readyAt": ready, "players": players}
        _line(optical, packet)
        seen += bool(rays)
        pairs += len(rays) == 2 and rays[0]["side"] == rays[1]["side"]
        count += 1
        if progress:
            progress(i, ready, bool(rays))
    return {
        "frames": count,
        "ticksWithRays": seen,
        "sameHalfPairs": pairs,
        "maxSkewNs": worst,
    }


def score_capture(
    capture: Capture,
    assets,
    output,
    *,
    fixed_ends=False,
    watch_ends=None,
    temporal_depth=False,
    on_score=None,
):
    """Publish only complete runs. Optional callback uses repeatable prefixes.

    Callbacks block the consumer, so the driver must buffer independently.
    Stop if later packets would retract a previously displayed award.
    """
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    geometry = json.dumps(capture.calibration, sort_keys=True, allow_nan=False)
    match_id = hashlib.sha256(geometry.encode()).hexdigest()
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".rig-") as tmp:
        stage = Path(tmp)
        journal = stage / "optical.jsonl"
        timing = stage / "timing.jsonl"
        published = []

        def publish(dest, delay):
            states = list(
                map(json.loads, (dest / "score.jsonl").read_text().splitlines())
            )
            if states[: len(published)] != published:
                raise ValueError("Later observations conflict with displayed score")
            for state in states[len(published) :]:
                if state["t"] > delay:
                    break
                published.append(state)
                if state["awarded"]:
                    on_score(dict(state))

        def refresh(i, ready, seen):
            if i < 10 * FPS or i % (3 * FPS):
                return
            stream.flush()
            with tempfile.TemporaryDirectory(dir=stage) as prefix:
                dest = Path(prefix) / "preview"
                try:
                    swoosh.run(
                        assets,
                        dest,
                        optical=journal,
                        fixed_ends=fixed_ends,
                        watch_ends=watch_ends,
                    )
                except ValueError as e:
                    if str(e) == "No players or two-sided flight in this clip":
                        return
                    raise
                publish(dest, ready - 1.0)

        with rig_input.acquisition(match_id):
            with journal.open("x") as stream, timing.open("x") as clocks:
                stats = observe(
                    capture, stream, clocks, match_id, refresh if on_score else None
                )
            dest = stage / "result"
            report = swoosh.run(
                assets,
                dest,
                optical=journal,
                fixed_ends=fixed_ends,
                watch_ends=watch_ends,
                temporal_depth=temporal_depth,
            )
            if on_score:
                publish(dest, float("inf"))
        if report["simulated"] is not False:
            raise ValueError("Wrong input source")
        journal.rename(dest / journal.name)
        timing.rename(dest / timing.name)
        (dest / "calibration.json").write_text(geometry)
        report.update(
            acquisition=dict(capture.report, **stats),
            cameraFps=FPS,
            calibrationSha256=match_id,
            timingSha256=swoosh.sha(dest / timing.name),
            detectorSha256=BALLNET,
            realTimeCertified=False,
            processingSeconds=time.monotonic() - started,
        )
        (dest / "summary.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        dest.rename(output)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("recording", type=Path)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    ends = cli.add_mutually_exclusive_group()
    ends.add_argument("--fixed-ends", action="store_true")
    ends.add_argument("--watch-ends", action="store_true", default=None)
    ends.add_argument("--rule-ends", action="store_false", dest="watch_ends", default=None)
    cli.add_argument(
        "--temporal-depth",
        action="store_true",
        help="Log provisional monocular ranges separately from scoring",
    )
    args = cli.parse_args()
    if args.output.resolve().is_relative_to(args.recording.resolve()):
        cli.error("Keep results separate from the capture")
    print(
        json.dumps(
            score_capture(
                open_capture(args.recording),
                args.assets,
                args.output,
                fixed_ends=args.fixed_ends,
                watch_ends=args.watch_ends,
                temporal_depth=args.temporal_depth,
            ),
            indent=2,
        )
    )
