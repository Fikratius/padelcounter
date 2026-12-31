"""Score a silent four-camera simulation and publish a standalone replay.

Use --pixels for the complete detector pipeline or --optical for a replay
of existing quartet measurements. No broadcast, scene or review accepted.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
from statistics import median

from . import observed_ends, plai_phases, plai_reception, plai_reply, rig_input
from .plai_display import Display
from .plai_rig_judge import write
from .plai_rig_reaction import _check_training

PATCHES = "4543fad6323f9c2bd87c08e1ae05d2ebb4e6c3df5da25e5b90f018bdbbe13c3d"
VIDEOS = [f"C{i}.mp4" for i in range(1, 5)]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def metadata(meta, clocks):
    if (
        meta.get("synthetic") is not True
        or meta.get("physicalCapture") is not False
        or (meta["width"], meta["height"], meta["fps"], meta["mount"])
        not in ((640, 400, 30, 1), (1280, 800, 50, 1))
    ):
        raise ValueError("Expected simulated 640x400 at 30 Hz or 1280x800 at 50 Hz")
    order = [(q["name"], q["id"], q["side"]) for q in meta["cameras"]]
    if order != [
        ("C1", "-1:0", -1),
        ("C2", "-1:1", -1),
        ("C3", "1:0", 1),
        ("C4", "1:1", 1),
    ]:
        raise ValueError("Wrong lens order")
    count = meta["count"]
    if type(count) is not int or count < 1 or len(clocks) != 4:
        raise ValueError("Invalid frame count or missing lens")
    for samples in clocks:
        if len(samples) != count:
            raise ValueError("Missing capture tick")
        for i, (t, ready, delivered) in enumerate(samples):
            if (
                type(delivered) is not bool
                or not abs(t - i / meta["fps"]) < 0.01
                or not t <= ready <= t + 0.2
            ):
                raise ValueError("Invalid camera timing")
    return count


def isolated(root):
    files = set(VIDEOS + ["video.json", "clock.json"])
    if (
        root.name != "pixels"
        or {p.name for p in root.iterdir()} != files
        or any(p.is_symlink() or not p.is_file() for p in root.iterdir())
    ):
        raise ValueError(
            "Expected isolated pixels folder with four camera files and two manifests"
        )
    meta = json.loads((root / "video.json").read_bytes())
    count = metadata(
        meta,
        json.loads((root / "clock.json").read_bytes()),
    )
    for name in VIDEOS:
        info = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-of",
                    "json",
                    "-show_entries",
                    "stream=codec_type,width,height,nb_frames,avg_frame_rate",
                    root / name,
                ]
            )
        )
        stream = info["streams"]
        if len(stream) != 1 or stream[0]["codec_type"] != "video":
            raise ValueError("Only one silent video track per camera is allowed")
        v = stream[0]
        if (
            (v["width"], v["height"]) != (meta["width"], meta["height"])
            or int(v["nb_frames"]) != count
            or Fraction(v["avg_frame_rate"]) != meta["fps"]
        ):
            raise ValueError("Camera recording differs from declared geometry or clock")
    hashes = {n: sha(root / n) for n in sorted(files)}
    if len({hashes[n] for n in VIDEOS}) != 4:
        raise ValueError("Duplicated lens input")
    return hashes


def detect(root, assets, stage, *, fast_arcs=False, continuity=False):
    from . import plai_luma, plai_rig_pixels

    patches = assets / "patches.npz"
    fps = json.loads((root / "video.json").read_bytes())["fps"]
    if fps == 30 and sha(patches) != PATCHES:
        raise ValueError("Expected the frozen synthetic patches")
    sensors = stage / "sensors"
    base = stage / "base"
    extra = stage / "light.npy"
    # Keep temporary detector files on one filesystem. The upstream
    # camera adapter hard-links the clock files into its workspace.
    local = stage / "pixels"
    local.mkdir()
    for name in VIDEOS + ["video.json", "clock.json"]:
        shutil.copyfile(root / name, local / name)
    plai_rig_pixels.pixels(local, base)
    # The auxiliary small-patch model is calibrated only at 640x400.
    # Keep native bearings and delivery times on high-rate cameras.
    if fps == 50:
        return base / "optical.jsonl"
    plai_luma.predict(local, patches, extra)
    # The peak tracker can follow another ball through a crossing. Keep an
    # independent sensor stream for the referee. Both read the same quartet.
    plai_luma.merge(base, extra, sensors, fast_arcs=fast_arcs)
    if continuity:
        plai_luma.merge(
            base, extra, stage / "tracking", fast_arcs=fast_arcs, racket_pixels=local
        )
    return sensors / "optical.jsonl"


def scoreboard(events, change_ends, swaps=None, *, provisional_end=False):
    display = Display(golden=True, sets_to_win=2, change_ends=change_ends, provisional_end=provisional_end)
    scores = []
    for e in events:
        if (
            e.get("manual")
            or e.get("scoreEligible") is not False
            or e.get("confirmed")
            or e["t"] > e["availableAt"]
            or e["side"] not in ("near", "far")
        ):
            raise ValueError("Invalid quartet decision")
        scores.append(
            display.push(
                e["availableAt"],
                e["side"],
                observed_near=observed_ends.near_at(swaps, e["t"]),
            )
        )
    return scores, display.snapshot()


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Journal changed")
    return list(map(json.loads, data.splitlines()))


def finish(optical, root, output, change_ends, swaps=None):
    from .plai_score_view import render

    result = json.loads((root / "summary.json").read_bytes())
    if (
        result.get("schema") != "quartet-phases-v1"
        or result.get("scoreEligible") is not False
        or sha(optical) != result["opticalSha256"]
    ):
        raise ValueError("Inconsistent phase journal")
    events = checked(root / "events.jsonl", result["forecastSha256"])
    states = checked(root / "phases.jsonl", result["phaseSha256"])
    checked(root / "excluded.jsonl", result["excludedSha256"])
    if [q["at"] for q in states if q["phase"] == "point"] != [
        q["availableAt"] for q in events
    ]:
        raise ValueError("Phase and score clocks disagree")
    with optical.open() as f:
        header = json.loads(next(f))
        last = next(f)
        for row in f:
            last = row
    if (
        header["nearTeam"] != 0
        or header["format"] != "golden"
        or header["setsToWin"] != 2
    ):
        raise ValueError("Unsupported scoring convention")
    start, end = header["start"], json.loads(last)["readyAt"]
    if any(not start <= q["availableAt"] <= end for q in events):
        raise ValueError("Call outside the exposure clock")
    scores, current = scoreboard(events, change_ends, swaps, provisional_end=True)
    for name in ("events.jsonl", "phases.jsonl", "excluded.jsonl"):
        shutil.copyfile(root / name, output / name)
    delays = [q["availableAt"] - q["t"] for q in events]
    report = dict(
        result,
        schema="swoosh-quartet-v1",
        audioUsed=False,
        scoreCertified=False,
        changeEnds=change_ends,
        initialScore="assumed_zero",
        start=start,
        end=end,
        scoreSha256=write(output / "score.jsonl", scores),
        lastScore=current,
        provisionalEnd=True,
        unawarded=sum(not q["awarded"] for q in scores),
        medianSimulatedDelay=median(delays) if delays else None,
    )
    if swaps is not None:
        report["observedEndChanges"] = swaps
        report["observedEndPolicy"] = observed_ends.POLICY
    view = render(events, states, scores, start, end, change_ends, swaps=swaps, provisional_end=True)
    if not rig_input.simulated():
        report["medianPacketDelay"] = report.pop("medianSimulatedDelay")
        view = view.replace("4 виртуальные камеры", "4 камеры · стенд").replace(
            "по четырём виртуальным камерам", "по четырём камерам на сетке"
        )
    (output / "index.html").write_text(view, encoding="utf-8")
    return report


def run(
    assets,
    output,
    *,
    pixels=None,
    optical=None,
    fixed_ends=False,
    watch_ends=None,
    temporal_depth=False,
    apparent_range=False,
    metric_contacts=False,
    ball_continuity=False,
    phase_only=False,
    with_video=False,
    wait_for_reply=False,
    keep_raw_rays=False,
    experimental_endings=False,
):
    if ball_continuity:
        metric_contacts = True
    if metric_contacts:
        if keep_raw_rays or phase_only or not pixels or not rig_input.simulated():
            raise ValueError("Metric contacts require filtered virtual camera pixels")
        experimental_endings = apparent_range = True
    if experimental_endings and (phase_only or not rig_input.simulated()):
        raise ValueError("Experimental endings require the virtual rally judge")
    if (pixels is None) == (optical is None):
        raise ValueError("Choose exactly one input")
    # Keep switching independent of predicted winners. A missed rally must
    # not manufacture a change of ends and feed back into the next game.
    if watch_ends is None:
        watch_ends = not fixed_ends
    if fixed_ends and watch_ends:
        raise ValueError("Choose a single end-change policy")
    if phase_only and wait_for_reply:
        raise ValueError("Extra reply check requires the full judge")
    if apparent_range and (not pixels or not rig_input.simulated()):
        raise ValueError("Apparent range requires simulated 30 Hz pixels")
    if with_video and not pixels:
        raise ValueError("The preview requires camera pixels")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if pixels and output.resolve().is_relative_to(pixels.resolve()):
        raise ValueError("Keep results separate from pixels")
    training = assets / "trainset"
    _check_training(training)
    fingerprints = isolated(pixels) if pixels else {"optical.jsonl": sha(optical)}
    if apparent_range and json.loads((pixels / "video.json").read_bytes())["fps"] != 30:
        raise ValueError("Apparent range requires simulated 30 Hz pixels")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".swoosh-") as tmp:
        stage = Path(tmp)
        root = stage / "judgement"
        dest = stage / "publish"
        dest.mkdir()
        if pixels:
            optical = detect(
                pixels, assets, stage, fast_arcs=experimental_endings,
                continuity=ball_continuity,
            )
            if fingerprints != {
                name: sha(stage / "pixels" / name) for name in fingerprints
            }:
                raise ValueError("Input changed during detection")
        # Keep the original receipt independent of the filtered judge input.
        raw = optical
        raw_sha = sha(raw) if pixels else fingerprints["optical.jsonl"]
        filtering = rig_input.simulated() and not phase_only and not keep_raw_rays
        if filtering:
            from .plai_ray_identity import clean

            optical = stage / "filtered.jsonl"
            reach = clean(raw, optical)
            if sha(raw) != raw_sha:
                raise ValueError("Optical input changed during identity check")
        judge = plai_phases.judge if phase_only else plai_reception.judge
        if ball_continuity:
            first = judge(optical, training, root, wait_for_players=True)
        else:
            first = judge(optical, training, root)
        if not phase_only:
            startup = json.loads((root / "candidates/startup.json").read_bytes())
            revised = stage / "reviewed"
            plai_reply.refine(
                optical,
                revised,
                first,
                checked(root / "events.jsonl", first["forecastSha256"]),
                checked(root / "excluded.jsonl", first["excludedSha256"]),
                startup["latchedAt"],
                wait_for_reply=wait_for_reply,
                experimental_endings=experimental_endings,
            )
            shutil.copyfile(root / "events.jsonl", dest / "phase-only.jsonl")
            root = revised
        if apparent_range:
            from .plai_apparent import write_journal as apparent_journal

            area_summary = apparent_journal(
                stage / "pixels", raw, dest / "apparent-range.jsonl"
            )
            if sha(raw) != raw_sha or fingerprints != {
                name: sha(stage / "pixels" / name) for name in fingerprints
            }:
                raise ValueError("Input changed during apparent range measurement")
        if metric_contacts:
            from .plai_metric_review import apply

            shutil.copyfile(root / "events.jsonl", dest / "before.jsonl")
            apply(
                optical, dest / "apparent-range.jsonl", root,
                stage / "metric", dest / "contacts.jsonl", continuity=ball_continuity,
            )
            root = stage / "metric"
        swaps = observed_ends.detect(optical) if watch_ends else None
        report = finish(optical, root, dest, not (fixed_ends or watch_ends), swaps)
        if not pixels and (watch_ends or filtering):
            shutil.copyfile(optical, dest / "optical.jsonl")
        if filtering:
            changes = reach.pop("audit")
            report["rayIdentity"] = dict(
                reach, rawSha256=raw_sha,
                auditSha256=write(dest / "ray-identity.jsonl", changes)
            )
            if report["opticalSha256"] != raw_sha:
                shutil.copyfile(raw, dest / "optical-raw.jsonl")
                if sha(dest / "optical-raw.jsonl") != raw_sha:
                    raise ValueError("Raw journal changed before publication")
        if sha(raw) != raw_sha:
            raise ValueError("Optical input changed")
        if pixels:
            info = json.loads((stage / "pixels" / "video.json").read_bytes())
            if ball_continuity:
                report["modeLatchedAt"] = startup["latchedAt"]
                report["racketRefinement"] = json.loads(
                    (stage / "base" / "racket.json").read_bytes()
                )
                tracked = dest / "racket-rays.jsonl"
                tracking_raw = stage / "tracking" / "optical.jsonl"
                clean(tracking_raw, tracked)
                report["racketRefinement"].update(
                    scoringInput=False,
                    rawSha256=sha(tracking_raw),
                    trackedSha256=sha(tracked),
                )
            report["cameraFps"] = info["fps"]
            report["lumaUsed"] = info["fps"] == 30
            shutil.copyfile(optical, dest / "optical.jsonl")
        if with_video:
            from .plai_mosaic import encode
            from .plai_score_view import embed

            movie = stage / "quartet.mp4"
            preview = dest / "racket-rays.jsonl" if ball_continuity else optical
            encode(stage / "pixels", preview, movie)
            html = dest / "index.html"
            html.write_text(
                embed(html.read_text(encoding="utf-8"), movie.read_bytes()),
                encoding="utf-8",
            )
            report["embeddedVideoSha256"] = sha(movie)
        if temporal_depth:
            from .plai_causal_depth import write_journal

            report["temporalDepth"] = write_journal(optical, dest / "depth.jsonl")
            if experimental_endings:
                from .plai_lens_depth import write_journal as lens_journal

                report["lensDepth"] = lens_journal(raw, dest / "lens-depth.jsonl")
                if sha(raw) != raw_sha:
                    raise ValueError("Raw input changed during lens reconstruction")
            if sha(optical) != report["opticalSha256"]:
                raise ValueError("Optical input changed during depth reconstruction")
        if apparent_range:
            report["apparentRange"] = area_summary
        report["inputs"] = fingerprints
        report["replyGuard"] = (
            report["mode"] == "exchange" and "phaseOnlySha256" in report
        )
        if experimental_endings:
            report["experimentalEndings"] = report["replyGuard"]
        if wait_for_reply:
            report["extraReplyCheck"] = report["replyGuard"]
        (dest / "summary.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        dest.rename(output)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    inputs = cli.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--pixels",
        type=Path,
        help="Isolated pixels directory, C1..C4 plus clock and geometry",
    )
    inputs.add_argument(
        "--optical", type=Path, help="Replay a previous quartet optical.jsonl"
    )
    cli.add_argument(
        "--assets",
        type=Path,
        required=True,
        help="Directory with trainset and patches.npz",
    )
    cli.add_argument(
        "--output", type=Path, required=True, help="New directory for score and review"
    )
    ends = cli.add_mutually_exclusive_group()
    ends.add_argument(
        "--fixed-ends", action="store_true", help="Keep the same team on each half"
    )
    ends.add_argument(
        "--watch-ends", default=None,
        action="store_true",
        help="Observe pairs walking around both posts (default)",
    )
    ends.add_argument(
        "--rule-ends", action="store_false", dest="watch_ends", default=None,
        help="Legacy score-driven end changes",
    )
    cli.add_argument(
        "--phase-only",
        action="store_true",
        help="Replay the initial phase rules without lateral recovery or reply checks",
    )
    cli.add_argument(
        "--with-video",
        action="store_true",
        help="Embed a synchronized silent quartet preview in index.html (requires --pixels)",
    )
    cli.add_argument(
        "--wait-for-reply",
        action="store_true",
        help="Experimental: wait an extra second on sparse endings in exchange mode",
    )
    cli.add_argument(
        "--ball-continuity",
        action="store_true",
        help="Track racket peaks separately, review glass turns and gate service resets (implies --metric-contacts)",
    )
    cli.add_argument(
        "--metric-contacts",
        action="store_true",
        help="Review experimental endings using per-lens range (30 Hz virtual pixels)",
    )
    cli.add_argument(
        "--apparent-range",
        action="store_true",
        help="Log single-lens ranges from moving ball area (30 Hz virtual pixels only)",
    )
    cli.add_argument(
        "--temporal-depth",
        action="store_true",
        help="Log provisional monocular ranges separately from scoring",
    )
    cli.add_argument(
        "--keep-raw-rays", action="store_true",
        help="Control experiment only: score without the virtual reachability filter",
    )
    cli.add_argument(
        "--experimental-endings",
        action="store_true",
        help="Research replay only: try tentative endings on deep and wide flights",
    )
    args = cli.parse_args()
    # Python workers and their native subprocesses also log to stdout.
    # Route their progress to stderr, reserving stdout for the final JSON.
    import os
    import sys

    sys.stdout.flush()
    with os.fdopen(os.dup(1), "w") as output:
        os.dup2(2, 1)
        try:
            report = run(**vars(args))
        finally:
            sys.stdout.flush()
            os.dup2(output.fileno(), 1)
    print(json.dumps(report, indent=2))
