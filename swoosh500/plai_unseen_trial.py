"""Reconstruct, render and score a pinned private 30 Hz review window.

The launch accepts static camera marks and previously seen intake receipts.
No labels or scoreboard input. Persist a forecast and hashes for later review.
"""

import argparse
import json
import math
import tempfile
from pathlib import Path

from . import plai_native_scene, plai_quartet, swoosh
from .plai_unseen_review import SECONDS, WINDOWS, candidates, check_window

CATALOG = Path(__file__).parent / "kaggle/plai-ten-v2/catalog.json"


def _hash(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def validate(report, catalog, earlier, masked, *, window_seconds=SECONDS):
    """Enforce the planned sample and reject an exact duplicate under a new ID."""
    check_window(window_seconds)
    if (
        "windowSeconds" in report
        and check_window(report["windowSeconds"]) != window_seconds
    ):
        raise ValueError("Intake interval differs from the review plan")
    after = report["after"]
    seen = report["seen"]
    order = candidates(catalog, after, seen)
    attempts = report["attempts"]
    if "exposedSamples" in report:
        count = report["exposedSamples"]
        if type(count) is not int or not 1 <= count <= window_seconds:
            raise ValueError("Invalid masked exposure sample count")
    if (
        not isinstance(attempts, list)
        or not attempts
        or order != report["order"]
        or [a["source"] for a in attempts] != order[: len(attempts)]
        or attempts[-1] != {"source": report["source"], "status": "sampled"}
        or any(
            a["status"] not in {"duration", "unavailable", "invalid_media"}
            for a in attempts[:-1]
        )
        or sum(a["status"] != "duration" for a in attempts) > 2
    ):
        raise ValueError("Inconsistent source queue")
    if (
        any(
            report.get(k) is not False
            for k in ("training", "automaticLabels", "audioUsed")
        )
        or any(
            report.get(k) is not True
            for k in ("wallMasked", "overlayMasked", "downloaded")
        )
        or report["fps"] != 30
        or report["frames"] != 30 * window_seconds
        or not 750 <= report["seconds"] <= 12000
        or not 0 <= report["first"] - int(0.20 * report["seconds"]) <= 0.04
        or not math.isclose(
            report["end"] - report["first"], window_seconds, abs_tol=1e-6
        )
        or not _hash(report["videoSha256"])
        or report["maskedSha256"] != masked
    ):
        raise ValueError("Unexpected masked recording or clock")
    for previous in earlier:
        if not _hash(previous["videoSha256"]):
            raise ValueError("Missing previous source digest")
        if (
            previous["source"] == report["source"]
            or previous["videoSha256"] == report["videoSha256"]
            or previous.get("maskedSha256") == masked
        ):
            raise ValueError("Previously reviewed recording")


def _seal_continuity(result, summary, journals):
    """Check all four feeds and bind evidence to the same decision log."""
    if (
        set(summary["inputs"]) != set(plai_quartet.FILES)
        or summary.get("experimentalEndings") is not True
        or summary.get("cameraFps") != 30
        or not summary.get("rayIdentity")
    ):
        raise ValueError("Incomplete quartet continuity forecast")
    metric = summary["metricContacts"]
    evidence = {
        "before.jsonl": metric["beforeSha256"],
        "contacts.jsonl": metric["sha256"],
        "apparent-range.jsonl": metric["rangeSha256"],
        "rear-candidates.jsonl": metric["rearSha256"],
        "racket-rays.jsonl": summary["racketRefinement"]["trackedSha256"],
        "excluded.jsonl": summary["excludedSha256"],
        "phases.jsonl": summary["phaseSha256"],
    }
    if summary["apparentRange"]["sha256"] != evidence["apparent-range.jsonl"]:
        raise ValueError("Mismatched apparent range journal")
    for name, pin in evidence.items():
        if swoosh.sha(result / name) != pin:
            raise ValueError(f"Changed continuity journal {name}")
    journals.update(evidence)


def run(
    intake,
    video,
    model,
    marks,
    assets,
    output,
    *,
    previous=(),
    queue=None,
    experimental_endings=False,
    net_plane=False,
    measured_flights=False,
    ball_continuity=False,
    window_seconds=SECONDS,
):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    # Enable the matched reconstruction and judging path as one option.
    # Preserve the old call signature and receipts for archived runs.
    if ball_continuity:
        net_plane = measured_flights = experimental_endings = True
    sources = [intake, video, marks, model, *previous]
    if queue is not None:
        sources.append(queue)
    pins = [swoosh.sha(path) for path in sources]
    info = json.loads(intake.read_bytes())
    catalog = json.loads(CATALOG.read_bytes())
    if queue is not None:
        from .plai_refresh import pinned_queue

        catalog = pinned_queue(queue, catalog, info)
    validate(
        info,
        catalog,
        [json.loads(p.read_bytes()) for p in previous],
        pins[1],
        window_seconds=window_seconds,
    )
    cfg = json.loads(marks.read_bytes())
    if cfg["videoSha256"] != pins[1] or cfg["appearanceSha256"] != pins[3]:
        raise ValueError("Review or appearance pin has changed")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".trial-") as tmp:
        work = Path(tmp)
        stage = work / "trial"
        stage.mkdir()
        scene = stage / "scene.json"
        coverage = plai_native_scene.run(
            video,
            model,
            marks,
            scene,
            net_plane=net_plane,
            **({"measured_flights": True} if measured_flights else {}),
            **({"observed_continuity": True} if ball_continuity else {}),
        )
        if coverage["frames"] != info["frames"]:
            raise ValueError("Reconstruction does not cover the planned window")
        print("Reconstructed", coverage, flush=True)
        render = work / "render"
        plai_quartet.render(scene, render)
        lens = json.loads((render / "render.json").read_bytes())
        if lens["frames"] != info["frames"] or lens["scene"] != swoosh.sha(scene):
            raise ValueError("Rendering clock or scene changed")
        print("Rendered", lens["frames"], flush=True)
        result = stage / "forecast"
        summary = swoosh.run(
            assets,
            result,
            pixels=render / "pixels",
            temporal_depth=True,
            experimental_endings=experimental_endings,
            **({"ball_continuity": True} if ball_continuity else {}),
        )
        if (
            summary["inputs"] != lens["outputs"]
            or summary["audioUsed"] is not False
            or summary["scoreEligible"] is not False
            or summary["simulated"] is not True
            or summary["start"] != 0
            or abs(summary["end"] - window_seconds) > 1e-6
            or [swoosh.sha(path) for path in sources] != pins
        ):
            raise ValueError("Forecast inputs changed or clock truncated")
        journals = {
            k: swoosh.sha(result / k)
            for k in ("optical.jsonl", "events.jsonl", "score.jsonl", "summary.json")
        }
        if "rayIdentity" in summary:
            identity = summary["rayIdentity"]
            raw = "optical-raw.jsonl"
            audit = "ray-identity.jsonl"
            journals[audit] = swoosh.sha(result / audit)
            if identity["rawSha256"] != summary["opticalSha256"]:
                journals[raw] = swoosh.sha(result / raw)
            if (
                journals["optical.jsonl"] != summary["opticalSha256"]
                or journals.get(raw, journals["optical.jsonl"]) != identity["rawSha256"]
                or journals[audit] != identity["auditSha256"]
            ):
                raise ValueError("Ray identity journal changed")
        if (
            journals["events.jsonl"] != summary["forecastSha256"]
            or journals["score.jsonl"] != summary["scoreSha256"]
        ):
            raise ValueError("Forecast journal changed")
        seal = {
            "source": info["source"],
            "intake": pins[0],
            "windowSeconds": window_seconds,
            "masked": pins[1],
            "marks": pins[2],
            "appearance": pins[3],
            "previous": pins[4 : 4 + len(previous)],
            "render": lens,
            "forecast": journals,
            "netPlaneRequested": net_plane,
            "netPlaneBearings": coverage.get("netPlaneBearings", 0),
            "experimentalEndingsRequested": experimental_endings,
            "experimentalEndingsActive": summary.get("experimentalEndings", False),
        }
        if queue is not None:
            seal["queue"] = pins[-1]
        if measured_flights:
            seal.update(
                measuredFlights=True,
                floorArcRays=coverage["floorArcRays"],
                measuredGapRays=coverage["measuredGapRays"],
            )
        if ball_continuity:
            _seal_continuity(result, summary, journals)
            seal.update(
                ballContinuity=True,
                observedBridgeRays=coverage["observedBridgeRays"],
                observedTailRays=coverage["observedTailRays"],
            )
        (stage / "seal.json").write_text(json.dumps(seal, indent=2))
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
        return seal


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for argument in ("intake", "video", "model", "marks", "assets", "output"):
        cli.add_argument(argument, type=Path)
    cli.add_argument("--window-seconds", type=int, choices=WINDOWS, default=SECONDS)
    cli.add_argument(
        "--queue", type=Path, help="Pinned queue.json for a refreshed catalogue"
    )
    cli.add_argument("--previous", action="append", default=[], type=Path)
    cli.add_argument(
        "--experimental-endings",
        action="store_true",
        help="Enable additional deep-flight hypotheses before freezing the forecast",
    )
    cli.add_argument(
        "--net-plane",
        action="store_true",
        help="Use measured approaches and drops near the mesh during reconstruction",
    )
    cli.add_argument(
        "--measured-flights",
        action="store_true",
        help="Fit court-height turns and confirm short flight extensions on observed pixels",
    )
    cli.add_argument(
        "--ball-continuity",
        action="store_true",
        help="Use observed source rays, metric contacts and the four-camera continuity judge",
    )
    print(json.dumps(run(**vars(cli.parse_args()))))
