"""Measure tracking support at reviewed endings, separately from inference.

A visible bearing is evidence of a detection, not verification of a bounce
or even of ball identity. A digest pins data, not the time it was frozen.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from .plai_rig_eval import (
    NON_POINTS,
    TOLERANCE,
    _checked,
    _sealed,
    _unique_links,
    assess,
)
from .plai_rig_exchange import Tape


def breakdown(tape, calls, window):
    report = assess(calls, window)
    start, end = window["bounds"]
    events = [e for e in calls if start <= e["t"] < end]
    labels = window["labels"]
    links = _unique_links(labels, events, TOLERANCE)
    tails = {k: Counter() for k in ("correct", "wrong", "abstained", "missed")}
    nonpoints = {k: {"reviewed": 0, "called": 0} for k in NON_POINTS}
    for i, label in enumerate(labels):
        kind, side = label["kind"], label["side"]
        if label["confidence"] == "low":
            continue
        if kind in NON_POINTS:
            nonpoints[kind]["reviewed"] += 1
            nonpoints[kind]["called"] += int(i in links)
            continue
        if kind != "point" or side is None:
            continue
        outcome = "missed"
        if i in links:
            predicted = events[links[i]]["side"]
            if predicted is None:
                outcome = "abstained"
            else:
                outcome = "correct" if predicted == side else "wrong"
        t = label["t"]
        stats = tails[outcome]
        stats["points"] += 1
        if t - 0.5 < max(start, tape.times[0]) or t > tape.times[-1]:
            stats["incompleteWindow"] += 1
            continue
        seen = tape.through(t - 0.5, t)
        if not seen:
            stats["noBearing"] += 1
        elif any(math.isfinite(p.depth) for p in seen):
            stats["withStereo"] += 1
        else:
            stats["bearingOnly"] += 1
    return {
        "score": report,
        "highOnly": assess(calls, window, high_only=True),
        "lastHalfSecond": tails,
        "nonPoints": nonpoints,
    }


def audit(run, optical, forecast, reference, review):
    events = _sealed(run / "events.jsonl", forecast)
    meta = json.loads((run / "summary.json").read_bytes())
    if (
        meta.get("schema") != "swoosh-quartet-v1"
        or meta.get("audioUsed") is not False
        or meta.get("scoreEligible") is not False
        or meta.get("forecastSha256") != forecast
    ):
        raise ValueError("Expected the corresponding provisional quartet run")
    _checked(optical, meta["opticalSha256"])
    tape = Tape(optical)
    result = breakdown(tape, events, json.loads(_checked(reference, review)))
    _checked(optical, meta["opticalSha256"])
    _checked(run / "events.jsonl", forecast)
    return {
        "forecastSha256": forecast,
        "referenceSha256": review,
        "opticalSha256": meta["opticalSha256"],
        "scoreCertified": False,
        **result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("optical", type=Path)
    parser.add_argument(
        "forecast", help="SHA-256 of events.jsonl recorded before review"
    )
    parser.add_argument(
        "reference", type=Path, help="Single reviewed bounds/labels JSON"
    )
    parser.add_argument("review", help="SHA-256 of reference")
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
