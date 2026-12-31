"""Compare sealed quartet decisions and actual display awards offline.

Verify all decision journals before opening a visual review. Both scores use
the same reviewed denominator, reciprocal timing rule and unresolved barriers.
This is a side-at-time diagnostic, not proof of a correct team or match score.
The forecast pin binds bytes, not provenance or the date of a prediction.
"""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from . import observed_ends
from .plai_rig_eval import TOLERANCE, _checked, _number, _sealed, _unique_links, assess
from .plai_rig_judge import write
from .swoosh import scoreboard, sha


def _verify_identity(run: Path, meta: dict) -> None:
    """Recreate the released rays and every exclusion from the original packets."""
    raw = run / "optical-raw.jsonl"
    optical = run / "optical.jsonl"
    changes = run / "ray-identity.jsonl"
    if "rayIdentity" not in meta and not raw.exists() and not changes.exists():
        if optical.is_file():
            _checked(optical, meta.get("opticalSha256"))
        return

    from .plai_ray_identity import clean

    info = meta.get("rayIdentity")
    inputs = meta.get("inputs", {})
    if (
        not isinstance(info, dict)
        or info.get("schema") != "quartet-ray-identity-v1"
        or not isinstance(inputs, dict)
    ):
        raise ValueError("Missing or invalid ray identity metadata")
    # The publisher omits a duplicate raw journal for an unchanged stream.
    if not raw.exists() and info.get("rawSha256") == meta.get("opticalSha256"):
        raw = optical
    for path, digest in (
        (raw, info.get("rawSha256")),
        (optical, meta.get("opticalSha256")),
        (changes, info.get("auditSha256")),
    ):
        if not path.is_file() or sha(path) != digest:
            raise ValueError(f"Missing or inconsistent identity journal: {path.name}")
    if "optical.jsonl" in inputs and inputs["optical.jsonl"] != info["rawSha256"]:
        raise ValueError("Optical receipt does not match the original rays")

    with TemporaryDirectory() as root:
        replay = Path(root) / optical.name
        expected = clean(raw, replay)
        expected["auditSha256"] = write(Path(root) / changes.name, expected.pop("audit"))
        expected["rawSha256"] = sha(raw)
        # Strict JSON comparison also distinguishes false from zero.
        if sha(replay) != meta["opticalSha256"] or json.dumps(
            expected, sort_keys=True
        ) != json.dumps(info, sort_keys=True):
            raise ValueError("Ray identity replay disagrees with the released journals")


def _journals(
    run: Path, forecast: str
) -> tuple[dict, list[dict], list[dict], list[dict]]:
    calls = _sealed(run / "events.jsonl", forecast)
    meta = json.loads((run / "summary.json").read_bytes())
    if (
        meta.get("schema") != "swoosh-quartet-v1"
        or meta.get("forecastSha256") != forecast
        or meta.get("scoreEligible") is not False
        or meta.get("scoreCertified") is not False
        or meta.get("audioUsed") is not False
        or meta.get("simulated") is not True
        or meta.get("initialScore") != "assumed_zero"
        or type(meta.get("changeEnds")) is not bool
        or meta.get("events") != len(calls)
        or not _number(meta.get("start"))
        or not _number(meta.get("end"))
        or any(
            not meta["start"] <= e["t"] <= e["availableAt"] <= meta["end"]
            for e in calls
        )
    ):
        raise ValueError("Expected the corresponding silent provisional quartet run")

    def journal(name: str, key: str) -> list[dict]:
        data = _checked(run / f"{name}.jsonl", meta.get(key))
        return list(map(json.loads, data.splitlines()))

    scores = journal("score", "scoreSha256")
    phases = journal("phases", "phaseSha256")
    rejected = journal("excluded", "excludedSha256")
    if "phaseOnlySha256" in meta or (run / "phase-only.jsonl").is_file():
        _checked(run / "phase-only.jsonl", meta.get("phaseOnlySha256"))
    if "temporalDepth" in meta or (run / "depth.jsonl").is_file():
        info = meta.get("temporalDepth")
        if (
            not isinstance(info, dict)
            or info.get("schema") != "causal-depth-v1"
            or info.get("scoreEligible") is not False
        ):
            raise ValueError("Invalid depth diagnostics")
        data = _checked(run / "depth.jsonl", info.get("sha256"))
        lines = data.splitlines()
        if len(lines) != info.get("estimates") or dict(
            Counter(json.loads(row)["method"] for row in lines)
        ) != info.get("methods"):
            raise ValueError("Inconsistent depth statistics")
    if "metricContacts" in meta or (run / "contacts.jsonl").exists():
        metric = meta.get("metricContacts")
        if (
            not isinstance(metric, dict)
            or metric.get("schema") != "metric-contacts-v1"
            or metric.get("scoreEligible") is not False
            or metric.get("rangeSha256") != meta.get("apparentRange", {}).get("sha256")
        ):
            raise ValueError("Inconsistent metric contact metadata")
        _checked(run / "before.jsonl", metric.get("beforeSha256"))
        _checked(run / "apparent-range.jsonl", metric.get("rangeSha256"))
        contacts = _checked(run / "contacts.jsonl", metric.get("sha256"))
        items = list(map(json.loads, contacts.splitlines()))
        rear = run / "rear-candidates.jsonl"
        if rear.exists() or "rearSha256" in metric or "racketRefinement" in meta:
            raw = _checked(rear, metric.get("rearSha256"))
            candidates = list(map(json.loads, raw.splitlines()))
            if (
                len(candidates) != metric.get("rearCandidates")
                or sum(c.get("method") == "rear_tangent" for c in candidates)
                != metric.get("rearTangent")
                or any(
                    c["surface"] != "rear_glass"
                    or c["scoreEligible"] is not False
                    or c["observed"] is not False
                    or not meta["start"] <= c["t"] <= c["availableAt"] <= meta["end"] + 1e-8
                    for c in candidates
                )
            ):
                raise ValueError("Invalid rear-glass candidate journal")
        if (
            Counter(e["surface"] for e in items) != metric.get("counts")
            or any(e["scoreEligible"] is not False or e["observed"] is not False
                   or not meta["start"] <= e["t"] <= e["availableAt"] <= meta["end"] + 1e-8
                   for e in items)
        ):
            raise ValueError("Unexpected contact stream or timing")
    tracking = run / "racket-rays.jsonl"
    peaks = meta.get("racketRefinement", {})
    if tracking.exists() or "trackedSha256" in peaks or "modeLatchedAt" in meta:
        if (
            peaks.get("scoringInput") is not False
            or peaks.get("scoreEligible") is not False
            or not tracking.is_file()
            or sha(tracking) != peaks.get("trackedSha256")
        ):
            raise ValueError("Missing or inconsistent non-scoring ball track")
    _verify_identity(run, meta)
    if [p["at"] for p in phases if p["phase"] == "point"] != [
        e["availableAt"] for e in calls
    ]:
        raise ValueError("Inconsistent phase times")
    if any(
        not isinstance(q, dict)
        or not _number(q.get("t"))
        or not meta["start"] <= q["t"] <= meta["end"]
        for q in rejected
    ):
        raise ValueError("Invalid rejection time")
    swaps = meta.get("observedEndChanges")
    if swaps is not None and (
        meta["changeEnds"]
        or not (run / "optical.jsonl").is_file()
        or swaps
        != observed_ends.detect(
            run / "optical.jsonl",
            policy=meta.get("observedEndPolicy", observed_ends.LEGACY),
        )
    ):
        raise ValueError("Missing or inconsistent end-change observations")
    expected, final = scoreboard(calls, meta["changeEnds"], swaps, provisional_end=meta.get("provisionalEnd", False))
    # Replaying the display catches even a self-consistently rehashed file.
    if (
        scores != expected
        or final != meta.get("lastScore")
        or meta.get("unawarded") != sum(not s["awarded"] for s in expected)
    ):
        raise ValueError("Score journal disagrees with the forecast")
    return meta, calls, expected, rejected


def _metrics(events: list[dict], window: dict) -> dict:
    result = assess(events, window)
    n = result["known"]
    result["accuracy"] = result["correct"] / n if n else None
    return result


def _stage(reference: dict, linked: dict | None, nearby: list, rejected: list) -> str:
    if linked is not None:
        return "correct" if linked["side"] == reference["side"] else "wrong"
    if nearby:
        return "ambiguous"
    return "nearbyRejected" if rejected else "noProposal"


def _call(e: dict, s: dict) -> dict:
    return {
        "t": e["t"],
        "availableAt": e["availableAt"],
        "side": e["side"],
        "evidence": e.get("evidence"),
        "awarded": s["awarded"],
        "team": s["team"],
        "pointCount": s["pointCount"],
        "status": s["status"],
    }


def team_metrics(calls, scores, window):
    """Use independently labelled teams. Never infer the reference from our display."""
    labels = []
    assigned = False
    for row in window["labels"]:
        if row["kind"] == "point" and row["side"] and row["confidence"] != "low":
            team = row.get("team")
            if team is None:
                return None
            if type(team) is not int or team not in (0, 1):
                raise ValueError("Expected reference team 0 or 1")
            if "nearTeam" in row:
                near = row["nearTeam"]
                if (
                    type(near) is not int
                    or near not in (0, 1)
                    or (near == team) != (row["side"] == "near")
                ):
                    raise ValueError("Contradictory reference team and court side")
            assigned = True
            row = {**row, "side": ("near", "far")[team]}
        labels.append(row)
    if not assigned:
        return None
    # Encode teams in the same binary alphabet for reciprocal time matching.
    paid = [
        {**e, "side": ("near", "far")[s["team"]]}
        for e, s in zip(calls, scores, strict=True)
        if s["awarded"]
    ]
    return _metrics(paid, {**window, "labels": labels})


def audit(run: Path, reference: Path, forecast: str, review: str | None = None) -> dict:
    meta, calls, scores, rejected = _journals(run, forecast)
    data = reference.read_bytes() if review is None else _checked(reference, review)
    obj = json.loads(data)
    window = obj.get("all", obj)
    timed = _metrics(calls, window)
    start, end = window["bounds"]
    if start < meta["start"] - 1e-6 or end > meta["end"] + 1e-6:
        raise ValueError("Review outside the capture interval")
    records = [_call(e, s) for e, s in zip(calls, scores, strict=True)]
    finished = next((q for q in records if q["status"] in ("finished", "finish_pending")), None)
    stopped = next((q for q in records if not q["awarded"]), None)
    credited = [e for e, s in zip(calls, scores, strict=True) if s["awarded"]]
    awarded = _metrics(credited, window)
    labels = window["labels"]
    visible = [e for e in records if start <= e["t"] < end]
    paid = [e for e in visible if e["awarded"]]
    links = _unique_links(labels, visible, TOLERANCE)
    kept = _unique_links(labels, paid, TOLERANCE)
    rows = []
    matched = set()
    for i, row in enumerate(labels):
        if row["kind"] != "point" or row["confidence"] == "low" or row["side"] is None:
            continue
        t = row["t"]
        nearby = [q for q in visible if t - TOLERANCE <= q["t"] <= t + TOLERANCE]
        excluded = [
            {
                "t": q["t"],
                "side": q.get("side"),
                "reason": q.get("reason"),
                "evidence": q.get("evidence"),
            }
            for q in rejected
            if start <= q["t"] < end and t - TOLERANCE <= q["t"] <= t + TOLERANCE
        ]
        call = visible[links[i]] if i in links else None
        if call is not None:
            matched.add(links[i])
        award = paid[kept[i]] if i in kept else None
        stage = _stage(row, call, nearby, excluded)
        actual = [q for q in nearby if q["awarded"]]
        awarded_stage = (
            "unawarded"
            if nearby and not actual
            else _stage(row, award, actual, excluded)
        )
        rows.append(
            {
                "t": t,
                "side": row["side"],
                "confidence": row["confidence"],
                "stage": stage,
                "awardedStage": awarded_stage,
                "call": call,
                "award": award,
                "nearby": nearby,
                "rejected": excluded,
            }
        )
    timed["stages"] = Counter(q["stage"] for q in rows)
    awarded["stages"] = Counter(q["awardedStage"] for q in rows)
    # A final visual label may lag the estimated contact. Do not count that
    # same point as evidence that the display finished prematurely.
    remaining = [
        q["t"] for q in rows if finished and q["t"] > finished["t"] + TOLERANCE
    ]
    return {
        "schema": "plai-transfer-audit-v1",
        "forecastSha256": forecast,
        "referenceSha256": sha256(data).hexdigest(),
        "scoreSha256": meta["scoreSha256"],
        "scoreEligible": False,
        "scoreCertified": False,
        "bounds": window["bounds"],
        "timed": timed,
        "awarded": awarded,
        "teamAwards": team_metrics(calls, scores, window),
        "finishedAt": finished["availableAt"] if finished and finished["status"] == "finished" else None,
        "projectedFinishAt": finished["availableAt"] if finished else None,
        "firstUnawarded": stopped,
        "firstKnownAfterFinish": remaining[0] if remaining else None,
        "knownAfterFinish": len(remaining),
        "unmatchedCalls": [q for i, q in enumerate(visible) if i not in matched],
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("forecast", help="Pinned SHA-256 of events.jsonl")
    parser.add_argument("--review", help="Optional pinned SHA-256 of review")
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
