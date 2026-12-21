"""Post-inference scorer for a single PARI game on the virtual four-camera rig.

Read only the completed prediction and the archived OCR score ledger. The
operator's updates are evidence of points, not serve or contact timestamps.
Sides follow the score engine (-1 near, +1 far). Game counts are relative.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

from check_end_game import compare as compare_scores

# Archived PARI 8 Marta ledger. Pin the exact reference used before this run.
LEDGER_SHA256 = "14483e914b4befdd2709170cea5fe1894c8bc3b5c7a4216d29938cc668e810df"
# Team maps are fixed by clip setup, not selected by the number of matches.
CLIPS = {
    (3740, 3850): ("primary", 0),
    (3850, 3978): ("next", 0),
    (3978, 4087): ("control", 0),
    (4087, 4345): ("game28", 0),
    (4630, 4810): ("holdout", 1),
}


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def validate_prediction(prediction):
    if prediction.get("schema") == "end-court-game-v1":
        raise ValueError("the external end-camera predictor is not a rig prediction")
    start, end, near = (prediction[k] for k in ("start", "end", "nearTeam"))
    if not (finite(start) and finite(end) and type(near) is int):
        raise ValueError("invalid clock or team map")
    clip, expected_near = CLIPS.get((start, end), (None, None))
    if clip and expected_near != near:
        raise ValueError("team map differs from the predeclared clip setup")
    if not isinstance(prediction["rallies"], list):
        raise ValueError("rallies must be a list")
    for r in prediction["rallies"]:
        t, ready, side = r["t"], r["readyAt"], r["winnerSide"]
        if not (finite(r["start"]) and finite(ready)
                and (t is None or finite(t) and t > r["start"])
                and (side is None or type(side) is int and side in (-1, 1))):
            raise ValueError("invalid terminal time or side")
        if r["credited"] and (t is None or side is None):
            raise ValueError("cannot credit a point with unknown outcome")
        if r["credited"] and not (
                isinstance(r["games"], list) and len(r["games"]) == 2
                and all(type(n) is int and n >= 0 for n in r["games"])
                and isinstance(r["displayPoints"], list) and len(r["displayPoints"]) == 2
                and all(p in ("0", "15", "30", "40", "AD") for p in r["displayPoints"])
                and isinstance(r["reason"], str) and r["reason"].strip()):
            raise ValueError("invalid score display or missing reason")
    return clip


def ledger_matches(prediction, credits):
    """Check the engine journal too when included with the prediction."""
    if "estimatedScore" not in prediction:
        return None
    board = prediction["estimatedScore"]
    results = board["pointResults"]
    if board["pointCount"] != len(credits) or len(results) != len(credits):
        return False
    if credits and any(board[key] != credits[-1][key] for key in ("games", "displayPoints")):
        return False
    for a, r in zip(results, credits):
        team = prediction["nearTeam"] if r["winnerSide"] == -1 else 1 - prediction["nearTeam"]
        if a["team"] != team or any(a[k] != r[k] for k in ("winnerSide", "t", "readyAt")):
            return False
        if any(k in r and r[k] != a.get(k) for k in ("id", "ballId")):
            return False
    return True


def compare(prediction, reference):
    clip = validate_prediction(prediction)
    result = compare_scores(prediction, reference)
    rallies = prediction["rallies"]
    credits = [r for r in rallies if r["credited"]]
    journal_ok = ledger_matches(prediction, credits)
    # Alignment uses terminal times alone. Availability is checked separately
    # to distinguish an offline reconstruction from a running score.
    previous_ready = -math.inf
    on_time = True
    in_order = True
    for row in result["rows"]:
        if row["candidate"] is None:
            continue
        i = row["candidate"] - 1
        rally = rallies[i]
        row.update(reason=rally.get("reason"), winnerSide=rally["winnerSide"])
        if not row["credited"]:
            continue
        ready = rally["readyAt"]
        deadline = rallies[i+1]["start"] if i+1 < len(rallies) else prediction["end"]
        row["readyByNextServeOrEnd"] = ready <= deadline
        row["creditInOrder"] = previous_ready < ready <= prediction["end"]
        previous_ready = ready
        on_time &= row["readyByNextServeOrEnd"]
        in_order &= row["creditInOrder"]
    matched = result["success"]
    success = matched and in_order and journal_ok is not False and prediction.get("complete", True) is True
    # A clean sweep cannot on its own establish side discrimination. These
    # baselines assume perfect segmentation and are for winner labels only.
    winners = [row["referenceWinner"] for row in result["rows"] if row["event"] is not None]
    top, bottom = winners.count("top"), winners.count("bottom")
    near, far = (top, bottom) if prediction["nearTeam"] == 0 else (bottom, top)
    result.update(clip=clip, scoreSequenceMatches=matched, creditClockValid=in_order,
                  engineJournalMatches=journal_ok, success=success,
                  completeBeforeNextServeOrEnd=success and on_time,
                  winnerLabelBaseline=dict(alwaysNearCorrect=near, alwaysFarCorrect=far,
                                           bothSidesWonPoints=bool(near and far)),
                  referenceClock="operator_score_update", contactTimingVerified=False)
    return result


def check_files(prediction_path, reference_path):
    prediction = prediction_path.read_bytes()
    ledger = reference_path.read_bytes()
    if hashlib.sha256(ledger).hexdigest() != LEDGER_SHA256:
        raise ValueError("reference differs from archived PARI score_events.csv")
    reference = csv.DictReader(io.StringIO(ledger.decode("utf-8-sig"), newline=""))
    result = compare(json.loads(prediction), reference)
    result.update(referenceSha256=LEDGER_SHA256,
                  predictionSha256=hashlib.sha256(prediction).hexdigest(),
                  referenceSource="PARI 8 Marta, 2026-09-20, historical OCR score ledger with manual corrections")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve() in (args.prediction.resolve(), args.reference.resolve()):
        parser.error("output must be separate from both inputs")
    report = check_files(args.prediction, args.reference)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}))
