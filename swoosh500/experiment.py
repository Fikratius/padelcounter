"""Offline threshold calibration for a frozen event detector.

Scores from the same model version and question are comparable. The target
is a binary visible event, not point attribution. Nothing here writes to the
live detector, scoring engine, or a model registry.
"""
import hashlib
import json
from collections import defaultdict

from . import reviews


_METHOD = "event-threshold-balanced-v1"
_BASELINE = 0.5


def init(db):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS review_experiments (
      run_id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
      dataset_version TEXT NOT NULL REFERENCES review_datasets(version),
      result TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS review_experiment_members (
      run_id TEXT NOT NULL REFERENCES review_experiments(run_id),
      split TEXT NOT NULL CHECK(split IN ('train','val')),
      label_id INTEGER NOT NULL REFERENCES review_labels(label_id),
      PRIMARY KEY(run_id, label_id)
    );
    """)


def _digest(obj):
    return hashlib.sha256(reviews._json(obj).encode()).hexdigest()


def _eligible(db, labels, skipped):
    """Keep enough provenance to reproduce both sides of the comparison."""
    for label in labels:
        if label["question"] not in ("net", "serve"):
            continue
        p = db.execute("SELECT prediction,model_version FROM review_predictions WHERE task_id=?",
                       (label["task_id"],)).fetchone()
        prediction = json.loads(p["prediction"])
        score = prediction.get("probability") if isinstance(prediction, dict) else None
        if not reviews._number(score) or not 0 <= score <= 1:
            skipped["missing_probability"] += 1
            continue
        if p["model_version"] == "unspecified" or p["model_version"] != label["model_version"]:
            skipped["missing_model_version"] += 1
            continue
        fields = ("task_id", "label_id", "episode_id", "group_id", "match_id", "source_id",
                  "clip_version", "question", "answer", "pts", "time_base", "model_version")
        yield dict({k: label[k] for k in fields}, probability=score)


def _metrics(rows, threshold):
    tp = fp = tn = fn = 0
    for example in rows:
        positive = example["answer"] == "yes"
        predicted = example["probability"] >= threshold
        if positive:
            tp += predicted
            fn += not predicted
        else:
            fp += predicted
            tn += not predicted
    return dict(n=len(rows), matches=len({r["match_id"] for r in rows}),
                true_positive=tp, false_positive=fp, true_negative=tn, false_negative=fn,
                accuracy=(tp+tn)/len(rows), balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2)


def _fit(train):
    """Consider gaps between distinct training scores, never validation scores.

    Sweep the sorted scores once. Minimize integer-weighted balanced error,
    breaking ties towards the unchanged threshold.
    """
    rows = sorted(train, key=lambda x: x["probability"])
    positives = sum(x["answer"] == "yes" for x in rows)
    negatives = len(rows)-positives
    fp, fn = negatives, 0
    baseline = _metrics(rows, _BASELINE)
    best = (baseline["false_positive"]*positives + baseline["false_negative"]*negatives,
            0, _BASELINE)
    for i, row in enumerate(rows[:-1]):
        if row["answer"] == "yes":
            fn += 1
        else:
            fp -= 1
        a, b = row["probability"], rows[i+1]["probability"]
        if a < b:
            threshold = (a+b)/2
            if threshold == a:  # adjacent representable floats
                threshold = b
            best = min(best, (fp*positives + fn*negatives, abs(threshold-_BASELINE), threshold))
    return best[2]


def _compare(question, model, train, val):
    info = dict(question=question, model_version=model, train_count=len(train), val_count=len(val))
    for split, rows in (("train", train), ("val", val)):
        if {r["answer"] for r in rows} != {"yes", "no"}:
            return dict(info, status="blocked", reason=split+"_needs_both_classes")
    for key in ("group_id", "match_id"):
        if {r[key] for r in train} & {r[key] for r in val}:
            return dict(info, status="blocked", reason="overlapping_groups")
    corrections = [r["label_id"] for r in train
                   if (r["probability"] >= _BASELINE) != (r["answer"] == "yes")]
    if not corrections:
        return dict(info, status="blocked", reason="no_confirmed_training_error")
    threshold = _fit(train)
    before = _metrics(val, _BASELINE)
    after = _metrics(val, threshold)
    improves = (after["balanced_accuracy"] > before["balanced_accuracy"]
                and after["false_positive"] <= before["false_positive"]
                and after["false_negative"] <= before["false_negative"])
    return dict(info, status="completed", correction_label_ids=corrections,
                baseline_threshold=_BASELINE, candidate_threshold=threshold,
                candidate_version=_digest([_METHOD, question, model, train, threshold]),
                train_before=_metrics(train, _BASELINE), train_after=_metrics(train, threshold),
                before=before, after=after,
                delta_balanced_accuracy=after["balanced_accuracy"] - before["balanced_accuracy"],
                decision="review_required" if improves else "reject")


def _read(db, row):
    result = json.loads(row["result"])
    invalid = [r[0] for r in db.execute("""SELECT m.label_id FROM review_experiment_members m
                  JOIN review_labels l ON l.label_id=m.label_id
                  WHERE m.run_id=? AND l.revoked_at IS NOT NULL ORDER BY m.label_id""", (row["run_id"],))]
    stale = db.execute("SELECT stale_at FROM review_datasets WHERE version=?",
                       (row["dataset_version"],)).fetchone()[0]
    if invalid or stale:
        result.update(status="stale", requires_rebuild=True, revoked_label_ids=invalid)
        for comparison in result["comparisons"]:
            if comparison["status"] == "completed":
                comparison["original_decision"] = comparison["decision"]
                comparison["decision"] = "invalidated"
    return dict(result, created_at=row["created_at"])


def run(db):
    """Freeze train and development inputs atomically. Identical runs are idempotent."""
    with reviews._write(db):
        snapshot = reviews.export_dataset(db)
        skipped = defaultdict(int)
        train = list(_eligible(db, snapshot["labels"], skipped))
        val = list(_eligible(db, reviews._confirmed(db, "val"), skipped))
        cohorts = defaultdict(lambda: {"train": [], "val": []})
        for split, items in (("train", train), ("val", val)):
            for item in items:
                cohorts[item["question"], item["model_version"]][split].append(item)
        comparisons, used = [], {"train": [], "val": []}
        for (question, model), data in sorted(cohorts.items()):
            result = _compare(question, model, **data)
            comparisons.append(result)
            if result["status"] == "completed":
                for split in used:
                    used[split].extend(data[split])
        run_id = _digest([_METHOD, snapshot["version"], train, val, dict(skipped)])
        outcome = dict(run_id=run_id, method=_METHOD, dataset_version=snapshot["version"],
                       validation_version=_digest(val), promoted=False, requires_rebuild=False,
                       status="completed" if used["train"] else "blocked",
                       comparisons=comparisons, skipped=dict(skipped),
                       train=used["train"], val=used["val"])
        if not used["train"]:
            outcome["reason"] = "no_eligible_event_labels" if not cohorts else "insufficient_evidence"
        db.execute("INSERT OR IGNORE INTO review_experiments VALUES (?,?,?,?)",
                   (run_id, reviews._now(), snapshot["version"], reviews._json(outcome)))
        db.executemany("INSERT OR IGNORE INTO review_experiment_members VALUES (?,?,?)",
                       [(run_id, split, item["label_id"]) for split in used for item in used[split]])
        row = db.execute("SELECT * FROM review_experiments WHERE run_id=?", (run_id,)).fetchone()
        return _read(db, row)


def report(db):
    """Owner-only history. Report invalidation even before the next calibration."""
    runs = [_read(db, row) for row in db.execute(
        "SELECT * FROM review_experiments ORDER BY rowid DESC LIMIT 20")]
    return dict(status=runs[0]["status"] if runs else "not_run", promoted=False, runs=runs)
