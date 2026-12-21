"""Owner-only aggregate counters over the current, authorized pilot corpus.

A useful fragment is a screening candidate for at least one task, including
motion in a warm-up or replay. It is not necessarily a game or a usable label.
Coverage measures seconds in decoded windows, not the fraction of all frames
decoded by the sparse sampler. The original is never removed by screening.
"""
from __future__ import annotations

import json

from . import experiment


_USEFUL = {"gameplay", "rally", "warmup", "drill", "free_play", "replay", "montage"}
_DISCARDED = {"other_sport", "empty_court", "camera_test", "black", "freeze", "blur"}


def _screening(db):
    # Legacy checkpoints may lack receipts. Never infer a cache hit from them.
    rows = db.execute("""
        SELECT r.sha, r.duration, s.data, p.cache_hit, p.seconds_sampled
        FROM recordings r JOIN jobs j ON j.recording=r.id
        JOIN stages c ON c.cache_key=j.checkpoint
        JOIN stages s ON s.stage='screen' AND s.cache_key=CASE WHEN c.stage='screen'
            THEN c.cache_key ELSE json_extract(c.data,'$.screen') END
        LEFT JOIN receipts p ON p.job_id=j.id AND p.key=s.cache_key
        WHERE j.state='done' AND r.state='done' AND r.process=1
          AND r.sha IS NOT NULL AND r.asset IS NOT NULL
        ORDER BY s.created DESC, s.cache_key DESC, r.id""")
    roles = {k:dict(count=0, seconds=0.) for k in ("useful","discarded","unknown")}
    kinds = {}
    seen = set()
    processed = hits = missing = 0
    duration = sampled = decoded = 0.

    def add(kind, seconds):
        role = "useful" if kind in _USEFUL else "discarded" if kind in _DISCARDED else "unknown"
        for counter in (roles[role], kinds.setdefault(kind, dict(count=0,seconds=0.))):
            counter["count"] += 1
            counter["seconds"] += seconds

    for sha, length, data, hit, measured in rows:
        processed += 1
        hits += hit == 1
        missing += hit is None
        if sha in seen:
            continue
        seen.add(sha)
        # Keep the latest screening for each SHA, even across versions and sources.
        result = json.loads(data)
        meta = result["metadata"]
        length = meta.get("duration_s", length)
        duration += length
        end = observed = 0.
        for interval in result["intervals"]:
            start, stop = interval["start"], interval["end"]
            if start > end:
                add("unknown", start-end)
            kind = interval["kind"]
            seconds = stop-start
            add(kind, seconds)
            if kind not in {"corrupt","time_jump"} and interval.get("reason") != "not_sampled":
                observed += seconds
            end = stop
        if end < length:
            add("unknown", length-end)
        attempted = meta.get("sampled_seconds", measured)
        if attempted is None:
            attempted = observed
        sampled += min(length, attempted)
        decoded += min(length, attempted, observed)
    return dict(processed=processed, unique_originals=len(seen), cache_hits=hits,
                missing_receipts=missing, duration_seconds=duration, sampled_seconds=sampled,
                decoded_seconds=decoded, coverage=decoded/duration if duration else None,
                useful_fragments=roles["useful"]["count"], useful_seconds=roles["useful"]["seconds"],
                discarded_minutes=roles["discarded"]["seconds"]/60,
                unknown_seconds=roles["unknown"]["seconds"], by_role=roles, by_kind=kinds)


def _learning(db):
    # Inspect all runs, not just the recent history shown by experiment.report.
    # Losing a validation label invalidates use of the whole comparison, too.
    runs, used = db.execute("""
        WITH valid AS (
          SELECT e.run_id FROM review_experiments e
          JOIN review_datasets d ON d.version=e.dataset_version
          WHERE d.stale_at IS NULL AND json_extract(e.result,'$.status')='completed'
            AND NOT EXISTS (
              SELECT 1 FROM review_experiment_members x
              JOIN review_labels l ON l.label_id=x.label_id
              LEFT JOIN review_access t ON t.id=l.task_id
              WHERE x.run_id=e.run_id AND
                (l.revoked_at IS NOT NULL OR t.can_train IS NOT 1 OR t.split<>x.split)))
        SELECT count(DISTINCT v.run_id), count(DISTINCT m.label_id)
          FROM valid v JOIN review_experiment_members m ON m.run_id=v.run_id
          WHERE m.split='train'""").fetchone()
    disputed = db.execute("""
        SELECT count(*) FROM review_access t JOIN review_aggregates a ON a.task_id=t.id
        WHERE t.split<>'test' AND a.state IN ('disagreement','expert') AND NOT EXISTS (
          SELECT 1 FROM review_labels l WHERE l.task_id=t.id AND l.revoked_at IS NULL
          AND json_extract(l.body,'$.answer')<>'revoke')""").fetchone()[0]
    # Count a correction only where the frozen binary model supplied a decision
    # and a current expert label contradicts that decision. No votes or controls.
    corrections = db.execute("""
        SELECT count(*) FROM review_access t
          JOIN review_labels l ON l.task_id=t.id JOIN review_predictions p ON p.task_id=t.id
        WHERE t.split<>'test' AND t.question IN ('serve','net') AND l.revoked_at IS NULL
          AND json_extract(t.spec,'$.control_answer') IS NULL AND p.model_version<>'unspecified'
          AND json_type(p.prediction,'$.probability') IN ('real','integer')
          AND json_extract(p.prediction,'$.probability') BETWEEN 0 AND 1
          AND json_extract(l.body,'$.answer') IN ('yes','no')
          AND (json_extract(p.prediction,'$.probability') >= ?)
              <> (json_extract(l.body,'$.answer')='yes')""", (experiment._BASELINE,)).fetchone()[0]
    return dict(valid_experiments=runs, used_train_labels=used, disputed_tasks=disputed,
                confirmed_corrections=corrections)


def report(db) -> dict:
    """Read the database initialized by worker.init. Unknown measurements stay null."""
    return dict(**_screening(db), **_learning(db), gpu_minutes=None, forecast_seconds=None)
