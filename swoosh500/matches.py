"""Private owner adjudication. Caller authenticates the owner, never trust a role in JSON.

Intervals are half-open in original seconds. The owner supplies ordered, changing
visual/audio tokens per interval when available. They are evidence of possible
reuse, never camera synchronization or proof that two games are identical.
"""
from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter, defaultdict

from .catalog import key, uid


def init(db):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS match_history(
      revision INTEGER PRIMARY KEY, match_id TEXT REFERENCES matches(id),
      decision TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS match_split(
      name TEXT PRIMARY KEY, split TEXT NOT NULL);
    CREATE TRIGGER IF NOT EXISTS match_split_check BEFORE INSERT ON match_split
    WHEN EXISTS(SELECT 1 FROM match_split WHERE name=NEW.name AND split<>NEW.split)
    BEGIN SELECT RAISE(ABORT,'match split conflict'); END;
    CREATE TABLE IF NOT EXISTS match_audit(
      id TEXT PRIMARY KEY, error INTEGER NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE INDEX IF NOT EXISTS segment_recording ON segments(recording);
    CREATE TRIGGER IF NOT EXISTS match_revoke AFTER UPDATE ON recordings
    WHEN NEW.process<>1 OR NEW.asset IS NULL OR NEW.state<>'done' OR NEW.duration<OLD.duration
    BEGIN
      UPDATE matches SET confirmed=0,continuous=0,independent=0,
        evidence=json_set(evidence,'$.reason','recording_changed','$.counted',json('false'))
        WHERE id IN (SELECT match_id FROM segments WHERE recording=NEW.id);
    END;
    """)
    # Keep historical assignments even after revisions. Enforce in both directions
    # so a later catalog refresh or derived clip cannot bypass a prior grouping.
    keys = {"recordings": ["'g:'||{p}group_id", "'m:recording:'||{p}id", "'s:'||{p}sha",
                           "'v:'||{p}source_id||':'||{p}external_id"]}
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='review_tasks'").fetchone():
        keys["review_tasks"] = ["'g:'||{p}group_id", "'m:'||{p}match_id"]
    with db:
        for table, names in keys.items():
            statements = []
            for template in names:
                name = template.format(p="")
                db.execute(f"""INSERT OR IGNORE INTO match_split
                  SELECT {name},split FROM {table}
                  WHERE split<>'unassigned' AND ({name}) IS NOT NULL""")
                expr = template.format(p="NEW.")
                statements.append(f"""INSERT OR IGNORE INTO match_split SELECT {expr},NEW.split
                                    WHERE ({expr}) IS NOT NULL AND NOT EXISTS
                                    (SELECT 1 FROM match_split WHERE name=({expr}) AND split=NEW.split);""")
            for action in ("INSERT", "UPDATE"):
                db.execute(f"""CREATE TRIGGER IF NOT EXISTS lock_{table}_{action}
                  AFTER {action} ON {table} WHEN NEW.split<>'unassigned'
                  BEGIN {' '.join(statements)} END""")


def _screenings(db):
    for row in db.execute("""SELECT j.recording,s.cache_key,s.data FROM jobs j
        JOIN recordings r ON r.id=j.recording
        JOIN stages c ON c.cache_key=j.checkpoint
        JOIN stages s ON s.cache_key=CASE WHEN c.stage='screen' THEN c.cache_key
                                    ELSE json_extract(c.data,'$.screen') END
        WHERE j.state='done' AND r.process=1 AND r.state='done' AND s.stage='screen'"""):
        yield row[0], row[1], json.loads(row[2])


def _sequence(tokens):
    # Four consecutive tokens and at least three distinct values. Exclude still
    # backgrounds, silence and simple alternating patterns from duplicate cues.
    return {tuple(tokens[i:i+4]) for i in range(len(tokens)-3)
            if len(set(tokens[i:i+4])) >= 3}


def _related(current, other):
    common = set()
    for a in current["segments"]:
        for b in other["segments"]:
            same = a["sha"] == b["sha"]
            if same and a["t0"] < b["t1"] and b["t0"] < a["t1"]:
                common.add("sha_overlap")
            for channel in ("visual", "audio", "motion"):
                if _sequence(a[channel]) & _sequence(b[channel]):
                    common.add(channel + "_sequence")
    # Distinct, non-overlapping games in the same original can share a group.
    same_original = {a["sha"] for a in current["segments"]} & {
        b["sha"] for b in other["segments"]}
    if not same_original:
        if current["group_id"] == other["group_id"]:
            common.add("owner_group")
        for field in ("group_id", "video"):
            if {a[field] for a in current["segments"]} & {b[field] for b in other["segments"]}:
                common.add("shared_" + field)
    return sorted(common)


def _prepare(db, body):
    flags = {"confirmed", "continuous", "independent"}
    if type(body) is not dict or body.keys() - flags - {"id","group_id","segments","evidence"}:
        raise ValueError("match fields")
    if any(type(body.get(f, False)) is not bool for f in flags):
        raise ValueError("boolean owner decisions required")
    evidence = body.get("evidence", "")
    if (not isinstance(evidence, str) or len(evidence) > 500 or "://" in evidence
            or (body.get("confirmed") and not evidence.strip())):
        raise ValueError("owner evidence required without URLs")
    items = body.get("segments")
    if type(items) is not list or not 1 <= len(items) <= 128:
        raise ValueError("segments")
    result = dict(id=key(body.get("id")), group_id=key(body.get("group_id")),
                  evidence=evidence, related=[], segments=[],
                  **{f:body.get(f, False) for f in flags})
    reason = None
    screens = {rid:data for rid, _, data in _screenings(db)}
    ends = {}
    splits = set()
    for item in items:
        if type(item) is not dict or item.keys() - {"recording","t0","t1","visual","audio"}:
            raise ValueError("segment fields")
        rid = key(item.get("recording"))
        row = db.execute("SELECT * FROM recordings WHERE id=?", (rid,)).fetchone()
        if not row or not row["process"] or not row["asset"] or not row["sha"]:
            raise ValueError("authorized original required")
        splits.add(row["split"])
        a, b = item.get("t0"), item.get("t1")
        if (any(type(t) not in (int,float) for t in (a,b))
                or not 0 <= a < b <= row["duration"] or a < ends.get(rid, 0)):
            raise ValueError("invalid or overlapping segment")
        if rid in ends and a != ends[rid]:
            reason = "unknown_gap"
        ends[rid] = b
        if row["state"] != "done" or rid not in screens:
            reason = "screen_pending"
        else:
            windows = [w for w in screens[rid]["intervals"] if w["start"] < b and a < w["end"]]
            # Only the trusted owner can attest unsampled spans. Explicit
            # unknown observations and technical gaps remain unresolved.
            if (not windows or windows[0]["start"] > a or windows[-1]["end"] < b
                    or any(x["end"] != y["start"] for x,y in zip(windows,windows[1:]))
                    or any(w["kind"] in {"freeze","time_jump","black","corrupt","blur"}
                           or w["kind"] == "unknown" and w.get("reason") != "not_sampled"
                           for w in windows)):
                reason = "unknown_gap"
            elif not any(w["kind"] in ("gameplay","rally") for w in windows):
                reason = "unknown_gameplay"
        segment = dict(recording=rid, t0=a, t1=b, camera=row["camera"], sha=row["sha"],
                       group_id=row["group_id"], video=uid(row["source_id"], row["external_id"]))
        # Reuse decoded worker motion observations. Ignore static court geometry.
        segment["motion"] = [
            uid(w["quadrant_counts"], round(w["motion_fraction"], 3), w.get("bursts"))
            for w in screens.get(rid, {}).get("metadata", {}).get("windows", [])
            if w["start"] >= a and w["end"] <= b and w.get("activity")
            and "quadrant_counts" in w and "motion_fraction" in w]
        for channel in ("visual","audio"):
            tokens = item.get(channel, [])
            if type(tokens) is not list or len(tokens) > 2048:
                raise ValueError("fingerprint")
            segment[channel] = [key(t) for t in tokens]
        result["segments"].append(segment)
    if len(splits) != 1 or "unassigned" in splits:
        raise ValueError("assign related recordings to one split")
    result["split"] = splits.pop()
    result["reason"] = reason or ("unconfirmed" if not result["confirmed"] else
                                  "unknown_continuity" if not result["continuous"] else None)
    return result


def _audit_key(row):
    return uid("audit-v1", row["id"], row["segments"], row["evidence"])


def register(db, body: dict) -> dict:
    """Replace a whole owner assessment, retaining the segments of every revision."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        result = _prepare(db, body)
        mid = result["id"]
        try:
            db.executemany("INSERT OR IGNORE INTO match_split VALUES(?,?)",
                           [(k, result["split"]) for k in ("m:"+mid, "g:"+result["group_id"])])
        except sqlite3.IntegrityError as exc:
            raise ValueError("match split conflict") from exc
        for row in db.execute("SELECT evidence FROM matches WHERE id<>? ORDER BY id", (mid,)):
            other = json.loads(row[0])
            reasons = _related(result, other)
            if not reasons:
                continue
            if result["split"] != other["split"]:
                raise ValueError("related match split conflict")
            result["related"].append(dict(id=other["id"], reasons=reasons))
            if other["counted"]:
                result["reason"] = "possible_duplicate"
        if db.execute("SELECT 1 FROM match_audit WHERE id=? AND error=1",
                      (_audit_key(result),)).fetchone():
            result["reason"] = "audit_failed"
        result["counted"] = result["reason"] is None
        result["reason"] = result["reason"] or "owner_confirmed"
        encoded = json.dumps(result, sort_keys=True, allow_nan=False)
        old = db.execute("SELECT evidence FROM matches WHERE id=?", (mid,)).fetchone()
        if old and old[0] == encoded:
            return result
        ok = result["counted"]
        db.execute("""INSERT INTO matches VALUES(?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
          group_id=excluded.group_id,confirmed=excluded.confirmed,continuous=excluded.continuous,
          independent=excluded.independent,evidence=excluded.evidence""",
                   (mid,result["group_id"],ok,ok,ok and result["independent"],encoded))
        db.execute("DELETE FROM segments WHERE match_id=?", (mid,))
        db.executemany("INSERT INTO segments VALUES(?,?,?,?)",
                       [(mid,s["recording"],s["t0"],s["t1"]) for s in result["segments"]])
        db.execute("INSERT INTO match_history(match_id,decision) VALUES(?,?)", (mid,encoded))
    return result


def _estimate(errors, n):
    """Descriptive Wilson interval for a completed baseline only, per stratum."""
    if n < 10:
        return None
    p, z = errors/n, 1.96
    center = p + z*z/(2*n)
    radius = z * math.sqrt((p*(1-p)+z*z/(4*n))/n)
    scale = 1 + z*z/n
    return dict(rate=p, wilson95=[max(0,(center-radius)/scale),min(1,(center+radius)/scale)])


def _audit(db, rows):
    # Stable pseudo-random hash order, one sample per original, not per alias.
    # An error expands review to 20%. Never pool adaptive and baseline samples.
    categories = defaultdict(dict)
    for rid, cache, data in _screenings(db):
        for w in data["intervals"]:
            kind = w["kind"]
            ident = uid("audit-v1", cache, w["start"], w["end"], kind)
            categories[kind][ident] = dict(id=ident, recording=rid, kind=kind,
                                           t0=w["start"], t1=w["end"])
    for row in rows:
        if row["counted"] or row["reason"] == "audit_failed":
            ident = _audit_key(row)
            categories["full_match"][ident] = dict(id=ident, match_id=row["id"], kind="full_match")
    votes = dict(db.execute("SELECT id,error FROM match_audit"))
    pending, stats = [], {}
    for kind, group in sorted(categories.items()):
        ids = sorted(group)
        base = ids[:math.ceil(len(ids)*.05)]
        sampled = [votes[i] for i in base if i in votes]
        target = ids[:math.ceil(len(ids)*.20)] if any(sampled) else base
        pending.extend(group[i] for i in target if i not in votes)
        reviewed = [votes[i] for i in target if i in votes]
        stats[kind] = dict(population=len(ids), baseline=len(base), requested=len(target),
                           reviewed=len(reviewed), errors=sum(reviewed),
                           baseline_estimate=_estimate(sum(sampled),len(base))
                           if len(sampled)==len(base) else None)
    return dict(pending=pending, categories=stats)


def audit(db, body: dict) -> dict:
    """Owner marks an incorrect decision, e.g. missed useful interval or false full match."""
    if type(body) is not dict or set(body) != {"id","error"} or type(body["error"]) is not bool:
        raise ValueError("audit fields")
    with db:
        db.execute("BEGIN IMMEDIATE")
        summary = report(db)["audit"]
        item = next((r for r in summary["pending"] if r["id"] == body["id"]), None)
        if not item:
            raise ValueError("audit not pending")
        db.execute("INSERT INTO match_audit(id,error) VALUES(?,?)", (body["id"], body["error"]))
        if item["kind"] == "full_match" and body["error"]:
            mid = item["match_id"]
            db.execute("""UPDATE matches SET confirmed=0,continuous=0,independent=0,
                        evidence=json_set(evidence,'$.reason','audit_failed','$.counted',json('false'))
                        WHERE id=?""", (mid,))
            db.execute("""INSERT INTO match_history(match_id,decision)
                          SELECT id,evidence FROM matches WHERE id=?""", (mid,))
    return report(db)["audit"]


def report(db) -> dict:
    rows = [json.loads(r[0]) for r in db.execute("SELECT evidence FROM matches ORDER BY id")]
    counted = [r for r in rows if r["counted"]]
    splits = Counter(r["split"] for r in counted)
    return dict(full_matches=len(counted), with_reference=sum(r["independent"] for r in counted),
                by_split={k:splits[k] for k in ("train","val","test")},
                matches=rows, audit=_audit(db,rows))
