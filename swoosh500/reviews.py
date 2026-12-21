"""Blind clip review, versioned human decisions and train-only snapshots.

The HTTP layer supplies the authenticated pseudonym and owner role. Clip paths
refer to *already prepared* derivatives inside its media root. Ingestion must
attest masking, rights, frame alignment and the mapping on the reference frame.
Never pass a user's request body as the task spec or as the owner flag.
"""
import hashlib
import json
import math
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from fractions import Fraction


_YES_NO = {"yes": "Да", "no": "Нет"}
_VISIBLE = {"visible": "Отмечено"}
_ORDER = {"floor_glass": "Пол → стекло", "glass_floor": "Стекло → пол"}
_QUESTIONS = {
    "net": ("Мяч коснулся сетки?", _YES_NO),
    "serve": ("Это подача?", _YES_NO),
    "contact": ("Отметьте момент контакта", _VISIBLE),
    "ball": ("Где мяч на кадре?", _VISIBLE),
    "bounds": ("Отметьте начало и конец розыгрыша", _VISIBLE),
    "order": ("В каком порядке мяч коснулся поверхностей?", _ORDER),
    "outcome": ("Чем закончился розыгрыш?", {
        "point": "Очко разыграно", "continued": "Игра продолжилась",
        "second_serve": "Вторая подача", "replay": "Переигровка",
        "non_game": "Эпизод не игровой",
    }),
    "winner": ("Кому начислить очко?", {
        "near": "Ближней паре", "far": "Дальней паре", "no_point": "Никому",
    }),
}
_OTHER = {"unclear": "Не видно", "skip": "Пропустить",
          "bad_video": "Плохое видео", "longer": "Нужен больший фрагмент"}
_FIELDS = ("frame", "start_frame", "end_frame", "last_hit")
_SCHEMA = 1


def _json(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _now():
    return datetime.now(timezone.utc).isoformat()


def _check(ok, field):
    if not ok:
        raise ValueError(f"invalid {field}")


def _text(x, field):
    _check(isinstance(x, str) and 0 < len(x) <= 512 and x.strip() == x
           and all(c.isprintable() for c in x), field)


def _number(x):
    return type(x) in (float, int) and -2**53 < x < 2**53 and math.isfinite(x)


def _frame(x, size):
    return type(x) is int and 0 <= x < size


@contextmanager
def _write(db):
    # Do not commit unrelated work on a connection with an outer transaction.
    outer = db.in_transaction
    db.execute("SAVEPOINT review_write" if outer else "BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        if outer:
            db.execute("ROLLBACK TO review_write")
            db.execute("RELEASE review_write")
        else:
            db.execute("ROLLBACK")
        raise
    else:
        db.execute("RELEASE review_write" if outer else "COMMIT")


def init(db):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS review_tasks (
      episode INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE,
      match_id TEXT NOT NULL, group_id TEXT NOT NULL, source_id TEXT NOT NULL,
      episode_id TEXT NOT NULL, clip_version TEXT NOT NULL, clip_path TEXT NOT NULL,
      question TEXT NOT NULL, split TEXT NOT NULL, public INTEGER NOT NULL,
      priority INTEGER NOT NULL, spec TEXT NOT NULL, created_at TEXT NOT NULL,
      UNIQUE(match_id,source_id,episode_id,clip_version,question)
    );
    CREATE INDEX IF NOT EXISTS review_queue ON review_tasks(public,priority DESC);
    CREATE TABLE IF NOT EXISTS review_predictions (
      task_id TEXT PRIMARY KEY REFERENCES review_tasks(id), model_version TEXT NOT NULL,
      prediction TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS review_answers (
      task_id TEXT NOT NULL REFERENCES review_tasks(id), voter TEXT NOT NULL,
      revision INTEGER NOT NULL, body TEXT NOT NULL, created_at TEXT NOT NULL,
      PRIMARY KEY(task_id,voter,revision)
    );
    CREATE VIEW IF NOT EXISTS review_current AS
      SELECT a.* FROM review_answers a WHERE NOT EXISTS (
        SELECT 1 FROM review_answers b WHERE a.task_id=b.task_id
        AND a.voter=b.voter AND b.revision>a.revision
      );
    CREATE TABLE IF NOT EXISTS review_aggregates (
      task_id TEXT PRIMARY KEY REFERENCES review_tasks(id),
      state TEXT NOT NULL, summary TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS review_labels (
      label_id INTEGER PRIMARY KEY, task_id TEXT NOT NULL REFERENCES review_tasks(id),
      revision INTEGER NOT NULL, body TEXT NOT NULL, basis TEXT NOT NULL,
      created_at TEXT NOT NULL, revoked_at TEXT, UNIQUE(task_id,revision)
    );
    CREATE TABLE IF NOT EXISTS review_datasets (
      version TEXT PRIMARY KEY, created_at TEXT NOT NULL, stale_at TEXT
    );
    CREATE TABLE IF NOT EXISTS review_members (
      version TEXT NOT NULL REFERENCES review_datasets(version),
      label_id INTEGER NOT NULL REFERENCES review_labels(label_id),
      PRIMARY KEY(version,label_id)
    );
    CREATE TRIGGER IF NOT EXISTS review_mark_stale AFTER UPDATE OF revoked_at ON review_labels
    WHEN OLD.revoked_at IS NULL AND NEW.revoked_at IS NOT NULL
    BEGIN
      UPDATE review_datasets SET stale_at=NEW.revoked_at WHERE stale_at IS NULL AND version IN
        (SELECT version FROM review_members WHERE label_id=NEW.label_id);
    END;
    """)
    if _catalogue(db):
        _init_access(db)


def _catalogue(db):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='recordings'").fetchone()


def _origin(db, s, *, infer_group=False):
    """Resolve once. Never substitute a later version with the same external ID."""
    mid, sid = s["match_id"], s["source_id"]
    explicit = mid.startswith("recording:")
    if not _catalogue(db):
        _check(not explicit, "missing catalogue")
        return None
    if explicit:
        rows = db.execute("SELECT * FROM recordings WHERE id=?", (mid.split(":", 1)[1],)).fetchall()
    else:
        rows = db.execute("""SELECT * FROM recordings WHERE id=?
            OR (source_id=? AND external_id=?) LIMIT 2""", (mid, sid, mid)).fetchall()
        if not rows and not db.execute("SELECT 1 FROM sources WHERE id=?", (sid,)).fetchone():
            return None  # Standalone owner-attested derivative without a catalogue source.
    _check(len(rows) == 1, "missing or ambiguous recording")
    row = rows[0]
    if infer_group:
        s["group_id"] = row["group_id"]
    _check(row["source_id"] == sid and row["group_id"] == s["group_id"]
           and row["split"] == s["split"] and row["sha"] and row["asset"]
           and row["process"] == 1 and row["state"] in ("queued", "done")
           and (not s["public"] or row["public"] == 1)
           and (not s["training"] or row["training"] == 1), "recording rights")
    return row["id"], row["sha"]


def _init_access(db):
    # A binding deliberately survives deletion. Missing originals must not
    # turn back into standalone clips, even after a worker restart.
    db.executescript("""
    CREATE TABLE IF NOT EXISTS review_origins (
      task_id TEXT PRIMARY KEY REFERENCES review_tasks(id), recording TEXT NOT NULL, sha TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS review_recording ON review_origins(recording);
    CREATE TABLE IF NOT EXISTS review_releases (
      task_id TEXT NOT NULL REFERENCES review_tasks(id), revision INTEGER NOT NULL,
      approved INTEGER NOT NULL, created_at TEXT NOT NULL, PRIMARY KEY(task_id,revision));
    BEGIN IMMEDIATE;
    DROP VIEW IF EXISTS review_access;
    CREATE VIEW review_access AS
      SELECT t.*, (t.split<>'test' AND (o.task_id IS NULL OR r.public=1) AND
             coalesce((SELECT approved FROM review_releases p WHERE p.task_id=t.id
                       ORDER BY revision DESC LIMIT 1),t.public)=1) AS can_publish,
             (o.task_id IS NULL OR r.training=1) AS can_train
      FROM review_tasks t LEFT JOIN review_origins o ON o.task_id=t.id
      LEFT JOIN recordings r ON r.id=o.recording
      WHERE (o.task_id IS NULL AND t.match_id NOT LIKE 'recording:%'
             AND NOT EXISTS (SELECT 1 FROM sources WHERE id=t.source_id))
         OR (r.source_id=t.source_id AND r.group_id=t.group_id AND r.split=t.split
             AND r.sha=o.sha AND r.asset IS NOT NULL AND r.process=1 AND r.state IN ('queued','done')
             AND EXISTS (SELECT 1 FROM sources WHERE id=r.source_id));
    COMMIT;
    CREATE TRIGGER IF NOT EXISTS review_release_withdrawal AFTER UPDATE ON recordings
    WHEN (OLD.public=1 AND NEW.public IS NOT 1) OR (OLD.process=1 AND NEW.process IS NOT 1)
    BEGIN
      INSERT INTO review_releases
      SELECT p.task_id,max(p.revision)+1,0,CURRENT_TIMESTAMP FROM review_releases p
      JOIN review_origins o ON o.task_id=p.task_id WHERE o.recording=OLD.id GROUP BY p.task_id;
    END;
    CREATE TRIGGER IF NOT EXISTS review_original_changed AFTER UPDATE ON recordings
    WHEN NEW.process IS NOT 1 OR (OLD.training=1 AND NEW.training IS NOT 1)
      OR NEW.asset IS NULL OR NEW.state IS NULL OR NEW.state NOT IN ('queued','done')
      OR NEW.sha IS NOT OLD.sha OR NEW.source_id IS NOT OLD.source_id
      OR NEW.split IS NOT OLD.split OR NEW.group_id IS NOT OLD.group_id OR NEW.id IS NOT OLD.id
    BEGIN
      UPDATE review_labels SET revoked_at=CURRENT_TIMESTAMP WHERE revoked_at IS NULL AND task_id IN
        (SELECT task_id FROM review_origins WHERE recording=OLD.id);
    END;
    CREATE TRIGGER IF NOT EXISTS review_original_removed AFTER DELETE ON recordings
    BEGIN
      UPDATE review_labels SET revoked_at=CURRENT_TIMESTAMP WHERE revoked_at IS NULL AND task_id IN
        (SELECT task_id FROM review_origins WHERE recording=OLD.id);
      UPDATE review_origins SET sha='' WHERE recording=OLD.id;
    END;
    """)
    with _write(db):
        legacy = db.execute("""SELECT t.id,t.spec FROM review_tasks t
            LEFT JOIN review_origins o ON o.task_id=t.id WHERE o.task_id IS NULL
            AND (t.match_id LIKE 'recording:%' OR EXISTS (SELECT 1 FROM sources WHERE id=t.source_id)
                 OR EXISTS (SELECT 1 FROM recordings WHERE id=t.match_id))""").fetchall()
        for task in legacy:
            try:
                origin = _origin(db, json.loads(task["spec"]))
            except ValueError:
                origin = ("", "")
                _invalidate(db, task["id"])
            if origin:
                db.execute("INSERT INTO review_origins VALUES (?,?,?)", (task["id"], *origin))


def _accessible(db):
    # The reviews module also supports standalone, explicitly attested tasks.
    if _catalogue(db):
        return "review_access"
    return """(SELECT *,public AS can_publish,1 AS can_train
               FROM review_tasks WHERE match_id NOT LIKE 'recording:%')"""


def _prepare(spec):
    _check(type(spec) is dict, "spec")
    s = dict(split="train", public=False, masked=False, training=False,
             clip_version="1", model_version="unspecified", near_team=None,
             rotation=0, priority=0, reference_frame=0, whole_rally=False,
             group_id=spec.get("match_id"), prediction=None, control_answer=None)
    required = {"match_id", "source_id", "episode_id", "clip_path", "pts", "time_base", "question"}
    _check(required <= spec.keys() <= required | s.keys() | {"media_times", "context"}, "spec fields")
    s.update(spec)
    for k in ("match_id", "source_id", "episode_id", "group_id", "clip_path",
              "clip_version", "model_version", "question"):
        _text(s[k], k)
    _check("://" not in s["clip_path"] and ".." not in s["clip_path"].split("/"), "clip path")
    _check(s["question"] in _QUESTIONS and s["split"] in ("train", "val", "test"), "question/split")
    for k in ("public", "masked", "training", "whole_rally"):
        _check(type(s[k]) is bool, k)
    _check(not s["public"] or (s["masked"] and s["split"] != "test"), "public rights")
    if s["control_answer"] is not None:
        _check(s["split"] != "test" and s["control_answer"] in tuple(_QUESTIONS[s["question"]][1]),
               "control")
    _check(type(s["priority"]) is int and abs(s["priority"]) <= 1000, "priority")
    _check(type(s["rotation"]) is int and s["rotation"] in (0, 90, 180, 270), "rotation")
    _check(s["near_team"] is None or _frame(s["near_team"], 2), "near_team")
    pts, tb = s["pts"], s["time_base"]
    _check(type(pts) is list and 0 < len(pts) <= 100000
           and all(type(p) is int and _number(p) for p in pts)
           and all(a < b for a, b in zip(pts, pts[1:])), "pts")
    _check(type(tb) is list and len(tb) == 2
           and all(type(x) is int and 0 < x <= 2**31 for x in tb), "time_base")
    if "media_times" not in s:
        s["media_times"] = [(p-pts[0])*tb[0]/tb[1] for p in pts]
    media = s["media_times"]
    _check(type(media) is list and len(media) == len(pts)
           and all(_number(t) and t >= 0 for t in media)
           and all(a < b for a, b in zip(media, media[1:])), "media_times")
    ctx = s.setdefault("context", [0, len(pts)-1])
    _check(type(ctx) is list and len(ctx) == 2 and all(_frame(f, len(pts)) for f in ctx)
           and _frame(s["reference_frame"], len(pts)) and ctx[0] <= s["reference_frame"] <= ctx[1],
           "context/reference_frame")
    s["schema_version"] = _SCHEMA
    return s


def add_task(db, spec):
    s = _prepare(spec)
    prediction = _json(s.pop("prediction"))
    with _write(db):
        origin = _origin(db, s, infer_group="group_id" not in spec)
        conflict = db.execute("""SELECT 1 FROM review_tasks
            WHERE ((match_id=? OR group_id=? OR clip_path=?) AND split<>?)
               OR (match_id=? AND group_id<>?) OR (clip_path=? AND public<>?)""",
            (s["match_id"], s["group_id"], s["clip_path"], s["split"],
             s["match_id"], s["group_id"], s["clip_path"], s["public"])).fetchone()
        _check(not conflict, "related clip split or rights")
        rows = db.execute("""SELECT id,spec FROM review_tasks
            WHERE match_id=? AND source_id=? AND clip_version=? AND question=?""",
            (s["match_id"], s["source_id"], s["clip_version"], s["question"]))
        for row in rows:
            old = json.loads(row["spec"])
            if old["episode_id"] == s["episode_id"]:
                old_pred = db.execute("SELECT prediction FROM review_predictions WHERE task_id=?",
                                      (row["id"],)).fetchone()[0]
                _check(s == old and prediction == old_pred, "task conflict, version the clip")
                _check(_get(db, row["id"], True), "unavailable task")
                return row["id"]
            # Only merge close proposals on the identical frame sequence.
            if all(old[k] == val for k, val in s.items() if k not in ("episode_id", "reference_frame")):
                dt = abs(old["pts"][old["reference_frame"]] - s["pts"][s["reference_frame"]])
                if dt * Fraction(*s["time_base"]) <= Fraction(1, 5):
                    _check(_get(db, row["id"], True), "unavailable task")
                    return row["id"]
        tid = uuid.uuid4().hex
        db.execute("""INSERT INTO review_tasks
          (id,match_id,group_id,source_id,episode_id,clip_version,clip_path,question,
           split,public,priority,spec,created_at)
          VALUES (:id,:match_id,:group_id,:source_id,:episode_id,:clip_version,:clip_path,
                  :question,:split,:public,:priority,:spec,:now)""",
                   dict(s, id=tid, spec=_json(s), now=_now()))
        db.execute("INSERT INTO review_predictions VALUES (?,?,?)", (tid, s["model_version"], prediction))
        db.execute("INSERT INTO review_aggregates VALUES (?,'open','{}')", (tid,))
        if origin:
            db.execute("INSERT INTO review_origins VALUES (?,?,?)", (tid, *origin))
        return tid


def _get(db, tid, owner):
    return db.execute(f"""SELECT * FROM {_accessible(db)} WHERE id=?
        AND (? OR (can_publish=1 AND split<>'test'))""", (tid, owner is True)).fetchone()


def release(db, task_id, body):
    """Owner confirms the prepared derivative is safe to show. Cannot grant underlying rights."""
    with _write(db):
        row = _get(db, task_id, True)
        if not row:
            raise LookupError('task unavailable')
        approve = body.get('approve')
        _check(type(approve) is bool and type(body.get('revision')) is int
               and body.keys() <= {'approve','revision','mask_checked'}, 'release')
        revision = db.execute('SELECT coalesce(max(revision),0) FROM review_releases WHERE task_id=?',
                              (task_id,)).fetchone()[0]
        _check(body['revision'] == revision, 'stale release')
        if approve:
            _check(body.get('mask_checked') is True and row['split'] != 'test', 'mask or split')
            rights = db.execute("""SELECT 1 FROM review_origins o JOIN recordings r ON r.id=o.recording
                                  WHERE o.task_id=? AND r.public=1 AND r.process=1 AND r.sha=o.sha""",
                                (task_id,)).fetchone()
            _check(rights, 'no public rights')
        db.execute('INSERT INTO review_releases VALUES(?,?,?,?)', (task_id,revision+1,approve,_now()))
        return dict(task_id=task_id, public=approve, revision=revision+1)


def media_path(db, task_id, *, owner=False):
    row = _get(db, task_id, owner)
    return row["clip_path"] if row else None


def task(db, voter, task_id=None, *, owner=False):
    _text(voter, "voter")
    if task_id is None:
        row = db.execute(f"""SELECT t.* FROM {_accessible(db)} t JOIN review_aggregates a ON a.task_id=t.id
            WHERE t.split<>'test' AND (t.can_publish=1 OR ?) AND a.state IN ('open','disagreement')
            AND NOT EXISTS (SELECT 1 FROM review_answers v WHERE v.task_id=t.id AND v.voter=?)
            AND NOT EXISTS (SELECT 1 FROM review_labels l WHERE l.task_id=t.id AND revoked_at IS NULL
                            AND json_extract(l.body,'$.answer')<>'revoke')
            ORDER BY t.priority DESC, t.episode LIMIT 1""", (owner is True, voter)).fetchone()
    else:
        row = _get(db, task_id, owner)
    if not row:
        return None
    s = json.loads(row["spec"])
    out = {k: s[k] for k in ("schema_version", "clip_version", "pts", "time_base", "media_times",
                              "context", "whole_rally", "reference_frame", "rotation", "question")}
    prompt, options = _QUESTIONS[s["question"]]
    history = [dict(json.loads(r["body"]), revision=r["revision"], created_at=r["created_at"])
               for r in db.execute("""SELECT * FROM review_answers WHERE task_id=? AND voter=?
                                      ORDER BY revision""", (row["id"], voter))]
    return dict(out, id=row["id"], episode=row["episode"], media="/media/" + row["id"],
                prompt=prompt, choices=[dict(value=k, label=v) for k, v in (options | _OTHER).items()],
                history=history, mine=history[-1] if history else None)


def _validate(s, body, expert=False):
    allowed = {"answer", "confidence", "revision", "x", "y", "order", "missed", "wrong_time", *_FIELDS}
    _check(type(body) is dict and body.keys() <= allowed, "answer fields")
    b = dict(body)
    expected = b.pop("revision", None if expert else 0)
    _check((expert and expected is None) or (type(expected) is int and expected >= 0), "revision")
    q, value = s["question"], b.get("answer")
    choices = _QUESTIONS[q][1]
    _check(type(value) is str and (value in choices or value == "revoke"
           or value in _OTHER and (not expert or value == "unclear")), "answer")
    confidence = b.setdefault("confidence", 1.0)
    _check(_number(confidence) and 0 <= confidence <= 1, "confidence")
    if value not in choices:
        _check(b.keys() <= {"answer", "confidence"}, "non-answer annotations")
    for k in _FIELDS:
        if k in b:
            _check(_frame(b[k], len(s["pts"])), k)
    for k in ("missed", "wrong_time"):
        if k in b:
            _check(type(b[k]) is bool, k)
    if "order" in b:
        _check(b["order"] in tuple(_ORDER) and (q != "order" or b["order"] == value), "order")
    if "x" in b or "y" in b or (value == "visible" and q == "ball"):
        _check("frame" in b and all(_number(b.get(k)) and 0 <= b[k] <= 1 for k in ("x", "y")),
               "point")
    if "start_frame" in b or "end_frame" in b or (value == "visible" and q == "bounds"):
        _check("start_frame" in b and "end_frame" in b and b["start_frame"] < b["end_frame"],
               "bounds")
        for k in ("frame", "last_hit"):
            if k in b:
                _check(b["start_frame"] <= b[k] <= b["end_frame"], k)
    if value == "visible" and q == "contact":
        _check("frame" in b, "frame")
    return b, expected


def _aggregate(db, tid, s):
    # A browser session is a pseudonym, not proof of an independent person.
    # Do not pool unrelated optional annotations or average spatial labels.
    votes = [json.loads(r[0]) for r in db.execute(
        "SELECT body FROM review_current WHERE task_id=?", (tid,))]
    values = Counter(b["answer"] for b in votes)
    substantive = [b for b in votes if b["answer"] in _QUESTIONS[s["question"]][1]]
    keys = {"ball": ("frame", "x", "y"), "bounds": ("start_frame", "end_frame"),
            "contact": ("frame",)}.get(s["question"], ())
    unique = {tuple(b[k] for k in ("answer", *keys)) for b in substantive}
    state, candidate = "open", None
    if len(substantive) >= 3:
        if len(unique) == 1:
            state = "candidate"
            candidate = {k: substantive[0][k] for k in ("answer", *keys)}
        else:
            state = "expert" if len(substantive) >= 5 else "disagreement"
    summary = dict(counts=dict(values), substantive=len(substantive), candidate=candidate)
    db.execute("UPDATE review_aggregates SET state=?,summary=? WHERE task_id=?",
               (state, _json(summary), tid))


def _invalidate(db, tid, voter=None):
    current = db.execute("SELECT * FROM review_labels WHERE task_id=? AND revoked_at IS NULL",
                         (tid,)).fetchone()
    if not current or voter is not None and voter not in json.loads(current["basis"]):
        return
    now = _now()
    db.execute("UPDATE review_labels SET revoked_at=? WHERE label_id=?", (now, current["label_id"]))


def answer(db, voter, task_id, body, *, owner=False):
    _text(voter, "voter")
    with _write(db):
        row = _get(db, task_id, owner)
        if not row:
            raise LookupError("task unavailable")
        s = json.loads(row["spec"])
        b, expected = _validate(s, body)
        last = db.execute("""SELECT revision,body FROM review_current
                             WHERE task_id=? AND voter=?""", (task_id, voter)).fetchone()
        revision = last["revision"] if last else 0
        if last and expected in (revision-1, revision) and b == json.loads(last["body"]):
            return task(db, voter, task_id, owner=owner)
        _check(expected == revision, "stale revision")
        _check(last or b["answer"] != "revoke", "nothing to revoke")
        db.execute("INSERT INTO review_answers VALUES (?,?,?,?,?)",
                   (task_id, voter, revision+1, _json(b), _now()))
        if last:
            _invalidate(db, task_id, voter)
        _aggregate(db, task_id, s)
        return task(db, voter, task_id, owner=owner)


def adjudicate(db, task_id, body):
    """Owner-only entry point. Keep the revisions considered by the expert."""
    with _write(db):
        row = _get(db, task_id, True)
        if not row:
            raise LookupError("task unavailable")
        s = json.loads(row["spec"])
        b, expected = _validate(s, body, expert=True)
        last = db.execute("""SELECT * FROM review_labels WHERE task_id=?
                             ORDER BY revision DESC LIMIT 1""", (task_id,)).fetchone()
        revision = last["revision"] if last else 0
        if last and last["revoked_at"] is None and b == json.loads(last["body"]):
            return dict(task_id=task_id, label_id=last["label_id"], revision=revision, **b)
        _check(expected in (None, revision), "stale adjudication")
        _check(last or b["answer"] != "revoke", "nothing to revoke")
        _invalidate(db, task_id)
        basis = dict(db.execute("""SELECT voter,revision FROM review_current WHERE task_id=?
                                  ORDER BY voter""", (task_id,)))
        cur = db.execute("""INSERT INTO review_labels (task_id,revision,body,basis,created_at)
                            VALUES (?,?,?,?,?)""", (task_id, revision+1, _json(b), _json(basis), _now()))
        return dict(task_id=task_id, label_id=cur.lastrowid, revision=revision+1, **b)


def _confirmed(db, split="train"):
    _check(split in ("train", "val"), "development split")
    rows = db.execute(f"""SELECT t.spec,l.* FROM review_labels l
                         JOIN {_accessible(db)} t ON t.id=l.task_id
                         WHERE t.split=? AND t.can_train=1 AND l.revoked_at IS NULL
                         ORDER BY l.label_id""", (split,))
    for row in rows:
        s, b = json.loads(row["spec"]), json.loads(row["body"])
        q, value = s["question"], b["answer"]
        if not s["training"] or s["control_answer"] is not None or value not in _QUESTIONS[q][1]:
            continue
        if q == "winner" and value in ("near", "far"):
            if s["near_team"] is None:
                continue
            b["team"] = s["near_team"] if value == "near" else 1-s["near_team"]
        # A decision confirms just this question. Separate annotations on
        # a winner/serve vote have not had their own adjudication.
        fields = {"ball": ("frame", "x", "y"), "bounds": ("start_frame", "end_frame"),
                  "contact": ("frame",), "winner": ("team",)}.get(q, ())
        label = {k: s[k] for k in ("schema_version", "match_id", "source_id", "episode_id",
                                   "clip_version", "model_version", "question", "time_base",
                                   "reference_frame", "group_id")}
        label.update({k: b[k] for k in ("answer", "confidence", *fields) if k in b})
        label.update({k: row[k] for k in ("task_id", "label_id", "revision", "created_at")})
        label["reference_pts"] = s["pts"][s["reference_frame"]]
        label["pts"] = s["pts"][label.get("frame", s["reference_frame"])]
        if q == "bounds":
            label.update(start_pts=s["pts"][b["start_frame"]], end_pts=s["pts"][b["end_frame"]])
        if q == "ball":
            # Reverse the clockwise display transformation to source coordinates.
            x, y = b["x"], b["y"]
            label["x"], label["y"] = {0: (x, y), 90: (y, 1-x), 180: (1-x, 1-y),
                                       270: (1-y, x)}[s["rotation"]]
        label["target"] = {"ball": "tracker", "winner": "scoring_test",
                           "outcome": "scoring_test"}.get(q, "events")
        yield label


def export_dataset(db):
    with _write(db):
        labels = list(_confirmed(db))
        version = hashlib.sha256(_json(labels).encode()).hexdigest()
        db.execute("INSERT OR IGNORE INTO review_datasets(version,created_at) VALUES (?,?)",
                   (version, _now()))
        db.executemany("INSERT OR IGNORE INTO review_members VALUES (?,?)",
                       [(version, label["label_id"]) for label in labels])
        return dict(version=version, schema_version=_SCHEMA, split="train", labels=labels)


def stats(db):
    """Owner-only counters. Votes are sessions, never a count of people."""
    tasks = _accessible(db)

    def count(query):
        return db.execute(f"SELECT count(*) FROM {query} a JOIN {tasks} t ON t.id=a.task_id").fetchone()[0]

    states = dict(db.execute(f"""SELECT a.state,count(*) FROM review_aggregates a
                                 JOIN {tasks} t ON t.id=a.task_id GROUP BY a.state"""))
    controls = Counter()
    for r in db.execute(f"""SELECT t.spec,a.body FROM review_current a
                            JOIN {tasks} t ON t.id=a.task_id WHERE t.split<>'test'"""):
        s, b = json.loads(r["spec"]), json.loads(r["body"])
        if s["control_answer"] and b["answer"] in _QUESTIONS[s["question"]][1]:
            controls["correct" if b["answer"] == s["control_answer"] else "incorrect"] += 1
    return dict(tasks=sum(states.values()), states=states, answers=count("review_current"),
                revisions=count("review_answers"), controls=dict(controls),
                train_labels=sum(1 for _ in _confirmed(db)),
                stale_versions=[r[0] for r in db.execute(
                    "SELECT version FROM review_datasets WHERE stale_at IS NOT NULL ORDER BY created_at")])
