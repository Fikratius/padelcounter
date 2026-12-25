"""One private screening proposal per authorized recording, on the worker.

The input is the worker's immutable, checksum-verified local original. Never
publish a proposal here. Bands reduce scoreboard leakage but cannot attest
that all overlays are hidden. Full masking requires a separate owner check.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from fractions import Fraction
from pathlib import Path

from . import catalog, reviews, screen

_VERSION = "screen-clip-2"
_MAX_BYTES = 16_000_000
_QUESTIONS = ("serve", "net", "outcome")


def _allowed(db, record):
    if record.get("process") != 1 or record.get("split") not in ("train", "val"):
        return False
    current = db.execute("SELECT * FROM recordings WHERE id=?", (record["id"],)).fetchone()
    return (current is not None and current["state"] not in ("live", "metadata_only", "revoked")
            and current["sha"] and current["asset"] and all(
                current[k] == record.get(k) for k in ("process", "split", "training", "source_id",
                                                       "sha", "group_id", "version", "asset")))


def _candidate(result, question):
    """Choose one event, with times relative to the original video stream."""
    duration = result["metadata"]["duration_s"]
    rows = result["intervals"]
    playable = ("rally", "gameplay")
    events = result.get("anomalies", [])
    if events:
        for event in events:
            if (not isinstance(event, dict) or event.get("question") not in _QUESTIONS
                    or not reviews._number(event.get("time_s"))
                    or not 0 <= event["time_s"] < duration):
                raise ValueError("invalid anomaly")
        # A missed serve can trigger a chain of score discrepancies. Only
        # consider the first event until the detector recomputes the rest.
        first = min(events, key=lambda e: (e["time_s"], _QUESTIONS.index(e["question"])))
        focus = first["time_s"]
        if not any(r["start"] <= focus < r["end"] and r["kind"] in (*playable, "unknown")
                   for r in rows):
            return None
        length = min(11.5, duration)
        start = min(max(focus-length/2, 0), duration-length)
        return round(start, 6), round(length, 6), first, 100

    options = []
    for i, row in enumerate(rows):
        if row["kind"] not in (*playable, "unknown"):
            continue
        a, b = row["start"], row["end"]
        if not (0 <= a < b <= duration and b-a >= .5):
            continue
        if row.get("reason") == "not_sampled":
            if not (0 < i < len(rows)-1 and rows[i-1]["kind"] in playable
                    and rows[i+1]["kind"] in playable):
                continue
        # Review an uncertain stretch first. Otherwise sample a likely
        # exchange as a control. Do not propose a winner at a file boundary.
        priority = 10 if row["kind"] == "unknown" else 0
        options.append((-priority, a, b))
    if not options:
        return None
    rank, a, b = min(options)
    length = min(11.5, b-a)
    focus = (a+b)/2
    return round(focus-length/2, 6), round(length, 6), dict(time_s=focus, question=question), -rank


def _prediction(event, meta):
    if "probability" not in event:
        return event.get("model_version", f"screen-{meta.get('screening_version', 1)}"), None
    p = event["probability"]
    if (event["question"] == "outcome" or not reviews._number(p) or not 0 <= p <= 1
            or not event.get("model_version")):
        raise ValueError("invalid event prediction")
    return event["model_version"], {"probability": p}


def _encode(source, destination, meta, start, length):
    origin = float(meta.get("start_time") or meta.get("container_start_time") or 0)
    offset = origin - float(meta.get("container_start_time") or 0)
    # FFmpeg autorotates before the filter graph. Capture each original
    # presentation tick before resetting the derivative's presentation clock.
    tb = Fraction(meta["time_base"])
    vf = ("showinfo=checksum=0,setpts=PTS-STARTPTS,"
          "scale=w='min(960,iw)':h='min(720,ih)':force_original_aspect_ratio=decrease:"
          "force_divisible_by=2,drawbox=x=0:y=0:w=iw:h=ih*0.15:color=black:t=fill,"
          "drawbox=x=0:y=ih*0.89:w=iw:h=ih*0.11:color=black:t=fill,format=yuv420p")
    proc = screen._run([
        "ffmpeg", "-hide_banner", "-nostdin", "-nostats", "-xerror", "-filter_threads", "1",
        "-threads", "1", "-copyts", "-ss", str(max(0, start+offset)), "-t", str(length),
        *screen._INPUT, "-i", source, "-map", f"0:{meta['stream_index']}",
        "-map_metadata", "-1", "-map_chapters", "-1", "-an", "-sn", "-dn", "-vf", vf,
        "-c:v", "libx264", "-threads", "1", "-preset", "veryfast", "-crf", "22",
        "-maxrate", "5M", "-bufsize", "5M", "-bf", "0", "-enc_time_base", meta["time_base"],
        # A zero-duration final packet can land outside the MP4 edit list.
        # With no B-frames the previous PTS interval is a usable fallback.
        # Keep any supplied duration and all original presentation ticks.
        "-bsf:v", r"setts=duration=if(gt(DURATION\,0)\,DURATION\,if(N\,max(1\,PTS-PREV_OUTPTS)\,1))",
        "-fps_mode", "passthrough", "-movflags", "+faststart", "-fs", str(_MAX_BYTES-100000),
        "-frames:v", "4000", "-f", "mp4", str(destination)], "clip_encode_failed")
    if not 0 < destination.stat().st_size <= _MAX_BYTES:
        raise screen.ScreenError("clip_size_limit")
    base = re.search(rb"showinfo[^\n]*config in time_base:\s*(\d+/\d+)", proc.stderr)
    raw = re.findall(rb"showinfo[^\n]*\bn:\s*\d+\s+pts:\s*(-?\d+)", proc.stderr)
    if not base or len(raw) < 2:
        raise screen.ScreenError("clip_missing_pts")
    scale = Fraction(base[1].decode())/tb
    ticks = [int(x)*scale for x in raw]
    if any(t.denominator != 1 for t in ticks):
        raise screen.ScreenError("clip_inexact_pts")
    pts = list(map(int, ticks))
    probe = screen._run(["ffprobe", "-v", "error", *screen._INPUT, "-select_streams", "v:0",
                         "-show_entries", "frame=pts:stream=time_base:format=duration",
                         "-of", "json", "-i", str(destination)], "clip_probe_failed")
    try:
        data = json.loads(probe.stdout)
        media_tb = Fraction(data["streams"][0]["time_base"])
        times = [int(f["pts"]) * media_tb for f in data["frames"]]
        duration = float(data["format"]["duration"])
    except (ValueError, KeyError, TypeError, IndexError, ZeroDivisionError):
        raise screen.ScreenError("clip_unreadable") from None
    if (len(times) != len(pts) or not 0 < duration <= 12 or
            any(a >= b for a, b in zip(pts, pts[1:])) or
            any((p-pts[0])*tb != t for p, t in zip(pts, times))):
        raise screen.ScreenError("clip_timeline_mismatch")
    return pts, [tb.numerator, tb.denominator], list(map(float, times))


def _sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def propose(db, record, path, screen_result, media_dir, question="outcome"):
    """Return private IDs after catalog and reviews init.

    Optional screen_result['anomalies'] entries specify time_s (from video
    start), question, and optionally model_version and a binary probability.
    The earliest overrides the fallback question. Triage confidence is never
    treated as evidence for or against an event.
    """
    record = dict(record)
    if not _allowed(db, record):
        return []
    if question not in _QUESTIONS:
        raise ValueError("invalid screening question")
    candidate = _candidate(screen_result, question)
    if candidate is None:
        return []
    start, length, event, priority = candidate
    question = event["question"]
    meta = screen_result["metadata"]
    model, prediction = _prediction(event, meta)
    reviews._text(model, "model_version")
    source = screen._local(path)
    root = Path(media_dir)
    if root.is_symlink():
        raise screen.ScreenError("invalid_clip_directory")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    root = root.resolve(strict=True)
    episode = catalog.uid(_VERSION, record["id"], record["sha"], start, length,
                          event["time_s"], priority, model, prediction)
    version = _VERSION + "-" + record["version"]
    match = "recording:" + record["id"]
    existing = db.execute("""SELECT id, clip_path, spec FROM review_tasks WHERE
        match_id=? AND source_id=? AND episode_id=? AND clip_version=? AND question=?
        AND public=0 AND split=?""", (match, record["source_id"], episode, version, question,
                                      record["split"])).fetchone()
    if existing:
        old = json.loads(existing["spec"])
        if old["training"] != bool(record["training"]) or old["group_id"] != record["group_id"]:
            raise screen.ScreenError("clip_rights_or_group_changed")
        target = root/existing["clip_path"]
        if not re.fullmatch(r"[a-f0-9]{64}\.mp4", existing["clip_path"]) or target.is_symlink():
            raise screen.ScreenError("invalid_clip_path")
        if target.is_file() and _sha(target) == target.stem:
            return [existing["id"]] if _allowed(db, record) else []

    with tempfile.TemporaryDirectory(dir=root) as work:
        clip = Path(work)/"private.mp4"
        pts, time_base, media = _encode(source, clip, meta, start, length)
        digest = _sha(clip)
        target = root/(digest+".mp4")
        clip.chmod(0o600)
        tb = Fraction(*time_base)
        origin = (meta["start_pts"] * tb if meta.get("start_pts") is not None
                  else Fraction(meta.get("start_time") or meta.get("container_start_time") or 0))
        ref_pts = (origin + Fraction(str(event["time_s"]))) / tb
        reference = min(range(len(pts)), key=lambda i: abs(pts[i] - ref_pts))
        spec = dict(match_id=match, group_id=record["group_id"], source_id=record["source_id"],
                    episode_id=episode, clip_version=version, clip_path=target.name, question=question,
                    split=record["split"], public=False, masked=False,
                    training=record["training"] == 1, priority=priority,
                    rotation=(-meta["rotation"]) % 360, pts=pts, time_base=time_base,
                    media_times=media, reference_frame=reference,
                    model_version=model, prediction=prediction)
        # Allow revocation during encoding. Serialize the final catalogue
        # check and registration, exposing a complete file before DB commit.
        with reviews._write(db):
            if not _allowed(db, record):
                return []
            task_id = reviews.add_task(db, spec)
            try:
                os.link(clip, target)
            except FileExistsError:
                if target.is_symlink() or not target.is_file() or _sha(target) != digest:
                    raise screen.ScreenError("clip_path_conflict")
            return [task_id]
