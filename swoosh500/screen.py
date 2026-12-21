"""Private CPU triage on a worker's isolated, locally staged original.

All interval coordinates are seconds relative to the video start. Keep the
original and its PTS for detailed work. The coarse samples below are for
routing only. Confidence is a heuristic priority, not a calibrated probability.
No result of this module is a confirmed match or a scoring decision.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import subprocess
from fractions import Fraction
from pathlib import Path
from statistics import median

WIDTH, HEIGHT = 96, 54
PIXELS = WIDTH * HEIGHT
# Only self-contained containers. In particular no playlist, concat, nested
# URL or image-sequence demuxers. MOV external data references stay disabled.
_INPUT = ("-protocol_whitelist", "file", "-format_whitelist",
          "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,mpegts,mpeg,avi,mxf,asf,flv,ogg")
_VIDEO_TASKS = ("tracking", "serve", "contact", "net", "glass")


class ScreenError(ValueError):
    """Fixed codes are safe to store. Do not copy paths or FFmpeg logs."""


def _local(path):
    raw = os.fspath(path)
    if not isinstance(raw, str) or "://" in raw or raw.startswith("//") or "\0" in raw:
        raise ScreenError("local_file_required")
    p = Path(raw)
    if p.is_symlink() or not p.is_file():
        raise ScreenError("local_file_required")
    return str(p.resolve())


def _run(args, error):
    try:
        proc = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True,
                              timeout=60, check=False)
    except FileNotFoundError:
        raise ScreenError(f"{args[0]}_unavailable") from None
    except subprocess.TimeoutExpired:
        raise ScreenError(f"{args[0]}_timeout") from None
    except OSError:
        raise ScreenError("media_tool_unavailable") from None
    if proc.returncode:
        raise ScreenError(error)
    return proc


def _ratio(value):
    try:
        number = float(Fraction(str(value)))
        return number if number > 0 else None
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def probe(path: str | Path) -> dict:
    """Read bounded headers and a packet prefix. VFR is a sample, never a clock."""
    fields = ("format=format_name,duration,start_time:"
              "stream=index,codec_type,codec_name,width,height,avg_frame_rate,"
              "r_frame_rate,time_base,start_pts,start_time,duration:"
              "stream_tags=rotate:stream_side_data=rotation:stream_disposition=attached_pic:"
              "packet=stream_index,pts,duration")
    proc = _run(["ffprobe", "-v", "error", *_INPUT, "-read_intervals", "%+#256",
                 "-show_entries", fields, "-of", "json", "-i", _local(path)],
                "unsupported_or_corrupt_media")
    try:
        data = json.loads(proc.stdout)
        streams = data["streams"]
        video = next(s for s in streams if s["codec_type"] == "video"
                     and not s.get("disposition", {}).get("attached_pic"))
        fmt = data["format"]
        seconds = _ratio(video.get("duration")) or _ratio(fmt.get("duration"))
        if not seconds:
            raise ScreenError("duration_unknown")
        if not _ratio(video.get("time_base")):
            raise ScreenError("invalid_time_base")
        if not (0 < video["width"] * video["height"] <= 8192 * 4320):
            raise ScreenError("unsupported_dimensions")
        rotation = next((s["rotation"] for s in video.get("side_data_list", [])
                         if "rotation" in s), video.get("tags", {}).get("rotate", 0))
        packets = [p for p in data.get("packets", []) if p["stream_index"] == video["index"]]
        durations = [p["duration"] for p in packets if p.get("duration", 0) > 0]
        pts = sorted(p["pts"] for p in packets if "pts" in p)
        # Discard reordered packets at the end of the limited prefix. One
        # tick of variation is common for rounded container timescales.
        steps = [b-a for a, b in zip(pts, pts[1:-4])]
        cadences = [v for v in (durations, steps) if len(v) >= 5]
        vfr = any(max(v)-min(v) > 1 for v in cadences) if cadences else None
        return dict(duration_s=seconds, container=fmt["format_name"], codec=video["codec_name"],
                    stream_index=video["index"], width=video["width"], height=video["height"],
                    rotation=int(rotation) % 360, audio=any(s["codec_type"] == "audio" for s in streams),
                    fps=_ratio(video.get("avg_frame_rate")) or _ratio(video.get("r_frame_rate")),
                    vfr=vfr, vfr_sample_packets=len(packets), time_base=video["time_base"],
                    start_pts=video.get("start_pts"), start_time=video.get("start_time"),
                    container_start_time=fmt.get("start_time"))
    except ScreenError:
        raise
    except (KeyError, StopIteration, ValueError, TypeError, IndexError):
        raise ScreenError("missing_or_invalid_video_stream") from None


def plan_windows(duration_s, seed=0):
    """Cover short videos entirely. Stratify longer recordings into eight bins."""
    d = float(duration_s)
    if not math.isfinite(d) or d <= 0:
        raise ScreenError("duration_unknown")
    if d <= 120:
        count = math.ceil(d/15)
        edges = [i*d/count for i in range(count)] + [d]
        return list(zip(edges, edges[1:]))
    rng = random.Random(seed)
    windows = []
    for i in range(8):
        start = round(i*d/8 + rng.random()*(d/8 - 12), 6)
        windows.append((start, min(d, round(start+12, 6))))
    return windows


def _decision(w):
    # Positive labels such as warmup or replay may also come from a reviewed
    # manifest or an independent detector. Do not infer them from duration.
    if w.get("unsampled"):
        return "unknown", "not_sampled", 0, ("expand",)
    for k in ("corrupt", "time_jump", "black", "camera_test", "freeze", "blur"):
        if w.get(k):
            return k, w.get("error", k + "_observed"), .9, ("negative", "review_gap")
    for k in ("replay", "montage"):
        if w.get(k):
            return k, k + "_evidence", .8, ("link_original", "tracking")
    for k in ("other_sport", "empty_court"):
        if w.get(k):
            return k, k + "_evidence", .85, ("negative",)
    for k in ("warmup", "drill", "free_play"):
        if w.get(k):
            return k, k + "_evidence", .8, ("negative_start", "tracking", "contact")
    if w.get("court") and w.get("net"):
        rallies = w.get("rallies", 0)
        if w.get("pairs") and min(w.get("serves", 0), rallies, w.get("resets", 0)) >= 2:
            return "gameplay", "repeated_serve_exchange_reset", .85, _VIDEO_TASKS + ("boundaries",)
        if rallies >= 1:
            return "rally", "exchange_on_court", .8, _VIDEO_TASKS
        if w.get("pairs") and w.get("activity") and w.get("bilateral_motion"):
            if w.get("bursts", 0) >= 2:
                return "gameplay", "repeated_paired_motion_candidate", .58, ("tracking", "review")
            return "rally", "paired_motion_candidate", .55, ("tracking", "review")
    return "unknown", "insufficient_evidence", 0, ("expand", "review")


def classify(windows):
    """Label non-overlapping windows with optional flags and event counts.

    Required start/end in seconds. court/net/pairs/activity/bilateral_motion
    and named technical or activity flags are booleans. serves, rallies,
    resets and bursts are counts. A gap is always explicit, never bridged.
    """
    intervals = []
    for w in sorted(windows, key=lambda row: row["start"]):
        start, end = float(w["start"]), float(w["end"])
        prior = intervals[-1]["end"] if intervals else None
        if not (0 <= start < end < math.inf) or (prior is not None and prior > start):
            raise ScreenError("invalid_or_overlapping_windows")
        if prior is not None and prior < start:
            intervals.append(dict(start=prior, end=start, kind="unknown", reason="not_sampled",
                                  confidence=0, tasks=["expand"]))
        kind, reason, confidence, tasks = _decision(w)
        result = dict(kind=kind, reason=reason, confidence=confidence, tasks=list(tasks))
        if intervals and intervals[-1]["end"] == start and all(
                intervals[-1][k] == v for k, v in result.items()):
            intervals[-1]["end"] = end
        else:
            intervals.append(dict(start=start, end=end, **result))
    return intervals


def audit_sample(intervals, seed=0, fraction=.05):
    """Sample each decision group independently. Return original indices."""
    if not 0 < fraction <= 1:
        raise ValueError("invalid_audit_fraction")
    rng = random.Random(seed)
    buckets = {}
    for i, row in enumerate(intervals):
        buckets.setdefault(row["kind"], []).append(i)
    return sorted(i for k in sorted(buckets)
                  for i in rng.sample(buckets[k], math.ceil(fraction*len(buckets[k]))))


def _samples(path, meta, start, end):
    # select drops frames without generating synthetic timestamps. Keep the
    # input time base emitted by showinfo, including nonzero presentation starts.
    origin = float(meta["start_time"] or meta["container_start_time"] or 0)
    offset = origin - float(meta["container_start_time"] or 0)
    step = .5
    filters = (f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{step})',"
               f"scale={WIDTH}:{HEIGHT}:flags=area,format=gray,showinfo=checksum=0")
    proc = _run(["ffmpeg", "-hide_banner", "-nostats", "-nostdin", "-xerror",
                 "-threads", "1", "-filter_threads", "1", "-copyts",
                 "-ss", str(max(0, start+offset)), "-t", str(end-start), *_INPUT, "-i", path,
                 "-map", f"0:{meta['stream_index']}", "-an", "-sn", "-dn", "-vf", filters,
                 "-frames:v", str(math.ceil((end-start)/step)+1), "-fps_mode", "passthrough",
                 "-threads", "1", "-f", "rawvideo", "pipe:1"], "decode_failed")
    log = proc.stderr
    base = re.search(rb"showinfo[^\n]*config in time_base:\s*(\d+/\d+)", log)
    stamps = [int(x) for x in re.findall(rb"showinfo[^\n]*\bn:\s*\d+\s+pts:\s*(-?\d+)", log)]
    if not stamps or not base or len(proc.stdout) != PIXELS*len(stamps):
        raise ScreenError("missing_frames_or_pts")
    tb = Fraction(base[1].decode())
    return [(round(float(pts*tb)-origin, 6), int(pts*tb/Fraction(meta["time_base"])),
             proc.stdout[i*PIXELS:(i+1)*PIXELS]) for i, pts in enumerate(stamps)]


def _geometry(frame):
    # Look for a long horizontal tape and two persistent side lines which
    # widen towards the viewer. This conservative cue assumes an end view.
    def stripe(x, y, stride):
        i = y*WIDTH+x
        return frame[i] > 125 and frame[i]-max(frame[i-stride], frame[i+stride]) > 25
    scores = [(sum(stripe(x, y, 2*WIDTH) for x in range(16, 80)), y) for y in range(14, 36)]
    score, mid = max(scores)
    if score < 41:
        return False, False, HEIGHT//2

    def side(sign):
        for half in range(16, 39, 2):
            for delta in (0, 4, 8, 12, 16):
                # Sidelines are allowed to be parallel under weak perspective.
                hits = 0
                for i in range(14):
                    x = WIDTH//2 + sign * (half + round(i*delta/13))
                    if 3 <= x < WIDTH-3:
                        hits += any(stripe(x+j, mid+3+i, 2) for j in (-1, 0, 1))
                if hits >= 10:
                    return True
        return False
    return side(-1) and side(1), True, mid


def _test_bars(frame):
    # Explicit test pattern, not merely a quiet feed or an empty court.
    row = frame[5*WIDTH:6*WIDTH]
    changes = sum(abs(a-b) > 15 for a, b in zip(row, row[1:]))
    return (4 <= changes <= 12 and max(row)-min(row) > 100 and
            all(sum(abs(a-b) < 6 for a, b in zip(row, frame[y*WIDTH:(y+1)*WIDTH])) > 89
                for y in (10, 15, 20, 25, 30)))


def _motion(frames):
    if len(frames) < 3:
        return {}
    reference = bytes(int(median(values)) for values in zip(*frames))
    court, net, mid = _geometry(reference)
    phases, quadrants, changes = [], [0]*4, []
    for a, b in zip(frames, frames[1:]):
        changed = [i for i, (x, y) in enumerate(zip(a, b)) if abs(x-y) >= 24]
        changes.append(len(changed)/PIXELS)
        counts = [0]*4
        for i in changed:
            y, x = divmod(i, WIDTH)
            if 6 < y < HEIGHT-2 and 4 < x < WIDTH-4 and abs(y-mid) > 1:
                counts[2*(y>mid)+(x>=WIDTH//2)] += 1
        # Reject global cuts and pans as evidence of paired motion.
        if len(changed) > PIXELS*.22:
            phases.append(False)
            continue
        for i, count in enumerate(counts):
            quadrants[i] += count >= 5
        phases.append(min(sum(counts[:2]), sum(counts[2:])) >= 7)
    moving = sum(phases)
    bursts = sum(x and y and (i == 0 or not phases[i-1])
                 for i, (x, y) in enumerate(zip(phases, phases[1:])))
    spread = max(reference)-min(reference)
    sharpness = sum(abs(2*reference[i]-reference[i-1]-reference[i+1])
                    for i in range(1, PIXELS-1) if 0 < i%WIDTH < WIDTH-1)/PIXELS
    return dict(court=court, net=net, pairs=min(quadrants) >= max(2, len(phases)*.18),
                activity=moving >= 2 and max(changes) < .35, bilateral_motion=moving >= 2,
                bursts=bursts, motion_fraction=round(median(changes), 5),
                quadrant_counts=quadrants, sharpness=round(sharpness, 3),
                blur=spread > 80 and sharpness < .7)


def _still(a, b):
    """Allow sparse codec rounding noise while retaining small local motion."""
    if a == b:
        return True
    total = 0
    for x, y in zip(a, b):
        diff = abs(x-y)
        total += diff
        if diff > 3 or total > PIXELS//10:
            return False
    return True


def _segments(samples, start, end, before=(), after=()):
    times, pts, frames = zip(*samples)
    if any(b <= a for a, b in zip(times, times[1:])):
        return [dict(start=start, end=end, time_jump=True, pts=list(pts))]
    # Borrow adjacent samples solely to recognize a freeze split by a seek.
    # PTS, motion and coverage always belong to this window alone.
    context = [*before, *samples, *after]
    labels = ["black" if sum(x <= 16 for x in frame) >= .985*PIXELS else
              "camera_test" if _test_bars(frame) else None for _, _, frame in context]
    # Preserve short blackouts and freezes even inside a mixed window.
    i = 0
    while i < len(context):
        j = i+1
        while (j < len(context) and not labels[i] and not labels[j]
               and 0 < context[j][0]-context[j-1][0] <= 1.5
               and _still(context[j][2], context[i][2])):
            j += 1
        if j-i >= 4 and context[j-1][0]-context[i][0] >= 1.5:
            labels[i:j] = ["freeze"]*(j-i)
        i = j
    labels = labels[len(before):len(before)+len(samples)]
    result = []
    i = 0
    while i < len(frames):
        j = i+1
        while j < len(frames) and labels[j] == labels[i] and times[j]-times[j-1] <= 1.5:
            j += 1
        a = max(start, min(times[i], end))
        b = end if j == len(times) else min(end, times[j])
        if i == 0 and a-start <= .6:
            a = start
        previous = result[-1]["end"] if result else start
        if a > previous:
            result.append(dict(start=previous, end=a, time_jump=True))
        if b-times[j-1] > 1.5:
            b = times[j-1]+.5
        if b > a:
            metrics = {labels[i]: True} if labels[i] else _motion(frames[i:j])
            result.append(dict(start=a, end=b, pts=list(pts[i:j]), **metrics))
        i = j
    last = result[-1]["end"] if result else start
    if last < end:
        result.append(dict(start=last, end=end, time_jump=True))
    return result


def screen_file(path: str | Path, seed=0):
    """Only decode bounded windows. Inconclusive samples get at most two extra seeks."""
    local = _local(path)
    metadata = probe(local)
    duration = metadata["duration_s"]
    plan = plan_windows(duration, seed)
    windows = []

    def inspect(ranges):
        # At most 120 seconds of 96×54 grayscale samples, taken at 2 Hz.
        decoded = []
        for start, end in ranges:
            try:
                samples = _samples(local, metadata, start, end)
                if not samples:
                    raise ScreenError("missing_frames_or_pts")
                decoded.append((start, end, samples))
            except ScreenError as err:
                if str(err) not in {"decode_failed", "missing_frames_or_pts"}:
                    raise
                windows.append(dict(start=start, end=end, corrupt=True, error=str(err)))
        for i, (start, end, samples) in enumerate(decoded):
            before = decoded[i-1][2][-3:] if i and decoded[i-1][1] == start else ()
            after = decoded[i+1][2][:3] if i+1 < len(decoded) and decoded[i+1][0] == end else ()
            windows.extend(_segments(samples, start, end, before, after))

    inspect(plan)
    if not any(not w.get("corrupt") for w in windows):
        raise ScreenError("no_decodable_windows")
    # Allocate extra windows in the largest gaps next to ambiguous samples.
    if duration > 120:
        extra = []
        for i, (a, b) in enumerate(plan):
            if any(a <= w["start"] < b and _decision(w)[0] == "unknown" for w in windows):
                lo = plan[i-1][1] if i else 0
                hi = plan[i+1][0] if i+1 < len(plan) else duration
                extra.extend([(lo, a), (b, hi)])
        for lo, hi in sorted(set(extra), key=lambda ab: (ab[0]-ab[1], ab[0]))[:2]:
            if hi-lo >= 10:
                mid = (lo+hi)/2
                inspect([(max(lo, mid-6), min(hi, mid+6))])
    windows.sort(key=lambda w: w["start"])
    sampled = sum(w["end"]-w["start"] for w in windows if not w.get("corrupt")
                  and not (w.get("time_jump") and not w.get("pts")))
    metadata.update(windows=windows, sampled_seconds=sampled,
                    screening_seed=seed, screening_version=2)
    rows = windows.copy()
    if windows[0]["start"] > 0:
        rows.insert(0, dict(start=0, end=windows[0]["start"], unsampled=True))
    if windows[-1]["end"] < duration:
        rows.append(dict(start=windows[-1]["end"], end=duration, unsampled=True))
    return {"metadata": metadata, "intervals": classify(rows)}
