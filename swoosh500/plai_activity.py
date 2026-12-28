"""Anonymous player activity for the stationary, masked PLAI end camera.

Extract only luminance and use validated two-way point motion, no identity,
point times, audio or team labels. The camera projection is approximate and
specific to this framing. A withheld proposal remains a review case and never
becomes an automatic point. This is not a physical net-camera measurement.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from .plai_close import motion, observations, QUIET
from .plai_from_video import DELAY, digest, ledger
from .plai_reaction import write
from .plai_terminal_review import checked

HZ = 6
STEP = 5
HEIGHT, WIDTH = 270, 480
BYTES = WIDTH*HEIGHT*3//2
MASK = ("select='not(mod(n,5))',drawbox=0:0:674:306:black:fill,"
        "drawbox=1246:0:674:166:black:fill,scale=480:270:flags=area")
Y, X = np.indices((HEIGHT, WIDTH))
VALID = ((abs(X-238) < 28+1.25*Y) & (Y >= 15) & (Y < 246)
         & ((X >= 171) | (Y >= 79)) & ((X < 309) | (Y >= 44)))
WEIGHT = (VALID/(.228*Y+4.6)**2).astype(np.float32)
REGION = 2*(Y >= 61)+(X >= 238)
SCHEMA = "plai-masked-activity-v1"


def plane(xy):
    """Approximate torso displacement in metres on this fixed camera."""
    x, y = xy.T
    return np.stack(((x-238)/(.228*y+4.6), 25.3-1160/(y+19)), axis=1)


def feature(old, new):
    """Approximate moving area and flow for far left/right and near left/right."""
    import cv2
    diff = cv2.absdiff(old, new)
    mask = (diff > 12).astype(np.uint8)
    region = cv2.boxFilter(mask, -1, (3, 3), normalize=False) >= 4
    area = np.bincount(REGION.ravel(), weights=(region*WEIGHT).ravel(), minlength=4)
    cv_mask = (region & VALID).astype(np.uint8)
    corners = cv2.goodFeaturesToTrack(old, 150, .004, 3., mask=cv_mask, blockSize=3)
    if corners is None:
        return np.column_stack((area, np.zeros((4, 6))))
    kwargs = dict(winSize=(11, 11), maxLevel=2, criteria=(3, 10, .05))
    moved, status, err = cv2.calcOpticalFlowPyrLK(old, new, corners, None, **kwargs)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(new, old, moved, None, **kwargs)
    ok = ((status[:, 0] == 1) & (valid[:, 0] == 1) & (err[:, 0] < 30)
          & (np.linalg.norm((corners-back)[:, 0], axis=1) < 1.5))
    a, b = corners[ok, 0], moved[ok, 0]
    ok = np.minimum(a[:, 1], b[:, 1]) > 10
    a, b = a[ok], b[ok]
    v = (plane(b)-plane(a))*HZ
    speed = np.linalg.norm(v, axis=1)
    ok = (speed > .25) & (speed < 8)
    a, v, speed = a[ok], v[ok], speed[ok]
    r = 2*(a[:, 1] >= 61)+(a[:, 0] >= 238)
    out = []
    for j in range(4):
        s = speed[r == j]
        w = v[r == j]
        med = np.median(s) if len(s) >= 3 else 0
        vx, vy = np.median(w, axis=0) if len(s) >= 3 else (0., 0.)
        out.append([area[j], len(s), sum(s > 1.75), sum(s > 2.8), med, vx, vy])
    return np.asarray(out)


def decode(stream, count):
    """One sample for each fifth source frame, starting at zero."""
    import cv2
    cv2.setNumThreads(1)
    result = np.zeros((count, 4, 7), np.float32)
    old = None
    for i in range(count):
        buf = stream.read(BYTES)
        if len(buf) != BYTES:
            raise ValueError("Short activity stream")
        img = np.frombuffer(buf, np.uint8, count=HEIGHT*WIDTH).reshape(HEIGHT, WIDTH)
        # Ignore interpolation boundaries. Both overlays were masked before scaling.
        if np.any(img[:74, :166] != 16) or np.any(img[:39, 315:] != 16):
            raise ValueError("Missing overlay masks")
        if old is not None:
            result[i] = feature(old, img)
        old = img
    if stream.read(1):
        raise ValueError("Inconsistent source and activity clocks")
    return result


def extract(video):
    source = ["-protocol_whitelist", "file,pipe", "-f", "mov", "-i", str(video)]
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", *source, "-select_streams", "v:0", "-show_entries",
        "stream=width,height,r_frame_rate,nb_frames:packet=pts_time", "-of", "json"])
    info = json.loads(probe)
    stream, = info["streams"]
    if (stream["width"], stream["height"], stream["r_frame_rate"]) != (1920, 1080, "30/1"):
        raise ValueError("Expected 1080p at 30 Hz")
    pts = sorted(float(p["pts_time"]) for p in info["packets"])
    if (not pts or len(pts) != int(stream["nb_frames"]) or
            any(not math.isfinite(t) or abs((t-pts[0])*30-i) > 1 or
                (i and not 0 < t-pts[i-1] < .055) for i, t in enumerate(pts))):
        raise ValueError("Inconsistent or missing source timestamps")
    args = ["ffmpeg", "-nostdin", "-loglevel", "error", "-xerror", "-threads", "2",
            "-noautorotate", *source, "-an", "-sn", "-dn", "-map", "0:v:0",
            "-filter_threads", "1", "-vf", MASK, "-pix_fmt", "yuv420p",
            "-fps_mode", "passthrough", "-threads", "1", "-f", "rawvideo", "-"]
    with subprocess.Popen(args, stdout=subprocess.PIPE) as p:
        try:
            data = decode(p.stdout, (len(pts)+STEP-1)//STEP)
        finally:
            p.stdout.close()
        if p.wait():
            raise RuntimeError("Failed masked video extraction")
    return data, len(pts)


def activity(series):
    """Do not count the ball alone as a player. Require a moving patch and
    at least three consistent corners per zone with nontrivial median speed.
    """
    speed = np.linalg.norm(series[:, :, 5:], axis=2)
    good = (series[:, :, 0] > .14) & (speed > .55) & (series[:, :, 1] >= 3)
    live = good & (series[:, :, 4] > 1.2)
    fast = good & (series[:, :, 4] > 1.75)
    return dict(far=int(live[:, :2].any(1).sum()), near=int(live[:, 2:].any(1).sum()),
                run=int(live.any(1).sum()), sprint=int(fast.any(1).sum()),
                spread=int((live.sum(1) > 1).sum()), frames=len(series))


def exchange(points, t):
    """Use the ball anchor clock, even when the final contact was revised."""
    lo, hi = np.searchsorted(points[:, 0], [t-15., t+.00001])
    recent = points[lo:hi]
    if not len(recent):
        return 0., 0
    part = np.split(recent, 1+np.flatnonzero(np.diff(recent[:, 0]) > QUIET))[-1]
    y = part[:, 2]
    half = y[(y > 176) | (y < 108)] > 150
    return max(0., float(t-part[0, 0])), int(np.count_nonzero(half[1:] != half[:-1]))


def reason(before, after, duration, changes):
    """Conservative rejection only. A blocked short exchange could be an ace."""
    one_way = changes <= 1
    asymmetric = min(before["far"], before["near"]) < 2
    if one_way and duration < 2 and (asymmetric or before["sprint"] == 0 or after["run"] >= 4):
        return "brief_exchange"
    if one_way and duration < 4 and asymmetric and (before["run"] < 3 or after["run"] >= 4):
        return "unanswered"
    if not before["run"] and one_way:
        return "no_response"
    if before["run"] < 2 and before["sprint"] == 0 and after["run"] >= 4:
        return "late_motion"
    # If both halves are still sprinting after the apparent disappearance,
    # it may be a tracking interruption. Withhold instead of changing the side.
    if (after["sprint"] >= 3 and after["run"] >= 5
            and max(after["near"], after["far"]) >= 4 and min(after["near"], after["far"]) >= 2
            and (after["spread"] >= 2 or after["sprint"] >= 4)):
        return "continued_chase"
    return None


def filter_events(events, pixels, signals, frames):
    if (signals.shape != ((frames+STEP-1)//STEP, 4, 7)
            or not np.isfinite(signals).all() or (signals[:, :, :5] < 0).any()):
        raise ValueError("Invalid activity grid")
    points = motion(observations(pixels))
    times = np.arange(len(signals))/HZ
    last = -math.inf
    for event in events:
        ready = event["availableAt"]
        if (event.get("scoreEligible") is not False or not 0 <= event["t"] <= ready
                or not last < ready <= (frames-1)/30+.000001 or ready < DELAY):
            raise ValueError("Unreleased or invalid proposal")
        last = ready
        t = ready-DELAY
        span, changes = exchange(points, t)
        a, b, c, d = np.searchsorted(times, [max(t-5., t-span-.5), t+.15, t+.5, ready+1.e-7])
        before, after = activity(signals[a:b]), activity(signals[c:d])
        detail = dict(before=before, after=after, span=round(span, 5), changes=changes,
                      withheld=reason(before, after, span, changes))
        yield dict(event, activity=detail)


def load_source(path):
    meta = json.loads((path/"summary.json").read_text())
    if (meta.get("role") != "end_view_only" or meta.get("audioUsed") is not False
            or meta.get("scoreEligible") is not False or meta.get("physicalCapture") is not False):
        raise ValueError("Expected provisional silent end camera")
    pixels = checked(path/"track.jsonl", meta["outputs"]["track.jsonl"])
    return meta, pixels


def run(source, optical, out, *, service=None, replay=False, masked=False):
    meta, pixels = load_source(source)
    count = meta["frames"]
    events_path = source
    if service is not None:
        meta = json.loads((service/"summary.json").read_text())
        if (meta.get("sourceSummary") != digest(source/"summary.json")
                or meta.get("scoreEligible") is not False or meta.get("role") != "end_view_only"):
            raise ValueError("Unrelated service predictions")
        events_path = service
    events = checked(events_path/"events.jsonl", meta["outputs"]["events.jsonl"])
    if replay:
        cache = json.loads((optical/"summary.json").read_text())
        signals_path = optical/"activity.npy"
        if (cache.get("schema") != SCHEMA or cache.get("audioUsed") is not False
                or cache.get("sourceSummary") != digest(source/"summary.json")
                or digest(signals_path) != cache["outputs"]["activity.npy"]):
            raise ValueError("Invalid or unrelated activity cache")
        signals = np.load(signals_path, allow_pickle=False)
    elif masked:
        with optical.open("rb") as f:
            signals = decode(f, (count+STEP-1)//STEP)
    else:
        signals, frames = extract(optical)
        if count != frames:
            raise ValueError("Wrong camera stream length")
    decisions = list(filter_events(events, pixels, signals, count))
    accepted = [d for d in decisions if not d["activity"]["withheld"]]
    rejected = [d for d in decisions if d["activity"]["withheld"]]
    out.mkdir(parents=True, exist_ok=False)
    hashes = {}
    np.save(out/"activity.npy", signals, allow_pickle=False)
    hashes["activity.npy"] = digest(out/"activity.npy")
    for key, rows in [("events", accepted), ("rejected", rejected), ("ledger", ledger(accepted))]:
        name = key+".jsonl"
        write(out/name, rows)
        hashes[name] = digest(out/name)
    report = dict(schema=SCHEMA, scoreEligible=False, scoreCertified=False,
                  audioUsed=False, physicalCapture=False, role="end_view_only",
                  sourceSummary=digest(source/"summary.json"), inputEvents=meta["outputs"]["events.jsonl"],
                  outputs=hashes, calls=len(accepted), withheld=len(rejected), frames=count, hz=HZ)
    (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path, help="Output directory of plai_from_video")
    ap.add_argument("optical", type=Path, help="Original MP4, masked YUV or activity output")
    ap.add_argument("out", type=Path)
    ap.add_argument("--service", type=Path, help="Apply on top of plai_service")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--replay", action="store_true", help="Reuse a sealed activity cache")
    group.add_argument("--masked", action="store_true", help="Masked 480x270 I420, every fifth source frame")
    print(json.dumps(run(**vars(ap.parse_args())), indent=2))
