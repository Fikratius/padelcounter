"""Experimental, CPU-only, full-file PLAI replay. No reference or scoreboard input."""
import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from benchmark.wpt_rallies.motion_features import contextual, vote
from swoosh500.scoreboard_rules import advance
from .activity import CourtActivity
from .verify import score_progress

WEIGHTS = Path(__file__).resolve().parents[1] / 'wpt_rallies/weights/context.json'
HZ, H, W = 6, 90, 160
# Only for the fixed PLAI end camera. Erase before temporal sampling or resizing.
FILTER = ('drawbox=x=0:y=0:w=ceil(iw*0.35):h=ceil(ih*0.28):color=black:t=fill,'
          'drawbox=x=floor(iw*0.65):y=0:w=iw:h=ceil(ih*0.15):color=black:t=fill,'
          'setpts=PTS-STARTPTS,fps=6,scale=160:90:flags=area,format=yuv444p')
LOCAL = ['-protocol_whitelist', 'file,pipe', '-f', 'mov']


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def probe(path):
    """Keep packet timestamps only. Never use audio, chapters, tags or subtitles."""
    args = ['ffprobe', '-v', 'error', *LOCAL, '-select_streams', 'v:0']
    info = subprocess.check_output(args + ['-of', 'json', '-show_entries',
        'stream=duration,width,height:stream_side_data=rotation', str(path)])
    stream, = json.loads(info)['streams']
    w, h = stream['width'], stream['height']
    seconds = float(stream['duration'])
    if (not 1 < seconds <= 6*3600 or abs(w/h-16/9) > .02 or
            any(o.get('rotation', 0) for o in stream.get('side_data_list', []))):
        raise ValueError('expected unrotated PLAI 16:9 video, up to 6 hours')
    pts = subprocess.check_output(args + ['-of', 'csv=p=0', '-show_entries', 'packet=pts_time', str(path)])
    # B frames need presentation order. Edit lists can put pre-roll before zero.
    times = np.sort(np.array([float(t.split(b',')[0]) for t in pts.splitlines() if t.strip()]))
    if len(times) < 2 or not np.isfinite(times).all():
        raise ValueError('unusable video clock')
    steps = np.diff(times)
    if (steps.min() <= 0 or steps.max() > .25 or abs(times[0]) > .25
            or abs(times[-1] - seconds) > .25):
        raise ValueError('invalid video clock, gaps or missing tail')
    return seconds, len(times)


def frames(path):
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', *LOCAL, '-noautorotate', '-i', str(path),
           '-map', '0:v:0', '-an', '-sn', '-dn', '-vf', FILTER, '-f', 'rawvideo', 'pipe:1']
    size = H*W*3
    with tempfile.TemporaryFile() as err, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err) as process:
        try:
            while block := process.stdout.read(size):
                if len(block) != size:
                    raise ValueError('partial video frame')
                yield np.frombuffer(block, dtype=np.uint8).reshape(3,H,W).transpose(1,2,0)
            if process.wait():
                raise ValueError('video decode failed')
        finally:
            if process.poll() is None:
                process.kill()


def projection():
    """Approximate remap of provisional PLAI net, centre and baseline to WPT feature space."""
    geometry = Path(__file__).resolve().parents[1] / 'source_vision/plai_geometry_experimental.json'
    g = json.loads(geometry.read_bytes())
    y, x = np.indices((H,W))
    sy = np.interp(y, [0,19,43,70,89], [0,0,g['netY'],g['baselineY'],539])
    sx = g['midX'] + (x-80) * (180+sy*.55) / (23+y*.43)
    return (sy/6).astype(int), (sx/6).clip(0,159).astype(int)


def bilateral(power, threshold, recent, lagged):
    """Require motion on both halves. An optional 0.5s lag covers player response time."""
    if not lagged:
        return bool((power >= threshold).all())
    seen = power >= threshold
    recent.append(seen)
    # End on an actual moving frame. Never extend through a completely quiet frame.
    return bool(seen.any() and np.any(recent,axis=0).all())


def proposals(stream, model, *, lagged=False, adaptive=False):
    """One continuous state machine across minute boundaries with bounded pixel memory."""
    sy, sx = projection()
    y, x = np.indices((H,W))
    court = (abs(x-80) < (y*.43+23)) & (y>=19) & (y<78)
    near, far = court & (y>=43), court & (y<43)
    soft = CourtActivity(near,far,sy,sx) if adaptive else None
    tail, bg, activity = deque(maxlen=52), deque(maxlen=61), deque(maxlen=120*HZ)
    windows, cuts = [], []
    start = last = prior = None
    hot = n = 0
    pixel_digest = hashlib.sha256()
    threshold = np.array([18, 9])
    recent = deque(maxlen=4)
    for i, source in enumerate(stream):
        n += 1
        frame = source[sy, sx]
        pixel_digest.update(frame.tobytes())
        tail.append(frame)
        if i % HZ == 0:
            bg.append(frame)
        current = frame[:,:,0].astype(np.int16)
        if prior is None:
            prior = current
            continue
        delta = np.abs(current-prior)
        moved = delta > 22
        prior = current
        if moved[court].mean() > .36:
            cuts.append(round(i/HZ, 4))
            start = last = None
            hot = 0
            bg.clear()
            tail.clear()
            activity.clear()
            recent.clear()
            if soft is not None:
                soft.reset()
            threshold = np.array([18, 9])
            continue
        power = np.array([moved[near].sum(), moved[far].sum()])
        activity.append(power)
        if len(activity) >= 15*HZ and i % (5*HZ) == 0:
            low, high = np.percentile(activity, [30, 90], axis=0)
            threshold = np.maximum([18, 9], low + .38*(high-low))
        active = soft.update(delta) if soft is not None else bilateral(power, threshold, recent, lagged)
        if active:
            if start is None:
                start = i
            last = i
            hot += 1
        if start is None or i-last < 2*HZ:
            continue
        span = last - start + 1
        if span >= 2*HZ and hot >= max(5, span*.16) and bg:
            # Never include the following quiet gap in the classifier's terminal window.
            clip = np.array(tail)[-(i-last)-min(35,span):-(i-last)]
            background = np.median(np.array(bg), axis=0).astype(np.int16)
            feat = contextual(clip, background)
            p = vote(feat, model)
            reason = ('prolonged_activity' if span > 90*HZ else
                      'insufficient_background' if len(bg)<8 else
                      'weak_vote' if abs(p-.5) < .08 else None)
            windows.append(dict(start=round(start/HZ,4), t=round(last/HZ,4), nearVote=p,
                                side=None if reason else ('near' if p>=.5 else 'far'), reason=reason))
        start = last = None
        hot = 0
    return dict(samples=n, maskedPixelSha256=pixel_digest.hexdigest(), cuts=cuts,
                openTail=start is not None, windows=windows)


def project(windows, rules, cuts, *, change_ends=True):
    """Hypothesis only. Team 0 starts near. Stop stable team assignment after uncertainty."""
    state = ((0,0), (0,0), ('0','0'))
    near = 0
    points = []
    for window in windows:
        team = None
        if cuts and window['t'] >= cuts[0] or max(state[0]) == rules['setsToWin']:
            near = None
        if near is not None and window['side'] is not None:
            team = near if window['side']=='near' else 1-near
            before = state
            state = advance(state, team, golden=rules['format']=='golden')
            # Change ends after odd games in each set and every six tie-break points.
            if not change_ends:
                pass
            elif before[1] == (6,6):
                if state[0] != before[0] or sum(map(int,state[2])) % 6 == 0:
                    near = 1-near
            elif before[1] != state[1] and sum(before[1]) % 2 == 0:
                near = 1-near
        else:
            near = None
        points.append(dict(**window, team=team, estimated=True))
    return points


def replay(path, rules, expected=None, *, lagged=False, adaptive=False):
    if lagged and adaptive:
        raise ValueError("choose a single segmentation method")
    path = path.resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in ('.mp4','.mov'):
        raise ValueError('local MP4 or MOV required')
    digest = sha(path)
    if expected is not None and digest != expected:
        raise ValueError('unexpected video SHA-256')
    score_progress([], rules)
    duration, packets = probe(path)
    weights = WEIGHTS.read_bytes()
    model = json.loads(weights)
    if model['schema'] != 'wpt-player-motion-v1' or model['trainingVideo'] == digest:
        raise ValueError('wrong model or training video')
    data = proposals(frames(path), model, lagged=lagged, adaptive=adaptive)
    if abs(data['samples'] - duration*HZ) > 1.5 or sha(path) != digest:
        raise ValueError('incomplete decode or input changed')
    points = project(data.pop('windows'), rules, data['cuts'])
    progress = score_progress(points, rules)
    return dict(schema='plai-blind-prediction-v1', videoSha256=digest, duration=duration,
                videoPackets=packets, rules=rules, points=points, projectedFromZero=progress,
                modelSha256=hashlib.sha256(weights).hexdigest(),
                method=('wpt-motion-on-plai-adaptive-v1' if adaptive else
                        'wpt-motion-on-plai-lag-v1' if lagged else 'wpt-motion-on-plai-v1'),
                mask=[0,0,.35,.28], overlayMasked=True, referenceProvided=False, manual=False,
                realVideo=None, synthetic=None, heldOut=False, teamMappingVerified=False,
                sourceIdentityVerified=expected is not None, complete=False, zeroStart=False,
                continuous=not data['cuts'], estimated=True, scoreEligible=False, scoreCertified=False,
                blockedBy=progress['blockedBy'], **data)


def save(doc, path):
    raw = (json.dumps(doc, sort_keys=True, allow_nan=False, separators=(',',':'))+'\n').encode()
    with os.fdopen(os.open(path, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600), 'wb') as f:
        f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--expect-sha256')
    gate = parser.add_mutually_exclusive_group()
    gate.add_argument('--adaptive',action='store_true', help='normalize energy by visible area and contrast')
    gate.add_argument('--lagged', action='store_true', help='test a 0.5 s bilateral response lag')
    parser.add_argument('--format', choices=('golden','advantage'), required=True)
    parser.add_argument('--sets-to-win', type=int, choices=(1,2,3), required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('use a new output path')
    doc = replay(args.video, dict(format=args.format, setsToWin=args.sets_to_win), args.expect_sha256,
                 lagged=args.lagged, adaptive=args.adaptive)
    digest = save(doc, args.out)
    print(json.dumps(dict(predictionSha256=digest, seconds=doc['duration'], samples=doc['samples'],
                          windows=len(doc['points']), sideVotes=sum(p['side'] is not None for p in doc['points']),
                          cuts=len(doc['cuts']), openTail=doc['openTail'], scoreCertified=False,
                          projectedPointPrefix=doc['projectedFromZero']['pointCount'])))


if __name__ == '__main__':
    main()
