"""Masked video-only PLAI activity segmentation with experimental WPT side votes."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from benchmark.plai_blind.replay import FILTER, LOCAL, WEIGHTS, probe, project, projection, save, sha
from benchmark.plai_blind.verify import score_progress
from benchmark.plai_input.intake import private_path
from benchmark.wpt_rallies.motion_features import contextual, vote
from .activity import CELLS, H, W, HZ, grid, movement, segment


def frames(path):
    if 'scale=160:90:' not in FILTER or 'fps=6,' not in FILTER or not FILTER.startswith('drawbox='):
        raise ValueError('unexpected replay mask or clock')
    filters = FILTER.replace('scale=160:90:', 'scale=320:180:')
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', *LOCAL, '-noautorotate',
           '-i', str(path), '-map', '0:v:0', '-an', '-sn', '-dn',
           '-vf', filters, '-f', 'rawvideo', 'pipe:1']
    size = H*W*3
    with tempfile.TemporaryFile() as err, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err) as proc:
        try:
            while buf := proc.stdout.read(size):
                if len(buf) != size:
                    raise ValueError('partial video frame')
                yield np.frombuffer(buf, dtype=np.uint8).reshape(3,H,W)
            if proc.wait():
                raise ValueError('masked decoder failure')
        finally:
            if proc.poll() is None:
                proc.kill()


def classify(cache, windows, model):
    result = []
    for start, last, scene in windows:
        # End the classifier's context at the last activity bin, never at a quiet gap.
        clip = cache[max(start,last-34):last+1]
        bg = cache[max(scene,last-60*HZ):last+1:HZ]
        value = vote(contextual(clip, np.median(bg, axis=0).astype(np.int16)), model)
        reason = ('prolonged_activity' if last-start+1>90*HZ else
                  'insufficient_background' if len(bg)<8 else
                  'weak_vote' if abs(value-.5)<.08 else None)
        result.append(dict(start=round(start/HZ,4), t=round(last/HZ,4), nearVote=value,
                           reason=reason, side=None if reason else ('near' if value>=.5 else 'far')))
    return result


def extract(stream, duration, model, pair=None):
    idx, groups, areas = grid()
    sy, sx = projection()
    previous = deque(maxlen=4)
    capacity = int(duration*HZ)+3
    digest = hashlib.sha256()
    data = np.zeros((capacity, 2, 2, CELLS), dtype=np.float32)
    cuts = []
    n = 0
    # Temporary anonymous file limits RAM. No original frames, audio or overlay stored.
    with tempfile.TemporaryFile() as temp:
        cache = np.memmap(temp, shape=(capacity,90,160,3), dtype=np.uint8, mode='w+')
        for i, frame in enumerate(stream):
            if i >= capacity:
                raise ValueError('excess frames')
            n += 1
            digest.update(frame)
            current = frame[0].ravel()[idx].astype(np.int16)
            if previous:
                delta = np.abs(current-previous[-1])
                if (delta>22).mean()>.36:
                    cuts.append(i)
                    previous.clear()
                elif len(previous)==4:
                    data[i,0] = movement(delta, groups, areas)
                    data[i,1] = movement(np.abs(current-previous[0]), groups, areas)
            previous.append(current)
            # Two by two area average for the existing WPT projection.
            f = frame.astype(np.uint16)
            half = (f[:,0::2,0::2]+f[:,0::2,1::2]+f[:,1::2,0::2]+f[:,1::2,1::2]+2)//4
            cache[i] = half[:,sy,sx].transpose(1,2,0)
        if abs(n-duration*HZ)>1.5:
            raise ValueError('incomplete decode')
        windows, tail = segment(data[:n], cuts)
        votes = classify(cache, windows, model)
        if pair is not None:
            from . import learned
            fitted, test = pair
            if len(test) != n-1:
                raise ValueError('motion clock mismatch')
            extra_cuts = sorted(set(cuts) | set((np.flatnonzero(np.isnan(test[:,0]))+1).tolist()))
            more, open_end = learned.segment(fitted, test, extra_cuts)
            second = dict(samples=n, maskedPixelSha256=digest.hexdigest(),
                          windows=classify(cache, more, model), openTail=open_end,
                          cuts=[round(i/HZ,4) for i in extra_cuts],
                          boundaryModelSha256=learned.fingerprint(fitted))
        del cache
    first = dict(samples=n, maskedPixelSha256=digest.hexdigest(), windows=votes,
                cuts=[round(i/HZ,4) for i in cuts], openTail=tail)
    return first if pair is None else (first, second)


def replay(path, rules, expected=None):
    return _run(path, rules, expected, None)


def replay_pair(path, rules, expected, parts, test):
    from .learned import fit
    fitted = fit(parts)
    if any(np.shares_memory(a,test) or np.array_equal(a,test,equal_nan=True) for a in parts.values()):
        raise ValueError('training and test motion overlap')
    return _run(path, rules, expected, (fitted, np.asarray(test)))


def _run(path, rules, expected, pair):
    path = private_path(path)
    if not path.is_file() or path.suffix.lower() not in ('.mp4','.mov'):
        raise ValueError('private local MP4 or MOV required')
    digest = sha(path)
    if expected is not None and digest != expected:
        raise ValueError('unexpected video SHA-256')
    score_progress([], rules)
    duration, packets = probe(path)
    weights = WEIGHTS.read_bytes()
    model = json.loads(weights)
    if model['schema'] != 'wpt-player-motion-v1' or model['trainingVideo'] == digest:
        raise ValueError('wrong model or training video')
    data = extract(frames(path), duration, model, pair)
    if sha(path) != digest:
        raise ValueError('input changed')
    def document(data, method):
        points = project(data.pop('windows'), rules, data['cuts'])
        progress = score_progress(points, rules)
        return dict(schema='plai-blind-prediction-v1', method=method,
                    videoSha256=digest, duration=duration, videoPackets=packets, rules=rules,
                    points=points, projectedFromZero=progress, modelSha256=hashlib.sha256(weights).hexdigest(),
                    mask=[0,0,.35,.28], overlayMasked=True, audioUsed=False, referenceProvided=False,
                    manual=False, realVideo=None, synthetic=None, heldOut=False, teamMappingVerified=False,
                    sourceIdentityVerified=expected is not None, complete=False, zeroStart=False,
                    continuous=not data['cuts'], estimated=True, scoreEligible=False, scoreCertified=False,
                    blockedBy=progress['blockedBy'], **data)
    if pair is None:
        return document(data, 'plai-spatial-burst-v1')
    return document(data[0], 'plai-spatial-burst-v1'), document(data[1], 'plai-motion-hmm-v1')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('video', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--expect-sha256')
    p.add_argument('--format', choices=('golden','advantage'), required=True)
    p.add_argument('--sets-to-win', type=int, choices=(1,2,3), required=True)
    a = p.parse_args()
    out = private_path(a.out)
    if out.exists():
        p.error('new private output required')
    doc = replay(a.video, dict(format=a.format,setsToWin=a.sets_to_win), a.expect_sha256)
    digest = save(doc, out)
    print(json.dumps(dict(predictionSha256=digest, seconds=doc['duration'], samples=doc['samples'],
                          windows=len(doc['points']), sideVotes=sum(p['side'] is not None for p in doc['points']),
                          cuts=len(doc['cuts']), openTail=doc['openTail'], audioUsed=False, scoreCertified=False,
                          projectedPointPrefix=doc['projectedFromZero']['pointCount'])))


if __name__ == '__main__':
    main()
