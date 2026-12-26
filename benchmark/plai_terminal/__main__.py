"""Supplement a sealed PLAI forecast with private terminal ball-motion diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from benchmark.plai_blind.replay import FILTER, LOCAL, probe, save, sha
from benchmark.plai_blind.verify import _validate
from benchmark.plai_input.intake import private_path
from .track import H, HZ, W, evidence, peaks

SPAN = 27  # 1.5 s between first and last frame at 18 Hz.


def selection(ends):
    # Balanced expression keeps filter nesting shallow on long recordings.
    parts = [f'between(n,{e-SPAN},{e})' for e in ends]
    while len(parts) > 1:
        parts = ['('+ '+'.join(parts[i:i+2])+')' for i in range(0, len(parts), 2)]
    return parts[0]


def scan(path, ends):
    if not ends:
        return []
    mask, sep, _ = FILTER.partition(',setpts=')
    if not sep or not mask.startswith('drawbox='):
        raise ValueError('expected PLAI input mask')
    vf = (f"{mask},setpts=PTS-STARTPTS,fps={HZ},select='{selection(ends)}',"
          f"scale={W}:{H}:flags=area,format=yuv420p")
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', *LOCAL, '-noautorotate',
           '-i', str(path), '-map', '0:v:0', '-an', '-sn', '-dn', '-vf', vf,
           '-vsync', '0', '-f', 'rawvideo', 'pipe:1']
    pixels = H*W
    size = pixels*3//2
    results = []
    with tempfile.TemporaryFile() as err, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err) as proc:
        try:
            for _ in ends:
                rows, prev, current = [], None, None
                for _ in range(SPAN+1):
                    buf = proc.stdout.read(size)
                    if len(buf) != size:
                        raise ValueError('short selected video stream')
                    raw = np.frombuffer(buf, dtype=np.uint8)
                    y = raw[:pixels].reshape(H,W)
                    u, v = raw[pixels:].reshape(2,H//2,W//2)
                    if prev is not None:
                        rows.append(peaks(prev, current, y))
                    prev, current = current[0] if current else None, (y,u,v)
                results.append(evidence(rows))
            if proc.stdout.read(1) or proc.wait():
                raise ValueError('unexpected frame count or decoder failure')
        finally:
            if proc.poll() is None:
                proc.kill()
    return results


def run(video, prediction, prediction_sha256, out=None):
    video, prediction = private_path(video), private_path(prediction)
    if out is not None:
        out = private_path(out)
        if out.exists():
            raise ValueError('new private output required')
    raw = prediction.read_bytes()
    if hashlib.sha256(raw).hexdigest() != prediction_sha256:
        raise ValueError('forecast hash mismatch')
    doc = json.loads(raw)
    _validate(doc, 'prediction')
    allowed = ('wpt-motion-on-plai-v1','wpt-motion-on-plai-lag-v1','wpt-motion-on-plai-adaptive-v1')
    if (doc.get('method') not in allowed or doc.get('mask') != [0,0,.35,.28]
            or doc.get('overlayMasked') is not True or 'terminalEvidence' in doc
            or any(doc.get(k) is not False for k in
                   ('scoreCertified','scoreEligible','referenceProvided','manual','complete'))):
        raise ValueError('expected unmodified blind replay')
    if video.suffix.lower() not in ('.mp4', '.mov') or sha(video) != doc['videoSha256']:
        raise ValueError('source hash mismatch')
    duration, packets = probe(video)
    if doc['duration'] != duration or doc['videoPackets'] != packets:
        raise ValueError('source clock mismatch')
    ends = []
    for point in doc['points']:
        end = round(point['t']*HZ)
        if (abs(end-point['t']*HZ) > .002 or end-SPAN <= (ends[-1] if ends else -1)
                or point['start']*HZ > end-SPAN or point['t'] >= duration-.25
                or 'ballMotion' in point):
            raise ValueError('invalid or overlapping replay intervals')
        ends.append(end)
    data = scan(video, ends)
    if sha(video) != doc['videoSha256'] or prediction.read_bytes() != raw:
        raise ValueError('inputs changed during analysis')
    for point, row in zip(doc['points'], data, strict=True):
        point['ballMotion'] = row
    doc['terminalEvidence'] = dict(schema='plai-terminal-motion-v1', hz=HZ,
                                   predictionSha256=prediction_sha256,
                                   diagnosticOnly=True, scoreEligible=False)
    summary = dict(windows=len(data), candidateWindows=sum(d['framesWithPeaks']>0 for d in data),
                   trackWindows=sum(d['longestRun']>0 for d in data),
                   terminalTracks=sum(d['terminalTrack'] for d in data),
                   ambiguous=sum(d['reason']=='ambiguous' for d in data),
                   sideCues=sum(d['sideCue'] is not None for d in data),
                   scoreCertified=False)
    if out is not None:
        summary['enrichedSha256'] = save(doc, out)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('video', type=Path)
    p.add_argument('prediction', type=Path)
    p.add_argument('--prediction-sha256', required=True)
    p.add_argument('--out', type=Path)
    try:
        result = run(**vars(p.parse_args()))
    except (KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        p.error(str(exc) if type(exc) is ValueError else 'invalid local inputs or decoder failure')
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
