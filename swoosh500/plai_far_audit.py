"""Post-run audit of camera recall on a synthetic four-camera replay only.

Compare on the renderer's frame index, never on an estimated PTS shift.
Missing source pixels and intervals between recovered flights cannot count as
successes. This is *not* a measurement against a real tracked 3-D reference.
"""
import argparse
from collections import Counter
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path

from .plai_rig_judge import HEADER
from .plai_ray_range import RangeTracker

THRESHOLD = .01


def continuous(sequence):
    """Count gaps in contiguous, same-zone source runs including missing tails."""
    fragments = full = tails = gaps = long_gaps = longest = 0
    for present, group in groupby(sequence, lambda v:v is not None):
        if not present:
            continue
        run = list(group)
        for seen, block in groupby(run):
            if not seen:
                n = len(list(block))
                longest = max(longest,n)
                gaps += 1
                long_gaps += n >= 6
        if len(run) >= 6:
            fragments += 1
            full += all(run)
            tails += bool(run[-1])
    return dict(missingRuns=gaps, missingAtLeastSix=long_gaps, longestMissFrames=longest,
                runsAtLeastSix=fragments, fullySeen=full, finalTickSeen=tails)


def match(position, rays):
    if position is None:
        return 0
    x,y,z = position
    if not all(math.isfinite(q) for q in position):
        raise ValueError('Invalid position')
    good = set()
    for r in rays:
        dx = [a-b for a,b in zip((y-10,x-5,z),r['origin'], strict=True)]
        norm = math.hypot(*dx)
        if (norm > 0 and (y-10)*r['side'] > 0
                and math.dist([u/norm for u in dx], r['direction']) < THRESHOLD):
            good.add(r['camera'])
    return len(good)


def audit(scene, stream):
    if (scene.get('source') != 'PLAI' or scene.get('synthetic') is not True
            or scene.get('offline') is not True or scene.get('scoreEligible') is not False
            or scene.get('physicalCapture') is not False):
        raise ValueError('Expected a simulation')
    head = next(stream)
    if (set(head) != HEADER or head['schema'] != 'swoosh-rays-v1'
            or head['clockId'] != 'twin-pixels' or head['fps'] != 30 or head['mountSide'] != 1):
        raise ValueError('Expected 30 Hz net camera stream')
    checks = RangeTracker()
    n = 0
    counts, seen = {}, {}
    for zone in ('near','far','pastServiceLine','absent'):
        counts[zone] = Counter(frames=0,detected=0,stereo=0,rays=0,unmatchedRays=0)
        seen[zone] = []
    frames = scene['positions']
    for i,row in enumerate(stream):
        if i >= len(frames) or not abs(row['t']-head['start']-i/30)<1e-6:
            raise ValueError('Frame alignment mismatch')
        t, p = frames[i]
        if not abs(t-frames[0][0]-i/30)<.04:
            raise ValueError('Broken source clock')
        rays = row['candidates']
        checks._check(rays,row['t'],row['readyAt'])
        good = match(p,rays)
        use = ['absent'] if p is None else ['far' if p[1]>10 else 'near']
        if p is not None and p[1] > 16.95:
            use.append('pastServiceLine')
        for zone in seen:
            seen[zone].append(bool(good) if zone in use else None)
        for zone in use:
            counts[zone].update(frames=1,detected=good>0,stereo=good>=2,
                                rays=len(rays),unmatchedRays=len(rays)-good)
        n += 1
    # The six-frame detector lag may leave the end unpublished.
    if not n or not 0<=len(frames)-n<=6:
        raise ValueError('Incomplete replay, pass a matching frame interval')
    for zone in ('near','far','pastServiceLine'):
        counts[zone].update(continuous(seen[zone]))
    return dict(schema='quartet-recovery-audit-v1', synthetic=True, physicalCapture=False,
                scoreEligible=False, chordTolerance=THRESHOLD, frames=n, bins=counts,
                unissued=len(frames)-n)


def report(scene, optical):
    data, packets = scene.read_bytes(), optical.read_bytes()
    return dict(sceneSha256=hashlib.sha256(data).hexdigest(),
                opticalSha256=hashlib.sha256(packets).hexdigest(),
                **audit(json.loads(data), map(json.loads,packets.splitlines())))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ('scene','optical'):
        cli.add_argument(arg,type=Path)
    print(json.dumps(report(**vars(cli.parse_args())),indent=2))
