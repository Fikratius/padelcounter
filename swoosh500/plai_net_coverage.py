"""Post-forecast diagnostic of missing rays at visually reviewed endings.

Counts any valid stereo pair, including pairs later excluded due to competing
observations in the other half. This is an upper bound on stereo availability.
A raw ray or a plausible stereo point is not ground truth.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median
from bisect import bisect_right

from .plai_reaction import ORIGIN
from .plai_twin_gap import anchors, HZ, read


def measure(times, rays, points):
    if not times or any(not math.isfinite(t) for t in times) or len(set(times)) != len(times):
        raise ValueError('Expected distinct, finite review times')
    def recent(values):
        stamps = sorted({i for side, i in values})
        gaps = []
        for t in times:
            last = bisect_right(stamps, t*HZ + 1e-7)
            gaps.append(t - stamps[last-1]/HZ if last else math.inf)
        return gaps

    stereo = recent(points)
    any_ray = recent(rays)
    covered = [t for t in stereo if math.isfinite(t)]
    results = dict(points=len(times), withPriorStereo=len(covered),
                   medianGapSeconds=round(median(covered), 5) if covered else None)
    for ms in (800, 200):
        limit = ms/1000 + 1e-8
        observed = sum(t <= limit for t in any_ray)
        good = sum(t <= limit for t in stereo)
        results[str(ms)] = dict(stereo=good, raysOnly=observed-good, empty=len(times)-observed)
    return results


def report(path, labels):
    h, ready, rays, _ = read(path)
    if h['clockId'] != 'twin-pixels':
        raise ValueError('Unexpected clock')
    times = [r['t'] + ORIGIN - h['start'] for r in labels if r.get('kind') == 'point'
             and r.get('confidence') in ('high', 'medium') and r.get('side') in ('near', 'far')]
    if any(not 0 <= t <= (len(ready)-1)/HZ for t in times):
        raise ValueError('Review outside stream')
    return measure(times, rays, anchors(rays))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('optical', type=Path)
    parser.add_argument('labels', type=Path, nargs='+')
    args = parser.parse_args()
    records = [row for file in args.labels for row in json.loads(file.read_text())]
    print(json.dumps(report(args.optical, records), indent=2, allow_nan=False))
