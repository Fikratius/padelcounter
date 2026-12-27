"""Auxiliary replay using the masked red court and a reaction model trained elsewhere.

Use the source camera to investigate missing arcs before the virtual renderer.
The output is not a prediction made by the four-camera net device. No match
length, scoreboard, annotation, audio or absolute clock feature enters a vote.
"""
import argparse
from collections import deque
import json
import math
from pathlib import Path

import numpy as np

from . import plai_reaction as reaction

QUIET = 81
HZ = 30
BUFFER = 12


def bursts(rows, last_time):
    """Require a succession of moving points, not the last noisy or rolling dot."""
    old = None
    speeds = deque(maxlen=5)
    start = last = None
    n = 0
    for row in rows:
        if (row.get('provenance') != 'source_candidate' or row.get('scoreEligible') is not False
                or row['readyFrame'] != row['frame'] + BUFFER
                or not 0 <= row['x'] < 960 or not 0 <= row['y'] < 540):
            raise ValueError('Not a tracked observation')
        i = row['frame']
        if old is not None and i <= old['frame']:
            raise ValueError('Unordered source')
        if last is not None and i-last > QUIET:
            if n >= 9 and last-start >= 14 and (last+QUIET+BUFFER)/HZ <= last_time:
                yield last/HZ
            start = last = None
            n = 0
        if old and i-old['frame'] <= 3:
            dt = i-old['frame']
            speed = math.hypot(row['x']-old['x'],row['y']-old['y'])/dt
            # A floor-level rolling ball can be brighter than a fast shot.
            threshold = min(11, .022*(row['y']+80))
            speeds.append(threshold <= speed < 55)
            if speeds[-1] and sum(speeds) >= 3:
                if start is None:
                    start = i
                last = i
                n += 1
        else:
            speeds.clear()
        old = row
    # EOF does not terminate a rally. The dense clock still needs to supply
    # the full quiet interval and all the other measurements for release.
    if (last is not None and n >= 9 and last-start >= 14
            and (last+QUIET+BUFFER)/HZ <= last_time):
        yield last/HZ


def proposals(rows, pred):
    ts, ready, timing, near = pred
    last = -math.inf
    for end in bursts(rows,ready[-1]):
        # Last flight may end before a second bounce. Only use estimates
        # ready by the computed emission time at the end of the window.
        k = np.searchsorted(ts,end)
        if k < 3 or k+5 >= len(ts) or end-last < 6:
            continue
        choices = np.arange(k-3,k+6)
        j = int(choices[np.argmax(timing[choices])])
        if timing[j] < .25:
            continue
        t = float(ts[j])
        if t-last < 6:
            continue
        p = round(float(near[choices].mean()),6)
        side = 'near' if p > .5 else ('far' if p < .5 else None)
        available = max(end+(QUIET+BUFFER)/HZ, float(ready[choices[-1]]))
        yield dict(t=round(t,4), availableAt=round(available,4),
                   side=side, nearProbability=p, p=round(float(timing[j]),6),
                   sourceLastFlight=round(end,4), scoreEligible=False)
        last = t


def run(data, optical, output, tracks):
    model = reaction.learn([r[1] for r in reaction.training(data)])
    pred = reaction.dense(model,reaction.features(optical))
    output.mkdir(parents=True,exist_ok=False)
    for track in tracks:
        with track.open() as f:
            reaction.write(output/track.name,proposals(map(json.loads,f),pred))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data','optical','output'):
        p.add_argument(name,type=Path)
    p.add_argument('tracks',type=Path,nargs='+')
    a = p.parse_args()
    run(a.data,a.optical,a.output,a.tracks)
