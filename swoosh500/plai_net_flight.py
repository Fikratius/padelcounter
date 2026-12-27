"""Combine stereo flight endings and player reactions without the source camera.

Evaluate the virtual net rig only. Inputs are the paired replay from plai_reacquire
and its two plai_reaction outputs. All times use the first decoded image as zero.
No track prediction is treated as a measurement, bounce or official point.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .plai_reaction import ORIGIN, write
from .plai_reacquire import unpack
from .plai_twin_gap import HZ, anchors

QUIET = 2.4
LAG = .36
REARM = 6.


def measured(path):
    """Use stereo only when one half has two real rays and the other has none."""
    rows = []
    with path.open() as f:
        header = json.loads(next(f))
        if (header['schema'] != 'swoosh-rays-v1' or header['clockId'] != 'twin-pixels'
                or header['fps'] != HZ or header['mountSide'] != 1):
            raise ValueError('Unsupported sensor topology')
        end = -math.inf
        for i, line in enumerate(f):
            item = json.loads(line)
            if (not abs(item['t'] - header['start'] - i/HZ) < 1e-6 or
                    not abs(item['readyAt'] - item['t'] - LAG) < 1e-6):
                raise ValueError('Incorrect replay clock')
            end = item['readyAt'] - ORIGIN
            pairs = unpack(item)
            if len(pairs) == 1:
                stereo = anchors({(half, i): pair for half, pair in pairs.items()})
                for point in stereo.values():
                    rows.append([item['t'] - ORIGIN, *point])
    return np.asarray(rows, dtype=float).reshape(-1, 4), end


def moving(rows):
    """Keep two consecutive short displacements at plausible ball speeds."""
    dt, dx, dy, dz = np.diff(rows, axis=0).T
    speed = np.sqrt(dx*dx + dy*dy + dz*dz) / dt
    ok = (dt < .081) & (speed >= 1) & (speed < 51)
    return rows[2:][ok[1:] & ok[:-1]]


def segments(obs, horizon):
    ends = moving(obs)[:, 0]
    for s in np.split(ends, 1 + np.flatnonzero(np.diff(ends) > QUIET)):
        # Allow for the entire quiet period and sensor latency, even at EOF.
        if len(s) >= 6 and s[-1]-s[0] >= .26 and s[-1]+QUIET+.4 <= horizon:
            yield float(s[-1])


def cue(t, obs):
    """A flight ending far from the net favours the opposite pair, weakly."""
    start, stop = np.searchsorted(obs[:, 0], [t-2, t+1.2])
    valid = moving(obs[start:stop])
    if not len(valid):
        return 0., 0
    weight = np.exp((valid[:, 0]-t)/.55)
    return float(weight @ np.clip(valid[:, 1]/2, -1, 1)/weight.sum()), len(valid)


def combine(reactions, dense, obs, horizon, *, reactions_only=False):
    if (not np.isfinite(obs).all() or np.any(np.diff(obs[:, 0]) <= 0)
            or not math.isfinite(horizon) or not dense):
        raise ValueError('Invalid stereo clock or missing predictions')
    if any(r.get('scoreEligible') is not False or not 0 <= r['nearProbability'] <= 1
           or not 0 <= r['availableAt'] <= horizon+1e-6 for r in [*reactions, *dense]):
        raise ValueError('Invalid provisional input')
    ts = np.array([r['estimateAt'] for r in dense])
    near = np.array([r['nearProbability'] for r in dense])
    ready = np.array([r['availableAt'] for r in dense])
    if (not np.allclose(np.diff(ts), .2, atol=1e-6, rtol=0) or
            not np.allclose(ready-ts, 2.94, atol=1e-6, rtol=0)):
        raise ValueError('Expected consecutive 5 Hz reaction grid with 360 ms sensor lag')
    items = []
    for r in reactions:
        t = r['t']
        if not 0 <= t <= r['availableAt']-1.6:
            raise ValueError('Insufficient time for flight analysis')
        items.append((r['availableAt'], t, r['nearProbability'], False))
    if not reactions_only:
        for end in segments(obs, ready[-1]):
            k = np.searchsorted(ts, end)
            if k < 3 or k+5 >= len(ts):
                continue
            p = float(near[k-3:k+6].mean())
            items.append((round(max(end+QUIET+.4, float(ready[k+5])), 4), round(end, 4), p, True))

    # Decide in delivery order. A later event cannot rewrite an earlier call.
    last = -math.inf
    for ready_at, t, p, flight in sorted(items, key=lambda x: x[0]):
        if t-last < REARM:
            continue
        q, n = cue(t, obs)
        p = min(.999999, max(.000001, p))
        margin = math.log(p/(1-p)) + 1.65*q
        side = None if margin == 0 else ('near' if margin > 0 else 'far')
        yield dict(t=t, availableAt=ready_at, side=side, samples=n, cue=round(q, 6),
                   scoreEligible=False, flight=flight)
        last = t


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('optical', 'predictions', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--reactions-only', action='store_true', help='Disable stereo timing')
    args = parser.parse_args()
    def load(name):
        return list(map(json.loads, (args.predictions/name).read_text().splitlines()))
    write(args.output, combine(load('events.jsonl'), load('conditional.jsonl'),
                               *measured(args.optical), reactions_only=args.reactions_only))
