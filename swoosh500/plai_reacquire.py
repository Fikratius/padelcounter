"""Re-admit suppressed pixel observations, never ballistic guesses, to optical-score.

Both inputs must come from the same Twin detector replay. The original is a
superset of the filtered stream. Buffer eight ticks on BOTH arms of an A/B
test, including the control. Publish only when every dependency is available.
No future video beyond the last released packet, even when the file ends.
"""
from collections import deque
from itertools import zip_longest
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np

from .plai_twin_gap import anchors, fit, HZ, LAG, centre_of_pair

LIMIT = .01


def unpack(packet):
    by_side = {}
    if set(packet) - {'t','readyAt','players','candidates'} or len(packet['candidates']) > 4:
        raise ValueError('Invalid measurement packet')
    for ray in packet['candidates']:
        s = ray['side']
        camera = ray['camera']
        if s not in (-1, 1) or camera not in (f'{s}:0', f'{s}:1'):
            raise ValueError('Unknown camera')
        c = int(camera[-1])
        pair = by_side.setdefault(s, {})
        origin = np.asarray(ray['origin'])
        v = np.asarray(ray['direction'])
        if (c in pair or ray['provenance'] != 'input_ray'
                or not packet['t'] <= ray['readyAt'] <= packet['readyAt']
                or v.shape != (3,) or not math.isclose(float(v@v),1.,abs_tol=1e-6)
                or origin.shape != (3,)
                or not np.allclose(origin, centre_of_pair(s)+[0,.12*c-.06,0],atol=1e-6,rtol=0)):
            raise ValueError('Invalid bearing')
        pair[c] = origin, v
    return by_side


def released(filtered, raw, *, control=False):
    header = next(filtered)
    if (next(raw) != header or header['schema'] != 'swoosh-rays-v1' or
            header['fps'] != HZ or header['mountSide'] != 1 or header['clockId'] != 'twin-pixels'):
        raise ValueError('Unsupported or mismatched sensor topology')
    yield header
    buffer, pts, rays = deque(), {}, {}
    for i,(a,b) in enumerate(zip_longest(filtered,raw)):
        if (not a or not b or not abs(a['t']-header['start']-i/HZ)<1e-6
                or not abs(a['readyAt']-a['t']-.2) < 1e-6 or a['t'] != b['t']
                or a['readyAt'] != b['readyAt'] or a.get('players') != b.get('players')
                or any(c not in b['candidates'] for c in a['candidates'])):
            raise ValueError('Expected paired synchronous packets from a single run')
        pairs = unpack(a)
        all_pairs = unpack(b) if b['candidates'] != a['candidates'] else pairs
        measured = {(half,i):pair for half,pair in pairs.items()}
        rays.update(measured)
        pts.update(anchors(measured))
        buffer.append((a,b,all_pairs))
        if i < LAG:
            continue
        j = i-LAG
        base, original, current = buffer.popleft()
        chosen = list(base['candidates'])
        if not control and len(chosen) < len(original['candidates']):
            for s,pair in current.items():
                if -s in current:
                    continue
                proposal = fit((s,j), pts, rays)
                if proposal is None:
                    continue
                pos = proposal[0]
                for r in original['candidates']:
                    if r in chosen or r['side'] != s:
                        continue
                    o,d = pair[int(r['camera'][-1])]
                    vec = pos-o
                    if np.linalg.norm(vec/np.linalg.norm(vec)-d) <= LIMIT:
                        chosen.append(r)
        # Rays have their true original timestamps. Frame release is delayed.
        yield dict(base, candidates=chosen, readyAt=a['readyAt'])
        for side in (-1,1):
            pts.pop((side,j-LAG),None)
            rays.pop((side,j-LAG),None)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('filtered', type=Path)
    p.add_argument('original', type=Path)
    p.add_argument('--control',action='store_true')
    args = p.parse_args()
    with args.filtered.open() as filt, args.original.open() as raw:
        for packet in released(map(json.loads,filt),map(json.loads,raw),control=args.control):
            print(json.dumps(packet, separators=(',',':'),allow_nan=False),file=sys.stdout)
