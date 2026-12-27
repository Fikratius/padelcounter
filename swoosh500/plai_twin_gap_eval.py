"""Deterministic blocked dropout test, not ground-truth ball or point validation.

Only contiguous stereo sequences are eligible. First hide blocks of both
bearings or keep camera 0 alone with no subsequent observations. Count every
attempted tick, but compare positional disagreements on the returned subset
only. For internal gaps baselineM is linear interpolation. For a simulated
tail baselineM holds the last point and monoConstantRangeM holds its distance
from the remaining camera while using that camera’s instantaneous bearing.
The angular chord is approximately the angle in radians near zero.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

if __package__:
    from .plai_twin_gap import read, anchors, fit, LAG, propose
else:
    from plai_twin_gap import read, anchors, fit, LAG, propose


def angular(p, pair):
    return max(np.linalg.norm((p-o) / np.linalg.norm(p-o)-d) for o,d in pair.values())


def trial(pts, rays, width, tail):
    """Mask all cameras or keep left camera only and hide future stereo at a tail."""
    scores = []
    attempted = 0
    for s in (-1,1):
        last = -100
        for j in sorted(i for (a,i) in pts if a == s):
            if j <= last + width:
                continue
            # In both scenarios require at least four reference positions before.
            # A tail needs no stereo support after the dropped interval.
            if not all((s,j+k) in pts for k in range(-4,width+int(not tail))):
                continue
            last = j
            sub = {key:pts[key] for a in (-1,1)
                   for k in range(-LAG, width + LAG)
                   if (k<0 or (not tail and k>=width)) and (key:=(a,j+k)) in pts}
            blind = {(s,i):{0:rays[s,i][0]} for i in range(j,j+width)} if tail else {}
            for i in range(j,j+width):
                attempted += 1
                out = fit((s,i),sub,blind)
                if not out:
                    continue
                pred,_,_ = out
                prev = pts[s,j-1]
                if tail:
                    base = prev
                else:
                    frac = (i-j+1)/(width+1)
                    base = prev*(1-frac) + pts[s,j+width]*frac
                ref = pts[s,i]
                missing = {1:rays[s,i][1]} if tail else rays[s,i]
                record = [np.linalg.norm(pred-ref), np.linalg.norm(base-ref),
                          angular(pred,missing), angular(base,missing)]
                if tail:
                    origin,direction = blind[s,i][0]
                    fixed = origin+np.linalg.norm(prev-origin)*direction
                    record.append(np.linalg.norm(fixed-ref))
                scores.append(record)
    return attempted, scores


def bench(paths):
    table = {}
    files = {}
    for path in paths:
        h,ready,rays,ids = read(path)
        pts = anchors(rays)
        rows = list(propose(pts, rays, ready, h['start'], ids))
        if h['matchId'] in files:
            raise ValueError('Supply only one version of each stream')
        files[h['matchId']] = dict(stereo=len(pts), frames=len(ready),
            proposals=Counter(x['provenance'] for x in rows), duplicateTicks=len(rows)-len(set(x['t'] for x in rows)))
        for tail,widths in ((False,(1,3,5)),(True,(1,3))):
            for width in widths:
                key = ('mono_tail_' if tail else 'gap_') + str(width)
                total, values = trial(pts,rays,width,tail)
                tb = table.setdefault(key,dict(attempted=0,values=[]))
                tb['attempted'] += total
                tb['values'].extend(values)
    for tb in table.values():
        vals = np.array(tb.pop('values'))
        tb['returned'] = len(vals)
        if len(vals):
            fields = ['xyzDisagreementM','baselineM','bearingChord','baselineChord']
            if vals.shape[1] == 5:
                fields.append('monoConstantRangeM')
            for k,q in [('median',0.5),('p90',0.9)]:
                tb[k] = dict(zip(fields,np.quantile(vals,q,axis=0).round(5).tolist()))
            tb['within25cm'] = int(np.sum(vals[:,0]<.25))
            tb['bearingWithin10mrad'] = int(np.sum(vals[:,2]<.01))
    return dict(files=files,dropout=table)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', nargs='+', type=Path)
    print(json.dumps(bench(parser.parse_args().input),indent=2))
