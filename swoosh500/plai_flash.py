"""Fixed-lag ball tracking from paired temporal differences on the masked court.

Fit appearance only from reviewed centre coordinates. Inference uses no labels,
end times, audio, game context or overlays. Every output has an observed spot.
Flash's three-frame lookahead leaves nine more frames for motion confirmation.
"""
import argparse
from collections import deque
import json
from math import hypot
from pathlib import Path

import numpy as np

from .plai_reaction import write

FUTURE = 3
LAG = 12
SCHEMA = 'plai-temporal-spot-v1'


def parse(line, i):
    fields = line.split()
    if not fields or int(fields[0]) != i or (len(fields)-1) % 14 or len(fields)>253:
        raise ValueError('Bad or missing image packet')
    a = np.array(fields[1:], dtype=float).reshape(-1, 14)
    # A connected L around a black corner can have its centroid inside it.
    # Discard that entire detection. Do not substitute a neighbouring pixel.
    x, y = a[:,1], a[:,2]
    return a[~(((x<337)&(y<153)) | ((x>=623)&(y<83)))]


def features(a):
    q,x,y,w,h,n,l,u,v,c,b,noise,colour,f = a.T
    if (not np.isfinite(a).all() or np.any((x<0)|(x>=960)|(y<0)|(y>=540)|
            ((x<337)&(y<153))|((x>=623)&(y<83))|(w<1)|(h<1)|(w>28)|(h>28)|
            (n<1)|(n>w*h)|(c<0)|(c>255))):
        raise ValueError('Invalid or masked candidate')
    size = 1.45 + .018*y
    # Exclude frame number, horizontal coordinate and all score information.
    return np.column_stack([q,y,np.maximum(w,h)/size,np.minimum(w,h)/size,
                            abs(w-h)/size,n/(w*h),n/size**2,l,u,v,c,b,noise,colour,
                            f,f-c,l-b,(l-b)/(c+1),l-c,colour-u,v-u])


def train(packets, labels):
    from sklearn.ensemble import ExtraTreesClassifier
    keep = {r['frame']:r for r in labels}
    if len(keep) != len(labels) or any(set(r) != {'frame','x','y'} for r in labels):
        raise ValueError('Expected unique centre annotations only')
    x, y = [], []
    for i, line in enumerate(packets):
        if i not in keep:
            continue
        r = keep.pop(i)
        a = parse(line, i)
        if r['x'] is None or r['y'] is None or not len(a):
            continue
        d = np.hypot(a[:,1]-r['x'],a[:,2]-r['y'])
        if d.min() <= 4:
            x.extend(features(a))
            y.extend(np.arange(len(d)) == d.argmin())
    if keep or sum(y)<8 or len(y)-sum(y)<8:
        raise ValueError('Insufficient matched annotations')
    clf = ExtraTreesClassifier(n_estimators=72, min_samples_leaf=3, max_depth=10,
                               class_weight='balanced', random_state=17, n_jobs=1)
    clf.fit(x, y)
    # Portable data only. Do not load pickled executable objects during replay.
    trees = []
    for tree in clf.estimators_:
        t = tree.tree_
        proba = t.value[:,0,1] / t.value[:,0,:].sum(axis=1)
        trees.append([v.tolist() for v in (t.children_left,t.children_right,t.feature,t.threshold,proba)])
    return dict(schema=SCHEMA, trees=trees, positives=int(sum(y)), negatives=int(len(y)-sum(y)))


def predict(model, a):
    if model['schema'] != SCHEMA or len(model['trees']) != 72:
        raise ValueError('Unsupported detector')
    x = features(a).astype(np.float32)
    result = np.zeros(len(x))
    for left,right,feat,threshold,value in model['trees']:
        # A depth bound also prevents traversal cycles in corrupt models.
        stack = [(0,np.arange(len(x)),0)]
        while stack:
            i, sel, depth = stack.pop()
            if not 0 <= i < len(left) or depth > 10:
                raise ValueError('Corrupt tree')
            if left[i] == -1:
                if not 0 <= value[i] <= 1:
                    raise ValueError('Bad leaf')
                result[sel] += value[i]
            else:
                match = x[sel,feat[i]] <= threshold[i]
                for child, mask in ((left[i],match),(right[i],~match)):
                    if mask.any():
                        stack.append((child,sel[mask],depth+1))
    return result / len(model['trees'])


def scored(model, packets, batch=4096):
    """Batch independent pixel scores for CPU replay. No cross-frame statistics."""
    if batch < 1:
        raise ValueError('Invalid batch size')
    def score(rows):
        a = np.concatenate(rows)
        p = predict(model,a) if len(a) else []
        at = 0
        for row in rows:
            yield [(float(x),float(y),float(v)) for (_,x,y,*_),v in zip(row,p[at:at+len(row)]) if v>=.115]
            at += len(row)
    buf = []
    for i,line in enumerate(packets):
        buf.append(parse(line,i))
        if len(buf) == batch:
            yield from score(buf)
            buf.clear()
    if buf:
        yield from score(buf)


def track(frames):
    """Link local paths. Competing objects must earn support on adjacent frames."""
    history = deque(maxlen=3)
    confirmed = {}
    # Packets at t are derived from the actual frames t-3 and t+3.
    # Hold three slots to check availability even on a truncated input.
    pending = deque()
    for received, packet in enumerate(frames):
        pending.append(packet)
        if received < FUTURE:
            continue
        spots = pending.popleft()
        i = received-FUTURE
        current = []
        for x,y,p in spots:
            point = (i,x,y,p)
            paths = []
            for gap, past in enumerate(reversed(history), 1):
                for prev, states in past:
                    dx,dy = (x-prev[1])/gap,(y-prev[2])/gap
                    speed = hypot(dx,dy)
                    if speed < .42 or speed > 62:
                        continue
                    paths.append((dx,dy,(prev,point),prev[3]+p-.12*(gap-1)))
                    best = None
                    for vx,vy,path,total in states:
                        err = hypot(dx-vx,dy-vy)
                        lim = 1.32+.205*speed+.42*(gap-1)
                        if err>lim or dx*vx+dy*vy<=0:
                            continue
                        score = total + p - .17*err/lim - .12*(gap-1)
                        if best is None or score > best[3]:
                            best = (dx,dy,(*path[-9:],point),score)
                    if best is None:
                        continue
                    path = best[2]
                    if len(path)>=10:
                        best = (*best[:3],min(best[3],sum(r[3] for r in path)))
                    paths.append(best)
                    if len(path)<3:
                        continue
                    dist = hypot(x-path[0][1], y-path[0][2])
                    avg = sum(r[3] for r in path)/len(path)
                    if (dist<3.6 or dist<.59*(i-path[0][0]) or
                            avg < (.60 if len(path)==3 else .46 if len(path)==4 else .36)):
                        continue
                    rank = best[3] + min(32,dist)*.022
                    for r in path:
                        if i-r[0] > LAG-FUTURE:
                            continue
                        quality = rank + 2.2*r[3]
                        if r[0] not in confirmed or quality > confirmed[r[0]][0]:
                            confirmed[r[0]] = quality,r
            current.append((point,paths))
        history.append(current)
        j = i-(LAG-FUTURE)
        if j in confirmed:
            _,(_,x,y,p) = confirmed.pop(j)
            yield dict(frame=j, t=round(j/30,6), x=x, y=y, readyFrame=j+LAG,
                       provenance='source_candidate', scoreEligible=False, appearance=round(p,5))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['fit','track'])
    for key in ('spots','input','output'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    obj = json.loads(args.input.read_text())
    with args.spots.open() as f:
        if args.mode=='fit':
            model = train(f,obj)
            with args.output.open('x') as out:
                json.dump(model,out,allow_nan=False,separators=(',',':'))
            print(model['positives'],model['negatives'])
        else:
            write(args.output,track(scored(obj,f)))
