"""Prefer a supported flight when the tracker selects a second, rolling ball.

Silent end-view diagnostics. Never generate missing centres. Every selected
alternative is a measured component of the same masked packet as a slow
rival. Coordinates are in the 960x540 detector grid, time in 30 Hz frames.
"""
import argparse
from collections import defaultdict, deque, namedtuple
import json
from math import hypot, isfinite
from pathlib import Path
from statistics import median

from .plai_bounce2d import detect
from .plai_close import observations
from .plai_flash import FUTURE, LAG
from .plai_from_video import digest
from .plai_reaction import write
from .plai_terminal_review import checked

Spot = namedtuple('Spot', 'i x y rank q w h n u noise')


def read(lines):
    """Retain original packet ranks. Discard detections touching either mask."""
    for i, line in enumerate(lines):
        fields = line.split()
        if not fields or int(fields[0]) != i or (len(fields)-1) % 14 or len(fields) > 253:
            raise ValueError('Expected contiguous 14-field spot packets')
        packet = []
        for k in range(1, len(fields), 14):
            values = list(map(float, fields[k:k+14]))
            q, x, y, w, h, n, _, u, v, c, _, noise, _, _ = values
            if (not all(map(isfinite, values)) or not 0 <= x < 960 or not 0 <= y < 540
                    or not 1 <= w <= 28 or not 1 <= h <= 28 or not 1 <= n <= w*h):
                raise ValueError('Invalid component')
            if (x < 337 and y < 153) or (x >= 623 and y < 83):
                continue
            # Allow a blurred ball to be almost neutral in colour.
            d = 1.5+.018*y
            if (q < 7 or c < 22 or noise > 30 or u > 141 or v > 169
                    or min(w, h) > 2.5*d or max(w, h) > 4.8*d+3
                    or n > 4.5*d*d or n < .23*w*h):
                continue
            packet.append(Spot(i, x, y, 1+k//14, q, w, h, n, u, noise))
        yield packet


def loose(s):
    d = 1.5+.018*s.y
    return (s.y >= 135 and s.q >= 75 and s.u <= 125 and s.noise <= 20
            and .24*d <= min(s.w, s.h) and max(s.w, s.h) <= 1.7*d and s.n >= 3)


def rolling(history, end):
    """Support a slow path with at least ten measurements over twelve frames."""
    if len(history) < 12:
        return
    for start in history[0]:
        vx, vy = (end.x-start.x)/11, (end.y-start.y)/11
        speed = hypot(vx, vy)
        if not .4 < speed < 3.6:
            continue
        bound = min(2.7, 1.4+.0025*end.y)
        old = [start]
        for k in range(1, 11):
            x, y = start.x+k*vx, start.y+k*vy
            d2, pick = bound*bound, None
            for s in history[k]:
                residual = (s.x-x)**2+(s.y-y)**2
                if residual < d2:
                    d2, pick = residual, s
            if pick is not None:
                old.append(pick)
            if k+1-len(old) > 2:
                break
        old.append(end)
        if (len(old) < 10 or median(t.u for t in old) > 124
                or median(t.noise for t in old) > 12 or median(t.q for t in old) < 122):
            continue
        # Avoid line fragments at the tape and service line.
        if not any(abs(start.y-y) < w and abs(end.y-y) < w for y, w in [(153, 8), (352, 6)]):
            yield old, speed


def chord(history, a, b):
    """Fit the flight corridor. Require progress and a consistent tangent."""
    span = b.i-a.i
    dx, dy = b.x-a.x, b.y-a.y
    down = dy > 0
    distance = hypot(dx, dy)
    if down:
        if not (38 <= dy <= 263 and span <= 21 and abs(dx) <= 342 and distance >= 65):
            return
    elif not (100 <= -dy and span <= 18 and abs(dx) < 362 and -dy >= span*7):
        return
    if not span*4.8 <= distance <= span*48:
        return
    # Ground depth in this view varies roughly as 1/(y+55). Use this only
    # for a soft timing check. An airborne ball can deviate from the plane.
    inv = 1./(1./(b.y+55)-1./(a.y+55))
    radius = 5+(.13 if down else .07)*abs(dx)
    slack = 1.9+(.19 if down else .095)*span
    support, residuals = [a], []
    progress = 0.
    for j in range(1, span):
        best, pick = 5., None
        for c in history[j-span-1]:
            frac = ((c.x-a.x)*dx+(c.y-a.y)*dy)/(distance*distance)
            orth = abs((c.x-a.x)*dy-(c.y-a.y)*dx)/distance
            if not progress+.004 <= frac < .998 or orth > radius:
                continue
            lag = abs(span*((1./(c.y+55)-1./(a.y+55))*inv)-j)
            if lag > slack:
                continue
            cost = orth/radius+lag/slack+.012*c.noise-.15*min(1., c.q/140)
            if cost < best:
                best, pick = cost, (c, frac)
        if pick:
            c, progress = pick
            support.append(c)
            residuals.append(best)
        if j-support[-1].i+a.i >= 3 or j-len(support) > .36*span:
            return
    support.append(b)
    if (len(support) < max(9, .67*(span+1)) or median(c.q for c in support) < 94
            or median(c.noise for c in support) > 9):
        return
    gaps = [q.i-p.i for p, q in zip(support, support[1:])]
    if max(gaps) > 3:
        return
    vs = [((q.x-p.x)/gap, (q.y-p.y)/gap) for p, q, gap in zip(support, support[1:], gaps)]
    speeds = [hypot(*v) for v in vs]
    if min(speeds) < .9 or max(speeds) > 80 or median(speeds) < 4.5:
        return
    rough = 0.
    for k in range(1, len(vs)):
        vx, vy = vs[k-1]
        wx, wy = vs[k]
        u, v = speeds[k-1:k+1]
        dot = (vx*wx+vy*wy)/(u*v)
        if (dot < .74 or (min(u, v) > 3 and dot < .90)
                or max(u, v) > (4.5 if dot > .99 else 3.4)*min(u, v)+1):
            return
        rough += 1-dot
    if rough > .065*(len(vs)-1) or (not down and median(c.u for c in support if c.y > 183) > 119):
        return
    score = (len(support)-.41*(span+1-len(support))+.033*distance-rough*3
             -.32*sum(residuals)/len(residuals))
    return score, support, median(speeds)


def flights(history):
    for b in history[-1]:
        up = 98 <= b.y <= 159 and 292 < b.x < 677 and b.q > 35 and b.noise < 21
        down = (124 <= b.y <= 303 and 137 < b.x < 827 and b.q > 80 and b.noise < 12
                and b.n >= 4 and b.u <= 126)
        if not (up or down):
            continue
        for gap in range(8, len(history)):
            for a in history[-gap-1]:
                near = (a.y >= 252 and a.q >= 54 and a.u < 122 and a.noise <= 20
                        and min(a.w, a.h) <= 2*(1.5+.018*a.y) and a.n >= 4)
                far = 35 <= a.y <= 100 and 338 < a.x < 615 and a.q > 45 and a.noise < 15 and a.n >= 2
                if (up and near) or (down and far):
                    match = chord(history, a, b)
                    if match:
                        yield match


def choose(frame, rivals, paths):
    if not rivals or not paths:
        return
    score, p, v, left, right, n = max(paths, key=lambda e: e[0])
    # Never fill a gap on the best path with a spot from a weaker flight.
    if p is None or any(a is not None and s > .85*score and hypot(a.x-p.x, a.y-p.y) > 10
                        for s, a, *_ in paths):
        return
    other = [[q.x, q.y, q.rank, round(v0, 2)] for q, v0 in rivals.items()
             if v > 2.2*v0 and hypot(p.x-q.x, p.y-q.y) > 32]
    if other:
        return dict(frame=frame, x=p.x, y=p.y, rank=p.rank, readyFrame=frame+LAG,
                    scoreEligible=False, speed=round(v, 2), fromFrame=left, toFrame=right,
                    length=n, rivals=other)


def options(packets):
    history, old, hold = deque(maxlen=22), deque(maxlen=12), deque()
    rivals, fast = defaultdict(dict), defaultdict(list)
    for f, packet in enumerate(packets):
        target = f-(LAG-FUTURE)
        old.append([s for s in packet if loose(s)])
        for b in old[-1]:
            for group, v in rolling(old, b):
                for q in group:
                    if q.i >= target:
                        rivals[q.i][q] = v
        history.append([s for s in packet if s.q > 22 and s.noise <= 24 and s.y >= 30])
        for score, path, v in flights(history):
            by_frame = {p.i: p for p in path}
            for j in range(max(target, path[0].i), path[-1].i+1):
                fast[j].append((score, by_frame.get(j), v, path[0].i, path[-1].i, len(path)))
        hold.append(choose(target, rivals.pop(target, {}), fast.pop(target, [])))
        # The extractor itself used three future frames. Do not flush at EOF.
        if len(hold) > FUTURE:
            item = hold.popleft()
            if item is not None:
                yield item


def replace(rows, candidates, changes):
    for r in rows:
        alt = candidates.get(r['frame'])
        if alt and any((r['x'], r['y']) == (x, y) for x, y, *_ in alt['rivals']):
            if alt['readyFrame'] != r['readyFrame'] or alt['toFrame']+FUTURE > r['readyFrame']:
                raise ValueError('Late alternative')
            changes.append(dict(alt, oldX=r['x'], oldY=r['y']))
            r = dict(r, x=alt['x'], y=alt['y'])
            r.pop('appearance', None)
        yield r


def jumps(rows, changed):
    return sum(1 for a, b in zip(rows, rows[1:]) if b['frame']-a['frame'] == 1
               and (a['frame'] in changed or b['frame'] in changed)
               and hypot(a['x']-b['x'], a['y']-b['y']) > 75)


def run(source, spots, out):
    meta = json.loads((source/'summary.json').read_text())
    if (meta['role'] != 'end_view_only' or meta['audioUsed'] is not False
            or meta['scoreEligible'] is not False or meta['physicalCapture'] is not False
            or digest(spots) != meta['packetsSha256']):
        raise ValueError('Expected paired masked end-view measurements')
    rows = checked(source/'track.jsonl', meta['outputs']['track.jsonl'])
    observations(rows)
    with spots.open('rb') as f:
        if sum(1 for _ in f) != meta['frames']:
            raise ValueError('Packet and track clocks differ')
        f.seek(0)
        candidates = {a['frame']: a for a in options(read(f))}
    changes = []
    updated = list(replace(rows, candidates, changes))
    bounces = list(detect(updated, clock_frames=meta['frames']))
    changed = {r['frame'] for r in changes}
    report = dict(role='end_view_only', audioUsed=False, scoreEligible=False, physicalCapture=False,
                  scoreCertified=False, frames=meta['frames'], packetsSha256=meta['packetsSha256'],
                  sourceTrack=meta['outputs']['track.jsonl'], alternatives=len(candidates),
                  changes=len(changes), secondary=sum(a['rank'] > 1 for a in changes),
                  jumpsBefore=jumps(rows, changed), jumpsAfter=jumps(updated, changed), outputs={})
    out.mkdir(parents=True, exist_ok=False)
    for name, data in [('track', updated), ('bounces', bounces), ('changes', changes)]:
        path = out/(name+'.jsonl')
        write(path, data)
        report['outputs'][path.name] = digest(path)
    (out/'summary.json').write_text(json.dumps(report, allow_nan=False, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'spots', 'out'):
        parser.add_argument(key, type=Path)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
