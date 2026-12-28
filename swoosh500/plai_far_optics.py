"""Recover compact moving targets from four isolated net videos.

A detection requires an actual bright component at the target exposure.
Temporal neighbours and the other lens can support it but cannot manufacture
a ray. All observations, including support frames, must have arrived at the
original optical deadline. No source scene, score, audio or annotations.
"""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path

import cv2
import numpy as np

from benchmark.twin.proposals import decode
from .plai_quartet import FILES
from .plai_ray_range import RangeTracker
from .plai_rig_judge import HEADER


@dataclass(frozen=True)
class Spot:
    xy: tuple
    strength: float
    count: int


def lights(previous, frame, following):
    """Reject stationary highlights and moving edges without a compact core."""
    pulse = cv2.subtract(frame, cv2.max(previous, following))
    mask = cv2.bitwise_and(cv2.inRange(pulse, 16, 255), cv2.inRange(frame, 79, 255))
    options = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if (max(w,h) > 16 or min(w,h)*4 < max(w,h) or w*h < 2
                or x*y == 0 or x+w == frame.shape[1] or y+h == frame.shape[0]):
            continue
        box = np.s_[y:y+h, x:x+w]
        count = cv2.countNonZero(mask[box])
        peak = cv2.minMaxLoc(pulse[box])[1]
        if peak < 24 or count < .35*w*h:
            continue
        around = mask[max(0,y-4):y+h+4, max(0,x-4):x+w+4]
        clutter = (cv2.countNonZero(around)-count)/(count+8)
        if clutter > 1.8:
            continue
        moments = cv2.moments(cv2.bitwise_and(mask[box],pulse[box]))
        xy = x+moments['m10']/moments['m00'], y+moments['m01']/moments['m00']
        value = peak*(.7+.3*min(w,h)/max(w,h))/(1+clutter)
        options.append(Spot(xy, value, count))
    return sorted(options, key=lambda p: -p.strength)[:6]


def channel(root, meta, camera, clocks):
    """Arrival of a candidate includes both frames used in temporal contrast."""
    buffer = deque(maxlen=5)
    found = {}
    for i, frame in decode(root, camera, meta, clocks):
        buffer.append(frame)
        if len(buffer) < 5 or any(buffer[j] is None for j in (0,2,4)):
            continue
        points = lights(buffer[0],buffer[2],buffer[4])
        if points:
            found[i-2] = max(clocks[k][1] for k in (i-4,i-2,i)), points
    return found


def extract(root):
    if root.name != 'pixels' or {p.name for p in root.iterdir()} != set(FILES):
        raise ValueError('Expected isolated lens videos, video.json and clock.json')
    meta = json.loads((root/'video.json').read_bytes())
    clocks = json.loads((root/'clock.json').read_bytes())
    if ((meta['width'],meta['height'],meta['fps'],meta['mount']) != (640,400,30,1)
            or meta['synthetic'] is not True or meta['physicalCapture'] is not False
            or len(clocks) != 4 or len(meta['cameras']) != 4):
        raise ValueError('Expected a simulated 30 Hz quartet')
    cv2.setNumThreads(1)
    rows = {}
    for k,c in enumerate(meta['cameras']):
        side = -1 if k<2 else 1
        if c['id'] != f'{side}:{k%2}' or c['name'] != f'C{k+1}' or c['side'] != side:
            raise ValueError('Unexpected lens order')
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(channel, root, meta, k, clocks[k]) for k in range(4)]
        for c, future in zip(meta['cameras'],futures):
            rows[c['id']] = future.result()
    return meta, rows


def bearing(camera, xy):
    """Invert the same radial lens as benchmark/twin/replay.js."""
    x = (xy[0]-320)/camera['fx']
    y = (200-xy[1])/camera['fy']
    a,b = x,y
    for _ in range(8):
        k = 1+camera['k1']*min(6,a*a+b*b)
        a,b = x/k,y/k
    v = [f+a*r+b*u for f,r,u in zip(camera['f'],camera['r'],camera['up'])]
    length = math.hypot(*v)
    return [v[1]/length,v[0]/length,v[2]/length]


def origin(camera):
    x,y,z = camera['o']
    return [y-10,x-5,z]


def packet(camera, xy, i, ready):
    return dict(camera=camera['id'],side=camera['side'],origin=origin(camera),
                direction=bearing(camera,xy),angularSigma=1/min(camera['fx'],camera['fy']),
                observationId=f"{i}/{camera['name']}",provenance='input_ray',readyAt=ready)


def observed(channel, frame, deadline):
    item = channel.get(frame)
    return item[1] if item and item[0] <= deadline else ()


def arc(spot, channel, i, deadline):
    """Test triples on either side of a gap and at the edges of a visible flight."""
    best = 0.
    for a,b in ((-1,1),(-2,2),(-2,1),(-1,2),(1,2),(-2,-1)):
        for p in observed(channel,i+a,deadline):
            vx = (p.xy[0]-spot.xy[0])/a
            vy = (p.xy[1]-spot.xy[1])/a
            speed = math.hypot(vx,vy)
            if not 1.2 < speed < 48:
                continue
            for q in observed(channel,i+b,deadline):
                dx = (q.xy[0]-spot.xy[0])/b
                dy = (q.xy[1]-spot.xy[1])/b
                error = math.hypot(dx-vx,dy-vy)
                if (error > 1.1+.24*speed or min(p.count,q.count)*6 < spot.count
                        or max(p.count,q.count)>6*spot.count):
                    continue
                quality = min(spot.strength, (p.strength+q.strength)/2)
                best = max(best,quality/(1+error/(2+.3*speed)))
    return best


def paired(r, other, camera=None, spot=None):
    """Positive stereo distance, common elevation, inside an expanded court."""
    d,e = r['direction'],other['direction']
    if (r['side']!=other['side'] or r['camera']==other['camera']
            or min(abs(d[0]),abs(e[0]))<.15 or d[0]*e[0]<=0):
        return False
    disparity = d[1]/d[0]-e[1]/e[0]
    if abs(disparity) < .008 or abs(d[2]/d[0]-e[2]/e[0])>.005:
        return False
    z = (other['origin'][1]-r['origin'][1])/disparity
    if camera is not None:
        # A back-wall glint on a concurrent epipolar line can imply a
        # nearby object. Compare its observed area with the angular size
        # expected for a 65 mm ball at the resulting optical depth.
        forward = camera['f']
        depth = z/d[0]*(forward[0]*d[1]+forward[1]*d[0]+forward[2]*d[2])
        if depth <= 0:
            return False
        diameter = .065*camera['fy']/depth
        if not .3 < spot.count/(diameter*diameter) < 3.5:
            return False
    return (z/d[0] > .5 and abs(z) < 11.5
            and abs(r['origin'][1]+z*d[1]/d[0]) < 5.6
            and -.1 < r['origin'][2]+z*d[2]/d[0] < 8.5)


def continuation(r,prior):
    """Follow an existing angular motion with two recent anchor bearings."""
    d = r['direction']
    support = []
    for offset, rows in enumerate(reversed(prior),1):
        choices = [p for p in rows if p['side']==r['side']]
        if not choices:
            continue
        same = [p for p in choices if p['camera']==r['camera']]
        support.append((offset,(same or choices)[0]))
    if len(support)<2:
        return False
    (k,p),(j,q) = support[:2]
    a,b = p['direction'],q['direction']
    speed = math.dist(a,b)/(j-k)
    if not .006 < speed < .24:
        return False
    v = [x+k*(x-y)/(j-k) for x,y in zip(a,b)]
    tolerance = .012 if r['camera']==p['camera']==q['camera'] else .026
    return math.dist(d,v) < k*(tolerance+.2*speed)


def locate(row, i, start, cameras, channels, prior):
    known = row['candidates']
    if len(known)>=2 or (not known and sum(bool(q) for q in prior)<2):
        return []
    ready = row['readyAt']
    options = []
    for c in cameras:
        if known and (known[0]['camera']==c['id'] or known[0]['side']!=c['side']):
            continue
        stream = channels[c['id']]
        for spot in observed(stream,i,ready-start):
            if spot.strength<31:
                continue
            r = packet(c,spot.xy,i,ready)
            if c['side']*r['direction'][0]<=0:
                continue
            if known and not paired(r,known[0],c,spot):
                continue
            strength = arc(spot,stream,i,ready-start)
            history = any(q['side']==c['side'] and math.dist(q['direction'],r['direction'])<.20
                          for rows in prior for q in rows)
            if known:
                if strength>22 or (history and spot.strength>40):
                    options.append((strength+spot.strength*.4,r))
            elif abs(r['direction'][2]) < .34 and strength>31 and continuation(r,prior):
                options.append((strength*(1.2 if history else 1.),r))
    if not options:
        return []
    options.sort(key=lambda item:-item[0])
    best,candidate = options[0]
    if known:
        return [candidate]
    for strength,other in options[1:]:
        if paired(candidate,other):
            return [candidate,other]
    if best >= 63 and (len(options)==1 or best>1.5*options[1][0]):
        return [candidate]
    return []


def refine(rows, meta, channels):
    head = next(rows)
    if (set(head)!=HEADER or head['schema']!='swoosh-rays-v1'
            or head['clockId']!='twin-pixels' or head['mountSide']!=1
            or head['fps']!=30 or not math.isfinite(head['start']) or head['start']<0):
        raise ValueError('Expected the four-lens simulation clock')
    yield head
    history = deque(maxlen=3)
    check = RangeTracker()
    cameras = meta['cameras']
    start = head['start']
    for i,row in enumerate(rows):
        if i+6 > meta['count']:
            break
        if (set(row)-{'t','readyAt','players','candidates'}
                or not abs(row['t']-start-i/30)<1e-6 or not abs(row['readyAt']-row['t']-.2)<1e-6):
            raise ValueError('Incompatible optical clock')
        found = locate(row,i,start,cameras,channels,history)
        combined = row['candidates']+found
        check._check(combined,row['t'],row['readyAt'])
        history.append(row['candidates'])
        yield dict(row,candidates=combined)


def run(pixels, optical, output):
    meta, channels = extract(pixels)
    with optical.open() as inp, output.open('x') as out:
        for row in refine(map(json.loads,inp),meta,channels):
            print(json.dumps(row,allow_nan=False,separators=(',',':')),file=out)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('pixels','optical','output'):
        cli.add_argument(key,type=Path)
    run(**vars(cli.parse_args()))
