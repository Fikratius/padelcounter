"""Provisional end-of-play decisions from four net cameras alone.

Separate a receiver's last effort from subsequent handling of a spare ball.
Require stereo support for the trajectory, a measured release clock and a
quiet interval for new proposals. No reference scores or marked intervals
enter this module. Stereo positions here are coarse shape checks, never
measured wall contacts or a certification that a service was legal.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from statistics import median, pstdev

from . import rig_input
from .plai_display import Display
from .plai_ray_range import RangeTracker
from .plai_rig_bounce import sample
from .plai_rig_judge import HEADER, REARM, write
from .plai_rig_opening import gate, judge as baseline


@dataclass(frozen=True)
class Bearing:
    t: float
    side: int
    az: float
    pitch: float
    depth: float = math.nan
    lateral: float = math.nan
    height: float = math.nan


def bearing(t, rays):
    p = sample(t, rays)
    if p is None:
        return
    args = (t, p.side, math.degrees(p.azimuth), math.degrees(math.atan(p.slope)))
    if len(rays) == 2:
        # Horizontal intersection in the net-centred frame. Do not use
        # nearly parallel bearings, behind-camera solutions or clipped depth.
        (a,b,z),(c,d,w) = [q['direction'] for q in rays]
        (x,y,h),(u,v,k) = [q['origin'] for q in rays]
        if abs(a*c) > .01 and abs(b/a-d/c) > .005 and (abs(x-u) < .001 or not rig_input.simulated()):
            offset = 0 if rig_input.simulated() else x-u
            shift = (v-y+offset*d/c)/(b/a-d/c)
            depth = (x+shift)*p.side
            dx = y+shift*b/a
            dz = h+shift*z/a
            if (0 < depth <= 11 and abs(dx) <= 5.5 and -.08 <= dz < 7
                    and abs(dz-k-(shift+offset)*w/c) < .10):
                return Bearing(*args, depth, dx, dz)
    return Bearing(*args)


class Tape:
    def __init__(self, optical, *, identity=None):
        self.times, self.ready, self.stamps, self.rows = [], [], [], []
        check = RangeTracker()
        with optical.open() as f:
            head = json.loads(next(f))
            if (set(head) != HEADER or head['schema'] != 'swoosh-rays-v1'
                    or not rig_input.valid_clock(head) or head['mountSide'] != 1
                    or head['fps'] not in (30, 50) or not head['start'] >= 0):
                raise ValueError('Expected four virtual cameras')
            for i, row in enumerate(map(json.loads,f)):
                t, ready, rays = row['t'], row['readyAt'], row['candidates']
                if (set(row)-{'t','readyAt','players','candidates'}
                        or not abs(t-head['start']-i/head['fps']) < 1e-6
                        or not t <= ready <= t+.361 or self.ready and ready < self.ready[-1]):
                    raise ValueError('Invalid capture clock')
                check._check(rays, t, ready)
                if any(r['camera'] not in (str(r['side'])+':0',str(r['side'])+':1')
                       or rig_input.height_error(r['origin'][2])
                       or abs(math.hypot(*r['direction'])-1)>.001 for r in rays):
                    raise ValueError('Unexpected camera geometry')
                self.times.append(t)
                self.ready.append(ready)
                p = bearing(t,rays)
                if identity is not None:
                    identity.observe(t, rays, p)
                if p:
                    self.rows.append(p)
                    self.stamps.append(t)

    def through(self, start, end):
        return self.rows[bisect_left(self.stamps,start):bisect_right(self.stamps,end)]

    def release(self, time):
        i = bisect_left(self.times,time)
        return self.ready[i] if i < len(self.ready) else None


def winner(half):
    return 'near' if half > 0 else 'far'


def diagonal(tape, p):
    """A low stroke, diagonal crossing, low turn and rising failed return."""
    if not (p.depth < 3 and p.pitch > 10):
        return
    s = p.side
    launch = [q for q in tape.through(p.t-.8,p.t) if q.side == s
              and q.depth >= 4.8 and q.height < 1.65]
    if len(launch) < 2:
        return
    lateral = median(q.lateral for q in launch)
    if abs(lateral) < .45:
        return
    received = [q for q in tape.through(p.t,p.t+1.25) if q.side == -s]
    if len(received) < 5 or received[0].t-p.t > .58:
        return
    low = [q for q in received if q.pitch < -3.7]
    if not low or low[0].az*lateral >= 0:
        return
    bottom = min(low, key=lambda q: q.pitch)
    if not (2 < abs(bottom.az) < 60 and bottom.height < .35 and 1 < bottom.depth < 7.1):
        return
    # A lone downward service drop is insufficient. Look for a recovery
    # attempt on the receiving half, then require no sustained cross-back.
    first = received[0].t
    tail = []
    for q in tape.through(first,first+2.3):
        if tail and q.t-tail[-1].t > .85:
            break
        tail.append(q)
    last = tail[-1]
    if (last.side != -s or last.t-first > 2.2 or last.t-bottom.t < .2
            or last.pitch < 6 or sum(q.side == s for q in tail)>2):
        return
    until = last.t+1.7
    ready = tape.release(until)
    if ready is None or sum(q.side == s for q in tape.through(last.t,until)) >= 4:
        return
    return dict(t=last.t, start=launch[0].t, availableAt=ready, side=winner(-s),
                evidence='diagonal_no_return', lowAt=bottom.t, receiverTicks=len(tail),
                scoreEligible=False, confirmed=False, confidence='review')


def repeated(tape, event):
    """Look for a repeated setup after an apparent wrong-box delivery.

    A high disappearance alone would normally be counted against the last
    half. Hold it only when a stationary drop starts the next delivery on
    the same side of the centre line as the preceding receiving bounce.
    A second failure additionally needs a low descending approach.
    """
    if (event['evidence'] != 'lost_flight' or event['halves'] != 2
            or event['height'] < .25 or event['depthTicks'] < 10):
        return
    s = event['half']
    start, end = event['start'], event['t']
    initial = [q for q in tape.through(start,start+1.3) if q.side == -s]
    if len(initial) < 8 or initial[0].pitch < 12:
        return
    low = min(initial,key=lambda q:q.pitch)
    if not (low.height < .3 and low.pitch < -4 and abs(low.lateral) > .35):
        return
    # No information later than the existing publication may veto it.
    i = bisect_right(tape.ready,event['availableAt'])
    if i == 0 or tape.times[i-1] < max(end+1.,start+1.3):
        return
    look = tape.through(end+1.,tape.times[i-1])
    for q in look:
        if (q.side != s or not 6.5 < q.depth < 10.5 or not q.height < .2
                or not q.lateral*low.lateral > 0):
            continue
        around = [r for r in look if abs(r.t-q.t)<.25 and r.side == s]
        if (len(around)<8 or max(r.az for r in around)-min(r.az for r in around)>5
                or min(around[0].pitch,around[-1].pitch)-q.pitch<2):
            continue
        flight = [r for r in look if r.side==s and .2 < r.t-q.t < 1.4
                  and r.depth<4.5]
        if (len(flight)<5 or flight[0].depth < 2.5 or flight[-1].depth > 1.5
                or flight[-1].height>.92 or flight[0].height-flight[-1].height < .2):
            continue
        return q,flight[-1]


def second(tape, drop, tip):
    """A low repeat must not have a plausible receiving arc. Never flush EOF."""
    ready = tape.release(tip.t+1.7)
    if ready is None:
        return
    received = [p for p in tape.through(tip.t,tip.t+1.7) if p.side != tip.side]
    if any(q.depth>3 or q.pitch < -3 for q in received) or len(received)>6:
        return
    return dict(start=drop.t, t=tip.t, availableAt=ready, side=winner(tip.side),
                evidence='low_repeat_after_wrong_box', approachM=tip.depth,
                scoreEligible=False, confirmed=False, confidence='review')


def turns(rows):
    for q in rows:
        if q.pitch >= -4 or not q.height < .3:
            continue
        close = [p for p in rows if p.side == q.side and abs(p.t-q.t)<.25]
        if (len(close)>=6 and min(p.pitch for p in close)>=q.pitch
                and close[0].pitch-q.pitch>=3 and close[-1].pitch-q.pitch>=2):
            yield q


def before_feed(tape,event):
    """Check for an earlier floor sequence before a different ball is fed.

    Both a repeated low turn and a steep isolated rebound are ambiguous.
    Require a subsequent launch and another floor turn after the crossing.
    """
    if event['evidence'] not in ('low_after_return','angular_floor_tail'):
        return
    t = event['t']
    old = -1 if event['side']=='near' else 1
    rows = tape.through(t-4.6,t+.3)
    release = tape.release(t+.3)
    if release is None or release>event['availableAt']:
        return
    troughs = list(turns(rows))
    if not any(p.side==-old and abs(p.t-t)<.35 for p in troughs):
        return
    for p in reversed(troughs):
        if p.side != old or not 1 < t-p.t < 3:
            continue
        before = [q.depth for q in rows if q.side==old and 0<p.t-q.t<.4 and q.height>2.2]
        after = [q for q in rows if q.side==old and 0<q.t-p.t<.55]
        vertical = (len(before)>=2 and pstdev(before)<.55 and sum(q.height>1.8 for q in after)>=3)
        pair = any(a.side==old and .3<p.t-a.t<1.5 for a in troughs)
        if not (vertical or pair):
            continue
        lift = [q for q in rows if q.side==old and p.t+.5<q.t<t and q.pitch>15]
        if len(lift)<3 or any(q.side!=old for q in rows if p.t<q.t<lift[0].t):
            continue
        return dict(event, side=winner(old), t=p.t, evidence='rebound_before_feed',
                    start=min(event['start'],p.t), priorEvidence=event['evidence'],
                    laterTurn=t, paired=pair, confirmed=False, confidence='review')


def replay(optical, previous):
    tape = Tape(optical)
    proposals = []
    for p in tape.rows:
        choice = diagonal(tape,p)
        if choice:
            proposals.append(choice)
    # An added trajectory cannot by itself prove the game has started.
    # Apply the same arrival guard as the baseline to new proposals.
    if proposals:
        proposals, _, _ = gate(optical, sorted(proposals, key=lambda e:e['availableAt']))
    retained, rejected = [], []
    for event in previous:
        pair = repeated(tape,event)
        if pair:
            rejected.append(event)
            choice = second(tape,*pair)
            if choice:
                choice['availableAt'] = max(choice['availableAt'],event['availableAt'])
                proposals.append(choice)
        else:
            revised = before_feed(tape,event)
            if revised and (not retained or revised['t']-retained[-1]['t']>=REARM):
                retained.append(revised)
            else:
                retained.append(event)
    results = []
    for q in sorted(retained+proposals, key=lambda e:e['availableAt']):
        if results and (q['t']-results[-1]['t'] < REARM or q['availableAt']<=results[-1]['availableAt']):
            continue
        results.append(q)
    return results,rejected


def publish(optical, root, output):
    """Replay only a matching opening journal, for fast ablations."""
    prior = json.loads((root/'summary.json').read_bytes())
    raw = (root/'events.jsonl').read_bytes()
    if (prior.get('schema')!='quartet-opening-v1' or prior.get('scoreEligible') is not False
            or hashlib.sha256(raw).hexdigest()!=prior['forecastSha256']):
        raise ValueError('Expected a matching provisional opening journal')
    previous = list(map(json.loads,raw.splitlines()))
    events, rejected = replay(optical,previous)
    if prior['opticalSha256'] != hashlib.sha256(optical.read_bytes()).hexdigest():
        raise ValueError('Inconsistent optical input')
    display = Display(golden=True,change_ends=False)
    scores = [display.push(q['availableAt'],q['side']) for q in events]
    delays = [q['availableAt']-q['t'] for q in events]
    result = dict(schema='quartet-exchange-v1', simulated=rig_input.simulated(), scoreEligible=False,
                  opticalSha256=prior['opticalSha256'],previousSha256=prior['forecastSha256'],
                  events=len(events), calls=Counter(e['evidence'] for e in events),
                  displayStatus=display.snapshot()['status'], held=len(rejected),
                  medianDelaySeconds=median(delays) if delays else None,
                  underTwoSeconds=sum(t<2-1e-7 for t in delays),
                  heldSha256=write(output/'held.jsonl',rejected),
                  forecastSha256=write(output/'events.jsonl',events),
                  displaySha256=write(output/'score.jsonl',scores))
    (output/'summary.json').write_text(json.dumps(result,indent=2))
    return result


def judge(optical, training, output):
    output.mkdir(parents=True,exist_ok=False)
    baseline(optical,training,output/'opening')
    return publish(optical,output/'opening',output)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('optical','training','output'):
        cli.add_argument(key,type=Path)
    print(json.dumps(judge(**vars(cli.parse_args())),indent=2))
