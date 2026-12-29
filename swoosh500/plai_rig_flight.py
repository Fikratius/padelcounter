"""Provisional ball-only referee for a rig without player tracks.

Test on the four-camera bearing stream. A quiet period after an outgoing
lob is longer than after a low return. A projected glass-first trajectory
is a hypothesis even with good stereo. Do not certify a point from it.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from . import rig_input
from .plai_display import Display
from .plai_rig_exchange import Tape, winner
from .plai_rig_judge import write


def glass(flight):
    """Extrapolate the last half-second to the back wall, in metres.

    In a short, fast flight one last stereo sample can dominate the fit.
    Require agreement of at least two fits, excluding up to two tail rays.
    Never insert the resulting contact into the observation stream.
    """
    end = flight[-1].t
    obs = [(p.t-end,p.depth,p.height) for p in flight if p.depth>0 and end-p.t<=.5]
    if len(obs)<8 or obs[0][1]>3 or obs[-1][1]<6.5:
        return False
    heights = []
    for n in range(len(obs),max(len(obs)-3,5),-1):
        t,d,z = np.array(obs[:n]).T
        if t[-1]-t[0]<.20:
            continue
        basis = np.column_stack([t,np.ones_like(t)])
        fit = np.linalg.lstsq(basis,np.column_stack([d,z+4.905*t*t]),rcond=None)[0]
        (speed,vz),(start,h) = fit
        if speed<8 or speed>38:
            continue
        wall = (10-start)/speed
        if not 0<wall<.32:
            continue
        if (np.std(d-start-speed*t)>.25 or np.std(z+4.905*t*t-h-vz*t)>.10):
            continue
        heights.append(h+vz*wall-4.905*wall**2)
    return len(heights)>=2 and median(heights)>.033


def hypothesis(rows):
    """Return suspected losing half, rationale and required quiet interval."""
    last = rows[-1]
    s = last.side
    same = [p for p in rows if p.side==s]
    other = [p for p in rows if p.side!=s]
    end = [last]
    for p in reversed(same[:-1]):
        if end[-1].t-p.t>.32:
            break
        end.append(p)
    end.reverse()
    if len(end)<5 or sum(q.t>=end[0].t for q in other)>=3:
        return
    deep = [p for p in end if p.depth>=6.5]
    cross = [p for p in other if 0<end[0].t-p.t<1]
    high = [p for p in end if p.pitch>=25]
    v = [p for p in same if p.t>last.t-1.6]
    low,top = min(p.pitch for p in end),max(p.pitch for p in end)

    if deep and glass(end):
        return -s,'possible_back_glass',1.75
    # Wide flight with a low lateral recoil on the receiving side.
    if len(end)>=15 and len(other)>=5:
        edge = [p for p in v if abs(p.az)>52 and p.pitch>=0]
        if len(edge)>=4 and abs(last.az)<33 and sum(p.pitch<4 for p in v)>=8:
            return -s,'wide_rebound',1.75
    # A very low reappearance after a lob may be a failed opponent reply.
    if top<-15 and len(other)>=5 and any(p.pitch>28 for p in v):
        return -s,'high_then_drop',1.75
    if len(other)>=4 and len(v)>=10 and min(p.pitch for p in v)<-9 and last.pitch<0:
        # A low angular track can dip and recover long before it vanishes.
        # Require more than that earlier dip to infer a terminal descent.
        # Stereo support or a distinct higher flight retains the hypothesis.
        if (last.pitch > -9 and last.pitch - min(p.pitch for p in v) > 4
                and max(p.pitch for p in v) < 5 and not any(p.depth > 0 for p in v)):
            return
        return s,'steep_stop',1.75
    if len(end)>=12 and len(deep)>=2 and abs(last.pitch)<8 and abs(last.az)<55 and len(same)>=20:
        if len(end)>=20 and len(other)>=4 and top<12 and low<-5:
            return s,'low_after_depth',1.1
        if top>=12 or len(end)>=20 and len(other)>=4:
            # Allow a high incoming shot to reappear after a deep bounce.
            return s,'deep_stop',2.6 if top>=25 and len(end)<20 else 1.75
    if len(other)>=7 and len(end)>=10 and low<-6 and last.pitch<13:
        return s,'low_stop',1.75
    if len(end)>=10 and last.pitch>30 and len(high)>=3 and len(other)>=3 and low<15:
        if len(deep)>=2 or any(p.depth<2 for p in high):
            return -s,'high_departure',2.6
    if len(end)>=12 and len(cross)>=4 and len(high)>=4 and last.pitch<15:
        return s,'high_arrival',1.75


def decide(tape):
    proposals = []
    for p in tape.rows:
        # Reject continuous flight before doing a fit. Always wait for
        # exposure and processing of the entire confirmation interval.
        ahead = tape.through(p.t,p.t+1.1)
        if len(ahead)>5 or len(ahead)>1 and ahead[1].t-p.t<.3:
            continue
        rows = tape.through(p.t-5,p.t)
        choice = hypothesis(rows)
        if not choice:
            continue
        half,reason,delay = choice
        ready = tape.release(p.t+delay)
        if ready is None or len(tape.through(p.t,p.t+delay))>5:
            continue
        proposals.append(dict(t=p.t,start=rows[0].t,availableAt=ready,side=winner(half),
                        evidence=reason,scoreEligible=False,confirmed=False,confidence='review'))
    # Arbitrate by publication time. An unconfirmed lob cannot suppress
    # a shorter decision using samples that have yet to arrive.
    out = []
    for event in sorted(proposals,key=lambda q:q['availableAt']):
        if not out or event['t']-out[-1]['t']>=5:
            out.append(event)
    return out


def judge(optical, output):
    digest = hashlib.sha256(optical.read_bytes()).hexdigest()
    calls = decide(Tape(optical))
    if digest!=hashlib.sha256(optical.read_bytes()).hexdigest():
        raise ValueError('Camera input changed')
    output.mkdir(parents=True,exist_ok=False)
    display = Display(golden=True,change_ends=False)
    scores = [display.push(q['availableAt'],q['side']) for q in calls]
    report = dict(schema='quartet-flight-v1',simulated=rig_input.simulated(),scoreEligible=False,
                  opticalSha256=digest,events=len(calls),calls=Counter(e['evidence'] for e in calls),
                  forecastSha256=write(output/'events.jsonl',calls),
                  displaySha256=write(output/'score.jsonl',scores))
    (output/'summary.json').write_text(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('optical',type=Path)
    cli.add_argument('output',type=Path)
    print(json.dumps(judge(**vars(cli.parse_args())),indent=2))
