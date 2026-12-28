"""Release an interrupted exchange once its unique player stop arrives.

The existing 5 Hz peak detector enforces a seven second separation. As the
association interval is only six seconds, a second qualifying peak cannot
arrive later. The side still comes from the camera bearings. Leave space
for any earlier exchange whose clock might not yet be settled.
"""
import json
import math

from .plai_reaction import DEAD, HZ
from .plai_rig_play import interrupted, WAIT, WINDOW


def advance(groups, geometric, rejected, stops, edges):
    if DEAD/HZ <= 2*WINDOW:
        raise ValueError('Stop association need not be unique')
    by_start = {e['start']:e for e in geometric+edges}
    vetoes = {e['start']:e for e in rejected}
    pending = -math.inf
    prior = None
    for group in groups:
        end = group['end']
        previous, prior = prior, group
        blocked = pending
        pending = max(pending, end+WAIT+.0001)
        original = by_start.get(group['start'])
        if original and original['evidence'] != 'lost_flight':
            continue
        veto = vetoes.get(group['start'])
        peak = next((q for q in stops if abs(q['t']-end) <= WINDOW), None)
        if not peak:
            continue
        stamp = max(peak['availableAt'], group['availableAt'])
        if stamp <= blocked or stamp >= end+WAIT:
            continue
        if any(q and q['availableAt'] > stamp for q in (original, veto)):
            continue
        decision = interrupted(group, previous, original, veto, peak)
        if decision:
            yield dict(decision, availableAt=stamp, motionPeak=peak['t'],
                       uniqueStop=True, confidence='review', confirmed=False, scoreEligible=False)


def release(root):
    def read(key):
        with (root/(key+'.jsonl')).open() as f:
            return list(map(json.loads, f))
    return list(advance(read('previous/audit'), read('previous/geometry/events'),
                        read('previous/geometry/rejected'), read('previous/motion'), read('edges')))
