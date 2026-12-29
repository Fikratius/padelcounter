"""Provisional review of exchanges under severely one-sided visibility.

Only time-stamped four-camera observations enter the judge. A long, moving
track under asymmetric coverage can support a *hypothesis* about which side
failed to return. It cannot certify a bounce, a net touch, or even a point.
Retain the baseline stream to audit additions and any displaced calls.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from . import rig_input
from .plai_display import Display
from .plai_rig_bounce import flight
from .plai_rig_faults import _drop, _measurements
from .plai_rig_judge import write
from .plai_rig_play import measured_groups
from .plai_rig_quick import judge as baseline
from .plai_rig_recoil import merge


def assess_tail(group, past):
    """Use the last 45 seconds of usable rays, never a match-wide profile."""
    t, half = group['end'], group['half']
    if (group['serve'] or group['weakServe'] or group['impact']
            or group['raysTicks'] < 30 or group['span'] < .25
            or t-group['start'] < 2.2 or len(past) < 60):
        return
    share = sum(p.side == half for p in past)/len(past)
    local = [p for p in past if p.t >= group['start']]
    terminal = [p for p in local if p.side == half]
    if (not terminal or t-terminal[-1].t > .10 or _drop(local, half, t)
            or not flight(terminal, strict=True)):
        return
    if group['evidence'] == 'isolated_flight':
        # A single short service drop, a glint or an exit along the mesh
        # provides too little evidence, even with very asymmetric coverage.
        if (share < .90 or group['halves'] != 1 or group['tailTicks'] < 5
                or group['swing'] < .25 or group['lateral'] < .25
                or abs(terminal[-1].azimuth) > math.radians(70)
                or group['toward'] >= 3):
            return
        why = 'one_sided_disappearance'
    elif group['evidence'] == 'lost_high':
        # An exchange ending on the rarely seen side needs several
        # previous transfers and evidence that the ball has descended.
        if (share > .10 or group['halves'] < 4 or group['tailTicks'] < 4
                or group['height'] > .25 or group['raysTicks'] < 60):
            return
        why = 'partial_return'
    else:
        return
    return dict(t=t, start=group['start'], availableAt=group['availableAt'],
                side='far' if half < 0 else 'near', evidence=why,
                raysTicks=group['raysTicks'], visibility=share, historyTicks=len(past),
                confirmed=False, scoreEligible=False, confidence='review')


def additions(optical, root):
    timeline = list(_measurements(optical))
    stamps = [p.t for p, ready in timeline]
    with (root/'rejected.jsonl').open() as f:
        rejected = {row['start'] for row in map(json.loads, f)}
    with (root/'audit.jsonl').open() as f:
        for group in measured_groups(optical, map(json.loads, f)):
            if group['start'] in rejected:
                continue
            end = group['end']
            a, b = bisect_left(stamps, end-45), bisect_right(stamps, end)
            past = [p for p, ready in timeline[a:b] if ready <= group['availableAt']]
            proposal = assess_tail(group, past)
            if proposal:
                yield proposal


def judge(optical, training, output):
    output.mkdir(parents=True, exist_ok=False)
    root = output/'quick'
    prior = baseline(optical, training, root)
    candidates = list(additions(optical, root/'baseline/baseline/previous/geometry'))
    if prior['opticalSha256'] != hashlib.sha256(optical.read_bytes()).hexdigest():
        raise ValueError('Camera data changed')
    with (root/'events.jsonl').open() as f:
        previous = list(map(json.loads, f))
    events = merge(previous, candidates)
    display = Display(golden=True, change_ends=False)
    scores = [display.push(q['availableAt'], q['side']) for q in events]
    summary = dict(schema='quartet-sparse-v1', simulated=rig_input.simulated(), scoreEligible=False,
                   opticalSha256=prior['opticalSha256'], previousSha256=prior['forecastSha256'],
                   events=len(events), calls=Counter(e['evidence'] for e in events),
                   added=sum(e not in previous for e in events),
                   displaced=sum(e not in events for e in previous),
                   proposedSha256=write(output/'proposed.jsonl', candidates),
                   forecastSha256=write(output/'events.jsonl', events),
                   displaySha256=write(output/'score.jsonl', scores))
    (output/'summary.json').write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('optical', 'training', 'output'):
        cli.add_argument(key, type=Path)
    print(json.dumps(judge(**vars(cli.parse_args())), indent=2))
