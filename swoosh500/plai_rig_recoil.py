"""Review possible blocked returns from low motion away from the net.

The ball can disappear on approach behind the mesh. Seek an earlier high
crossing, then a low track starting along the net and receding on that same
half. This is indirect evidence. A service attempt on one half, or a ball
still moving towards the net, cannot trigger a call.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path

from . import rig_input
from .plai_display import Display
from .plai_rig_bounce import HEIGHT, flight
from .plai_rig_edge import judge as baseline
from .plai_rig_faults import _measurements, veto
from .plai_rig_judge import REARM, write


def incoming(before, half, at):
    """Follow a pre-crossing rise and a receiver-side fall through a short gap."""
    src = [q for q in before if q.side != half and .55 < at-q.t < 2.6]
    if not flight(src) or any(a.t >= b.t for a, b in zip(before, before[1:])):
        return False
    top = src[-1]
    approach = [p for p in src if top.t-p.t <= .25]
    if len(approach) < 3 or top.slope < .16 or top.slope-approach[0].slope < .08:
        return False
    after = [p for p in before if p.side == half and top.t < p.t < min(at-.4, top.t+.65)]
    if (len(after) < 3 or after[0].t-top.t > .40 or after[0].slope < .12
            or not flight(after) or after[0].slope-min(p.slope for p in after) < .08):
        return False
    return not flight([p for p in before if p.side != half and p.t > top.t])


def recoil(group, rows):
    """Estimate a distance ceiling using a downward ray and the floor plane.

    Timestamp is the first observed recoil tick, not an extrapolated impact.
    Absolute bearing tends to pi/2 at the net and decreases as the ball
    rebounds away. An incoming flight is required despite the visibility gap.
    """
    side, end = group['half'], group['end']
    if (group['halves'] < 2 or group['evidence'] == 'possible_first_fault'
            or group['impact'] or group['raysTicks'] < 12):
        return
    for i, p in enumerate(rows):
        if (p.side != side or not .12 <= end-p.t <= .65 or p.slope > -.12
                or abs(p.azimuth) < math.radians(68)):
            continue
        bound = HEIGHT*math.cos(p.azimuth)/-p.slope+.08
        if bound > 1.45:
            continue
        track = [p]
        for q in rows[i+1:]:
            if (q.side != side or q.t-track[-1].t > .15 or q.azimuth*p.azimuth <= 0
                    or q.slope > -.055 or abs(q.azimuth) > abs(track[-1].azimuth)+.018
                    or abs(q.azimuth-track[-1].azimuth) > 4*(q.t-track[-1].t)+.03):
                break
            track.append(q)
        duration = track[-1].t-p.t
        sweep = abs(p.azimuth)-abs(track[-1].azimuth)
        if (len(track) < 5 or duration < .12 or sweep < .08 or sweep/duration < .32
                or end-track[-1].t > .10 or not incoming(rows[:i], side, p.t)):
            continue
        if any(q.side != side for q in rows[i:]):
            continue
        call = dict(t=p.t, start=group['start'], availableAt=group['availableAt'],
                    side='near' if side > 0 else 'far', evidence='uncleared_net',
                    method='receding_low_track', confidence='review', confirmed=False,
                    scoreEligible=False, recoilTicks=len(track), maxNetDistanceM=bound,
                    angularRetreat=sweep)
        if not veto(call, rows[:i+1]):
            return call


def proposals(optical, groups):
    timeline = list(_measurements(optical))
    stamps = [q.t for q, _ in timeline]
    for group in groups:
        end = group['end']
        i = bisect_left(stamps, max(group['start'], end-4.5))
        j = bisect_right(stamps, end)
        available = [q for q, ready in timeline[i:j] if ready <= group['availableAt']]
        call = recoil(group, available)
        if call:
            yield call


def merge(calls, candidates):
    """Use only hypotheses released by the publication tick being decided.

    Keep the first published decision per exchange. Simultaneous floor-tail
    evidence on the same side can support a recoil without a second award.
    """
    emitted = set()
    last = -math.inf
    results = []
    queue = sorted(calls + candidates, key=lambda e: e['availableAt'])
    for _, batch in groupby(queue, key=lambda e: e['availableAt']):
        items = {}
        for item in batch:
            start = item['start']
            if start in emitted:
                continue
            old = items.get(start)
            if not old:
                items[start] = item
            elif (old['evidence'] in ('angular_floor_tail', 'low_after_return')
                  and item.get('method') == 'receding_low_track'
                  and old['side'] == item['side'] and abs(item['t']-old['t']) <= .5):
                items[start] = dict(item, t=old['t'], recoilAt=item['t'],
                                    priorEvidence=old['evidence'])
        for entry in sorted(items.values(), key=lambda e: e['t']):
            if entry['t']-last >= REARM:
                results.append(entry)
                emitted.add(entry['start'])
                last = entry['t']
    return results


def judge(optical, training, output):
    output.mkdir(parents=True, exist_ok=False)
    root = output/'baseline'
    prior = baseline(optical, training, root)
    with (root/'previous/geometry/rejected.jsonl').open() as stream:
        vetoed = {e['start'] for e in map(json.loads, stream)}
    with (root/'previous/geometry/audit.jsonl').open() as stream:
        groups = (g for g in map(json.loads, stream) if g['start'] not in vetoed)
        candidates = list(proposals(optical, groups))
    if hashlib.sha256(optical.read_bytes()).hexdigest() != prior['opticalSha256']:
        raise ValueError('Optical stream changed between passes')
    with (root/'events.jsonl').open() as stream:
        events = merge(list(map(json.loads, stream)), candidates)
    display = Display(golden=True, change_ends=False)
    scores = [display.push(e['availableAt'], e['side']) for e in events]
    summary = dict(schema='quartet-net-recoil-v1', simulated=rig_input.simulated(), scoreEligible=False,
                   opticalSha256=prior['opticalSha256'], previousSha256=prior['forecastSha256'],
                   events=len(events), calls=Counter(e['evidence'] for e in events),
                   netChange=len(events)-prior['events'],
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
