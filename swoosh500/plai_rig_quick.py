"""Experimental early decisions for settled exchanges on the four-lens rig.

A real arrival tick closes the observation window. Depth estimation lags the
camera clock by 120 ms. Quiet packets with no pending bearings also count
towards that window. Ambiguous contacts and player reactions retain their
original wait. The two lanes are multiplexed in order of publication, never
by selecting early calls based on their later agreement with the slower lane.
Delays are simulated camera time, excluding CPU execution and scene rendering.
"""
import argparse
from collections import Counter, deque
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
from statistics import median

from . import rig_input
from .plai_display import Display
from .plai_four_score import describe, proposal, settled
from .plai_rig_bounce import LOOK, detect, sample
from .plai_rig_contact import _failed_return, _net, _wall
from .plai_rig_faults import review
from .plai_rig_judge import dots, moving, REARM, write
from .plai_rig_play import interrupted, measured_groups, WAIT
from .plai_rig_recoil import judge as baseline, merge, recoil


def conflict(rows, group, rays):
    """Leave projections near glass, the net and possible pickups to the referee."""
    end = group['end']
    runs = [list(run) for _, run in groupby((r for r in rows if r.t <= end), lambda q: q.side)]
    tail = runs[-1]
    if (_net(tail, len(runs) > 1) or _failed_return(tail)
            or len(runs) > 1 and _wall(runs[-2], tail, rays, established=True)):
        return True
    local = []
    for t, observations in rays.items():
        if t < max(group['start'], end-4.5) or t > end+.30:
            continue
        q = sample(t, observations)
        if q is None:
            continue
        if t <= end:
            local.append(q)
        elif q.slope <= -.048:
            # A later turn might still supersede the last one in proposal().
            return True
    return bool(recoil(group, local))


def settled_groups(stream, rays):
    """Consume (range tick, publication tick, dot, sensor tick) in clock order."""
    rows, track, pending = [], [], deque()
    blocked = -math.inf
    for t, ready, p, capture in stream:
        if not t <= capture <= ready:
            raise ValueError('Invalid camera clock')
        if track and (t-track[-1].t > .105 or p and
                      (track[-1].side != p.side or math.dist(track[-1].direction, p.direction) > .43)):
            if moving(track):
                rows.extend(track)
            track = []
        if rows and not track:
            # Count only the portion of the range buffer known to contain no
            # observations. A pending ray can still extend the exchange.
            horizon = t if next(reversed(rays), -math.inf) >= t else capture
            if settled(rows, horizon-rows[-1].t):
                pending.append(rows)
                rows = []
        while pending and capture-pending[0][-1].t >= LOOK-1e-7:
            closed = pending.popleft()
            if len(closed) < 12:
                continue
            group = describe(closed, ready)
            if group['raysTicks'] < 12:
                continue
            # A preceding group may still be waiting for the player's stop.
            # Prevent the new decision from overtaking that possible call.
            earlier = blocked
            blocked = max(blocked, group['end']+WAIT+.0001)
            if (ready > earlier and group['halves'] >= 2
                    and not conflict(closed, group, rays)):
                yield group
        if p:
            track.append(p)


def early_groups(packets):
    packets = iter(packets)
    rays, history = {}, deque()
    latest = None

    def buffered():
        nonlocal latest
        yield next(packets)
        for packet in packets:
            latest = packet['t']
            while history and latest-history[0] > 7:
                del rays[history.popleft()]
            if packet['candidates']:
                history.append(latest)
                rays[latest] = packet['candidates']
            yield packet

    stream = ((t, ready, p, latest) for t, ready, p in dots(buffered()))
    yield from settled_groups(stream, rays)


def choose(group, turns):
    stamp = group['availableAt']
    seen = [q for q in turns if q['availableAt'] <= stamp]
    call = proposal(group, [], seen)
    if not call:
        return
    if call['evidence'] == 'lost_flight':
        # No stop-based timestamp or motion vote on this lane.
        if group['height'] > .14:
            return
        call = interrupted(group, None, call, None, None)
        if not call:
            return
    if call['evidence'] == 'low_after_return':
        # A stereo floor turn can prompt the slower clock to use a player's
        # stop for the event time. Leave the decision to that clock.
        if any(q['evidence'] == 'angular_floor_tail' and not q['monoTarget']
               and q['side'] == call['side']
               and max(group['start'], group['end']-REARM) <= q['t'] < group['end']-LOOK
               for q in seen):
            return
    return dict(call, early=True, confirmed=False, confidence='review', scoreEligible=False)


def candidates(optical):
    # Independent causal passes. Turns carry their own availability time.
    # measured_groups uses only bearings within the closed interval.
    turns = list(detect(optical))
    with optical.open() as src:
        groups = measured_groups(optical, early_groups(map(json.loads, src)))
        proposed = (choose(group, turns) for group in groups)
        for event, reason in review(optical, (q for q in proposed if q)):
            if not reason:
                yield event


def judge(optical, training, output):
    output.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256(optical.read_bytes()).hexdigest()
    early = list(candidates(optical))
    prior = baseline(optical, training, output/'baseline')
    with (output/'baseline/events.jsonl').open() as src:
        original = list(map(json.loads, src))
    if digest != prior['opticalSha256'] or digest != hashlib.sha256(optical.read_bytes()).hexdigest():
        raise ValueError('Inconsistent input')
    events = merge(original, early)
    display = Display(golden=True, change_ends=False)
    scores = [display.push(q['availableAt'], q['side']) for q in events]

    def latency(rows):
        return median(r['availableAt']-r['t'] for r in rows) if rows else None

    def signature(rows):
        return [(q['start'], q['t'], q['side'], q['evidence']) for q in rows]

    summary = dict(schema='quartet-early-v1', simulated=rig_input.simulated(), scoreEligible=False,
                   opticalSha256=prior['opticalSha256'], previousSha256=prior['forecastSha256'],
                   events=len(events), calls=Counter(e['evidence'] for e in events),
                   sameDecisions=signature(events) == signature(original),
                   earlyCalls=sum(bool(q.get('early')) for q in events),
                   underTwoSeconds=sum(q['availableAt']-q['t'] < 2-1e-7 for q in events),
                   previousMedian=latency(original), medianDelaySeconds=latency(events),
                   proposedSha256=write(output/'proposed.jsonl', early),
                   forecastSha256=write(output/'events.jsonl', events),
                   displaySha256=write(output/'score.jsonl', scores))
    (output/'summary.json').write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('optical', 'training', 'output'):
        cli.add_argument(key, type=Path)
    print(json.dumps(judge(**vars(cli.parse_args())), indent=2))
