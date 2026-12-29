"""Experimental play clock for interrupted four-camera rallies.

Run the frozen geometric judge first on the same optical packets. The second
pass uses only the times of player-motion peaks, never their predicted sides.
Player timing is fitted on the pinned clips of PLAI 152, 154 and 232. No
rally boundaries, observed scores or test outcomes enter this program.
All estimates remain for review, including the resulting display.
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
from .plai_four_score import judge as geometric
from .plai_rig_judge import REARM, write
from .plai_rig_reaction import peaks

WINDOW = 3.0
WAIT = WINDOW + 4.2  # 5 Hz body context and peak confirmation.


def measured_groups(optical, audit):
    """Chord length on the unit sphere and horizontal sweep on one half."""
    stamps, readings = [], []
    with optical.open() as stream:
        next(stream)
        for frame in map(json.loads, stream):
            rays = frame['candidates']
            if (not rays or len({r['side'] for r in rays}) != 1
                    or len({r['camera'] for r in rays}) != len(rays)):
                continue
            stamps.append(frame['t'])
            readings.append((rays[0]['side'], tuple(sum(col)/len(col) for col in
                             zip(*(r['direction'] for r in rays)))))
    for g in audit:
        if g['raysTicks'] < 12:
            continue
        i = bisect_left(stamps, g['start'])
        j = bisect_right(stamps, g['end'])
        half = [v for side, v in readings[i:j] if side == g['half']]
        if len(half) < g['tailTicks']:
            raise ValueError('Inconsistent optical group')
        tail = half[-g['tailTicks']:]
        swing = max(math.dist(v, tail[-1]) for v in tail)
        lateral = [v[1] for v in half]
        yield dict(g, swing=swing, lateral=max(lateral)-min(lateral))


def interrupted(group, prior, base, rejected, peak):
    """Recover only moving, interrupted transfers. Leave side with the optics."""
    halves = group['halves']
    t = group['end']
    winner = 'near' if group['half'] > 0 else 'far'
    if base is not None:
        if halves == 2 and (group['swing'] < .14 or not peak):
            return
        if halves >= 3 and group['tailTicks'] < 4 and group['swing'] < .10:
            return
        if not peak and group['height'] > .25 and group['lowest'] > 0:
            return
        # Never move a measured contact. A lost high arc has no measured
        # terminal tick. A delayed stop can supply an estimated end only.
        if peak and peak['t'] > t+1 and halves >= 3 and group['height'] > .14:
            return dict(base, t=peak['t'], lastSeen=t, evidence='delayed_peak')
        return base
    if group['serve'] or group['evidence'] == 'possible_first_fault':
        return
    # A low, sweeping pair after an established exchange is inconsistent
    # with a stationary service drop. Keep the original veto for audit.
    if (rejected and rejected['reason'] == 'unresolved_service_pair'
            and group['swing'] > .30 and group['lowest'] < -.13
            and prior and prior['halves'] >= 3 and group['start']-prior['end'] < 3.5):
        return dict(rejected, evidence='edge_pair', confidence='review')
    if not peak or rejected:
        return
    if (halves >= 3 and group['raysTicks'] >= 24 and group['tailTicks'] >= 5
            and group['toward'] >= 2 and group['swing'] > .10):
        return dict(group, evidence='interrupted_return', side=winner)
    if (halves == 2 and group['weakServe'] and group['swing'] > .40
            and group['lateral'] > .25 and group['height'] < 0):
        return dict(group, evidence='lateral_low', side=winner)


def combine(groups, calls, rejected, reactions, until):
    by_start = {q['start']:q for q in calls}
    dropped = {q['start']:q for q in rejected}
    last = pending = -math.inf
    previous = None
    for group in groups:
        t = group['end']
        start = group['start']
        item = by_start.get(start)
        prior, previous = previous, group
        if item and item['evidence'] != 'lost_flight':
            ready = item['availableAt']
        else:
            ready = max(group['availableAt'], t+WAIT)
            if ready > until:
                break
            pending = max(pending, ready)
            nearby = [q for q in reactions if abs(q['t']-t) <= WINDOW
                      and q['availableAt'] <= ready]
            peak = min(nearby, key=lambda q: abs(q['t']-t), default=None)
            item = interrupted(group, prior, item, dropped.get(start), peak)
            if not item:
                continue
            item = dict(item, motionPeak=peak['t'] if peak else None,
                        confidence='review', confirmed=False, scoreEligible=False)
        if item['t']-last < REARM:
            continue
        last = item['t']
        pending = max(pending+.000001, ready)
        if pending > until:
            break
        yield dict(item, availableAt=pending)


def judge(optical, training, output):
    output.mkdir(parents=True, exist_ok=False)
    root = output/'geometry'
    stats = geometric(optical, root)

    def read(name):
        with (root/(name+'.jsonl')).open() as stream:
            return list(map(json.loads, stream))
    audit = list(measured_groups(optical, read('audit')))
    motion = [dict(t=p['t'], availableAt=p['availableAt']) for p in peaks(training, optical)]
    if hashlib.sha256(optical.read_bytes()).hexdigest() != stats['opticalSha256']:
        raise ValueError('Optical input changed between passes')
    calls = list(combine(audit, read('events'), read('rejected'), motion, stats['durationThrough']))
    display = Display(golden=True, change_ends=False)
    scores = [display.push(e['availableAt'], e['side']) for e in calls]
    result = dict(schema='quartet-play-review-v1', simulated=rig_input.simulated(), scoreEligible=False,
                  events=len(calls), calls=Counter(e['evidence'] for e in calls),
                  durationThrough=stats['durationThrough'], opticalSha256=stats['opticalSha256'],
                  geometricSha256=stats['forecastSha256'], motionSha256=write(output/'motion.jsonl', motion),
                  auditSha256=write(output/'audit.jsonl', audit),
                  forecastSha256=write(output/'events.jsonl', calls),
                  displaySha256=write(output/'score.jsonl', scores))
    (output/'summary.json').write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('optical', 'training', 'output'):
        cli.add_argument(key, type=Path)
    print(json.dumps(judge(**vars(cli.parse_args())), indent=2))
