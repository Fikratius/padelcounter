"""Review a return that sweeps into the blind angle along the net.

An interrupted, oblique return is not proof of a net contact. This branch
may only supplement an unresolved exchange under explicit motion and
visibility conditions. Retain both original journals for ablation.
"""
import argparse
from collections import Counter, deque
import hashlib
import json
import math
from pathlib import Path

from . import rig_input
from .plai_display import Display
from .plai_rig_bounce import LOOK
from .plai_rig_judge import REARM, dots, write
from .plai_rig_play import judge as play, combine


def sweep(group, history):
    """Look for a stereo approach followed by continuous grazing bearings."""
    if (group['halves'] < 3 or group['serve'] and group['halves'] < 4
            or group['evidence'] not in ('lost_high','lost_return','incomplete')):
        return
    end, side = group['end'], group['half']
    track = []
    for p in reversed(history):
        if p.t > end:
            continue
        if (p.t < max(group['start'], end-.65) or p.side != side
                or track and track[-1].t-p.t > .11):
            break
        track.append(p)
    if len(track) < 7 or track[0].t != end or end-track[-1].t < .30:
        return
    track.reverse()
    fits = [p for p in track if p.fit and p.fit['travelSign'] == -side
            and p.fit['velocity'] and side*p.fit['velocity'][1] < -4]
    if len(fits) < 3 or sum(p.stereo for p in fits) < 2:
        return
    lead = fits[-1]
    depth = side*(lead.xyz[1]-10)
    dt = -depth/lead.fit['velocity'][1]*side
    crossing = lead.xyz[0]+lead.fit['velocity'][0]*dt
    if (not 0 < depth < 5 or not 0 < dt < .6 or not 0 < crossing < 10
            or abs(lead.t+dt-end) > .2):
        return
    # A grazing view can lose the ball during a single-camera handoff.
    # Require an outward sweep, followed by a descending elevation and
    # the already completed quiet interval of the geometric judge.
    az = [math.atan2(p.direction[1], side*p.direction[0]) for p in track]
    sign = 1 if az[-1] > 0 else -1
    if (abs(az[-1]) < math.radians(65) or (az[-1]-az[0])*sign < math.radians(40)
            or any((b-a)*sign < -.05 for a,b in zip(az,az[1:]))
            or track[-1].h >= track[-3].h):
        return
    return dict(t=end, availableAt=group['availableAt'], start=group['start'],
                side='near' if side > 0 else 'far', evidence='wide_return',
                azimuthDeg=math.degrees(az[-1]), approachTicks=len(fits),
                confidence='review', confirmed=False, scoreEligible=False)


def recover(optical, groups, occupied):
    with optical.open() as f:
        stream = dots(map(json.loads, f))
        history = deque()
        for g in groups:
            if g['start'] in occupied:
                continue
            for t, ready, p in stream:
                if p:
                    history.append(p)
                while history and history[0].t < t-.8:
                    history.popleft()
                if t >= g['end']:
                    if ready <= g['availableAt']:
                        choice = sweep(g, history)
                        if choice:
                            yield choice
                    break


def bound_stop(events, turns, motion, samples):
    """An isolated low turn can precede a pickup on the same half.

    Use a player stop only between an agreeing stereo floor turn and
    the last sighting. Preserve the last sighting, side and actual release.
    The turn detector has already checked for a return over its LOOK window.
    """
    from bisect import bisect_right
    stamps = [t for t, _ in samples]
    last = -math.inf
    for e in events:
        if e['evidence'] == 'low_after_return':
            ready, end = e['availableAt'], e['t']
            for q in reversed(turns):
                if (q['evidence'] != 'angular_floor_tail' or q['monoTarget']
                        or q['side'] != e['side'] or q['availableAt'] > ready
                        or not max(e['start'], end-REARM) <= q['t'] < end-LOOK):
                    continue
                lo, hi = bisect_right(stamps, q['t']), bisect_right(stamps, end)
                if any(side != e['half'] for _,side in samples[lo:hi]):
                    break
                peak = next((r for r in motion if q['t'] <= r['t'] <= q['t']+LOOK
                             and r['availableAt'] <= ready and r['t']-last >= REARM), None)
                if peak:
                    e = dict(e, t=peak['t'], lastSeen=end, floorTurn=q['t'],
                             clockEvidence='stereo_turn_then_stop')
                break
        yield e
        last = e['t']


def judge(optical, training, output):
    output.mkdir(parents=True, exist_ok=False)
    root = output/'previous'
    prior = play(optical, training, root)

    def read(name):
        with (root/(name+'.jsonl')).open() as stream:
            return list(map(json.loads, stream))
    groups = read('audit')
    base, rejected = read('geometry/events'), read('geometry/rejected')
    extras = list(recover(optical, groups, {e['start'] for e in base+rejected}))
    motion = read('motion')
    calls = list(combine(groups, base+extras, rejected, motion, prior['durationThrough']))
    with optical.open() as stream:
        next(stream)
        samples = [(frame['t'], ray['side']) for frame in map(json.loads, stream)
                   for ray in frame['candidates']]
    events = list(bound_stop(calls, read('geometry/turns'), motion, samples))
    if hashlib.sha256(optical.read_bytes()).hexdigest() != prior['opticalSha256']:
        raise ValueError('Input changed while reviewing the edges')
    display = Display(golden=True, change_ends=False)
    scores = [display.push(e['availableAt'], e['side']) for e in events]
    stats = dict(schema='quartet-edge-review-v1', simulated=rig_input.simulated(), scoreEligible=False,
                 events=len(events), calls=Counter(e['evidence'] for e in events),
                 opticalSha256=prior['opticalSha256'], previousSha256=prior['forecastSha256'],
                 edgeSha256=write(output/'edges.jsonl', extras),
                 beforeTimingSha256=write(output/'before-timing.jsonl', calls),
                 forecastSha256=write(output/'events.jsonl', events),
                 displaySha256=write(output/'score.jsonl', scores))
    (output/'summary.json').write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('optical','training','output'):
        cli.add_argument(key, type=Path)
    print(json.dumps(judge(**vars(cli.parse_args())), indent=2))
