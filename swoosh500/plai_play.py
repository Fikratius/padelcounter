"""Causal end-view experiment for serves, broken flights and ball collection.

Only use the masked visual tracks and shirt colours. No display pixels, rally
times, player names or reference winners. The cone of possible 3D paths is
not identified by a single 2D flight. All proposed calls are for review.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .plai_close import QUIET, REARM, FPS, assess, motion, observations
from .plai_contacts import revise, window
from .plai_dead_ball import separate
from .plai_formation import Detector, LOOK, HZ
from .plai_from_video import DELAY, digest
from .plai_pair_score import orientation, score, describe
from .plai_reaction import write
from .plai_service import select
from .plai_terminal_review import checked

# A candidate centre is published twelve frames late. The net check
# needs 0.85 s of following images, including any brief track loss.
LAG = 12 / FPS
TAIL = .85
EXTRA = 1.50


def settled(track, t):
    """Find a directed approach followed by a ball settling near the mesh."""
    before = window(track, t-.68, t-.035)
    after = window(track, t, t+TAIL)
    if len(before) < 8 or len(after) < 7:
        return
    x, y = after[0, 1:]
    if abs(x-477) > 169 or not 124 <= y <= 156:
        return
    prior = before[np.abs(before[:, 1]-x) < 145]
    if len(prior) < 7 or t-prior[-1, 0] > .15:
        return
    near = np.sum(prior[:, 2] > 178) >= 3
    far = np.sum(prior[:, 2] < 107) >= 4
    if far == near:
        return
    # A steep descent can disappear against the tape, then reappear as
    # a slowly rolling ball. Do not fill the unseen part of the path.
    close = after[(np.abs(after[:, 1]-x) <= 50) &
                  (after[:, 2] >= 121) & (after[:, 2] <= 179)]
    if len(close) < 7 or close[-1, 0]-t < .42:
        return
    obscured = np.max(np.diff(close[:, 0])) > .25
    if obscured:
        if (not far or np.min(np.diff(prior[-5:, 2])) <= 0
                or np.max(np.diff(close[:, 0])) > .46):
            return
        regained = window(close, t+.30, t+TAIL)
        if (len(regained) < 8 or np.max(np.abs(regained[:, 2]-150)) > 9
                or np.max(np.abs(regained[:, 1]-x)) > 18):
            return
    if not np.any((close[:, 2] > 142) & (close[:, 2] < 159)):
        return
    hold = window(after, t, t+.55)
    if np.max(np.abs(hold[:, 1]-x)) > 55:
        return
    if far:
        if (np.count_nonzero(hold[:, 2] > 160) > int(obscured)
                or np.min(hold[:, 2]) < 115 or np.max(prior[-4:, 2]) > 147):
            return
    elif (np.max(hold[:, 2]) > 185 or np.min(hold[:, 2]) < 117
          or np.min(prior[-4:, 2]) < 113):
        return
    slow = window(close, t+.21, t+TAIL)
    if len(slow) >= 4 and np.ptp(slow[:, 2]) <= 27:
        return 'near' if far else 'far'


def net_end(track, start, end, ready):
    """Consider a late short return even when the main motion trace ended early."""
    cutoff = ready-LAG-TAIL
    points = window(track, max(start, end-3.5), cutoff)
    for t, x, y in points:
        if 124 <= y <= 156:
            winner = settled(track, t)
            if winner:
                return float(t), winner, 'mesh_settled'


def tape_recoil(track, start, end, ready):
    """A far return turns sharply upward at tape height on the same side."""
    for t, x, y in window(track, max(start, end-4.5), min(end-.8, ready-LAG-1.)):
        if abs(x-477) > 165 or not 126 < y < 147:
            continue
        prior = window(track, t-.34, t-.05)
        up = window(track, t+.02, t+.43)
        if (len(prior) < 5 or len(up) < 6 or np.max(prior[:, 2]) > 126
                or np.min(prior[:, 2]) > 99 or np.max(up[:, 2]) > 130
                or np.min(up[:, 2]) > 70 or np.max(abs(up[:, 1]-x)) > 55):
            continue
        if np.count_nonzero(window(track, t, t+1.)[:, 2] > 160) == 0:
            return float(t), 'near', 'possible_tape_recoil'


def rear_return(track, hits, start, end):
    """Two low contacts on the near side with a passage along the back edge."""
    for p, q in zip(hits, hits[1:]):
        if (p['bounceSide'] != 'near' or q['bounceSide'] != 'near'
                or not max(start, end-5.5) < p['t'] < q['t'] < end-.8
                or not .5 < q['t']-p['t'] < 1.5 or p['y'] >= 320 or q['y'] <= 340):
            continue
        path = window(track, p['t'], q['t'])
        if len(path) >= 10 and path[:, 2].min() > 174 and path[:, 2].max() >= 500:
            return q['t'], 'far', 'possible_rear_double'


def wrong_box(serve, hits, end):
    """The first receiving-side contact lies on the same side as the server."""
    if not serve or serve['confidence'] != 'high' or not serve['imageSide']:
        return False
    near = serve['half'] == 'near'
    start = serve['launch']['t']
    for hit in hits:
        if (not start < hit['t'] < min(start+1.4, end+.1)
                or not hit['bounceSide'] or hit['bounceSide'] == serve['half']):
            continue
        sign = 1 if serve['imageSide'] == 'right' else -1
        return (hit['x']-477)*sign > (9 if near else 14)
    return False


def repeat(previous, serve):
    if not previous or not serve or not previous.get('serveSide'):
        return False
    return (previous['server'] == serve['server'] and previous['half'] == serve['half']
            and previous['serveSide'] == serve['serveSide']
            and 2.5 < serve['t']-previous['t'] <= 20.)


def raw_groups(moving, finish):
    """Defer the cooldown until after classifying a potential fault or feed."""
    for part in np.split(moving, 1+np.flatnonzero(np.diff(moving[:, 0]) > QUIET)):
        if len(part) < 5 or part[-1, 0]+DELAY > finish:
            continue
        yield part


def play(pixels, floor, scans, frames):
    track = observations(pixels)
    moving = motion(track)
    finish = (frames-1)/FPS
    if ((pixels and pixels[-1]['readyFrame'] >= frames) or frames < 1
            or any(v.get('scoreEligible') is not False for v in scans)):
        raise ValueError('Bad source or formation')
    groups = list(raw_groups(moving, finish))
    anchors = []
    for g in groups:
        t = float(g[-1, 0])
        if len(g) >= 12 and t-g[0, 0] >= .6:
            anchors.append(assess(t, track, moving, floor, .5, t+DELAY))
    checked_calls = list(select(revise(anchors, pixels, floor), pixels, floor))
    accepted = [event for event, why in checked_calls if not why]
    revised = {round((e['availableAt']-DELAY)*FPS): e
               for e in separate(accepted, pixels, floor)}
    rejected = {round((e['availableAt']-DELAY)*FPS): why
                for e, why in checked_calls if why}
    launches = {round(s['t']*FPS): s for s in scans if s['server']}
    last = published = -float('inf')
    pending = None
    for part in groups:
        start, end = map(float, part[[0, -1], 0])
        key = round(end*FPS)
        base = revised.get(key)
        reason = rejected.get(key, 'short_motion') if not base else None
        # Allow the next complete jersey tick. Do not shorten the window
        # or invent a closing event if the recording ends mid-decision.
        ready = max(end+DELAY, start+LOOK+1/HZ)
        if len(window(track, end+.5, end+1.75)) < 5:
            ready += EXTRA
        if ready > finish:
            continue
        ready = round(ready, 6)
        serve = launches.get(round(start*FPS))
        if serve and serve['availableAt'] > ready:
            serve = None
        hits = [b for b in floor if start-1. < b['t'] <= end+.5 and b['availableAt'] <= ready]
        second = repeat(pending, serve)
        crossed = wrong_box(serve, hits, end) and end-start < 5.
        cue = net_end(track, start, end, ready)
        y = part[:, 2]
        halves = y[(y > 176) | (y < 108)] > 150
        turns = int(np.count_nonzero(halves[1:] != halves[:-1]))
        hits_net = (serve and cue and cue[1] != serve['half']
                    and 0 <= cue[0]-serve['launch']['t'] < 1.1)
        if crossed or hits_net:
            if second:
                winner = 'far' if serve['half'] == 'near' else 'near'
                cue = (cue[0] if cue and not crossed else end, winner, 'possible_double_fault')
                reason = None
            else:
                reason = 'possible_first_fault'
        elif base and not serve and turns <= 1 and end-start < 3 and not cue:
            reason = 'possible_feed'
        elif base and cue is None and base['evidence'] == 'motion':
            cue = rear_return(track, hits, start, end) or tape_recoil(track, start, end, ready)
        if reason is None and end-last < REARM:
            reason = 'cooldown'
        if serve:
            pending = (serve if reason in ('possible_first_fault', 'possible_service_fault')
                       and not second else None)
        row = dict(start=round(start, 6), end=round(end, 6), availableAt=ready,
                   server=serve['server'] if serve else None, repeated=second,
                   reason=reason, scoreEligible=False)
        if reason:
            yield row, None
            continue
        if cue:
            stamp, side, evidence = cue
            event = dict(t=round(stamp, 6), side=side, evidence=evidence,
                         availableAt=ready, scoreEligible=False, previous=base)
        else:
            event = dict(base, availableAt=ready)
        if not last < event['t'] <= ready or ready <= published:
            raise ValueError('Overlapping calls')
        pending = None
        last, published = end, ready
        yield row, event


def run(source, shirts, shirts_sha, out):
    meta = json.loads((source/'summary.json').read_text())
    if (meta['role'] != 'end_view_only' or meta['audioUsed'] is not False
            or meta['scoreEligible'] is not False or meta['physicalCapture'] is not False):
        raise ValueError('Only silent provisional end view is supported')
    pixels = checked(source/'track.jsonl', meta['outputs']['track.jsonl'])
    floor = checked(source/'bounces.jsonl', meta['outputs']['bounces.jsonl'])
    jerseys = checked(shirts, shirts_sha)
    if len(jerseys) != (meta['frames']+4)//5:
        raise ValueError('Shirt and track clocks differ')
    scans = list(Detector(jerseys, pixels).scan())
    audit = list(play(pixels, floor, scans, meta['frames']))
    events = [e for _, e in audit if e]
    order = list(orientation(jerseys))
    pairs = list(score(events, order))
    report = describe(order, pairs)
    report.update(schema='plai-play-v1', sourceSummary=digest(source/'summary.json'),
                  shirtsSha256=shirts_sha, serves=Counter(s['confidence'] for s in scans),
                  withheld=Counter(r['reason'] for r, e in audit if not e), outputs={})
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in [('serves', scans), ('audit', [r for r, _ in audit]),
                       ('events', events), ('pairs', pairs)]:
        path = out/(name+'.jsonl')
        write(path, rows)
        report['outputs'][path.name] = digest(path)
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'shirts', 'shirts_sha', 'out'):
        parser.add_argument(key, type=str if key == 'shirts_sha' else Path)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
