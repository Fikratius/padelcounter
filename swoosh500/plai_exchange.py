"""Check provisional end-view calls against the last exchange of the active ball.

Replay using only masked spots and shirt observations. Preserve the original
ruling, record every change, and abstain on isolated transfers. These are
single-camera hypotheses, never authorised points.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import plai_continuity
from .plai_close import observations, motion
from .plai_contacts import window
from .plai_from_video import digest
from .plai_pair_score import orientation, score, describe
from .plai_reaction import write
from .plai_rear_gap import audit as rear_gaps
from .plai_terminal_review import checked


def late_touch(event, end, track, hits):
    """A short shot can land after the fast-motion detector goes quiet."""
    if event['evidence'] != 'motion' or abs(event['margin']) >= .45:
        return
    ready = event['availableAt']
    for b in hits:
        side = b['bounceSide']
        if (not end+.03 < b['t'] <= end+.9 or side != event['side']
                or b['t']+1.35 > ready or b['preVelocity'][1] <= 1
                or b['postVelocity'][1] >= 0):
            continue
        pre = window(track, end-.6, b['t'])
        post = window(track, b['t'], b['t']+.95)
        if len(pre) < 8 or len(post) < 10 or np.min(post[:, 0]) > b['t']+.12:
            continue
        if (side == 'far' and pre[:, 2].max() > 151 and post[:, 2].max() < 146
                and 92 < b['y'] < 137 and abs(b['x']-477) > 50):
            return b['t'], 'near', 'late_short_landing'
        if (side == 'near' and pre[:, 2].min() < 127 and post[:, 2].min() > 162
                and 170 < b['y'] < 338 and abs(b['x']-477) > 80):
            return b['t'], 'far', 'late_short_landing'


def rear_floor(event, end, track, hits, gaps):
    """Veto a projected fence exit when a second floor impact is more likely.

    Require an earlier floor cue, descent into the gap, a stable order across
    calibration trials and continued near-side motion. Only measured positions
    enter the track. Stamp the last visible point before loss, not a simulated
    impact. Reject late model evidence, allowing two frames to close a window.
    """
    if event['evidence'] not in ('possible_direct_fence', 'motion'):
        return
    ready = event['availableAt']
    for g in gaps:
        if (g.get('status') != 'hypothesis' or g.get('order') != 'floor_then_glass'
                or g['evidenceReadyFrame']+2 > ready*30):
            continue
        loss, back = g['exitFrame']/30, g['returnFrame']/30
        if not end-1.65 < loss < end+.2 or back+.95+.4 > ready:
            continue
        tail = window(track, back, back+.95)
        if len(tail) < 10 or tail[:, 2].min() < 200:
            continue
        prior = [b for b in hits if b['bounceSide'] == 'near' and .38 < loss-b['t'] < 1.25
                 and b['preVelocity'][1] >= 6 and 175 < b['y'] < 410]
        if not prior:
            continue
        path = window(track, prior[-1]['t'], loss+.01)
        if (len(path) >= 10 and np.min(path[:, 2]) > 165
                and np.max(np.diff(path[:, 0])) < .14
                and np.min(np.diff(path[:, 2])) > -10):
            return round(loss, 6), 'far', 'likely_second_floor_before_glass'


def switched_ball(serve, event, end, track, hits):
    """Guard against an apparent return that teleports across the net.

    Restrict to a diagonal serve, two separate receiving-side floor cues and
    a hard identity switch to a near-side spot. Do not infer a double bounce
    from a gap by itself.
    """
    if (event['evidence'] != 'floor_hint' or event['side'] != 'far'
            or serve['half'] != 'near' or not serve['imageSide']):
        return
    start = serve['launch']['t']
    for p, q in zip(hits, hits[1:]):
        if (not start+.25 < p['t'] < start+1.4 or not .4 < q['t']-p['t'] < 1.4
                or p['bounceSide'] != 'far' or q['bounceSide'] != 'far'
                or not 94 < p['y'] < 140 or not end-2. < q['t'] < end
                or (p['x']-477)*(1 if serve['imageSide'] == 'left' else -1) <= 12):
            continue
        flight = window(track, p['t'], q['t'])
        tail = window(track, q['t'], end+.1)
        if len(flight) < 12 or len(tail) < 6 or flight[:, 2].max() > 145:
            continue
        for i, (dt, dx, dy) in enumerate(np.diff(tail, axis=0)):
            if (dt < .05 and dy > 160 and tail[i, 2] < 110 and i >= 3
                    and tail[:i+1, 2].max() < 125):
                return q['t'], 'near', 'unreturned_before_spare'


def adjust(group, event, serves, track, moving, hits, gaps):
    start, end, ready = group['start'], group['end'], group['availableAt']
    if ready < end+1.55 or event['availableAt'] != ready or event['scoreEligible'] is not False:
        raise ValueError('Invalid decision time or status')
    launches = [s for s in serves if start-.85 <= s['launch']['t'] <= min(start+5., event['t'])
                and s['availableAt'] <= ready]
    contacts = [b for b in hits if start-.5 <= b['t'] <= end+1.2 and b['availableAt'] <= ready]
    if not launches and not group['server'] and end-start < 5.:
        z = window(moving, start-.001, end+.001)[:, 2]
        halves = z[(z > 184) | (z < 103)] > 155
        if np.count_nonzero(np.diff(halves)) <= 1:
            return None, 'isolated_transfer'
    if launches:
        first = launches[0]
        if (event['evidence'] == 'mesh_settled' and not group['repeated']
                and event['side'] != first['half']
                and 0 < event['t']-first['launch']['t'] < 1.1):
            return None, 'likely_first_net_fault'
    signal = rear_floor(event, end, track, contacts, gaps) or late_touch(event, end, track, contacts)
    if not signal and launches:
        signal = switched_ball(launches[0], event, end, track, contacts)
    if not signal:
        return event, None
    t, side, evidence = signal
    if t < start or t > ready or (launches and t <= launches[0]['launch']['t']):
        return event, None
    return dict(t=t, side=side, evidence=evidence, previous=event, availableAt=ready,
                scoreEligible=False), evidence


def run(source, shirts, shirts_sha, out):
    out.mkdir(parents=True, exist_ok=False)
    base = out/'original'
    meta = plai_continuity.run(source, shirts, shirts_sha, base)
    summary = json.loads((source/'summary.json').read_text())
    if digest(source/'summary.json') != meta['sourceSummary']:
        raise ValueError('Changed input')
    rows = checked(source/'track.jsonl', summary['outputs']['track.jsonl'])
    hits = checked(source/'bounces.jsonl', summary['outputs']['bounces.jsonl'])
    track = observations(rows)
    moving = motion(track)
    gaps = rear_gaps(rows)
    serves = checked(base/'serves.jsonl', meta['outputs']['serves.jsonl'])
    calls = checked(base/'events.jsonl', meta['outputs']['events.jsonl'])
    groups = checked(base/'audit.jsonl', meta['outputs']['audit.jsonl'])
    decisions = {g['availableAt']: g for g in groups if not g['reason']}
    changes, events = [], []
    for call in calls:
        group = decisions[call['availableAt']]
        revised, reason = adjust(group, call, serves, track, moving, hits, gaps['events'])
        if reason:
            changes.append(dict(reason=reason, before=call, after=revised, scoreEligible=False))
        if revised:
            events.append(revised)
    order = list(orientation(checked(shirts, shirts_sha)))
    pairs = list(score(events, order))
    report = describe(order, pairs)
    report.update(schema='plai-play-v1', method='exchange-v1', sourceSummary=meta['sourceSummary'],
                  shirtsSha256=shirts_sha, baseSummary=digest(base/'summary.json'),
                  changes=Counter(c['reason'] for c in changes), outputs={})
    for name, data in [('serves', serves), ('events', events), ('pairs', pairs), ('changes', changes)]:
        path = out/(name+'.jsonl')
        write(path, data)
        report['outputs'][path.name] = digest(path)
    (out/'summary.json').write_text(json.dumps(report, allow_nan=False, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'shirts', 'shirts_sha', 'out'):
        parser.add_argument(key, type=str if key == 'shirts_sha' else Path)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
