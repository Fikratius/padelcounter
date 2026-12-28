"""Review provisional *end-view* decisions at track interruptions.

Works on plai_from_video output only. Keep the original decisions and
timestamps available for comparison. A second ball, the fence, or a lob
can move the last observed pixel far from where active play ended.
All detectors use the recording's fixed 960 x 540 geometry and 30 Hz clock.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .plai_close import observations, motion, QUIET
from .plai_contacts import window
from .plai_from_video import digest, ledger, DELAY
from .plai_reaction import write
from .plai_terminal_review import checked


def split_at_jump(a):
    """Break on impossible speed or at least three consecutive misses."""
    dt, dx, dy = np.diff(a, axis=0).T
    discontinuity = (dt > .11) | (np.hypot(dx, dy) > 55 * 30 * dt)
    return np.split(a, 1 + np.flatnonzero(discontinuity))


def net_stop(a, end):
    """The track stops in the net before switching to a distant object."""
    for run in split_at_jump(a):
        if len(run) < 8 or run[-1, 0] > end + .45:
            continue
        t, x, y = run[-1]
        if abs(x - 477) > 161 or not 138 <= y <= 158:
            continue
        prev = window(run, t - .6, t - .12)
        if len(prev) < 5 or np.min(abs(prev[:, 1] - x)) > 50:
            continue
        # Require approach to the mesh and loss of speed before disappearing.
        speed = np.linalg.norm(np.diff(run[-4:, 1:], axis=0), axis=1)
        if np.median(speed) > 5 or np.max(speed) > 10:
            continue
        if np.sum(prev[:, 2] < 111) >= 4 and np.max(prev[:, 2]) < 155:
            return t, 'near', 'interrupted_net'
        if np.sum(prev[:, 2] > 182) >= 4 and np.min(prev[:, 2]) > 133:
            return t, 'far', 'interrupted_net'


def side_fence(a, end, impacts):
    """A near-to-far drive bends inward outside the projected far court."""
    t, x, y = a.T
    distance = abs(x - 477) - (.91 * (y + .012 * (x - 477)) + 31)
    for i in np.flatnonzero((distance > 8) & (y < 125) & (t <= end + .2)):
        stamp = t[i]
        before = window(a, stamp - 1., stamp)
        tail = window(a, stamp, stamp + .42)
        if len(before) < 12 or len(tail) < 6 or np.sum(before[:, 2] > 180) < 3:
            continue
        # Crossing a side line in projection is also possible on a lob.
        # Require movement back in from the edge and no preceding landing.
        if (np.min(tail[:, 2]) < 63 or np.max(tail[:, 2]) > 142
                or abs(tail[-1, 1]-477) > abs(x[i]-477)-20
                or np.max(np.linalg.norm(np.diff(tail[:, 1:], axis=0), axis=1)) > 17):
            continue
        if any(stamp - .7 < b['t'] < stamp + .12 and b['bounceSide'] == 'far'
               for b in impacts):
            continue
        if np.sum((t > stamp) & (y > 180)) < 4:
            return stamp, 'far', 'far_fence_risk'


def rising_exit(a, end):
    """Steep outbound near-side kick after an overhead on the opposite half."""
    # At the edge even two misses can hide a switch to a spare ball.
    segments = [s for r in split_at_jump(a) for s in
                np.split(r, 1 + np.flatnonzero(np.diff(r[:, 0]) > .075))]
    for run in segments:
        if len(run) < 6 or not end - .45 <= run[-1, 0] <= end + .2:
            continue
        t, x, y = run.T
        for i in np.flatnonzero((y > 165) & (y < 265) & (t >= end - .7)):
            if (len(t)-i < 6 or y[-1] > 105 or y[i]-y[-1] < 65 or
                    abs(x[-1]-477) < 130 or abs(x[-1]-477) < abs(x[i]-477)+35):
                continue
            if np.max(np.diff(y[i:]) / (np.diff(t[i:])*30)) > -5:
                continue
            approach = window(a, t[i]-.65, t[i]-.09)
            if len(approach) >= 5 and np.median(approach[:, 2]) < 105:
                return t[i], 'far', 'rising_exit'


def late_floor(a, end, impacts):
    # A slow drop shot can outlive the last high-speed displacement.
    for b in impacts:
        if not end+.35 < b['t'] <= end+1. or not b['bounceSide']:
            continue
        after = split_at_jump(window(a, b['t'], b['t']+.4))[0]
        if len(after) < 6:
            continue
        if b['bounceSide'] == 'far' and np.max(after[:, 2]) < 142:
            return b['t'], 'near', 'slow_landing'
        if b['bounceSide'] == 'near' and np.min(after[:, 2]) > 170:
            return b['t'], 'far', 'slow_landing'


def revise(events, pixels, floor):
    a = observations(pixels)
    if any(b.get('scoreEligible') is not False or b.get('provenance') != 'source_floor_candidate'
           or not 0 <= b['t'] <= b['availableAt'] for b in floor):
        raise ValueError('Invalid floor source')
    previous = published = -np.inf
    for event in events:
        end, ready = event['t'], event['availableAt']
        if (event.get('scoreEligible') is not False or not 0 <= end <= ready-2.29
                or not np.isfinite(ready) or ready <= published or end <= previous
                or not np.isfinite(event['margin'])):
            raise ValueError('Invalid delayed decision')
        # The actual MP4 tracker lag is 12 frames. No image whose
        # availability exceeds the existing deadline may change this call.
        local = window(a, end-3.3, min(end+1.5, ready-.4))
        hits = [b for b in floor if end-3.3 <= b['t'] <= end+1.
                and b['availableAt'] <= ready]
        suggestion = None
        if event['evidence'] in ('motion', 'floor_hint', 'same_half_pair'):
            suggestion = (rising_exit(local, end) or side_fence(local, end, hits)
                          or net_stop(local, end))
            if suggestion is None and abs(event['margin']) < .7:
                suggestion = late_floor(local, end, hits)
        if suggestion and previous < suggestion[0] <= ready:
            when, side, why = suggestion
            # Preserve the original uncalibrated vote only as provenance.
            event = dict(event, t=round(float(when), 6), side=side, evidence=why,
                         original=event, margin=None)
        previous, published = event['t'], ready
        yield event


def weak_exchange(moving, event):
    """Flag short one-way movement as ambiguous, including possible aces.

    This filter cannot reliably determine service order. Record all rejected
    hypotheses separately to make lost rallies visible in the evaluation.
    """
    t = event['availableAt'] - DELAY
    last = window(moving, t-15., t+1e-5)
    if len(last) == 0:
        return 'no_motion'
    part = np.split(last, 1+np.flatnonzero(np.diff(last[:, 0]) > QUIET))[-1]
    y = part[:, 2]
    sides = y[(y > 176) | (y < 108)] > 150
    if len(part) < 24 or min(np.sum(y > 176), np.sum(y < 108)) < 3:
        return 'insufficient_flight'
    if np.count_nonzero(sides[1:] != sides[:-1]) < 2 and t-part[0, 0] < 2.5:
        return 'short_one_way'


def run(source, out, sustained=False):
    report = json.loads((source/'summary.json').read_text())
    if (report['role'] != 'end_view_only' or report['scoreEligible'] is not False
            or report['audioUsed'] is not False):
        raise ValueError('Only provisional silent video replays are supported')

    def read(name):
        return checked(source/name, report['outputs'][name])

    pixels = read('track.jsonl')
    moving = motion(observations(pixels))
    decisions, rejected = [], []
    for event in revise(read('events.jsonl'), pixels, read('bounces.jsonl')):
        reason = weak_exchange(moving, event) if sustained else None
        if reason:
            rejected.append(dict(event, reason=reason))
        else:
            decisions.append(event)
    states = list(ledger(decisions))
    out.mkdir(exist_ok=False, parents=True)
    hashes = {}
    for name, rows in [('events.jsonl', decisions), ('ledger.jsonl', states), ('rejected.jsonl', rejected)]:
        write(out/name, rows)
        hashes[name] = digest(out/name)
    summary = dict(scoreEligible=False, scoreCertified=False, role='end_view_only',
                   sourceSummary=digest(source/'summary.json'), outputs=hashes,
                   sustained=sustained, withheld=len(rejected),
                   calls=len(states), revised=sum('original' in r for r in decisions),
                   last=states[-1]['provisional'] if states else None)
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--sustained', action='store_true')
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
