"""Separate a last shot from a subsequent loose ball in the end view.

Apply to the provisional calls from plai_service or plai_from_video.
A motion segment broken by an abrupt pixel jump is not necessarily a rally
boundary. Require an independent geometric cue near the break. Preserve both
the original decision and its publication time for audit.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .plai_close import observations
from .plai_contacts import window
from .plai_from_video import digest
from .plai_interruptions import split_at_jump
from .plai_reaction import write
from .plai_terminal_review import checked


def net_end(path, later):
    if len(path) < 12:
        return
    t, x, y = path[-1]
    if not 325 < x < 635 or not 130 <= y <= 165:
        return
    prior = window(path, t-.66, t-.08)
    if len(prior) < 6 or np.max(abs(prior[-4:, 1]-x)) > 90:
        return
    far = np.count_nonzero(prior[:, 2] < 107) >= 4
    near = np.count_nonzero(prior[:, 2] > 178) >= 4
    if far == near:
        return
    # Reject a continuing shot with plausible motion across the gap.
    if len(later):
        dt = later[0, 0]-t
        if dt < .22 and np.linalg.norm(later[0, 1:]-[x, y]) < 48:
            # Weak rebound below the tape and a rolling ball on the floor
            # are also consistent with play stopping on the approach side.
            tail = window(later, t, t+.5)
            if (len(tail) < 6 or np.max(abs(tail[:, 2]-153)) > 15
                    or np.max(abs(tail[:, 1]-x)) > 27):
                return
    return t, 'near' if far else 'far', 'net_before_break'


def first_landing(path, later, contacts):
    if len(path) < 15 or not len(later):
        return
    t, x, y = path[-1]
    if later[0, 0]-t > .3 or np.linalg.norm(later[0, 1:]-[x, y]) < 110:
        return
    for b in reversed(contacts):
        if b['bounceSide'] != 'far' or not t-.33 <= b['t'] <= t:
            continue
        # The ball turned upward, followed by a jump to a distant near object.
        if (b['y'] > 85 and b['y']-y >= 12 and later[0, 2] > 180
                and np.max(path[:, 2]) > 150 and abs(x-b['x']) < 45):
            return b['t'], 'near', 'landing_before_break'


def near_edge(path, later, contacts):
    if len(path) < 10:
        return
    t, x, y = path[-1]
    # Full flight into the side glass with no intervening near bounce.
    if (abs(x-477) > 440 and y > 380 and np.min(path[:, 2]) < 110
            and not any(path[0, 0] <= b['t'] <= t+.1 and b['bounceSide'] == 'near'
                        for b in contacts)):
        return t, 'near', 'deep_edge_exit'
    # Fast lateral shot turns well outside the projected court. Require an
    # observed approach from the same half and motion back into the picture.
    if len(later) < 4 or y < 155 or abs(x-477)-(.91*y+31) < 60:
        return
    approach = window(path, t-.5, t)
    if (len(approach) < 8 or np.min(approach[:, 2]) < 150
            or abs(approach[0, 1]-477) > abs(x-477)-155):
        return
    if later[0, 0]-t < .2 and abs(later[3, 1]-477) < abs(x-477)-30:
        return t, 'far', 'side_exit_return'


def fence_check(path, t, contacts):
    """A projected sideline crossing alone does not settle a point."""
    # Veto a direct-glass interpretation on clear near-side floor contact
    # closely followed by motion towards the corner.
    for b in contacts:
        if not t < b['t'] < t+.6 or b['bounceSide'] == 'far':
            continue
        flight = window(path, t-.65, b['t'])
        if (len(flight) >= 4 and b['preVelocity'][1] > 6 and b['postVelocity'][1] < -1
                and b['impulse'] > 7 and abs(b['x']-477) > 175 and 175 < b['y'] < 320
                and abs(b['x']-477) <= 42+.94*b['y']):
            return b['t'], 'far', 'floor_before_glass'


def far_turn(path, t, contacts):
    """Near return meets the far side fence before an observed landing."""
    for run in split_at_jump(window(path, t-2., t+.5)):
        if len(run) < 8:
            continue
        ts, x, y = run.T
        outside = abs(x-477)-(.91*(y+.012*(x-477))+31)
        for i in np.flatnonzero((outside > -3) & (y <= 128) & (y > 75)):
            stamp = ts[i]
            earlier = window(path, stamp-1., stamp)
            if (len(earlier) < 12 or np.sum(earlier[:, 2] > 175) < 3
                    or any(stamp-.75 <= b['t'] <= stamp+.08 and b['bounceSide'] == 'far'
                           for b in contacts)):
                continue
            follow = window(path, stamp+.05, stamp+.4)
            if len(follow) < 5 or np.median(np.abs(follow[:, 1]-477)) > abs(x[i]-477)-20:
                continue
            if np.max(follow[:, 2]) > 147:
                continue
            # Require either a lateral reversal, or a brief discontinuity
            # followed by a return from the same side of the image.
            prior = window(path, stamp-.25, stamp)
            coming_out = len(prior) and abs(prior[0, 1]-477) < abs(x[i]-477)-10
            if coming_out or np.any(np.diff(earlier[-8:, 0]) > .12):
                return stamp, 'far', 'sidewall_before_floor'


def detect(event, track, contacts):
    t = event['t']
    # A supplied motion anchor can have been pulled forward by a spare ball.
    if event['evidence'] == 'possible_direct_fence' and event['side'] == 'near':
        veto = fence_check(track, t, contacts)
        if veto:
            return veto
    if event['evidence'] in ('motion', 'floor_hint') and event['side'] == 'near':
        wall = far_turn(track, t, contacts)
        if wall:
            return wall
    if event['evidence'] in ('mesh_stall', 'possible_second_bounce', 'possible_direct_fence'):
        return
    paths = split_at_jump(track)
    for index, path in enumerate(paths[:-1]):
        if len(path) < 10 or not t-4.6 < path[-1, 0] < t-.75:
            continue
        later = paths[index+1]
        cue = net_end(path, later) or near_edge(path, later, contacts)
        if cue is None and not any(t-1. <= b['t'] <= t+.25 and b['bounceSide'] == 'far'
                                   for b in contacts):
            cue = first_landing(path, later, contacts)
        if cue and cue[0] < t-1.:
            return cue


def separate(events, pixels, bounces):
    points = observations(pixels)
    if any(b.get('provenance') != 'source_floor_candidate' or b.get('scoreEligible') is not False
           or not 0 <= b['t'] <= b['availableAt'] for b in bounces):
        raise ValueError('Invalid contact observations')
    last = release = -1
    for event in events:
        t, at = event['t'], event['availableAt']
        if (event.get('scoreEligible') is not False or event['side'] not in ('near', 'far', None)
                or not 0 <= t <= at or not math.isfinite(at) or t <= last or at <= release):
            raise ValueError('Expected ordered provisional events')
        local = window(points, t-6., min(t+1., at-.4))
        contacts = [b for b in bounces if t-6. <= b['t'] <= t+1. and b['availableAt'] <= at]
        cue = detect(event, local, contacts)
        if cue and last < cue[0] <= at:
            stamp, winner, reason = cue
            event = dict(t=round(float(stamp), 6), availableAt=at, side=winner, evidence=reason,
                         previous=event, scoreEligible=False)
        last, release = event['t'], at
        yield event


def run(source, events, events_sha, out):
    meta = json.loads((source/'summary.json').read_text())
    if (meta['role'] != 'end_view_only' or meta['scoreEligible'] is not False
            or meta['audioUsed'] is not False or meta['physicalCapture'] is not False):
        raise ValueError('Expected a silent provisional end view')

    def load(name):
        return checked(source/name, meta['outputs'][name])

    result = list(separate(checked(events, events_sha), load('track.jsonl'), load('bounces.jsonl')))
    write(out, result)
    return dict(calls=len(result), revised=sum('previous' in e for e in result),
                scoreEligible=False, eventsSha256=digest(out))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['source', 'events', 'events_sha', 'out']:
        parser.add_argument(key, type=str if key == 'events_sha' else Path)
    print(json.dumps(run(**vars(parser.parse_args()))))
