"""Provisional court-side calls from the four-camera optical stream.

The single input is produced by plai_rig_pixels or plai_luma merge. Referee
labels and reconstructed ball positions are deliberately outside this API.
A profile of an exchange is not a certified observation of the final bounce.
"""
import argparse
from collections import Counter, deque
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from . import rig_input
from .plai_display import Display
from .plai_rig_bounce import detect as bounces
from .plai_rig_contact import contact
from .plai_rig_faults import review
from .plai_rig_judge import QUIET, REARM, decide, dots, moving, write


def describe(rows, ready, rays=None):
    # A late, isolated high reflection after a low finish can move the
    # apparent end by seconds. Keep the original publication deadline.
    for i in range(len(rows)-1, 5, -1):
        if rows[-1].t-rows[i].t > .45:
            break
        after = rows[i:]
        gap = rows[i].t-rows[i-1].t
        low = min(q.h for q in rows[i-6:i])
        # A short series of rays from a slowly moving object above the
        # tape does not restart play following the disappearance of a low
        # ball. Require a discontinuity and weak or flat range evidence.
        reflection = (gap > .60 and low < -.04 and median(q.h for q in after) > .14
                      and (sum(bool(q.xyz) for q in after) < 2
                           and max(q.h for q in after)-min(q.h for q in after) < .10
                           or len(after) <= 4 or not any(q.stereo for q in after)))
        spurious = (gap > .20 and low < -.30 and rows[i-1].side != rows[i].side
                    and len(after) <= 3 and min(q.h for q in after) > .05)
        if reflection or spurious:
            rows = rows[:i]
            break
    last = rows[-1]
    item = decide(rows, ready)
    tail = []
    for q in reversed(rows):
        if q.side != last.side or (tail and tail[-1].t-q.t > .32):
            break
        tail.append(q)
    recent = tail[:4]
    height = median(q.h for q in recent)
    end = last.t
    depth = [q for q in tail if q.fit and end-q.t <= .32]
    item.update(end=end, half=last.side, tailTicks=len(tail),
                height=height, lowest=min(p.h for p in tail),
                toward=sum(q.fit['travelSign'] == -last.side for q in depth),
                span=max(q.h for q in rows)-min(q.h for q in rows))
    # A single low transfer can be a serve touching the tape. No automatic
    # point in this case unless there is evidence of a subsequent shot.
    receiving = [p for p in rows if p.side == last.side]
    item['weakServe'] = (item['halves'] == 2 and end-receiving[0].t <= 1.35
                         and max(q.h for q in receiving) < .17)
    item['terminalDrop'] = max(q.h for q in tail)-height
    item['impact'] = contact(rows, ready, rays) if rays is not None else None
    return item


def settled(rows, elapsed):
    """A gap after a low ball is less likely to be a lob crossing the net."""
    if elapsed >= QUIET:
        return True
    if elapsed < 1.2 or len(rows) < 14:
        return False
    last = rows[-1]
    if max(q.h for q in rows[-3:]) < .065 and any(
            p.h < -.05 for p in rows[-16:]):
        return True
    return elapsed >= 1.65 and last.h < .32


def groups(stream, rays=None):
    """Keep a separate publication delay so the closing tick is always real."""
    rows, track, pending = [], [], deque()
    for t, ready, p in stream:
        if track and (t-track[-1].t > .105 or (p and (track[-1].side != p.side or
                math.dist(track[-1].direction, p.direction) > .43))):
            if moving(track):
                rows.extend(track)
            track = []
        if rows and not track and settled(rows, t-rows[-1].t):
            pending.append(rows)
            rows = []
        while pending and t-pending[0][-1].t >= QUIET:
            yield describe(pending.popleft(), ready, rays)
        if p:
            track.append(p)


def proposal(group, impacts, turns):
    """Resolve competing signals as of the quiet-interval deadline."""
    deadline = group['availableAt']
    end = group['end']
    hit = next((h for h in impacts if h['start'] == group['start']
                and h['availableAt'] <= deadline), None)
    arc = next((b for b in reversed(turns) if b['availableAt'] <= deadline
                and group['start'] <= b['t'] <= end+.3 and
                end-b['t'] <= (1.65 if b['firstTurn'] is not None else 1.05)), None)
    if group['evidence'] == 'possible_first_fault':
        return None
    if hit and hit['evidence'] in ('glass_before_floor', 'side_before_floor', 'uncleared_net'):
        return hit
    if group['weakServe'] or (group['halves'] == 1 and group['lowest'] < -.35):
        return None
    if arc and arc['evidence'] == 'angular_double_bounce':
        return dict(arc, start=group['start'], availableAt=deadline)
    if hit:
        return hit
    if group['evidence'] == 'two_floor_turns':
        return group
    if arc:
        stamp = end if group['evidence'] == 'low_after_return' else arc['t']
        return dict(arc, t=stamp, floorTurn=arc['t'], start=group['start'], availableAt=deadline)
    if group['side']:
        return group
    if (group['halves'] < 2 or group['serve'] and group['halves'] < 3
            or group['raysTicks'] < 12 or end-group['start'] < .85 or group['span'] < .11):
        return None
    # Short gaps at the end of a transfer can hide the actual floor contact.
    # Do not promote these to a measured bounce or use the players as a vote.
    if group['height'] > .14 or group['toward'] >= 2 and group['height'] > .02:
        # An incomplete but visibly descending shot can still resolve a
        # side. Never call this a glass, net or two-bounce observation.
        if (group['terminalDrop'] < .075 and group['lowest'] > -.045
                or group['raysTicks'] < 24 or group['height'] > .48):
            return None
    side = 'far' if group['half'] < 0 else 'near'
    return dict(group, side=side, evidence='lost_flight', confidence='review')


def judge(optical, output):
    output.mkdir(parents=True, exist_ok=False)
    until = 0.

    rays, history = {}, deque()

    def packets():
        with optical.open() as f:
            yield json.loads(next(f))
            for packet in map(json.loads, f):
                stamp = packet['t']
                while history and stamp-history[0] > 6:
                    del rays[history.popleft()]
                rays[stamp] = packet['candidates']
                history.append(stamp)
                yield packet

    def stream():
        nonlocal until
        for t, ready, p in dots(packets()):
            until = ready
            yield t, ready, p
    audit = list(groups(stream(), rays))
    turns = list(bounces(optical))
    hits = [a['impact'] for a in audit if a['impact']]
    choices = []
    for item in audit:
        candidate = proposal(item, hits, turns)
        if candidate:
            choices.append(dict(candidate, confirmed=False, scoreEligible=False))
    calls, scores, rejected = [], [], []
    display = Display(golden=True, change_ends=False)
    for event, reason in review(optical, choices):
        if calls and event['t']-calls[-1]['t'] < REARM:
            reason = reason or 'rearm'
        if reason:
            rejected.append(dict(event, reason=reason))
            continue
        if event['availableAt'] > until:
            raise ValueError('Decision after the input ended')
        calls.append(event)
        scores.append(display.push(event['availableAt'], event['side']))
    stats = dict(schema='quartet-provisional-v2', simulated=rig_input.simulated(), scoreEligible=False,
                 durationThrough=until, events=len(calls),
                 calls=Counter(e['evidence'] for e in calls),
                 vetoes=Counter(e['reason'] for e in rejected),
                 opticalSha256=hashlib.sha256(optical.read_bytes()).hexdigest(),
                 auditSha256=write(output/'audit.jsonl', audit),
                 contactsSha256=write(output/'contacts.jsonl', hits),
                 turnsSha256=write(output/'turns.jsonl', turns),
                 rejectedSha256=write(output/'rejected.jsonl', rejected),
                 forecastSha256=write(output/'events.jsonl', calls),
                 displaySha256=write(output/'score.jsonl', scores))
    (output/'summary.json').write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('optical', type=Path)
    cli.add_argument('output', type=Path)
    print(json.dumps(judge(**vars(cli.parse_args())), indent=2))
