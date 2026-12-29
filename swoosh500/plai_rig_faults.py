"""Optical context veto for ambiguous service attempts on the net rig.

An isolated pair of apparent contacts can be a service drop and a dead ball,
or the bounce after a let. A ball rolling away from the tape with no prior
exchange can also mimic a failed return. Neither case establishes a point.
Retain a diagnostic reason, never fabricate a second fault or a service count.

Use eligible(optical, events) for a subset of the input decisions, preserving
their times, order and evidence. The filter reads only camera measurements
captured before each event and released by its publication time.
"""
import argparse
from bisect import bisect_left, bisect_right
import json
import math
from pathlib import Path

from . import rig_input
from .plai_rig_bounce import HEIGHT, flight, sample, turn
from .plai_rig_judge import HEADER
from .plai_ray_range import RangeTracker

NET = {'uncleared_net', 'net_approach'}
TAIL = {'low_after_return', 'angular_floor_tail'}


def _measurements(path):
    check = RangeTracker()
    with Path(path).open() as stream:
        head = json.loads(next(stream))
        if (set(head) != HEADER or head['schema'] != 'swoosh-rays-v1'
                or not rig_input.valid_clock(head) or head['mountSide'] != 1
                or head['fps'] not in (30, 50) or not math.isfinite(head['start'])
                or head['start'] < 0):
            raise ValueError('Expected the four-lens clock')
        previous = -math.inf
        for i, row in enumerate(map(json.loads, stream)):
            t, ready, rays = row['t'], row['readyAt'], row['candidates']
            if (set(row)-{'t', 'readyAt', 'players', 'candidates'}
                    or not abs(t-head['start']-i/head['fps']) < 1e-6
                    or not max(t, previous) <= ready <= t+.361):
                raise ValueError('Inconsistent camera packet')
            previous = ready
            check._check(rays, t, ready)
            if any(r['camera'] not in (str(r['side'])+':0', str(r['side'])+':1')
                   or rig_input.height_error(r['origin'][2])
                   or not abs(math.hypot(*r['direction'])-1) < .001 for r in rays):
                raise ValueError('Unexpected camera geometry')
            q = sample(t, rays)
            if q is not None:
                yield q, ready


def _exchange(rows, side, anchor):
    """A visible opposing shot, or earlier flight before a one-sided gap."""
    pre = [p for p in rows if .05 < anchor-p.t < 2.65]
    opposing = [p for p in pre if p.side != side]
    own = [p for p in pre if p.side == side and p.t < anchor-.6]
    return flight(opposing) or flight(own, strict=True)


def _drop(rows, side, end):
    """Look for a nearly stationary service bounce behind the service line."""
    same = [p for p in rows if p.side == side]
    for p in same:
        if not .32 <= end-p.t <= 1.55 or not -.115 < p.slope < -.055:
            continue
        depth = HEIGHT*math.cos(p.azimuth)/-p.slope
        if not 6.65 <= depth <= 11 or not turn(p, same):
            continue
        around = [q for q in same if abs(q.t-p.t) < .14]
        if (len(around) >= 5 and
                max(q.azimuth for q in around)-min(q.azimuth for q in around) < .055
                and not _exchange(rows, side, p.t)):
            return True
    return False


def _near_tape(p):
    # When looking down, even a ball at floor height is at most this far.
    return p.slope < -.15 and HEIGHT*math.cos(p.azimuth)/-p.slope+.08 < 3.


def veto(event, rows):
    """Return a reason for abstaining, not a categorical service ruling."""
    t = event['t']
    kind = event.get('evidence')
    side = -1 if event['side'] == 'far' else 1  # half on which the ball died
    if kind == 'angular_double_bounce':
        first = event.get('firstTurn')
        if (type(first) not in (int, float) or not .30 <= t-first <= 1.45
                or not _exchange(rows, side, first)):
            return 'unresolved_service_pair'
    elif kind in NET or kind in TAIL:
        if _drop(rows, side, t):
            return 'service_drop_without_exchange'
        low = [p for p in rows if t-.55 <= p.t <= t and p.side == side and _near_tape(p)]
        if len(low) < 5 or low[-1].t-low[0].t < .23:
            return
        # A single high glint on the opposite half cannot establish a return.
        across = [p for p in rows if p.side != side and t-3.5 <= p.t < low[0].t]
        own = [p for p in rows if p.side == side and t-3.5 <= p.t < low[0].t-.3]
        if (not (len(across) >= 5 and flight(across))
                and not flight([p for p in own if p.slope > .10])):
            return 'isolated_ball_at_net'


def review(optical: Path, events):
    """Evaluate each event against an independent bounded history."""
    observed = list(_measurements(optical))
    times = [q.t for q, _ in observed]
    for e in events:
        if (e.get('scoreEligible') is not False or e.get('side') not in ('near', 'far')
                or type(e.get('t')) not in (int, float)
                or type(e.get('availableAt')) not in (int, float)
                or not 0 <= e['t'] <= e['availableAt'] < math.inf):
            raise ValueError('Expected provisional optical events')
        a, b = bisect_left(times, e['t']-4.5), bisect_right(times, e['t'])
        rows = [q for q, ready in observed[a:b] if ready <= e['availableAt']]
        yield e, veto(e, rows)


def eligible(optical: Path, events: list[dict]) -> list[dict]:
    return [e for e, reason in review(optical, events) if reason is None]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('optical', type=Path)
    parser.add_argument('events', type=Path)
    args = parser.parse_args()
    with args.events.open() as source:
        for item in eligible(args.optical, list(map(json.loads, source))):
            print(json.dumps(item, allow_nan=False))
