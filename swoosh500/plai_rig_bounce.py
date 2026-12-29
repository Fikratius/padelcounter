"""Estimate low contacts directly from net camera bearings, including mono.

A downward ray may intersect the ball-centre floor plane. This yields a
conditional distance scale, never an observed depth. Test for a local reversal
in elevation and plausible apparent vertical speeds on both sides. A second
reversal must be consistent with the intervening gravity arc. The weaker
single-contact signal requires a visible exchange and subsequent quiet.

This is an experimental channel. No service decision, score, original scene,
or labels enter the estimator. All events remain provisional. Times are in
the stream's clock, with a bounded wait after the candidate. Never flush EOF.
"""
import argparse
from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import median

from . import rig_input
from .plai_ray_range import RangeTracker
from .plai_rig_judge import HEADER

HEIGHT = .76 - .0325  # Camera centre minus ball radius, metres.
HISTORY = 4.
LOOK = 1.7
WINDOW = .19
EPS = 1e-7


@dataclass(frozen=True)
class Sample:
    t: float
    side: int
    slope: float
    azimuth: float
    ids: tuple


@dataclass(frozen=True)
class Turn:
    point: Sample
    down: float
    up: float


def sample(t, rays):
    """One bearing per tick. Do not average conflicting camera observations."""
    if (len(rays) not in (1, 2) or len({r['side'] for r in rays}) != 1
            or len({r['camera'] for r in rays}) != len(rays)):
        return
    if len(rays) == 2 and math.dist(rays[0]['direction'], rays[1]['direction']) > .19:
        return
    side = rays[0]['side']
    d = [sum(col) for col in zip(*(r['direction'] for r in rays))]
    if d[0]*side <= 0:
        return
    return Sample(t, side, d[2]/math.hypot(*d[:2]), math.atan2(d[1], d[0]*side),
                  tuple(x['observationId'] for x in rays))


def turn(q, rows):
    """Require both sides of a measured turn. A missing frame is never a turn."""
    if not -.75 <= q.slope <= -.048:
        return
    local = [r for r in rows if abs(r.t-q.t) <= WINDOW and r.side == q.side
             and abs(r.azimuth-q.azimuth) < .06+2.6*abs(r.t-q.t)]
    if any(r.slope < q.slope and abs(r.t-q.t) < .095 for r in local):
        return
    before = [r for r in local if q.t-r.t > .025]
    after = [r for r in local if r.t-q.t > .025]
    if min(len(before), len(after)) < 2 or max(q.t-before[-1].t, after[0].t-q.t) > .135:
        return
    scale = HEIGHT/-q.slope
    # At an assumed floor contact the projected ray must land near the court.
    # Allow for frame sampling, since a measured minimum can be above the floor.
    if abs(scale*math.sin(q.azimuth)) > 6.5 or scale*math.cos(q.azimuth) > 13:
        return

    def speed(points):
        return median((r.slope-q.slope)*scale/abs(r.t-q.t) for r in points)
    down, up = speed(before), speed(after)
    if down < 1.1 or up < .65 or max(down, up) > 22 or up > down*2.1:
        return
    return Turn(q, down, up)


def flight(rows, *, strict=False):
    """Exclude slow horizontal highlights such as moving heads and tape."""
    if len(rows) < 3:
        return False
    for a, b, c in zip(rows, rows[1:], rows[2:]):
        v = (b.slope-a.slope)/(b.t-a.t)
        w = (c.slope-b.slope)/(c.t-b.t)
        if (max(c.t-b.t, b.t-a.t) < .11 and abs(c.slope-a.slope) > .035
                and min(abs(v), abs(w)) > .22 and .16 < v/w < 6
                and abs(c.azimuth-a.azimuth) < .095+3.5*(c.t-a.t)):
            if not strict or len(b.ids) > 1 or abs(c.slope-a.slope) > .085:
                return True
            adjacent = [q.slope for q in rows if abs(q.t-b.t) <= .12
                        and abs(q.azimuth-b.azimuth) < .22]
            if max(adjacent)-min(adjacent) > .13:
                return True
    return False


def pair(a, b, rows):
    start, end = a.point, b.point
    dt = end.t-start.t
    if start.side != end.side or not .30 <= dt <= 1.45:
        return False
    # Soft check of the speed needed to return to the floor after dt.
    # Vertical ray motion includes a radial component and wall losses.
    expected = 9.81*dt/2
    if min(a.up, b.down) < expected*.32 or max(a.up, b.down) > expected*2.25:
        return False
    middle = [p for p in rows if start.t < p.t < end.t]
    if flight([p for p in middle if p.side != end.side]):
        return False
    # For a tall, uninterrupted rebound an observed apex cannot lie below both
    # minima. Short gaps, net occlusion or back-glass rebounds are permitted.
    arc = [p for p in middle if p.side == end.side]
    if not arc or max(p.slope for p in arc) <= max(start.slope, end.slope)+.01:
        return False
    # For short rebounds the gravity apex should remain below camera level.
    # A high return or a near-net crossing is incompatible with that arc.
    if 9.81*dt*dt/8 < HEIGHT-.08 and max(p.slope for p in arc) > .065:
        return False
    if max(p.slope for p in arc) > .8:
        return False
    return True


def single(b, rows):
    """A low terminal turn after a visible exchange is weaker than a pair."""
    q = b.point
    if b.up > b.down*1.22:
        return False
    before = [r for r in rows if r.t < q.t]
    if not before or q.t-before[0].t < 1.35:
        return False
    # Require both the opposite half and an arrival from above on this half.
    away = [r for r in before if r.side != q.side and q.t-r.t < 2.65]
    here = [r for r in before if r.side == q.side and q.t-r.t < 1.6]
    if not flight(away) or not flight(here) or max(p.slope for p in here) < .08:
        return False
    # Reject a hit that rises up again as the player returns the ball.
    post = [r for r in rows if r.side == q.side and .03 < r.t-q.t <= .45]
    return (len(post) >= 3 and post[-1].t-q.t >= .11
            and median(r.slope for r in post[-3:]) < .035)


def decision(b, turns, rows, ready):
    q = b.point
    later = [r for r in rows if r.t > q.t]
    if (flight([r for r in later if r.side != q.side], strict=True) or
            flight([r for r in later if r.side == q.side and r.slope > .10], strict=True)):
        return
    prev = [a for a in turns if .30 <= q.t-a.point.t <= 1.45]
    first = next((a for a in reversed(prev) if pair(a, b, rows)), None)
    if not first:
        if (any(a.point.side == q.side and a.point.t-q.t >= .30 for a in turns)
                or not single(b, rows)):
            return
    return dict(t=q.t, availableAt=ready, side='near' if q.side > 0 else 'far',
                evidence='angular_double_bounce' if first else 'angular_floor_tail',
                firstTurn=first.point.t if first else None, turnIds=q.ids,
                monoTarget=len(q.ids) == 1, scoreEligible=False, confirmed=False)


def forecast(packets):
    """Wait LOOK seconds of real packets. Never use time beyond publication."""
    it = iter(packets)
    header = next(it, None)
    if (not isinstance(header, dict) or set(header) != HEADER or
            header['schema'] != 'swoosh-rays-v1' or not rig_input.valid_clock(header)
            or header['mountSide'] != 1 or header['fps'] not in (30, 50)
            or not math.isfinite(header['start']) or header['start'] < 0):
        raise ValueError('Expected four-lens net clock')
    check = RangeTracker()
    rows, pending, turns, previous = deque(), deque(), deque(), deque()
    last = published = -math.inf
    for i, p in enumerate(it):
        t, ready, rays = p['t'], p['readyAt'], p['candidates']
        if (set(p)-{'t', 'readyAt', 'candidates', 'players'}
                or not abs(t-header['start']-i/header['fps']) < EPS
                or not max(t, last) <= ready <= t+.361):
            raise ValueError('Invalid optical clock or fields')
        last = ready
        check._check(rays, t, ready)
        for r in rays:
            s = r['side']
            if (r['camera'] not in (f'{s}:0', f'{s}:1') or rig_input.height_error(r['origin'][2])
                    or not abs(math.hypot(*r['direction'])-1) < .001):
                raise ValueError('Incompatible optical bearing')
        q = sample(t, rays)
        if q is not None:
            rows.append(q)
            if -.75 <= q.slope <= -.048:
                pending.append(q)
        while pending and pending[0].t <= t-WINDOW+EPS:
            hit = turn(pending.popleft(), rows)
            if hit:
                turns.append(hit)
        while turns and turns[0].point.t <= t-LOOK+EPS:
            b = turns.popleft()
            # Reuse previously released turns only as possible first contacts.
            if b.point.t-published >= 3.:
                e = decision(b, list(previous)+list(turns), rows, ready)
                if e:
                    published = b.point.t
                    yield e
            previous.append(b)
        while rows and t-rows[0].t > HISTORY+LOOK:
            rows.popleft()
        while previous and t-previous[0].point.t > LOOK+1.5:
            previous.popleft()


def detect(optical: Path):
    with optical.open() as src:
        yield from forecast(map(json.loads, src))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('optical', type=Path)
    for result in detect(parser.parse_args().optical):
        print(json.dumps(result, allow_nan=False))
