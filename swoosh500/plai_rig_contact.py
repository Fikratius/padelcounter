"""Provisional fault hypotheses from the four optical cameras on the net.

Only the 'swoosh-rays-v1' stream is read. A projected contact is not an
observed impact. Wait for the judge's quiet interval before proposing it.
The CLI emits just the sparse hypotheses, not a complete point journal.
"""
import argparse
from collections import deque
import json
import math
from pathlib import Path

import numpy as np

from .plai_rig_judge import QUIET, dots, moving, turns

R = .0325
G = 9.81
DRAG = (.14, .22, .30)


def _fit(rows, rays, side, t, drag):
    """Fit one crossing in a frame pointing from striker toward receiver.

    Camera origins and bearings are in net-centred length/width/height.
    Convert them to width/longitudinal/height. An individual bearing removes
    two degrees of freedom. The time of flight and known gravity help resolve
    the remaining scale, including across gaps between opposite-facing views.
    """
    observations = [(row.t-t, q) for row in rows for q in rays.get(row.t, ())]
    if len(observations) < len(rows):
        return
    time = np.array([dt for dt, _ in observations])
    def xyz(key):
        return np.array([q[key] for _, q in observations])[:, [1, 0, 2]]*[1, side, 1]
    direction, origin = xyz('direction'), xyz('origin')
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    offset = -np.expm1(-drag*time)/drag
    origin[:, 2] += G*(time-offset)/drag
    proj = np.eye(3)-direction[:, :, None]*direction[:, None, :]
    matrix = np.concatenate((proj, offset[:, None, None]*proj), axis=2).reshape(-1, 6)
    rhs = (proj@origin[:, :, None]).ravel()
    # Reweight angular errors by fitted distance and clip isolated outliers.
    weight = np.ones(len(time))
    for _ in range(3):
        w = np.repeat(weight, 3)
        state, _, rank, _ = np.linalg.lstsq(matrix*w[:, None], rhs*w, rcond=None)
        if rank < 6:
            return
        vec = state[:3]+offset[:, None]*state[3:]-origin
        depth = np.sum(vec*direction, axis=1)
        if depth.min() <= .04:
            return
        error = np.linalg.norm(vec-depth[:, None]*direction, axis=1)/np.maximum(.8, depth)
        weight = np.minimum(1., .015/(error+1e-7))/np.maximum(.8, depth)
    if error.mean() <= .003 and error.max() <= .025:
        return state


def _first_wall(state, drag):
    """Return which wall is reached, elapsed time and height before any bounce."""
    if state is None:
        return
    x, y, z, vx, vy, vz = state
    if not (4 < vy < 32 and .2 < z < 5 and .15 <= y <= 7 and abs(x) < 5-R):
        return
    back = (10-R-y)/vy
    side = (5-R-math.copysign(1., vx)*x)/abs(vx) if abs(vx) > .01 else math.inf
    q = min(back, side)
    if q*drag >= 1:
        return
    dt = -math.log1p(-q*drag)/drag
    height = z+q*vz-G*(dt-q)/drag
    # With positive initial height, a negative projected clearance means
    # the simulated floor was necessarily reached before that wall.
    if .15 < dt <= .88 and .18 <= height < 3:
        return ('glass_before_floor' if back < side else 'side_before_floor', dt, float(height))


def _wall(previous, tail, rays, *, established=False):
    first = tail[0].t
    if (tail[-1].t-first > 1.5 or (not established and min(q.h for q in previous) > -.025) or
            not all(q.t in rays for q in tail)):
        return
    incoming = []
    for q in tail:
        if q.t-first > .60 or (incoming and q.t-incoming[-1].t > .14):
            break
        incoming.append(q)
    if len(incoming) < 4:
        return
    # Exclude the stroke and the prior floor dip from the incoming arc.
    outgoing = [q for q in previous if q.t > first-.7 and q.h > .10 and q.t in rays]
    for pre in (outgoing, [q for q in outgoing if q.h > .20], outgoing[-4:], outgoing[-2:]):
        arc = pre+incoming
        if len(pre) < 2 or arc[-1].t-arc[0].t < .38:
            continue
        contacts = [_first_wall(_fit(arc, rays, tail[0].side, first, k), k) for k in DRAG]
        if not all(contacts) or len({hit[0] for hit in contacts}) > 1:
            continue
        kind, dt, height = contacts[1]
        times = [h[1] for h in contacts]
        if max(times)-min(times) > .16:
            continue
        stamp = first+dt
        # A ball remains in view after a direct impact. Permit a longer
        # fade if the post-impact observations stay low on the receiving
        # half and the wall projection is stable across drag estimates.
        post = [q for q in tail if q.t > stamp+.15]
        fade = (len(post) >= 4 and max(q.h for q in post) < .16
                and max(times)-min(times) < .09 and height >= .45)
        if (not -.04 <= stamp-incoming[-1].t <= .62 or
                tail[-1].t-stamp > (.95 if fade else .65) or
                any(q.h < -.065 and q.t < stamp-.07 for q in tail)):
            continue
        return dict(t=stamp, evidence=kind, method='crossing_projection',
                    heightM=height, crossingTicks=len(arc), timeSpread=max(times)-min(times))


def _net(tail, crossed):
    """Look for a return arriving at tape level or below without clearance."""
    end, side = tail[-1].t, tail[0].side
    if len(tail) < 6 or end-tail[0].t < .40:
        return
    # After a smash the ball can return all the way to the net from the
    # glass. That is not evidence that the receiver struck the ball.
    if any(p.xyz and abs(p.xyz[1]-10) > 8.2 and end-p.t < 1.6 and
           (p.fit['travelSign'] == -side or
            (p.fit['velocity'] and side*p.fit['velocity'][1] < -3.5)) for p in tail):
        return
    proposals = []
    for p in tail:
        if (not p.fit or not p.fit['velocity'] or p.fit['travelSign'] != -side
                or p.t < end-.85):
            continue
        vx, vy, vz = p.fit['velocity']
        x, y, z = p.xyz
        if side*vy >= -3.5:
            continue
        dt = ((10+R*side)-y)/vy
        if not .01 < dt < .4:
            continue
        xc, zc = x+dt*vx, z+dt*vz-.5*G*dt*dt
        if not .04 < zc < .88 or not 0 < xc < 10:
            continue
        # Seeing a blocked serve alone cannot distinguish a first fault.
        pre = [q for q in tail if .15 < p.t-q.t < 1.6]
        if not pre or min(q.h for q in pre) > -.04:
            continue
        if not crossed and not any(q.fit and q.fit['travelSign'] == side for q in pre):
            continue
        stamp = p.t+dt
        if not end-.65 < stamp < end+.25:
            continue
        if any(q.xyz and abs(q.xyz[1]-10) > 1.7 and q.t > stamp+.05 for q in tail):
            continue
        proposals.append((stamp, zc, xc))
    if len(proposals) >= 2:
        m = np.median(proposals, axis=0)
        if np.all(np.max(abs(np.asarray(proposals)-m), axis=0) < [.09, .20, .50]):
            return dict(t=float(m[0]), evidence='uncleared_net', method='below_tape_projection',
                        heightM=float(m[1]), approachTicks=len(proposals))
    if not crossed:
        return
    # On an interrupted path the height of the lens bounds the distance
    # of a low rebound. Require a low netward approach on the same half.
    for p in tail:
        if p.h >= -.24 or end-p.t > .48:
            continue
        pre = [q for q in tail if .4 < p.t-q.t < 1.5]
        after = [q for q in tail if .04 <= q.t-p.t <= .24]
        if len(pre) < 4 or min(q.h for q in pre) > -.04 or len(after) < 2:
            continue
        if max(q.h for q in after) < p.h+.04:
            continue
        approach = [q for q in tail if .04 <= p.t-q.t <= .52]
        if not any((q.xyz and abs(q.xyz[1]-10) <= 1.5 and q.xyz[2] < .8) or
                   (q.h < -.1 and abs(q.direction[1]) > .55) for q in approach):
            continue
        bound = (.76-R)/-p.h*abs(p.direction[0])+.08
        if bound <= 1.5:
            return dict(t=p.t, evidence='uncleared_net', method='low_rebound_bound',
                        maxNetDistanceM=bound)


def _failed_return(tail):
    """Weaker cue: one floor dip on a return that never cleared the net.

    A missed earlier bounce or a missed glass rebound could also explain
    this path. Keep it distinct from two-floor and net contact evidence.
    """
    minima = turns(tail)
    if len(minima) != 1:
        return
    p = minima[0]
    end, side = tail[-1].t, p.side
    if (end-p.t > .6 or abs(p.xyz[1]-10) > 3.5 or
            any(q.xyz and abs(q.xyz[1]-10) > 7.5 and end-q.t <= 2 for q in tail)):
        return
    approach = [q for q in tail if 0 < p.t-q.t <= .4 and q.xyz and
                q.fit['velocity'] and side*q.fit['velocity'][1] < -2 and
                q.fit['velocity'][2] < -.5]
    rebound = [q for q in tail if 0 < q.t-p.t <= .25 and q.xyz and
              q.fit['velocity'] and side*q.fit['velocity'][1] < -1 and
              q.fit['velocity'][2] > .5]
    if (len(approach) < 3 or len(rebound) < 2 or
            p.t-approach[-1].t > .15 or rebound[0].t-p.t > .15 or
            side*(approach[0].xyz[1]-p.xyz[1]) < .6 or
            not any(q.xyz and q.fit['travelSign'] == side and
                    .25 < p.t-q.t <= 2. for q in tail) or
            any(q.xyz and side*(q.xyz[1]-p.xyz[1]) > .2 for q in tail if q.t > p.t)):
        return
    return dict(t=p.t, evidence='failed_return', method='netward_floor',
                heightM=p.xyz[2], approachTicks=len(approach), reboundTicks=len(rebound))


def contact(rows, ready, rays=None):
    """Apply after quiet time to the last two halves of one optical group.

    rows are the judge's Dot objects. rays maps optical seconds to the
    corresponding raw camera candidate list. It is needed for glass fits.
    """
    if not rows:
        return
    if (not math.isfinite(ready) or ready-rows[-1].t < QUIET-1e-8 or
            any(a.t >= b.t for a, b in zip(rows, rows[1:]))):
        raise ValueError('Expected a closed, chronological optical group')
    halves = []
    for q in rows:
        if not halves or halves[-1][-1].side != q.side:
            halves.append([])
        halves[-1].append(q)
    tail = halves[-1]
    result = _net(tail, len(halves) > 1)
    volley = False
    # A direct wall hit awards the receiving half, a blocked return the
    # opposite half. A crossing alone does not prove completion of a serve.
    if not result and len(halves) > 1 and rays:
        # A volley can leave a half without a prior low arc. Only consider
        # it in an established exchange with an earlier low observation.
        established = len(halves) >= 3 and any(q.h <= -.025 for run in halves[:-2] for q in run)
        result = _wall(halves[-2], tail, rays, established=established)
        volley = result and min(q.h for q in halves[-2]) > -.025
    if not result and len(halves) >= 3:
        result = _failed_return(tail)
    if result:
        failed = result['evidence'] == 'failed_return'
        winner = tail[0].side * (-1 if failed or result['evidence'] == 'uncleared_net' else 1)
        return dict(**result, start=rows[0].t, availableAt=ready, side='near' if winner < 0 else 'far',
                    confidence='review' if failed or volley else 'projection',
                    halves=len(halves), raysTicks=len(rows), confirmed=False, scoreEligible=False)


def detect(optical):
    """Single-pass CLI adapter. No player, score or match labels are accessed."""
    rays, history = {}, deque()

    def packets():
        with Path(optical).open() as source:
            yield json.loads(next(source))
            for packet in map(json.loads, source):
                t = packet['t']
                while history and t-history[0] > 6.:
                    del rays[history.popleft()]
                history.append(t)
                rays[t] = packet['candidates']
                yield packet

    rally, track = [], []
    for t, ready, p in dots(packets()):
        if track and (t-track[-1].t > .105 or (p and (track[-1].side != p.side or
                math.dist(track[-1].direction, p.direction) > .43))):
            if moving(track):
                rally.extend(track)
            track = []
        if rally and t-rally[-1].t >= QUIET and not track:
            event = contact(rally, ready, rays)
            if event:
                yield event
            rally = []
        if p:
            track.append(p)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('optical', type=Path)
    for item in detect(cli.parse_args().optical):
        print(json.dumps(item, allow_nan=False, separators=(',', ':')))
