"""Experimental point calls from the net rig's four-lens sensor stream.

No source scene, original camera, score, episode boundaries or result labels.
Positive court length points away from the near pair. A missing ball alone
cannot establish a hit, a second bounce, or a change of ends. Times are
source seconds on the packet clock, not CPU processing durations.
"""
import argparse
from collections import Counter, deque
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from . import rig_input
from .plai_display import Display
from .plai_ray_range import RangeTracker

QUIET = 2.2
REARM = 4.
HEADER = {'schema', 'matchId', 'clockId', 'fps', 'mountSide', 'firstServerSide',
          'nearTeam', 'start', 'format', 'setsToWin'}


@dataclass(frozen=True)
class Dot:
    t: float
    side: int
    direction: tuple
    stereo: bool
    fit: dict | None

    @property
    def h(self):
        return self.direction[2]

    @property
    def xyz(self):
        return self.fit['xyz'] if self.fit else None


def dots(packets):
    """Pair a raw optical tick with its delayed, optional range hypothesis."""
    h = next(packets)
    if (set(h) != HEADER or h['schema'] != 'swoosh-rays-v1' or h['mountSide'] != 1 or
            not rig_input.valid_clock(h) or h['fps'] not in (30, 50) or
            not math.isfinite(h['start']) or h['start'] < 0):
        raise ValueError('Expected net rig replay')
    fps = h['fps']
    pending, fits, tracker = deque(), {}, RangeTracker()
    for i, packet in enumerate(packets):
        t, ready, rays = packet['t'], packet['readyAt'], packet['candidates']
        if (set(packet)-{'t', 'readyAt', 'candidates', 'players'} or
                abs(t-h['start']-i/fps) > 1e-6 or not t <= ready <= t+.361):
            raise ValueError('Invalid source clock or extra packet data')
        for r in rays:
            side, cam = r['side'], r['camera']
            if cam not in (f'{side}:0', f'{side}:1') or side*r['direction'][0] <= 0:
                raise ValueError('Incompatible lens')
        for q in tracker.push(packet):
            fits[q['t']] = q
        pending.append(packet)
        while pending and pending[0]['t'] <= t-.12+1e-8:
            frame = pending.popleft()
            stamp = frame['t']
            fit = fits.pop(stamp, None)
            rays = frame['candidates']
            sample = None
            # Conflicting halves or unresolved simultaneous balls break a track.
            if rays and len({r['side'] for r in rays}) == 1 and len({r['camera'] for r in rays}) == len(rays):
                direction = tuple(sum(a)/len(a) for a in zip(*(r['direction'] for r in rays)))
                sample = Dot(stamp, rays[0]['side'], direction, len(rays) == 2, fit)
            yield stamp, ready, sample


def moving(track):
    if len(track) < 3 or track[-1].t-track[0].t < .039:
        return False
    # Avoid tracking a slowly rolling spare, even when both lenses agree.
    heights = [q.h for q in track]
    xyz = [q.xyz for q in track if q.xyz]
    # An unpaired highlight moving with a player's upper body can persist
    # throughout the changeover. Require a vertical arc or a low glint.
    if (not xyz and not any(p.stereo for p in track)
            and max(heights)-min(heights) < (.13 if min(heights) >= -.04 else .022)):
        return False
    if xyz and max(p[2] for p in xyz) < .14 and max(heights) < -.045:
        return False
    return any(math.dist(a.direction, b.direction) >= .009 for a, b in zip(track, track[2:]))


def turns(rows):
    """Conservative two-sided floor minima, in court metres, on one half."""
    seen = [p for p in rows if p.xyz]
    found = []
    for i, q in enumerate(seen):
        if q.xyz[2] > .2:
            continue
        before = [a for a in seen[max(0, i-8):i] if .04-1e-7 <= q.t-a.t <= .19]
        after = [a for a in seen[i+1:i+9] if .04-1e-7 <= a.t-q.t <= .19]
        if not before or not after:
            continue
        if (min(a.xyz[2] for a in before+after) < q.xyz[2]-.03 or
                min(max(a.xyz[2] for a in s) for s in (before, after)) < q.xyz[2]+.09):
            continue
        if not found or q.t-found[-1].t >= .27:
            found.append(q)
        elif q.xyz[2] < found[-1].xyz[2]:
            found[-1] = q
    return found


def double(rows):
    minima = turns(rows)
    for a, b in zip(minima, minima[1:]):
        middle = [r for r in rows if a.t <= r.t <= b.t]
        if (not .27 <= b.t-a.t <= 1.45 or b.t < rows[-1].t-.6 or
                max(v.t-u.t for u, v in zip(middle, middle[1:])) > .145 or
                any(p.side != a.side for p in middle)):
            continue
        # An elevated hit back toward the net invalidates a two-bounce chain.
        if any(r.xyz and r.xyz[2] > .38 and r.fit['travelSign'] == -r.side and
               not any(q.xyz and abs(q.xyz[1]-10) > 8.8 and q.t <= r.t
                       for q in middle) for r in middle):
            continue
        if max(r.xyz[2] for r in middle if r.xyz) >= .25:
            return b


def launch(rows):
    """Low approach from behind the service line into the opposite box."""
    prefix = [r for r in rows if r.xyz and r.t-rows[0].t <= 1.4]
    for i, p in enumerate(prefix):
        if abs(p.xyz[1]-10) <= 6.95 or p.xyz[2] > 1.15:
            continue
        for q in prefix[i+1:]:
            dt = q.t-p.t
            if .06 <= dt <= .55 and (p.xyz[1]-q.xyz[1])*p.side > 4*dt:
                return p


def decide(rows, ready):
    runs = []
    for p in rows:
        if not runs or runs[-1][-1].side != p.side:
            runs.append([])
        runs[-1].append(p)
    tail = runs[-1]
    start, end = rows[0], rows[-1]
    serve = launch(runs[0])
    last = double(tail)
    latest = [p for p in tail if p.xyz and end.t-p.t <= .34]
    # A failed approach which dies below tape on the striker's half.
    into_net = any(abs(r.xyz[1]-10) < .9 and r.xyz[2] < .88 for r in latest)
    toward = [r for r in latest if r.fit['travelSign'] == -end.side]
    net = into_net and len(toward) >= 2
    t = last.t if last else end.t
    winner = -end.side
    evidence = None
    if len(runs) == 1 and serve:
        evidence = 'possible_first_fault' if net else 'unresolved_serve'
    elif len(runs) == 1 and not last:
        evidence = 'isolated_flight'
    elif len(runs) == 2 and serve:
        landing = next(iter(turns(tail)), None)
        if landing and (abs(landing.xyz[1]-10) > 7.13 or
                        (serve.xyz[0]-5)*(landing.xyz[0]-5) > .15):
            evidence = 'possible_first_fault'
        elif not last and not net:
            evidence = 'unresolved_serve'
    if not evidence:
        if last:
            evidence = 'two_floor_turns'
        elif net:
            evidence = 'net_approach'
        elif end.t-start.t < 1.1 or len(rows) < 10:
            evidence = 'short_transfer'
        elif median(q.h for q in tail[-3:]) > .14:
            evidence = 'lost_high'
        elif (len(toward) >= 2 and not any(p.xyz[2] <= .3 for p in latest)
              and not (len(runs) >= 3 and end.h < -.04 and len(turns(tail)) >= 2)):
            evidence = 'lost_return'
        elif len(runs) >= 3 and any(q.h < -.035 for q in tail):
            evidence = 'low_after_return'
        else:
            evidence = 'incomplete'
    side = ('near' if winner == -1 else 'far') if evidence in (
        'two_floor_turns', 'net_approach', 'low_after_return') else None
    return dict(t=t, availableAt=ready, side=side, evidence=evidence, start=start.t,
                halves=len(runs), raysTicks=len(rows), depthTicks=sum(bool(p.fit) for p in rows),
                serve=bool(serve), scoreEligible=False)


def clusters(stream):
    """Only a completed quiet interval can close a rally. Never flush at EOF."""
    rally, track = [], []
    for t, ready, p in stream:
        if track and (t-track[-1].t > .105 or (p and (track[-1].side != p.side or
                math.dist(track[-1].direction, p.direction) > .43))):
            if moving(track):
                rally.extend(track)
            track = []
        if rally and t-rally[-1].t >= QUIET and not track:
            yield decide(rally, ready)
            rally = []
        if p:
            track.append(p)


def fuse(audit, reactions, until):
    """Use reaction peaks only for incomplete, visually supported exchanges.

    Grouping can finish before a reaction becomes available. A fixed publication
    deadline prevents a peak in the future from altering an earlier decision.
    """
    last = pending_until = -math.inf
    for item in audit:
        t, side = item['t'], item['side']
        call = dict(item)
        if reactions is not None and not side and item['evidence'] in ('isolated_flight', 'incomplete', 'lost_return',
                                              'lost_high', 'short_transfer'):
            deadline = max(item['availableAt'], t+6.8)
            pending_until = deadline
            if deadline > until:
                break
            peaks = [q for q in reactions if -.9 <= q['t']-t <= 2.25 and
                     q['availableAt'] <= deadline and q['side']]
            if len(peaks) == 1 and item['raysTicks'] >= 6:
                q = peaks[0]
                call.update(t=q['t'], availableAt=deadline, side=q['side'],
                            nearProbability=q['nearProbability'], evidence='motion_and_flight')
        if call['side'] and call['t']-last >= REARM:
            last = call['t']
            yield dict(call, availableAt=max(pending_until, call['availableAt']))


def write(path, rows):
    with path.open('x') as dest:
        for row in rows:
            print(json.dumps(row, allow_nan=False, separators=(',', ':')), file=dest)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def judge(optical, out, training=None, pts=0.):
    if not math.isfinite(pts) or not 0 <= pts < .1:
        raise ValueError('Invalid sub-frame source clock origin')
    out.mkdir(parents=True, exist_ok=False)
    until = 0.

    def stream():
        nonlocal until
        with optical.open() as src:
            for t, ready, dot in dots(map(json.loads, src)):
                until = ready
                yield t, ready, dot
    audit = list(clusters(stream()))
    reactions = None
    if training is not None:
        from .plai_rig_reaction import peaks
        reactions = list(peaks(training, optical))
    events, scores = [], []
    display = Display(golden=True, change_ends=False)
    last = -1
    for e in fuse(audit, reactions, until):
        # The previous unresolved interval may delay publication of a later call.
        ready = max(last+.000001, e['availableAt']+pts)
        if ready > until+pts:
            break
        last = ready
        events.append(dict(e, availableAt=ready, t=e['t']+pts, start=e['start']+pts))
        scores.append(display.push(ready, e['side']))
    stats = dict(schema='quartet-provisional-v1', simulated=rig_input.simulated(), scoreEligible=False,
                 sourceClockOffset=pts, durationThrough=until+pts, events=len(events),
                 calls=Counter(r['evidence'] for r in events),
                 decisions=Counter(r['evidence'] for r in audit),
                 opticalSha256=hashlib.sha256(optical.read_bytes()).hexdigest(),
                 reactionsSha256=write(out/'reactions.jsonl', reactions or []),
                 auditSha256=write(out/'audit.jsonl', audit),
                 forecastSha256=write(out/'events.jsonl', events),
                 displaySha256=write(out/'score.jsonl', scores))
    (out/'summary.json').write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('optical', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--training', type=Path)
    cli.add_argument('--pts', type=float, default=0., help='First source PTS if replay clock starts at zero')
    print(json.dumps(judge(**vars(cli.parse_args())), indent=2))
