"""Blind offline search for far-end service attempts with fixed PadelVic geometry.

Inputs are time-ordered detections, never point intervals, outcomes or score text.
The stereo reconstruction uses the Panasonic image too. Projection agreement is
a consistency check, not an independent sensor or a ball identity certificate.
"""
import argparse
import gzip
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def window(rows, left, right):
    lo = rows[:, 0].searchsorted(left - 1e-8)
    hi = rows[:, 0].searchsorted(right + 1e-8, side='right')
    return rows[lo:hi]


def groups(rows, gap):
    if len(rows):
        yield from np.split(rows, np.flatnonzero(np.diff(rows[:, 0]) > gap + 1e-8) + 1)


def observations(path, start, end, mono):
    if path.suffix == '.npy':
        data = np.load(path, allow_pickle=False)
    else:
        samples = []
        with gzip.open(path, 'rt') as stream:
            for row in map(json.loads, stream):
                t = row['t']
                if t < start:
                    continue
                if t >= end:
                    break
                if mono:
                    if row['ball']:
                        samples.append([t, *row['ball'][0][:2], row['trackId']])
                else:
                    point = (row['modes']['rate-aware']['source'] or {}).get('p')
                    if point:
                        samples.append([t, *point['xyz']])
        data = np.asarray(samples, dtype=float).reshape(-1, 4)
    if data.ndim != 2 or data.shape[1] != 4 or not np.isfinite(data).all() or np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError('Expected ordered rows of [t,x,y,z] or [t,u,v,trackId]')
    return data[(data[:, 0] >= start) & (data[:, 0] < end)]


def positions(players, start, end):
    rows = []
    with players.open() as stream:
        for record in map(json.loads, stream):
            if not start <= record['t'] < end:
                continue
            # Reject tall duplicate boxes spanning the wall and the floor.
            # Do not impute a missing far-side player from an earlier frame.
            people = []
            for p in sorted(record['players'], key=lambda p: -p.get('score', 1)):
                x, y = p['xy']
                h = p['box'][3]
                if not 0 <= x <= 10 or not 0 <= y <= 20 or not 35 < h < (165 if y > 10 else 265):
                    continue
                if all(np.hypot(x - u, y - v) > .6 for u, v in people):
                    people.append((x, y))
            rows.append((record['t'], people))
    if not rows or rows[0][0] > start + .11 or rows[-1][0] < end - .11:
        raise ValueError('Player stream does not cover the requested interval')
    if np.any(np.diff([r[0] for r in rows]) <= 0):
        raise ValueError('Player timestamps must be strictly ordered')
    return rows


def associate(xyz, mono, camera):
    # Return measured 3D rows augmented with a matching image track ID and
    # pixel residual. Refuse to join simultaneous but unrelated balls.
    if not len(xyz) or not len(mono):
        return np.empty((0, 6))
    uv = cv.projectPoints(xyz[:, 1:].copy(), camera['r'], camera['t'], camera['K'], camera['D'])[0][:, 0]
    ix = np.minimum(np.searchsorted(mono[:, 0], xyz[:, 0] - 1e-6), len(mono) - 1)
    delta = np.linalg.norm(uv - mono[ix, 1:3], axis=1)
    use = (np.abs(xyz[:, 0] - mono[ix, 0]) < 1e-6) & (delta <= 10)
    return np.column_stack((xyz[use], mono[ix[use], 3], delta[use]))


def setup(players, t, x):
    # The target does not have to stand exactly on a service line.
    servers, receive, paired, partner = [], 0, 0, 0
    for stamp, people in players:
        if not t - 1.2 <= stamp <= t + .25:
            continue
        back = [(u, v) for u, v in people if v >= 16.5 and abs(u - x) <= 1.6]
        if back:
            servers.append(min(back, key=lambda p: abs(p[0] - x)))
        near = [u for u, v in people if v < 3.8]
        receive += bool(near)
        paired += bool(near and min(near) < 5 < max(near))
        partner += any(10.5 < v < 16.5 and abs(u - x) > 1 for u, v in people)
    return dict(serverSamples=len(servers), serverXY=np.round(np.median(servers, axis=0), 2).tolist() if servers else None,
                receiverSamples=receive, pairedReceiverSamples=paired, advancedPartnerSamples=partner)


def launch_time(pixels, seed):
    # Fit a change of lateral speed with a curved outgoing image path.
    # This is an approximate departure timestamp, not racket contact.
    w = window(pixels, seed - .35, seed + .42)
    candidates = []
    # Allow a missing frame at contact. Both the pre-hit bounce and the
    # outgoing flight have curved vertical projections. Constraining the
    # former to constant vertical velocity biases contact toward the apex.
    for t in seed + np.arange(-10, 11) / 50:
        dt = w[:, 0] - t
        if min(sum(dt <= 0), sum(dt > 0)) < 5:
            continue
        before, after = np.minimum(0, dt), np.maximum(0, dt)
        a = np.column_stack((np.ones(len(w)), before, after, after**2))
        b = np.column_stack((a, before**2))
        du = a @ np.linalg.lstsq(a, w[:, 1], rcond=None)[0] - w[:, 1]
        dv = b @ np.linalg.lstsq(b, w[:, 2], rcond=None)[0] - w[:, 2]
        candidates.append((np.mean(du**2 + np.minimum(dv**2, 10)), t))
    return float(min(candidates)[1] if candidates else seed)


def find_serves(joined, mono, players):
    # A low rear-court ball alone could be a return, a pick-up or a toss.
    # Require server/receiver formation plus a continuous outward image arc
    # and additional measured positions on the other half of the court.
    low = joined[(joined[:, 2] >= 16) & (joined[:, 3] < 1.5)]
    proposals, inspected = [], 0
    for cluster in groups(low, .3):
        if len(cluster) < 4:
            continue
        inspected += 1
        t, track = cluster[-1, [0, 4]]
        seed = window(cluster[cluster[:, 4] == track], t - .35, t)
        if len(seed) < 3:
            continue
        x, y, z = np.median(seed[:, 1:4], axis=0)
        formation = setup(players, t, x)
        if formation['serverSamples'] < 3 or formation['receiverSamples'] < 4:
            continue
        arrival = window(joined, t + .3, t + 1.4)
        arrival = arrival[(arrival[:, 4] == track) & (arrival[:, 2] < 9)]
        if len(arrival) < 4:
            continue
        arc = window(mono, t - .4, arrival[-1, 0])
        arc = arc[arc[:, 3] == track]
        if len(arc) < 15 or np.max(np.diff(arc[:, 0])) > .24:
            continue
        departure = launch_time(arc, t)
        if departure >= arrival[0, 0] or np.ptp(arc[:, 2]) < 100:
            continue
        origin_x = formation['serverXY'][0]
        target = np.median(arrival[:, 1:3], axis=0)
        speed = (y - target[1]) / (np.median(arrival[:, 0]) - departure)
        if not 6 <= speed <= 35 or (origin_x-5) * (target[0]-5) > 0:
            continue
        proposals.append(dict(id='serve-' + str(len(proposals)+1), t=round(departure, 3), side=1,
            court='right' if origin_x < 5 else 'left', status='serve_attempt_candidate', confirmed=False,
            scoreEligible=False, evidence=dict(trackId=int(track), seedTime=t, originXYZ=np.round([x, y, z], 2).tolist(),
            originSamples=len(seed), nearXY=np.round(target, 2).tolist(), nearSamples=len(arrival),
            imageSamples=len(arc), largestImageGap=round(float(np.max(np.diff(arc[:, 0]))), 3),
            averageLongitudinalSpeed=round(speed, 2), formation=formation)))
    return proposals, inspected


def motion(rows, pixels):
    # Short measured high-speed fragments. Use same-track windows only,
    # never bridge a long detector gap with synthetic flight samples.
    points = []
    for t in rows[:, 0]:
        w = window(rows, t - .22, t)
        if len(w) < 4 or w[-1, 0]-w[0, 0] < .1 or np.max(np.diff(w[:, 0])) > .085:
            continue
        if np.ptp(w[:, 3 if pixels else 4]) or (not pixels and w[:, 3].max() < .5):
            continue
        tau = w[:, 0]-w[:, 0].mean()
        pos = w[:, 1:3]-w[:, 1:3].mean(axis=0)
        v = (tau @ pos) / (tau @ tau)
        if np.max(np.linalg.norm(pos - np.outer(tau, v), axis=1)) > (25 if pixels else .65):
            continue
        low, high = (300, 1600) if pixels else (5.5, 35)
        if low <= np.linalg.norm(v) <= high:
            points.append(t)
    return np.asarray(points)


def failed_net(rows, onset, stop):
    # A return after an opposing shot that loses horizontal speed below
    # tape height, followed by a low ball on the hitter's own side.
    low = rows[(np.abs(rows[:, 2] - 10) < .45) & (rows[:, 3] < .8)]
    for group in groups(low, .25):
        if len(group) < 4:
            continue
        t, track = group[0, [0, 4]]
        if t < onset + 1.5:
            continue
        same = rows[rows[:, 4] == track]
        before = window(same, t - .55, t - .12)
        after = window(same, t + .2, min(t + 1.2, stop))
        if min(len(before), len(after)) < 5 or np.any(group[:, 4] != track):
            continue
        hitter = int(np.sign(np.median(before[:, 2]) - 10))
        if hitter == 0:
            continue
        incoming = window(same, t - 2.5, t - .55)
        opposing = incoming[(incoming[:, 2]-10)*hitter < -1]
        close = after[((after[:, 2]-10)*hitter > .2) & (after[:, 3] < .35) &
                      (np.abs(after[:, 1]-group[0, 1]) < .65)]
        if len(opposing) < 4 or len(close) < 4 or len(before[(before[:, 2]-10)*hitter > 2.5]) < 4:
            continue
        sustained = window(same, before[0, 0], close[-1, 0])
        if np.max(np.diff(sustained[:, 0])) > .4:
            continue
        if np.any((window(same, t, min(t+1.6, stop))[:, 2]-10)*hitter < -.6):
            continue
        return dict(kind='low_net_then_own_side', t=t, range=[t, close[-1, 0]], conditionalWinnerSide=-hitter,
                    trackId=int(track), netSamples=len(group), ownLowSamples=len(close),
                    assumptions=['same ball', 'ongoing rally', 'low post-net trajectory reached the floor without a return'])
    return None


def high_wall(rows, mono, players, onset, stop):
    # Strong wall-before-floor proposal: extrapolate an incoming airborne
    # arc, then require post-impact travel away from that same end wall.
    for side in (-1, 1):
        deep = rows[((rows[:, 2]-10)*side > 8) & (rows[:, 3] > 1.2)]
        for group in groups(deep, .3):
            t, track = group[-1, [0, 4]]
            if t < onset + 1.5:
                continue
            same = rows[rows[:, 4] == track]
            arc = window(same, t - .55, t)
            if len(arc) < 8 or t-arc[0, 0] < .25 or np.max(np.diff(arc[:, 0])) > .1:
                continue
            dt = arc[:, 0]-t
            a = np.column_stack((np.ones(len(dt)), dt))
            xyz = arc[:, 1:4].copy()
            xyz[:, 2] += 4.905 * dt**2
            start, v = np.linalg.lstsq(a, xyz, rcond=None)[0]
            if side*v[1] < 5 or np.max(np.linalg.norm(xyz - a @ np.array([start, v]), axis=1)) > .65:
                continue
            until = (10 + side * 9.9675 - start[1])/v[1]
            impact = start + until*v
            impact[2] -= 4.905*until**2
            if not (0 < until < .3 and .5 < impact[2] < 3 and .7 < impact[0] < 9.3):
                continue
            hit = t + until
            later = window(same, hit + .05, min(stop, hit + .45))
            if len(later) < 4 or side*np.polyfit(later[:, 0]-hit, later[:, 2], 1)[0] > -2:
                continue
            if np.max(np.abs(later[:, 1] - impact[0])) > 1:
                continue
            pix = window(mono, t, later[0, 0])
            if len(pix) < 5 or np.any(pix[:, 3] != track) or np.max(np.diff(pix[:, 0])) > .08:
                continue
            seats = [[xy for xy in pp if (xy[1]-10)*side > 0] for stamp, pp in players if abs(stamp-hit) < .3]
            if sum(len(pp)==2 for pp in seats) < 3 or any(np.linalg.norm(impact[:2]-p) < 2 for pp in seats for p in pp):
                continue
            prior = window(same, hit-2, arc[0, 0])
            if not np.any((prior[:, 2]-10)*side < -1):
                continue
            return dict(kind='direct_end_wall_fit', t=round(hit, 3), range=[t,later[0, 0]],
                        conditionalWinnerSide=side, trackId=int(track), fittedHeight=round(float(impact[2]), 2),
                        incomingSamples=len(arc), outgoingSamples=len(later), imageBridgeSamples=len(pix),
                        assumptions=['same ball', 'ongoing rally', 'no earlier floor or racket contact',
                                     'extrapolated wall impact across missing stereo frames'])
    return None


def analyze(players, xyz, mono, camera, start, end):
    joined = associate(xyz, mono, camera)
    attempts, inspected = find_serves(joined, mono, players)
    fast = np.sort(np.r_[motion(joined, False), motion(mono, True)])
    for i, p in enumerate(attempts):
        left = p['t']
        right = attempts[i+1]['t'] - .5 if i+1 < len(attempts) else end
        rows = window(joined, left, right)
        signals = [q for q in (failed_net(rows, left, right), high_wall(rows, mono, players, left, right)) if q]
        bursts = [w[:, 0] for w in groups(fast[(fast>left) & (fast<right), None], .4) if len(w) >= 2]
        linked = []
        for burst in bursts:
            if burst[0] - (linked[-1][-1] if linked else left) > 3:
                break
            linked.append(burst)
        # A burst of fast motion immediately after the proposed ending is a veto.
        admissible = [q for q in signals if right - q['t'] >= 1.8 and
                      not any(np.any((b > q['t'] + .5) & (b < q['t'] + 1.8)) for b in bursts)]
        ending = admissible[0] if len(admissible) == 1 else None
        if not ending and linked and right-linked[-1][-1] >= 1.8:
            last = linked[-1][-1]
            ending = dict(kind='motion_break_only', t=None, range=[round(last-.25, 3),round(last+1.8, 3)],
                          conditionalWinnerSide=None, lastFastMotion=last, laterBursts=len(bursts)-len(linked),
                          alternatives=['unobserved continuation', 'service fault or let', 'point ended'])
        p.update(ending=ending, conditionalWinnerSide=ending['conditionalWinnerSide'] if ending else None,
                 linkedFastBursts=len(linked), physicalProposals=signals)
    counts = dict(playerFrames=len(players), stereo=len(xyz), mono=len(mono), projectionConsistent=len(joined),
                  farLowGroups=inspected, serveAttempts=len(attempts), endingProposals=sum(bool(p['ending']) for p in attempts),
                  conditionalWinners=sum(p['conditionalWinnerSide'] is not None for p in attempts))
    return dict(schema='padelvic-far-serve-v1', start=start, endExclusive=end, counts=counts, serves=attempts,
                confirmed=False, scoreEligible=False, officialScore=None,
                limitations=['Offline far-server preset. Start, sides and attempt legality unverified.',
                             'Search requires a measured flight to the receiving half and can miss short faults.',
                             'Breaks in fast motion are review windows only. A candidate is not a scored point.',
                             'Source stereo and image tracks are correlated. Track IDs can change or mix balls.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('players', 'stereo', 'mono', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--start', type=float, default=136)
    parser.add_argument('--end', type=float, default=270)
    parser.add_argument('--player-stride', type=int, default=1,
                        help='subsample the same player stream for the cadence control')
    parser.add_argument('--calibration', type=Path, default=Path(__file__).resolve().parents[2]/'research/padelvic-pilot/calibration.json')
    args = parser.parse_args()
    if not 0 <= args.start < args.end or args.player_stride<1:
        parser.error('Invalid time interval or player stride')
    camera = {k:np.asarray(v) for k,v in json.loads(args.calibration.read_text())[0].items()}
    report = analyze(positions(args.players, args.start, args.end)[::args.player_stride],
                     observations(args.stereo, args.start, args.end, False),
                     observations(args.mono, args.start, args.end, True), camera, args.start, args.end)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(report['counts'])
    for p in report['serves']:
        print(p['id'], p['t'], p['court'], p['ending'])


if __name__ == '__main__':
    main()
