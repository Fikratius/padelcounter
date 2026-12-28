"""Recover service attempts without requiring a stop in the ball stream.

Also follow the flight out of a fitted floor impact and test it against a
later, independently observed contact. These are diagnostic hypotheses for
the calibrated masked end view. Do not send them to the four-camera judge.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .plai_contacts import window
from .plai_bounce2d import WINDOW, PEAK, floor_half
from .plai_close import observations, motion, REARM
from .plai_flash_scene import Camera, POSE, contact, project
from .plai_formation import Detector, formation, COLORS, CENTER, HZ
from .plai_from_video import digest
from .plai_pair_score import orientation, score, describe
from .plai_play import play, raw_groups
from .plai_reaction import write
from .plai_terminal_review import checked


def approaches(track):
    """Find directed approaches to the tape, including flights ending in it.

    Pixel units here are 960 by 540. The tap or drop preceding an underhand
    stroke does not have to be in the same motion segment as the stroke.
    """
    last = -1.
    band = (track[:, 2] >= 115) & (track[:, 2] < 159) & (abs(track[:, 1]-477) < 200)
    for t, x, y in track[band]:
        if t-last < .28:
            continue
        pre = window(track, t-.235, t-.045)
        if len(pre) < 3:
            continue
        delta = pre[:, 2]-y
        near = bool(np.sum(delta > 40) >= 2)
        far = bool(np.sum(delta < -21) >= 2)
        if near == far:
            continue
        pts = window(track, t-.375, t+.12)
        path = pts[(np.abs(pts[:, 1]-x) < 160) & (np.abs(pts[:, 2]-y) < 280)]
        if len(path) < 6:
            continue
        dt, dx, dy = np.diff(path, axis=0).T
        valid = ((dt <= .11) & (np.abs(dx) < 29*dt*30)
                 & (dy*(-1 if near else 1) > dt*30*2.1) & (np.abs(dy) < dt*30*48))
        recent = (path[1:, 0] > t-.25) & (path[1:, 0] < t+.07)
        if np.sum(valid & recent) < 4 or np.sum(recent & ~valid) > 3:
            continue
        seq = window(track, t-(.45 if near else .78), t+.05)
        seq = seq[(seq[:, 2] > 107) if near else ((seq[:, 2] < 145) & (seq[:, 2] > 33))]
        dt, dx, dy = np.diff(seq, axis=0).T
        cut = np.flatnonzero((dt > .14) | (np.hypot(dx, dy) > (53 if near else 19)*dt*30))
        if len(cut):
            seq = seq[1+cut[-1]:]
        if len(seq) < 4:
            continue
        deep = np.flatnonzero(((seq[:, 2] > 191) & (seq[:, 2] < 480))
                              if near else (seq[:, 2] < 93))
        if not len(deep):
            continue
        k = deep[-1]
        if near:
            while k and seq[k-1, 2] > seq[k, 2]+7:
                k -= 1
        else:
            while k and 47 < seq[k-1, 2] < seq[k, 2]+1:
                k -= 1
            if seq[k, 2] < 46:
                continue
        hit, u, v = seq[k]
        if t-hit >= .07:
            last = t
            yield float(t), near, float(hit), float(u), float(v), float(x)


def additional(detector, track):
    """Validate the start against a stationary server, receivers and direction."""
    for t, near, h, u, v, x in approaches(track):
        k = int((h-.08)*HZ)
        if k < 6 or k >= len(detector.side) or detector.side[k] is None:
            continue
        team = detector.side[k] if near else 1-detector.side[k]
        recent = window(detector.motion, h-1.8, h-.32)
        prior = window(detector.motion, h-2.1, h-.28)
        # The detector uses the half-sized shirt grid for both colours and motion.
        if np.count_nonzero(prior[:, 2] < 75.5 if near else prior[:, 2] > 75.5) > 9:
            continue
        ranking = []
        for j in (team*2, team*2+1):
            shape = formation(detector.xy[k-6:k+1], detector.side[k], j)
            if not shape or (not shape['front'] and shape['receivers'] != 2):
                continue
            px, py = shape['x'], shape['y']
            dx = abs(u/2-px)
            if dx > (112 if near else 39):
                continue
            toward = (x-u)*np.sign(CENTER-px)
            if toward < 12 or abs(px-CENTER) < (10 if near else 1.5):
                continue
            rank = shape['score']+min(1., toward/42)-dx/(105 if near else 40)
            if rank <= 4:
                continue
            # Reject most running returns mistaken for a new serve.
            lane = detector.xy[max(0, k-7):k+2, j]
            lane = lane[np.isfinite(lane[:, 0])]
            if len(lane) < 3:
                continue
            span = np.diff(np.percentile(lane, [10, 90], axis=0), axis=0)[0]
            if np.linalg.norm(span/[1., .64]) > 1.9*(py*.228+4.6):
                continue
            fast = len(recent)
            if not near:
                fast -= np.count_nonzero((recent[:, 2] > 25) & (recent[:, 2] < 51)
                                         & (np.abs(recent[:, 1]-px) < 12))
            drop = window(track, h-1., h+.04)
            hand = np.any((np.abs(drop[:, 1]/2-px) < (70 if near else 17))
                          & (drop[:, 2] >= (342 if near else 80)))
            if len(recent) > 12 or (not shape['front'] and len(recent) > 4 and not hand):
                continue
            if near and (py < 144 or not (fast < 4 or hand)):
                continue
            if not near and not (hand or (fast <= 2 and v > 53 and toward >= 25)):
                continue
            ranking.append((rank, j, px))
        if not ranking:
            continue
        ranking.sort(reverse=True)
        if len(ranking) > 1 and ranking[0][0]-ranking[1][0] < .8:
            continue
        rank, j, px = ranking[0]
        left = px < CENTER
        # Reserve 0.12 s after approach for direction and 12 frames of detector lag.
        yield dict(t=round(h, 6), availableAt=round(t+.54, 6), approach=round(t, 6),
                   server=COLORS[j], half='near' if near else 'far', pair=team,
                   imageSide='left' if left else 'right',
                   serveSide='left' if left == near else 'right',
                   confidence='medium', launch=dict(t=round(h, 6), x=u/2, y=v/2),
                   origin='approach', support=round(float(rank), 3), scoreEligible=False)


def combine(scans, dense):
    """One publication per strike, in release order. A later guess cannot replace it."""
    last = -np.inf
    for r in sorted([*(v for v in scans if v['server']), *dense], key=lambda r: r['availableAt']):
        t = r['launch']['t']
        if r.get('scoreEligible') is not False or not 0 <= t <= r['availableAt']:
            raise ValueError('Invalid launch')
        if t-last >= 2.5:
            yield r
            last = t


def anchor_scans(scans, starts, track, finish):
    """Associate additional releases to onsets for the original fault checks.

    Keep the original high-confidence formation when available. A weaker
    trajectory may identify a retry but cannot prove a wrong service box.
    """
    known = {round(s['t']*30): s for s in scans if s['server']}
    for part in raw_groups(motion(track), finish):
        start = float(part[0, 0])
        key = round(start*30)
        if key in known:
            yield known[key]
            continue
        for s in starts:
            if (s.get('origin') == 'approach'
                    and start-.85 <= s['launch']['t'] <= min(start+1.6, part[-1, 0]+.15)):
                yield dict(s, t=start)
                break


def validate_contacts(hits, frames):
    """Only dense optical proposals with known support and publication delay."""
    prev = -1
    keys = set("frame t x y bounceSide preVelocity postVelocity impulse residual "
               "supportFrames strength provenance scoreEligible readyFrame availableAt".split())
    for h in hits:
        if set(h) != keys:
            raise ValueError('Unexpected contact fields')
        n = h['frame']
        support = h['supportFrames']
        if (type(n) is not int or n <= prev or h['provenance'] != 'source_floor_candidate'
                or h['scoreEligible'] is not False or h['readyFrame'] != n+WINDOW+PEAK+12
                or h['readyFrame'] >= frames or h['availableAt'] != h['readyFrame']/30
                or not abs(h['t']*30-n) < .5 or not support
                or any(type(i) is not int or abs(i-n) > WINDOW or i < 0 for i in support)
                or not 0 <= h['x'] < 960 or not 0 <= h['y'] < 540
                or h['bounceSide'] != floor_half(h['x'], h['y'])):
            raise ValueError('Invalid optical contact or frame clock')
        prev = n


def doubles(track, hits):
    """Test a second floor contact against a forecast of the outgoing flight.

    Exclude the entire second detector window, even its rejected observations.
    The second intercept is a 2D fit. Separately check actual held-out centres
    on approach and the free flight's time of return to the floor. Consecutive
    hypotheses do not establish that nobody touched the ball.
    """
    camera = Camera(POSE)
    for first, end in zip(hits, hits[1:]):
        t = first['t']
        gap = end['t']-t
        cut = end['frame']-WINDOW
        if (not first['bounceSide'] or first['bounceSide'] != end['bounceSide']
                or first['frame']+WINDOW >= cut or not .31 < gap < 1.45):
            continue
        r = window(track, t-.32, min(t+.55, (cut-.5)/30))
        post = r[:, 0]-t > .06
        if post.sum() < 3:
            continue
        arc = contact(camera, r[:, 0]-t, camera.rays(r[:, 1:]))
        if arc is None:
            continue
        xyz, rms, _, p = arc
        dt = (r[post, 0]-t)[:, None]
        delta = xyz[post]-p
        delta[:, 2] += 4.905*dt[:, 0]**2
        velocity = (delta*dt).sum(0)/(dt*dt).sum()
        duration = velocity[2]/4.905
        if abs(duration-gap) > 2/30:
            continue
        q = p+duration*velocity
        q[2] = .035
        if (not .03 < q[0] < 9.97 or not .03 < q[1] < 19.97
                or (p[1]-10)*(q[1]-10) <= 0 or (q[1] < 10) != (end['bounceSide'] == 'near')):
            continue
        error = float(np.linalg.norm(project(camera, q[None, :])[0]-[end['x'], end['y']]))
        samples = window(track, t+.015, min(t+duration, end['t']))
        test = samples[:, 0] >= (cut-.5)/30
        if (error > 15 or len(samples) < .72*30*gap or test.sum() < 5
                or end['t']-samples[-1, 0] > .08):
            continue
        ds = (samples[:, 0]-t)[:, None]
        curve = p+ds*velocity
        curve[:, 2] -= 4.905*ds[:, 0]**2
        residual = np.linalg.norm(project(camera, curve)-samples[:, 1:], axis=1)
        if residual.max() > 18:
            continue
        yield dict(t=end['t'], first=t, availableAt=max(first['availableAt'], end['availableAt']),
                   bounceSide=end['bounceSide'], errorPx=round(error, 3), rmsPx=round(rms, 3),
                   timeErrorS=round(float(duration-gap), 4), withheld=int(test.sum()),
                   maxWithheldPx=round(float(residual[test].max()), 3),
                   fitLastFrame=round(float(r[-1, 0])*30), withheldStartFrame=cut,
                   scoreEligible=False)


def brushed_tape(serve, hits):
    """Veto a possible let. Require a deflection at tape height AND a diagonal landing."""
    if serve['half'] != 'far' or not serve['imageSide']:
        return False
    t = serve['launch']['t']
    for p, q in zip(hits, hits[1:]):
        if not (t < p['t'] < t+1.15 and 121 < p['y'] < 129 and abs(p['x']-477) < 153
                and p['preVelocity'][1] > 3 and p['postVelocity'][1] < 2
                and .10 < q['t']-p['t'] < 1. and q['bounceSide'] == 'near'
                and 168 < q['y'] < 340 and abs(q['x']-477) < .9*q['y']+22):
            continue
        if (q['x']-477)*(1 if serve['imageSide'] == 'left' else -1) > 15:
            return True
    return False


def blocked_return(serve, track, hits, end):
    """A legal-looking short serve, followed by a stalled return on the far half."""
    if serve['half'] != 'near' or not serve['imageSide']:
        return
    start = serve['launch']['t']
    if not 1.15 < end-start < 3.5:
        return
    for p in hits:
        if not (start+.25 < p['t'] < min(start+1.45, end-.32)
                and p['bounceSide'] == 'far' and 92 < p['y'] < 122
                and (p['x']-477)*(1 if serve['imageSide'] == 'left' else -1) > 8):
            continue
        between = window(track, p['t'], end+.02)
        after = window(track, end-.2, end+1.15)
        low = after[(after[:, 2] >= 118) & (after[:, 2] <= 155)]
        if (len(between) >= 10 and between[:, 2].min() < 93 and len(low) >= 10
                and np.ptp(low[:, 0]) > .5 and np.ptp(low[:, 1]) < 70
                and low[:, 2].max() >= 137 and after[:, 2].max() < 165):
            return float(low[0, 0])


def review(groups, starts, positions, hits, rebounds, *, strict=False):
    """Do not count warm-up movement before a supported launch.

    In the normal variant a missed launch can be followed by a rally. In
    strict mode retain only groups with a corroborated start. Missing events
    remain errors in subsequent tests even when the algorithm abstains.
    """
    active = False
    last = released = -np.inf
    for info, event in groups:
        start, end, ready = info['start'], info['end'], info['availableAt']
        launches = [s for s in starts if start-.85 <= s['launch']['t'] <= min(start+1.6, end+.15)
                    and s['availableAt'] <= ready]
        serve = launches[0] if launches else None
        if serve:
            active = True
        audit = dict(info, takeoff=serve['launch']['t'] if serve else None,
                     server=serve['server'] if serve else None, attempts=len(launches))
        contacts = [h for h in hits if start-1 < h['t'] < end+1. and h['availableAt'] <= ready]
        if not active or (strict and (not serve or (event and event['t'] <= serve['launch']['t']))):
            audit['reason'] = info['reason'] or 'unconfirmed_start'
            event = None
        elif serve and end-serve['launch']['t'] < 5 and brushed_tape(serve, contacts):
            audit['reason'] = 'possible_let'
            event = None
        elif serve and info['reason'] in ('sparse_activity', 'short_unreturned'):
            stamp = (blocked_return(serve, positions, contacts, end)
                     if ready >= end+1.15+.4 else None)
            if stamp and end-last >= REARM:
                audit['reason'] = None
                event = dict(t=round(stamp, 6), availableAt=ready, side='near',
                             evidence='short_return_in_net', scoreEligible=False)
        if event:
            for pair in rebounds:
                if (pair['availableAt'] > ready or pair['first'] < start
                        or not end-3. < pair['t'] < end+1.15):
                    continue
                if serve and pair['first'] <= serve['launch']['t']:
                    continue
                side = 'near' if pair['bounceSide'] == 'far' else 'far'
                if side == event['side'] and event['evidence'] not in (
                        'possible_double_fault', 'mesh_settled', 'short_return_in_net'):
                    event = dict(t=pair['t'], availableAt=ready, side=side, previous=event,
                                 evidence='flight_to_second_contact', scoreEligible=False)
                    break
            if (not last < event['t'] <= ready or not released < ready
                    or event['availableAt'] != ready or event['scoreEligible'] is not False):
                raise ValueError('Overlapping or unverified proposals')
            last, released = end, ready
        yield audit, event


def run(source, shirts, shirts_sha, out, *, strict=False):
    meta = json.loads((source/'summary.json').read_text())
    if (meta['role'] != 'end_view_only' or meta['audioUsed'] is not False
            or meta['scoreEligible'] is not False or meta['physicalCapture'] is not False):
        raise ValueError('Only silent provisional end view is supported')
    pixels = checked(source/'track.jsonl', meta['outputs']['track.jsonl'])
    hits = checked(source/'bounces.jsonl', meta['outputs']['bounces.jsonl'])
    validate_contacts(hits, meta['frames'])
    jerseys = checked(shirts, shirts_sha)
    if len(jerseys) != (meta['frames']+4)//5:
        raise ValueError('Shirt and track clocks differ')
    detector = Detector(jerseys, pixels)
    track = observations(pixels)
    scans = list(detector.scan())
    finish = (meta['frames']-1)/30
    dense = [s for s in additional(detector, track) if s['availableAt'] <= finish]
    serves = list(combine(scans, dense))
    anchored = list(anchor_scans(scans, serves, track, finish))
    groups = list(play(pixels, hits, anchored, meta['frames']))
    rebounds = list(doubles(track, hits))
    results = list(review(groups, serves, track, hits, rebounds, strict=strict))
    events = [e for _, e in results if e]
    order = list(orientation(jerseys))
    pairs = list(score(events, order))
    report = describe(order, pairs)
    report.update(schema='plai-play-v1', method='launch-continuity-v1', strict=strict,
                  sourceSummary=digest(source/'summary.json'), shirtsSha256=shirts_sha,
                  serves=Counter(s.get('origin', 'gap') for s in serves),
                  supportedDoubles=len(rebounds),
                  withheld=Counter(r['reason'] for r, e in results if not e), outputs={})
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in [('serves', serves), ('audit', [r for r, _ in results]),
                       ('events', events), ('pairs', pairs), ('doubles', rebounds)]:
        path = out/(name+'.jsonl')
        write(path, rows)
        report['outputs'][path.name] = digest(path)
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'shirts', 'shirts_sha', 'out'):
        parser.add_argument(key, type=str if key == 'shirts_sha' else Path)
    parser.add_argument('--strict', action='store_true')
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
