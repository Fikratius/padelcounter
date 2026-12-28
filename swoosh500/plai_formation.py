"""Silent end-camera service formation proposals from jersey pixels + moving ball.

The calibrated 480x270 jersey grid and 960x540 spot grid must refer to the same
masked recording. No point annotations or score enter this module. An observed
serve is not an awarded point. Never merge two serves as a fault automatically.
"""
import argparse
from collections import Counter
from pathlib import Path
import math
import numpy as np

from .plai_close import QUIET, motion, observations
from .plai_pair_score import orientation
from .plai_reaction import write
from .plai_terminal_review import checked

COLORS = ('black', 'light', 'green', 'blue')
HZ = 6
CENTER = 238.5
LOOK = 2.70


def samples(shirts, sides):
    """Color-response maxima inside the observed half. Reject overlap with the masks."""
    xy = np.full((len(shirts), 4, 2), np.nan)
    for i, row in enumerate(shirts):
        if sides[i] is None:
            continue
        for j, key in enumerate(COLORS):
            near = j//2 == sides[i]
            for strength, x, y in row[key]:
                if not (0 <= x < 480 and 0 <= y < 270 and math.isfinite(strength)):
                    raise ValueError("Bad jersey observation")
                if strength < (20, 14, 6, 7)[j] or (x < 169 and y < 78) or (x >= 311 and y < 43):
                    continue
                if (y >= 59) == near and (near or y >= 20):
                    xy[i, j] = (x, y)
                    break
    return xy


def formation(xy, near, server):
    """Estimate stationary formation in the second immediately before take-off."""
    p = []
    for j, points in enumerate(xy.transpose(1, 0, 2)):
        valid = points[np.isfinite(points[:, 0])]
        if len(valid) < 3:
            p.append(None)
            continue
        x, y = np.median(valid, axis=0)
        metric = np.hypot(valid[:, 0]-x, 1.7*(valid[:, 1]-y)) / (4.6+.228*y)
        cluster = valid[metric < .85]
        if len(cluster) < 3:
            p.append(None)
            continue
        x, y = np.median(cluster, axis=0)
        p.append((float(x), float(y), len(cluster)))
    if p[server] is None:
        return None
    ally = server ^ 1
    opponents = (2, 3) if server < 2 else (0, 1)
    is_near = server//2 == near
    x, y, n = p[server]
    if is_near:
        deep = y >= 134
        ready = y >= 149
        forward = p[ally] and p[ally][1] < min(y-36, 112)
        receiving = [p[j] and p[j][1] <= 36 for j in opponents]
    else:
        # On the far baseline the green mask extends lower than the blue one.
        high = (34 if COLORS[server] == "green" else 30.5)
        deep = y <= high + 1
        ready = y <= high
        forward = p[ally] and p[ally][1] >= (37 if COLORS[ally] == "green" else 33)

        receiving = [p[j] and p[j][1] >= 122 for j in opponents]
    if not deep or not any(receiving):
        return None
    if is_near and p[ally] and not forward:
        return None
    if not is_near and p[ally] and not forward and abs(x-CENTER) > 14:
        return None

    # A serving team with only one visible player is ambiguous. It must
    # receive stronger ball evidence to be proposed, and cannot rank high.
    present = sum(bool(q) for q in receiving)
    score = 1. + .45*ready + min(n, 6)/6 + 1.5*bool(forward) + .65*present
    return dict(server=server, near=is_near, x=x, y=y, observed=n,
                score=score, front=bool(forward), receivers=present,
                positions=[None if q is None else q[:2] for q in p])


def direction(run, near, x):
    """Check a genuine depth transition, weighted by the start's proximity to the server."""
    if len(run) < 5:
        return 0., None
    t, u, v = run.T
    # Coordinates are jersey-grid pixels. A serve may first appear after impact.
    if near:
        depart = (v >= 80) & (u >= 12) & (u <= 466)
    else:
        depart = (v >= 18) & (v <= 52)
    best = 0.
    hit = None
    for k in np.flatnonzero(depart & (t <= t[0]+1.62)):
        # Use a short coherent piece to avoid a return being called the serve.
        i = np.searchsorted(t, t[k]+.82)
        if i-k < 5:
            continue
        stamps = t[k:i]
        cut = np.flatnonzero(np.diff(stamps) > .175)
        if cut.size:
            i = k+cut[0]+1
        if i-k < 5:
            continue
        dy = (v[k]-v[k:i]) * (1 if near else -1)
        step = np.max(dy)
        if step < (21 if near else 12):
            continue
        if k and (np.min(v[:k]) < 47 if near else np.max(v[:k]) > 90):
            continue
        crossing = np.count_nonzero((v[k:i] < 64) if near else (v[k:i] > 73)) >= 2
        # Allow for the racket reaching toward the centre. A ball far from
        # the half containing the shirt does not establish the player's serve.
        # A hand bounce can precede the final strike by ~1 second. If
        # available, use its nearer depth to check the launch position.
        before = ((t <= t[k]) & (t > t[k]-1.45) &
                  ((v >= 112) if near else (v >= 28) & (v <= 43)))
        dx = abs(u[k]-x)
        bounce = False
        if before.sum() >= 2 and t[k]-t[before][0] > .32:
            dx0 = abs(np.median(u[before][:3])-x)
            if dx0 < (66 if near else 15):
                bounce = True
                dx = min(dx, dx0)

        proximity = max(0., 1-dx/(116 if near else 32))
        if proximity <= 0:
            continue
        progress = min(1., step/(55 if near else 48))
        rank = proximity+progress+.9*crossing - .18*(t[k]-t[0])
        if rank > best:
            best = float(rank)
            hit = dict(t=round(float(t[k]), 4), x=round(float(u[k]), 2),
                       y=round(float(v[k]), 2), crossed=bool(crossing), bounceHint=bounce)
    return best, hit


def unknown(t, why):
    return dict(t=round(t, 4), availableAt=round(t+LOOK, 4), server=None, half=None,
                pair=None, imageSide=None, serveSide=None, confidence="unknown",
                reason=why, scoreEligible=False)


def raw_launch(pixels, t, shape):
    """Accept a directed sequence of raw detections only as a weaker fallback."""
    near = shape['near']
    i, j = np.searchsorted(pixels[:, 0], [t-.42, t+LOOK-.4])
    rows = pixels[i:j]
    if len(rows) < 8:
        return 0., None
    dt, dx, dy = np.diff(rows, axis=0).T
    speed = np.hypot(dx, dy)/dt
    broken = np.flatnonzero((dt > .11) | (speed > 700))
    for run in np.split(rows, broken+1):
        if len(run) < 8:
            continue
        stamps, u, v = run.T
        deep = v >= 105 if near else ((v >= 24) & (v <= 43))
        for k in np.flatnonzero(deep & (stamps <= t+1.6)):
            stop = np.searchsorted(stamps, stamps[k]+.81)
            if stop-k < 8 or abs(u[k]-shape['x']) > (90 if near else 29):
                continue
            y = v[k:stop]
            target = (y <= 60) if near else (y >= 80)
            if target.sum() < 2:
                continue
            steps = np.diff(y[:np.where(target)[0][0]+1])*(-1 if near else 1)
            if len(steps) < 5 or np.mean(steps > 0) < .8:
                continue
            return 2., dict(t=round(float(stamps[k]), 4), x=round(float(u[k]), 2),
                            y=round(float(v[k]), 2), crossed=True, bounceHint=False, recovered=True)
    return 0., None


class Detector:
    def __init__(self, shirts, pixels):
        jersey_fields = {"tick", "scoreEligible", *COLORS}
        pixel_fields = {"frame", "t", "x", "y", "readyFrame", "provenance", "scoreEligible", "appearance"}
        if any(set(r) != jersey_fields for r in shirts) or any(set(r)-pixel_fields for r in pixels):
            raise ValueError("Expected only optical measurements")
        self.side = [r['nearPair'] for r in orientation(shirts)]
        self.xy = samples(shirts, self.side)
        self.pixels = observations(pixels)
        self.motion = motion(self.pixels)
        self.pixels[:, 1:] /= 2
        self.motion[:, 1:] /= 2
        self.end = (len(shirts)-1)/HZ

    def at(self, t, *, search=True):
        """Pass a visual first-moving-ball timestamp in seconds from decoded frame zero."""
        if not math.isfinite(t) or t < 0:
            raise ValueError("Invalid time")
        if t+LOOK > self.end or t < 1.:
            return unknown(t, 'insufficient_context')
        tick = int(math.floor(t*HZ+1e-5))
        near = self.side[tick]
        if near is None:
            return unknown(t, 'uncertain_pair_orientation')
        lo, hi = np.searchsorted(self.motion[:, 0], [t-.1, t+LOOK-.4])
        run = self.motion[lo:hi]
        if len(run) < 5 and not search:
            return unknown(t, 'missing_flight')
        ranked = []
        for server in range(4):
            shape = formation(self.xy[tick-6:tick+1], near, server)
            if not shape:
                continue
            evidence, hit = direction(run, shape['near'], shape['x'])
            if hit is None and search:
                evidence, hit = raw_launch(self.pixels, t, shape)
            if hit is None:
                continue
            if not shape['front'] and (shape['receivers'] < 2 or evidence < 1.7):
                continue
            total = shape['score'] + evidence
            ranked.append((total, evidence, shape, hit))
        if not ranked:
            return unknown(t, 'no_consistent_formation')
        ranked.sort(key=lambda x: x[0], reverse=True)
        total, ev, shape, hit = ranked[0]
        if len(ranked) > 1 and total-ranked[1][0] < .8:
            return unknown(t, 'competing_servers')
        is_near, x = shape['near'], shape['x']
        if total < 4.9 or ev < .85:
            return unknown(t, 'weak_evidence')
        # Use the body at launch, not the lateral position of the racket.
        border = 12 if is_near else 2.5
        camera, serving = None, None
        if abs(x-CENTER) >= border:
            left = x < CENTER
            camera = "left" if left else "right"
            serving = "left" if left == is_near else "right"
        lane = self.xy[tick-6:tick+1, shape['server'], 0]
        lane = lane[np.isfinite(lane)]
        consistent = np.mean((lane-CENTER)*(x-CENTER) > 0) >= .8
        if not consistent:
            camera = serving = None
        high = (total >= 6.25 and ev >= 1.6 and shape['front'] and shape['receivers'] == 2
                and shape['observed'] >= 4 and hit['crossed'] and serving is not None and not hit.get('recovered'))
        return dict(t=round(float(t), 4), availableAt=round(float(t+LOOK), 4),
                    server=COLORS[shape['server']], pair=shape['server']//2,
                    half='near' if is_near else 'far', imageSide=camera, serveSide=serving,
                    confidence='high' if high else 'medium',
                    formation=shape['positions'], launch=hit,
                    support=round(total, 3), scoreEligible=False)

    def scan(self):
        """Nominate an onset after a gap. No manual boundary or score input."""
        for group in np.split(self.motion, 1+np.flatnonzero(np.diff(self.motion[:, 0]) > QUIET)):
            if len(group) < 5:
                continue
            t = float(group[0, 0])
            if group[4, 0] <= t+LOOK-.4 and t+LOOK <= self.end:
                yield self.at(t)


def main():
    parser = argparse.ArgumentParser()
    for key in ('shirts', 'pixels', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--shirts-sha', required=True)
    parser.add_argument('--pixels-sha', required=True)
    args = parser.parse_args()
    detector = Detector(checked(args.shirts, args.shirts_sha), checked(args.pixels, args.pixels_sha))
    events = list(detector.scan())
    write(args.output, events)
    print(len(events), Counter(e['confidence'] for e in events), Counter(e['server'] for e in events))
    print(Counter(e.get('reason') for e in events))


if __name__ == '__main__':
    main()
