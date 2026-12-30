"""Causal single-lens motion features with a bounded publication lag.

Only directions in one fixed camera enter the fit. Horizontal motion is
expressed in the reference ray's local coordinates. Relative image scale
is estimated first from sideways parallax, then jointly with vertical
curvature. Court bounds are priors, not measured contacts.
"""

from collections import deque
from math import expm1, hypot

G = 9.81
DRAG = 0.22
LAG = 0.20
HISTORY = 0.42


def features(samples, index):
    t, r = samples[index]
    x, y, z = r["direction"]
    h = hypot(x, y)
    if h < 0.25 or any(q["angularSigma"] > 0.015 for _, q in samples):
        return
    ox, oy, oz = r["origin"]
    a = x / h
    b = y / h
    # Forward distance of first boundary along the horizontal sight line.
    wall = (r["side"] * 10 - ox) / a if abs(a) > 0.001 else 50
    sideline = ((5 if b > 0 else -5) - oy) / b if abs(b) > 0.001 else 50
    floor = (oz - 0.033) * h / (-z) if z < -0.001 else 50
    bound = min(wall, sideline, floor, (7 - oz) * h / z if z > 0.001 else 50)
    if not 0.10 < bound <= 12:
        return
    track = []
    for at, q in samples:
        u, v, w = q["direction"]
        scale = u * a + v * b
        if scale < 0.48:
            continue
        dt = at - t
        travel = -expm1(-DRAG * dt) / DRAG
        drop = G * (dt - travel) / DRAG
        track.append((dt, travel, drop, (v * a - u * b) / scale, w / scale))
    if len(track) < 5 or track[-1][0] - track[0][0] < 0.119:
        return
    sign = 1 if b >= 0 else -1
    row = [
        abs(a),
        z / h,
        abs(b),
        bound,
        min(15, floor),
        min(15, sideline),
        wall if wall < 20 else 20,
        abs(z),
        z * bound / h,
        oz,
    ]
    for radius in (0.42, 0.14):
        window = [p for p in track if abs(p[0]) <= radius + 1e-7]
        if len(window) < 3:
            return
        # Least squares after profiling out the two unknown image velocities.
        uu = ux = uz = uh = uk = ug = 0.0
        for dt, u, g, l, s in window:
            uu += u * u
            ux += u * l
            uz += u * (s - z / h)
            uh += u * u * l
            uk += u * u * s
            ug += u * g
        if uu < 1e-8:
            return
        ux /= uu
        uz /= uu
        uh /= uu
        uk /= uu
        ug /= uu
        pp = pq = qq = pr = qr = rr = 0.0
        for dt, u, g, l, s in window:
            dl = l - u * ux
            ds = s - z / h - u * uz
            du = u * (l - uh)
            dv = u * (s - uk)
            dg = g - u * ug
            pp += du * du + dv * dv
            pq += dv * dg
            qq += dg * dg
            pr += du * dl + dv * ds
            qr += dg * ds
            rr += dl * dl + ds * ds
        det = pp * qq - pq * pq
        rate = (pq * qr - qq * pr) / max(det, 1e-18)
        inv = (pq * pr - pp * qr) / max(det, 1e-18)
        speed = hypot(ux, uz)
        row.extend(
            [
                -window[0][0],
                window[-1][0],
                len(window),
                sign * ux,
                uz,
                speed,
                speed * bound,
                rate,
                inv,
                inv * bound,
                (max(0.0, rr + pr * rate + qr * inv) / len(window)) ** 0.5,
                (det / max(pp, 1e-15)) ** 0.5,
                (rr / len(window)) ** 0.5,
                abs(rate),
                abs(ux),
                abs(uz),
                min(p[-1] for p in window),
                max(p[-1] for p in window),
            ]
        )
    return row


class MotionWindow:
    def __init__(self, camera):
        self.camera = camera
        self.queue = deque()
        self.prior = deque()

    def push(self, f):
        queue, prior, camera = self.queue, self.prior, self.camera
        at = f["t"]
        rays = [r for r in f["candidates"] if r["camera"] == camera]
        if len(rays) == 1:
            r = rays[0]
            if queue or prior:
                t0, p = (queue or prior)[-1]
                if (
                    at - t0 > 0.105
                    or sum(a * b for a, b in zip(r["direction"], p["direction"])) < 0.95
                ):
                    prior.clear()
                    queue.clear()
            queue.append((at, r))
        elif rays:
            prior.clear()
            queue.clear()
        while queue and queue[0][0] + LAG <= at + 1e-7:
            t, r = queue[0]
            while prior and prior[0][0] < t - HISTORY - 1e-7:
                prior.popleft()
            group = [*prior, *queue]
            i = len(prior)
            vec = features(group, i)
            prior.append(queue.popleft())
            if vec:
                yield group, i, f["readyAt"], vec


def windows(optical, camera):
    stream = MotionWindow(camera)
    for frame in optical:
        yield from stream.push(frame)
