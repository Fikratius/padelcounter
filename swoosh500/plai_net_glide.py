"""Offline reconstruction of a fast diagonal strike followed by net deflection.

Find a sliding descent and a floor rebound. The backward projection seeds
a search but is never counted as evidence or emitted as a ball position.
"""

from math import hypot

import numpy as np


def _descents(rows):
    for j, row in enumerate(rows):
        if j < 10 or j + 6 >= len(rows):
            continue
        for x, z, w in row:
            if not (0.26 < z < 0.89 and w > 0.35 and 0.15 < x < 9.85):
                continue
            for u, v, w1 in rows[j + 1]:
                dx, dz = u - x, v - z
                if not (0.085 < abs(dx) < 0.35 and -0.19 < dz < -0.04 and w1 > 0.28):
                    continue
                fall = {j: (x, z, w), j + 1: (u, v, w1)}
                for i in range(j + 2, min(j + 9, len(rows))):
                    a, b, _ = fall[i - 1]
                    q = min(
                        rows[i],
                        key=lambda r: hypot(r[0] - a - dx, r[1] - b - dz),
                        default=None,
                    )
                    if (
                        q is None
                        or hypot(q[0] - a - dx, q[1] - b - dz) > 0.065
                        or q[2] < 0.22
                    ):
                        break
                    fall[i] = q
                    if q[1] < 0.19:
                        break
                i = max(fall)
                a, b, _ = fall[i]
                if len(fall) < 5 or not 0.02 < b < 0.19 or z - b < 0.32:
                    continue
                # Require a measured turn upwards at the floor and continued
                # lateral motion in the same direction on two distinct ticks.
                if i + 3 >= len(rows) or not all(
                    any(
                        0.30 < (r[0] - a) / dx / dt < 1.14
                        and 0.025 < (r[1] - b) / dt < 0.19
                        and r[2] > 0.3
                        for r in rows[i + dt]
                    )
                    for dt in (2, 3)
                ):
                    continue
                yield j - 1, (x - dx, z - dz, 0.0), fall


def _solve(cam, k, seq):
    """Fit contact X/Z and all velocities jointly from real approach rays."""
    x, z = cam.center[::2]
    d = 10 - cam.center[1]
    a, b = [], []
    for i, (u, v, _) in seq.items():
        t = (i - k) / 30
        a.extend([[1, 0, t, t * (x - u) / d, 0], [0, 1, 0, t * (z - v) / d, t]])
        b.extend([u, v + 4.905 * t * t])
    pars, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
    residual = np.asarray(a) @ pars - b
    if rank < 5 or max(abs(residual)) > 0.08:
        return None
    return pars, float(np.sqrt(np.mean(residual**2)))


def approaches(cam, rows, incoming):
    for k, seed, fall in _descents(rows):
        if not 0.32 < seed[1] < 0.96:
            continue
        for _, _, _, path, _ in incoming(rows, cam, k, {k: seed, **fall}, slowdown=1.8):
            seq = {i: q for i, q in path.items() if i < k}
            if len(seq) < 9 or k - 1 not in seq:
                continue
            solution = _solve(cam, k, seq)
            if solution is None:
                continue
            (px, pz, vx, vy, vz), rms = solution
            dx = fall[k + 1][0] - seed[0]
            drift = vx + vy * (cam.center[0] - px) / (10 - cam.center[1])
            if (
                not 0.28 < pz < 0.87
                or hypot(px - seed[0], pz - seed[1]) > 0.15
                or rms > 0.028
                or not 6 < abs(vy) < 37
                or not -13 < vz < -2
                or hypot(vx, vy, vz) > 40
                or not 1.8 < drift / (30 * dx) < 5
            ):
                continue
            # Withhold the oldest observation. A marginal perspective cue
            # must not change the striking side or move the stop over the tape.
            trimmed = _solve(cam, k, {i: q for i, q in seq.items() if i != min(seq)})
            if trimmed is None:
                continue
            (_, z, _, speed, _), _ = trimmed
            if (
                vy * speed <= 0
                or abs(speed - vy) > 0.35 * abs(vy)
                or abs(z - pz) > 0.085
                or not 0.22 < z < 0.88
            ):
                continue
            score = len(seq) + 0.4 * len(fall) - 30 * rms
            yield score, k, vy, seq, fall


def player_artifact(cam, current, people, i):
    """Can a slow, continuous chain of rays trace one shoe down to court level?

    Offline corroboration only for an already incompatible depth prior.
    Use ray intersections, never the suspect range of the putative ball.
    """
    for start in range(max(0, i - 5), min(i + 1, len(current) - 5)):
        samples = current[start : start + 6]
        if any(p is None for _, p in samples):
            continue
        ts, xyz = zip(*samples)
        dt = np.diff(ts)
        if np.any((dt <= 0) | (dt > 0.05)):
            continue
        rays = np.asarray(xyz) - cam.center
        if cam.center[2] <= 0.50 or not np.all(rays[:, 2] < -1e-6):
            continue
        slope = rays[:, :2] / rays[:, 2:]
        low = cam.center[:2] + (0.08 - cam.center[2]) * slope
        if np.any(np.linalg.norm(np.diff(low, axis=0), axis=1) > 5 * dt):
            continue
        # The shoe can start raised. Require a landing by the same player,
        # observed both early and late in this short window.
        a, b = [
            min(people, key=lambda r: abs(r[0] - t), default=None)
            for t in (ts[0], ts[-1])
        ]
        if (
            not a
            or not b
            or a[0] >= b[0]
            or max(abs(a[0] - ts[0]), abs(b[0] - ts[-1])) > 0.08
        ):
            continue
        high = low + 0.42 * slope
        for foot in b[1]:
            if not any(np.linalg.norm(np.subtract(foot, p)) < 0.35 for p in a[1]):
                continue
            dist = np.linalg.norm(low - foot, axis=1)
            if dist[-1] > 0.55 or dist[0] - dist[-1] < 0.15:
                continue
            if np.all(np.minimum(dist, np.linalg.norm(high - foot, axis=1)) < 0.70):
                return True
    return False
