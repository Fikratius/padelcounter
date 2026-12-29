"""Distinguish a direct side-glass fault from a legal floor-first rebound.

The horizontal and vertical reversals are separate unknowns. Fit them to the
same measured track, then try to explain that track with the opposite order.
Only for an ongoing exchange in the virtual, provisional judge.
"""

from itertools import pairwise
from math import radians, tan
from statistics import median

import numpy as np
from scipy.optimize import least_squares

from .plai_rig_exchange import winner

RADIUS = 0.0325
WAIT = 2.4


def _track(tape, pivot):
    """Look for a sustained reversal in *both* angles near a side wall."""
    if not (26 < abs(pivot.az) < 60 and -9 < pivot.pitch < -2.5):
        return
    rows = tape.through(pivot.t - 0.32, pivot.t + 0.39)
    if (
        min(p.pitch for p in rows) < pivot.pitch
        or abs(max(rows, key=lambda p: abs(p.az)).t - pivot.t) > 0.13
        or any(p.side != pivot.side or p.az * pivot.az <= 0 for p in rows)
        or any(b.t - a.t > 0.11 for a, b in pairwise(rows))
    ):
        return
    for sign in (-1, 1):
        leg = [p for p in rows if sign * (p.t - pivot.t) > 0]
        pins = [p for p in leg if p.depth > 0]
        if (
            len(leg) < 5
            or len(pins) < 3
            or max(abs(p.t - pivot.t) for p in leg) < 0.19
            or max(abs(p.az) for p in rows) - min(abs(p.az) for p in leg) < 2
            or max(p.pitch for p in leg) - pivot.pitch < (4 if sign < 0 else 1.5)
            or median(p.depth for p in pins) < 5
        ):
            return
    return rows


def _fit(pivot, rows, drag, *, floor_first=False):
    """Use the known wall, floor and camera height as independent range cues."""
    time, az, pitch, depth = np.array(
        [(p.t - pivot.t, abs(p.az), p.pitch, p.depth) for p in rows]
    ).T
    pins = np.isfinite(depth)

    def travel(t):
        return -np.expm1(-drag * t) / drag

    along = travel(time)

    def residual(state):
        wall, gap, start, speed, outward, inward, down, up = state
        # A positive gap puts the glass before the floor. Restitution is
        # unknown, so each normal component has its own exit speed.
        d = start + speed * along
        h = time - wall - gap
        lateral = travel(time - wall)
        vertical = travel(h)
        y = 5 - RADIUS + np.minimum(outward * lateral, -inward * lateral)
        z = (
            RADIUS
            + np.maximum(-down * vertical, up * vertical)
            - 9.81 * (h - vertical) / drag
        )
        return np.concatenate(
            (
                (np.degrees(np.arctan2(y, d)) - az) / 0.28,
                (np.degrees(np.arctan2(z - 0.76, np.hypot(y, d))) - pitch) / 0.2,
                (d - depth)[pins] / 0.9,
            )
        )

    start = min(9.9, (5 - RADIUS) / tan(radians(abs(pivot.az))))
    return least_squares(
        residual,
        [-0.02, -0.01 if floor_first else 0, start, 3, 6, 3, 9, 3],
        bounds=(
            [-0.14, -0.14, 1, -10, 1, 1, 1, 1],
            [0.11, 0 if floor_first else 0.14, 10, 25, 25, 25, 25, 25],
        ),
        loss="soft_l1",
        max_nfev=80,
    )


def _order(pivot, rows):
    estimates = []
    for drag in (0.22, 0.1, 0.38):
        fit = _fit(pivot, rows, drag)
        wall, gap, d, v, outward, inward, down, up = fit.x
        if (
            not fit.success
            or abs(wall) >= 0.10
            or not 0.025 < gap < 0.125
            or not 6 < d + v * wall < 9.8
            or not 0.25 < inward / outward < 1.1
            or not 0.2 < up / down < 1
            or down * gap < 0.2
            or np.mean(fit.fun**2) > 4
            or np.linalg.matrix_rank(fit.jac) < len(fit.x)
        ):
            return
        # Local sensitivity only. Do not interpret overlapping fits as votes.
        sigma = np.linalg.norm(np.linalg.pinv(fit.jac)[1])
        if gap < 3 * sigma:
            return
        alternative = _fit(pivot, rows, drag, floor_first=True)
        if not alternative.success or alternative.cost - fit.cost < 3:
            return
        estimates.append((float(wall), float(gap)))
    if any(np.ptp(axis) > 0.02 for axis in zip(*estimates, strict=True)):
        return
    return estimates[0]


def recover(tape):
    for pivot in tape.rows:
        rows = _track(tape, pivot)
        if not rows:
            continue
        ready = tape.release(pivot.t + WAIT)
        if ready is None:
            continue
        tail = tape.through(pivot.t + 0.39, pivot.t + WAIT)
        if any(p.side != pivot.side or p.pitch > 6 or p.height > 1.5 for p in tail):
            continue
        # A lone bounce or a serve is insufficient. Require two preceding
        # legs and a fast crossing on the way into the corner.
        prior = tape.through(pivot.t - 6, rows[0].t)
        launch = [p for p in prior if p.side != pivot.side and p.pitch > 10]
        if (
            len(launch) < 4
            or launch[-1].t < pivot.t - 1.1
            or not any(
                p.side == pivot.side and p.pitch > 10 and p.t < launch[0].t
                for p in prior
            )
        ):
            continue
        order = _order(pivot, rows)
        if order is not None:
            wall, gap = order
            yield {
                "t": pivot.t + wall,
                "availableAt": ready,
                "start": prior[0].t,
                "side": winner(-pivot.side),
                "evidence": "side_glass_then_floor",
                "estimatedFloorAt": pivot.t + wall + gap,
                "scoreEligible": False,
                "confirmed": False,
                "confidence": "review",
            }
