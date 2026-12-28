"""Recover a failed low return from the last coherent camera rays.

The lens pair can lose stereo overlap on a fast approach to the net. Fit one
ballistic segment to the stereo anchors and remaining monocular bearings.
No scene coordinates, player IDs or score history enter the reconstruction.
"""

import math

import numpy as np

from .plai_phases import bursts
from .plai_rig_exchange import winner

HEIGHT = 0.76
RADIUS = 0.0325
G = 9.81
HISTORY = 0.5
LOOK = 0.7
MAX_FLIGHT = 0.25


def _impact(track):
    """Fit x=distance to net, y=lateral, z=height relative to the lens.

    For a bearing u the two constraints are ux*y - uy*x = 0 and
    ux*z - uz*x = 0. Both are linear in position and velocity after
    moving the known gravity term to the right hand side. Stereo anchors
    fix metric scale. Downweight the noisier distant depth estimates.
    """
    matrix, obs = [], []
    anchors = 0
    last = track[-1]
    for p in track:
        dt = p.t - last.t
        a, h = map(math.radians, (p.az, p.pitch))
        x = math.cos(a) * math.cos(h)
        y = math.sin(a) * math.cos(h)
        z = math.sin(h)
        matrix.append([-y, -y * dt, x, x * dt, 0, 0])
        matrix.append([-z, -z * dt, 0, 0, x, x * dt])
        obs.extend([0, 0.5 * G * x * dt**2])
        if p.depth > 0 and math.isfinite(p.depth):
            w = 0.5 / min(5, max(1, p.depth))
            matrix.append([w, w * dt, 0, 0, 0, 0])
            obs.append(p.depth * w)
            anchors += 1
    if anchors < 2:
        return None
    design = np.asarray(matrix)
    solution, _, rank, _ = np.linalg.lstsq(design, obs, rcond=None)
    if rank < 6 or np.max(np.abs(design @ solution - obs)) >= 0.075:
        return None
    x, vx, y, vy, z, vz = map(float, solution)
    z += HEIGHT
    if not (0 < x < 2.5 and vx < -5 and RADIUS < z < 1.4 and vz < 0):
        return None
    crossing = -x / vx
    if crossing >= MAX_FLIGHT or abs(y + vy * crossing) >= 5:
        return None
    height = z + vz * crossing - 0.5 * G * crossing**2
    if RADIUS < height < 0.8:
        return "projected_net_stop", crossing, height
    # Negative projected height alone cannot distinguish an earlier
    # floor bounce from a poor extrapolation. Demand low stereo support.
    if height <= RADIUS and last.height < 0.25 and z < 0.25:
        landing = (vz + math.sqrt(vz**2 + 2 * G * (z - RADIUS))) / G
        return "projected_own_floor", landing, RADIUS
    return None


def recover(tape):
    """Yield one provisional end per single-side burst after a bounded wait."""
    for group in bursts(tape.rows):
        for i, p in enumerate(group):
            if i < 5 or p.pitch > 10:
                continue
            # At most half a second at the supported 30 or 50 Hz.
            track = [
                q for q in group[max(0, i - 25) : i + 1] if p.t - q.t <= HISTORY + 1e-7
            ]
            if len(track) < 6 or p.t - track[0].t < 0.18:
                continue
            result = _impact(track)
            if not result:
                continue
            # A lone service into the net does not resolve the point.
            # Require a low reception following a visible opposite flight.
            prior = tape.through(p.t - 4, track[0].t)[:-1]
            low = [q for q in prior if q.side == p.side and q.pitch < -2]
            if len(low) < 2:
                continue
            inbound = [q for q in prior if q.side != p.side and q.t < low[-2].t]
            if len(inbound) < 6:
                continue
            kind, delay, height = result
            end = p.t + delay
            # A refit can move its projected impact earlier. Anchor release
            # to capture time so later fits cannot beat an earlier pending
            # hypothesis in a truncated replay of the same burst.
            deadline = p.t + MAX_FLIGHT + LOOK
            ready = tape.release(deadline)
            if ready is None:
                continue
            # A short projection still has to respect replies already
            # observed by the fixed decision deadline.
            tail = tape.through(p.t, deadline)[1:]
            if sum(q.side != p.side for q in tail) > 2:
                continue
            yield {
                "t": end,
                "start": prior[0].t,
                "availableAt": ready,
                "side": winner(p.side),
                "evidence": kind,
                "lastSeen": p.t,
                "projectedHeight": height,
                "scoreEligible": False,
                "confirmed": False,
                "confidence": "review",
            }
            break
