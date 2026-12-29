"""Provisional stereo evidence of failed returns or a long lob.

Project short free flights, never interpolate across the impact. Ignore a
low detached mark when the return itself already drops below net height.
"""

from itertools import pairwise
from math import isfinite
from statistics import mean

from .plai_phases import bursts
from .plai_rig_exchange import winner

G = 9.81
RADIUS = 0.0325


def _state(window):
    """Estimate position and velocity at the last measurement in metres."""
    points = [
        q for q in window if all(isfinite(n) for n in (q.depth, q.height, q.lateral))
    ]
    if len(points) < 5 or points[-1].t - points[0].t < 0.12:
        return
    if any(b.t - a.t > 0.11 for a, b in pairwise(points)):
        return
    times = [p.t - window[-1].t for p in points]
    mid = mean(times)
    spread = sum((dt - mid) ** 2 for dt in times)

    def regress(values):
        v = sum((s - mid) * x for s, x in zip(times, values, strict=True)) / spread
        return mean(values) - v * mid, v

    depth, dx = regress([p.depth for p in points])
    lateral, dy = regress([p.lateral for p in points])
    z, dz = regress(
        [p.height + G * dt**2 / 2 for p, dt in zip(points, times, strict=True)]
    )
    # Allow more uncertainty at greater range, where parallax is small.
    for p, dt in zip(points, times, strict=True):
        if (
            abs(depth + dx * dt - p.depth) > 0.12 * p.depth + 0.12
            or abs(lateral + dy * dt - p.lateral) > 0.45
            or abs(z + dz * dt - G * dt**2 / 2 - p.height) > 0.3
        ):
            return
    if not 0 < depth <= 10 or not RADIUS < z < 6 or dz >= 0:
        return
    if dx**2 + dy**2 + dz**2 > 45**2:
        return
    return depth, dx, lateral, dy, z, dz


def _intercept(window):
    fit = _state(window)
    if not fit:
        return
    x, dx, y, dy, z, dz = fit
    if dx > 8 and x >= 5 and z >= 1.5:
        dt = (10 - x) / dx
        if not 0 < dt <= 0.35 or abs(y + dy * dt) >= 5:
            return
        height = z + dz * dt - G * dt**2 / 2
        if 0.8 < height < 3.8:
            return "stereo_long_lob", dt, height
    elif dx < -6 and x < 2.5 and z < 1:
        dt = -x / dx
        if not 0 < dt <= 0.4 or abs(y + dy * dt) >= 5:
            return
        height = z + dz * dt - G * dt**2 / 2
        if RADIUS < height < 0.8 and x < 1.8:
            return "stereo_low_net", dt, height
        # A projected ground intercept is not a verified bounce. Require
        # a lateral sweep and time this at the last fitted observation.
        if height <= RADIUS and abs(y) > 0.4 and y * dy > 0:
            return "stereo_low_sweep", 0, z


def _quiet(kind, tip, tail):
    if kind == "stereo_long_lob":
        # A low return on the same side can be a rebound. Reject a
        # renewed high lob or early activity suggesting continued play.
        return not any(
            p.side != tip.side or p.pitch > 12 or p.t - tip.t < 0.35 for p in tail
        )
    if any(p.pitch > 8 for p in tail):
        return False
    other = [p for p in tail if p.side != tip.side]
    if kind == "stereo_low_sweep":
        # Require a low angular sweep on the original side after the skid.
        return (
            not other
            and len(tail) >= 5
            and abs(tail[-1].az) > 65
            and abs(tail[-1].az) - abs(tip.az) > 30
            and all(tip.az * q.az > 0 for q in tail)
            and all(
                abs(b.az) >= abs(a.az) - 2 and b.t - a.t <= 0.23
                for a, b in pairwise([tip, *tail])
            )
            and tail[-1].t - tip.t <= 0.75
        )
    # Accept only short, detached, low monocular marks on the other side.
    return (
        len(tail) <= 8
        and len(other) <= 5
        and all(
            p.t - tip.t > 0.15 and p.pitch < -5 and not isfinite(p.depth) for p in other
        )
    )


def recover(tape):
    for group in bursts(tape.rows):
        for i, tip in enumerate(group):
            if i < 4 or not isfinite(tip.depth):
                continue
            if not (
                (tip.depth < 2.5 and tip.height < 0.8)
                or (tip.depth >= 5 and tip.height >= 1.5)
            ):
                continue
            track = [q for q in group[max(i - 20, 0) : i + 1] if tip.t - q.t <= 0.35]
            choice = _intercept(track)
            if not choice:
                continue
            kind, delay, height = choice
            prior = tape.through(tip.t - 5, track[0].t)[:-1]
            opposing = [p for p in prior if p.side != tip.side]
            if len(opposing) < 5:
                continue
            lob = kind == "stereo_long_lob"
            if lob:
                if (
                    track[0].t - opposing[-1].t > 1.0
                    or max(p.pitch for p in opposing) < 25
                    or track[0].pitch - tip.pitch < 10
                ):
                    continue
            elif (
                sum(
                    p.side == tip.side
                    and p.depth > 4
                    and p.t > max(opposing[-1].t, tip.t - 1.5)
                    for p in prior
                )
                < 3
            ):
                continue
            end = tip.t + 1.65
            ready = tape.release(end)
            if ready is None or not _quiet(kind, tip, tape.through(tip.t, end)[1:]):
                continue
            yield {
                "t": tip.t + delay,
                "start": prior[0].t,
                "availableAt": ready,
                "side": winner(-tip.side if lob else tip.side),
                "evidence": kind,
                "fitEnd": tip.t,
                "estimatedHeight": height,
                "scoreEligible": False,
                "confirmed": False,
                "confidence": "review",
            }
            break
