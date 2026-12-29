"""Tentative net losses when the very last bearings leave the stereo overlap.

Use both a full and a trimmed gravity fit. Check each late monocular
bearing against the projected arc. A fit crossing below tape level cannot certify a contact.
"""

from itertools import pairwise
from math import atan2, degrees, hypot

from .plai_net_path import HEIGHT
from .plai_phases import bursts
from .plai_rig_exchange import winner
from .plai_stereo_plane import G, _intercept, _state


def _compatible_tail(window, last_stereo):
    """A glint after stereo overlap must not advance the flight clock."""
    if last_stereo.t == window[-1].t:
        return True
    state = _state(window)
    if not state:
        return False
    depth, vx, lateral, vy, height, vz = state
    for q in window:
        if q.t <= last_stereo.t:
            continue
        dt = q.t - window[-1].t
        x, y = depth + vx * dt, lateral + vy * dt
        z = height + vz * dt - G * dt**2 / 2 - HEIGHT
        az = degrees(atan2(y, x))
        pitch = degrees(atan2(z, hypot(x, y)))
        if not (abs(az - q.az) <= 18 and abs(pitch - q.pitch) <= 15):
            return False
    return True


def _loss(group):
    tip = group[-1]
    window = [p for p in group if tip.t - p.t <= 0.45]
    stereo = [p for p in window if p.depth > 0]
    if (
        len(stereo) < 8
        or tip.t - stereo[-1].t > 0.1
        or stereo[-1].height > 1
        or stereo[0].depth - stereo[-1].depth < 2
        or any(b.depth >= a.depth for a, b in pairwise(stereo))
    ):
        return
    whole = _intercept(window)
    trimmed = _intercept([p for p in window if p.t > stereo[0].t])
    if (
        whole
        and trimmed
        and whole[0] == trimmed[0] == "stereo_low_net"
        and max(whole[1], trimmed[1]) < 0.2
        and abs(whole[1] - trimmed[1]) < 0.05
        and abs(whole[2] - trimmed[2]) < 0.10
        and min(whole[2], trimmed[2]) > 0.12
        and _compatible_tail(window, stereo[-1])
    ):
        return whole


def recover(tape):
    for group in bursts(tape.rows):
        tip = group[-1]
        if len(group) < 8 or tip.t - group[0].t > 1:
            continue
        fit = _loss(group)
        if not fit:
            continue
        # A serve or a loose pass into the mesh is not a point. Require a
        # recent incoming flight and a sustained exchange on the other end.
        prior = tape.through(tip.t - 5, group[0].t)[:-1]
        across = [g for g in bursts(prior) if g[0].side != tip.side and len(g) >= 5]
        if (
            len(across) < 2
            or group[0].t - across[-1][-1].t > 1
            or max(p.pitch for g in across for p in g) < 20
            or any(
                p.side == tip.side and p.t > across[-1][-1].t
                for p in prior
                if p.depth > 0
            )
        ):
            continue
        # A sustained return contradicts a loss. Permit only isolated or
        # detached low fragments after one full second of missing rays.
        end = tip.t + 2
        at = tape.release(end)
        if at is None:
            continue
        later = tape.through(tip.t, end)[1:]
        if any(p.t - tip.t < 1 or p.pitch > 12 or p.height > 1.5 for p in later) or any(
            len(g) > 4 for g in bursts(later)
        ):
            continue
        yield {
            "t": tip.t + fit[1],
            "start": prior[0].t,
            "availableAt": at,
            "side": winner(tip.side),
            "evidence": "projected_mesh_loss",
            "fitEnd": tip.t,
            "estimatedHeight": fit[2],
            "scoreEligible": False,
            "confirmed": False,
            "confidence": "review",
        }
