"""Tentative net losses when the very last bearings leave the stereo overlap.

Use both a full and a trimmed gravity fit. The close-in monocular tail only
sets the clock. A fit crossing below tape level cannot certify a contact.
"""

from itertools import pairwise

from .plai_phases import bursts
from .plai_rig_exchange import winner
from .plai_stereo_plane import _intercept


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
