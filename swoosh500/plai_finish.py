"""Provisional endings from sustained rolls, high exits or wide crossings."""

from math import isfinite

from . import rig_input
from .plai_phases import bursts, smaller_half
from .plai_rig_exchange import winner


def stranded(tape):
    """An active exchange ends when a low ball stays on the receiving side.

    A ball may keep moving through the receiver's half for seconds without
    another playable crossing. Do not wait for an empty frame. Conversely,
    unreturned service attempts, quiet pickups and isolated dips are weak
    evidence. Require a high exchange before the last transfer, a sustained
    tail, and no further crossing or lift after the late dip.
    """
    for group in bursts(tape.rows):
        if len(group) < 10:
            continue
        last = group[-1]
        t = last.t
        ready = tape.release(t + 3.5)
        if ready is None:
            continue
        prior = tape.through(t - 4, t)
        if (
            len(prior) < 40
            or smaller_half(prior) < 10
            or sum(p.pitch > 30 for p in prior) < 3
        ):
            continue
        tail = tape.through(t, t + 3.5)[1:]
        if (
            not tail
            or any(p.side == last.side for p in tail)
            or tail[-1].t < t + 3
            or tail[-1].pitch > 1
            or sum(p.pitch < 5 for p in tail) < 25
        ):
            continue
        dip = next((p for p in tail if p.t >= t + 1 and p.pitch < -5), None)
        # Leave time to observe a possible rise even for a late dip.
        if not dip or dip.t + 0.2 > t + 3.5 + 1e-6:
            continue
        if any(p.pitch > 6 for p in tail if p.t > dip.t):
            continue
        yield {
            "t": dip.t,
            "start": prior[0].t,
            "availableAt": ready,
            "side": winner(dip.side),
            "evidence": "low_stranded_after_exchange",
            "scoreEligible": False,
            "confirmed": False,
            "confidence": "review",
        }


def high_exit(tape):
    """A high descending ball disappears without a visible floor bounce.

    Only consider active exchanges, with a measured transfer to the
    opposite half. Require stereo agreement that the ball is moving away
    from the net and falling while still aloft. Reverse the usual missed
    return hypothesis for this tentative out ball. Never label a contact.
    """
    for group in bursts(tape.rows):
        first, last = group[0], group[-1]
        t = last.t
        if min(p.pitch for p in group) <= 10 or first.pitch - last.pitch < 15:
            continue
        depths = [
            p for p in group if isfinite(p.depth) and p.depth > 0 and isfinite(p.height)
        ]
        if len(depths) < 6:
            continue
        a, z = depths[0], depths[-1]
        if (
            z.t - a.t < 0.2
            or z.depth - a.depth < 0.5
            or a.height - z.height < 0.4
            or min(p.height for p in depths) < 1
        ):
            continue
        prior = tape.through(t - 4, first.t)[:-1]
        if len(prior) < 40 or smaller_half(prior) < 6:
            continue
        opposite = [b for b in bursts(prior) if len(b) >= 5 and b[-1].side != last.side]
        if not opposite or first.t - opposite[-1][-1].t > 1:
            continue
        ready = tape.release(t + 2.5)
        if ready is None or len(tape.through(t, t + 2.5)) > 1:
            continue
        yield {
            "t": t,
            "start": prior[0].t,
            "availableAt": ready,
            "side": winner(-last.side),
            "evidence": "unplayed_high_exit",
            "scoreEligible": False,
            "confirmed": False,
            "confidence": "review",
        }


def wide_cross(tape):
    """Fast lateral transfer across a post, then complete silence.

    A ball passing well to one side sweeps through large azimuths of the
    same sign on both halves. In this geometry the receiver-side path
    can be too short for stereo. Require decreasing absolute azimuth and
    sustained positive elevation, ruling out a low roll under the net.
    """
    for group in bursts(tape.rows):
        first, last = group[0], group[-1]
        if (
            len(group) < 4
            or abs(first.az) < 45
            or abs(first.az) - abs(last.az) < 12
            or min(q.pitch for q in group) < 5
        ):
            continue
        t = last.t
        ready = tape.release(t + 2.2)
        if ready is None or len(tape.through(t, t + 2.2)) > 1:
            continue
        prior = tape.through(t - 5, first.t)[:-1]
        if smaller_half(prior) < 8 or len(prior) < 32:
            continue
        prev = prior[-1]
        if (
            prev.side == last.side
            or first.t - prev.t > 0.4
            or abs(prev.az) < 45
            or any(q.az * prev.az <= 0 for q in group)
        ):
            continue
        yield {
            "t": t,
            "start": prior[0].t,
            "availableAt": ready,
            "side": winner(last.side),
            "evidence": "wide_cross_then_quiet",
            "scoreEligible": False,
            "confirmed": False,
            "confidence": "review",
        }


def _stereo_end(group, prior):
    """Evaluate a short receiver-side track using distance from the net."""
    first, last = group[0], group[-1]
    stereo = [
        p for p in group if isfinite(p.depth) and p.depth > 0 and isfinite(p.height)
    ]
    if len(stereo) < 2:
        return
    a, b = stereo[0], stereo[-1]
    travel = max(p.depth for p in stereo) - b.depth
    high = max(p.pitch for p in group)
    crossing = sum(p.side != last.side for p in prior) >= 4
    # A lob still well above ground as it recedes into the back half.
    # Allow a short stereo baseline only beyond midcourt on a steep lob.
    if (
        crossing
        and first.pitch >= 28
        and first.pitch - last.pitch > 15
        and min(p.pitch for p in group) > 3
        and b.depth >= 5
        and b.height >= 1.25
        and last.t - b.t < 0.15
        and (len(stereo) >= 5 or (a.depth >= 5 and b.depth >= 7 and first.pitch > 30))
        and b.depth - a.depth > 1.25
        and a.height - b.height > 0.4
    ):
        return "deep_lob_exit"
    # A steep shot plunges below the optical horizon close to the net.
    if (
        crossing
        and len(stereo) >= 3
        and high >= 28
        and last.pitch < -5
        and b.depth < 2.2
        and b.height < 1.25
        and travel > 0.12
    ):
        return "steep_net_drop"
    # A fast return stalls below tape height. With a missing opposite
    # side, require a longer stereo trace and a separate earlier flight.
    if (
        b.depth < 1.5
        and travel > 2
        and b.height < 0.95
        and last.pitch <= 4
        and len(stereo) >= 6
        and max(p.pitch for p in prior) >= 18
        and (crossing or (len(stereo) >= 10 and len(prior) >= 14))
    ):
        return "return_below_tape"


def _low_reappearance(last, tail):
    """Veto a speculative lob exit if the receiver-side ball dips then rises.

    Use the same two seconds already released by short_finish. Require a
    local reversal in both stereo height and elevation, not isolated rays
    from different bursts. No point is awarded by this check.
    """
    for group in bursts(p for p in tail if last.t < p.t <= last.t + 2):
        if group[0].side != last.side:
            continue
        pairs = [
            p for p in group
            if 0 < p.depth <= 10 and isfinite(p.height)
        ]
        for dip in pairs:
            if dip.height > 0.35 or dip.pitch >= 0:
                continue
            shoulders = [
                p for p in pairs
                if 0.05 <= abs(p.t - dip.t) <= 0.30
                and p.height - dip.height >= 0.15
                and p.pitch - dip.pitch >= 1
                and abs(p.az - dip.az) <= 10
            ]
            if shoulders and shoulders[0].t < dip.t < shoulders[-1].t:
                return True
    return False


def short_finish(tape):
    """Look for a missed reply after a short exchange. Contacts are inferred."""
    for group in bursts(tape.rows):
        first, last = group[0], group[-1]
        if len(group) < 6 or last.t - first.t > 1.25:
            continue
        prior = tape.through(first.t - 4, first.t)[:-1]
        if len(prior) < 6:
            continue
        kind = _stereo_end(group, prior)
        if not kind:
            continue
        t = last.t
        ready = tape.release(t + 2)
        if ready is None:
            continue
        tail = tape.through(t, t + 2)[1:]
        if kind == "deep_lob_exit":
            if any(
                p.side != last.side
                or p.pitch > 12
                or (p.t - t < 1 and (p.pitch > 0 or len(tail) > 3))
                for p in tail
            ):
                continue
            if rig_input.simulated() and _low_reappearance(last, tail):
                continue
            side = winner(-last.side)
        else:
            if len(tail) > 5 or any(p.t - t < 1.25 and p.pitch > 8 for p in tail):
                continue
            side = winner(last.side)
        yield {
            "t": t,
            "start": prior[0].t,
            "availableAt": ready,
            "side": side,
            "evidence": kind,
            "scoreEligible": False,
            "confirmed": False,
            "confidence": "review",
        }
