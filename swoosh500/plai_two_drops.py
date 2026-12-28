"""Tentatively connect two deep low descents split by a short occlusion."""

from .plai_rig_exchange import winner


def _deep(points):
    return sum(p.depth > 4 and p.height < 0.7 for p in points) >= 2


def recover(tape):
    """Look for an angular minimum with a measured low flight on both sides of a gap.

    Require a prior exchange and stereo depth in both descents. An unrelated
    low pickup after the turn must not delay the call. No unobserved contact
    is inserted into the track.
    """
    for q in tape.rows:
        if q.pitch > -3:
            continue
        t = q.t
        ready = tape.release(t + 2)
        if ready is None:
            continue
        turn = tape.through(t - 0.3, t + 0.3)
        if len(turn) < 5 or min(turn, key=lambda p: p.pitch) is not q:
            continue
        if sum(p.t < t for p in turn) < 2 or sum(p.t > t for p in turn) < 2:
            continue
        if turn[0].pitch - q.pitch < 2 or turn[-1].pitch - q.pitch < 1:
            continue
        if max(p.pitch for p in turn) > 12 or not _deep(turn):
            continue

        earlier = tape.through(t - 1.6, turn[0].t)[:-1]
        if not earlier:
            continue
        last = earlier[-1]
        if turn[0].t - last.t < 0.35 or abs(q.az - last.az) > 30:
            continue
        descent = tape.through(last.t - 0.5, last.t)
        if (
            len(descent) < 4
            or last.pitch > -2
            or descent[0].pitch < 5
            or not _deep(descent)
        ):
            continue
        if any(p.side != q.side for p in descent + turn):
            continue
        prior = tape.through(t - 5, descent[0].t)
        if sum(p.side != q.side for p in prior) < 6:
            continue

        later = tape.through(turn[-1].t, t + 2)[1:]
        if later:
            pickup = later[0]
            if pickup.t - turn[-1].t < 0.4 or abs(pickup.az - turn[-1].az) < 30:
                continue
            if any(p.side != q.side or p.pitch > 8 for p in later):
                continue
        yield {
            "t": t,
            "start": prior[0].t,
            "availableAt": ready,
            "side": winner(q.side),
            "evidence": "two_deep_drops",
            "scoreEligible": False,
            "confirmed": False,
            "confidence": "review",
        }
