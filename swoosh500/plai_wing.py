"""Tentative deep endings supported by released bearings on both halves.

No surface is certified. Distinguish a low retrieval or a collection near
the back from a shot returning across the net. Require an actual release
for the full observation interval, even on an empty tail.
"""

from .plai_phases import bursts
from .plai_rig_exchange import winner


def _stereo(track):
    return [p for p in track if p.depth > 0]


def _span(track):
    return max(p.az for p in track) - min(p.az for p in track)


def _handling(after):
    """Deep low lateral roll or short detached fragments after a high exit."""
    if not after:
        return False
    if all(len(a) <= 4 for a in after):
        fragments = [a for a in after if _stereo(a)]
        return len(fragments) >= 2 and all(
            p.depth > 5 and p.pitch < 18 for a in fragments for p in _stereo(a)
        )
    if len(after) != 1:
        return False
    a = after[0]
    s = _stereo(a)
    return (
        len(s) >= 4
        and min(p.depth for p in s) > 6
        and max(p.pitch for p in a) < 4
        and min(p.pitch for p in a) < 0
        and _span(a) > 10
    )


def _collection(after):
    """A ball reappears deep and is lifted and lowered well behind the net."""
    if len(after) != 1:
        return False
    a = after[0]
    s = _stereo(a)
    return (
        len(s) >= 12
        and s[0].depth > 9
        and s[0].height < 1.1
        and min(p.depth for p in s) > 5
        and max(p.height for p in s) > max(2, s[-1].height + 0.6)
        and _span(a) < 15
    )


def _ending(g, s, after):
    first, end = g[0], g[-1]
    deep = max(p.depth for p in s)
    low = min(p.pitch for p in g)
    high = max(p.pitch for p in g)
    if not after:
        # Steep central lob. A low soft toss to the other flank is ambiguous.
        if (
            len(s) >= 5
            and end.pitch > 30
            and end.pitch - low > 18
            and s[-1].height > 3
            and abs(end.az) < 15
            and s[-1].depth < 4
        ):
            return end.side, "unanswered_high_lob"
        if (
            len(g) >= 6
            and deep > 7
            and _span(g) > 15
            and low >= 0
            and first.pitch - end.pitch > 5
        ):
            return end.side, "deep_wide_exit"
        return
    if (
        len(s) >= 6
        and deep > 8
        and min(p.height for p in s) > 1
        and s[-1].depth - s[0].depth > 2
        and high - end.pitch < 2
        and _span(g) < 22
        and max(p.pitch for a in after for p in a) < 8
    ):
        return end.side, "retreating_lift"
    # Elevated arrival and a loose ball on the same half favour the
    # receiving pair. Do not infer an exact glass contact.
    if (
        len(s) >= 3
        and 7.5 < deep <= 10
        and min(p.depth for p in s) > 5
        and min(p.height for p in s) > 1
        and low > 0
        and high > 10
        and end.pitch < high - 2
        and max(abs(p.az) for p in g) >= 15
        and _handling(after)
    ):
        return -end.side, "deep_exit_before_handling"
    if (
        low >= 0
        and high < 15
        and len(s) >= 4
        and min(p.depth for p in s) > 4
        and _collection(after)
    ):
        return -end.side, "deep_collection"


def recover(tape):
    for g in bursts(tape.rows):
        first, end = g[0], g[-1]
        if len(g) < 5 or end.t - first.t > 1.4:
            continue
        s = _stereo(g)
        if not s:
            continue
        past = tape.through(first.t - 7, first.t)[:-1]
        if len(past) < 12 or max(p.pitch for p in past) < 20:
            continue
        if (
            sum(p.side != end.side for p in past) < 2
            or sum(len(a) >= 3 for a in bursts(past)) < 2
        ):
            continue
        deadline = end.t + 2.8
        at = tape.release(deadline)
        if at is None:
            continue
        later = tape.through(end.t, deadline)[1:]
        after = [a for a in bursts(later) if len(a) >= 3]
        if any(a[0].side != end.side for a in after):
            continue
        hit = _ending(g, s, after)
        if hit:
            half, reason = hit
            yield {
                "t": end.t,
                "start": past[0].t,
                "availableAt": at,
                "side": winner(half),
                "evidence": reason,
                "confirmed": False,
                "confidence": "review",
                "scoreEligible": False,
            }
