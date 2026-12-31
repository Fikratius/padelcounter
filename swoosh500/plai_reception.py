"""Distinguish court entry from a rally and check sparse receiving flights.

Uses bearings already released to the referee. A low pass before track
initialisation may be a loose ball. Disappearance above the court cannot
on its own distinguish the last volley from a glass-first error.
"""

from bisect import bisect_right
import json

from . import plai_phases, plai_rig_auto, plai_rig_exchange
from .plai_phases import bursts, smaller_half
from .plai_rig_exchange import Tape, winner


def elevated(tape, ready):
    """Require evidence of play on both sides before ignoring the players."""
    i = bisect_right(tape.ready, ready)
    if not i:
        return False
    t = tape.times[i - 1]
    recent = tape.through(t - 2.4, t)
    return smaller_half([p for p in recent if p.pitch > 8]) >= 3


def judge(optical, training, root, *, wait_for_players=False):
    with optical.open() as f:
        header = json.loads(next(f))
        if header.get("fps") not in (30, 50):
            raise ValueError("Expected a quartet clock")
        mode, ready = plai_rig_auto.startup(
            map(json.loads, f), header["fps"], wait_for_players=wait_for_players
        )
    if mode != "flight" or elevated(Tape(optical), ready):
        return plai_phases.judge(
            optical, training, root, wait_for_players=wait_for_players
        )
    root.mkdir(parents=True, exist_ok=False)
    base = root / "candidates"
    report = plai_rig_exchange.judge(optical, training, base)
    policy = dict(
        schema="quartet-start-v1",
        latchedAt=ready,
        mode="exchange",
        scoreEligible=False,
        forecastSha256=report["forecastSha256"],
        reason="low_initial_transfer",
    )
    (base / "startup.json").write_text(json.dumps(policy, indent=2))
    return plai_phases.publish(optical, base, root)


def airborne_loss(tape, e):
    if e["evidence"] != "lost_flight":
        return False
    t = e["t"]
    samples = tape.through(t - 0.55, t)
    if not samples:
        return False
    b = list(bursts(samples))[-1]
    return (
        len(b) >= 3 and min(p.pitch for p in b) > 10 and b[0].pitch - b[-1].pitch >= 15
    )


def reception(tape):
    """Sparse finishes supported by a lob, low drop or deep stereo arrival."""
    for group in bursts(tape.rows):
        if len(group) < 6:
            continue
        first, last = group[0], group[-1]
        t = last.t
        ready = tape.release(t + 2.2)
        if ready is None or len(tape.through(t - 10, t)) > 90:
            continue
        after = tape.through(t, t + 2.2)[1:]
        if len(after) > 3 or any(p.pitch > 20 for p in after):
            continue
        prior = tape.through(t - 4, first.t)[:-1]
        transfers = [b for b in bursts(prior) if b[0].side != last.side and len(b) >= 5]
        if not transfers:
            continue
        other = transfers[-1]
        gap = first.t - other[-1].t
        stereo = [p for p in group if p.depth > 0]
        if (
            first.pitch > 25
            and last.pitch >= 15
            and first.pitch - last.pitch >= 12
            and gap < 2
            and len(prior) >= 15
            and smaller_half(prior) >= 5
        ):
            # A high tail is ambiguous in isolation. Require an earlier
            # round trip on both halves inside the same short exchange.
            kind = "interrupted_lob"
        elif (
            gap < 1
            and max(p.pitch for p in other) > 25
            and last.pitch < 1
            and max(p.pitch for p in group) < 8
            and len(prior) >= 22
            and not after
        ):
            kind = "low_after_overhead"
        elif (
            gap < 1
            and other[-1].pitch > 20
            and first.pitch > 20
            and last.pitch < 5
            and len(stereo) >= 7
            and stereo[-1].depth > 6.5
            and stereo[-1].depth - stereo[0].depth > 1
            and not after
        ):
            kind = "deep_reception"
        else:
            continue
        yield dict(
            t=t,
            start=prior[0].t,
            availableAt=ready,
            side=winner(last.side),
            evidence=kind,
            scoreEligible=False,
            confirmed=False,
            confidence="review",
        )
