"""Causal decisions for a virtual quartet. No score or reference input.

Playback clock and camera deadlines are distinct. Do not decide that the
ball has stopped merely because the input ends, or when high returns
continue across the net. Keep excluded proposals for post-run inspection.
"""

from bisect import bisect_right
from collections import Counter, deque
import hashlib
import json
from pathlib import Path

from . import rig_input
from .plai_flight_guard import refine
from .plai_rig_exchange import Tape, winner
from .plai_rig_judge import write
from .plai_rig_opening import gate

WEAK = {
    "lost_flight",
    "low_after_return",
    "angular_floor_tail",
    "angular_double_bounce",
}


def bursts(rows):
    burst = []
    for p in rows:
        if burst and (p.side != burst[-1].side or p.t - burst[-1].t > 0.36):
            yield burst
            burst = []
        burst.append(p)
    if burst:
        yield burst


def smaller_half(rows):
    near = sum(p.side < 0 for p in rows)
    return min(near, len(rows) - near)


def _one_side_veto(tape, event):
    """A disappearance on one half alone needs a resolved tail and actual quiet."""
    if event.get("confirmed") or event.get("scoreEligible"):
        return
    t = event["t"]
    i = bisect_right(tape.ready, event["availableAt"])
    if not i or tape.times[i - 1] < t + 1.5:
        return "one_sided_incomplete"
    # An isolated glint is weak evidence. Several high rays in the same
    # burst can be a live reply, a feed or another object. Do not assume
    # which, or stitch them onto the previous ball to predict a winner.
    after = tape.through(t + 0.25, tape.times[i - 1])
    if any(sum(p.pitch >= 12 for p in run) >= 3 for run in bursts(after)):
        return "one_sided_activity"
    # Without a visible transfer, a high monocular disappearance
    # cannot establish which pair failed to play the ball. Require
    # either local stereo or repeated low rays on the final leg.
    runs = list(bursts(tape.through(max(event["start"], t - 0.5), t)))
    if not runs or t - runs[-1][-1].t > 0.10:
        return "one_sided_unresolved"
    last = runs[-1]
    if sum(p.depth > 0 for p in last) < 3 and sum(p.pitch < -3 for p in last) < 3:
        return "one_sided_unresolved"


def veto(tape, e):
    """Inspect only bearings exposed by the proposal's publication time."""
    if e["evidence"] == "one_sided_disappearance":
        return _one_side_veto(tape, e)
    if e["evidence"] not in WEAK:
        return
    t = e["t"]
    before = tape.through(t - 4, t)
    if len(before) < 12:
        return
    if smaller_half(before) < 4:
        # A ball rolling or being picked up on one side can generate
        # several apparent bounces, but supplies no evidence of a rally.
        if max(p.pitch for p in before) < 20 or len(before) >= 45:
            earlier = tape.through(t - 5, t - 4)
            if not (
                max(p.pitch for p in before) > 25
                and smaller_half(earlier + before) >= 5
            ):
                return "one_side_handling"
    i = bisect_right(tape.ready, e["availableAt"])
    if not i:
        raise ValueError("Call predates optical input")
    after = tape.through(t + 0.25, min(t + 2.1, tape.times[i - 1]))
    if smaller_half(after) >= 3 and sum(p.pitch > 12 for p in after) >= 4:
        return "rally_continues"


def rescue(tape):
    """Recover interrupted transfers in an established exchange after quiet."""
    for group in bursts(tape.rows):
        if len(group) < 5:
            continue
        last = group[-1]
        t = last.t
        ready = tape.release(t + 2.6)
        if ready is None:
            continue
        tail = tape.through(t, t + 2.3)[1:]
        if len(tail) > 5 or any(q.pitch > 30 for q in tail):
            continue
        prior = tape.through(t - 4, group[0].t)[:-1]
        other = [p for p in prior if p.side != last.side]
        if len(other) < 7 or group[0].t - other[-1].t > 1.2 or len(prior) < 30:
            continue
        # At least a reply and another transfer, or a sustained approach
        # covering most of a service and return. Ignore isolated drops.
        parts = [b for b in bursts(prior + [group[0]]) if len(b) >= 5]
        changes = sum(a[-1].side != b[0].side for a, b in zip(parts, parts[1:]))
        if not changes and (len(other) < 45 or len(prior) - len(other) > 3):
            continue
        if not any(p.pitch > 12 for p in prior):
            continue
        low, hi = min(p.pitch for p in group), max(p.pitch for p in group)
        if tail and (len(group) < 12 or hi - low < 10 or len(other) < 10):
            continue
        if not tail and hi - low < 7:
            continue
        yield dict(
            t=t,
            start=prior[0].t,
            availableAt=ready,
            side=winner(last.side),
            evidence="quiet_after_exchange",
            scoreEligible=False,
            confirmed=False,
            confidence="review",
        )


def reconcile(tape, proposals, additions):
    kept, excluded = [], []
    for e in sorted(proposals + additions, key=lambda q: q["availableAt"]):
        reason = veto(tape, e)
        if kept and (
            e["t"] - kept[-1]["t"] < 4 or e["availableAt"] <= kept[-1]["availableAt"]
        ):
            reason = "same_exchange"
        if reason:
            excluded.append(dict(e, reason=reason))
        else:
            kept.append(e)
    return kept, excluded


def timeline(tape, calls, rejections):
    """Emit state transitions when known, never backdate them to a ball contact.

    A crossed flight arms the rally. Short occlusions start a settling
    interval. Neither a long gap nor the final input packet awards a point.
    """
    state = "preparation"
    yield dict(at=tape.ready[0], phase=state, reason="initial")
    pending = deque(
        sorted(
            [(q["availableAt"], "point", q["evidence"], q["t"]) for q in calls]
            + [
                (
                    q["availableAt"],
                    "rally" if q["reason"] == "rally_continues" else "preparation",
                    q["reason"],
                    q["t"],
                )
                for q in rejections
                if q["reason"] in ("rally_continues", "one_side_handling", "service_setup")
            ],
            key=lambda x: x[0],
        )
    )
    recent = deque()
    previous = None
    since = tape.ready[0]
    closed = published = -1
    i = 0
    for now, ready in zip(tape.times, tape.ready):
        while i < len(tape.rows) and tape.rows[i].t <= now:
            recent.append(tape.rows[i])
            previous = tape.rows[i].t
            i += 1
        while recent and now - recent[0].t > 2.4:
            recent.popleft()
        updated = False
        while pending and pending[0][0] <= ready:
            at, phase, reason, contact = pending.popleft()
            # The stable sort puts awards first at an equal release time.
            # Only a published decision can close the previous exchange.
            if phase == "point":
                closed, published = contact, at
            elif contact <= closed or at == published:
                continue
            if phase in ("point", "preparation"):
                recent.clear()
                previous = None
            if phase != state or phase == "point":
                yield dict(at=at, phase=phase, reason=reason)
                state, since = phase, at
            updated = True
        if updated:
            continue
        gap = now - previous if previous is not None else float("inf")
        if state == "point" and ready - since >= 0.7:
            phase, reason = "preparation", "between_points"
        elif (
            state in ("preparation", "settling")
            and gap < 0.15
            and smaller_half(recent) >= 4
            and any(abs(p.pitch) > 8 for p in recent)
        ):
            phase, reason = "rally", "observed_transfer"
        elif state == "rally" and gap >= 0.45:
            phase, reason = "settling", "await_reply"
        elif state == "settling" and gap > 4:
            phase, reason = "preparation", "no_supported_return"
        else:
            continue
        yield dict(at=ready, phase=phase, reason=reason)
        state, since = phase, ready
    if pending:
        raise ValueError("Publication after end of input")


def resolve(optical, baseline):
    """Apply the phase rules to a matching provisional journal."""
    policy = json.loads((baseline / "startup.json").read_bytes())
    summary = json.loads((baseline / "summary.json").read_bytes())
    data = (baseline / "events.jsonl").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    mode = policy["mode"]
    if (
        policy.get("schema") != "quartet-start-v1"
        or policy.get("scoreEligible") is not False
        or mode not in ("flight", "exchange")
        or summary.get("schema") != f"quartet-{mode}-v1"
        or summary.get("scoreEligible") is not False
        or not digest == policy["forecastSha256"] == summary["forecastSha256"]
        or summary["opticalSha256"] != hashlib.sha256(optical.read_bytes()).hexdigest()
    ):
        raise ValueError("Expected a matching automatic quartet run")
    tape = Tape(optical)
    proposals = list(map(json.loads, data.splitlines()))
    if not tape.times or any(
        e.get("scoreEligible") is not False
        or e.get("manual")
        or not e["t"] <= e["availableAt"] <= tape.ready[-1]
        for e in proposals
    ):
        raise ValueError("Invalid provisional stream")
    if mode == "flight":
        events = refine(tape, proposals)
        unchanged = {e["t"] for e in events}
        excluded = [
            dict(q, reason="low_reception_pending")
            for q in proposals
            if q["t"] not in unchanged
        ]
    else:
        extra, _, _ = gate(optical, list(rescue(tape)))
        events, excluded = reconcile(tape, proposals, extra)
    if any(e["availableAt"] < policy["latchedAt"] for e in events):
        raise ValueError("Publication before mode selection")
    if summary["opticalSha256"] != hashlib.sha256(optical.read_bytes()).hexdigest():
        raise ValueError("Camera input changed")
    return tape, events, excluded, policy


def publish(optical, baseline, output):
    tape, events, excluded, policy = resolve(optical, baseline)
    states = list(timeline(tape, events, excluded))
    result = dict(
        schema="quartet-phases-v1",
        scoreEligible=False,
        simulated=rig_input.simulated(),
        mode=policy["mode"],
        sourceJournalSha256=policy["forecastSha256"],
        opticalSha256=hashlib.sha256(optical.read_bytes()).hexdigest(),
        events=len(events),
        reasons=Counter(e["reason"] for e in excluded),
        forecastSha256=write(output / "events.jsonl", events),
        excludedSha256=write(output / "excluded.jsonl", excluded),
        phaseSha256=write(output / "phases.jsonl", states),
    )
    (output / "summary.json").write_text(json.dumps(result, indent=2))
    return result


def judge(optical, training, output, *, wait_for_players=False):
    from .plai_rig_auto import judge as provisional

    output.mkdir(parents=True, exist_ok=False)
    provisional(optical, training, output / "candidates", wait_for_players=wait_for_players)
    return publish(optical, output / "candidates", output)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("optical", "training", "output"):
        cli.add_argument(key, type=Path)
    print(json.dumps(judge(**vars(cli.parse_args())), indent=2))
