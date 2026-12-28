"""Delay an ambiguous first low reception in the ball-only flight referee.

The near-floor end of an incoming diagonal can be the service bounce.
A high return can subsequently be out of view of the net cameras for
longer than the short low-shot timeout. Hold the proposal *before* it
can be emitted. A high drive with no observed crossing only suggests a
failed shot. The cameras cannot establish net contact from this evidence.
All times are camera-clock seconds.
"""

from bisect import bisect_left

from .plai_rig_exchange import Tape, winner

# Same confirmation interval as a high departure in plai_rig_flight.
FLIGHT_WAIT = 2.6


def _bursts(rows):
    """Split at camera-half changes and dropouts longer than four 30 Hz ticks."""
    burst = []
    for p in rows:
        if burst and (p.side != burst[-1].side or p.t - burst[-1].t > 0.14):
            if len(burst) >= 4:
                yield burst
            burst = []
        burst.append(p)
    if len(burst) >= 4:
        yield burst


def _opening(tape, end):
    """Require an isolated low launch, change of half and low diagonal arrival."""
    phases = list(_bursts(tape.through(end - 3, end)))
    if len(phases) != 2:
        return
    launch, receive = phases
    if (
        receive[-1].t != end
        or launch[-1].side == receive[0].side
        or receive[0].t - launch[-1].t > 0.5
    ):
        return
    a = [p for p in launch if p.depth > 0]
    b = [p for p in receive if p.depth > 0]
    if len(a) < 4 or len(b) < 4:
        return
    if (
        a[0].depth >= 5
        and a[-1].depth <= 2.5
        and a[0].height <= 1.5
        and b[-1].depth >= b[0].depth + 1
        and b[-1].height <= 0.5
        and a[0].lateral * b[-1].lateral < 0
        and receive[0].pitch > 5
        and receive[-1].pitch < -3
    ):
        return receive[-1].side


def _return(rows):
    """A high, descending flight away from the net, unlike a stationary drop."""
    depth = [p for p in rows if p.depth > 0]
    return (
        len(depth) >= 4
        and depth[0].height > 2
        and depth[-1].depth > depth[0].depth + 0.3
        and depth[0].height - depth[-1].height > 0.6
        and rows[0].pitch - rows[-1].pitch > 12
    )


def _drive(rows):
    """Increasing elevation with decreasing stereo distance to the net."""
    depth = [p for p in rows if p.depth > 0]
    return (
        len(depth) >= 4
        and depth[-1].depth < 2.5
        and depth[0].depth - depth[-1].depth > 0.5
        and min(p.height for p in depth) > 1.5
        and rows[-1].pitch > 30
        and rows[-1].pitch - rows[0].pitch > 6
    )


def _wait(tape, after):
    """Include even the exposure that completes the wait. No end-of-file flush."""
    i = bisect_left(tape.times, after + FLIGHT_WAIT)
    if i < len(tape.times):
        return tape.times[i], tape.ready[i]


def _resolve(tape, event, receiving):
    end = event["t"]
    first = _wait(tape, end)
    if first is None:
        return
    until, ready = first
    later = [p for p in tape.through(end, until) if p.t > end]
    if len(later) < 4:
        return dict(event, availableAt=max(ready, event["availableAt"]))
    phases = list(_bursts(later))
    if not phases:
        return  # Too much intermittent activity to call this quiet.
    # A new preparation or an uncertain return invalidates the early call.
    # Do not manufacture a replacement without a supported exchange.
    reply = phases[0]
    if reply[0].side == receiving or not _return(reply):
        return
    second = _wait(tape, reply[-1].t)
    if second is None:
        return
    until, _ = second
    # Re-segment to cover any burst straddling the first deadline.
    phases = list(_bursts(tape.through(reply[0].t, until)))
    if len(phases) != 2:
        return
    reply, drive = phases
    if drive[0].side != receiving or not _return(reply) or not _drive(drive):
        return
    tip = drive[-1]
    quiet = _wait(tape, tip.t)
    if quiet is None:
        return
    until, ready = quiet
    # Count the tip itself plus at most two isolated detections.
    if len(tape.through(tip.t, until)) > 3:
        return
    return dict(
        t=tip.t,
        start=event["start"],
        availableAt=max(ready, event["availableAt"]),
        side=winner(receiving),
        evidence="high_drive_no_cross_seen",
        heldLowAt=end,
        returnAt=reply[0].t,
        confirmed=False,
        scoreEligible=False,
        confidence="review",
    )


def refine(tape: Tape, events: list[dict]) -> list[dict]:
    """Run before publishing the provisional events from plai_rig_flight.decide."""
    proposals = []
    for event in events:
        # A cached baseline may contain proposals beyond a replay prefix.
        if bisect_left(tape.ready, event["availableAt"]) == len(tape.ready):
            continue
        if event["evidence"] == "low_stop" and not (
            event.get("confirmed") or event.get("scoreEligible")
        ):
            receiving = _opening(tape, event["t"])
            if receiving:
                event = _resolve(tape, event, receiving)
        if event is not None:
            proposals.append(event)
    # Same refractory interval as the flight referee. A held proposal
    # cannot displace an earlier publication.
    out = []
    for event in sorted(proposals, key=lambda e: e["availableAt"]):
        if not out or event["t"] - out[-1]["t"] >= 5:
            out.append(event)
    return out
