"""Reconsider ambiguous finishes on the quartet release clock.

A side-looking camera can contain only part of a high lob or low skid.
These are tentative disappearance cues, never verified wall contacts.
"""

import json
from bisect import bisect_left, bisect_right
from collections import Counter

from . import (
    plai_wall_arrival,
    plai_wall_gap,
    plai_wall_review,
    plai_wall_seam,
    rig_input,
)
from .plai_between import filter_feeds
from .plai_convergence import recover as convergence
from .plai_corner_drop import recover as corner_recover
from .plai_detached import reconsider
from .plai_exchange_tail import recover as exchange_tail
from .plai_finish import high_exit, short_finish, stranded, wide_cross
from .plai_follow_end import recover as follow_end
from .plai_glint import relink
from .plai_hidden_wall import recover as hidden_wall
from .plai_identity import Identity
from .plai_live_return import filter_returns
from .plai_lob_track import recover as lob_recover
from .plai_low_exit import recover as low_exit
from .plai_net_path import recover as net_recover
from .plai_net_review import filter_net
from .plai_phases import WEAK, bursts, reconcile, smaller_half, timeline
from .plai_post_drop import recover as post_recover
from .plai_post_rebound import recover as post_rebound
from .plai_quiet_tail import recover as quiet_tail
from .plai_reception import airborne_loss, reception
from .plai_repeat_serve import filter_replays
from .plai_rig_exchange import Tape, winner
from .plai_rig_judge import write
from .plai_rig_opening import gate
from .plai_short_overhead import recover as short_overhead
from .plai_spare_ball import filter_spares
from .plai_stereo_plane import recover as stereo_recover
from .plai_terminal_gap import recover as terminal_gap
from .plai_two_drops import recover as two_drops
from .plai_wall_return import wall_return

WATCH = WEAK | {"lateral_low", "quiet_after_exchange", "edge_drop"}


def guard(tape, event, previous=None):
    """A short transfer or renewed high flight may contradict a weak ending."""
    kind = event["evidence"]
    if airborne_loss(tape, event):
        return event, "airborne_uncertain"
    if kind not in WATCH:
        return event, None
    t = event["t"]
    duration = t - event["start"]
    before = tape.through(t - 4, t)
    if duration < 2 and kind.startswith(("angular_", "edge_", "lost_flight")):
        return event, "short_transfer"
    if (
        duration < 3
        and sum(p.pitch > 12 for p in before) < 4
        and (kind != "lateral_low" or (previous is not None and t - previous < 8))
    ):
        return event, "low_feed"
    i = bisect_right(tape.ready, event["availableAt"])
    if not i:
        raise ValueError("Missing exposure")
    stop = t + 2.6
    through = tape.times[i - 1]
    seen = tape.through(t + 0.25, min(through, stop))
    # Wait only if there is a hint of renewed activity. A truncated
    # buffer cannot satisfy that wait.
    if through < stop and (
        any(p.pitch > 12 for p in seen)
        or (0 < len(seen) <= 3 and len(tape.through(t - 10, t)) < 90)
    ):
        deadline = tape.release(stop)
        if deadline is None:
            return None, None
        event = dict(event, availableAt=deadline)
        seen = tape.through(t + 0.25, stop)
    high = sum(p.pitch > 15 for p in seen)
    if high >= 4 and (high >= 0.6 * len(seen) or smaller_half(seen) >= 2):
        return event, "rally_continues"
    return event, None


def wide(tape):
    """A transfer followed by a lateral disappearance in a sparse rally."""
    for group in bursts(tape.rows):
        if len(group) < 5:
            continue
        first, last = group[0], group[-1]
        t = last.t
        if abs(last.az) < 40:
            continue
        ready = tape.release(t + 2.1)
        if ready is None:
            continue
        tail = tape.through(t, t + 2.1)[1:]
        if len(tail) > 4 or any(p.pitch > 12 for p in tail):
            continue
        prior = tape.through(t - 10, first.t)[:-1]
        other = [p for p in prior if p.side != last.side]
        if len(other) < 5 or len(prior) + len(group) > 90:
            continue
        lag = first.t - other[-1].t
        low = min(p.pitch for p in group)
        if abs(last.az) > 75 and low < -4 and last.pitch < 0:
            # A low streak reaching the edge after a crossing, or a skid
            # across the receiver's half following a high defensive shot.
            if lag > 1.5 and not (
                abs(last.az - first.az) > 50
                and len(prior) >= 30
                and max(p.pitch for p in prior) > 28
            ):
                continue
            kind = "low_wide_exit"
        elif (
            last.pitch > 32
            and last.pitch - first.pitch > 6
            and low > 5
            and len(other) >= 8
            and lag <= 1.2
            and len(group) >= 8
        ):
            kind = "high_wide_exit"
        elif (
            abs(last.az) > 70
            and first.pitch - last.pitch > 15
            and first.pitch > 20
            and abs(last.az - first.az) > 30
            and lag <= 1.5
            and not tail
        ):
            kind = "falling_wide_exit"
        else:
            continue
        yield {
            "t": t,
            "start": prior[0].t,
            "availableAt": ready,
            "side": winner(last.side),
            "evidence": kind,
            "scoreEligible": False,
            "confirmed": False,
            "confidence": "review",
        }


def late_reply(tape, event, *, high_exit=False):
    """Optionally extend a sparse ending by one second on the release clock.

    Wait even when the extra frames are empty. Otherwise the publication
    time itself would reveal whether the next shot is about to arrive.
    """
    if not high_exit and event["evidence"] not in WEAK | {"quiet_after_exchange"}:
        return event, None
    issued = event["availableAt"]
    i = bisect_right(tape.ready, issued) - 1
    if i < 0:
        raise ValueError("Missing exposure")
    through = tape.times[i]
    if len(tape.through(event["t"] + 0.2, through)) > 6:
        return event, None
    j = bisect_left(tape.ready, issued + 1)
    if j == len(tape.ready):
        return None, None
    updated = dict(event, availableAt=tape.ready[j], initialDeadline=issued)
    rows = tape.through(through, tape.times[j])
    if rows and rows[0].t == through:
        rows = rows[1:]
    for group in bursts(rows):
        if len(group) < 5:
            continue
        peak = max(p.pitch for p in group)
        if peak >= 20 and peak - min(p.pitch for p in group) >= 12:
            return updated, "rally_continues"
    return updated, None


def _prefer_tracked_lob(candidates):
    """Break only an exact tie between a lost ball and its observed descent.

    A later proposal cannot change an earlier decision. Keep the order of
    unrelated proposals, even those released by the same camera packet.
    """
    lost = {}
    ordered = sorted(candidates, key=lambda p: p["availableAt"])
    for i, event in enumerate(ordered):
        stamp = event["availableAt"], event["t"]
        if event["evidence"] == "lost_flight":
            lost.setdefault(stamp, i)
        elif event["evidence"] == "descending_lob_after_gap" and stamp in lost:
            j = lost.pop(stamp)
            ordered[j], ordered[i] = event, ordered[j]
    return ordered


def _early_exchange(event):
    """Allow a high reply to come back into view after several crossings."""
    return (
        rig_input.simulated()
        and event["evidence"] == "low_after_return"
        and event.get("early")
        and event.get("halves", 0) >= 4
        and not any(
            event.get(k) for k in ("serve", "weakServe", "confirmed", "scoreEligible")
        )
    )


def resolve(tape, events, extra, excluded, *, wait_for_reply=False):
    pending = []
    removed = list(excluded)
    previous = None
    for q in events:
        e, reason = guard(tape, q, previous)
        previous = q["t"]
        if e and not reason and (wait_for_reply or _early_exchange(e)):
            e, reason = late_reply(tape, e)
        if reason:
            removed.append(dict(e, reason=reason))
        elif e:
            pending.append(e)
    return _merge(pending, extra, removed)


def _merge(pending, extra, removed):
    calls = []
    for e in _prefer_tracked_lob(pending + extra):
        if calls and (
            e["t"] - calls[-1]["t"] < 4 or e["availableAt"] <= calls[-1]["availableAt"]
        ):
            removed.append(dict(e, reason="same_exchange"))
        else:
            calls.append(e)
    return calls, sorted(removed, key=lambda p: p["availableAt"])


def retry(tape, events, excluded):
    """A coherent opposite-side reply vetoes a proposed quiet break.

    Reapply the existing arbitration to allow a later finish which the
    early quiet call had suppressed. No rejected call is backdated.
    """
    keep = []
    rejected = []
    for q in events:
        if q["evidence"] == "quiet_after_exchange":
            after = tape.through(q["t"], q["t"] + 2.3)[1:]
            if sum(p.pitch > 0 and winner(p.side) != q["side"] for p in after) >= 4:
                rejected.append(dict(q, reason="rally_continues"))
                continue
        keep.append(q)
    if not rejected:
        return events, excluded
    prior = [
        {k: v for k, v in q.items() if k != "reason"}
        for q in excluded
        if q["reason"] == "same_exchange"
    ]
    proposals, again = reconcile(tape, keep, prior)
    return proposals, [
        q for q in excluded if q["reason"] != "same_exchange"
    ] + rejected + again


def refine(
    optical, dest, summary, events, excluded, latched,
    *, wait_for_reply=False, experimental_endings=False,
):
    identity = Identity()
    tape = Tape(optical, identity=identity)
    linked = identity.augment(tape)
    # Keep the original latch. Later quartet observations can support
    # additional calls only at their own publication deadlines.
    if summary["mode"] == "flight":
        extra = [
            e
            for e in (*post_rebound(linked), *quiet_tail(linked))
            if e["availableAt"] >= latched
        ]
        removed = list(excluded)
        if rig_input.simulated():
            from .plai_flight_support import (
                formations,
                rising_reply,
                settled,
                supplemental,
            )

            times = list(formations(optical))
            kept = []
            for event in events:
                if settled(times, event["t"]) and rising_reply(tape, event):
                    removed.append(dict(event, reason="rally_continues"))
                else:
                    kept.append(event)
            events = kept
            supported = list(supplemental(optical, tape, times, latched))
            supported.extend(e for e in follow_end(tape) if e["availableAt"] >= latched)
            supported.sort(key=lambda e:e["availableAt"])
            supported, _, _ = gate(optical, supported)
            supported, removed = resolve(tape, supported, [], removed)
            supported, removed = filter_feeds(optical, supported, removed)
            supported, removed = filter_spares(
                tape, supported, removed, check_repeats=True
            )
            supported, removed = filter_replays(tape, supported, removed)
            extra.extend(supported)
        calls, removed = _merge(events, extra, removed)
        return _publish(dest, summary, identity, tape, calls, removed)
    virtual = rig_input.simulated()
    extra_ends = (
        [*terminal_gap(tape), *hidden_wall(optical, tape), *follow_end(tape)]
        if virtual else []
    )
    if virtual and experimental_endings:
        from . import (
            plai_edge_review,
            plai_flank,
            plai_high_return,
            plai_mesh_cutoff,
            plai_mono_reply,
            plai_mono_skip,
            plai_near_stop,
            plai_oblique,
            plai_rear_flight,
            plai_return_net,
            plai_side_turn,
        )
        from .plai_wing import recover as deep_ends

        extra_ends.extend(deep_ends(tape))
        extra_ends.extend(plai_edge_review.recover(tape))
        extra_ends.extend(plai_mesh_cutoff.recover(tape))
        extra_ends.extend(plai_oblique.recover(tape, optical))
        extra_ends.extend(plai_return_net.recover(tape))
        extra_ends.extend(plai_flank.recover(tape, optical))
        extra_ends.extend(plai_near_stop.recover(tape, optical))
        extra_ends.extend(plai_rear_flight.recover(tape, optical))
        extra_ends.extend(plai_side_turn.recover(tape))
        extra_ends.extend(plai_high_return.recover(tape, optical))
        extra_ends.extend(plai_mono_reply.recover(tape, optical))
        extra_ends.extend(plai_mono_skip.recover(tape, optical))
    proposals = sorted(
        [
            *wide(tape),
            *reception(tape),
            *stranded(tape),
            *high_exit(tape),
            *wide_cross(tape),
            *short_finish(tape),
            *net_recover(linked),
            *post_recover(linked),
            *relink(linked),
            *wall_return(linked),
            *two_drops(linked),
            *lob_recover(linked),
            *stereo_recover(linked),
            *corner_recover(linked),
            *exchange_tail(linked),
            *short_overhead(linked),
            *convergence(linked, optical),
            *low_exit(linked),
            *post_rebound(linked),
            *quiet_tail(linked),
            *extra_ends,
        ],
        key=lambda q: q["availableAt"],
    )
    extra, _, _ = gate(optical, [e for e in proposals if e["availableAt"] >= latched])
    events, excluded = retry(tape, events, excluded)
    calls, removed = resolve(
        tape, events, extra, excluded, wait_for_reply=wait_for_reply
    )
    calls, removed = filter_feeds(optical, calls, removed)
    calls = [reconsider(tape, event) for event in calls]
    calls = plai_wall_review.recheck(optical, tape, calls)
    calls = [plai_wall_seam.reconsider(tape, e) for e in calls]
    calls, removed = filter_spares(tape, calls, removed, check_repeats=virtual)
    if virtual:
        calls, removed = review_post_gaps(optical, tape, calls, removed)
        calls = plai_wall_arrival.recheck(optical, tape, calls)
        calls, removed = filter_replays(tape, calls, removed)
        calls, removed = review_lobs(tape, calls, removed)
        calls, removed = filter_returns(tape, calls, removed)
        calls, removed = filter_net(
            optical, tape, calls, removed, guard_pickups=experimental_endings
        )
        if experimental_endings:
            from .plai_air_guard import filter_airborne
            from .plai_continues import filter_continuation
            from .plai_late_volley import filter_volley
            from .plai_service_ball import filter_handling
            from .plai_service_reset import filter_resets
            from .plai_wall_suspect import filter_suspect
            from .plai_warmup import filter_warmup

            calls = plai_edge_review.recheck(tape, calls)
            calls, removed = filter_volley(tape, calls, removed)
            calls, removed = filter_resets(optical, tape, calls, removed)
            calls, removed = filter_warmup(optical, calls, removed)
            calls, removed = plai_near_stop.filter_replies(tape, calls, removed)
            calls, removed = filter_continuation(tape, calls, removed)
            calls, removed = filter_handling(tape, optical, calls, removed)
            calls, removed = filter_suspect(tape, calls, removed)
            calls, removed = filter_airborne(tape, optical, calls, removed)
    return _publish(dest, summary, identity, tape, calls, removed)


def review_lobs(tape, calls, removed):
    """A player stop before a high outgoing ball cannot confirm its ending.

    Check at the final gate so a weaker proposal for the same flight
    cannot bypass the wait. The height field is the vertical component
    of a unit direction. 0.5 corresponds to 30 degrees of elevation.
    """
    kept, rejected = [], list(removed)
    for q in calls:
        if (
            q["evidence"] == "interrupted_return"
            and q.get("height", 0) > 0.5
            and q.get("toward", 0) >= 2
            and q.get("motionPeak") is not None
            and q["motionPeak"] < q["t"]
            and q["availableAt"] - q["t"] < 3
            and not any(q.get(k) for k in ("confirmed", "scoreEligible", "impact"))
        ):
            q, reason = late_reply(tape, q, high_exit=True)
            if q is None:
                continue
            if reason:
                rejected.append(dict(q, reason=reason))
                continue
        if kept and q["availableAt"] <= kept[-1]["availableAt"]:
            rejected.append(dict(q, reason="same_exchange"))
        else:
            kept.append(q)
    return kept, sorted(rejected, key=lambda e: e["availableAt"])


def review_post_gaps(optical, tape, calls, removed):
    """Keep the original publication order when a post hides a side rebound."""
    kept, rejected = [], list(removed)
    for call in calls:
        if plai_wall_gap.approaching_post(tape, call):
            rejected.append(dict(call, reason="rally_continues"))
        else:
            kept.append(call)
    extra = plai_wall_gap.review(optical, tape, removed)
    return _merge(kept, extra, rejected)


def _publish(dest, summary, identity, tape, calls, removed):
    transitions = [
        dict(e, reason="one_side_handling")
        if e["reason"] in ("low_feed", "short_transfer")
        else e
        for e in removed
    ]
    states = list(timeline(tape, calls, transitions))
    dest.mkdir()
    data = dict(
        summary,
        identity=identity.stats,
        phaseOnlySha256=summary["forecastSha256"],
        events=len(calls),
        reasons=Counter(e["reason"] for e in removed),
        forecastSha256=write(dest / "events.jsonl", calls),
        phaseSha256=write(dest / "phases.jsonl", states),
        excludedSha256=write(dest / "excluded.jsonl", removed),
    )
    (dest / "summary.json").write_text(json.dumps(data, indent=2))
