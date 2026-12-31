"""Recheck a disputed outbound loss after a fixed observation window.

Only decoded, time-stamped quartet measurements enter the model. The two
votes (end of play and winning side) cannot originate a new rally or invert
a winner. Both must corroborate an already proposed loss. No future arrival
can revise a decision once the release window has closed.
"""

import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

from .plai_metric_contacts import xyz
from .plai_rig_exchange import winner
from .plai_terminal import _cross, _legs

MODEL = Path(__file__).with_name("plai_pause_model.json")
PIN = "75d9735014e77289891ee1f213887b748f11f9b40df07cfd9533621ccea0b067"


def measurements(optical, tracks, end):
    """Emit 25 measurements per half in 30 Hz release bins.

    Five optical channels, ten range channels and ten player channels.
    Two bearings may confirm the same observation. Rates are per release
    window and no global normalisation looks at the rest of the match.
    """
    n = math.floor(end * 30)
    a = np.zeros((n, 2, 25))
    last = {}
    with optical.open() as f:
        next(f)
        for row in map(json.loads, f):
            k = round(row["readyAt"] * 30)
            if k >= n:
                continue
            for b in row["candidates"]:
                s = int(b["side"] == 1)
                _, y, z = b["direction"]
                e = a[k, s]
                e[0] = 1
                e[1] += 1
                e[2] += z < -0.06
                e[3] += z > 0.21
                e[4] += abs(y) > 0.55
            if not row.get("players"):
                continue
            p = row["players"]
            stamp = round(max(p["readyAt"], row["readyAt"]) * 30)
            if stamp >= n or p["readyAt"] > row["readyAt"]:
                continue
            for s in (0, 1):
                people = [
                    (x["xy"][0], abs(x["xy"][1] - 10))
                    for x in p["players"]
                    if x["observed"] and x["side"] == s * 2 - 1
                ]
                if not people:
                    continue
                e = a[stamp, s]
                e[15] = len(people)
                d = [q[1] for q in people]
                e[16] = min(d)
                e[17] = max(d)
                e[18] = sum(y < 3.5 for y in d)
                e[19] = sum(y > 6.5 for y in d)
                e[20] = abs(people[0][0] - people[-1][0])
                t = p["t"]
                if s in last and 0 < t - last[s][0] < 0.35:
                    dt = t - last[s][0]
                    steps = [
                        min(math.dist(x, y) for y in last[s][1]) / dt for x in people
                    ]
                    e[21] = sum(min(v, 5) for v in steps)
                    e[22] = sum(v < 0.55 for v in steps)
                    e[23] = sum(1.7 < v < 6 for v in steps)
                    e[24] = sum(v > 6 for v in steps)
                last[s] = (t, people)
    for tr in tracks.values():
        for i, b in tr.items():
            k = round(b["readyAt"] * 30)
            if k >= n:
                continue
            s = int(b["side"] == 1)
            e = a[k, s]
            depth, h = b["depth"], b["height"]
            e[5] += 1
            e[6] += depth < 2
            e[7] += depth > 7
            e[8] += h < 0.55
            e[9] += h > 2.5
            e[10] += abs(b["lateral"]) > 3.7
            if i - 2 in tr:
                prev = tr[i - 2]
                speed = math.dist(xyz(prev), xyz(b)) * 15
                e[11] += 4 < speed < 30
                e[12] += 10 < speed < 30
                e[13] += depth - prev["depth"] > 0.2
                e[14] += prev["depth"] - depth > 0.2
    return a


def design(a):
    t = np.arange(0, len(a) - 99, 6)
    c = np.vstack([np.zeros((1, 2, a.shape[-1])), a.cumsum(axis=0)])

    def features(i, j):
        return (c[(t + j * 6 + 9).clip(0)] - c[(t + i * 6 + 9).clip(0)]) / (j - i)

    intervals = [
        (-35, -15),
        (-15, -6),
        (-6, -2),
        (-2, 2),
        (2, 6),
        (6, 10),
        (10, 15),
        (-22, 0),
        (0, 15),
    ]
    xs = np.stack([features(i, j) for i, j in intervals], axis=1)

    # Sum and minimum are invariant to a change of ends. Winner features
    # retain both halves, later evaluated in both orientations.
    both = np.concatenate([xs.sum(2), xs.min(2)], axis=2)
    return t / 30, both.reshape(len(t), 450), xs.reshape(len(t), 450)


def infer(model, timing, sides):
    def expit(x):
        return 1 / (1 + np.exp(-x.clip(-700, 700)))

    scores = np.full(len(timing), model["bias"], dtype=float)
    timing = timing.astype(np.float32)
    for tree in model["trees"]:
        feature, threshold, left, right, value = map(np.asarray, tree)
        ids = np.zeros(len(scores), dtype=int)
        for _ in range(3):
            go_left = timing[np.arange(len(ids)), feature[ids]] <= threshold[ids]
            ids = np.where(left[ids] < 0, ids, np.where(go_left, left[ids], right[ids]))
        scores += value[ids]
    logits = sides @ np.asarray(model["side"])
    return expit(scores), expit(logits)


def load_model():
    data = MODEL.read_bytes()
    if hashlib.sha256(data).hexdigest() != PIN:
        raise ValueError("Pause model digest mismatch")
    return json.loads(data)


def predict(optical, tracks, end):
    samples = measurements(optical, tracks, end)
    t, x, y = design(samples)
    seen = (samples[:, :, 15] >= 2).all(axis=1)
    return t, *infer(load_model(), x, y), seen


def _outbound(tracks, t, side, at):
    """The ball was moving away from the net. Never reward a proven reply."""
    left = round((t - 0.7) * 30)
    right = round((t + 3) * 30)
    portion = {
        k: {
            i: tr[i]
            for i in range(left, right + 1)
            if i in tr and tr[i]["readyAt"] <= at
        }
        for k, tr in tracks.items()
    }
    legs = [r for r in _legs(portion) if len(r) >= 3]
    for a, b in itertools.pairwise(legs):
        if b[0]["t"] > t and _cross(a, b):
            return False
    # Require a measured, continuous outward leg at the disputed stop.
    # An incoming leg after a possible wall turn cannot establish liability.
    for leg in legs:
        segment = [r for r in leg if t - 0.35 <= r["t"] <= t + 0.04]
        if len(segment) < 5 or segment[-1]["t"] < t - 0.1:
            continue
        if segment[-1]["side"] != side:
            continue
        gain = segment[-1]["depth"] - segment[0]["depth"]
        dt = segment[-1]["t"] - segment[0]["t"]
        if gain > 0.75 and 4 <= gain / dt <= 36:
            return True
    return False


def recheck(optical, tape, tracks, rejected, latched):
    """Conservative appeal of an unconfirmed loss, never a service veto."""
    windows = None
    for q in rejected:
        if (
            q.get("reason") not in ("airborne_uncertain", "rally_continues")
            or q.get("evidence") != "lost_flight"
            or q.get("metricReason")
            or q.get("scoreEligible") is not False
            or q.get("confirmed")
            or q.get("manual")
            or q.get("impact")
            or q.get("half") not in (-1, 1)
            or q.get("side") != winner(q["half"])
            or not q.get("uniqueStop")
            or q.get("weakServe")
            or q.get("serve")
        ):
            continue
        t = q["t"]
        if t < latched:
            continue
        # The last candidate centre is at most t+1.0, using bins through
        # centre+3.3 on the release clock. Always wait for a full window.
        clock = tape.release(t + 4.3)
        if clock is None or q["availableAt"] > tape.ready[-1]:
            continue
        at = max(clock, q["availableAt"])
        if not _outbound(tracks, t, q["half"], at):
            continue
        if windows is None:
            windows = predict(optical, tracks, tape.ready[-1])
        centres, score, near, seen = windows
        # Both pairs must have been observed before and after the loss.
        # Missing players by themselves cannot be evidence of a pause.
        k = round(t * 30)
        if min(seen[max(0, k - 60) : k].sum(), seen[k : k + 60].sum()) < 2:
            continue
        possible = np.flatnonzero(abs(centres - t) <= 1)
        if not len(possible):
            continue
        i = possible[np.argmax(score[possible])]
        support = near[i] if q["side"] == "near" else 1 - near[i]
        if score[i] < 0.50 or support < 0.65:
            continue
        yield {
            "t": t,
            "start": q["start"],
            "side": q["side"],
            "availableAt": at,
            "evidence": "outbound_after_pause",
            "metricEnding": True,
            "confirmed": False,
            "scoreEligible": False,
            "confidence": "review",
            "previousReason": q["reason"],
            "pauseVote": round(float(score[i]), 6),
            "sideVote": round(float(support), 6),
            "pauseAt": float(centres[i]),
            "modelSha256": PIN,
        }
