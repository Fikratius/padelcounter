"""A delayed, same-lens scale check on previously unestimated rays.

Fits ending at distinct captures overlap, so their agreement does not imply
independence. Only interpolate inside their shared measured support. Never
extrapolate a disappearance or change an already published position.
"""

from math import dist, expm1
from statistics import median

from .plai_causal_depth import DRAG, G


def add_votes(pending, history, fit):
    """Back-project each accepted ballistic fit only onto its own input rays."""
    if fit["method"] != "gravity_only":
        return
    ids = set(fit["supportIds"])
    samples = [
        (t, rays[0])
        for t, rays in history
        if len(rays) == 1 and rays[0]["observationId"] in ids
    ]
    if len(samples) != len(ids):
        return
    centre = (fit["side"] * fit["depth"], fit["lateral"], fit["height"])
    for t, r in samples:
        if t not in pending:
            continue
        ray, choices = pending[t]
        if ray["observationId"] != r["observationId"] or "gravity" in choices:
            continue
        dt = t - fit["t"]
        travel = -expm1(-DRAG * dt) / DRAG
        x, y, z = [v + w * travel for v, w in zip(centre, fit["velocity"])]
        z -= G * (dt - travel) / DRAG
        if not (0.08 <= x * r["side"] <= 10 and abs(y) <= 5 and 0.032 <= z <= 7):
            continue
        length = dist(r["origin"], (x, y, z))
        point = [o + d * length for o, d in zip(r["origin"], r["direction"])]
        error = dist(point, (x, y, z))
        noise = r["angularSigma"] * length
        if noise <= 0 or error > max(0.012, 2 * noise):
            continue
        change = max(dist(q["direction"], r["direction"]) for _, q in samples)
        choices.setdefault("votes", []).append((fit, length, error / noise, change))


def consensus(t, ray, votes):
    """Conservative interpolation for elevated arcs with observable curvature."""
    if len(votes) < 3 or votes[-1][0]["t"] - votes[0][0]["t"] < 0.1 - 1e-8:
        return
    fits, lengths, errors, change = zip(*votes)
    size = median(lengths)
    if (
        size > 7.0
        or max(lengths) - min(lengths) > 0.6
        or median(fit["sigma"] for fit in fits) > 0.3
        or median(errors) > 0.75
        or median(change) < 0.15
    ):
        return
    x, y, z = [o + d * size for o, d in zip(ray["origin"], ray["direction"])]
    if z < 1.2:
        return
    support = dict.fromkeys(
        k
        for fit in fits
        for k in [*fit["supportIds"], fit["observationId"]]
        if k != ray["observationId"]
    )
    return {
        "t": t,
        "side": ray["side"],
        "camera": ray["camera"],
        "depth": x * ray["side"],
        "lateral": y,
        "height": z,
        "method": "gravity_consensus",
        "fitCount": len(votes),
        "rangeSpread": max(lengths) - min(lengths),
        "observationId": ray["observationId"],
        "supportIds": list(support),
        "scoreEligible": False,
        "observed": False,
    }
