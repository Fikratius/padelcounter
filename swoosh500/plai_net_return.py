"""Provisional same-side low returns across the net blind strip. No labels."""

import itertools
import math
from statistics import median


def approach(track):
    for i, q in sorted(track.items()):
        if not (0.1 < q["depth"] < 1.9 and 0.15 < q["height"] < 1.4):
            continue
        samples = [track[j] for j in range(i - 4, i + 1) if j in track]
        if len(samples) < 3 or i - 1 not in track:
            continue
        x, y, z = q["depth"], q["lateral"], q["height"]

        def rate(name, q=q, samples=samples):
            return median((q[name] - p[name]) / (q["t"] - p["t"]) for p in samples[:-1])

        u, v = rate("depth"), rate("lateral")
        w = median(
            (z - p["height"]) / (q["t"] - p["t"]) - 4.905 * (q["t"] - p["t"])
            for p in samples[:-1]
        )
        if not (-34 < u < -4 and abs(v) < 18 and abs(w) < 10):
            continue
        if any(
            a["depth"] <= b["depth"]
            or math.dist(
                [a[k] for k in ("depth", "lateral", "height")],
                [b[k] for k in ("depth", "lateral", "height")],
            )
            > 38 * (b["t"] - a["t"])
            for a, b in itertools.pairwise(samples)
        ):
            continue
        if any(
            abs(p["depth"] - x - u * (p["t"] - q["t"])) > 0.23
            or abs(p["lateral"] - y - v * (p["t"] - q["t"])) > 0.22
            or abs(
                p["height"] - z - w * (p["t"] - q["t"]) + 4.905 * (p["t"] - q["t"]) ** 2
            )
            > 0.10
            for p in samples
        ):
            continue
        dt = (0.0325 - x) / u
        h = z + dt * w - 4.905 * dt * dt
        y0 = y + v * dt
        if not (0.01 < dt < 0.16 and 0.13 < h < 0.825 and abs(y0) < 4.88):
            continue
        yield q["t"] + dt, q["side"], h, y0, -u, v, w - 9.81 * dt, samples


def low_return(tracks, deadline):
    final = []
    for lens in tracks.values():
        for t, side, h, y0, speed, tangent, vertical, source in approach(lens):
            # Fixed deadline for all candidate flights. No evidence after release.
            stop = math.ceil((t + 0.62) * 30)
            available = stop / 30 + 0.30
            if available > deadline + 1e-8:
                continue
            visible = []
            for track in tracks.values():
                rows = [
                    track[j]
                    for j in range(math.ceil((t + 0.025) * 30), stop + 1)
                    if j in track and track[j]["readyAt"] <= available + 1e-8
                ]
                visible.append(rows)
            if (
                len({p["t"] for rows in visible for p in rows if p["side"] != side})
                >= 2
            ):
                continue
            if any(p["height"] > 0.99 for rows in visible for p in rows):
                continue
            for rows in visible:
                if len(rows) < 4 or rows[0]["side"] != side:
                    continue
                for j in range(len(rows) - 3):
                    points = rows[j : j + 4]
                    if any(
                        b["t"] - a["t"] > 0.07 for a, b in itertools.pairwise(points)
                    ):
                        continue
                    if (
                        max(q["height"] for q in points) > 0.53
                        or min(q["height"] for q in points) > 0.24
                    ):
                        continue
                    if points[-1]["depth"] - points[0]["depth"] < 0.065:
                        continue
                    if any(
                        b["depth"] - a["depth"] < -0.045
                        for a, b in itertools.pairwise(points)
                    ):
                        continue
                    compatible = True
                    for q in points:
                        dt = q["t"] - t
                        if (
                            not 0.05 < dt < 0.64
                            or not 0.035 * speed * dt - 0.06
                            < q["depth"] - 0.0325
                            < 0.30 * speed * dt + 0.10
                        ):
                            compatible = False
                        # Lateral velocity retains its sign and is attenuated by the mesh.
                        offset = q["lateral"] - y0
                        if (
                            abs(offset - 0.42 * tangent * dt)
                            > 0.30 + 0.34 * abs(tangent) * dt
                        ):
                            compatible = False
                        if q["height"] > h + 0.10:
                            compatible = False
                        if (
                            q["height"]
                            < h + min(vertical, 0) * dt - 4.905 * dt * dt - 0.20
                        ):
                            compatible = False
                    if not compatible:
                        continue
                    final.append(
                        {
                            "t": t,
                            "side": side,
                            "planeHeight": h,
                            "planeY": y0,
                            "normalSpeed": speed,
                            "availableAt": available,
                            "surface": "net",
                            "method": "same_side_return",
                            "camera": source[-1]["camera"],
                            "exitCamera": points[0]["camera"],
                            "observed": False,
                            "scoreEligible": False,
                            "supportIds": [q["observationId"] for q in source + points],
                        }
                    )
                    break
    last = -1
    for q in sorted(final, key=lambda p: (p["availableAt"], p["t"])):
        if q["t"] - last < 0.35:
            continue
        yield q
        last = q["t"]
