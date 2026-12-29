"""Screen out a one-tick jump to an unrelated spot on the native PLAI grid.

All data are measured in 960x540 masked frames at 30 Hz, offline. The
existing source tracker allows 62 px per tick between consecutive spots.
When both links break this limit, require a coherent longer path before
dropping the isolated candidate. Keep sharp turns, truncated sequences and
ambiguous paths. Never interpolate or create a fresh detection.
"""

from math import hypot

MAX_STEP = 62.0


def _velocity(a, b):
    dt = b["frame"] - a["frame"]
    return (b["x"] - a["x"]) / dt, (b["y"] - a["y"]) / dt


def _agrees(u, v):
    speed = max(hypot(*v), hypot(*u))
    return (
        0.7 <= speed <= MAX_STEP
        and u[0] * v[0] + u[1] * v[1] > 0
        and hypot(u[0] - v[0], u[1] - v[1]) <= 1.4 + 0.2 * speed
    )


def _support(a, b, c, bridge):
    if not (a["frame"] + 1 == b["frame"] == c["frame"] - 1):
        return False
    return _agrees(_velocity(a, b), bridge) and _agrees(_velocity(b, c), bridge)


def clean(tracks):
    drops = set()
    for i in range(1, len(tracks) - 1):
        a, b, c = tracks[i - 1 : i + 2]
        if not (a["frame"] + 1 == b["frame"] == c["frame"] - 1):
            continue
        if min(hypot(*_velocity(a, b)), hypot(*_velocity(b, c))) <= MAX_STEP:
            continue
        # Two competing paths may alternate. A spot reachable again two
        # frames away is not isolated. Avoid deleting real ball evidence
        # on either path while both identities remain plausible.
        if any(
            abs(tracks[k]["frame"] - b["frame"]) == 2
            and hypot(*_velocity(tracks[k], b)) <= MAX_STEP
            for k in (i - 2, i + 2)
            if 0 <= k < len(tracks)
        ):
            continue
        bridge = _velocity(a, c)
        if not 0.7 <= hypot(*bridge) <= 0.75 * MAX_STEP:
            continue
        left = i >= 3 and _support(*tracks[i - 3 : i], bridge)
        right = i + 3 < len(tracks) and _support(*tracks[i + 1 : i + 4], bridge)
        if left or right:
            drops.add(i)
    return [q for i, q in enumerate(tracks) if i not in drops]


def _on_ray(camera, base, point, index, step):
    """Estimate range on a real source ray from a short, uninterrupted flight."""
    import numpy as np

    from .plai_flash_scene import physical, project

    ids = [index + k * step for k in (2, 3, 4)]
    if min(ids) < 0 or max(ids) >= len(base) or not np.isfinite(base[ids]).all():
        return
    a, b, c = base[ids]
    gravity = np.array([0.0, 0.0, -9.81 / 900])
    if (
        not 3 < 30 * np.linalg.norm(a - b) < 42
        or 30 * np.linalg.norm(c - 2 * b + a - gravity) > 2
    ):
        return
    # Centred acceleration over two ticks each side of a.
    expected = 2 * a - c + 4 * gravity
    ray = point - camera.center
    if np.linalg.norm(ray) < 0.01:
        return
    depth = np.dot(expected - camera.center, ray) / np.dot(ray, ray)
    result = camera.center + ray * depth
    if depth <= 0 or not physical(np.stack([result, expected])):
        return
    if (
        np.linalg.norm(result - expected) <= 0.08
        and np.linalg.norm(result - point) <= 0.6
        and np.linalg.norm(
            np.diff(project(camera, np.stack([expected, point])), axis=0)
        )
        <= 3
    ):
        return result


def recover(camera, scene, alternate, skipped):
    """Add observations beside isolated jumps without refitting unrelated rallies.

    The auxiliary depth model is fit on the filtered track. It may shift
    estimates across the entire video, including distant frames. Copy only
    measured neighbouring proposals that still fit the *original* geometry.
    Never overwrite a position or invent the absent centre on a skipped tick.
    """
    import numpy as np

    from .plai_scene_extend import accept

    current = scene["positions"]
    if len(current) != len(alternate["positions"]):
        raise ValueError("Different scene lengths")
    times = np.array([t for t, _ in current])
    base = np.array([xyz if xyz is not None else [np.nan] * 3 for _, xyz in current])
    nearby = {k for i in skipped for k in range(max(0, i - 4), min(i + 5, len(times)))}
    proposals = {}
    for i in sorted(nearby - skipped):
        stamp, point = alternate["positions"][i]
        if stamp != times[i]:
            raise ValueError("Different exposure timestamps")
        if current[i][1] is not None or point is None:
            continue
        method = alternate["provenance"][i]
        if method not in ("gravity_anchor", "bearing_with_depth_prior"):
            raise ValueError("Only measured source rays are allowed")
        proposals[i] = np.asarray(point)
        if method == "bearing_with_depth_prior":
            for step in (-1, 1):
                if i + step not in skipped:
                    continue
                adjusted = _on_ray(camera, base, proposals[i], i, step)
                if adjusted is not None:
                    proposals[i] = adjusted
                    break
    # A rejection changes the neighbour set. Require agreement again after
    # each removal, including across the newly exposed gap.
    while proposals:
        accepted = accept(times, base, proposals)
        if len(accepted) == len(proposals):
            break
        proposals = accepted
    count = scene["coverage"]
    for i, point in proposals.items():
        current[i][1] = point.tolist()
        method = scene["provenance"][i] = alternate["provenance"][i]
        count[
            "gravityAnchors" if method == "gravity_anchor" else "estimatedDepths"
        ] += 1
    count["renderedPositions"] += len(proposals)
    count["isolatedJumpCandidates"] = len(skipped)
    count["restoredBesideJumps"] = len(proposals)
