"""Offline, source-only ranging for observed flights ending in the mesh.

The renderer sees the same list of timed XYZ points as before. No impact flag,
winner, camera metadata or source pixel information is supplied to the judge.
"""

import itertools
from math import hypot

import numpy as np

from .plai_flash_scene import physical, project
from .plai_net_glide import approaches, player_artifact


def _plane(cam, frames):
    """Express a pixel as the intersection of its ray with the net plane."""
    counts = [len(row) for row in frames]
    if not sum(counts):
        return [[] for _ in frames]
    uv = np.asarray([p for row in frames for p in row])
    rays = np.c_[cam.rays(uv[:, :2]), np.ones(len(uv))] @ cam.rotation
    scale = (10 - cam.center[1]) / np.where(abs(rays[:, 1]) > 0.1, rays[:, 1], np.nan)
    scale[scale <= 0] = np.nan
    x, _, z = (cam.center + rays * scale[:, None]).T
    spots = np.c_[x, z, uv[:, 2]].tolist()
    offsets = np.cumsum([0] + counts)
    return [
        [p for p in spots[i:j] if np.isfinite(p[0])]
        for i, j in itertools.pairwise(offsets)
    ]


def _drops(rows):
    """Require a measured descent to the foot of the net after the stop."""
    for k, row in enumerate(rows):
        for a in row:
            x, z, confidence = a
            if not 0.1 < x < 9.9 or not 0.34 < z < 0.95 or confidence < 0.15:
                continue
            seq = {k: a}
            last, h = k, z
            for j in range(k + 1, min(k + 14, len(rows))):
                if j - last > 2:
                    break
                candidates = [
                    b
                    for b in rows[j]
                    if abs(b[0] - x) < 0.16
                    and -0.04 < b[1] < h + 0.032
                    and abs(b[1] - h) < 0.25 * (j - last)
                ]
                if not candidates:
                    continue
                b = min(candidates, key=lambda p: abs(p[0] - x) + abs(p[1] - h + 0.05))
                seq[j] = b
                last, h = j, b[1]
                if h < 0.085:
                    break
            if (
                len(seq) >= 6
                and h < 0.17
                and z - h > 0.27
                and max(p[2] for p in seq.values()) >= 0.33
            ):
                yield k, seq


def _fit(cam, k, seq):
    """Solve incoming velocity from gravity and a common impact depth.

    At t relative to impact, the ray from C through (u,10,v) reaches the
    ball at scale 1 + t*vy/(10-Cy). Equating X and Z to a parabola ending
    at the observed impact gives two linear constraints per measurement.
    """
    d = 10 - cam.center[1]
    x, z = cam.center[::2]
    px, pz, _ = seq[k]
    a, b = [], []
    for i, (u, v, _) in seq.items():
        if i == k:
            continue
        dt = (i - k) / 30
        a.extend([[dt, dt * (x - u) / d, 0], [0, dt * (z - v) / d, dt]])
        b.extend([u - px, v - pz + 4.905 * dt**2])
    return np.linalg.lstsq(a, b, rcond=None)[0]


def _trace(cam, rows, k, impact, velocity, limit, tolerance, refit):
    seq = {k: impact}
    px, pz, _ = impact
    x, z = cam.center[::2]
    d = 10 - cam.center[1]
    last = k
    vx, vy, vz = velocity
    for i in range(k - 1, limit - 1, -1):
        t = (i - k) / 30
        f = 1 + t * vy / d
        if last - i > 3 or not 0.17 < f < 2.15:
            break
        u = x + (px - x + t * vx) / f
        v = z + (pz - z + t * vz - 4.905 * t * t) / f
        best = min(rows[i], key=lambda e: hypot(e[0] - u, e[1] - v), default=None)
        if best is None or hypot(best[0] - u, best[1] - v) > tolerance:
            continue
        seq[i] = best
        last = i
        if refit and len(seq) in (6, 10, 14):
            vx, vy, vz = _fit(cam, k, seq)
    return seq


def _incoming(rows, cam, k, fall, *, slowdown=3):
    """Seed both depth directions. Choose by measured support and residual."""
    px, pz, _ = fall[k]
    d = 10 - cam.center[1]
    x, z = cam.center[::2]
    drift = 30 * abs(fall[max(fall)][0] - px) / (max(fall) - k)
    for j in (k - 4, k - 6):
        if j < 0:
            continue
        for u, v, _ in rows[j]:
            if not 0.055 < abs(u - px) / (k - j) < 0.7 or hypot(
                u - px, v - pz
            ) > 0.82 * (k - j):
                continue
            for seed in range(-33, 34, 6):
                dt = (j - k) / 30
                vx = ((u - px) + dt * seed * (u - x) / d) / dt
                vz = ((v - pz) + dt * seed * (v - z) / d) / dt + 4.905 * dt
                if abs(vz) > 12 or abs(vx) > 30:
                    continue
                seq = _trace(
                    cam, rows, k, fall[k], (vx, seed, vz), max(0, k - 17), 0.165, True
                )
                if len(seq) < 9:
                    continue
                seq = _trace(
                    cam, rows, k, fall[k], _fit(cam, k, seq), min(seq), 0.115, False
                )
                if len(seq) < 9:
                    continue
                vx, vy, vz = _fit(cam, k, seq)
                # The abrupt stop must be transverse to the vertical mesh.
                if (
                    not 4 < abs(vy) < 37
                    or abs(vz) > 13
                    or hypot(vx, vy, vz) > 40
                    or abs(vx + vy * (x - px) / d) < max(1.8, slowdown * drift)
                ):
                    continue
                t = (np.array(list(seq)) - k) / 30
                uv = np.array(list(seq.values()))
                f = 1 + t * vy / d
                xyz = np.c_[x + (uv[:, 0] - x) * f, 10 + t * vy, z + (uv[:, 1] - z) * f]
                if np.any(xyz < [0.03, 0.03, 0.03]) or np.any(xyz > [9.97, 19.97, 4.0]):
                    continue
                dx = (xyz[:, 0] - px - t * vx) / f
                dz = (xyz[:, 2] - pz - t * vz + 4.905 * t * t) / f
                rms = np.sqrt(np.mean(dx * dx + dz * dz))
                if rms < 0.08:
                    yield len(seq) + 0.4 * len(fall) - 30 * rms, k, vy, seq, fall


def _player_ray(cam, current, people, i):
    """A player's shirt can look ballistic over a short window."""
    t, p = current[i]
    ray = np.asarray(p) - cam.center
    for stamp, feet in people:
        delay = abs(stamp - t)
        if delay > 0.2:
            continue
        for x, y in feet:
            q = cam.center + ray * ((y - cam.center[1]) / ray[1])
            if abs(q[0] - x) < 0.5 + delay * 3 and 0.25 < q[2] < 2:
                return True
    return False


def _points(cam, k, vy, seq, fall):
    # Offset by the ball radius on the incoming side of the mesh.
    edits = {}
    for i, (x, z, _) in {**seq, **fall}.items():
        y = 10 - np.sign(vy) * 0.033 + vy * min(i - k, 0) / 30
        xyz = cam.center + (np.array([x, 10, z]) - cam.center) * (
            (y - cam.center[1]) / (10 - cam.center[1])
        )
        if physical(xyz[None, :]):
            edits[i] = xyz
    return edits


def _unambiguous(candidates):
    """Compare competing falls as well as competing fits for a single fall.

    A second ball can stop elsewhere in the mesh in the same frames. If
    nearly equal fits disagree about the approaching half, reject the
    entire overlap, including weaker fits from neighbouring drop ticks.
    """
    group = []
    last = -1
    for item in sorted(candidates, key=lambda c: min(c[3])):
        if min(item[3]) > last and group:
            yield from _consistent(group)
            group = []
        group.append(item)
        last = max(last, max(item[4]))
    if group:
        yield from _consistent(group)


def _consistent(group):
    score, _, vy, _, _ = max(group, key=lambda c: c[0])
    if any(c[2] * vy < 0 and c[0] > score - 2 for c in group):
        return
    # Do not let a rejected high-quality fit fall back to the other side.
    yield from (c for c in group if c[2] * vy > 0)


def _player_track(cam, current, people, anchors):
    """Only displace one coherent track with majority support on a player."""
    if len(anchors) < 3:
        return False
    for i, j in itertools.pairwise(sorted(anchors)):
        dt = j - i
        if (
            dt > 3
            or np.linalg.norm(np.asarray(current[i][1]) - current[j][1])
            > 0.3 + 1.5 * dt
        ):
            return False
    matches = sum(_player_ray(cam, current, people, i) for i in anchors)
    return matches >= 3 and matches * 2 > len(anchors)


def refine(cam, scene, frames, people):
    """Re-rank real source spots. Preserve unsupported gaps and unrelated tracks."""
    current = scene["positions"]
    tags = scene["provenance"]
    if len(current) != len(frames) or len(tags) != len(current):
        raise ValueError("Different exposure counts")
    if any(abs(t - i / 30) > 0.0001 for i, (t, _) in enumerate(current)):
        raise ValueError("Expected a 30 Hz court scene")
    rows = _plane(cam, frames)
    candidates = []
    for k, fall in _drops(rows):
        proposals = sorted(_incoming(rows, cam, k, fall), key=lambda q: -q[0])
        if not proposals or proposals[0][0] < 11:
            continue
        best = proposals[0]
        candidates.append(best)
        # All fits from a single fall overlap at the same drop tick.
        other = next((q for q in proposals if q[2] * best[2] < 0), None)
        if other and other[0] > best[0] - 2:
            candidates.append(other)
    for proposal in approaches(cam, rows, _incoming):
        if proposal[0] >= 10:
            candidates.append(proposal)
    used = set()
    removed = 0
    for score, k, vy, seq, fall in sorted(
        _unambiguous(candidates), key=lambda q: -q[0]
    ):
        if used.intersection(range(min(seq), max(fall) + 1)):
            continue
        edits = _points(cam, k, vy, seq, fall)
        if len(edits) < len(seq) + 4:
            continue
        oblique = k not in fall
        # A competing ball must not be overwritten by an oblique fit.
        # Only a slow coherent foot track can be displaced. Retain gaps.
        if oblique and (
            len(edits) != len(seq) + len(fall)
            or any(
                current[i][1] is not None
                and np.linalg.norm(edits[i] - current[i][1]) > 0.3
                and (
                    tags[i] != "bearing_with_depth_prior"
                    or not player_artifact(cam, current, people, i)
                )
                for i in edits
            )
        ):
            continue
        anchors = [i for i in edits if tags[i] == "gravity_anchor"]
        if anchors and not _player_track(cam, current, people, anchors):
            continue
        # Reject a splice into another reliable arc. A short, incompatible
        # prior on the same player can be removed only with body support.
        conflicts = {
            j
            for i in edits
            for j in range(max(0, i - 4), min(i + 5, len(current)))
            if j not in edits
            and current[j][1] is not None
            and np.linalg.norm(edits[i] - current[j][1]) > 0.3 + 1.5 * abs(i - j)
        }
        if any(
            tags[j] != "bearing_with_depth_prior"
            or not (
                player_artifact(cam, current, people, j)
                if oblique
                else _player_ray(cam, current, people, j)
            )
            for j in conflicts
        ):
            continue
        projected = project(cam, np.array(list(edits.values())))
        for i, (x, y) in zip(edits, projected):
            if not any(hypot(x - u, y - v) < 0.1 for u, v, _ in frames[i]):
                raise ValueError("Position without a matching source pixel")
        for j in conflicts:
            current[j][1] = tags[j] = None
        removed += len(conflicts)
        for i, p in edits.items():
            current[i][1] = p.tolist()
            tags[i] = "net_plane_bearing"
        used.update(edits)
    count = scene["coverage"]
    count["gravityAnchors"] = tags.count("gravity_anchor")
    count["renderedPositions"] = sum(p is not None for _, p in current)
    count["estimatedDepths"] = count["renderedPositions"] - count["gravityAnchors"]
    count["netPlaneBearings"] = tags.count("net_plane_bearing")
    count["removedPlayerPriors"] = removed
    return used
