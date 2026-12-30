"""Scale masked source rays using a change of velocity at court height.

Offline scene preparation only. Fit both sides of the turn in the calibrated
camera frame. No screen-space court polygon, player, score or point labels.
"""

import itertools

import numpy as np

from .plai_flash_scene import compatible, contact, merge
from .plai_scene_extend import accept


def height_fit(camera, t, uv, xyz, rms):
    """First-order estimate of impact height and its local error scale.

    Relax the imposed floor constraint. Estimate sensitivity to the 3D
    intercept, both 3D velocities and continuous impact time. This uses the
    same rows as the original fit, so it is not an independent observation.
    """
    rot = camera.rotation
    # Centre the linearization on a smoothed version of the floor model.
    # B gives the common intercept followed by the two independent slopes.
    B = np.stack([np.ones_like(t), np.minimum(t, 0.0), np.maximum(t, 0.0)], axis=1)
    fall = 4.905 * t * t
    co = np.linalg.lstsq(B, xyz + fall[:, None] * [0, 0, 1], rcond=None)[0]
    co[0, 2] = 0.035
    pred = B @ co - fall[:, None] * [0, 0, 1]
    q = (pred - camera.center) @ rot.T
    if not np.all(q[:, 2] > 0):
        return float("inf"), float("inf")
    uv0 = q[:, :2] / q[:, 2:]
    du = (rot[None, :2, :] - uv0[:, :, None] * rot[None, 2:, :]) / q[:, 2:, None]
    jac = np.concatenate([du * w[:, None, None] for w in B.T], axis=2)
    # First-order nuisance parameter for an impact between exposures.
    v = np.where((t > 0)[:, None], co[2], co[1])
    v[t == 0] = (co[1] + co[2]) / 2
    v[:, 2] -= 9.81 * t
    jdt = np.einsum("ijk,ik->ij", du, v)
    A = np.concatenate((jac, jdt[:, :, None]), axis=2).reshape(-1, 10)
    zvec = np.zeros(10)
    zvec[2] = 1.0
    row, _, rank, _ = np.linalg.lstsq(A.T, zvec, rcond=None)
    if rank != 10:
        return float("inf"), float("inf")
    z = 0.035 + float(row @ (uv - uv0).ravel())
    std = float(max(0.3, rms / np.sqrt(2)) * np.linalg.norm(row) / camera.f)
    return z, std


def turns(camera, ids, xy, uv):
    """Test impulses relative to the projected vertical, including camera roll."""
    dt = np.diff(ids)
    vel = np.diff(xy, axis=0) / dt[:, None]
    # Secants on either side, omitting the central detection. Testing across
    # two intervals per leg reduces jitter in the far part of the court.
    up = camera.rotation[:2, 2] - uv * camera.rotation[2, 2]
    up /= np.maximum(np.linalg.norm(up, axis=1)[:, None], 1e-8)
    jump = 0.84 * (vel[:-5] + vel[1:-4]) * 0.5 - (vel[4:-1] + vel[5:]) * 0.5
    impulse = -np.sum(jump * up[3:-3], axis=1)
    for mid in 3 + np.flatnonzero(impulse > 1.45):
        if ids[mid + 3] - ids[mid - 3] > 10:
            continue
        # An unseen contact may lie between the two observed legs. Search
        # fractions of a tick but only return measurements at original ticks.
        options = []
        for width in (10, 7, 5):
            a, b = np.searchsorted(ids, [ids[mid] - width, ids[mid] + width + 1])
            if min(mid - a, b - 1 - mid) < 3 or dt[a : b - 1].max() > 3:
                continue
            support = np.arange(a, b)
            for offset in (0, -1 / 3, 1 / 3):
                times = (ids[support] - ids[mid] - offset) / 30
                fit = contact(camera, times, uv[support])
                if fit is None:
                    continue
                xyz, rms, sigma, _ = fit
                z, uncertainty = height_fit(camera, times, uv[support], xyz, rms)
                if not abs(z - 0.035) + 0.5 * uncertainty <= 0.50:
                    continue
                # A clean free flight cannot sustain an upward impulse.
                # Require the observed change to beat a smooth image arc.
                t = ids[support] - ids[mid]
                design = np.stack([np.ones_like(t), t, t * t], axis=1)
                coef = np.linalg.lstsq(design, xy[support], rcond=None)[0]
                diff = xy[support] - design @ coef
                if np.mean((diff @ up[mid]) ** 2) > max(0.65, 1.3 * rms) ** 2:
                    options.append((rms + 0.15 * sigma, support, xyz, rms, sigma))
            if options:
                yield min(options, key=lambda q: q[0])[1:]
                break


def floor_anchors(camera, ids, xy, uv, original):
    """Do not overwrite a gravity fit or adopt a conflicting contact."""
    if len(ids) < 9:
        return {}

    def consistent():
        for group, xyz, rms, sigma in turns(camera, ids, xy, uv):
            if all(
                i not in original or np.linalg.norm(original[i] - p) < 0.75
                for i, p in zip(group, xyz)
            ):
                yield group, xyz, rms, sigma

    proposed = merge(ids / 30, consistent())
    return {i: p for i, p in proposed.items() if i not in original}


def stable_joins(times, known, proposals):
    """When a proposal is removed, check newly adjacent measurements again."""
    while proposals:
        kept = accept(times, known, proposals)
        path = known.copy()
        for i, p in kept.items():
            path[i] = p
        supported = np.flatnonzero(np.isfinite(path[:, 0]))
        for i, j in itertools.pairwise(supported):
            delta = times[j] - times[i]
            if (
                0.15 <= delta <= 0.24
                and (i in kept or j in kept)
                and not compatible(path[i], path[j], delta)
            ):
                kept.pop(i, None)
                kept.pop(j, None)
        if len(kept) == len(proposals):
            return kept
        proposals = kept
    return {}
