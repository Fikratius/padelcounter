"""Extend an offline PLAI 219 replay only at measured, masked source pixels.

Use the original presentation times and depth anchors from plai_flash_scene.
Never create dots at missing times, copy rays from the virtual renderer or
pass a synthetic scene to the judge. Depth and identity remain estimates.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .plai_flash_scene import Camera, POSE, project, physical, compatible, contact, fit


def measurements(scene, tracks, camera):
    """Validate both inputs. An anchor must project back onto the same source dot."""
    if "provenance" in scene or "originalPositions" in scene.get("coverage", {}):
        raise ValueError("Do not use an extended scene as a depth anchor")
    expected = dict(source="PLAI", synthetic=True, offline=True, physicalCapture=False,
                    scoreEligible=False, calibrationCertified=False)
    if scene.get("source") != expected.pop("source") or any(
            scene.get(k) is not v for k, v in expected.items()):
        raise ValueError("Expected offline masked PLAI reconstruction")
    pts = np.array([t for t, _ in scene["positions"]], dtype=float)
    if (len(pts) < 2 or not np.isfinite(pts).all() or pts[0] < 0 or
            not np.all((np.diff(pts) > .015) & (np.diff(pts) < .055))):
        raise ValueError("Invalid source clock")
    base = np.full((len(pts), 3), np.nan)
    for i, (_, point) in enumerate(scene["positions"]):
        if point is not None:
            if np.shape(point) != (3,) or not physical(np.array([point])):
                raise ValueError("Invalid anchor")
            base[i] = point
    pixels = np.full((len(pts), 2), np.nan)
    previous = -1
    for row in tracks:
        i, x, y = row["frame"], row["x"], row["y"]
        if (type(i) is not int or not previous < i < len(pts)
                or row.get("scoreEligible") is not False
                or row.get("provenance") != "source_candidate"
                or not abs(row["t"] - i/30) < 1e-6
                or not 0 <= x < 960 or not 0 <= y < 540 or
                (x < 337 and y < 153) or (x >= 623 and y < 83)):
            raise ValueError("Not an ordered masked observation")
        previous = i
        pixels[i] = (x, y)
    check_rays(camera, base, pixels)
    return pts, base, pixels


def check_rays(camera, xyz, pixels):
    indices = np.isfinite(xyz[:, 0])
    errors = np.linalg.norm(project(camera, xyz[indices]) - pixels[indices], axis=1)
    if not np.all(errors < .1):
        raise ValueError("Position without a matching measured ray")
    return float(errors.max(initial=0))


def anchored(camera, pts, base, pixels):
    """Extend a measured flight edge, always conditioning on original depths.

    Fit the gravity-corrected motion in metres against up to nine anchors.
    On each additional bearing test both pixel residual and transverse error.
    Project the estimated centre onto that bearing. A new point never becomes
    an anchor, even when recovering both edges of the same gap.
    """
    measured = np.isfinite(pixels[:, 0])
    fixed = np.isfinite(base[:, 0])
    known = np.flatnonzero(fixed)
    for direction in (1, -1):
        for end in known:
            if 0 <= end+direction < len(pts) and fixed[end+direction]:
                continue
            # Require a compact history without large missing intervals.
            ids = np.arange(end, end-13*direction, -direction)
            ids = ids[(ids >= 0) & (ids < len(pts))]
            ids = ids[fixed[ids]][:9]
            cut = np.flatnonzero(np.abs(np.diff(ids)) > 2)
            if len(cut):
                ids = ids[:cut[0]+1]
            if len(ids) < 5:
                continue
            dt = pts[ids] - pts[end]
            p = base[ids].copy()
            p[:, 2] += 4.905 * dt**2
            # A turn, contact or bad join within this history invalidates it.
            velocity = (dt @ (p-p[0])) / (dt @ dt)
            rms = np.sqrt(np.mean(np.sum((p - p[0] - dt[:, None]*velocity)**2, axis=1)))
            if rms > .045 or not 1 < np.linalg.norm(velocity) < 35:
                continue
            ext = end + direction*np.arange(1, min(len(ids)+2, 11))
            ext = ext[(ext >= 0) & (ext < len(pts))]
            blocked = np.flatnonzero(fixed[ext])
            if len(blocked):
                ext = ext[:blocked[0]]
            ext = ext[measured[ext]]
            if not len(ext):
                continue
            h = pts[ext] - pts[end]
            model = p[0] + h[:, None]*velocity
            model[:, 2] -= 4.905*h**2
            if np.any((model-camera.center) @ camera.rotation[2] <= 0):
                continue
            uv = camera.rays(pixels[ext])
            rays = np.c_[uv, np.ones(len(uv))] @ camera.rotation
            depth = np.sum((model-camera.center)*rays, axis=1)/np.sum(rays*rays, axis=1)
            projected = camera.center + rays*depth[:, None]
            px = np.linalg.norm(project(camera, model)-pixels[ext], axis=1)
            offset = np.linalg.norm(model-projected, axis=1)
            last, previous = end, p[0]
            for i, q, error, dist in zip(ext, projected, px, offset):
                if (abs(i-last) > 3 or dist > .08 or error > 3 or
                        not compatible(previous, q, abs(pts[i]-pts[last]))):
                    break
                yield i, q, error
                previous, last = q, i


def accept(pts, base, proposals):
    """Check both neighbours, including other new centres, before keeping a join."""
    xyz = base.copy()
    for i, p in proposals.items():
        xyz[i] = p
    rejected = set()
    for i, p in proposals.items():
        for k in range(max(0, i-4), min(len(pts), i+5)):
            if i != k and np.isfinite(xyz[k, 0]) and abs(pts[k]-pts[i]) < .15:
                if not compatible(p, xyz[k], abs(pts[k]-pts[i])):
                    rejected.add(i)
                    break
    indices = np.flatnonzero(np.isfinite(xyz[:, 0]))
    for i, j, k in zip(indices, indices[1:], indices[2:]):
        if (max(pts[j]-pts[i], pts[k]-pts[j]) > .071 or
                not (i in proposals or j in proposals or k in proposals)):
            continue
        v = (xyz[j]-xyz[i])/(pts[j]-pts[i])
        w = (xyz[k]-xyz[j])/(pts[k]-pts[j])
        bounce = xyz[j, 2] < .25 and v[2] < 0 < w[2] and np.linalg.norm(v[:2]-w[:2]) < 4
        if not bounce and np.linalg.norm(w-v) > 5:
            rejected.update((i, j, k))
    return {i: p for i, p in proposals.items() if i not in rejected}


def free_windows(camera, pts, frames, pixels, rays, anchors):
    """Second scan allowing a detector acceleration cut inside a good fit.

    The original search splits before fitting at fast changes of image speed.
    Perspective alone can cause those changes. Here the existing gravity,
    uncertainty and court tests decide on the whole window. No link spans
    more than a single missed source frame.
    """
    fixed = np.isfinite(anchors[:, 0])
    for run in np.split(frames, 1 + np.flatnonzero(np.diff(frames) > 2)):
        for start in range(0, len(run)-9, 2):
            window = run[start:start+26]
            if np.all(fixed[window]):
                continue
            for n in (26, 22, 18, 15, 12, 10):
                if n > len(window):
                    continue
                ids = window[:n]
                if np.all(fixed[ids]):
                    break
                if math.dist(pixels[ids[0]], pixels[ids[-1]]) < 40:
                    continue
                arc = fit(camera, pts[ids], rays[ids])
                if arc is None:
                    continue
                path, rms, sigma = arc
                if np.any(np.linalg.norm(path-anchors[ids], axis=1) > .3):
                    continue
                yield ids, path, rms, sigma
                break


def contact_windows(camera, pts, frames, rays, anchors, bounces):
    """Refit supported 2D floor cues at several temporal scales.

    A racket or glass contact close to a bounce can spoil the default
    eight-frame neighbourhood. Only keep a scale if its viable contact
    times agree. The fitted impact itself is never emitted as an extra dot.
    """
    observed = set(frames)
    for event in bounces:
        f = event["frame"]
        support = event["supportFrames"]
        side = event["bounceSide"]
        if (type(f) is not int or not 0 <= f < len(pts) or
                event.get("scoreEligible") is not False or
                event.get("provenance") != "source_floor_candidate" or
                side not in ("near", "far", None) or not abs(event["t"]*30-f) < .51 or
                not support or support != sorted(set(support)) or
                any(type(i) is not int or i not in observed or abs(i-f) > 8 for i in support)):
            raise ValueError("Expected supported masked floor cue")
        if side is None:
            continue
        for radius in (12, 10, 8, 6):
            lo, hi = np.searchsorted(frames, [f-radius, f+radius+1])
            ids = frames[lo:hi]
            if (len(ids) < max(9, radius) or np.max(np.diff(ids)) > 3 or
                    np.all(np.isfinite(anchors[ids, 0]))):
                continue
            choices = []
            for delta in (0., -.011, .011, -.022, .022, -.033, .033):
                arc = contact(camera, pts[ids]-pts[f]-delta, rays[ids])
                if arc is None:
                    continue
                path, rms, sigma, impact = arc
                if (impact[1] < 10) != (side == "near"):
                    continue
                if np.any(np.linalg.norm(path-anchors[ids], axis=1) > .3):
                    continue
                choices.append((path, rms, sigma))
            if choices:
                path, rms, sigma = min(choices, key=lambda r: r[1]+r[2])
                if all(np.max(np.linalg.norm(other-path, axis=1)) <= .4
                       for other, _, _ in choices):
                    yield ids, path, rms, sigma
                break


def supported(pts, anchors, windows):
    """Keep compatible depths on the original rays, without isolated fragments."""
    options = {}
    for ids, path, rms, sigma in windows:
        for i, p in zip(ids, path):
            if not np.isfinite(anchors[i, 0]):
                options.setdefault(i, []).append((len(ids), rms+sigma, p))
    proposals = {}
    for i, candidates in options.items():
        n, _, point = min(candidates, key=lambda r: (-r[0], r[1]))
        if all(math.dist(point, q) <= .5 for m, _, q in candidates if m >= .75*n):
            proposals[i] = point
    valid = accept(pts, anchors, proposals)
    ids = np.array(sorted(valid), dtype=int)
    keep = {}
    for run in np.split(ids, 1 + np.flatnonzero(np.diff(pts[ids]) > .071)):
        if len(run) >= 4:
            keep.update((i, valid[i]) for i in run)
    return keep


def extend(scene, tracks, bounces=()):
    camera = Camera(POSE)
    pts, base, pixels = measurements(scene, tracks, camera)
    fixed = np.isfinite(base[:, 0])
    proposals = {}
    for i, p, error in anchored(camera, pts, base, pixels):
        proposals.setdefault(i, []).append((error, p))
    # If both sides provide depth, their predictions must agree.
    choices = {i: min(group, key=lambda pair: pair[0])[1] for i, group in proposals.items()
               if math.dist(group[0][1], group[-1][1]) < .2}
    edges = accept(pts, base, choices)
    result = base.copy()
    provenance = ["original" if b else None for b in fixed]
    for i, p in edges.items():
        result[i], provenance[i] = p, "edge"
    frames = np.flatnonzero(np.isfinite(pixels[:, 0]))
    rays = camera.rays(pixels)
    ground = supported(pts, result, contact_windows(camera, pts, frames, rays, result, bounces))
    for i, p in ground.items():
        result[i], provenance[i] = p, "floor"
    free = supported(pts, result, free_windows(camera, pts, frames, pixels, rays, result))
    for i, p in free.items():
        result[i], provenance[i] = p, "flight"
    error = check_rays(camera, result, pixels)
    coverage = dict(scene.get("coverage", {}), sourceFrames=len(pts),
                    dots=int(np.isfinite(pixels[:, 0]).sum()),
                    originalPositions=int(fixed.sum()), edgePositions=len(edges),
                    addedFloorPositions=len(ground), addedFlightPositions=len(free),
                    sourcePositions=int(np.isfinite(result[:, 0]).sum()),
                    maxReprojectionPx=round(error, 6))
    return dict(scene, coverage=coverage, provenance=provenance,
                positions=[[t, p.tolist() if tag else None]
                           for t, p, tag in zip(pts.tolist(), result, provenance)])


def _positions(scene):
    return np.array([p if p is not None else [np.nan]*3 for _, p in scene["positions"]],
                    dtype=float)


def _discrepancies(values):
    if len(values) == 0:
        return dict(restored=0, p50M=None, p90M=None, p95M=None, maxM=None, over1M=0)
    return dict(restored=len(values), p50M=float(np.median(values)),
                p90M=float(np.percentile(values, 90)), p95M=float(np.percentile(values, 95)),
                maxM=float(np.max(values)), over1M=int(np.count_nonzero(values > 1.)))


def verify(original, output, tracks, bounces=()):
    """Audit the replay and measure repeatability against withheld depth estimates.

    Hide all depths in every sixth contiguous run and the final three in
    other runs of at least ten samples. Keep every original pixel measurement.
    Both sets of estimates use the same camera and source. Discrepancies are
    *not* errors against surveyed ball positions or a test of point scoring.
    """
    tracks = list(tracks)
    camera = Camera(POSE)
    times, base, pixels = measurements(original, tracks, camera)
    if not np.array_equal(times, [t for t, _ in output["positions"]]):
        raise ValueError("Source clock changed")
    points = _positions(output)
    fixed = np.isfinite(base[:, 0])
    if not np.array_equal(points[fixed], base[fixed]):
        raise ValueError("Original depths changed")
    ids = np.flatnonzero(np.isfinite(points[:, 0]))
    if (len(ids) != sum(p is not None for _, p in output["positions"]) or
            not np.isfinite(points[ids]).all()):
        raise ValueError("Invalid output centre")
    error = check_rays(camera, points, pixels)
    impossible = sum(not compatible(points[a], points[b], times[b]-times[a])
                     for a, b in zip(ids, ids[1:]) if times[b]-times[a] < .15)
    replay = dict(frames=len(times), observed=len(ids), unobserved=len(times)-len(ids),
                  originalCount=int(fixed.sum()), coveragePercent=100*len(ids)/len(times),
                  maxReprojectionPx=error, incompatibleAdjacent=int(impossible))

    hidden = np.zeros(len(times), dtype=bool)
    indices = np.flatnonzero(fixed)
    for k, run in enumerate(np.split(indices, 1+np.flatnonzero(np.diff(indices) > 2))):
        if k % 6 == 0:
            hidden[run] = True
        elif len(run) >= 10:
            hidden[run[-3:]] = True
    masked = dict(original, positions=[[t, None if hide else p]
                                      for (t, p), hide in zip(original["positions"], hidden)])
    result = extend(masked, tracks, bounces)
    residual = np.linalg.norm(_positions(result)-base, axis=1)
    tags = np.array(result["provenance"], dtype=object)
    recovered = hidden & np.isfinite(residual)
    consistency = dict(hidden=int(hidden.sum()), all=_discrepancies(residual[recovered]))
    for tag in ("edge", "floor", "flight"):
        consistency[tag] = _discrepancies(residual[recovered & (tags == tag)])
    return dict(replay=replay, selfConsistency=consistency,
                groundTruthUsed=False, scoreEligible=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "track", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--bounces", type=Path, help="Masked 2D floor candidates")
    parser.add_argument("--verify", type=Path, help="Write a separate withheld-depth audit JSON")
    args = parser.parse_args()
    with args.track.open() as src:
        cues = [] if args.bounces is None else map(json.loads, args.bounces.read_text().splitlines())
        original = json.loads(args.scene.read_text())
        tracks = map(json.loads, src)
        if args.verify is not None:
            tracks, cues = list(tracks), list(cues)
        output = extend(original, tracks, cues)
    if args.verify is not None:
        report = verify(original, output, tracks, cues)
        with args.verify.open("x") as out:
            json.dump(report, out, allow_nan=False, indent=2)
    with args.output.open("x") as out:
        json.dump(output, out, allow_nan=False, separators=(",", ":"))
    print(json.dumps(output["coverage"]))
