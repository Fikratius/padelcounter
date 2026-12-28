"""Recover small far-court ball candidates in a masked blue-court replay.

Offline reconstruction only. Reproject an independent unlabelled track to
the local optics, fit a range prior and refine sequences under gravity. Feed
only the four re-rendered views to the referee. No winner or clock labels.
"""

import argparse
from collections import deque
import json
from math import hypot
from pathlib import Path

import numpy as np

from .plai_blue_court import geometry, project
from .plai_depth_prior import smooth
from .plai_scene_extend import accept, measurements, check_rays


def dots(a, b, c):
    """Spatially compact yellow-positive changes in a blue court view."""
    import cv2

    B, G, _ = cv2.split(b)
    da = cv2.subtract(G, a[:, :, 1])
    dc = cv2.subtract(G, c[:, :, 1])
    contrast = cv2.min(da, dc)
    positive = cv2.subtract(cv2.addWeighted(a[:, :, 0], 0.5, c[:, :, 0], 0.5, 0), B)
    high = cv2.subtract(G, cv2.GaussianBlur(G, (9, 9), 2.0))
    yellow = cv2.subtract(G, B)
    signal = contrast.astype(np.float32) + 0.48 * positive + 0.44 * high + 0.18 * yellow
    mask = (
        (contrast > 14)
        & (signal > 37)
        & (G > 56)
        & (signal == cv2.dilate(signal, np.ones((5, 5), np.uint8)))
    )
    y, x = np.nonzero(mask)
    if not len(y):
        return []
    peaks = signal[y, x]
    rows = []
    for j in np.argsort(-peaks)[:24]:
        px, py = x[j], y[j]
        if px < 6 or py < 6 or px >= b.shape[1] - 6 or py >= b.shape[0] - 6:
            continue
        cut = contrast[py - 6 : py + 7, px - 6 : px + 7]
        around = np.count_nonzero(cut > 21) - np.count_nonzero(cut[4:9, 4:9] > 21)
        center = cut[4:9, 4:9].astype(float)
        mass = np.sum(center)
        if mass < 60:
            continue
        dx = center.sum(axis=0) @ np.arange(-2, 3) / mass
        dy = center.sum(axis=1) @ np.arange(-2, 3) / mass
        score = peaks[j] / (1 + around * 0.09)
        if score < 27:
            continue
        rows.append(
            [px + dx + 245, py + dy, score, around, mass / float(center.max()), int(yellow[py, px])]
        )
    ranked = sorted(rows, key=lambda row: -row[2])[:8]
    return [r for r in ranked if not ((r[0] < 340 and r[1] < 155) or (r[0] >= 620 and r[1] < 90))]


def scan(video):
    import av
    import cv2

    cv2.setNumThreads(1)
    q = deque(maxlen=5)
    out = [[], []]
    with av.open(str(video)) as f:
        if f.streams.audio or len(f.streams.video) != 1:
            raise ValueError('Expected masked silent clip')
        for i, frame in enumerate(f.decode(video=0)):
            if frame.width != 960 or frame.height != 540:
                raise ValueError('Unexpected resolution')
            if i == 0:
                first = frame.time
            if frame.time is None or first is None or abs(frame.time - first - i / 30) > 0.001:
                raise ValueError('Discontinuous source clock')
            b = frame.to_ndarray(format='bgr24')
            if b[:150, :335].mean() > 2 or b[:85, 625:].mean() > 2:
                raise ValueError('Missing masks')
            q.append(b[:315, 245:715].copy())
            if len(q) == 5:
                out.append(dots(q[0], q[2], q[4]))
    return out + [[], []]


def motion_links(spots):
    """Prefer sustained compact movement and reject static glints."""
    spots = [[tuple(float(v) for v in c) for c in row if c[2] > 67 and c[3] <= 11] for row in spots]
    choices = {}
    for i, obs in enumerate(spots):
        for j in range(i + 1, min(i + 3, len(spots))):
            for k in range(j + 1, min(i + 4, len(spots))):
                for p in obs:
                    for q in spots[j]:
                        dx, dy = (q[0] - p[0]) / (j - i), (q[1] - p[1]) / (j - i)
                        v = hypot(dx, dy)
                        if not 0.8 < v < 37:
                            continue
                        for r in spots[k]:
                            ex, ey = (r[0] - q[0]) / (k - j), (r[1] - q[1]) / (k - j)
                            w = hypot(ex, ey)
                            if max(v, w) < 1.35 or min(v, w) < 0.6:
                                continue
                            err = hypot(dx - ex, dy - ey + 0.38) / (1.6 + 0.17 * max(v, w))
                            if err > 1:
                                continue
                            quality = (p[2] + q[2] + r[2]) / 3
                            if quality < 90:
                                continue
                            rank = quality / (1 + err + 0.42 * (k - i - 2))
                            for o, c in zip((i, j, k), (p, q, r)):
                                if rank > choices.get(o, (0,))[0]:
                                    choices[o] = (rank, c)
    return choices


def validate(choices):
    # Groups must show coherent motion over multiple successive steps.
    selected = {}
    rows = []

    def emit():
        if len(rows) < 5:
            return
        total = sum(hypot(b[1][0] - a[1][0], b[1][1] - a[1][1]) for a, b in zip(rows, rows[1:]))
        if total < 10 or total / len(rows) < 1.15 or max(c[2] for i, c in rows) < 112:
            return
        selected.update(rows)

    for i in sorted(choices):
        _, c = choices[i]
        if rows:
            j, p = rows[-1]
            vx, vy = (c[0] - p[0]) / (i - j), (c[1] - p[1]) / (i - j)
            if i - j > 2 or hypot(vx, vy) > 32:
                emit()
                rows = []
            elif len(rows) >= 2:
                k, q = rows[-2]
                error = hypot(vx - (p[0] - q[0]) / (j - k), vy - (p[1] - q[1]) / (j - k))
                if error > 1.65 + 0.38 * hypot(vx, vy):
                    emit()
                    rows = []
        rows.append((i, c))
    emit()
    return selected


def descriptors(cam, pix):
    """Normalised bearing and perspective flow with a local motion mask."""
    uv = cam.rays(pix)
    rays = np.c_[uv, np.ones(len(pix))] @ cam.rotation
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    n = len(pix)
    if n < 7:
        raise ValueError('Insufficient track length')
    idx = np.arange(n)

    def at(k):
        p = np.clip(idx + k, 0, n - 1)
        return np.where(((p - idx) == k)[:, None], uv[p], np.nan)

    left = np.where(np.isfinite(at(-1)), uv - at(-1), (uv - at(-2)) / 2)
    right = np.where(np.isfinite(at(1)), at(1) - uv, (at(2) - uv) / 2)

    def length(x):
        return np.linalg.norm(x, axis=1)

    v0, v1 = length(left), length(right)
    v = (left + right) / 2
    burst = length(right - left)
    coherent = (burst < 0.004 + 0.29 * (v0 + v1)) & (np.maximum(v0, v1) < 0.23)
    minv = np.clip(0.0024 + 0.000033 * (pix[:, 1] - 180.0), 0.0024, 0.016)
    active = coherent & (length(v) > minv)
    support = np.convolve(active.astype(float), np.ones(5), mode='same') >= 2
    fields = [abs(uv[:, 0]), uv[:, 1], np.arctan2(rays[:, 2], rays[:, 1])]
    for k in (1, 3, 6):
        first, last = at(-k), at(k)
        prev = (uv - first) / k
        after = (last - uv) / k
        u = np.where(np.isfinite(prev), prev, v)
        w = np.where(np.isfinite(after), after, v)
        vel = (u + w) / 2
        diff = (w - u) / k
        speed = length(vel)
        along = (vel * diff).sum(axis=1) / np.maximum(speed, 0.0001) ** 2
        fields.extend(
            [np.sign(uv[:, 0]) * vel[:, 0], vel[:, 1], speed, along, diff[:, 1], length(diff)]
        )
    return np.nan_to_num(np.column_stack(fields)), rays, active, support


def prior(cam, scene):
    from sklearn.ensemble import ExtraTreesRegressor

    if (
        scene.get('source') != 'PLAI'
        or scene.get('scoreEligible') is not False
        or scene.get('offline') is not True
        or scene.get('synthetic') is not True
        or scene.get('physicalCapture') is not False
    ):
        raise ValueError('Offline unlabelled training required')
    ts = np.asarray([t for t, _ in scene['positions']])
    if len(ts) < 500 or not np.all(abs(np.diff(ts) - 1 / 30) < 0.005):
        raise ValueError('Invalid training camera clock')
    pos = np.array([p if p is not None else [np.nan] * 3 for _, p in scene['positions']])
    ok = ((pos - cam.center) @ cam.rotation[2]) > 1
    xy = np.full((len(pos), 2), np.nan)
    xy[ok] = project(cam, pos[ok])
    valid = ok & (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] < 960) & (xy[:, 1] < 540)
    xy[~valid] = np.nan
    ft, rays, active, support = descriptors(cam, xy)
    use = active & support
    if use.sum() < 500:
        raise ValueError('Insufficient training flights')
    y = np.linalg.norm(pos[use] - cam.center, axis=1)
    return ExtraTreesRegressor(n_estimators=32, random_state=815, min_samples_leaf=5, n_jobs=1).fit(
        ft[use], y
    )


def uncluttered(img, selected):
    """Require an extended moving, isolated trail, including around contacts.

    White shoes can be as bright as a ball. They track smaller distances
    with additional moving pixels around them. A shirt or head typically
    leaves a wider footprint than the ball on the far side of the court.
    """
    keep = np.zeros(len(img), bool)
    observed = np.flatnonzero(np.isfinite(img[:, 0]))
    if len(observed) < 6:
        return keep
    dt = np.diff(observed)
    speed = np.diff(img[observed], axis=0) / dt[:, None]
    magnitude = np.linalg.norm(speed, axis=1)
    rough = np.linalg.norm(np.diff(speed, axis=0), axis=1)
    broken = (dt > 2) | (magnitude > 48)
    broken[1:] |= rough > 2 + 0.32 * np.maximum(magnitude[:-1], magnitude[1:])
    for ids in np.split(observed, np.flatnonzero(broken) + 1):
        if len(ids) < 6:
            continue
        steps = np.linalg.norm(np.diff(img[ids], axis=0), axis=1)
        if steps.sum() < 20 or np.median(steps / np.diff(ids)) < 1.65:
            continue
        support = [
            selected[i] for i in ids if i in selected and np.linalg.norm(img[i] - selected[i][:2]) < 4
        ]
        if len(support) >= len(ids) * 0.5:
            intens, clutter, mass = np.median(np.array(support)[:, 2:5], axis=0)
            if intens < 103 or clutter > 1 or (mass > 6 and np.median(steps) < 3):
                continue
        elif np.median(steps) < max(4.0, 0.014 * np.median(img[ids, 1])):
            continue
        keep[ids] = True
    return keep


def combine(camera, original, appearance, anchors, selected, model, strict=False):
    """Late fusion using area to disambiguate short distant arcs from lobs."""
    known = np.isfinite(anchors[:, 0])
    img = original.copy()
    old = descriptors(camera, img)[2]
    for i, c in selected.items():
        if known[i] or (old[i] and img[i, 1] > 290 and appearance[i] > 0.82):
            continue
        if not old[i] or np.linalg.norm(c[:2] - img[i]) > 4:
            img[i] = c[:2]
    ft, rays, active, support = descriptors(camera, img)
    if strict:
        support &= uncluttered(img, selected)
    ids = np.flatnonzero((support & np.isfinite(img[:, 0])) | known)
    if len(ids) < 10:
        raise ValueError('Too few motion-supported image measurements')
    init = model.predict(ft)
    # Diameter projection for a 66 mm ball, with a small broadening
    # allowance for sampling and blur. This is a soft prior only.
    scale = camera.f * 0.066 * np.sqrt(np.pi / 4)
    for i, c in selected.items():
        if np.linalg.norm(c[:2] - img[i]) < 4:
            distance = scale / np.sqrt(max(1.35, c[4] - 1.3))
            init[i] = 0.58 * init[i] + 0.42 * distance
    dt = np.diff(ids)
    vel = np.diff(rays[ids], axis=0) / dt[:, None]
    links = (dt <= 3) & (np.linalg.norm(vel, axis=1) < 0.18)
    broken = np.linalg.norm(np.diff(vel, axis=0), axis=1) > 0.008
    xyz = anchors.copy()
    xyz[ids] = smooth(ids / 30, camera.center, rays[ids], anchors[ids], init[ids], links, broken)
    xyz[known] = anchors[known]
    return img, xyz


def reconstruct(scene, tracks, training, spots, verify=True, strict=False):
    if (
        not all(
            scene.get(k) is v
            for k, v in [
                ('synthetic', True),
                ('offline', True),
                ('physicalCapture', False),
                ('calibrationCertified', False),
                ('scoreEligible', False),
                ('audioUsed', False),
            ]
        )
        or scene.get('source') != 'PLAI'
        or len(scene['positions']) != 9000
        or len(scene['provenance']) != 9000
        or len(spots) != 9000
    ):
        raise ValueError('Expected one continuous masked 30 Hz trial')
    cam, rms = geometry()
    base = {
        k: scene[k]
        for k in (
            'synthetic',
            'source',
            'offline',
            'physicalCapture',
            'calibrationCertified',
            'scoreEligible',
            'audioUsed',
            'people',
            'start',
            'end',
        )
    }
    base['positions'] = [
        [t, p if tag == 'gravity_anchor' else None]
        for (t, p), tag in zip(scene['positions'], scene['provenance'])
    ]
    pts, anchors, original = measurements(base, tracks, cam)
    if np.max(abs(pts - np.arange(len(pts)) / 30)) > 1e-6:
        raise ValueError('Disordered 30 Hz source')
    appearance = np.full(len(pts), np.nan)
    for row in tracks:
        appearance[row['frame']] = row['appearance']
    selected = validate(motion_links(spots))
    model = prior(cam, training)
    known = np.isfinite(anchors[:, 0])
    audit = dict(independentTruth=False)
    if verify:
        # Repeat pixel selection, sequence features and temporal smoothing
        # without revealing any anchor location or depth to the estimator.
        pix, estimate = combine(
            cam, original, appearance, np.full_like(anchors, np.nan), selected, model, strict
        )
        match = known & np.isfinite(estimate[:, 0]) & (np.linalg.norm(pix - original, axis=1) < 4)
        for name, region in [('all', known), ('far', anchors[:, 1] > 10)]:
            use = region & match
            errs = np.linalg.norm(anchors[use] - estimate[use], axis=1)
            audit[name] = dict(
                anchors=int(region.sum()),
                matched=int(use.sum()),
                medianM=float(np.median(errs)) if len(errs) else None,
                wrongHalf=int(np.sum((estimate[use, 1] > 10) != (anchors[use, 1] > 10))),
            )
    img, xyz = combine(cam, original, appearance, anchors, selected, model, strict)
    valid = ((xyz > [0.033, 0.033, 0.033]) & (xyz < [9.967, 19.967, 7])).all(axis=1)
    extra = accept(pts, anchors, {int(i): xyz[i] for i in np.flatnonzero(valid & ~known)})
    result = anchors.copy()
    tags = ['gravity_anchor' if x else None for x in known]
    for i, x in extra.items():
        result[i] = x
        tags[i] = (
            'area_and_motion'
            if i in selected and np.linalg.norm(selected[i][:2] - img[i]) < 4
            else 'motion_prior'
        )
    ok = np.isfinite(result[:, 0])
    observations = [[int(i), *img[i].tolist()] for i in np.flatnonzero(ok)]
    coverage = dict(
        frames=len(pts),
        gravityAnchors=int(known.sum()),
        estimatedDepths=len(extra),
        renderedPositions=int(ok.sum()),
        far=int((result[:, 1] > 10).sum()),
        deep=int((result[:, 1] > 12).sum()),
        maxReprojectionPx=check_rays(cam, result, img),
    )
    base.update(
        landmarkRmsPx=rms,
        positions=[[float(t), p.tolist() if good else None] for t, p, good in zip(pts, result, ok)],
        provenance=tags,
        coverage=coverage,
    )
    return base, audit, observations


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('video', 'scene', 'tracks', 'training', 'output'):
        cli.add_argument(key, type=Path)
    cli.add_argument(
        '--strict', action='store_true', help='Filter possible shoes and moving clothing'
    )
    args = cli.parse_args()
    with args.tracks.open() as source:
        recovered, audit, obs = reconstruct(
            json.loads(args.scene.read_bytes()),
            list(map(json.loads, source)),
            json.loads(args.training.read_bytes()),
            scan(args.video),
            strict=args.strict,
        )
    args.output.mkdir(parents=True, exist_ok=False)
    for name, data in [('scene', recovered), ('consistency', audit), ('measurements', obs)]:
        (args.output / (name + '.json')).write_text(
            json.dumps(data, allow_nan=False, separators=(',', ':'))
        )
    print(json.dumps(dict(coverage=recovered['coverage'], audit=audit), indent=2))
