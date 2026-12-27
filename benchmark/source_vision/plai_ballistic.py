"""Opt-in offline monocular PLAI recovery. No synthesized timestamps or dots.

Usage: python -m benchmark.source_vision.plai_ballistic RIG_DIR POSE.json NEW.json
RIG_DIR contains scene.json and chunk-*/pixels.json from run_plai_pipeline.
An observation is a measured pixel, not a measured 3D position. Scale is
inferred from gravity under the assumption of uninterrupted free flight.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess

import numpy as np

_TRACKS = """
const {trackPixels}=require('./engine/vision/end-court');
const rows=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
process.stdout.write(JSON.stringify(trackPixels(rows).filter(t=>t.length>=10)));
"""


def tracks(data):
    if (data.get("schema") != "court-pixels-v1" or data.get("featureWidth") != 960
            or data.get("mask") != [0, 0, .35, .28] or data.get("audioUsed") is not False
            or data.get("overlayMasked") is not True or "audio" in data or "audioPrefixes" in data):
        raise ValueError("expected silent masked PLAI pixels")
    rear = dict(data["rear"])
    rows = []
    for t, _, _, cs in data["rows"]:
        # Adapt weaker detections to trackPixels' input gate. These clipped
        # appearance fields only link candidates; no fit uses them as evidence.
        # Keep exact centres and independently enforce the overlay exclusion.
        dots = [[x, y, n, min(u, 126), max(c, 45)] for x, y, n, u, c, *_ in cs
                if u <= 128 and c >= 35 and (x >= 336 or y >= 152)
                and (x < 624 or y >= 81)]
        for x, y, contrast, n in rear.get(t, []):
            # Native rear crops have no chroma field. Assign a neutral linking
            # value and suppress duplicates of the half-scale observations.
            if (contrast >= 28 and n <= 80 and (x >= 672 or y >= 303)
                    and (x < 1248 or y >= 162)
                    and all(math.hypot(x/2 - p[0], y/2 - p[1]) > 2 for p in dots)):
                dots.append([x/2, y/2, n/4, 125, max(45, contrast)])
        rows.append([t, None, None, dots])
    result = subprocess.run(["node", "-e", _TRACKS], cwd=Path(__file__).resolve().parents[2],
                            input=json.dumps(rows, allow_nan=False), text=True,
                            check=True, capture_output=True)
    return json.loads(result.stdout)


class Camera:
    def __init__(self, pose):
        # rig_pari_camera reverses both horizontal axes, but rig_pari_scene.at
        # exports 20 - worldY. Consequently only X flips in scene coordinates.
        self.center = np.array(pose["C"], float)
        self.center[0] = 10 - self.center[0]
        self.rotation = np.array(pose["R"], float) @ np.diag([-1., 1., 1.])
        self.f = pose["f"] / 2
        self.c = np.array(pose["c"]) / 2
        self.k1 = pose.get("k1", 0.)
        self.k2 = pose.get("k2", 0.)
        if (not 0 < self.f < math.inf or self.center.shape != (3,) or self.c.shape != (2,)
                or not np.isfinite([*self.center, *self.c, self.k1, self.k2]).all()
                or self.rotation.shape != (3, 3)
                or not np.allclose(self.rotation.T @ self.rotation, np.eye(3), atol=.001)):
            raise ValueError("invalid camera")

    def rays(self, pixels):
        uv = (pixels - self.c) / self.f
        r2 = (uv**2).sum(axis=1)
        s = np.ones(len(uv))
        for _ in range(12):
            a = r2 * s**2
            s = 1 / (1 + self.k1*a + self.k2*a*a)
        return uv * s[:, None]


def physical(xyz):
    if not np.all((xyz >= [.033, .033, .033]) & (xyz <= [9.967, 19.967, 8.])):
        return False
    for a, b in zip(xyz, xyz[1:]):
        if min(a[1], b[1]) <= 10 <= max(a[1], b[1]):
            if a[1] == b[1]:
                return False
            alpha = (10 - a[1]) / (b[1] - a[1])
            if (1 - alpha)*a[2] + alpha*b[2] < .955:
                return False
    return True


def fit(camera, t, uv):
    """Solve six flight parameters via perspective constraints in camera space."""
    if len(t) < 10 or t[-1]-t[0] < .29 or t[-1]-t[0] > .86:
        return
    gap = np.diff(t)
    if not np.all((gap > .015) & (gap <= .071)) or not np.isfinite(uv).all():
        return
    dt = t - np.mean(t)
    g = -4.905 * dt[:, None]**2 * camera.rotation[:, 2]
    rays = np.column_stack((uv, np.ones(len(t))))
    # x - u*z = 0, y - v*z = 0. The gravity displacement fixes scale.
    a = np.zeros((len(t), 2, 3))
    a[:, :, :2] = np.eye(2)
    a[:, :, 2] = -uv
    b = -np.einsum("ijk,ik->ij", a, g)
    design = np.concatenate((a, a*dt[:, None, None]), axis=2)
    z = np.ones(len(t))
    for _ in range(2):
        matrix = (design/z[:, None, None]).reshape(-1, 6)
        state, _, rank, _ = np.linalg.lstsq(matrix, (b/z[:, None]).ravel(), rcond=None)
        if rank < 6:
            return
        q = state[:3] + dt[:, None]*state[3:] + g
        z = q[:, 2]
        if z.min() < 1 or z.max() > 24:
            return
    errors = camera.f * np.linalg.norm(q[:, :2]/z[:, None] - uv, axis=1)
    rms = float(np.sqrt(np.mean(errors**2)))
    if rms > 1.1 or errors.max() > 3.5:
        return
    # Reject nearly straight / scale-ambiguous projections. Estimate local
    # sensitivity of optical depth to noisy dot centres, even for perfect fits.
    noise = max(.55, rms / math.sqrt(2-6/len(t))) / camera.f
    inv = np.linalg.pinv((design/z[:, None, None]).reshape(-1, 6))
    sigma = noise * np.linalg.norm(inv[2] + dt[:, None]*inv[5], axis=1)
    if sigma.max() > 1.15 or (sigma/z).max() > .15:
        return
    xyz = camera.center + (rays*z[:, None]) @ camera.rotation
    speed = np.linalg.norm(state[3:])
    if not 3 < speed < 36 or not physical(xyz) or not physical(camera.center + q @ camera.rotation):
        return
    return xyz, rms, float(sigma.max())


def flights(camera, tr):
    raw = np.array([[p[key] for key in ("t", "x", "y")] for p in tr])
    t, x, y = raw.T
    uv = camera.rays(raw[:, 1:3])
    for i in range(len(t)-9):
        for j in range(min(len(t), i+26), i+9, -1):
            if math.hypot(x[i]-x[j-1], y[i]-y[j-1]) < 70:
                continue
            arc = fit(camera, t[i:j], uv[i:j])
            if arc:
                yield t[i:j], *arc
                break


def compatible(a, b, dt):
    return math.dist(a, b) <= 38*dt and physical(np.array([a, b]))


def recover(scene, camera, chunks):
    """Preserve all input times and original positions, including at overlaps."""
    original = dict(scene["positions"])
    if len(original) != len(scene["positions"]) or not np.all(np.diff(list(original)) > 0):
        raise ValueError("scene timestamps must increase")
    pending = {}
    for data in chunks:
        for tr in tracks(data):
            for times, xyz, rms, sigma in flights(camera, tr):
                for t, point in zip(times.tolist(), xyz.tolist()):
                    if t in original and original[t] is None:
                        pending.setdefault(t, []).append((len(times), rms, sigma, point))
    # Compare independently fitted overlapping windows. Discard competing
    # depths rather than averaging them off the observation ray.
    proposals = {}
    for t, choices in pending.items():
        count, _, _, point = min(choices, key=lambda p: (-p[0], p[1]+p[2]))
        if all(math.dist(point, other) <= .8 for n, _, _, other in choices if n >= .75*count):
            proposals[t] = point
    # Check joins in both directions, including nearby original measurements.
    times = sorted(original)
    valid = {}
    for i, t in enumerate(times):
        if t not in proposals:
            continue
        p = proposals[t]
        if all(compatible(p, original[s] if original[s] is not None else proposals[s], abs(t-s))
               for s in times[max(0, i-5):i+6] if s != t and abs(t-s) < .15
               and (original[s] is not None or s in proposals)):
            valid[t] = p
    # Isolated remnants of conflicting arcs are not independent evidence.
    keep = {}
    run = []
    for t in sorted(valid):
        if run and t-run[-1] > .071:
            run = []
        run.append(t)
        if len(run) >= 3:
            for s in run[-3:]:
                keep[s] = valid[s]
    return {**scene, "positions": [[t, keep.get(t, p)] for t, p in scene["positions"]]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rig", type=Path)
    ap.add_argument("pose", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    camera = Camera(json.loads(args.pose.read_text()))
    scene = json.loads((args.rig / "scene.json").read_text())
    paths = sorted(args.rig.glob("chunk-*/pixels.json"))
    if not paths:
        ap.error("no chunk-*/pixels.json")
    result = recover(scene, camera, (json.loads(p.read_text()) for p in paths))
    encoded = json.dumps(result, allow_nan=False, separators=(",", ":"))
    with args.output.open("x") as f:
        f.write(encoded)
    before, after = (sum(p is not None for _, p in d["positions"]) for d in (scene, result))
    print(json.dumps(dict(original=before, added=after-before, total=after, offline=True)))


if __name__ == "__main__":
    main()
