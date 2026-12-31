"""Recover virtual ball range from moving area in one net lens at a time.

Only simulated, silent 640x400 / 30 Hz video. The exposure and luminance
assumptions need recalibration before any physical trial. Brightness, mesh
occlusion and background motion can bias the result. Use as a diagnostic
only, never as a contact, replacement ray, or authority to award a point.
"""

import json
import math
from collections import deque
from statistics import median

import cv2
import numpy as np

from . import rig_input
from .plai_rig_judge import HEADER, write


def plane(c, direction):
    """Project a unit bearing. Scale is equivalent radius in pixels at one metre."""
    x, y, z = direction

    def dot(b):
        return sum(l * r for l, r in zip((y, x, z), b, strict=True))

    cosine = dot(c["f"])
    if cosine <= 0.2:
        raise ValueError("backward ray")
    a, b = dot(c["r"]) / cosine, dot(c["up"]) / cosine
    radial = c["k1"] * (a * a + b * b)
    u, v = 320 + c["fx"] * a * (1 + radial), 200 - c["fy"] * b * (1 + radial)
    # Area magnification of the radial map plus perspective foreshortening.
    jac = (1 + radial) * (1 + 3 * radial)
    scale = 0.0325 * math.sqrt(c["fx"] * c["fy"] * jac / cosine**3)
    return u, v, scale


def measure(u, v, scale, frame, background):
    delta = frame.astype("float32") - background
    # Linear mixture with a bright ball. Reject highlights without contrast.
    mask = ((delta >= 12) & (frame >= 80)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    component = labels[15, 15]
    if not component:
        return
    x, y, w, h, count = stats[component]
    if (
        min(x, y) <= 0
        or x + w >= 31
        or y + h >= 31
        or count < 2
        or max(w, h) > 4 * min(w, h)
    ):
        return
    py, px = np.where(labels == component)
    yy = py - 15 - v
    xx = px - 15 - u
    bg = background[py, px].astype("float32")
    now = frame[py, px].astype("float32")
    diff = now - bg
    peak = now.max()
    if peak < 115 or diff.max() < 38 or np.mean(bg) > 142:
        return
    alpha = np.clip(diff / np.maximum(50, 200 - bg), 0, 1)
    area = float(alpha.sum())
    if area < 1.0:
        return
    r = math.sqrt(area / math.pi)
    if math.hypot(xx @ alpha, yy @ alpha) / area > max(1.2, 0.45 * r):
        return
    return scale / r


def combine(samples, target):
    # Local affine range with a robust median slope. Never bridge a missing target.
    if (
        target not in dict(samples)
        or len(samples) < 3
        or samples[-1][0] - samples[0][0] < 2
    ):
        return
    rates = [(b - a) / (j - i) for i, a in samples for j, b in samples if i < j]
    speed = median(rates)
    if abs(speed) > 1.25:
        return
    centred = [v - speed * (j - target) for j, v in samples]
    distance = median(centred)
    if not 0.3 < distance < 11.35:
        return
    error = max(0.38, 0.17 * distance)
    if (
        abs(dict(samples)[target] - distance) > error
        or median(abs(c - distance) for c in centred) > error * 0.65
    ):
        return
    return distance


def _cap(ray):
    """First boundary along the sight line. It is not evidence of a bounce."""
    x, y, z = ray["direction"]
    a, b, c = ray["origin"]
    return min(
        (10 - math.copysign(1, x) * a) / max(0.001, abs(x)),
        (5 - math.copysign(1, y) * b) / max(0.001, abs(y)),
        ((c - 0.0325) if z < 0 else 7 - c) / max(0.001, abs(z)),
    )


class Lens:
    """A seven-exposure window. Finish each target once, three ticks later."""

    def __init__(self, camera):
        self.camera = camera
        self.frames = deque(maxlen=7)
        self.track = {}
        self.last = -1
        self.ready = -1.0

    def _reading(self, rays):
        selected = [r for r in rays if r["camera"] == self.camera["id"]]
        if len(selected) != 1 or len(self.frames) < 7 or self.frames[-1] is None:
            return
        ray = selected[0]
        if ray["direction"][0] * self.camera["side"] <= 0.02:
            return
        u, v, scale = plane(self.camera, ray["direction"])
        x, y = round(u), round(v)
        if x < 15 or y < 15 or x >= 625 or y >= 385:
            return
        box = np.s_[y - 15 : y + 16, x - 15 : x + 16]
        past = [self.frames[k][box] for k in (0, 2, 4) if self.frames[k] is not None]
        if len(past) < 2:
            return
        bg = np.median(past, axis=0).astype(np.uint8)
        d = measure(u - x, v - y, scale, self.frames[-1][box], bg)
        if d is not None:
            self.track[self.last] = (ray, d)

    def push(self, index, ready_at, rays, frame):
        if (
            index != self.last + 1
            or not math.isfinite(ready_at)
            or ready_at < max(self.ready, index / 30)
        ):
            raise ValueError("Unexpected capture or release clock")
        self.last = index
        self.ready = ready_at
        self.frames.append(frame)
        self.track.pop(index - 7, None)
        self._reading(rays)
        i = index - 3
        if i not in self.track:
            return
        r, _ = self.track[i]
        group = [i]
        for step in (-1, 1):
            prev = i
            for j in range(i + step, i + 4 * step, step):
                if abs(j - prev) > 2:
                    break
                if j not in self.track:
                    continue
                if math.dist(
                    self.track[j][0]["direction"], self.track[prev][0]["direction"]
                ) > 0.26 * abs(j - prev):
                    break
                group.append(j)
                prev = j
        group.sort()
        distance = combine([(j, self.track[j][1]) for j in group], i)
        if distance is None:
            return
        cap = _cap(r)
        if distance > cap * 1.25 + 0.05:
            return
        distance = min(distance, cap)
        x, y, z = [
            o + d * distance for o, d in zip(r["origin"], r["direction"], strict=True)
        ]
        if x * r["side"] <= 0.06:
            return
        return {
            "camera": r["camera"],
            "t": i / 30,
            "readyAt": ready_at,
            "side": r["side"],
            "observationId": r["observationId"],
            "distanceM": distance,
            "depth": abs(x),
            "lateral": y,
            "height": z,
            "method": "apparent_area",
            "supportIds": [self.track[j][0]["observationId"] for j in group if j != i],
            "observed": False,
            "scoreEligible": False,
        }


def forecast(root, optical):
    """Read the isolated pixel inputs and associated pre-filter ray journal."""
    from benchmark.twin.proposals import decode

    from .swoosh import metadata

    meta = json.loads((root / "video.json").read_bytes())
    clocks = json.loads((root / "clock.json").read_bytes())
    count = metadata(meta, clocks)
    if not rig_input.simulated() or meta["fps"] != 30:
        raise ValueError("Expected a simulated 30 Hz quartet")
    with optical.open() as f:
        head = json.loads(next(f))
        if (
            set(head) != HEADER
            or head["schema"] != "swoosh-rays-v1"
            or head["fps"] != 30
            or not rig_input.valid_clock(head)
            or head["mountSide"] != 1
            or head["start"] != 0
        ):
            raise ValueError("Unexpected virtual optical stream")
        lenses = [Lens(c) for c in meta["cameras"]]
        streams = [decode(root, k, meta, clocks[k]) for k in range(4)]
        try:
            seen = 0
            for i, row in enumerate(map(json.loads, f)):
                if (
                    i >= count
                    or not abs(row["t"] - i / 30) < 1e-6
                    or not abs(row["readyAt"] - i / 30 - 0.2) < 1e-6
                ):
                    raise ValueError("Misaligned lens observations")
                for lens, stream in zip(lenses, streams, strict=True):
                    idx, frame = next(stream, (None, None))
                    if idx != i:
                        raise ValueError("Missing lens exposure")
                    p = lens.push(i, row["readyAt"], row["candidates"], frame)
                    if p is not None:
                        yield p
                seen += 1
            if not 0 <= count - seen <= 6:
                raise ValueError("Incomplete optical stream")
        finally:
            for stream in streams:
                stream.close()


def write_journal(root, optical, out):
    n = 0

    def records():
        nonlocal n
        for row in forecast(root, optical):
            n += 1
            yield row

    digest = write(out, records())
    return {
        "schema": "apparent-area-v1",
        "sha256": digest,
        "estimates": n,
        "scoreEligible": False,
    }
