"""Provisional positions estimated independently for each net lens.

No stereo input, player poses or score context. Report net-normal depth
and Euclidean distance from the observing lens separately. A low turn
is not proof of a bounce. Learned ranges never certify or award points.
The compact model is trained on simulated geometry at 30 Hz only.
"""

import json
from collections import Counter
from functools import lru_cache
from math import dist, hypot, isfinite
from pathlib import Path

from . import rig_input
from .plai_causal_depth import CausalDepth
from .plai_floor_range import FloorRange
from .plai_lens_consensus import add_votes, consensus
from .plai_lens_motion import MotionWindow
from .plai_rig_judge import HEADER, write

LENSES = ("-1:0", "-1:1", "1:0", "1:1")
WAIT = 0.43
MAX_RISK = 0.42


@lru_cache(maxsize=1)
def models():
    return json.loads(Path(__file__).with_name("plai_lens_model.json").read_bytes())


def predict(model, x):
    score, trees = model
    for nodes in trees:
        p = nodes[0]
        while isinstance(p, list):
            feature, cut, lo, hi = p
            p = nodes[lo if x[feature] <= cut else hi]
        score += p
    return score


def learned(group, i, row):
    depth, risk = models()
    cost = predict(risk, row)
    if cost > MAX_RISK or not isfinite(cost):
        return
    t, r = group[i]
    ox, oy, oz = r["origin"]
    x, y, z = r["direction"]
    # A depth error at a grazing angle is amplified in lens distance.
    if abs(x) < 0.70710678:
        return
    d = predict(depth, row)
    scale = min((d * r["side"] - ox) / x, row[3] / hypot(x, y))
    d = r["side"] * (ox + x * scale)
    if not 0.1 <= d <= 10 or scale <= 0.10:
        return
    return dict(
        t=t,
        camera=r["camera"],
        method="lens_motion",
        side=r["side"],
        depth=d,
        lateral=oy + y * scale,
        height=oz + z * scale,
        risk=max(0.0, cost),
        observationId=r["observationId"],
        supportIds=[a["observationId"] for _, a in group if a is not r],
        observed=False,
        scoreEligible=False,
    )


class LensDepth:
    """One stream per physical lens. No flush at EOF or backdating."""

    def __init__(self, camera, *, motion=True):
        self.floor = FloorRange(camera)
        self.camera = camera
        self.history = CausalDepth()
        self.motion = MotionWindow(camera) if motion else None
        self.pending = {}

    def push(self, frame):
        t = frame["t"]
        single = {k: frame[k] for k in ("t", "readyAt")}
        rays = [r for r in frame["candidates"] if r["camera"] == self.camera]
        single["candidates"] = rays
        results = self.floor.push(single)
        gravity = self.history.push(single)
        if len(rays) == 1 and rays[0]["direction"][0] * rays[0]["side"] > 0.02:
            self.pending[t] = (rays[0], {})
            if gravity is not None:
                self.pending[t][1]["gravity"] = dict(gravity, camera=self.camera)
        elif rays and self.motion:
            self.motion = MotionWindow(self.camera)
        if self.motion and gravity is not None:
            add_votes(self.pending, self.history.history, gravity)
        for candidate in results:
            if candidate["floorMargin"] > 0 and candidate["t"] in self.pending:
                self.pending[candidate["t"]][1]["floor"] = candidate
        if self.motion and (not rays or t in self.pending):
            for group, i, _, x in self.motion.push(single):
                stamp = group[i][0]
                if stamp in self.pending:
                    guess = learned(group, i, x)
                    if guess:
                        self.pending[stamp][1]["motion"] = guess
        released = []
        while self.pending:
            stamp = next(iter(self.pending))
            if stamp + WAIT > t + 1e-8:
                break
            r, choices = self.pending.pop(stamp)
            votes = choices.pop("votes", [])
            if not choices:
                extra = consensus(stamp, r, votes)
                if extra is None:
                    continue
                choices["consensus"] = extra
            # Disagreeing physical and statistical scales are unsafe to merge.
            values = [g["depth"] for g in choices.values()]
            if "gravity" not in choices and max(values) - min(values) > 1.45:
                continue
            item = (
                choices.get("gravity")
                or choices.get("floor")
                or choices.get("motion")
                or choices["consensus"]
            )
            d = item["depth"]
            xyz = (d * item["side"], item["lateral"], item["height"])
            if not (0.06 <= d <= 10 and abs(xyz[1]) <= 5.001 and 0.01 <= xyz[2] <= 7):
                continue
            released.append(
                dict(item, readyAt=frame["readyAt"], distanceM=dist(xyz, r["origin"]))
            )
        return released


def forecast(optical, cameras=LENSES):
    if not cameras or len(set(cameras)) != len(cameras):
        raise ValueError("Expected distinct lenses")
    with Path(optical).open() as stream:
        h = json.loads(next(stream))
        if (
            set(h) != HEADER
            or h["fps"] not in (30, 50)
            or h["schema"] != "swoosh-rays-v1"
            or h["mountSide"] != 1
            or not rig_input.valid_clock(h)
            or not h["start"] >= 0
        ):
            raise ValueError("Unexpected four-camera header")
        tracks = [
            LensDepth(c, motion=h["fps"] == 30 and rig_input.simulated())
            for c in cameras
        ]
        for i, q in enumerate(map(json.loads, stream)):
            if (
                set(q) - {"t", "readyAt", "players", "candidates"}
                or not abs(q["t"] - h["start"] - i / h["fps"]) < 1e-6
            ):
                raise ValueError("Unexpected packet or clock")
            for track in tracks:
                yield from track.push(q)


def write_journal(optical, out):
    counts = Counter()

    def records():
        for p in forecast(optical):
            counts[p["method"]] += 1
            yield p

    digest = write(Path(out), records())
    return dict(
        schema="single-lens-v1",
        sha256=digest,
        methods=dict(counts),
        estimates=sum(counts.values()),
        scoreEligible=False,
    )
