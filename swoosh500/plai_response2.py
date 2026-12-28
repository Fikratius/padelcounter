"""Estimate rally ends and court-side winners from the optical net stream.

The short mode uses 3.34 s and the extended mode 5.54 s after the proposed
time on the 360 ms replay. These are availability bounds after upstream
rendering, not real-device latency. No inference feature includes match time,
team identity, a score or a reference event. Outputs are proposals only.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.special import expit

from . import plai_reaction as players
from .plai_net_flight import moving
from .plai_reacquire import unpack
from .plai_twin_gap import anchors


@dataclass(frozen=True)
class Mode:
    windows: tuple
    recent: int
    history: int
    past: int
    future: int
    smoothing: int
    threshold: float
    flight_weight: float


# All time offsets are in 200 ms bins. Moving averages are centered and their
# future support is charged to the release clock.
SHORT = Mode(((-25, -12), (-12, -5), (-5, 0), (0, 5), (5, 11)),
             5, 305, 12, 4, 1, .475, .25)
EXTENDED = Mode(((-25, -13), (-13, -5), (-5, 1), (1, 6), (6, 12), (12, 20)),
                10, 260, 20, 5, 2, .375, .30)
SHIFT = 2
REARM = 35
SIDE_RADIUS = 3


def flights(path):
    """Separate motion of a monocular bearing from measured stereo movement."""
    stereo, angular, last = [], [], {}
    with path.open() as f:
        header = json.loads(next(f))
        if header.get("mountSide") != 1:
            raise ValueError("Expected the fixed net camera mount")
        for i, line in enumerate(f):
            row = json.loads(line)
            pairs = unpack(row)
            if len(pairs) != 1:
                continue
            side, pair = next(iter(pairs.items()))
            t = row["t"] - players.ORIGIN
            for point in anchors({(side, i): pair}).values():
                stereo.append((t, *point))
            motion = []
            for camera, (_, direction) in pair.items():
                key = side, camera
                if key in last:
                    j, old = last[key]
                    dt = i-j
                    speed = np.linalg.norm(old-direction)*50/dt
                    if dt < 4 and .07 < speed < 15:
                        motion.append(speed)
                last[key] = i, direction
            if motion:
                angular.append((t, side, max(motion)))
    return moving(np.asarray(stereo).reshape(-1, 4)), np.asarray(angular).reshape(-1, 3)


def flight_bins(ts, stereo, angular):
    """Counts per half-court: height, depth, lateral reach and change of depth."""
    x = np.zeros((len(ts), 2, 11))

    def grid(obs):
        i = np.floor(5*(obs[:, 0]-ts[0])+1e-5).astype(int)
        keep = (i >= 0) & (i < len(ts))
        return i[keep], obs[keep].T

    i, (t, length, lateral, height) = grid(stereo)
    side = (length > 0).astype(int)
    d = np.diff(abs(length), prepend=0)
    dt = np.diff(t, prepend=-np.inf)
    signal = np.stack((np.ones_like(length), abs(length) < 3, abs(length) > 7,
                       height < .65, height > 1.8, abs(lateral) > 3.5,
                       (dt < .1) & (d > .05), (dt < .1) & (d < -.05),
                       np.clip(abs(length)/4, 0, 1)), axis=1)
    np.add.at(x[:, :, :9], (i, side), signal)
    i, (_, half, speed) = grid(angular)
    side = (half > 0).astype(int)
    np.add.at(x[:, :, 9], (i, side), 1.)
    np.add.at(x[:, :, 10], (i, side), speed)
    return x


def paired(pair, old, side):
    """Measure whether partners move together or one is left chasing."""
    velocity = players.motion(pair, old)
    speed = np.linalg.norm(velocity, axis=1)
    coherence = slower = 0.
    if len(velocity) == 2:
        coherence = (velocity[0] @ velocity[1]) / (speed.prod()+.2)
        slower = min(speed)
    return players.body(pair, old, side) + [coherence, slower, speed.sum()]


def observe(path, train_id=None):
    ts, ready, pairs, _ = players.observed(path, train_id)
    stereo, angular = flights(path)
    bodies = np.array([[paired(pairs[i][j], pairs[max(i-2, 0)][j], j*2-1)
                        for j in (0, 1)] for i in range(len(ts))])
    ball = flight_bins(ts, stereo, angular)
    return ts, ready, np.concatenate((bodies, np.log1p(ball)), axis=-1), stereo, angular


def terminal_cue(t, stereo, angular):
    """Which half saw the last credible movement? Its opponent gets a weak vote."""
    def direction(obs, depth):
        start, end = np.searchsorted(obs[:, 0], [t-2, t+1.2])
        a = obs[start:end]
        if not len(a):
            return 0.
        weight = np.exp((a[:, 0]-t-1.2)/.55)
        sign = np.clip(a[:, 1]/2, -1, 1) if depth else a[:, 1]
        return float(weight @ sign / weight.sum())
    return direction(stereo, True) + .4*direction(angular, False)


def features(raw, mode):
    ts, ready, z, stereo, angular = raw
    end = mode.windows[-1][1]
    idx = np.arange(25, len(ts)-end-1)
    if len(idx) <= mode.past+mode.future+2*mode.smoothing:
        raise ValueError("Recording is too short")
    c = np.cumsum(z, axis=0)
    windows = [(c[idx+b]-c[idx+a])/(b-a) for a, b in mode.windows]
    pre, late, at, post, rest = windows[:5]
    if mode == SHORT:
        windows.extend([rest-pre, rest-late, post-at, rest-at])
    else:
        recover = windows[5]
        windows.extend([rest-late, post-at, recover-at, (rest+recover)/2-(pre+late)/2])
    stacks = np.stack(windows, axis=2)
    total, delta = stacks.sum(axis=1), stacks[:, 0]-stacks[:, 1]

    # Normalize motion asymmetry from the past only. The winner uses the
    # actual relative response, so swapping court halves flips its margin.
    start = np.maximum(0, idx-mode.history)
    base = (c[idx-mode.recent]-c[start])/(idx-mode.recent-start)[:, None, None]
    adjusted = delta.copy()
    adjusted[:, :len(mode.windows)] -= (base[:, 0]-base[:, 1])[:, None, :]

    def flatten(x):
        return x.reshape(len(idx), -1)

    def symmetric(cols):
        return np.hstack([flatten(total[:, :, cols]), flatten(abs(adjusted[:, :, cols]))])

    # 0..23 are plai_reaction.body, 24..26 paired motion, 27..37 flight_bins.
    pace = [8, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26]
    ball = [27, 28, 29, 30, 31, 33, 34, 36, 37]
    if mode == SHORT:
        pace[1:1] = [10, 11]
    timing = symmetric(pace + ball)
    moving_ball = symmetric(ball if mode == SHORT else list(range(27, 38)))
    winner = [8, 12, 13, 14, 16, 17, 18, 19, 20, 21, 24, 25, 26, 27, 30, 36]
    response = flatten(delta[:, 1:len(mode.windows), winner])
    cues = np.array([terminal_cue(t, stereo, angular) for t in ts[idx]])
    active = ((c[idx+1, :, 26]-c[idx-15, :, 26]).sum(axis=1) > 0) | (
        (c[idx+1, :, 36]-c[idx-15, :, 36]).sum(axis=1) > 0)
    return dict(t=ts[idx], ready=ready[idx+end], timing=timing, ball=moving_ball,
                response=response, cue=cues, active=active)


def training(root, modes):
    data = {mode: [] for mode in modes}
    for folder, ident, start in sorted(players.TRAIN, key=lambda a: f"{a[1]}-{a[2]}"):
        name = f"{ident}-{start}"
        path = root/folder/f"rig-{name}"/"optical.jsonl"
        raw = observe(path, "plai-"+name)
        annotations = json.loads((root/"train"/f"456242{ident}.json").read_text())
        for mode in modes:
            row = features(raw, mode)
            t = row["t"]
            labels = [r for r in annotations if t[0] <= r["t"] <= t[-1] and r.get("kind", "point") == "point"]
            truth = np.array([r["t"] for r in labels])
            side = np.array([{"near": 1, "far": 0, None: -1}[r["side"]] for r in labels])
            if not len(truth) or not np.all(np.diff(truth) > 0):
                raise ValueError("Missing or invalid training labels")
            d = abs(t[:, None]-truth)
            row.update(video=ident, truth=truth, side=side, dist=d.min(1), who=side[d.argmin(1)])
            data[mode].append(row)
    return data


def fit(rows):
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression

    def stack(key):
        return np.concatenate([r[key] for r in rows])

    d, who = stack("dist"), stack("who")
    # Only classify negatives in reviewed neighborhoods, with a guard interval.
    review = (d <= 1.5) | ((d >= 2.5) & (d < 8))
    models = {}
    for key in ("timing", "ball"):
        x = stack(key)[review]
        mean, scale = x.mean(0), np.maximum(x.std(0), .05)
        tree = ExtraTreesClassifier(n_estimators=92, min_samples_leaf=10, class_weight="balanced",
                                    random_state=41, n_jobs=1)
        tree.fit((x-mean)/scale, d[review] <= 1.5)
        models[key] = tree, mean, scale
    known = (d <= 1) & (who >= 0)
    x, y = stack("response")[known], who[known]
    x, y = np.r_[x, -x], np.r_[y, 1-y]
    scale = np.maximum(x.std(0), .05)
    side = LogisticRegression(C=.1, fit_intercept=False, class_weight="balanced", max_iter=500)
    side.fit(x/scale, y)
    models["coef"] = side.coef_[0]/scale
    return models


def predict(models, row, mode):
    def probability(key):
        tree, mean, scale = models[key]
        return tree.predict_proba((row[key]-mean)/scale)[:, 1]

    p, flight = probability("timing"), probability("ball")
    if mode == SHORT:
        p = (p + flight)/2
    timing = uniform_filter1d(p, 2*mode.smoothing+1)
    near = uniform_filter1d(expit(row["response"] @ models["coef"]), 2*SIDE_RADIUS+1)
    # This is a signed ranking statistic, not a calibrated probability.
    margin = near-.5 + mode.flight_weight*row["cue"]
    return timing, flight, margin


def proposals(row, pred, mode):
    timing, flight, margin = pred
    last = -REARM
    for i in range(mode.past+mode.smoothing, len(timing)-mode.future-mode.smoothing):
        if i-last < REARM or not row["active"][i] or timing[i] < mode.threshold:
            continue
        if mode == EXTENDED and flight[i] < .1:
            continue
        if np.argmax(timing[i-mode.past:i+mode.future+1]) != mode.past:
            continue
        last = i
        j = i+SHIFT
        release = max(i+mode.future+mode.smoothing, j+SIDE_RADIUS)
        side = None if abs(margin[j]) < 1e-9 else ("near" if margin[j] > 0 else "far")
        yield dict(t=round(float(row["t"][j]), 4), availableAt=round(float(row["ready"][release]), 4),
                   side=side, margin=round(float(margin[j]), 8), p=round(float(timing[i]), 6),
                   scoreEligible=False)


def check(rows, mode):
    """Grouped development estimates. Hyperparameters used these folds."""
    stats = []
    for video in sorted({r["video"] for r in rows}):
        models = fit([r for r in rows if r["video"] != video])
        for r in rows:
            if r["video"] != video:
                continue
            pred = predict(models, r, mode)
            events = list(proposals(r, pred, mode))
            truth, side = r["truth"], r["side"]
            hit, extra, joint = set(), 0, 0
            for event in events:
                d = abs(truth-event["t"])
                k = int(np.argmin(d))
                if d[k] <= 2 and k not in hit:
                    hit.add(k)
                    joint += int(side[k] >= 0 and event["side"] == ("near" if side[k] else "far"))
                elif d[k] <= 8:
                    extra += 1
            ix = np.argmin(abs(r["t"][:, None]-truth), axis=0)
            correct = (((pred[2][ix] > 0) == side) & (side >= 0) & (abs(pred[2][ix]) >= 1e-9)).sum()
            stats.append([len(truth), len(events), len(hit), extra, joint, (side >= 0).sum(), correct])
    print("development: labels proposals hits extras-within-8s joint known correct-given-time",
          np.sum(stats, axis=0).tolist())


def run(root, optical, out, check_folds=False):
    modes = {"short": SHORT, "extended": EXTENDED}
    data = training(root, list(modes.values()))
    raw = observe(optical)
    out.mkdir(parents=True, exist_ok=False)
    for key, mode in modes.items():
        print(key)
        if check_folds:
            check(data[mode], mode)
        row = features(raw, mode)
        pred = predict(fit(data[mode]), row, mode)
        events = list(proposals(row, pred, mode))
        print(len(events), "proposals")
        players.write(out/(key+".jsonl"), events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory with pass1, more and train")
    parser.add_argument("optical", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.root, args.optical, args.out, args.check)
