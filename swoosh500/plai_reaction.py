"""Estimate rally ends and winning court half using player reactions and sparse rays.

Consumes a 5 Hz player stream with optional 50 Hz rays. No point boundaries,
score, team mapping, or match metadata enter inference. Outputs diagnostics
only. The camera rig's own reconstruction latency is not estimated here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

HZ = 5
PRE = 25
POST = 12
PEAK = 10
DEAD = 35
GATE = .375
SHIFT = 2
TRAIN = (("pass1", "152", 330), ("pass1", "154", 310), ("pass1", "232", 1290),
         ("more", "152", 600), ("more", "154", 570), ("more", "232", 1080))
ORIGIN = .066


def observed(path, train_id=None):
    """Read the two player pairs and ball rays, assigning each to a 200 ms bin."""
    times, ready, pairs, rays = [], [], [], []
    lag = None
    with open(path, encoding="utf8") as f:
        head = json.loads(next(f))
        if train_id is not None and head["matchId"] != train_id:
            raise ValueError("Unexpected training clip")
        if (head["fps"] != 50 or head["schema"] != "swoosh-rays-v1"
                or head["clockId"] != "twin-pixels"):
            raise ValueError("Expected 50 Hz rays")
        for i, line in enumerate(f):
            frame = json.loads(line)
            if lag is None:
                lag = round(frame["readyAt"]-frame["t"], 6)
            if (lag not in (.2, .36) or set(frame) - {"t", "players", "candidates", "readyAt"}
                    or ("players" in frame) != (i % 10 == 0)
                    or not abs(frame["t"] - head["start"] - i / 50) < 1e-6
                    or not abs(frame["readyAt"] - frame["t"] - lag) < 1e-6):
                raise ValueError("Missing or invalid packet")
            if "players" in frame:
                times.append(frame["t"])
                ready.append(frame["readyAt"])
                p = frame["players"]["players"]
                if (frame["players"]["t"] != frame["t"] or not frame["t"] <= frame["players"]["readyAt"] <= frame["readyAt"]
                        or set(frame["players"]) != {"t", "readyAt", "players"}
                        or len(p) > 4 or any(set(v) != {"xy", "side", "observed"}
                                           or type(v["observed"]) is not bool or v["side"] not in (-1, 1) or len(v["xy"]) != 2
                                           or not np.isfinite(v["xy"]).all() for v in p)):
                    raise ValueError("Invalid player observations")
                pairs.append([np.array([v["xy"] for v in p if v["observed"] and v["side"] == s], dtype=float).reshape(-1, 2) for s in (-1, 1)])
                rays.append([[], []])
            ready[-1] = max(ready[-1], frame["readyAt"])
            for c in frame["candidates"]:
                if (not frame["t"] <= c["readyAt"] <= frame["readyAt"]
                        or set(c) - {"camera", "side", "origin", "direction", "angularSigma",
                                     "readyAt", "observationId", "provenance"}
                        or c["provenance"] != "input_ray" or c["side"] not in (-1, 1)
                        or len(c["direction"]) != 3
                        or not np.isfinite(c["direction"]).all()):
                    raise ValueError("Invalid ray")
                s = int(c["side"] > 0)
                rays[-1][s].append(c)
                ready[-1] = max(ready[-1], c["readyAt"])
    if times and i % 10 != 9:
        for a in (times, ready, pairs, rays):
            a.pop()  # Do not release a partial final bin
    if len(times) <= PRE + POST + PEAK or not np.allclose(np.diff(times), 1/HZ, atol=0.001):
        raise ValueError("Expected continuous player stream at 5 Hz")
    return np.array(times)-ORIGIN, np.maximum.accumulate(ready)-ORIGIN, pairs, rays


def motion(pair, old):
    """Match by mutual proximity within a short interval. Ignore impossible jumps."""
    if not len(old) or not len(pair):
        return np.zeros((0, 2))
    d = np.linalg.norm(pair[:, None] - old, axis=-1)
    j = d.argmin(1)
    keep = (d.argmin(0)[j] == np.arange(len(pair))) & (d.min(axis=1) < 2.6)
    return (pair - old[j])[keep] * (HZ / 2)


def body(pair, old, side):
    # Positive depth and velocity mean distance and motion away from the net.
    active = len(pair)
    x = np.abs(pair[:, 0] - 5) if active else np.array([2.5])
    depth = np.abs(pair[:, 1] - 10) if active else np.array([5])
    span = np.linalg.norm(pair[0] - pair[1]) if active == 2 else 4.0
    speed = motion(pair, old)
    tracked = len(speed)
    if not tracked:
        speed = np.zeros((1, 2))
    v = np.linalg.norm(speed, axis=1)
    dy = speed[:, 1] * side
    return [
        active, tracked, depth.mean(), depth.min(), depth.max(), np.ptp(depth),
        x.max(), x.mean(), span, active == 2 and span < 2.6, depth.min() < 3.5,
        depth.max() > 7.5, v.max(), v.mean(), v.max() > 1.9,
        v.max() > 3.0, np.abs(speed[:, 0]).max(), np.abs(dy).max(),
        dy.max(), dy.min(), dy.mean(), tracked > 0 and v.max() < 0.55,
        tracked == 2 and dy.max() < -0.4, tracked == 2 and dy.min() > 0.4,
    ]


def ball(rays):
    if not rays:
        return [0.] * 8
    d = np.array([r["direction"] for r in rays])
    return [len(rays), len({r["camera"] for r in rays}) == 2, len(rays) >= 4,
            np.sum(d[:, 2] > 0.14), np.sum(d[:, 2] < -0.06), np.sum(abs(d[:, 1]) > 0.65),
            d[:, 2].mean(), np.ptp(d, axis=0).max()]


def features(path, train_id=None):
    times, ready, pairs, rays = observed(path, train_id)
    def row(i, j):
        v = body(pairs[i][j], pairs[max(0, i - 2)][j], j * 2 - 1)
        v.extend(ball(rays[i][j]))
        return v
    z = np.asarray([[row(i, j) for j in (0, 1)] for i in range(len(times))], dtype=np.float32)
    c = np.cumsum(z, axis=0, dtype=np.float64)
    idx = np.arange(PRE, len(times) - POST)
    # Past rally, final exchange, last action, early response, recovery.
    means = [(c[idx+b] - c[idx+a]) / (b-a) for a, b in
             [(-25, -10), (-10, -4), (-4, 1), (1, 6), (6, 12)]]
    means += [means[4] - means[1], means[3] - means[2], means[4] - means[2]]
    x = np.concatenate(means, axis=-1).astype(np.float32)
    a, b = x[:, 0], x[:, 1]
    # Prevent the classifier from treating absolute court half as evidence.
    # Side uses spacing, speeds, coordinated retreat and low rays.
    cols = [8, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23, 24, 28]
    delta = (a-b).reshape(len(idx), 8, 32)[:, 1:5, cols].reshape(len(idx), -1)
    return times[idx], ready[idx + POST], np.hstack([a+b, abs(a-b)]), delta


def examples(stream, labels):
    ts, _, motion_x, side_x = stream
    mask = [l for l in labels if ts[0] <= l["t"] <= ts[-1]]
    if not mask:
        raise ValueError("No training examples")
    d = abs(ts[:, None] - np.array([l["t"] for l in mask]))
    distance = d.min(axis=1)
    who = np.array([{"near": 1, "far": 0, None: -1}[l["side"]] for l in mask])[d.argmin(axis=1)]
    return motion_x, side_x, distance, who


def learn(data):
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    x, delta, dist, y = [np.concatenate(rows) for rows in zip(*data)]
    # Only use negative samples within the reviewed neighbourhoods.
    train = (dist <= 1) | ((dist >= 2.25) & (dist <= 8))
    tx = x[train]
    mean, scale = tx.mean(axis=0), np.maximum(tx.std(axis=0), .2)
    timing = ExtraTreesClassifier(n_estimators=140, min_samples_leaf=10,
                                  class_weight="balanced", random_state=41, n_jobs=1)
    timing.fit((tx-mean)/scale, dist[train] <= 1)
    known = (dist <= .8) & (y >= 0)
    mirrored = np.r_[delta[known], -delta[known]].astype(float)
    std = mirrored.std(axis=0)
    std[std == 0] = 1
    side = LogisticRegression(C=.01, fit_intercept=False, max_iter=500)
    side.fit(mirrored/std, np.r_[y[known], 1-y[known]])
    return timing, mean, scale, side.coef_[0]/std


def dense(models, stream):
    ts, ready, x, delta = stream
    timing, mean, scale, coef = models
    p = timing.predict_proba((x-mean)/scale)[:, 1]
    near = expit(delta @ coef)
    return ts, ready, p, near


def peaks(pred):
    ts, ready, p, near = pred
    last = -DEAD
    for i in range(PEAK, len(ts) - PEAK):
        if i - last < DEAD or p[i] < GATE or i != np.argmax(p[i-PEAK:i+PEAK+1]) + i - PEAK:
            continue
        last = i
        j = i + SHIFT
        # Smooth the side across +/- 400 ms, within the peak confirmation window.
        q = round(float(near[j-2:j+3].mean()), 6)
        side = None if q == .5 else ("near" if q > .5 else "far")
        yield dict(t=round(float(ts[j]), 4), availableAt=round(float(ready[i + PEAK]), 4),
                   side=side, p=round(float(p[i]), 6), nearProbability=q, scoreEligible=False)


def training(root):
    for folder, ident, start in TRAIN:
        clip = f"{ident}-{start}"
        f = root / folder / f"rig-{clip}" / "optical.jsonl"
        labels = json.loads((root/"train"/f"456242{ident}.json").read_text())
        stream = features(f, "plai-" + clip)
        t = stream[0]
        labels = [l for l in labels if t[0] <= l["t"] <= t[-1] and l.get("kind", "point") == "point"]
        yield ident, examples(stream, labels), stream, labels


def validate(rows):
    # Development estimates only. Model family and parameters selected on these folds.
    for hold in sorted(set(r[0] for r in rows)):
        model = learn([r[1] for r in rows if r[0] != hold])
        for ident, _, stream, labels in rows:
            if ident != hold:
                continue
            pred = dense(model, stream)
            ts, _, _, near = pred
            events = list(peaks(pred))
            hit, extra, joint, correct, known = set(), 0, 0, 0, 0
            y = np.array([l["t"] for l in labels])
            for e in events:
                d = abs(y - e["t"])
                j = int(d.argmin())
                if d[j] <= 2 and j not in hit:
                    hit.add(j)
                    joint += int(e["side"] is not None and e["side"] == labels[j]["side"])
                elif d[j] <= 8:
                    extra += 1
            for l in labels:
                if l["side"]:
                    known += 1
                    prob = near[np.argmin(abs(ts-l["t"]))]
                    correct += int(prob != .5 and (prob > .5) == (l["side"] == "near"))
            print(hold, "hit,extra,miss,joint,correctGivenTime,known",
                  len(hit), extra, len(y)-len(hit), joint, correct, known)


def write(path, rows):
    with path.open("x") as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=f)
    print(path, hashlib.sha256(path.read_bytes()).hexdigest())


def run(root, targets, out, check=False):
    rows = list(training(root))
    if check:
        validate(rows)
    model = learn([r[1] for r in rows])
    for target in targets:
        folder = out / target.parent.name
        folder.mkdir(parents=True, exist_ok=False)
        pred = dense(model, features(target))
        events = list(peaks(pred))
        print(target, len(events))
        write(folder / "events.jsonl", events)
        write(folder / "conditional.jsonl", (
            dict(estimateAt=round(float(t), 4), availableAt=round(float(ready), 4),
                 nearProbability=round(float(q), 6), scoreEligible=False)
            for t, ready, q in zip(pred[0], pred[1], pred[3])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Private training archive root")
    parser.add_argument("out", type=Path)
    parser.add_argument("targets", type=Path, nargs="+", help="50 Hz optical.jsonl streams")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.root, args.targets, args.out, args.check)
