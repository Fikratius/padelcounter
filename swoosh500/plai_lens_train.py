"""Fit a compact one-camera prior from independent, paired *training* streams.

Training labels are net depths from simultaneous two-lens intersections.
Features for either observation are computed over just that lens. Do not
supply holdout matches here. No score, annotation, source reconstruction,
player track or match id is used. A 1 s buffer between blocks keeps
overlapping windows out of residual calibration.

Usage: python -m swoosh500.plai_lens_train weights.json --early A.jsonl --full B.jsonl C.jsonl
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .plai_lens_depth import LENSES
from .plai_lens_motion import windows
from .plai_rig_exchange import bearing


def samples(path, end):
    with path.open() as f:
        header = json.loads(next(f))
        if (
            header.get("clockId") != "twin-pixels"
            or header.get("fps") != 30
            or header.get("start") != 0
        ):
            raise ValueError("Train on a 30 Hz virtual optical stream from the start")
        # Drop all player measurements before building the training set.
        rows = [
            {k: p[k] for k in ("t", "readyAt", "candidates")}
            for p in map(json.loads, f)
        ]
    truth = {}
    for packet in rows:
        t = packet["t"]
        pair = packet["candidates"]
        if len(pair) != 2 or pair[0]["camera"] == pair[1]["camera"]:
            continue
        b = bearing(t, pair)
        if b and b.depth > 0:
            truth[t] = b.depth
    for camera in LENSES:
        for group, i, _, x in windows(rows, camera):
            t, ray = group[i]
            if t not in truth or t >= end:
                continue
            offset = ray["side"] * ray["origin"][0]
            if truth[t] - offset <= x[0] * x[3] * 1.2:
                yield t, truth[t], offset, *x


def train(data, target, n):
    model = HistGradientBoostingRegressor(
        max_leaf_nodes=10,
        max_iter=n,
        min_samples_leaf=60,
        l2_regularization=1,
        random_state=42,
        loss="absolute_error",
        early_stopping=False,
    )
    return model.fit(data[:, 3:], target)


def pack(tree):
    # Numeric splits only. JSON avoids executable deserialization at inference.
    trees = []
    for (stage,) in tree._predictors:
        nodes = []
        for n in stage.nodes:
            if n["is_categorical"]:
                raise ValueError("Unsupported branch")
            if n["is_leaf"]:
                nodes.append(round(float(n["value"]), 7))
            else:
                nodes.append(
                    [
                        int(n["feature_idx"]),
                        round(float(n["num_threshold"]), 10),
                        int(n["left"]),
                        int(n["right"]),
                    ]
                )
        trees.append(nodes)
    return [float(tree._baseline_prediction.ravel()[0]), trees]


def fit(early, full):
    if len({p.resolve() for p in [early, *full]}) != 1 + len(full):
        raise ValueError("Duplicate optical input")
    data = np.asarray(
        [r for p in [early, *full] for r in samples(p, 2000 if p == early else np.inf)]
    )
    main = data[data[:, 0] % 90 < 63]
    check = data[data[:, 0] % 90 >= 64]
    depth = train(main, main[:, 1], 92)
    predictions = np.maximum(
        0.07,
        np.minimum(
            depth.predict(check[:, 3:]), check[:, 2] + check[:, 3] * check[:, 6]
        ),
    )
    risk = train(check, abs(predictions - check[:, 1]), 52)
    return [pack(depth), pack(risk)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--early",
        required=True,
        type=Path,
        help="Training stream, targets before 2000s. Evaluate only after 2001s.",
    )
    parser.add_argument("--full", required=True, type=Path, nargs="+")
    args = parser.parse_args()
    with args.output.open("x") as output:
        json.dump(
            fit(args.early, args.full), output, separators=(",", ":"), allow_nan=False
        )
        output.write("\n")
