"""Fit the optional release-window voters on three archived visual reviews.

Offline only. The output contains scalar tree and linear weights, no
Python objects, training times or label records. Input directory is a
SWOOSH 27 kit. Neither the 219 target nor 084 or later transfers may train.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .plai_metric_contacts import extract
from .plai_pause import design, infer, measurements

TRAINING = (("stable", "fixed"), ("unseen", "unseen"), ("blind", "blind"))
PINS = {
    "stable": [
        "d91d5b176110f9c8e1ed0fc6401f3fe483805b1346fab178cbc7cc578f03edd2",
        "64d0d0e59b30f578793a864566158ef03af259a2ce254a84a7589eb4a175dbca",
        "88d72166512e222e184e975f8f8bef8866627ae81ee6174e880ca3bc35cd9705",
    ],
    "unseen": [
        "21c10bad710d5c6d817edb8bf8755c7607bb5fb5a59b51e4d4e679adc1b91dee",
        "84fc3bd7e776d8a55639b0ed624ac1b33250c759611fbb933536b888098ddcbf",
        "3c79ce47f940ee446ac5e66c27b78a84c4879b4e64c6f065fe1ea43f77c4d2e9",
    ],
    "blind": [
        "4075ea1dfc4071e5a3418531247660088218d4fa549d750e075a0755d62288eb",
        "a265adea492db960d1abbc3e7d0343f35104c16f65d93ecf55474f715a1239ba",
        "6315b9e655ed332167934741d370d2d86b20c713f06b2729330af63d456797a7",
    ],
}


def digest(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def batch(root, name, label):
    directory = root / "runs" / name
    optical, area = directory / "optical.jsonl", directory / "apparent-range.jsonl"
    review = root / "review" / (label + ".json")
    if [digest(p) for p in (optical, area, review)] != PINS[name]:
        raise ValueError("Unexpected training journals or labels")
    tr, end = extract(area, optical)
    t, b, x = design(measurements(optical, tr, end))
    r = json.loads(review.read_bytes())
    y = np.zeros(len(t))
    w = np.zeros(len(t))
    for row in r.get("all", r)["labels"]:
        if row["kind"] == "point" and row["side"] and row["confidence"] != "low":
            y[abs(t - row["t"]) <= 0.95] = 1
            w[abs(t - row["t"]) <= 0.65] = int(row["side"] == "near") * 2 - 1
    return b, x, y, w


def flip(rows):
    return rows.reshape(len(rows), -1, 2, 25)[:, :, ::-1, :].reshape(rows.shape)


def learn(data):
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    b, x, y, w = [np.concatenate(group) for group in zip(*data, strict=True)]
    tree = GradientBoostingClassifier(
        n_estimators=64,
        learning_rate=0.07,
        max_depth=3,
        random_state=28,
        min_samples_leaf=55,
        max_features=0.4,
        subsample=0.8,
    )
    tree.fit(b, y)
    z = x[w != 0]
    win = make_pipeline(StandardScaler(), LogisticRegression(C=0.002, max_iter=500))
    win.fit(np.concatenate([z, flip(z)]), np.concatenate([w[w != 0], -w[w != 0]]))
    linear = win[1].coef_[0] / win[0].scale_
    symmetric = (linear - flip(linear.reshape(1, -1))[0]) / 2
    trees = []
    for item in tree.estimators_[:, 0]:
        p = item.tree_
        trees.append(
            [
                v.tolist()
                for v in (
                    p.feature,
                    p.threshold,
                    p.children_left,
                    p.children_right,
                    p.value[:, 0, 0] * tree.learning_rate,
                )
            ]
        )
    model = {
        "bias": math.log(y.mean() / (1 - y.mean())),
        "trees": trees,
        "side": symmetric.tolist(),
    }
    a, c = infer(model, b, x)
    np.testing.assert_allclose(tree.predict_proba(b)[:, 1], a, atol=1.0e-7)
    np.testing.assert_allclose(
        (win.predict_proba(x)[:, 1] + win.predict_proba(flip(x))[:, 0]) / 2,
        c,
        atol=1.0e-7,
    )
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = learn([batch(args.kit, *entry) for entry in TRAINING])
    with args.output.open("x") as out:
        json.dump(model, out, separators=(",", ":"), allow_nan=False)
        out.write("\n")
    print(digest(args.output))
