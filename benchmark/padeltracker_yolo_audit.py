"""Paired localization audit and estimated frame overlap with YOLO training."""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from padeltracker_audit import LENGTHS, TOLERANCES, analyze, load
from padeltracker_yolo import BASE, CHECKPOINT, NAME

TRACK = "tracknetv3_detector"


def bucket(box):
    if box is None:
        return "empty"
    x, y, w, h = box
    if .2 <= (y + h / 2) / 1080 <= .8 and w*h < 90:
        return "middle"
    if min(x, y, 1920-x-w, 1080-y-h) < 150:
        return "border"
    return "small" if w*h <= 90 else "large"


def estimate_split(labels):
    # Reconstruct the sampling order in HugoFernandezz/PadelTracker,
    # 176f47c, src/07_preparar_dataset.py. Not an authenticated training manifest.
    selected = []
    positives = set()
    with ZipFile(labels) as z:
        for sex in "FM":
            doc = json.loads(z.read(f"2022_BCN_Final{sex}_1_ball.json"))
            boxes = {a["image_id"]: a["bbox"] for a in doc["annotations"] if a["category_id"] == 1}
            groups = defaultdict(list)
            for image in doc["images"]:
                key = (sex, int(image["file_name"][6:-4]))
                box = boxes.get(image["id"])
                if box is not None:
                    positives.add(key)
                groups[bucket(box)].append(key)
            rng = random.Random(42)
            sample = []
            for group, n in zip(("large", "small", "middle", "border", "empty"),
                                (5000, 5000, 3000, 3000, 4000)):
                sample.extend(rng.sample(groups[group], min(n, len(groups[group]))))
            selected.extend(sorted(sample))
    random.Random(42).shuffle(selected)
    train = int(.8 * len(selected))
    val = int(.1 * len(selected))
    parts = dict(train=selected[:train], val=selected[train:train+val], test=selected[train+val:])
    counts = {k: [len(v), len(positives.intersection(v))] for k, v in parts.items()}
    return {key: k for k, frames in parts.items() for key in frames}, counts


def combine(labels, folder):
    rows, models, sources = load(labels, BASE, True)
    new, extra, logs = load(labels, folder, False)
    if extra != [NAME] or [(r["match"], r["frame"]) for r in rows] != [
            (r["match"], r["frame"]) for r in new]:
        raise ValueError("Detector or target mismatch")
    seconds = 0
    conf = {}
    for sex, count in LENGTHS.items():
        doc = json.loads((folder / f"2022_BCN_Final{sex}_1-predictions.json").read_text())
        if (doc["sha256"], doc["videoFrames"], doc["conf"], doc["imgsz"]) != (CHECKPOINT, count, .25, 1280):
            raise ValueError("Unexpected checkpoint, video or inference settings")
        seconds += doc["seconds"]
        for p in doc["predictions"][NAME]:
            if not .25 <= p["confidence"] <= 1:
                raise ValueError("Invalid confidence")
            conf[sex, p["frame"]] = p["confidence"]
    split, counts = estimate_split(labels)
    if counts != {"train": [24780, 18365], "val": [3097, 2311], "test": [3098, 2299]}:
        raise ValueError("Reconstructed split sizes differ from the published ones")
    for row, more in zip(rows, new):
        key = (row["match"], row["frame"])
        row.update(more)
        row["confidence"] = conf.get(key)
        row["estimatedSplit"] = split.get(key, "unused")
        row["nearestTrainFrames"] = min(
            (abs(d) for d in range(-30, 31) if split.get((key[0], key[1]+d)) == "train"),
            default=None,
        )
    return rows, models + extra, dict(baseline=sources, padel=logs, splitSizesAndPositives=counts,
                                     msPerTarget=1000 * seconds / len(rows))


def summarize(rows, models):
    result = analyze(rows, models)
    result["fallbackAt10"] = [p for p in result["fallbackAt10"] if {p["first"], p["backup"]} == {NAME, TRACK}]
    pos = [r for r in rows if r["status"] == "positive"]
    result["positiveNearTrain"] = sum(r["nearestTrainFrames"] is not None for r in pos)
    paired = defaultdict(int)
    for r in pos:
        y = r[NAME] is not None and r[NAME] <= 10
        t = r[TRACK] is not None and r[TRACK] <= 10
        paired[("both" if t else "onlyPadel") if y else ("onlyTrackNet" if t else "neither")] += 1
    result["pairedAt10"] = dict(paired)
    return result


def compare(labels, folder):
    rows, models, report = combine(labels, folder)
    groups = {
        "all": rows,
        "estimatedTrain": [r for r in rows if r["estimatedSplit"] == "train"],
        "estimatedVal": [r for r in rows if r["estimatedSplit"] == "val"],
        "outsideTrainVal": [r for r in rows if r["estimatedSplit"] in ("unused", "test")],
    }
    for key in ("all", "outsideTrainVal"):
        sample = groups[key]
        for sex in LENGTHS:
            groups[key + sex] = [r for r in sample if r["match"] == sex]
        groups[key + "Fast"] = [r for r in sample if (r["displacementPx"] or 0) >= 20]
    report["tolerances"] = TOLERANCES
    report["groups"] = {key: summarize(group, models) for key, group in groups.items()}
    with (folder / "frames.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (folder / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    for k, g in report["groups"].items():
        print(k, g["counts"]["positive"], {m: d["hits"][1] for m, d in g["models"].items()})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    compare(args.labels, args.folder)
