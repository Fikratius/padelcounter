"""Paired offline replay of measured neural candidates, with no new inference."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from mono_stereo import assemble, stereo_hypotheses
from mono_tracks import generate
from neural_beam import filter_candidates, track
from stereo import ROOT, dump, load

CAMERAS = ("panasonic", "gopro")
MODES = {
    "original": {},
    "stationaryReserve": {"stationary_reserve": True},
    "boundedReserve": {"stationary_reserve": True, "max_delay": .16},
}


def replay(journal, mode, clocks, cal, shifts):
    report = {}
    stereo = []
    windows = {}
    for camera in CAMERAS:
        for segment in journal[camera]:
            key = segment["id"]
            group = windows.setdefault(key, {})
            if camera in group:
                raise ValueError("duplicate camera window")
            group[camera] = segment
    for key, group in windows.items():
        if set(group) != set(CAMERAS) or len({s["split"] for s in group.values()}) != 1:
            raise ValueError("unpaired camera windows")
        stats = report[key] = {"camera": {}, "stereo": []}
        paths = []
        for camera in CAMERAS:
            segment = group[camera]
            frames = segment["frames"]
            result = track(frames, **MODES[mode])
            observed = result["observed"]
            if mode == "original":
                # Refuse to compare against a silently changed baseline.
                def coords(r):
                    return [(p["frame"], p["x"], p["y"]) for p in r["observed"]]
                if coords(result) != coords(segment["result"]):
                    raise ValueError(f"baseline mismatch {camera} {key}")
            source = {f["frame"]: f for f in frames}
            if len(source) != len(frames):
                raise ValueError("duplicate source frame")
            for p in observed:
                d = source[p["frame"]]["detections"][p["index"]]
                if (p["x"], p["y"]) != (d["x"], d["y"]) or not p["observed"]:
                    raise ValueError("unmeasured sample")
            stats["camera"][camera] = dict(
                frames=len(frames), observed=len(observed),
                stationary=sum(p["persistentStationary"] for p in observed),
                maxDelayMs=round(1000*max((p["readyAt"]-p["t"] for p in observed), default=0), 2),
                over160ms=sum(p["readyAt"]-p["t"] > .16000001 for p in observed))
            paths.append(generate(filter_candidates(frames, result, "selected")))
            segment_out = [dict(frame=p["frame"], t=p["t"], x=p["x"], y=p["y"], readyAt=p["readyAt"])
                           for p in observed]
            stats["camera"][camera]["positions"] = segment_out
        prior = clocks[key]
        offsets = [prior]
        if mode == "boundedReserve" and group["panasonic"]["split"] == "unlabeled_later":
            offsets.extend(ms/1000 for ms in shifts if ms/1000 != prior)
        for offset in offsets:
            hs = stereo_hypotheses(*paths, cal, offset, 5.)
            tracks, _ = assemble(hs)
            stats["stereo"].append(dict(offsetMs=round(offset*1000, 3), prior=offset == prior,
                                        pairs=sum(len(tr["observations"]) for tr in tracks),
                                        tracks=len(tracks)))
            stereo.append(dict(id=key, variant="moderate", offset=offset, tracks=tracks,
                               split=group["panasonic"]["split"], clockCertified=False))
    return report, stereo


def grade(marks, positions):
    hits = errors = 0
    for frame, x, y in marks:
        options = positions.get(frame, [])
        if options:
            if min(math.dist((x, y), p) for p in options) <= 15:
                hits += 1
            else:
                errors += 1
    return dict(correct=hits, wrong=errors, missing=len(marks)-hits-errors)


def missing_reasons(marks, positions, observed, opposite, shift):
    """Partition misses without reusing a ray to claim an extra stereo observation."""
    causes = dict(noMono=0, noTimeMatch=0, oppositeAlreadyUsed=0, unpaired=0)
    for frame, _, _ in marks:
        if frame in positions:
            continue
        if frame not in observed:
            causes["noMono"] += 1
            continue
        target = observed[frame] + shift
        neighbors = [used for t, used in opposite if abs(t-target) <= .010]
        if not neighbors:
            causes["noTimeMatch"] += 1
        elif all(neighbors):
            causes["oppositeAlreadyUsed"] += 1
        else:
            causes["unpaired"] += 1
    return causes


def audit(results, stereo):
    refs = {group: load(ROOT/group/"anchors.json") for group in ("real13", "real15")}
    for key, stats in results.items():
        times = {c: {p["frame"]: p["t"] for p in v["positions"]}
                 for c, v in stats["camera"].items()}
        for camera in stats["camera"].values():
            camera["positions"] = {p["frame"]: [(p["x"], p["y"])] for p in camera["positions"]}
        windows = [s for s in stereo if s["id"] == key]
        for s, row in zip(windows, stats["stereo"], strict=True):
            labels = refs.get(s["split"], {}).get(str(key))
            if not labels:
                continue
            row["anchorAudit"] = {}
            row["missingReasons"] = {}
            sources = [o["source"] for tr in s["tracks"] for o in tr["observations"]]
            for i, camera in enumerate(CAMERAS):
                marks = labels[str(i+1)]
                stats["camera"][camera]["anchorAudit"] = grade(marks, stats["camera"][camera]["positions"])
                positions = {}
                for tr in s["tracks"]:
                    for obs in tr["observations"]:
                        src = obs["source"]
                        frame = src["gopro_frame" if i else "frame"]
                        positions.setdefault(frame, []).append(src["b" if i else "a"])
                row["anchorAudit"][camera] = grade(marks, positions)
                used = {src["frame" if i else "gopro_frame"] for src in sources}
                other = [(t, f in used) for f, t in times[CAMERAS[1-i]].items()]
                row["missingReasons"][camera] = missing_reasons(
                    marks, positions, times[camera], other, -s["offset"] if i else s["offset"])
        for camera in stats["camera"].values():
            del camera["positions"]


def run(folder, dest):
    dest.mkdir(parents=True, exist_ok=True)
    beam = folder/"beam-journal.json"
    journal = load(beam)
    cal = [{k: np.asarray(v) for k, v in c.items()} for c in load(ROOT/"calibration.json")]
    clocks = {s["id"]: s["offset"] for s in load(folder/"selected-stereo.json")
              if s["variant"] == "moderate"}
    out = dict(journalSha256=hashlib.sha256(beam.read_bytes()).hexdigest(), modes={},
               limitations=["Same development marks across short and long windows; not additive.",
                            "15 px per-view agreement, not 3D ground truth or verified identity.",
                            "Offline stereo, uncertified offsets, no verified contacts or score."])
    for mode in MODES:
        summary, stereo = replay(journal, mode, clocks, cal, range(-250, 251, 10))
        dump(dest/(mode+"-stereo.json"), stereo)
        dump(dest/(mode+"-mono.json"), summary)
        audit(summary, stereo)
        out["modes"][mode] = summary
        print(mode, [(k, [v["observed"] for v in q["camera"].values()], q["stereo"][0])
                     for k, q in summary.items()], flush=True)
    (dest/"audit.json").write_text(json.dumps(out, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.folder, args.dest)
