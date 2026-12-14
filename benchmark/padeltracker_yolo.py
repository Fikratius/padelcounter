"""Run the pinned padel-specific YOLO on the same targets as the four-method probe."""
import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CHECKPOINT = "daf1e042edb1a7dcfec797ace3a05210f27132e8d678cf9a869b56fb360e295c"
NAME = "yolov8n_padel"
BASE = Path(__file__).parent / "padeltracker100-results"


def read_target(cap, k):
    import cv2 as cv
    if not cap.set(cv.CAP_PROP_POS_FRAMES, k):
        raise ValueError(f"Cannot seek to frame {k}")
    ok, image = cap.read()
    if not ok or image.shape != (1080, 1920, 3) or int(cap.get(cv.CAP_PROP_POS_FRAMES)) != k + 1:
        raise ValueError(f"Wrong frame at {k}")
    return image


def infer(videos, weights, output):
    import cv2 as cv
    import torch
    import ultralytics
    if hashlib.sha256(weights.read_bytes()).hexdigest() != CHECKPOINT:
        raise ValueError("Unexpected checkpoint")
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    model = ultralytics.YOLO(str(weights))
    if model.names != {0: "ball"}:
        raise ValueError(model.names)
    # Ultralytics changes CPU thread count during predictor setup.
    import numpy as np
    model.predict(np.zeros((1080, 1920, 3), dtype=np.uint8), imgsz=1280, conf=0.25,
                  classes=[0], device="cpu", verbose=False)
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=True)
    for sex in "MF":
        stem = f"2022_BCN_Final{sex}_1"
        filename = stem + "-predictions.json"
        base = json.loads((BASE / filename).read_text())
        targets = base["sampled"]
        cap = cv.VideoCapture(str(videos / (stem + ".mp4")), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 1])
        if not cap.isOpened() or int(cap.get(cv.CAP_PROP_FRAME_COUNT)) != base["videoFrames"]:
            raise ValueError(stem)
        partial = output / (filename + ".partial")
        records, elapsed, offset, previous_wall = [], 0.0, 0, 0.0
        if partial.exists():
            state = json.loads(partial.read_text())
            offset = len(state["sampled"])
            if state["sampled"] != targets[:offset] or state["sha256"] != CHECKPOINT:
                raise ValueError("Incompatible partial results")
            records, elapsed, previous_wall = state["records"], state["seconds"], state["wall"]
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=1) as decoder:
            frame = decoder.submit(read_target, cap, targets[offset])
            for i, k in enumerate(targets[offset:], offset):
                img = frame.result()
                if i + 1 < len(targets):
                    frame = decoder.submit(read_target, cap, targets[i+1])
                t = time.perf_counter()
                boxes = model.predict(img, imgsz=1280, conf=0.25, classes=[0],
                                      device="cpu", verbose=False)[0].boxes
                if len(boxes):
                    j = int(boxes.conf.argmax())
                    x, y = boxes.xywh[j, :2].tolist()
                    records.append(dict(frame=k, x=x, y=y, confidence=float(boxes.conf[j])))
                elapsed += time.perf_counter() - t
                if (i+1) % 25 == 0:
                    if i + 1 < len(targets):
                        tmp = partial.with_suffix(".tmp")
                        tmp.write_text(json.dumps(dict(sampled=targets[:i+1], sha256=CHECKPOINT,
                            records=records, seconds=elapsed, wall=previous_wall + time.perf_counter()-start)))
                        tmp.replace(partial)
                    print(sex, i+1, len(records), round(time.perf_counter()-start, 1), flush=True)
        cap.release()
        result = dict(sampled=targets, videoFrames=base["videoFrames"], predictions={NAME: records},
                      sha256=CHECKPOINT, seconds=elapsed, wallSeconds=previous_wall + time.perf_counter()-start,
                      ultralytics=ultralytics.__version__, torch=torch.__version__, cv=cv.__version__,
                      device="cpu", threads=torch.get_num_threads(), imgsz=1280, conf=0.25)
        (output / filename).write_text(json.dumps(result) + "\n")
        partial.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("videos", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    infer(args.videos, args.weights, args.output)
