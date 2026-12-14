"""Paired player sampling experiment on the same decoded Panasonic frames."""
import argparse
import gzip
import json
import os
import time
from pathlib import Path

import cv2 as cv
from players import YoloPlayerProposals
from player_tracklets import PlayerTracklets


def run(a):
    if not a.weights.is_file() or a.start < 0 or a.end <= a.start:
        raise ValueError('local weights and a valid time interval required')
    if a.device == 'mps':
        os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    import torch
    torch.set_num_threads(3)
    cv.setNumThreads(2)
    calibration = Path(__file__).resolve().parents[2] / 'research/padelvic-pilot/calibration.json'
    detector = YoloPlayerProposals(json.loads(calibration.read_text())[0], a.weights, a.device, imgsz=a.imgsz)
    video = cv.VideoCapture(str(a.video))
    fps = video.get(cv.CAP_PROP_FPS)
    if not video.isOpened() or abs(fps - 50) > .001:
        raise ValueError('Panasonic 50 fps video required')
    first, stop = round(a.start * fps), round(a.end * fps)
    if not video.set(cv.CAP_PROP_POS_FRAMES, first) or round(video.get(cv.CAP_PROP_POS_FRAMES)) != first:
        raise ValueError('cannot seek to start frame')
    a.out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    raw = a.out / 'detections.jsonl'
    with raw.open('w') as stream:
        for i in range(first, stop):
            if not video.grab():
                raise ValueError(f'video ended on frame {i}')
            if (i - first) % 5:
                continue
            ok, image = video.retrieve()
            if not ok:
                raise ValueError(f'decode failed on frame {i}')
            players = detector.detect(cv.resize(image, (1500, 810)))
            print(json.dumps(dict(frame=i, t=i / fps, players=players), allow_nan=False), file=stream, flush=True)
            if (i - first) % 250 == 0:
                print('Panasonic', i / fps, 'elapsed', round(time.monotonic()-start, 2), flush=True)
    video.release()
    result = dict(start=a.start, endExclusive=a.end, detector=a.weights.name, imgsz=a.imgsz,
                  device=str(detector.model.predictor.device), fps=fps, imageScale=[1500, 810],
                  detectionSeconds=time.monotonic()-start, identityCertified=False, scoreEligible=False)
    for hz in (5, 10):
        # Retrack separately, never transfer associations from skipped frames.
        tracker = PlayerTracklets()
        samples = four = paired = matched = 0
        out = a.out / f'{hz}Hz'
        out.mkdir(exist_ok=True)
        with raw.open() as stream, gzip.open(out / 'panasonic-players.jsonl.gz', 'wt') as dest:
            for r in map(json.loads, stream):
                if (r['frame'] - first) % round(fps / hz):
                    continue
                p = tracker.step(r['t'], r['players'])
                samples += 1
                four += len(p) == 4
                paired += len(p) == 4 and sum(q['side'] == -1 for q in p) == 2
                matched += len(p) == 4 and all(q['trackletStatus'] == 'linked' for q in p)
                print(json.dumps(dict(r, players=p), allow_nan=False), file=dest)
        result[f'{hz}Hz'] = dict(samples=samples, four=four, twoEach=paired,
                                 fourLinked=matched, tracklets=tracker.report())
    (a.out / 'report.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('video', 'weights', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--start', type=float, default=136)
    parser.add_argument('--end', type=float, default=270)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--imgsz', type=int, default=640)
    run(parser.parse_args())
