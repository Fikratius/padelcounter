"""Causal recovery of small moving highlights after a short stereo CNN lock.

Read the decoded luma, clocks and detector observations only. A predicted
coordinate is a search centre, never a measurement. No backward smoothing.
"""
import argparse
from collections import deque
import json
from pathlib import Path
import cv2
import numpy as np
from .proposals import decode


def highlight(frame, center, radius, rebound=None):
    """Measure a compact positive peak against a local surround."""
    x, y = np.rint(center).astype(int)
    pad = int(np.ceil(radius))+8
    if rebound is not None:
        pad += int(np.ceil(abs(rebound[1]-center[1])))
    if x < pad or y < pad or x+pad >= frame.shape[1] or y+pad >= frame.shape[0]:
        return
    crop = frame[y-pad:y+pad+1, x-pad:x+pad+1]
    small = cv2.GaussianBlur(crop, (3, 3), .9)
    large = cv2.GaussianBlur(crop, (15, 15), 3.)
    contrast = cv2.subtract(small, large)
    peaks = (contrast == cv2.dilate(contrast, np.ones((3, 3), np.uint8))) & (contrast >= 32) & (small >= 135)
    v, u = np.nonzero(peaks)
    if not len(u):
        return
    dist = np.hypot(u+x-pad-center[0], v+y-pad-center[1])
    if rebound is not None:
        bounce = np.hypot(u+x-pad-rebound[0], v+y-pad-rebound[1])
        dist = np.minimum(dist, bounce+1)
    score = np.where(dist <= radius, contrast[v, u].astype(float)-3*dist, -np.inf)
    best = score.argmax()
    if not np.isfinite(score[best]):
        return
    i, j = v[best], u[best]
    window = contrast[i-2:i+3, j-2:j+3].astype(float)
    m = cv2.moments(window)
    return np.array([x-pad+j-2+m['m10']/m['m00'], y-pad+i-2+m['m01']/m['m00']])


def follow(frame, history):
    if len(history)<3:
        return
    velocity = (history[-1]-history[-3])/2
    speed = np.linalg.norm(velocity)
    if not .48 <= speed <= 14:
        return
    center = history[-1]+velocity
    # A descending ball may turn up at a bounce while its horizontal
    # motion continues. Both alternatives require a new contrast peak.
    bounce = history[-1]+velocity*[.9,-.7] if velocity[1]>1. else None
    point = highlight(frame, center, min(9., 4+speed*.9), bounce)
    if point is None or np.linalg.norm(point-history[-1]) > speed+5:
        return
    return point


def moving_peak(current, past, point):
    """Reject the bright stationary service line and static highlights."""
    x, y = np.rint(point).astype(int)
    window = np.s_[y-2:y+3, x-2:x+3]
    return np.count_nonzero(cv2.subtract(current[window],past[window])>22)>=3


def reacquire(root, record):
    meta = json.loads((root/'video.json').read_text())
    clocks = json.loads((root/'clock.json').read_text())
    fps = meta['fps']
    shape = np.array([meta['width'], meta['height']])
    raw = np.array(record['frames'], dtype=float)
    if (raw.shape != (meta['count'], 4, 3) or record['fps'] != fps or
            record['id'] != root.name or record['mount'] != meta['mount']):
        raise ValueError('incompatible episode')
    result = raw.copy()
    for k in range(4):
        history = deque(maxlen=3)
        previous = deque(maxlen=4)
        age = lock = still = 0
        for i, frame in decode(root, k, meta, clocks[k]):
            if frame is None:
                history.clear()
                previous.clear()
                age = lock = still = 0
                continue
            past = previous[0] if previous else frame
            previous.append(frame)
            if raw[i,k,2] > 0:
                p = raw[i,k,:2]*shape
                if history and np.linalg.norm(history[-1]-p)>18:
                    history.clear()
                    lock = 0
                history.append(p)
                lock += int(raw[i,k^1,2]>0 and raw[i,k,2]>.5)
                age = still = 0
                continue
            age += 1
            q = follow(frame,history) if lock>=2 and age<=.72*fps else None
            if q is not None:
                still = 0 if moving_peak(frame,past,q) else still+1
            if q is None or still>=3:
                history.clear()
                lock = still = 0
                continue
            history.append(q)
            # Tag local measurements below the CNN high-confidence band.
            result[i,k] = [*(q/shape), .5]
        print('C'+str(k+1), 'local measurements', int(np.sum((raw[:,k,2]==0)&(result[:,k,2]>0))),flush=True)
    return dict(record, frames=result.round(7).tolist(), refinement='stereo-seeded-local-contrast-v1')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('episode','input','out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.input.resolve()==args.out.resolve():
        parser.error('preserve original CNN detections')
    cv2.setNumThreads(1)
    data = reacquire(args.episode, json.loads(args.input.read_text()))
    args.out.write_text(json.dumps(data,allow_nan=False)+'\n')
