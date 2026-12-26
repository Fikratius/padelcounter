"""Offline two-state segmentation from spatial activity, without score or audio."""
import json
from pathlib import Path

import numpy as np

HZ, H, W = 6, 180, 320
BINS = 3  # frames per half-second
ROWS, COLS = 4, 12
CELLS = ROWS * COLS


def grid():
    """12 lanes x 4 depth bands per half on the provisional PLAI end camera."""
    path = Path(__file__).resolve().parents[1]/'source_vision/plai_geometry_experimental.json'
    geometry = json.loads(path.read_bytes())
    net, base, mid = (geometry[k]/3 for k in ('netY', 'baselineY', 'midX'))
    if not (25 <= net <= 65 and net+40 <= base < H-10 and abs(mid-W/2) < 25):
        raise ValueError('unexpected fixed-end geometry')
    y, x = np.indices((H, W))
    bottom = min(H-4, int(base + .38*(base-net)))
    lateral = (x-mid)/(60+.55*y)
    visible = ((x > .35*W+1) | (y > .28*H+1)) & (abs(lateral)<.95) & (y>=3) & (y<bottom)
    idx = np.flatnonzero(visible)
    depth = np.interp(y.ravel()[idx], [3,net,bottom], [0, ROWS, 2*ROWS]).astype(int)
    lane = ((lateral.ravel()[idx]+1)*COLS/2).astype(int)
    groups = depth*COLS + lane
    areas = np.bincount(groups, minlength=2*CELLS).reshape(2, CELLS)
    if (areas>12).sum(axis=1).min() < CELLS//2:
        raise ValueError('insufficient visible court')
    return idx, groups, areas


def movement(delta, groups, areas):
    energy = np.clip(delta-10, 0, 55)
    cells = np.bincount(groups, weights=energy, minlength=2*CELLS).reshape(2, CELLS)
    # Cap the influence of the very small cells at the occluded boundary.
    return cells / np.maximum(areas, 45)


def activity(data):
    """Estimate a bilateral burst score for each half second, separately per scene."""
    n = len(data)//BINS
    cells = data[:n*BINS].reshape(n, BINS, 2, 2, CELLS).mean(axis=1)
    short, long = cells[:, 0], cells[:, 1]
    power = short.mean(axis=2)
    floor, high = np.percentile(power, [10, 92], axis=0)
    normalized = np.clip((power-.75*floor)/np.maximum(high-.75*floor, .085), 0, 1.25)
    # Fast motion covers much of its own silhouette in a single frame.
    # Steady walking usually moves little compared with a 4-frame displacement.
    pace = np.clip((power/(long.mean(axis=2)+.045)-.23)/.62, 0, 1)
    # Short net distance despite substantial path length indicates reversal or
    # redistribution of action between players. These are not individual tracks.
    layout = np.indices((ROWS,COLS)).reshape(2,CELLS).T
    centre = short @ layout / np.maximum(short.sum(axis=2, keepdims=True), .001)
    turn = np.zeros_like(power)
    step = np.linalg.norm(np.diff(centre, axis=0), axis=2)
    path = step[:-2] + step[1:-1] + step[2:]
    direct = np.linalg.norm(centre[3:]-centre[:-3], axis=2)
    valid = np.minimum.reduce([normalized[i:i+n-3] for i in range(4)]) > .12
    turn[3:] = np.clip((path-direct)/np.maximum(path, 1), 0, 1)*valid
    # Permit one half-second between an action and the opponent's reaction.
    impulse = normalized * (.20 + .58*pace + .22*turn)
    paired = np.maximum(impulse, np.vstack([np.zeros(2), impulse[:-1]])*.8)
    return np.sqrt(paired.prod(axis=1)) * np.minimum(1, normalized.max(axis=1)*4)


def states(signal):
    """Two robust per-scene levels and dynamic programming with a switch penalty."""
    low, high = np.percentile(signal, [15, 90])
    for _ in range(8):
        left = signal <= (low+high)/2
        if left.all() or not left.any():
            break
        low, high = signal[left].mean(), signal[~left].mean()
    threshold = max(.21, low+.43*(high-low))
    margin = np.clip((signal-threshold)/max(high-low, .22), -.8, 1)
    # Staying in one state costs nothing. Switching costs one short impulse.
    previous = np.zeros((len(signal),2), dtype=np.int8)
    rest, play = 0., -.85
    for i, value in enumerate(margin):
        previous[i] = (play-.85>rest, play>=rest-.85)
        rest, play = max(rest,play-.85), max(play,rest-.85)+value
    active = np.empty(len(signal), dtype=bool)
    state = int(play>rest)
    for i in reversed(range(len(signal))):
        active[i] = state
        state = int(previous[i,state])
    return active, threshold


def segment(data, cuts):
    """Do not bridge scene changes or close an ongoing rally at EOF."""
    windows = []
    open_tail = False
    for lo, hi in zip([0,*cuts], [*cuts,len(data)]):
        if hi-lo < HZ*4:
            continue
        signal = activity(data[lo:hi])
        active, threshold = states(signal)
        boundaries = np.flatnonzero(np.diff(np.r_[False,active,False]))
        for begin, end in boundaries.reshape(-1,2):
            if lo and begin < 2:  # never split an action in progress at a camera cut
                continue
            if end-begin < 4 or (signal[begin:end]>=threshold).sum()<3:
                continue
            # A second of rest must be observable before closing a candidate.
            if end+2 > len(active):
                open_tail |= hi == len(data)
                continue
            windows.append((int(lo+begin*BINS), int(lo+end*BINS-1), lo))
    return windows, open_tail
