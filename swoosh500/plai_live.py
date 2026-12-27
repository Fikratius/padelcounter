"""Experimental, causal PLAI scoring. No reference access and no EOF decisions.

The online paths are Camera.observe -> Scorer.step -> Display.snapshot.
Training consumes private, manually reviewed clips separately. No player
names, absolute video positions or expected match length enter the models.
"""
import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np

from .plai_display import Display

HZ = 6
HISTORY = 36
LAG = 10 / HZ
GAP = 8.0
VERSION = 'plai-causal-1'
MODEL = Path(__file__).with_name('plai_live_weights.json')


def features(window):
    """Summaries fixed relative to a candidate end, using only the observed prefix."""
    x = np.asarray(window)
    if x.shape != (HISTORY, 37):
        raise ValueError('invalid observation window')
    activity = x[:, 2:12].reshape(HISTORY, 5, 2)
    # Perspective compensation. The rear pair occupies far fewer pixels.
    energy = activity[:, :, 0] + activity[:, :, 1]
    far = energy[:, :2].sum(axis=1)/38
    near = (energy[:, 2:] @ [1., .68, .42])/75
    deep = energy[:, 4]/130
    both = np.sqrt(near*far)
    hits = x[:, 12:].reshape(HISTORY, 5, 5)
    speed, px, py, vx, vy = hits.transpose(2, 0, 1)
    fast = speed >= 5
    # Limit spurious traces from shoes, court lines and static wall graphics.
    close = (py >= 154) & fast
    away = (py < 107) & fast
    trace = np.stack([fast.sum(1), close.sum(1), away.sum(1), (fast & (vy>3)).sum(1),
                      (fast & (vy<-3)).sum(1), (fast & (np.abs(px-470)>140)).sum(1),
                      (fast & (py>=107) & (py<154)).sum(1), speed.max(1)/10], axis=1)
    court = np.column_stack([near, far, both, deep, trace])
    # Use a fixed transform and no whole-match normalization.
    court = np.log1p(court)
    before, contact, after, late = [part.mean(axis=0) for part in
                                    (court[:18], court[18:26], court[26:31], court[31:])]
    change = (before+contact-after-late)/2
    # Drop the redundant count of close flights from the timing features.
    timing = np.delete(np.stack([before, contact, after, late, contact-late]),
                       5, axis=1).ravel()
    # Relative location and direction around the end, plus near/far response.
    side = []
    for part in (before, contact, after, late, change):
        side.extend([part[0]-part[1], part[3], part[5]-part[6], part[7]-part[8],
                     part[5], part[6], part[9], part[10]])
    return timing, np.asarray(side)


class Windows:
    def __init__(self):
        self.rows = deque(maxlen=HISTORY)
        self.last = self.chunk = None

    def push(self, row):
        row = np.asarray(row, float)
        if row.shape != (37,) or not np.isfinite(row).all() or row[0] < 0 or (row[2:12] < 0).any():
            raise ValueError('invalid observation')
        t, chunk = map(float, row[:2])
        if self.last is not None and t <= self.last:
            raise ValueError('observations out of order')
        if chunk != self.chunk or abs(t-self.last-1/HZ) > .055:
            self.rows.clear()
        self.last, self.chunk = t, chunk
        self.rows.append(row.copy())
        return features(self.rows) if len(self.rows) == HISTORY else None


class Calibration:
    """Normalize timing channels against at most the last 90 s on this court."""
    def __init__(self):
        self.recent = deque()
        self.total = np.zeros(55)
        self.square = np.zeros(55)

    def step(self, x):
        if len(self.recent) == 90*HZ:
            old = self.recent.popleft()
            self.total -= old
            self.square -= old*old
        self.recent.append(x.copy())
        self.total += x
        self.square += x*x
        mean = self.total/len(self.recent)
        scale = np.sqrt(np.maximum(.025, self.square/len(self.recent)-mean*mean))
        return (x-mean)/scale


def probability(weights, vector):
    margin = weights[0] + vector @ weights[1:]
    return 1 / (1 + np.exp(-np.clip(margin, -35, 35)))


def moving(timing):
    return timing[0]+timing[1] > .55 and timing[0] > .25 and timing[1] > .05


class Peaks:
    """Confirm local maxima with two more ticks. Never backdate the display clock."""

    def __init__(self, threshold):
        self.threshold = threshold
        self.samples = deque(maxlen=5)
        self.recent = deque(maxlen=3)
        self.last = -1e10

    def reset(self):
        self.samples.clear()
        self.recent.clear()

    def push(self, time, p, side, active=True):
        self.recent.append((time, p, side))
        if len(self.recent) < 3:
            return None
        t, _, value = self.recent[1]
        avg = sum(a[1] for a in self.recent) / 3
        self.samples.append((t, avg if active else 0., value))
        if len(self.samples) < 5 or time-self.last < GAP:
            return None
        candidate = self.samples[2]
        if candidate[1] < self.threshold or max(self.samples, key=lambda s: s[1]) is not candidate:
            return None
        self.last = time
        return candidate


class Scorer:
    """Provisional score, including explicit contradictions after a predicted finish."""

    def __init__(self, model, **options):
        if model['version'] != VERSION:
            raise ValueError('unknown model version')
        if model.get('optics', 'colour') not in ('colour', 'wpt'):
            raise ValueError('unknown optics')
        self.timing = np.asarray(model['timing'], float)
        self.winner = np.asarray(model['winner'], float)
        if (self.timing.shape != (56,) or self.winner.shape != (41,)
                or not np.isfinite(self.timing).all() or not np.isfinite(self.winner).all()
                or not 0 < model['threshold'] < 1):
            raise ValueError('invalid model')
        self.windows = Windows()
        self.adjust = model.get('timingCalibration') == 'past-90s'
        self.calibration = Calibration()
        self.peaks = Peaks(model['threshold'])
        self.display = Display(**options)

    def step(self, row):
        pair = self.windows.push(row)
        if pair is None:
            self.peaks.reset()
            if self.calibration.recent:
                self.calibration = Calibration()
            return None
        timing, winner = pair
        now = self.windows.last
        adjusted = self.calibration.step(timing) if self.adjust else timing
        decision = self.peaks.push(now, probability(self.timing, adjusted),
                                   probability(self.winner, winner), moving(timing))
        if decision is None:
            return None
        t, score, near = decision
        side = 'near' if near >= .5 else 'far'
        # This first model cannot yet classify lets or second attempts.
        # Treat every proposal as a point in shadow mode only.
        snapshot = self.display.push(now, side)
        return dict(endEstimate=round(t-LAG, 4), published=round(now, 4),
                    stopScore=round(float(score), 6), nearScore=round(float(near), 6),
                    side=side, score=snapshot)


def replay(rows, model, **options):
    scorer = Scorer(model, **options)
    for row in rows:
        event = scorer.step(row)
        if event is not None:
            yield event


def main():
    from .plai_optics import observations
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--change-ends', action='store_true')
    parser.add_argument('--advantage', action='store_true')
    args = parser.parse_args()
    model = json.loads(args.model.read_text())
    rows = observations(args.video, neural=model.get('optics') == 'wpt')
    for event in replay(rows, model, change_ends=args.change_ends,
                        golden=not args.advantage):
        print(json.dumps(event, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
