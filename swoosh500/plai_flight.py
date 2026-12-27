"""Streaming WPT patch classification at the PLAI camera tick.

Only five frames ending at the current display tick are batched. All earlier
patches, including the motion reference, are in the past.
"""
from collections import deque

import numpy as np

from benchmark.plai_ball.pixels import DETECTOR, DETECTOR_SHA, sha
from benchmark.wpt_rallies import detector, extract


class Patches:
    def __init__(self):
        if sha(DETECTOR) != DETECTOR_SHA:
            raise ValueError('invalid WPT weights')
        detector.torch.set_num_threads(1)
        self.net = detector.restore(DETECTOR)
        self.delta = np.arange(-extract.R, extract.R)
        self.reset()

    def reset(self):
        self.patches = []
        self.positions = []

    def push(self, now, older):
        xs, ys = extract.candidates(now, older)
        self.positions.append(np.column_stack([xs*2+1, ys*2+1]))
        yy = ys[:, None, None]+self.delta[None, :, None]
        xx = xs[:, None, None]+self.delta[None, None, :]
        self.patches.append(np.stack([a[yy,xx] for a in (*now,*older[:2])],axis=-1))
        if len(self.patches) == 5:
            scores = detector.detect(self.net, np.stack(self.patches), np.stack(self.positions))
            self.reset()
            return scores


class Fly:
    """Velocity agreement of three observed spots. Reject repeatedly occupied cells."""
    def __init__(self):
        from collections import Counter
        self.visits = Counter()
        self.frames = deque()
        self.history = deque(maxlen=4)

    def step(self, frame):
        spots, cells = [], set()
        for confidence, x, y in frame.tolist():
            if (confidence < -1.7 or abs(x-920) >= 370+.56*y or y<=5 or y>=1060
                    or x<=6 or x>=1914 or (x<=675 and y<=306)):
                continue
            key = (int(x//12), int(y//12))
            cells.add(key)
            if self.visits[key] < 13:
                spots.append((confidence, x, y))
        if len(self.frames) == 30:
            for cell in self.frames.popleft():
                self.visits[cell] -= 1
                if not self.visits[cell]:
                    del self.visits[cell]
        self.frames.append(cells)
        self.visits.update(cells)
        # The latest observation must belong to a smooth three-spot track.
        current = sorted(spots,reverse=True)[:5]
        best = (0., 0., 0., 0., 0.)
        for _, x, y in current:
            for b in (1, 2):
                if b >= len(self.history):
                    continue
                for _, px, py in self.history[-b]:
                    dx, dy = (x-px)/b, (y-py)/b
                    speed = (dx*dx+dy*dy)**.5
                    if speed <= max(2.5, best[0]) or speed > 90:
                        continue
                    for a in (1, 2):
                        if a+b > len(self.history):
                            continue
                        for _, qx, qy in self.history[-a-b]:
                            ux, uy = (px-qx)/a, (py-qy)/a
                            if (6.25 <= ux*ux+uy*uy <= 8100 and dx*ux+dy*uy>0 and
                                    (dx-ux)**2+(dy-uy)**2 <= (3.5+.14*speed)**2):
                                best = (speed, x, y, dx, dy)
        self.history.append(current)
        return np.asarray(best)/2


class Tracker:
    def __init__(self):
        self.model = Patches()
        self.reset()

    def reset(self):
        self.model.reset()
        self.fly = Fly()

    def push(self, now, older):
        batch = self.model.push(now, older)
        if batch is not None:
            return np.asarray([self.fly.step(one) for one in batch])
