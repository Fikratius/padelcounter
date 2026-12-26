"""Adaptive movement gates from masked pixels. No timing or outcome labels."""
from collections import deque

import numpy as np


class CourtActivity:
    """Use the visible portion of each half and a separate recent contrast scale."""
    def __init__(self, near, far, sy, sx):
        # Reject every resampled cell touching the erased portion of the source.
        # Never unmask a pixel to compensate for a partially occluded court.
        visible = (sy > 26) | (sx > 56)
        self.regions = [np.flatnonzero(side & visible) for side in (near, far)]
        if any(len(r) < 50 for r in self.regions):
            raise ValueError('insufficient visible court')
        self.reset()

    def reset(self):
        self.history = deque(maxlen=720)
        self.recent = deque(maxlen=4)
        self.threshold = None
        self.index = 0

    def update(self, diff):
        # Clip bright patches, discard the first 8 luma levels (codec and sensor noise).
        # Mean energy, unlike a pixel count, is divided by the visible area.
        energy = np.clip(diff.ravel()-8, 0, 52)
        power = np.array([energy[r].mean() for r in self.regions])
        if self.index % 30 == 0 and len(self.history) >= 90:
            low, high = np.percentile(self.history, [30,90],axis=0)
            self.threshold = np.maximum(.035, low+.45*(high-low))
        threshold = self.threshold if self.threshold is not None else np.array([.16,.10])
        active = power >= threshold
        self.history.append(power)
        self.index += 1
        self.recent.append(active)
        return bool(active.any() and np.any(self.recent,axis=0).all())
