"""Silent, masked end-camera observations in presentation order (PLAI 1080p).

No file duration, score, metadata, channel names or future frames are used as
features. The application may feed native frames directly to Camera.observe.
"""
from collections import deque
from math import isfinite

import cv2
import numpy as np

from benchmark.source_vision.plai_visual import hide


def planes(frame):
    if (frame.width, frame.height, frame.format.name) != (1920, 1080, 'yuv420p'):
        raise ValueError('expected a native PLAI 1080p yuv420p frame')
    out = []
    for i, p in enumerate(frame.planes):
        a = np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[:p.height, :p.width].copy()
        hide(a, 16 if i == 0 else 128)
        out.append(cv2.resize(a, (960, 540), interpolation=cv2.INTER_AREA) if i == 0 else a)
    return out


def blobs(now, old):
    """Small, bright, moving yellow-green patches. Coordinates in half resolution."""
    y, cb, cr = now
    mask = cv2.inRange(y, 105, 255)
    mask &= cv2.inRange(cb, 28, 119)
    mask &= cv2.inRange(cr, 76, 136)
    # A moving patch may be crossing a white shirt or line.
    mask &= cv2.bitwise_or(cv2.inRange(cv2.subtract(y, old[0]), 15, 255),
                           cv2.inRange(cv2.subtract(old[1], cb), 12, 255))
    regions = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    hits = []
    for region in regions:
        x, v, w, h = cv2.boundingRect(region)
        if w*h < 3 or (min(w,h)==1 and max(w,h)>4) or max(w, h) > 33 or abs(x+w/2-470) > 185+.77*(v+h):
            continue
        section = np.s_[v:v+h, x:x+w]
        light = int(y[section].max())
        blue = int(cb[section].min())
        if light >= 119 and (blue <= 112 or (blue <= 116 and light >= 145 and min(w,h) >= 2)):
            hits.append((light-2*blue, x+w*.5, v+h*.5))
    return np.asarray(sorted(hits, reverse=True)[:12], dtype=float).reshape(-1, 3)


def flight(older, prev, now, ratio, scale):
    """Three consecutive observations with compatible velocity, ending now."""
    if not len(now) or not len(prev) or not len(older):
        return np.zeros(5)
    # Reject shoes and static balls. Keep the fastest coherent candidate.
    u = now[:, None, 1:] - prev[None, :, 1:]
    v = prev[:, None, 1:] - older[None, :, 1:]
    speed = np.sqrt(np.square(u).sum(axis=2))*scale
    diff = np.square(u[:, :, None, :]-ratio*v[None, :, :, :]).sum(axis=3).min(axis=2)
    ok = (speed >= 1.65) & (speed < 55) & (diff*scale**2 < (1.48+.115*speed)**2)
    if not ok.any():
        return np.zeros(5)
    i, j = np.unravel_index(np.argmax(speed*ok), speed.shape)
    return np.array([speed[i, j], *now[i, 1:], *(u[i, j]*scale)])


class Camera:
    """A 30 Hz camera, exposing motion and the last five flight estimates at 6 Hz."""

    def __init__(self, tracker=None):
        self.tracker = tracker
        self.history = deque(maxlen=3)
        self.flights = deque(maxlen=5)
        self.previous = None
        self.count = 0
        self.chunk = 0
        self.last_t = None

    def observe(self, t, frame):
        if not isfinite(t) or t < 0 or (self.last_t is not None and t <= self.last_t):
            raise ValueError('invalid presentation clock')
        data = planes(frame)
        self.last_t = t
        if self.history and t-self.history[-1][0] > .055:
            if self.tracker is not None:
                self.tracker.reset()
            self.history.clear()
            self.flights.clear()
            self.previous = None
            self.count = 0
            self.chunk += 1
        if self.tracker is not None:
            measurements = self.tracker.push(data, self.history[0][1] if self.history else data)
            self.history.append((t, data, None))
            if measurements is not None:
                self.flights.extend(measurements)
        else:
            spots = blobs(data, self.history[0][1]) if self.history else np.empty((0,3))
            hit = np.zeros(5)
            if len(self.history) >= 2:
                a, _, older = self.history[-2]
                b, _, prev = self.history[-1]
                hit = flight(older, prev, spots, (t-b)/(b-a), 1/(30*(t-b)))
            self.history.append((t, data, spots))
            self.flights.append(hit)
        self.count += 1
        if self.count % 5:
            return None
        small = cv2.resize(data[0], (160, 90), interpolation=cv2.INTER_AREA)
        d = cv2.absdiff(small, self.previous) if self.previous is not None else np.zeros_like(small)
        self.previous = small
        if (d > 25).sum() > 2700:
            self.chunk += 1
            self.flights.clear()
            self.count = 0
            if self.tracker is not None:
                self.tracker.reset()
            self.history.clear()
            return None
        # Restrict to court, separate halves and depth bands.
        moves = []
        for top, bottom, left, right in ((0, 12, 56, 104), (12, 20, 56, 111),
                                        (20, 32, 33, 123), (32, 55, 17, 137),
                                        (55, 89, 0, 160)):
            roi = d[top:bottom, left:right]
            moves.extend([np.count_nonzero(roi > 12), np.count_nonzero(roi > 35)])
        return np.r_[t, self.chunk, moves, np.asarray(self.flights).ravel()]


def observations(video, *, neural=False):
    import av
    if neural:
        from .plai_flight import Tracker
        camera = Camera(Tracker())
    else:
        camera = Camera()
    with av.open(str(video), format='mov', options={'protocol_whitelist':'file','enable_drefs':'0'}) as f:
        stream = f.streams.video[0]
        stream.codec_context.thread_count = 2
        if not stream.base_rate or abs(float(stream.base_rate)-30) > .05:
            raise ValueError('expected a 30 Hz PLAI camera')
        for i, frame in enumerate(f.decode(stream)):
            if frame.is_corrupt or frame.pts is None:
                raise ValueError('unusable frame')
            if i == 0:
                origin = frame.time
            row = camera.observe(frame.time-origin, frame)
            if row is not None:
                yield row
