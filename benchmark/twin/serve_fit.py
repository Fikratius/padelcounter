"""Estimate a service flight from either end of the PARI court.

The estimated floor contact is conditional on free flight. Neither it nor a
net crossing is a detected event. No strike, return or terminal tail is
synthesised outside the interval supported by image observations.
"""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import numpy as np
from .physics import G, R, _advance, _floor_time, _to_plane

_CAL = json.loads((Path(__file__).resolve().parents[1] /
                   'source_vision/rig_pari_calibration.json').read_text())
_override = os.environ.get('SWOOSH_EXPERIMENTAL_CAMERA')
if _override:
    _CAL = json.loads(Path(_override).read_text())
    _CAL['C'] = [10-_CAL['C'][0],20-_CAL['C'][1],_CAL['C'][2]]
    _CAL['R'] = [[-x,-y,z] for x,y,z in _CAL['R']]
    _CAL['f'] *= .5
    _CAL['c'] = [x*.5 for x in _CAL['c']]
    _CAL.setdefault('k1',0.)
    _CAL.setdefault('k2',0.)
_ROT = np.array(_CAL['R']) * [1., -1., 1.]
_CENTER = np.array(_CAL['C'])
_CENTER[1] = 20. - _CENTER[1]
_F = _CAL['f']
_C = np.array(_CAL['c'])
_DRAG = .225  # middle of the twin's simulated range, not measured
_MAX_GAP = .105  # two missed frames at 30 Hz


def project(xyz):
    """Project world XYZ to the 960 x 540 PARI source, including distortion."""
    cam = (np.asarray(xyz) - _CENTER) @ _ROT.T
    uv = cam[..., :2] / cam[..., 2:]
    r2 = np.sum(uv**2, axis=-1, keepdims=True)
    return _C + _F * uv * (1 + r2 * (_CAL['k1'] + r2 * _CAL['k2']))


def _planes(pixels):
    # Each measured ray constrains the 3D location by two linear equations.
    uv = (pixels - _C) / _F
    norm = np.sum(uv**2, axis=1, keepdims=True)
    scale = 1.
    for _ in range(12):
        r2 = norm * scale**2
        scale = 1 / (1 + r2 * (_CAL['k1'] + r2 * _CAL['k2']))
    return _ROT[:2] - (uv * scale)[:, :, None] * _ROT[2]


@dataclass(frozen=True)
class ServeFit:
    start: float
    end: float
    crossing_t: float | None
    bounce_t: float | None
    confidence: float
    rmse: float
    inliers: int
    position: tuple
    velocity: tuple

    def sample(self, times):
        """Return world XYZ only between first and last supported detections."""
        return [list(_advance(self.position, self.velocity, float(t)-self.start, _DRAG)[0])
                if self.start <= t <= self.end else None for t in times]

    def as_dict(self):
        return dict(start=self.start, end=self.end, crossing_t=self.crossing_t,
                    bounce_t=self.bounce_t, confidence=self.confidence, rmse=self.rmse,
                    inliers=self.inliers, position=self.position, velocity=self.velocity,
                    drag=_DRAG, bounce_is_prediction=True)


def fit_serve(points, foot):
    """Fit (timestamp, u, v) rows in seconds, given server's world XY.

    A weak initial position prior anchors monocular scale. Sweep short strike
    delays to allow for an occluded racket. Reweight residuals by estimated
    depth and image error. Reject unsupported tracks instead of connecting
    separated detections across a lost ball. Confidence is a heuristic quality
    indicator, not a calibrated probability or a judgement of serve legality.
    """
    obs = np.asarray(points, dtype=float)
    foot = np.asarray(foot, dtype=float)
    if (obs.ndim != 2 or obs.shape[1] != 3 or len(obs) < 6 or
            foot.shape != (2,) or not np.isfinite(obs).all() or
            not (0 <= foot[0] <= 10 and 0 <= foot[1] <= 20 and abs(foot[1]-10) >= 6.5)):
        return None
    toward = 1 if foot[1] < 10 else -1
    ts, pix = obs[:, 0], obs[:, 1:]
    dt = np.diff(ts)
    if (np.any(dt <= 0) or not .17 <= ts[-1]-ts[0] <= 1.65 or
            toward*(pix[0, 1]-pix[-1, 1]) < 35 or np.any(dt > _MAX_GAP) or
            np.any(pix < 0) or np.any(pix >= [960, 540])):
        return None
    planes = _planes(pix)
    t = ts - ts[0]
    q = -np.expm1(-_DRAG*t)/_DRAG
    gravity = np.zeros((len(t), 3))
    gravity[:, 2] = G*(t-q)/_DRAG
    design = np.concatenate((planes, planes*q[:, None, None]), axis=2)
    target = np.sum(planes*(_CENTER+gravity)[:, None, :], axis=2)
    # First observation can be after racket contact. Propagate backwards
    # only for the prior. This unobserved portion is never rendered.
    lags = np.arange(0., .181, .03)
    back = -np.expm1(_DRAG*lags)/_DRAG
    prior = np.broadcast_to(np.eye(6), (len(lags), 6, 6)).copy()
    prior[:, :3, 3:] = back[:, None, None]*np.eye(3)
    goal = np.tile([foot[0], foot[1]+toward*.25, .79, 0., toward*18., 2.], (len(lags), 1))
    goal[:, 2] += G*(-lags-back)/_DRAG
    sigma = np.array([.92, .53, .21, 8., 7., 2.2])
    prior /= sigma[:, None]
    goal /= sigma
    # Keep the actual camera and its distortion. Only the launch prior
    # and initial estimate of optical depth change with the serving end.
    initial_depth = 5+14*t if toward>0 else np.maximum(3., 17-14*t)
    weights = np.broadcast_to(_F/(2.5*initial_depth), (len(lags), len(t)))
    for _ in range(5):
        a = (weights[:, :, None, None]*design).reshape(len(lags), -1, 6)
        b = (weights[:, :, None]*target).reshape(len(lags), -1)
        a = np.concatenate((a, prior), axis=1)
        b = np.concatenate((b, goal), axis=1)
        at = a.transpose(0, 2, 1)
        state = np.linalg.solve(at @ a, at @ b[..., None])[..., 0]
        xyz = state[:, None, :3] + q[:, None]*state[:, None, 3:] - gravity
        depth = (xyz-_CENTER) @ _ROT[2]
        errors = np.linalg.norm(project(xyz)-pix, axis=2)
        weights = _F/(2.5*depth.clip(min=1)) / np.sqrt(1+(errors/5)**2)
    penalty = np.sum(((prior @ state[..., None])[..., 0]-goal)**2, axis=1)
    loss = np.sum(np.log1p((errors/5)**2), axis=1) + penalty/4 + (lags/.16)**2
    i = int(loss.argmin())
    p = tuple(map(float, state[i, :3]))
    v = tuple(map(float, state[i, 3:]))
    origin = _advance(p, v, -lags[i], _DRAG)[0]
    if (np.linalg.norm(foot-origin[:2]) > 1.85 or not .25 <= origin[2] <= 1.3 or
            not 7 <= toward*v[1] <= 37 or abs(v[0]) > 16 or abs(v[2]) > 7):
        return None
    floor = _floor_time(p, v, _DRAG)
    cross = _to_plane(p[1], v[1], 10., _DRAG)
    support = (errors[i] <= 7.) & (t <= floor+.001)
    n = int(support.sum())
    if n < max(6, .7*len(ts)) or not support[0]:
        return None
    valid = t[support]
    if valid[-1] < .17 or np.diff(valid).max() > _MAX_GAP:
        return None
    path = xyz[i, support]
    if (np.any(path < [R, R, R-.01]) or np.any(path > [10-R, 20-R, 5]) or
            toward*(p[1]-10) >= 0 or toward*(path[-1, 1]-p[1]) < 2.):
        return None
    last = min(float(valid[-1]), floor)
    if cross <= last:
        x, _, z = _advance(p, v, cross, _DRAG)[0]
        if z < .88 + .04*((x-5)/5)**2 + R:
            return None  # free flight cannot continue through the net
    start = float(ts[0])
    rmse = float(np.sqrt(np.mean(errors[i, support]**2)))
    quality = n/len(ts) * min(1., last/.5) / (1+(rmse/4)**2 + penalty[i]/20)
    # Predict a floor time only for a short remaining flight after a
    # supported crossing. Do not extrapolate through glass or a terminal gap.
    landing = _advance(p, v, floor, _DRAG)[0]
    bounce = (cross <= last and floor-last <= _MAX_GAP and
              R <= landing[0] <= 10-R and R <= landing[1] <= 20-R)
    return ServeFit(start, start+last, start+cross if cross <= last else None,
                    start+floor if bounce else None, float(quality), rmse, n, p, v)
