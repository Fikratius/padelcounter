"""Recover supported transverse flights and near-face deflections from masked tracks.

Offline camera reconstruction only. A change of direction is not an adjudicated
contact. The fitted paths, times and diagnostics never travel to the scorer.
"""
import numpy as np
from scipy.optimize import least_squares
from .physics import R, G
from .return_fit import _CENTER, _DRAG, _anchored, _arc, _planes, _q, _surface, project


def transverse(track):
    """Gravity provides scale for long, uninterrupted cross-court parabolas."""
    dt = track[:, 0] - track[0, 0]
    uv = track[:, 1:3]
    if (len(dt) < 15 or dt[-1] < .5 or np.max(np.diff(dt)) > .105
            or np.ptp(uv[:, 0]) < 95 or min(uv[0, 1], uv[-1, 1])-min(uv[:, 1]) < 25):
        return
    q = _q(dt)
    rays = _planes(uv)
    design = np.concatenate((rays, rays*q[:, None, None]), axis=2).reshape(-1, 6)
    rhs = np.sum(rays*(_CENTER+((dt-q)*G/_DRAG)[:, None]*[0, 0, 1])[:, None], 2)
    fit, _, rank, _ = np.linalg.lstsq(design, rhs.ravel(), rcond=None)
    if rank != 6 or not 3 < abs(fit[3]) < 20 or abs(fit[4]) > .4*abs(fit[3]):
        return
    xyz = _arc(fit[:3], fit[3:], dt)
    err = np.linalg.norm(project(xyz)-uv, axis=1)
    if (err.mean() > 1 or err.max() > 4 or np.any(xyz < [R, R, R])
            or np.any(xyz > [10-R, 20-R, 6]) or np.min(abs(xyz[:, 1]-10)) < .5):
        return
    return fit


def deflection(approach, fall):
    """Fit the turn between two observed branches, ending at a floor minimum."""
    last = fall[-1]
    floor = _surface(last[1:3], 2, R)[0]
    if not 9 < floor[1] < 10-R:
        return
    lower = last[0]-fall[0, 0]
    upper = last[0]-approach[-1, 0]
    if not .1 < lower < upper < .55 or upper-lower > .105:
        return

    def branches(params):
        age, x, z = params
        turn = np.array([x, 10-R, z])
        v, incoming = _anchored(approach[:, 1:3], approach[:, 0]-last[0]+age, turn, [0, 16, -2])
        q = _q(age)
        w = (floor-turn)/q
        w[2] += G*(age-q)/(_DRAG*q)
        return turn, v, w, incoming, _arc(turn, w, fall[:, 0]-last[0]+age)

    def residual(params):
        _, v, _, incoming, outgoing = branches(params)
        return np.r_[(project(incoming)-approach[:, 1:3]).ravel(),
                     (project(outgoing)-fall[:, 1:3]).ravel(), (v[1]-16)/6]

    x = _surface(fall[0, 1:3], 1, 10-R)[0, 0]
    if not R < x < 10-R:
        return
    solved = least_squares(residual, [(lower+upper)/2, x, .75],
                           bounds=([lower, R, .2], [upper, 10-R, .95]), max_nfev=32)
    turn, v, w, _, _ = branches(solved.x)
    err = np.linalg.norm(solved.fun[:-1].reshape(-1, 2), axis=1)
    if (not solved.success or err.max() > 2.5 or err.mean() > 1
            or not 6 < v[1] < 36 or not -6 < w[1] < 0 or w[2] > 0
            or np.linalg.norm(w) >= .8*np.linalg.norm(v) or np.linalg.norm(v) > 40):
        return
    return last[0]-solved.x[0], turn, v, w


def recover_arcs(ts, tracks):
    for track in tracks:
        tr = np.asarray(track, float)
        if len(tr) < 12:
            continue
        fit = transverse(tr)
        if fit is not None:
            i, j = np.searchsorted(ts, tr[[0, -1], 0])
            yield i, j+1, _arc(fit[:3], fit[3:], ts[i:j+1]-ts[i]), 'transverse_flight'
            continue
        # A visible floor turn and a preceding local minimum in image y.
        # Test different split points when the tape hides the deflection.
        for b in range(9, len(tr)-2):
            if (not 143 <= tr[b, 2] <= 161 or tr[b+2, 2] > tr[b, 2]-3
                    or tr[b+1, 2] >= tr[b, 2] or tr[b-1, 2] >= tr[b, 2]):
                continue
            for k in range(max(5, b-13), b-3):
                left, right = tr[k-5:k], tr[k:b+1]
                if (left[0, 2]-left[-1, 2] < 12 or right[-1, 2]-right[0, 2] < 15
                        or np.any(np.diff(left[:, 2]) >= 0) or np.any(np.diff(right[:, 2]) <= 0)
                        or np.max(np.diff(tr[k-5:b+3, 0])) > .105
                        or np.max(abs(np.diff(tr[k-5:b+1, 1]))) > 40):
                    continue
                fit = deflection(left, right)
                if fit is None:
                    continue
                hit, turn, v, w = fit
                i, j = np.searchsorted(ts, [left[0, 0], right[-1, 0]])
                m = np.searchsorted(ts, hit)
                xyz = np.vstack([_arc(turn, v, ts[i:m]-hit), _arc(turn, w, ts[m:j+1]-hit)])
                if np.all(xyz >= [R-.001, R, R-.001]) and np.all(xyz <= [10-R, 10-R+.001, 6]):
                    yield i, j+1, xyz, 'near_net_deflection'
                    break
