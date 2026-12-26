"""Measured 2-D hypotheses only. No landmarks, scoring decisions or labels."""
import math

import numpy as np

W, H, HZ = 640, 360, 18
Y, X = np.ogrid[:H, :W]
# source_vision/plai_geometry_experimental.json expanded court search region.
COURT = (abs(X-W//2) < 120 + Y*5/9) & (Y >= 9) & (Y < H-9) & (X >= 9) & (X < W-9)
RING = np.array([(0, 5), (4, 4), (5, 0), (4, -4), (0, -5), (-4, -4), (-5, 0), (-4, 4)])


def peaks(before, frame, after):
    """Isolated bright peaks adapted from source_vision/court_video.court_frame."""
    y, u, v = frame
    delta = y.astype(np.int16) - np.maximum(before, after)
    if np.count_nonzero(delta > 24) > .12 * W * H:
        return None
    yy, xx = np.nonzero((delta >= 26) & (y >= 90) & COURT)
    cb, cr = u[yy//2, xx//2], v[yy//2, xx//2]
    yellow = (cb <= 122) & (cr >= 92) & (cr <= 145)
    white = (cb >= 111) & (cb <= 142) & (cr >= 112) & (cr <= 144) & (y[yy, xx] >= 150)
    ok = yellow | white
    if not ok.any():
        return []
    yy, xx = yy[ok], xx[ok]
    # Bright, compact centre. Reject moving shirt edges, extended lines and logos.
    ring = y[yy[:, None]+RING[:, 0], xx[:, None]+RING[:, 1]]
    compact = (y[yy, xx, None].astype(np.int16) - ring >= 22).sum(axis=1) >= 7
    yy, xx, colored = yy[compact], xx[compact], yellow[ok][compact]
    if len(xx) > 240:
        return None
    result = []
    for i in np.argsort(-delta[yy, xx]):
        row, col = int(yy[i]), int(xx[i])
        if any((col-x)**2+(row-z)**2 <= 49 for x, z, _ in result):
            continue
        region = np.s_[row-8:row+9, col-8:col+9]
        local = delta[region]
        support = int((local[5:12, 5:12] > 20).sum())
        if not 2 <= support <= 36 or np.count_nonzero(np.abs(local) > 18) > 88:
            continue
        if y[row, col] < y[row-2:row+3, col-2:col+3].max():
            continue
        result.append((col, row, bool(colored[i])))
        if len(result) > 10:  # Never select an arbitrary subset in clutter.
            return None
    return result


def flights(rows):
    """Consecutive measured seeds, no interpolation or extrapolated terminal position."""
    for start in range(len(rows)-4):
        for a in rows[start]:
            for b in rows[start+1]:
                speed = math.dist(a[:2], b[:2])
                if not 3 <= speed <= 55:
                    continue
                path = [a, b]
                for candidates in rows[start+2:]:
                    p, q = path[-2:]
                    guess = (2*q[0]-p[0], 2*q[1]-p[1])
                    choices = [c for c in candidates if math.dist(guess, c[:2]) <= 3 + .11*speed]
                    if len(choices) != 1:
                        break
                    speed = math.dist(q[:2], choices[0][:2])
                    if not 3 <= speed <= 55:
                        break
                    path.append(choices[0])
                if len(path) < 5 or (len(path) < 6 and sum(c[2] for c in path) < 2):
                    continue
                xy = np.asarray([c[:2] for c in path], dtype=float)
                if np.linalg.norm(xy[-1]-xy[0]) < max(20, 4*(len(path)-1)):
                    continue
                # A single short smooth flight must explain all observations.
                t = np.arange(len(path)) - (len(path)-1)/2
                design = np.column_stack([np.ones(len(path)), t, .5*t*t])
                fit = np.linalg.lstsq(design, xy, rcond=None)[0]
                if (np.linalg.norm(fit[2]) <= 4.5 and
                        np.linalg.norm(design @ fit - xy, axis=1).max() <= 2.5):
                    yield start, path


def evidence(rows):
    rejected = rows.count(None)
    paths = sorted(flights([r or [] for r in rows]), key=lambda item: -len(item[1]))
    result = dict(framesWithPeaks=sum(bool(r) for r in rows), clutterFrames=rejected,
                  longestRun=len(paths[0][1]) if paths else 0, terminalTrack=False,
                  sideCue=None, reason='no_recent_track')
    recent = [(i, p) for i, p in paths if len(rows)-i-len(p)+1 <= 6]
    if not recent:
        return result
    i, best = recent[0]
    # Redundant subpaths of the same flight must not count as independent evidence.
    for j, other in recent[1:]:
        shared = range(max(i, j), min(i+len(best), j+len(other)))
        if len(shared) < 3 or any(best[k-i][:2] != other[k-j][:2] for k in shared):
            return dict(result, reason='ambiguous')
    gap = len(rows)-i-len(best)+1
    # A low trajectory deep in the lower court suggests camera side only.
    # An airborne near-side ball can also appear high, so never infer far from height.
    lower = all(y >= 180 and abs(x-307) < 70+.44*y for x, y, _ in best[-3:])
    cue = 'near' if lower and gap <= 3 and not rejected else None
    return dict(result, terminalTrack=True, observedFrames=len(best), lagFrames=gap,
                displacementPx=round(math.dist(best[0][:2], best[-1][:2]), 1),
                sideCue=cue, reason=None if cue else 'side_uncertain')
