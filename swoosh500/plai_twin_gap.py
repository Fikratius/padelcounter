"""Bounded-lag 3D proposals for the 50 Hz virtual net rig. Never score events.

Coordinates in metres use the input camera basis (longitudinal x, lateral y,
height z). Run after input detections and keep as a sidecar. No predictions
are inserted into the evidence stream. The rig's upstream reconstruction is
offline even though this stage respects a bounded lag.
"""
from __future__ import annotations
import json
import numpy as np

HZ = 50
EDGE = 6             # maximum nearest stereo separation in either direction
LAG = 8              # 160 ms on top of input latency
G = np.array([0., 0., -9.81])


def read(path):
    """Keep only measured rays. Fail on nonuniform ticks or unsupported geometry."""
    rays, ready, ids = {}, [], {}
    with open(path, encoding='utf-8') as stream:
        header = json.loads(next(stream))
        if header['schema'] != 'swoosh-rays-v1' or header['fps'] != HZ:
            raise ValueError("Expected 50 Hz swoosh-rays-v1 data")
        for i, line in enumerate(stream):
            row = json.loads(line)
            if not np.isfinite(row['t']) or abs(row['t'] - (header['start'] + i/HZ)) > 0.0001:
                raise ValueError("Nonuniform timestamp")
            latency = row['readyAt']
            for ray in row['candidates']:
                if ray['provenance'] != 'input_ray':
                    continue
                side = ray['side']
                cam = int(ray['camera'].split(':')[1])
                obs = rays.setdefault((side,i), {})
                if (side not in (-1,1) or cam not in (0,1) or cam in obs
                        or ray['camera'] != f'{side}:{cam}'):
                    raise ValueError("Expected one ray per camera")
                origin, direction = np.array(ray['origin']), np.array(ray['direction'])
                if (origin.shape != (3,) or direction.shape != (3,) or
                    not np.isfinite(origin).all() or not np.isclose(np.linalg.norm(direction),1)):
                    raise ValueError("Invalid ray")
                expected = centre_of_pair(side) + np.array([0.,0.12*cam-0.06,0.])
                if not np.allclose(origin,expected,rtol=0,atol=1e-5):
                    raise ValueError("Unsupported mount geometry")
                if not np.isfinite(ray['readyAt']):
                    raise ValueError("Invalid observation latency")
                obs[cam] = (origin, direction)
                if ray.get('observationId'):
                    ids.setdefault((side,i), []).append(ray['observationId'])
                latency = max(latency, ray['readyAt'])
            if not np.isfinite(latency) or latency < row['t']-1e-6:
                raise ValueError("Invalid latency")
            ready.append(latency)
    return header, np.maximum.accumulate(ready), rays, ids


def centre_of_pair(side):
    return np.array([.045+.03*side,0,.76])


def valid(x, side):
    return (0.1 < x[0]*side < 10.4 and abs(x[1]) < 5.4 and 0.032 < x[2] < 15)


def anchors(rays):
    """Closest stereo ray approach with geometric, positive-depth and court gates."""
    out = {}
    for key, pair in rays.items():
        if len(pair) != 2:
            continue
        a, b = pair[0]
        c, d = pair[1]
        q,r = np.linalg.lstsq(np.stack((b,-d), axis=1), c-a, rcond=None)[0]
        if min(q,r) <= 0:
            continue
        u,v = a+q*b, c+r*d
        x = (u+v)*0.5
        if valid(x, key[0]) and np.linalg.norm(u-v) <= 0.005 * min(q,r):
            out[key] = x
    return out


def fit(key, pts, rays):
    """An isolated interpolation cannot become the support of the next one."""
    side,i = key
    if key in pts or (-side, i) in pts:
        return
    left = [k for k in range(-1,-LAG-1,-1) if (side, i+k) in pts][:4]
    right = [k for k in range(1,LAG+1) if (side, i+k) in pts][:4]
    pair = rays.get(key, {})
    if len(pair) > 1 or not left or -left[0] > EDGE:
        return
    if right:
        if right[0]-left[0] > EDGE+1 or len(left)+len(right) < 4:
            return
        kind = 'bridge'
    elif pair and -left[0] <= 3 and len(left) >= 4:
        kind = 'trailing_mono'
        left = [k for k in range(-1,-LAG-1,-1) if (side, i+k) in pts]
    else:
        return
    ks = left + right
    if any((-side,i+k) in pts for k in range(min(ks),max(ks)+1)):
        return
    t = np.array(ks)[:,None]/HZ
    x = np.array([pts[(side,i+k)] for k in ks])
    # The stereo baseline is short compared to the distance of the players.
    # Regularize depth by fitting observed distances as well as bearings.
    centre = centre_of_pair(side)
    n = np.linalg.norm(x - centre, axis=1)
    if min(n) < .08:
        return
    unit = (x - centre) / n[:,None]
    sig_t = 0.025 + 0.003*n
    sig_d = 0.045 + 0.008*n**2
    w = (np.eye(3)[None,:,:]/sig_t[:,None,None] +
         (1/sig_d - 1/sig_t)[:,None,None]*unit[:,:,None]*unit[:,None,:])
    a = np.concatenate([w,w*t[:,:,None]],axis=2).reshape(-1,6)
    b = np.einsum('ijk,ik->ij',w,x-0.5*t*t*G).ravel()
    # A short one-sided arc poorly determines radial speed. Dampen it.
    if kind == 'trailing_mono':
        scale = 5.
        a = np.vstack([a,np.r_[np.zeros(3),unit[0]/scale]])
        b = np.r_[b,0.]
    params = np.linalg.lstsq(a,b,rcond=None)[0]
    p,v = params[:3],params[3:]
    err = np.linalg.norm((a@params-b)[:3*len(ks)].reshape(-1,3),axis=1)
    if max(err) > 2.8 or not valid(p,side) or np.linalg.norm(v) > 45:
        return
    # Reject endpoints that would need ground contact during interpolation.
    if np.min((p+t*v+0.5*t*t*G)[:,2]) < .03:
        return
    if not pair:
        # Trust the nearest clean bearings over a long fit across a racket hit.
        lo, hi = left[0], right[0]
        first, last = pts[side,i+lo], pts[side,i+hi]
        fraction = -lo/(hi-lo)
        direct = first*(1-fraction) + last*fraction + 0.5*G*lo*hi/HZ**2
        direct -= centre
        if np.linalg.norm(direct) < 0.1:
            return
        target = direct/np.linalg.norm(direct)
        p = centre + target*((p-centre)@target)
        if not valid(p, side):
            return
    if pair:
        origin, direction = next(iter(pair.values()))
        depth = (p-origin) @ direction
        mono = origin + depth*direction
        if depth <= 0 or np.linalg.norm(mono-p) > 0.05 + .006*depth or not valid(mono,side):
            return
        p = mono
        if kind == 'bridge':
            kind = 'bridge_mono'
    return p,kind,ks


def propose(pts, rays, ready, start, ids):
    targets = {(s,i+d) for s,i in pts for d in range(1, EDGE+1) if i+d+LAG < len(ready)}
    for key in sorted(targets, key=lambda k: (k[1],k[0])):
        answer = fit(key, pts, rays)
        if answer is None:
            continue
        p, kind, ks = answer
        s, i = key
        yield dict(t=round(start+i/HZ,5), readyAt=float(ready[i+LAG]), side=s,
                   x=round(float(p[0]),4), y=round(float(p[1]),4), z=round(float(p[2]),4),
                   provenance=kind, supportOffsets=ks,
                   sourceIds=[obs for k in ks+[0] for obs in ids.get((s,i+k), ())],
                   observed=False, scoreEligible=False)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input')
    parser.add_argument('output')
    config = parser.parse_args()
    header, ready, rays, ids = read(config.input)
    pts = anchors(rays)
    with open(config.output, 'x', encoding='utf8') as dst:
        for row in propose(pts,rays,ready,header['start'],ids):
            print(json.dumps(row,allow_nan=False), file=dst)
