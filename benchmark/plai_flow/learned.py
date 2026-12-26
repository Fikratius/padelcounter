"""Unsupervised rest/play state model fitted exclusively on other recordings."""
import hashlib
import json

import numpy as np

STEP = 3  # half-second bins at 6 Hz


def scenes(motion, cuts=()):
    a = np.asarray(motion, dtype=float)
    if (a.ndim != 2 or a.shape[1]!=2 or np.isinf(a).any() or (a<0).any()
            or np.any(np.isnan(a[:,0]) != np.isnan(a[:,1]))):
        raise ValueError('invalid motion counts')
    # A row at index i describes the difference from video frame i to i+1.
    breaks = sorted(set(cuts) | set((np.flatnonzero(np.isnan(a[:,0]))+1).tolist()))
    for lo, hi in zip([0,*breaks], [*breaks,len(a)+1]):
        n = (hi-lo-1)//STEP
        if n<5:
            continue
        power = a[lo:lo+n*STEP].reshape(n,STEP,2).mean(axis=1)
        # Both halves should respond. Log compress large motions near the camera.
        x = np.log1p(np.minimum(power[:,0]/18, power[:,1]/9))
        yield lo, x


def decode(x, model):
    mean, var, transition, prior = model
    emission = -.5*(x[:,None]-np.array(mean))**2/var
    penalty = np.log(transition)
    score = np.log(prior)
    back = np.zeros((len(x),2),int)
    for i, row in enumerate(emission):
        options = score[:,None]+penalty
        back[i] = options.argmax(axis=0)
        score = row+options.max(axis=0)
    state = score.argmax()
    out = np.empty(len(x),int)
    for i in reversed(range(len(x))):
        out[i] = state
        state = back[i,state]
    return out


def fit(parts):
    if not parts or any(str(key).endswith('456242219') or str(key)=='219' for key in parts):
        raise ValueError('219 must stay out of training')
    series = [x for key in sorted(parts,key=str) for _,x in scenes(parts[key])]
    if not series:
        raise ValueError('no training motion')
    all_x = np.concatenate(series)
    if np.ptp(all_x)<.05:
        raise ValueError('no distinct motion states')
    labels = [x>all_x.mean() for x in series]
    # Hard EM with a shared emission variance and one pseudocount per transition.
    # Never connect the last state of one clip to the first state of another.
    for _ in range(6):
        states = np.concatenate(labels).astype(int)
        counts = np.bincount(states,minlength=2)
        if counts.min()==0:
            raise ValueError('collapsed motion states')
        mean = np.bincount(states, weights=all_x)/counts
        var = max(.025,float(np.mean((all_x-mean[states])**2)))
        trans = np.ones((2,2))
        for row in labels:
            np.add.at(trans,(row[:-1].astype(int),row[1:].astype(int)),1)
        model = (mean.tolist(),var,(trans/trans.sum(axis=1,keepdims=True)).tolist(),
                 (counts/counts.sum()).tolist())
        labels = [decode(x,model) for x in series]
    return model


def segment(model, test, cuts):
    windows, tail = [], False
    for lo,x in scenes(test,cuts):
        active = decode(x,model)
        edges = np.flatnonzero(np.diff(np.r_[0,active,0]))
        for begin,end in edges.reshape(-1,2):
            if end-begin<4 or (lo and begin<2):
                continue
            # Need at least one second of observed rest after the last active bin.
            if end+2>len(x):
                tail |= bool(len(test)-lo-len(x)*STEP<STEP)
                continue
            if active[end:end+2].any() or x[end:end+2].mean()>np.mean(model[0]):
                continue
            windows.append((int(lo+begin*STEP+1),int(lo+end*STEP),lo))
    return windows, tail


def fingerprint(model):
    return hashlib.sha256(json.dumps(model,allow_nan=False,separators=(',',':')).encode()).hexdigest()
