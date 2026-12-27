"""Learn the court motion associated with fast shots, using no scoreboard labels."""
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from . import drive, joint, tempo


def latent(power, moving):
    """Weak labels for rally motion: near a fast flight vs far from any.

    Learn standardized near and far movement levels and a regularized linear
    discriminant. A shot is evidence for play, not a point or a known winner.
    """
    x = np.log1p(np.asarray(power,dtype=float))
    features = np.column_stack([uniform_filter1d(x,k,axis=0,mode='nearest')
                                for k in (3,9,17)])
    active = maximum_filter1d(moving,7)>0
    rest = maximum_filter1d(moving,49)==0
    if min(active.sum(),rest.sum())<36:
        return tempo._activity(power)[0],False
    a,b = features[active],features[rest]
    d = a.mean(axis=0)-b.mean(axis=0)
    cov = (np.cov(a.T)+np.cov(b.T))/2
    w = np.linalg.solve(cov+.1*np.eye(len(d)),d)
    if d@w < .05:
        return tempo._activity(power)[0],False
    strength = (features-b.mean(axis=0))@w/(d@w)
    return np.clip(strength,0,1),True


def group(speed,cleaned,power,hz):
    """Allow a full service preparation to separate two bursts of play."""
    fit = tempo._centres(np.log(speed[speed>0]),30)
    gate = np.clip(np.exp(np.mean(fit)),7.,18.) if fit else 10.
    fast = np.flatnonzero(speed>=gate)
    shots = []
    evidence = np.zeros(len(power))
    top = cleaned[np.arange(len(cleaned)),cleaned[:,:,0].argmax(axis=1),1:]
    for ids in np.split(fast,np.flatnonzero(np.diff(fast)>4)+1):
        if len(ids)<3:
            continue
        xy = top[ids]
        # A brisk shoe or racket can resemble a ball. Demand travel across
        # at least 4% of the frame width and exclude implausible jumps.
        travel = np.linalg.norm(xy[-1]-xy[0])
        jumps = np.linalg.norm(np.diff(xy,axis=0),axis=1)/np.diff(ids)
        if travel<.04*1920 or np.any(jumps>100):
            continue
        shots.append(ids)
        evidence[np.minimum(len(power)-1,(ids*6/hz).astype(int))] = 1
    activity,trained = latent(power,evidence)
    # Learn a short intra-rally gap and a longer pause from the scene.
    # Square-root stabilization reduces the influence of long changeovers.
    gaps = np.array([(b[0]-a[-1])/hz for a,b in zip(shots,shots[1:])])
    split = tempo._centres(np.sqrt(gaps[(gaps>.1)&(gaps<20)]),12)
    rest = float(np.clip(np.mean(split)**2,2.5,8)) if split else 3.
    windows = []
    tail = False
    first = total = None
    for j,ids in enumerate(shots):
        if first is None:
            first,total = int(ids[0]),0
        total += len(ids)
        last = int(ids[-1])
        if j+1<len(shots):
            new = int(shots[j+1][0])
            gap = (new-last)/hz
            bridge = activity[int(last*6/hz)+1:int(new*6/hz)]
            if gap<rest or (gap<rest+2 and len(bridge) and bridge.mean()>.5 and
                         np.quantile(bridge,.15)>.15):
                continue
        if len(speed)-last-1 < hz:
            tail = True
        elif total>=5 and np.max(activity[max(0,int(first*6/hz)-3):int(last*6/hz)+4])>.35:
            windows.append((first,last))
        first = None
    return windows,tail,trained,len(shots)


def segment(scores,mini,cuts,hz):
    power = joint.power(mini)
    cleaned = np.empty_like(scores)
    windows = []
    edges = sorted({0,len(scores),*cuts})
    trained = shots = 0
    tail = False
    for lo,hi in zip(edges,edges[1:]):
        cleaned[lo:hi],speed = drive.moving(scores[lo:hi],hz)
        if hi-lo<2*hz:
            continue
        i,j = int(np.ceil(lo*6/hz)),int(np.ceil(hi*6/hz))
        power[i] = 0
        local,unfinished,fit,n = group(speed,cleaned[lo:hi],power[i:j],hz)
        trained += int(fit)
        shots += n
        tail |= unfinished and hi==len(scores)
        windows.extend((a+lo,b+lo,lo) for a,b in local)
    return windows,dict(openTail=tail,motionFits=trained,flights=shots),power,cleaned
