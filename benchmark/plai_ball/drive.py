"""Fit two movement speeds on masked trajectories. No expected score or point count.

The WPT clip classifier takes the most confident spot per frame. In continuous
club footage that is often a spare ball. Never pass the original ranking to it.
Keep only measured moving candidates with consistent velocities on both sides
of an observation, independent of the detector's rank.
"""
import numpy as np

from . import joint, tempo, tracks


def moving(scores, hz):
    """Score each centre of a short, consistent flight, in pixels per 30 Hz tick."""
    picked, ok, _ = tracks._select(scores, hz)
    xy = picked[:,:,1:].astype(float)
    n = len(xy)
    velocity = np.zeros(ok.shape, float)
    for a in (1,2):
        for b in (1,2):
            if n<=a+b:
                continue
            # Limit the temporary N x K^3 arrays for long recordings.
            for lo in range(a,n-b,2048):
                hi = min(n-b,lo+2048)
                cur = xy[lo:hi,:,None]
                prev = (cur-xy[lo-a:hi-a,None])/a
                nxt = (xy[lo+b:hi+b,None]-cur)/b
                first = np.linalg.norm(prev,axis=-1)
                last = np.linalg.norm(nxt,axis=-1)
                valid1 = ok[lo-a:hi-a,None] & (first>=2.5) & (first<=90)
                valid2 = ok[lo+b:hi+b,None] & (last>=2.5) & (last<=90)
                dx,dy = np.moveaxis(prev[:,:,:,None]-nxt[:,:,None,:],-1,0)
                speed = (first[:,:,:,None]+last[:,:,None,:])/2
                active = valid1[:,:,:,None] & valid2[:,:,None,:]
                active &= dx**2+dy**2 <= (3.5+.14*speed)**2
                value = np.where(active,speed,0.).max(axis=(2,3))
                np.maximum(velocity[lo:hi],value,out=velocity[lo:hi])
    velocity[~ok] = 0
    velocity *= hz/30
    cleaned = np.zeros_like(scores)
    cleaned[:,:,0] = -100
    cleaned[:,:ok.shape[1]] = picked
    cleaned[:,:ok.shape[1],0][velocity==0] = -100
    return cleaned,velocity.max(axis=1)


def bouts(speed, values, hz):
    """Bridge a lost flight only while players keep moving. End on a real detection."""
    fitted = tempo._centres(np.log(speed[speed>0]),30)
    gate = np.clip(np.exp(np.mean(fitted)),7.,18.) if fitted else 10.
    # Isolated spikes, especially shoes and wall reflections, are not shots.
    fast = np.flatnonzero(speed>=gate)
    strong = [v for v in np.split(fast,np.flatnonzero(np.diff(fast)>4)+1) if len(v)>=3]
    out = []
    if not strong:
        return out,False,float(gate)
    scale = np.maximum([12.,3.],np.percentile(values,85,axis=0))
    normal = np.minimum(values/scale,2.)
    player = .65*normal.max(axis=1)+.35*normal.min(axis=1)
    shots = []
    tail = False
    for j,part in enumerate(strong):
        shots.append(part)
        end = int(part[-1])
        if j+1<len(strong):
            next_start = int(strong[j+1][0])
            gap = (next_start-end)/hz
            stretch = player[int(end*6/hz)+1:int(next_start*6/hz)]
            if gap<1.8 or (gap<=4.5 and len(stretch) and np.quantile(stretch,.25)>.4):
                continue
        start = int(shots[0][0])
        hits = sum(map(len,shots))
        shots.clear()
        # Require a measurable displacement, plus a response on court.
        a,b = int(start*6/hz), int(end*6/hz)+1
        if (hits<6 or end-start<.2*hz or not len(player[a:b]) or
                np.max(player[a:b])<.5):
            continue
        if len(speed)-end-1 < hz:
            tail = True
            continue
        out.append((start,end))
    return out,tail,float(gate)


def segment(scores, mini, cuts, hz):
    values = joint.power(mini)
    cleaned = np.empty_like(scores)
    windows, gates = [], []
    edges = sorted({0,len(scores),*cuts})
    tail = False
    for lo,hi in zip(edges,edges[1:]):
        cleaned[lo:hi], speed = moving(scores[lo:hi],hz)
        if hi-lo < 2*hz:
            continue
        i,j = int(np.ceil(lo*6/hz)),int(np.ceil(hi*6/hz))
        values[i] = 0
        groups,unfinished,gate = bouts(speed,values[i:j],hz)
        gates.append(gate)
        windows.extend((a+lo,b+lo,lo) for a,b in groups)
        tail |= unfinished and hi==len(scores)
    return windows,dict(openTail=tail,speedFits=len(gates),movingFrames=int(
        (cleaned[:,:,0]>-100).any(axis=1).sum())),values,cleaned


def classify(rows,windows,cleaned,hz):
    """Infer a failed return from terminal travel, checked against the WPT prior.

    This is an offline estimate. A net, glass, a successful return out of
    view or a first-serve fault can all confound a projected flight direction.
    """
    decisions = []
    for row,(first,last,_) in zip(rows,windows,strict=True):
        segment = cleaned[max(first,last-round(hz*.45)):last+1]
        path = segment[np.arange(len(segment)),segment[:,:,0].argmax(axis=1)]
        ids = np.flatnonzero(path[:,0]>-100)
        if len(ids):
            ids = np.split(ids,np.flatnonzero(np.diff(ids)>4)+1)[-1]
        direction = None
        if len(ids)>=4:
            y = path[ids,2]
            span = min(3,len(y)//2)
            dy = np.median(y[-span:])-np.median(y[:span])
            if abs(dy)>30 and abs(dy)>.45*np.ptp(y):
                # Incoming travel toward the camera ends near. An outgoing
                # return must reach the projected net region to suggest the
                # other side failed to return it. Deep rebounds stay local.
                # At most 0.13 seconds of allowance for detection loss.
                elapsed = np.median(ids[-span:])-np.median(ids[:span])
                approach = min(0.,dy/elapsed) * (hz*4/30)
                reaches_net = np.median(y[-span:])+approach <= 2*155
                if dy>0 and np.median(y[-span:])>=2*115:
                    direction = 'far'
                elif dy<0 and reaches_net:
                    direction = 'near'
        ball, motion = row['ballNearVote'],row['nearVote']
        value = direction
        reason = None
        if direction is None:
            if motion is not None and abs(motion-.5)>=.08 and row['side']:
                value = row['side']
            else:
                reason = row['reason'] or 'uncertain_flight'
        elif (motion is not None and ball is not None and
              all((p-.5)*(1 if direction=='near' else -1)<-.1 for p in (motion,ball))):
            value, reason = None, 'inconsistent_signals'
        decisions.append(dict(row,side=value,reason=reason,travelVote=direction))
    return decisions
