"""Estimate rally outcomes from the fixed WPT camera, without any scoreboard data."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from ..track_recovery.train import dump, sha
from .detector import infer, read, VIDEO_F

HERE = Path(__file__).parent
FPS = 30
UNIFORMS = ('red-bottom','sky-top')


def cuts(diff):
    # Only works on the edited recording. Cuts can also be replays or retries.
    z = diff[:,2]/200000+diff[:,3]/400000
    return find_peaks(z,distance=40,height=1.7)[0]


def near_team(mini,profile):
    if profile not in UNIFORMS:
        raise ValueError('unknown kit mapping')
    yy,xx=np.indices((90,160))
    field=(yy>44)&(yy<75)&(abs(xx-80)<(yy-44)*.5+38)&(abs(xx-80)>1)&(abs(yy-65)>1)
    if len(mini)<3:
        return None
    y,u,v = np.moveaxis(mini[:,field],2,0)
    if np.median(((u>169)&(v<145)).mean(1))<.60:
        return None
    if profile=='red-bottom':
        colour=(v>142)&(u<140)&(y>45)
        return int(np.quantile(colour.sum(1),.85)>=4)
    sky=(y>130)&(u>127)&(v<120)&(u<168)
    return int(np.quantile(sky.sum(1),.85)<6)


def track(scores):
    """Require nearby evidence. No track or interpolation may cross a cut."""
    a = scores[np.arange(len(scores)),scores[:,:,0].argmax(1)]
    xy = a[:,1:].copy()
    hits = a[:,0]>=0
    support = np.zeros(len(a),int)
    for lag in (1,2,3):
        dist = np.linalg.norm(xy[lag:]-xy[:-lag],axis=1)
        good = (dist < lag*86+10) & hits[:-lag] & hits[lag:]
        support[:-lag]+=good
        support[lag:]+=good
    xy[~(hits & (support>=1))] = np.nan
    return xy/2


def features(xy,changes):
    # Coordinates scaled to 960x540. Net meets the floor at y ~265 in this view.
    valid = np.isfinite(xy[:,1])
    n = int(valid[-45:].sum())
    if n<4:
        return None
    last = np.flatnonzero(valid)[-1]+1
    if last < len(valid)-32:
        return None
    f = {}
    for size in (8,16,30,48,75):
        pts = xy[max(0,last-size):last]
        pts = pts[np.isfinite(pts[:,1])]
        x,y=pts.T
        bars = np.array_split(y,2)
        f.update({str(size)+'_'+k:float(v) for k,v in dict(
            med=np.median(y),low=np.min(y),high=np.max(y),start=np.median(bars[0]),
            behind=np.mean(y>265),infront=np.mean(y<260),lateral=np.median(abs(x-480)),
            rangeX=np.ptp(x),rise=np.median(bars[-1])-np.median(bars[0]) if len(pts)>1 else 0,
            deepN=np.mean(y>333),deepF=np.mean(y<193)).items()})
    for size in (15,35,65):
        activity=changes[-size:,:2].mean(0)
        f['motion'+str(size)] = float((activity[0]+20)/(activity[1]+20))
    return f


def clips(folder,profile):
    _,_,meta=read(folder)
    scores=np.load(folder/'scores.npy')
    diff=np.load(folder/'changes.npy')
    mini=np.load(folder/'mini.npy',mmap_mode='r')
    if scores.shape!=(meta['n'],12,3) or len(diff)!=len(scores) or not np.isfinite(scores).all():
        raise ValueError('wrong score cache')
    start=0
    for frame in cuts(diff):
        end = int(frame)
        who=near_team(mini[start//5+1:end//5],profile)
        xy=track(scores[start:end])
        f=features(xy,diff[start:end])
        yield dict(start=start,end=end,nearTeam=who,features=f,
                   observed=int(np.isfinite(xy[-45:,1]).sum()))
        start=end


def align(rows,refs,slack=2.0):
    """Monotone one-to-one pairing by time only. Maximize pairs, then minimize distance."""
    n,m=len(rows),len(refs)
    dp = [[(0,0.,[]) for _ in range(m+1)] for _ in range(n+1)]
    for i,row in enumerate(rows,1):
        t=row['end']/FPS
        for j,ref in enumerate(refs,1):
            a,b = ref['from_s'],ref['to_s']
            opts=[dp[i-1][j],dp[i][j-1]]
            if a-slack<=t<=b+slack:
                k,c,p=dp[i-1][j-1]
                opts.append((k+1,c-abs(t-(a+b)/2),p+[(i-1,j-1)]))
            dp[i][j]=max(opts,key=lambda r:r[:2])
    return dp[n][m][2]


def estimate(f,model):
    x=np.array([f[k] for k in model['keys']],dtype='f')
    def predict(t):
        while isinstance(t,list):
            idx,threshold,left,right=t
            t=left if float(x[idx])<=threshold else right
        return t
    forest=float(np.mean([predict(t) for t in model['trees']]))
    # Projected floor at the net. Not a calibrated height, contact or cause.
    geometric=.5+float(np.clip((265-f['30_high'])/48,-.45,.45))
    return dict(geometric=geometric,forest=forest,blend=(forest+geometric)/2)[model['mode']]


def predict(folder,profile,model_dir,out):
    if out.exists():
        raise FileExistsError('refusing to replace a frozen result')
    weights=model_dir/'detector.json'
    side=model_dir/'side.json'
    model=json.loads(side.read_bytes())
    if model['detectorSha256']!=sha(weights) or model['schema']!='wpt-rally-side-v1':
        raise ValueError('model mismatch')
    infer(folder,weights,folder/'scores.npy')
    meta=read(folder)[-1]
    preds=[]
    for row in clips(folder,profile):
        f=row.pop('features')
        guess=winner=baseline=None
        if f is not None and row['nearTeam'] is not None:
            guess=estimate(f,model)
            winner=row['nearTeam'] if guess>=.5 else 1-row['nearTeam']
            baseline=row['nearTeam'] if f['8_med']<265 else 1-row['nearTeam']
        preds.append(dict(**row,winner=winner,nearVote=round(guess,6) if guess is not None else None,
                          lastPositionRule=baseline,scoreEligible=False))
    report=dict(schema='wpt-video-estimates-v1',videoSha256=meta['sha256'],frames=meta['n'],fps=FPS,
                overlayMask=meta['mask'],kit=profile,detectorSha256=sha(weights),sideSha256=sha(side),
                scoreEligible=False,estimated=True,productionEligible=False,method=model['mode'],clips=preds)
    dump(out,report)
    print(out,sha(out),len(preds),'clips')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('profile',choices=UNIFORMS)
    parser.add_argument('model',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    predict(args.folder,args.profile,args.model,args.output)
