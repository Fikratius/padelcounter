"""Second iteration, developed after inspecting FinalM. This is not a fresh holdout."""
import argparse
from pathlib import Path
import json

import numpy as np
from scipy.signal import find_peaks

from ..track_recovery.train import sha,dump
from .detector import read, infer
from .rallies import near_team, features, estimate, FPS


def stable_cuts(diff):
    """A broadcast cut is followed by a quieter camera. Reject sustained camera shake."""
    z=diff[:,2]/200000+diff[:,3]/400000
    # Test the local change before distance suppression, so a nearby pan cannot
    # crowd out the actual cut. Lookahead is 10 frames in this offline pass.
    peaks=find_peaks(z,height=1.7)[0]
    ok=np.zeros(len(z))
    for i in peaks:
        if i+10<len(z) and z[i]>2.5*np.quantile(z[i+1:i+11],.75):
            ok[i]=z[i]
    return find_peaks(ok,height=1.7,distance=40)[0]


def background_penalty(patches):
    """A ball is a small moving spot. Downweight broad light cyan regions in the patch."""
    window=patches[...,3:13,3:13,:]
    count=((window[...,2]<96)&(window[...,0]>119)).sum(axis=(-2,-1))
    return np.clip((count-10)*.45,0.,12.)


def leading(scores,patches):
    total=scores[:,:,0].copy()
    for i in range(0,len(scores),512):
        total[i:i+512]-=background_penalty(patches[i:i+512])
    idx=total.argmax(1)
    a=scores[np.arange(len(scores)),idx].copy()
    a[:,0]=total[np.arange(len(scores)),idx]
    return a


def connect(a):
    """Smooth local detector swaps; only bridge small gaps bounded by real detections."""
    xy=a[:,1:].copy()
    valid=a[:,0]>=0
    votes=np.zeros(len(xy),int)
    for gap in (1,2,3):
        dist=np.linalg.norm(xy[gap:]-xy[:-gap],axis=1)
        agree=(dist<gap*86+10)&valid[gap:]&valid[:-gap]
        votes[gap:]+=agree
        votes[:-gap]+=agree
    xy[~(valid&(votes>0))]=np.nan
    observed=np.isfinite(xy[:,0])
    pts=np.flatnonzero(observed)
    filled=xy.copy()
    for i,j in zip(pts,pts[1:]):
        if 1<j-i<=4 and np.linalg.norm(xy[j]-xy[i])<75*(j-i):
            filled[i+1:j]=xy[i]+np.arange(1,j-i)[:,None]*(xy[j]-xy[i])/(j-i)
    return xy,filled


def scan(folder,profile,model):
    patches,_,meta=read(folder)
    scores=np.load(folder/'scores.npy')
    diff=np.load(folder/'changes.npy')
    mini=np.load(folder/'mini.npy',mmap_mode='r')
    a=leading(scores,patches)
    if len(a)!=meta['n'] or not np.isfinite(a).all():
        raise ValueError('invalid candidate stream')
    output=[]
    observed=np.full((len(a),2),np.nan)
    filled=observed.copy()
    start=0
    for cut in [*stable_cuts(diff),len(a)]:
        end=int(cut)
        obs,interp=connect(a[start:end])
        observed[start:end]=obs
        filled[start:end]=interp
        if end==len(a):
            break # a truncated tail cannot certify a terminal event
        raw=mini[start//5+1:end//5]
        who=near_team(raw,profile)
        count=int(np.isfinite(obs[-45:,1]).sum())
        f=features(obs/2,diff[start:end])
        score=winner=None
        if who is not None and f is not None:
            score=round(estimate(f,model),6)
            winner=who if score>=.5 else 1-who
        # A cutaway is not a point. A missing player mapping on the court
        # remains a blocker; only clear non-court coverage is skipped.
        cutaway=len(raw)>=3 and float(np.median((raw[:,48:64,48:112,1]>169).mean((1,2))))<.35
        skip=bool(who is None and cutaway)
        output.append(dict(start=start,end=end,nearTeam=who,winner=winner,
                           observed=count,nearVote=score,skip=skip,scoreEligible=False))
        start=end
    return output,observed,filled


def run(folder,profile,weights,out,refresh=True):
    if out.exists():
        raise FileExistsError('keep each revision separate')
    side=weights/'side.json'
    detector=weights/'detector.json'
    model=json.loads(side.read_bytes())
    if sha(detector)!=model['detectorSha256']:
        raise ValueError('incompatible weights')
    if refresh:
        infer(folder,detector,folder/'scores.npy')
    meta=read(folder)[-1]
    clips,_,_=scan(folder,profile,model)
    dump(out,dict(schema='wpt-video-estimates-v1',videoSha256=meta['sha256'],frames=meta['n'],fps=FPS,
        overlayMask=meta['mask'],kit=profile,detectorSha256=sha(detector),sideSha256=sha(side),
        scoreEligible=False,estimated=True,productionEligible=False,method='field-and-cut-recheck',
        developmentOnly=True,clips=clips))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('profile',choices=('red-bottom','sky-top'))
    p.add_argument('weights',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    run(a.folder,a.profile,a.weights,a.out)
