"""Causal multi-hypothesis image tracker for neural detections.
Only measured detections can be emitted as observed. Missing frames can keep
a prediction and identity hypothesis alive but cannot confirm a contact.
All output is research-grade; track IDs are hypotheses, not certified balls.
"""
import math
from dataclasses import dataclass
import numpy as np
from stationary_context import annotate,ordered

@dataclass
class Path:
    obs: tuple
    score: float
    born: int
    @property
    def last(self):return self.obs[-1]

def position(p):return np.array([p['x'],p['y']],float)
def model(h,t):
    obs=h.obs[-8:];tt=np.array([p['t']-h.last['t'] for p in obs])
    uv=np.array([position(p) for p in obs])
    if len(obs)<2:return uv[-1],np.zeros(2),0.
    degree=2 if len(obs)>=5 and tt[-1]-tt[0]>=.07 else 1
    X=np.column_stack([np.ones(len(tt)),tt]+([.5*tt**2] if degree==2 else []))
    coef=np.linalg.lstsq(X,uv,rcond=None)[0];dt=t-h.last['t']
    a=coef[2] if degree==2 else np.zeros(2)
    if np.linalg.norm(a)>8000:a=np.zeros(2)
    return coef[0]+coef[1]*dt+.5*a*dt**2,coef[1]+a*dt,float(np.mean(np.linalg.norm(X@coef-uv,axis=1)))

def quality(p):
    # Confidence is an ordering cue, not a calibrated probability.
    return .55+.25*p['confidence']-.65*bool(p.get('persistentStationary'))

def track(frames,*,gap=.12,lag=.08,beam=32,stationary_reserve=False,max_delay=None):
    """Optionally isolate persistent detections before beam pruning.

    lag is the minimum age of a published sample; max_delay caps backfill.
    The unmodified input stays available to filter_candidates in reserve mode.
    """
    if max_delay is not None and (not math.isfinite(max_delay) or max_delay<lag):
        raise ValueError('invalid publication deadline')
    paths=[];published={};timeline=[];last=-math.inf;ambiguous=0
    for f in annotate(frames):
        t=f['t'];fr=f['frame']
        if t<=last:raise ValueError('bad time')
        last=t
        ds=[{**p,'frame':fr,'t':t,'index':i} for i,p in enumerate(f['detections'])
            if p['confidence']>=.25 and not (stationary_reserve and p['persistentStationary'])]
        proposals=[]
        for h in paths:
            dt=t-h.last['t']
            if dt>gap+1e-8:continue
            guess,vel,err=model(h,t)
            # Retain short hidden intervals without a new measured point.
            proposals.append(Path(h.obs,h.score-.12,h.born))
            for p in ds:
                d=np.linalg.norm(position(p)-position(h.last))
                if d>2300*dt+4:continue
                if len(h.obs)>=3:
                    residual=np.linalg.norm(position(p)-guess)
                    limit=4+min(18,err*2)+450*dt**2+35*dt
                    if residual>limit:continue
                    penalty=.65*residual/limit
                else:penalty=.08
                ratio=abs(math.log(max(1,p['w']*p['h'])/max(1,h.last['w']*h.last['h'])))
                if ratio>2.2:continue
                score=h.score*(31/32 if len(h.obs)==32 else 1)+quality(p)-penalty-.07*ratio-.8*max(0,dt-.025)
                proposals.append(Path((h.obs+(p,))[-32:],score,h.born))
        for p in ds:proposals.append(Path((p,),quality(p)-2.5,fr*16+p['index']))
        # Normalize long histories so a mature path cannot permanently
        # suppress a fresh path after a contact. Retain independent endings.
        def rank(h):return h.score/max(5,len(h.obs))+.12*min(len(h.obs),10)-.4*(t-h.last['t'])/gap
        proposals.sort(key=lambda h:-rank(h));paths=[];seen=set();ends={}
        for h in proposals:
            key=tuple((p['frame'],p['index']) for p in h.obs[-6:])
            end=(h.last['frame'],h.last['index'])
            if key in seen or ends.get(end,0)>=4:continue
            seen.add(key);ends[end]=ends.get(end,0)+1;paths.append(h)
            if len(paths)>=beam:break
        good=[]
        for h in paths:
            if len(h.obs)<5 or h.last['t']-h.obs[0]['t']<.065:continue
            _,v,e=model(h,h.last['t'])
            if np.linalg.norm(v)<25 or e>4:continue
            good.append(h)
        best=good[0] if good else None
        if best:
            for p in best.obs:
                if p['t']>t-lag+1e-8 or p['frame'] in published:continue
                if max_delay is not None and t-p['t']>max_delay+1e-8:continue
                rivals=[]
                for h in good[1:]:
                    r=next((x for x in h.obs if x['frame']==p['frame']),None)
                    if r is not None and np.linalg.norm(position(r)-position(p))>5 and rank(best)-rank(h)<.16:rivals.append(h)
                if rivals:ambiguous+=1;continue
                published[p['frame']]={**p,'readyAt':t,'hypothesisId':best.born,'observed':True,'identityCertified':False}
        live=None
        if best:
            dt=t-best.last['t'];uv,v,e=model(best,t)
            live=dict(hypothesisId=best.born,uv=(position(best.last) if dt<1e-8 else uv).tolist(),lastMeasuredFrame=best.last['frame'],gapSeconds=dt,observed=dt<1e-8,predicted=dt>1e-8,identityCertified=False)
        timeline.append(dict(frame=fr,t=t,hypotheses=len(paths),live=live))
    return dict(observed=[p for _,p in sorted(published.items())],timeline=timeline,ambiguous=ambiguous,identityCertified=False)

def filter_candidates(frames,result,mode):
    """Preserve all neural detections in reserve mode, or keep accepted paths
    only in strict mode. Predicted positions are never input candidates."""
    accepted={p['frame']:p for p in result['observed']}
    rows=[]
    for f in frames:
        p=accepted.get(f['frame']);ds=f['detections']
        if mode=='selected':q=[p] if p else []
        else:q=([p]+[d for d in ds if (d['x'],d['y'])!=(p['x'],p['y'])]) if p else ds
        rows.append(dict(frame=f['frame'],t=f['t'],candidates=[[d['x'],d['y'],d['w']*d['h']] for d in q],beamObserved=bool(p)))
    return rows
