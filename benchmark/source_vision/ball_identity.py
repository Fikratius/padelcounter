"""Research identity ranking: measured candidates only, no label input.
Scores are heuristic evidence, not calibrated probabilities. Missing cues are
neutral. Independent source camera calibration is not the product geometry.
"""
import math
from collections import defaultdict,deque
import numpy as np
from scipy.spatial import cKDTree
from stereo import rays
from mono_tracks import predict

def size_quality(cal,uv,area):
    # A single ray admits many depths. Intersect the expanded court volume;
    # the mask area is NOT a bounding-box diameter, so use a broad soft prior.
    C=np.asarray(cal['C']);u=rays(cal,[uv])[0];lo,hi=.1,100.
    for i,(a,b) in enumerate(zip([-.2,-.2,0],[10.2,20.2,7])):
        if abs(u[i])<1e-8:
            if not a<=C[i]<=b:return -.4
        else:
            x,y=sorted(((a-C[i])/u[i],(b-C[i])/u[i]));lo=max(lo,x);hi=min(hi,y)
    if lo>hi:return -.4
    z=float((cal['R']@u)[2]);f=float(cal['K'][0,0])
    if z<=0:return -.4
    amin=.12*math.pi*(f*.0325/(hi*z))**2;amax=2.5*math.pi*(f*.0325/(lo*z))**2
    d=max(0.,math.log(max(1e-8,amin)/max(area,1e-8)),math.log(max(area,1e-8)/max(amax,1e-8)))
    return -.35*min(2.,d)

def features(rows,cal,neural=None,people=None):
    neural=neural or {};people=people or {};history=deque();out={}
    for f in rows:
        t=f['t'];fr=f['frame'];ps=np.asarray(f['candidates'],float).reshape(-1,3)
        while history and t-history[0][0]>.25:history.popleft()
        support=np.zeros(len(ps))
        for _,tr in history:
            if len(ps):support+=tr.query(ps[:,:2])[0]<=2.
        ns=neural.get(fr);players=people.get(fr,[])
        for i,(x,y,a) in enumerate(ps):
            stationary=float(support[i]/len(history)) if len(history)>=6 else 0.
            conf=None
            if ns is not None:
                close=[n['confidence'] for n in ns if math.hypot(n['x']-x,n['y']-y)<=max(3.,min(10.,.5*max(n['w'],n['h'])))]
                if close:conf=max(close)
            torso=False
            for p in players:
                if 'box' not in p:continue
                l,u,w,h=p['box']
                if l+.25*w<x<l+.75*w and u+.15*h<y<u+.65*h:torso=True
            # Repeated image positions and torso proposals are clutter cues,
            # not proof of reflection or clothing. A held ball can be there.
            out[(fr,i)]=dict(area=float(a),size=size_quality(cal,[x,y],a) if cal is not None else 0.,
                stationary=stationary,neural=conf,neuralSearched=ns is not None,torso=torso)
        if len(ps):history.append((t,cKDTree(ps[:,:2])))
    return out

def rank_track(h,feat,*,mode='identity'):
    obs=h['observations'];fs=[feat[(q['frame'],q['index'])] for q in obs]
    tt=np.array([q['t'] for q in obs]);uv=np.array([q['uv'] for q in obs])
    # Existing polynomial residual and speed are image constraints, not 3D.
    # Average evidence avoids a long clutter path winning by length alone.
    area=np.log(np.maximum(1,[f['area'] for f in fs]))
    dt=np.diff(tt);change=np.abs(np.diff(area))
    area_pen=float(np.mean(np.maximum(0,change-(.65+5*dt)))) if len(dt) else 0.
    stationary=float(np.mean([f['stationary'] for f in fs]))
    size=float(np.mean([f['size'] for f in fs]))
    torso=float(np.mean([f['torso'] for f in fs]))
    neural=float(np.mean([f['neural'] or 0. for f in fs]))
    density=len(obs)/(obs[-1]['frame']-obs[0]['frame']+1)
    motion=.38*max(0.,min(1.,h['score']))+.18*density-.08*min(3.,h.get('residual',0.))
    score=motion
    if mode!='motion':score+=size-.24*min(2.,area_pen)-.65*stationary-.15*torso
    if mode=='identity':score+=.85*neural
    return dict(score=float(score),motion=float(motion),size=size,areaChange=area_pen,stationary=stationary,torso=torso,neural=neural,neuralMatches=sum(f['neural'] is not None for f in fs))

def select(tracklets,feat,*,mode='identity',margin=.10,minimum=.30):
    # Same measured local hypotheses are available to each configuration.
    # One vote per (frame,index), maximum not sum over overlapping windows.
    pool=defaultdict(dict);ranked=[]
    for h in tracklets:
        q=rank_track(h,feat,mode=mode);ranked.append(dict(id=h['id'],**q))
        for o in h['observations']:
            k=o['index'];old=pool[o['frame']].get(k)
            if old is None or q['score']>old['score']:pool[o['frame']][k]={**o,**q,'trackId':h['id']}
    chosen=[];ambiguous=0;weak=0
    for fr,cs in sorted(pool.items()):
        rs=sorted(cs.values(),key=lambda q:-q['score']);top=rs[0]
        if top['score']<minimum:weak+=1;continue
        rival=next((r for r in rs[1:] if math.dist(r['uv'],top['uv'])>5),None)
        if rival is not None and top['score']-rival['score']<margin:ambiguous+=1;continue
        chosen.append({**top,'observed':True,'identityCertified':False,'confirmed':False,'scoreEligible':False})
    return dict(observed=chosen,ranked=ranked,ambiguous=ambiguous,weak=weak,identityCertified=False)

def continuity(selected):
    # Adjacent selected frames count as continuous only if supported by
    # the SAME local tracklet. This conservative metric is not true ID proof.
    best=run=0;prev=None;start=0.;longest=0.
    for q in selected:
        if prev is None or q['frame']!=prev['frame']+1 or q['trackId']!=prev['trackId']:
            run=1;start=q['t']
        else:run+=1
        best=max(best,run);longest=max(longest,q['t']-start);prev=q
    return dict(longestSameTrackRun=best,longestSameTrackSeconds=longest)
