"""Independent, measured 2D flight hypotheses for each original camera.
No calibration, second camera, winners or anchor coordinates enter this stage.
Overlapping windows use robust polynomial image motion only for association;
missing observations stay missing. Multiple alternatives survive.
"""
import math
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree

def poly_fit(t,p,center,degree=2):
    x=t-center
    X=np.column_stack([np.ones(len(t)),x]+([.5*x*x] if degree==2 else []))
    return np.linalg.lstsq(X,p,rcond=None)[0]

def predict(coef,t,center):
    x=np.asarray(t)-center
    return coef[0]+x[...,None]*coef[1]+(.5*x[...,None]**2*coef[2] if len(coef)>2 else 0)

def same_track(a,b,min_common=3):
    am={p['frame']:p['index'] for p in a['observations']}
    bm={p['frame']:p['index'] for p in b['observations']}
    common=am.keys()&bm.keys()
    return len(common)>=min_common and sum(am[k]==bm[k] for k in common)>=max(min_common,.8*len(common))

def window_tracks(rows,*,budget=36,min_hits=5):
    if len(rows)<min_hits:return []
    t=np.asarray([r['t'] for r in rows])
    center=float(np.mean(t))
    p=[np.asarray(r['candidates'],float).reshape(-1,3)[:,:2] for r in rows]
    trees=[cKDTree(x) if len(x) else None for x in p]
    valid=[i for i in range(len(t)) if len(p[i])]
    if len(valid)<min_hits:return []
    # Seed with measured points separated in time; favor a longer baseline
    # to reject motion on clothing/reflective glass. Shorter windows are
    # evaluated separately, rather than forcing a single flight across hits.
    seeds=[]
    for i in valid[:3]:
        for j in valid[-3:]:
            dt=t[j]-t[i]
            if dt<.085:continue
            v=(p[j][None,:,:]-p[i][:,None,:])/dt
            speed=np.linalg.norm(v,axis=2)
            a,b=np.where((speed>=25)&(speed<=2300))
            if not len(a):continue
            v=v[a,b];origin=p[i][a]
            q=np.zeros(len(a));hits=np.zeros(len(a),int)
            for k in valid:
                if k==i or k==j:continue
                delta=t[k]-t[i]
                e,_=trees[k].query(origin+delta*v)
                # Perspective curvature is tolerated at proposal stage;
                # a subsequent quadratic fit must explain actual pixels.
                tol=3.0+min(9.,180*abs(delta*(t[k]-t[j])))
                q+=np.maximum(0,1-e/tol);hits+=e<=tol
            good=np.flatnonzero(hits>=min_hits-2)
            if not len(good):continue
            # Keep alternatives per first measured pixel, not only global top.
            order=good[np.argsort(-q[good])]
            used=defaultdict(int)
            for k in order:
                if used[int(a[k])]>=2:continue
                used[int(a[k])]+=1
                seeds.append((float(q[k]),i,j,int(a[k]),int(b[k]),origin[k],v[k]))
                if sum(used.values())>=budget*3:break
    seeds.sort(key=lambda s:-s[0])
    # Cap before expensive robust fits, but preserve diversity of seed pixels.
    shortlist=[];used=defaultdict(int)
    for s in seeds:
        key=(s[1],s[3])
        if used[key]>=3:continue
        used[key]+=1;shortlist.append(s)
        if len(shortlist)>=budget*6:break
    results=[];seen=set()
    for _,i,j,ai,bj,origin,v in shortlist:
        guess=origin+(t-t[i])[:,None]*v
        assoc={}
        for iteration in range(3):
            assoc={}
            for k in valid:
                e,n=trees[k].query(guess[k])
                if e<=(8.0 if iteration==0 else 3.8):
                    assoc[k]=int(n)
            if len(assoc)<min_hits:break
            ids=np.array(list(assoc));xy=np.array([p[k][assoc[k]] for k in ids])
            if t[ids[-1]]-t[ids[0]]<.085:break
            coef=poly_fit(t[ids],xy,center)
            guess=predict(coef,t,center)
        if len(assoc)<min_hits:continue
        ids=np.array(list(assoc));xy=np.array([p[k][assoc[k]] for k in ids])
        if t[ids[-1]]-t[ids[0]]<.085:continue
        coef=poly_fit(t[ids],xy,center)
        speed=np.linalg.norm(coef[1]);acc=np.linalg.norm(coef[2])
        err=np.linalg.norm(predict(coef,t[ids],center)-xy,axis=1)
        if not (25<=speed<=2300 and acc<=8500):continue
        if np.max(np.diff(t[ids]))>.105 or np.median(err)>2.6 or np.max(err)>5.5:continue
        if len(ids)/(ids[-1]-ids[0]+1)<.64:continue
        # The path must actually retain both seed observations.
        if assoc.get(i)!=ai or assoc.get(j)!=bj:continue
        key=tuple((int(k),assoc[k]) for k in ids)
        if key in seen:continue
        seen.add(key)
        observations=[dict(frame=rows[k]['frame'],t=float(t[k]),index=assoc[k],uv=p[k][assoc[k]].tolist()) for k in ids]
        # Score measured density and residual, with a weak image-rank prior.
        score=len(ids)/len(rows)-.24*float(np.mean(err))/3.8+.08*float(np.mean([math.exp(-assoc[k]/24) for k in ids]))
        results.append(dict(observations=observations,center=center,coef=coef.tolist(),score=float(score),residual=float(np.mean(err)),speed=float(speed),start=float(t[ids[0]]),end=float(t[ids[-1]])))
    results.sort(key=lambda s:-s['score'])
    kept=[]
    for s in results:
        if any(same_track(s,q) for q in kept):continue
        kept.append(s)
        if len(kept)>=budget:break
    return kept

def generate(rows,*,budget=36,window=.30,stride=.10):
    if not rows:return []
    t=np.array([r['t'] for r in rows]);out=[]
    starts=np.arange(t[0],max(t[0]+.001,t[-1]-.08),stride)
    for start in starts:
        for duration in (window,.19):
            lo=int(np.searchsorted(t,start-1e-8));hi=int(np.searchsorted(t,start+duration+1e-8,side='right'))
            if hi-lo<6:continue
            for tr in window_tracks(rows[lo:hi],budget=budget):
                tr['id']=f'mono-{len(out)+1}';tr['windowStart']=float(start);tr['windowDuration']=duration
                out.append(tr)
    return out
