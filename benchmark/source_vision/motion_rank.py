"""Alternative source-only 2D motion support and cross-camera candidate ranking.
No winners, player sides or pixel anchors enter candidate selection.
"""
import json,sys,bisect,math
from pathlib import Path
import numpy as np
from stereo import ROOT,load,dump,pair,rank

def support(ball,times):
    pts=[np.asarray(r,float).reshape(-1,3)[:,:2] for r in ball]
    result=[]
    for i,C in enumerate(pts):
        scores=np.zeros(len(C))
        for g in (1,2,3):
            if i<g or i+g>=len(pts):continue
            P,Q=pts[i-g],pts[i+g]
            if not len(C) or not len(P) or not len(Q):continue
            d1=times[i]-times[i-g];d2=times[i+g]-times[i]
            if not 0<d1<=.15 or not 0<d2<=.15:continue
            vel=(C[None,:,:]-P[:,None,:])/d1
            speed=np.linalg.norm(vel,axis=2)
            pi,ci=np.where((speed>=25)&(speed<=2600))
            if not len(pi):continue
            guess=C[ci]+vel[pi,ci]*d2
            error=np.min(np.linalg.norm(guess[:,None,:]-Q[None,:,:],axis=2),axis=1)
            tol=2.5+35*max(d1,d2)
            q=np.maximum(0,1-error/tol)
            best=np.zeros(len(C));np.maximum.at(best,ci,q)
            scores+=best
        result.append({tuple(p):float(s/3) for p,s in zip(C,scores)})
    return result

def reconstruct(a,b,ta,tb,cal,offset,ids_a,ids_b,enhance):
    sa,sb=(support(a,ta),support(b,tb)) if enhance else (None,None)
    step=float(np.median(np.diff(tb)));raw=[]
    for i,t in enumerate(ta):
        target=t+offset;j=bisect.bisect_left(tb,target)
        ns=[k for k in (j-1,j) if 0<=k<len(tb)]
        if not ns:raw.append([]);continue
        k=min(ns,key=lambda k:abs(tb[k]-target));dt=tb[k]-target
        if abs(dt)>step*.55:raw.append([]);continue
        rows=pair(a[i],b[k],cal,ids_a[i],ids_b[k],dt)
        if enhance:
            for r in rows:
                u=sa[i].get(tuple(r['a']),0);v=sb[k].get(tuple(r['b']),0)
                r['imageMotion']=.65*min(u,v)+.35*max(u,v)
                # Retain geometry as evidence, not proof of ball identity.
                r['prefit']=.65*r['imageMotion']+.35*(1-r['sep']/.135)
            rows.sort(key=lambda r:-r['prefit'])
        raw.append(rows)
    ranked=rank(raw,ta,50,cap=8 if not enhance else 48)
    if enhance:
        output=[]
        for rows in ranked:
            for r in rows:
                g=1-r['sep']/.135;m=min(1,r['motionSupport']/2)
                r['score']=.5+.18*m+.24*r['imageMotion']+.08*g
            # Reserve two slots for geometric-only hypotheses at contact.
            q=sorted(rows,key=lambda r:-r['score'])[:6]
            for r in sorted(rows,key=lambda r:r['sep']):
                if len(q)==8:break
                if r not in q:q.append(r)
            output.append(q)
        ranked=output
    return [dict(t=t,frame=ids_a[i],candidates=ranked[i]) for i,t in enumerate(ta)]

def archive(out):
    cal=[{k:np.asarray(v) for k,v in x.items()} for x in load(ROOT/'calibration.json')]
    docs=[];sets=[('real13',[10,12,17,20]),('real15',[22,36,52])]
    refined=load(ROOT/'real15/refined.json')
    for folder,ids in sets:
        for rid in ids:
            data=[{int(k):v for k,v in load(ROOT/f'{folder}/cand-{rid}-{c}.json').items()} for c in (1,2)]
            ks=[list(range(min(x),max(x)+1)) for x in data]
            a,b=[[x.get(k,[]) for k in keys] for x,keys in zip(data,ks)]
            ta=[k/50 for k in ks[0]];tb=[k/(60000/1001) for k in ks[1]]
            off=load(ROOT/f'real13/stereo-{rid}.json')['offset'] if folder=='real13' else refined[str(rid)]['offset']
            for name,offset in [('prior_clock',off),('zero_clock',0.)]:
                for enhanced in (False,True):
                    frames=reconstruct(a,b,ta,tb,cal,offset,*ks,enhanced)
                    docs.append(dict(id=rid,split=folder,clock=name,variant='image_motion' if enhanced else 'baseline',offset=offset,frames=frames,sourceDelay=.09))
    dump(out,{'source':'motion_rank_ab','segments':docs,'clockCertified':False,'coverageCertified':False})
def pilot(inp,out):
    d=load(inp);a,b=d['panasonic'],d['gopro'];cal=[{k:np.asarray(v) for k,v in x.items()} for x in load(ROOT/'calibration.json')]
    docs=[]
    for enhanced in (False,True):
        frames=reconstruct(a['ball'],b['ball'],a['timestamps'],b['timestamps'],cal,0,list(range(len(a['ball']))),list(range(len(b['ball']))),enhanced)
        docs.append(dict(id='pilot45',split='original_pixels',clock='zero_clock',variant='image_motion' if enhanced else 'baseline',offset=0,frames=frames,sourceDelay=.09))
    dump(out,{'source':'motion_rank_ab','segments':docs,'clockCertified':False,'coverageCertified':False})
if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    else:pilot(sys.argv[2],sys.argv[3])
