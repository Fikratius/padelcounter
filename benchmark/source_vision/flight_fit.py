"""Offline local multi-frame flight support. No score, winner or image truth in fitting.

A candidate must be a measured stereo pair. Ballistic predictions only score
existing candidates, never generate observations. Fit over a longer baseline
to reduce the acceleration noise from adjacent 50/60 Hz measurements.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from stereo import ROOT,load,dump

def fit(frames,*,tol=.18,min_support=5,margin=.07,span=.24,all_candidates=False,candidate_cap=8):
    times=np.asarray([f['t'] for f in frames],float)
    xyz=np.full((len(frames),candidate_cap,3),np.nan)
    quality=np.zeros((len(frames),candidate_cap))
    for i,f in enumerate(frames):
        for j,c in enumerate(f['candidates'][:candidate_cap]):
            if c['sep']<=.135:
                xyz[i,j]=c['xyz']
                quality[i,j]=max(0.,1-c['sep']/.135)
    # Transform constant-gravity motion to linear motion. Relative time avoids
    # loss of precision in recordings of over an hour.
    t=times-times[0] if len(times) else times
    x=xyz.copy()
    x[:,:,2]+=4.905*t[:,None]**2
    selected=[]
    for i in range(len(t)):
        if not np.isfinite(x[i]).any():continue
        lo=np.searchsorted(t,t[i]-span-1e-8);hi=np.searchsorted(t,t[i]+span+1e-8,side='right')
        best=np.full(candidate_cap,-np.inf);details={}
        # Allow one-sided flight support at contacts, but require that the
        # target is an endpoint or within the observed fitting interval.
        for start,end in ((lo,i+1),(i,hi),(max(lo,np.searchsorted(t,t[i]-span/2-1e-8)),min(hi,np.searchsorted(t,t[i]+span/2+1e-8,side='right')))):
            ids=np.arange(start,end);ids=ids[np.isfinite(x[ids]).any(axis=(1,2))]
            if len(ids)<min_support or t[ids[-1]]-t[ids[0]]<.095:continue
            # At most 4 endpoint combinations, 64 pair hypotheses each.
            for a in ids[:2]:
                for b in ids[-2:]:
                    dt=t[b]-t[a]
                    if dt<.095:continue
                    p=x[a,:,None,:];q=x[b,None,:,:]
                    v=(q-p)/dt
                    v=np.broadcast_to(v,(candidate_cap,candidate_cap,3)).reshape(-1,3)
                    p=np.broadcast_to(p,(candidate_cap,candidate_cap,3)).reshape(-1,3)
                    vm=v.copy();vm[:,2]-=9.81*(t[a]+t[b])/2
                    speed=np.linalg.norm(vm,axis=1)
                    keep=np.isfinite(v).all(axis=1)&(speed>=1.2)&(speed<=42)
                    if not keep.any():continue
                    p,v=p[keep],v[keep]
                    guess=p[:,None,:]+v[:,None,:]*(t[ids]-t[a])[None,:,None]
                    e=np.linalg.norm(guess[:,:,None,:]-x[ids][None,:,:,:],axis=-1)
                    e=np.where(np.isfinite(e),e,np.inf)
                    near=np.min(e,axis=2)
                    hits=near<=tol
                    n=hits.sum(axis=1)
                    ti=np.where(ids==i)[0]
                    if not len(ti):continue
                    ti=ti[0]
                    # Coverage and residual, with a small geometry tiebreaker;
                    # missing frames never count as supporting observations.
                    med=np.sum(np.where(hits,near,0),axis=1)/np.maximum(n,1)
                    confidence=n/len(ids)-.45*med/tol
                    ok=(n>=min_support)&(n/len(ids)>=.6)
                    for c in range(candidate_cap):
                        valid=ok&(e[:,ti,c]<=tol)
                        if not valid.any():continue
                        scores=np.where(valid,confidence-.15*e[:,ti,c]/tol+.04*quality[i,c],-np.inf)
                        k=int(np.argmax(scores))
                        if scores[k]>best[c]:
                            best[c]=scores[k];details[c]={'fitSupport':int(n[k]),'fitAvailable':len(ids),'fitResidual':float(med[k]),'fitStart':float(times[a]),'fitEnd':float(times[b]),'fitVelocity':(v[k]-np.array([0.,0.,9.81*t[i]])).tolist()}
        if all_candidates:
            for k in range(candidate_cap):
                if np.isfinite(best[k]):selected.append({'frame':frames[i]['frame'],'t':float(times[i]),'source':frames[i]['candidates'][k],'score':float(best[k]),**details[k],'confirmed':False})
            continue
        k=int(np.argmax(best))
        if not np.isfinite(best[k]):continue
        competitors=[j for j in range(candidate_cap) if j!=k and np.isfinite(best[j]) and np.linalg.norm(xyz[i,j]-xyz[i,k])>.16]
        if any(best[k]-best[j]<margin for j in competitors):continue
        selected.append({'frame':frames[i]['frame'],'t':float(times[i]),'source':frames[i]['candidates'][k],'score':float(best[k]),**details[k],'confirmed':False})
    return selected

def index(rows):
    idx={1:{},2:{}}
    for r in rows:
        c=r['source']
        if not c:continue
        for cam,f,uv in ((1,c['frame'],c['a']),(2,c['gopro_frame'],c['b'])):
            idx[cam].setdefault(f,[]).append(uv)
    return idx

def main(inp,out):
    d=load(inp);pred=[]
    for s in d['segments']:
        if s['variant']!='baseline' or s['clock']!='prior_clock' and s['id']!='pilot45':continue
        for name,cfg in [('tight',dict(tol=.12,min_support=5,margin=.10)),('moderate',dict(tol=.22,min_support=5,margin=.08)),('robust',dict(tol=.30,min_support=6,margin=.10))]:
            rs=fit(s['frames'],**cfg)
            pred.append(dict(id=s['id'],split=s['split'],variant=name,frames=len(s['frames']),selected=rs))
    # Persist inference before opening anchor coordinates.
    dump(out,pred)
    anchors={k:load(ROOT/f'{k}/anchors.json') for k in ('real13','real15')}
    stats=[];total={}
    for s in pred:
        r={k:v for k,v in s.items() if k!='selected'};r['published']=len(s['selected'])
        ref=anchors.get(s['split'],{}).get(str(s['id']))
        if ref:
            idx=index(s['selected']);r.update(marks=0,correct=0,wrong=0,missing=0)
            for cam,ms in ref.items():
                for f,x,y in ms:
                    r['marks']+=1;p=idx[int(cam)].get(f,[])
                    if any(math.dist((x,y),z)<=15 for z in p):r['correct']+=1
                    elif p:r['wrong']+=1
                    else:r['missing']+=1
            q=total.setdefault(s['variant'],dict(marks=0,correct=0,wrong=0,missing=0,published=0))
            for k in q:q[k]+=r[k]
        else:
            r['positions_near_36_9']=[{'t':q['t'],'xyz':q['source']['xyz']} for q in s['selected'] if abs(q['t']-36.9)<=.5]
        stats.append(r)
    report=dict(total=total,rows=stats,limitations=['Offline, overlapping local windows; not live SWOOSH latency.','Measured stereo candidates only; no fabricated points through gaps.','Previously inspected development anchors; do not promote based only on these tests.','No complete point score or identity verification.'])
    dump(str(out)+'.audit.json',report);print('FLIGHT_FIT '+json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output');a=p.parse_args();main(a.input,a.output)
