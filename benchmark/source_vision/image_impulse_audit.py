"""Test whether a 3D impulse is independently visible in both original images.
A fitted discontinuity is not necessarily a racket hit.
"""
import argparse,gzip,json
from pathlib import Path
import numpy as np

def compare(t,uv,anchor,noise=.75):
    t=np.asarray(t,float);uv=np.asarray(uv,float);d=t-anchor
    if len(t)<7 or sum(d<0)<3 or sum(d>0)<3:return dict(status='insufficient_two_sided_samples',n=len(t))
    A=np.column_stack([np.ones(len(t)),d,d*d]);B=np.column_stack([A,np.maximum(d,0)])
    fit=lambda X:np.linalg.lstsq(X,uv,rcond=None)[0]
    a,b=fit(A),fit(B);r0=A@a-uv;r1=B@b-uv
    s0=float(np.sum(r0*r0));s1=float(np.sum(r1*r1))
    gain=(s0-s1)/noise**2-2*np.log(2*len(t))
    return dict(status='conditional_kink' if gain>5 and np.max(np.linalg.norm(r1,axis=1))<=5.5 else 'no_supported_kink',n=len(t),smoothRms=float(np.sqrt(s0/len(t))),kinkRms=float(np.sqrt(s1/len(t))),penalizedGain=float(gain),velocityJump=float(np.linalg.norm(b[3])))

def main():
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    anchors=[(36,677.26),(52,1020.46),(52,1020.64)]
    rows=[]
    with gzip.open(a.archive/'source-and-virtual.jsonl.gz','rt') as f:
        for l in f:
            r=json.loads(l)
            if r['t']>1021.4:break
            if any(abs(r['t']-t)<=.24 for _,t in anchors):
                p=(r['modes']['rate-aware'].get('source') or {}).get('p')
                if p:rows.append((r['t'],p))
    out=[]
    for i,t in anchors:
        q=[(s,p) for s,p in rows if abs(s-t)<=.24]
        d=dict(id=i,t=t,sourcePairs=len(q),confirmed=False)
        for k,name in [('a','panasonic'),('b','gopro')]:
            # Use original frame clocks; center GoPro at the interpolated corresponding time.
            times=np.array([p['frame']/50 if k=='a' else p['gopro_frame']/59.94 for s,p in q])
            if len(q):
                c=float(np.interp(t,[s for s,p in q],times))
                d[name]=compare(times,[p[k] for s,p in q],c)
            else:d[name]=dict(status='insufficient_two_sided_samples',n=0)
        out.append(d);print(json.dumps(d))
    a.out.write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
