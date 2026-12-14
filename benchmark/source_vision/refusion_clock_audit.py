"""Experimental relative-clock diagnostic using selected 2D tracks.
Interpolated pixels are used only for the timing residual, never published
as measured observations. Calibration/association uncertainty is retained.
"""
import argparse,json
from pathlib import Path
import numpy as np
from stereo import load,rays
from terminal_ray_recovery import records
from recalibrated_track_refusion import arrays

def epipolar_gap(u,v,w):
    n=np.cross(u,v)
    return abs(n@w)/np.maximum(np.linalg.norm(n,axis=1),1e-8)

def run(a):
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(a.calibration)]
    clock=load(a.archive/'source-manifest.json')['clock']
    ta,ua,u,va,ia=arrays(list(records(a.a)),cal[0]);tb,ub,v,vb,ib=arrays(list(records(a.b)),cal[1])
    target=ta+clock['offset']+clock['drift']*(ta-clock['center'])
    shifts=np.arange(-.030,.0301,.002)
    windows=[];w=cal[0]['C']-cal[1]['C']
    for k,mid in enumerate(range(90,4300,180)):
        ii=np.flatnonzero(va&(abs(ta-mid)<=12))
        if not len(ii):continue
        targets=target[ii]
        L=np.searchsorted(tb,targets+shifts[0])-1
        H=np.searchsorted(tb,targets+shifts[-1])
        safe=(L>=0)&(H<len(tb));ii=ii[safe];L=L[safe];H=H[safe]
        # Fixed evidence set for the entire scan: no selecting a different
        # track for a different clock hypothesis.
        ok=np.array([vb[l:h+1].all() and (ib[l:h+1]==ib[l]).all() and np.linalg.norm(ub[h]-ub[l])>=4 for l,h in zip(L,H)])
        ii=ii[ok]
        if len(ii)<40:continue
        def gaps(shift):
            tt=target[ii]+shift;j=np.searchsorted(tb,tt);j=np.clip(j,1,len(tb)-1)
            alpha=(tt-tb[j-1])/(tb[j]-tb[j-1])
            uv=ub[j-1]*(1-alpha[:,None])+ub[j]*alpha[:,None]
            return epipolar_gap(u[ii],rays(cal[1],uv),w)
        base=gaps(0)
        # Broad fixed geometric gate at baseline (0.25m) retains the same
        # observations for all candidate shifts. Not an independent identity.
        good=base<.25
        if good.sum()<40:continue
        curve=[float(np.median(gaps(s)[good])) for s in shifts]
        opt=int(np.argmin(curve))
        windows.append(dict(mid=mid,split='train' if k%2==0 else 'holdout',count=int(good.sum()),bestShift=float(shifts[opt]),curve=curve,edge=opt in (0,len(shifts)-1)))
    train=[q for q in windows if q['split']=='train'];test=[q for q in windows if q['split']=='holdout']
    if not train or not test:raise ValueError('insufficient clock evidence')
    # One global adjustment, selected on train only, no fitting on holdout.
    tr=np.mean([q['curve'] for q in train],axis=0);te=np.mean([q['curve'] for q in test],axis=0)
    z=int(np.argmin(abs(shifts)));best=int(np.argmin(tr))
    report=dict(shifts=shifts.tolist(),windows=windows,proposedShift=float(shifts[best]),trainBaseline=float(tr[z]),trainProposed=float(tr[best]),holdoutBaseline=float(te[z]),holdoutProposed=float(te[best]),trainWindows=len(train),holdoutWindows=len(test),clockCertified=False,limitations=['Selected tracks and approximate source calibration; epipolar fit is not synchronization truth.','Same-camera interpolated pixels used only for diagnostic clock objective.','No automatic clock override.'])
    a.out.write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ('windows','shifts')}));print('WINDOWS',[(q['mid'],q['count'],q['bestShift'],q['edge']) for q in windows])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','calibration','a','b','out'):p.add_argument(k,type=Path)
    run(p.parse_args())
