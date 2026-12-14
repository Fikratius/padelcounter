"""Independent clock evidence from court-region motion, without ball predictions."""
import json,sys,math
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.signal import correlate
from scipy.ndimage import gaussian_filter1d
from stereo import ROOT,load
from source_clock_track_first import fit_clock
from subframe_peak import refine_peak

def extract(video,cam,out):
    cv.setNumThreads(1)
    c={k:np.asarray(v) for k,v in load(ROOT/'calibration.json')[0 if cam=='panasonic' else 1].items()}
    cap=cv.VideoCapture(str(video));fps=cap.get(cv.CAP_PROP_FPS);total=int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or total!=(219402 if cam=='panasonic' else 263019):raise ValueError('wrong recording')
    h=810 if cam=='panasonic' else 1000
    xx,yy=np.meshgrid(np.linspace(.6,9.4,88),np.linspace(.6,19.4,188))
    xyz=np.stack([xx,yy,np.full_like(xx,.9)],axis=-1)
    uv=cv.projectPoints(xyz.reshape(-1,3),c['r'],c['t'],c['K'],c['D'])[0].reshape(188,88,2).astype(np.float32)/2
    data=[]
    try:
        for mid in range(40,4300,180):
            lo=int((mid-24)*fps);hi=min(total,math.ceil((mid+24)*fps))
            if not cap.set(cv.CAP_PROP_POS_FRAMES,lo) or abs(cap.get(cv.CAP_PROP_POS_FRAMES)-lo)>.1:raise ValueError('seek mismatch')
            ts=[];values=[];prev=None
            for i in range(lo,hi):
                ok,im=cap.read()
                if not ok or abs(cap.get(cv.CAP_PROP_POS_FRAMES)-i-1)>.1 or abs(cap.get(cv.CAP_PROP_POS_MSEC)/1000-i/fps)>.004:raise ValueError('decode mismatch')
                gray=cv.cvtColor(cv.resize(im,(750,h//2),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
                p=cv.remap(gray,uv[:,:,0].copy(),uv[:,:,1].copy(),cv.INTER_LINEAR).astype(np.float32)
                if prev is not None:
                    d=p-prev;d-=np.median(d);d=np.clip(np.abs(d)-2,0,45)
                    values.append([float(np.mean(d[y:y+94,x:x+44]))*fps for y in (0,94) for x in (0,44)])
                    ts.append((i-.5)/fps)
                prev=p
            data.append(dict(t=mid,times=ts,motion=values))
            print('PLAYER_MOTION_WINDOW '+json.dumps(dict(camera=cam,t=mid,frames=len(ts))),flush=True)
    finally:cap.release()
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(camera=cam,windows=data)))

def anchor(a,b):
    mid=a['t'];grid=np.arange(mid-10,mid+10,.02);lag=600
    wide=grid[0]+np.arange(-lag,len(grid)+lag)*.02
    def interp(q,t):
        ts=q['times'];v=np.asarray(q['motion'])
        if t[0]<ts[0] or t[-1]>ts[-1]:return None
        return gaussian_filter1d(np.stack([np.interp(t,ts,v[:,i]) for i in range(4)],axis=1),1.2,axis=0)
    A=interp(a,grid);B=interp(b,wide)
    if A is None or B is None:return dict(t=mid,accepted=False)
    curves=[];w=len(grid)
    for i in range(4):
        x=A[:,i]-A[:,i].mean();y=B[:,i]
        if np.std(x)<.1:continue
        cs=np.r_[0,np.cumsum(y)];ss=np.r_[0,np.cumsum(y*y)]
        den=np.linalg.norm(x)*np.sqrt(np.maximum(0,ss[w:]-ss[:-w]-(cs[w:]-cs[:-w])**2/w))
        curves.append(np.divide(correlate(y,x,mode='valid',method='fft'),den,out=np.zeros_like(den),where=den>1e-8))
    if len(curves)<3:return dict(t=mid,accepted=False)
    score=np.mean(curves,axis=0);k=int(np.argmax(score));mask=np.abs(np.arange(len(score))-k)>10
    margin=float(score[k]-np.max(score[mask]));support=sum(abs(int(np.argmax(q))-k)<=3 and q[k]>=.35 for q in curves)
    accepted=bool(score[k]>=.45 and margin>=.035 and support>=3 and 0<k<len(score)-1)
    correction=refine_peak(score,k) if accepted else None
    offset=(k-lag)*.02
    return dict(t=mid,offset=offset,correlation=float(score[k]),margin=margin,quadrantAgreement=int(support),accepted=accepted,subframeOffset=offset+correction if correction is not None else None,subframeCorrection=correction)

def audit(a,b,out):
    A=load(a)['windows'];B=load(b)['windows']
    if [q['t'] for q in A]!=[q['t'] for q in B]:raise ValueError('window mismatch')
    rows=[anchor(x,y) for x,y in zip(A,B)];clock=fit_clock(rows,tol=.03)
    accepted=[q for q in rows if q.get('accepted')]
    clock['accepted']=bool(clock.get('accepted') and len(accepted)>=8 and accepted[0]['t']<600 and accepted[-1]['t']>3800)
    refined=[dict(q,offset=q.get('subframeOffset'),accepted=q.get('accepted',False) and q.get('subframeOffset') is not None) for q in rows]
    subframe=fit_clock(refined,tol=.03)
    kept=[q for q in refined if q['accepted']]
    subframe['accepted']=bool(subframe.get('accepted') and len(kept)>=8 and kept[0]['t']<600 and kept[-1]['t']>3800)
    report=dict(anchors=rows,model=clock,subframeDiagnosticModel=subframe,clockCertified=False,limitations=['Motion energy on nominal torso-height plane, not identified player trajectories.','20ms grid, +/-12s, sampled windows and holdout.','Advisory only, no automatic clock override.'])
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2));print('PLAYER_CLOCK_AUDIT '+json.dumps(report),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='extract':extract(Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
    else:audit(*map(Path,sys.argv[2:5]))
