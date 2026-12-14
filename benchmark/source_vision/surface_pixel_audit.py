"""Offline diagnostic fits to original paired pixels, no winner labels.
Nominal calibration/clock only; never certify an event or publish a score.
"""
import argparse,gzip,json
from pathlib import Path
import numpy as np
import cv2 as cv
from scipy.optimize import least_squares
from scipy.signal import stft,find_peaks
from scipy.io import wavfile
G=9.81
R=.0325

def ballistic(t,q,mode):
    x,y,vx,vy=q[:4]
    if mode==0:
        z=q[4]+q[5]*t-.5*G*t*t
        contacts=[]
    else:
        t1,speed,e=q[4:7]
        d=t-t1
        z=np.where(d<0,R-speed*d-.5*G*d*d,R+speed*e*d-.5*G*d*d)
        contacts=[t1]
        if mode==2:
            t2=t1+2*speed*e/G
            h=t-t2
            z=np.where(h>=0,R+speed*e*q[7]*h-.5*G*h*h,z)
            contacts.append(t2)
    return np.column_stack((x+vx*t,y+vy*t,z)),contacts

def project(cal,p):
    return cv.projectPoints(np.asarray(p,float),np.array(cal['r']),np.array(cal['t']),np.array(cal['K']),np.array(cal['D']))[0].reshape(-1,2)

def fit(rows,cal,mode,clock_shift=0.):
    origin=rows[0][0];t=np.array([s-origin for s,p in rows]);xyz=np.array([p['xyz'] for s,p in rows])
    # Clock residual is the archived mapped-frame residual, not certified.
    tb=t+np.array([p['clockResidual'] for s,p in rows])+clock_shift
    uv=[np.array([p[k] for s,p in rows]) for k in ('a','b')]
    q0=[*xyz[0,:2],*(xyz[-1,:2]-xyz[0,:2])/max(t[-1],.02)]
    lo=[-1,-1,-45,-45];hi=[11,21,45,45]
    if mode==0:
        starts=[q0+[xyz[0,2],v] for v in [-3,0,3]]
        lo+=[-.5,-45];hi+=[8,45]
    else:
        lo += [float(t[0]-.02),.1,.05];hi += [float(t[-1]),25,1.05]
        starts=[q0+[t1,v,e]+([.5] if mode==2 else []) for t1 in np.linspace(t[0]+.01,t[-1]-.01,5) for v in (1,3,6) for e in (.25,.7)]
        if mode==2:lo+=[.05];hi+=[1.05]
    def residual(q):
        return np.concatenate([(project(c,ballistic(tt,q,mode)[0])-u).ravel() for c,tt,u in zip(cal,(t,tb),uv)])
    best=None
    for q in starts:
        r=least_squares(residual,np.clip(q,np.array(lo)+1e-6,np.array(hi)-1e-6),bounds=(lo,hi),max_nfev=100)
        ss=float(r.fun@r.fun)
        if best is None or ss<best[0]:best=(ss,r.x)
    ss,q=best
    dense=np.linspace(0,t[-1],201);path,contacts=ballistic(dense,q,mode)
    # Check that claimed bounces are inside the observed range and path is above floor.
    physical=bool(np.min(path[:,2])>=R-.035 and all(0<=c<=t[-1] for c in contacts))
    result=dict(mode=mode,n=len(rows),rmsPixel=float(np.sqrt(ss/(2*len(rows)))),bic=float(4*len(rows)*np.log(max(ss/(4*len(rows)),1e-12))+len(q)*np.log(4*len(rows))),physicalWithinWindow=physical,contacts=[origin+c for c in contacts],minZ=float(np.min(path[:,2])),parameters=q.tolist(),confirmed=False)
    if mode==0 and abs(q[3])>1e-6:
        cross=(10-q[1])/q[3];point=ballistic(np.array([cross]),q,0)[0][0]
        if cross>=t[-1] and cross-t[-1]<=.5:
            result['extrapolatedNetPlane']=dict(t=origin+cross,z=float(point[2]),x=float(point[0]),beyondLastObservation=float(cross-t[-1]),observed=False)
    return result

def transients(path,offset):
    hz,x=wavfile.read(path);x=x.astype(float);peak=float(np.max(np.abs(x))) if len(x) else 0.
    if peak==0:return dict(status='silent_or_empty_audio',samples=len(x),peak=peak,events=[])
    x/=max(1.,peak)
    f,t,z=stft(x,hz,nperseg=256,noverlap=192)
    mag=np.abs(z[(f>=500)&(f<=9000)])
    flux=np.maximum(0,np.diff(np.log1p(1000*mag),axis=1)).mean(axis=0)
    med=np.median(flux);mad=np.median(np.abs(flux-med));scale=max(1e-6,1.4826*mad)
    score=(flux-med)/scale
    peaks,_=find_peaks(score,height=6,distance=max(1,round(.045*hz/64)))
    return dict(status='unclassified_audio',samples=len(x),peak=peak,events=[dict(t=float(t[i+1]+offset),robustZ=float(score[i]),kind='unclassified_acoustic_transient') for i in peaks])

def main():
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('audio',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    cal=json.loads((Path(__file__).resolve().parents[2]/'research/padelvic-pilot/calibration.json').read_text())
    windows=[(36,677.06,677.28,675.),(52,1020.38,1020.74,1018.5)]
    rows={i:[] for i,*_ in windows}
    with gzip.open(a.archive/'source-and-virtual.jsonl.gz','rt') as f:
        for l in f:
            r=json.loads(l)
            if r['t']>1020.74:break
            for i,s,e,_ in windows:
                if s<=r['t']<=e:
                    q=(r['modes']['rate-aware'].get('source') or {}).get('p')
                    if q:rows[i].append((r['t'],q))
    out=[]
    for i,s,e,offset in windows:
        fits=[fit(rows[i],cal,m,shift) | {'clockShift':shift} for shift in (-.008,0,.008) for m in ([0,1,2] if i==36 else [0])]
        audio=transients(a.audio/f'audio-{i}.wav',offset)
        q=dict(id=i,sourcePairs=len(rows[i]),fits=fits,audioDiagnostic=audio,scoreEligible=False,confirmed=False)
        out.append(q)
        print(json.dumps(q),flush=True)
    a.output.write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
