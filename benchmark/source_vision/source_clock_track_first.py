"""Research clock alignment and independent-track-first reconstruction.
No outcome labels enter fitting. Unaccepted clocks never release fused tracks.
Audio and optical candidates are advisory; no physical synchronization certificate.
"""
import gzip,json,math,sys
from pathlib import Path
import numpy as np
from scipy.signal import correlate
from stereo import ROOT,load,rays
from mono_tracks import generate,predict
from mono_identity import chain
from mono_stereo import joint_fit,assemble
from continuous_track import surface_contacts

def audio_curve(a,b,mid,hz=100,window=30,maxlag=12):
    w=round(window*hz);lag=round(maxlag*hz);s=round(mid*hz)-w//2;e=s+w
    if s-lag<0 or e+lag>min(len(a),len(b)):return None
    aa=np.log1p(np.maximum(a,0));bb=np.log1p(np.maximum(b,0))
    # Normalize each local window. RMS envelope and transient envelope
    # are related evidence, so require agreement rather than add confidence.
    curves=[]
    for A,B in [(aa,bb),(np.maximum(0,np.diff(aa,prepend=aa[0])),np.maximum(0,np.diff(bb,prepend=bb[0])))]:
        x=A[s:e].copy();x-=x.mean();y=B[s-lag:e+lag]
        cs=np.r_[0,np.cumsum(y)];ss=np.r_[0,np.cumsum(y*y)]
        var=np.maximum(0,ss[w:]-ss[:-w]-(cs[w:]-cs[:-w])**2/w)
        den=np.linalg.norm(x)*np.sqrt(var)
        q=np.divide(correlate(y,x,mode='valid',method='fft'),den,out=np.zeros_like(den),where=den>1e-8)
        curves.append(q)
    peaks=[int(np.argmax(q)) for q in curves]
    k=peaks[1];q=curves[1];mask=np.abs(np.arange(len(q))-k)>5
    runner=float(np.max(q[mask]));margin=float(q[k]-runner)
    accepted=abs(peaks[0]-k)<=3 and q[k]>=.35 and curves[0][peaks[0]]>=.35 and margin>=.035 and 0<k<len(q)-1
    return dict(t=mid,offset=(k-lag)/hz,rmsOffset=(peaks[0]-lag)/hz,correlation=float(q[k]),rmsCorrelation=float(curves[0][peaks[0]]),margin=margin,accepted=bool(accepted))

def fit_clock(rows,*,tol=.025):
    # Fixed interleaved holdout; fit only training anchors. An affine model
    # is deliberately rejected if held-out anchors fail or coverage is short.
    train=[q for i,q in enumerate(rows) if i%2==0 and q.get('accepted')]
    test=[q for i,q in enumerate(rows) if i%2==1 and q.get('accepted')]
    out=dict(accepted=False,train=len(train),holdout=len(test),clockCertified=False)
    if len(train)<3 or len(test)<2:return out
    t=np.array([q['t'] for q in train]);y=np.array([q['offset'] for q in train])
    center=float(np.median(t));pairs=[(y[j]-y[i])/(t[j]-t[i]) for i in range(len(t)) for j in range(i+1,len(t)) if abs(t[j]-t[i])>=60]
    if not pairs:return out
    drift=float(np.median(pairs));intercept=float(np.median(y-drift*(t-center)))
    inliers=np.abs(y-(intercept+drift*(t-center)))<=tol
    if inliers.sum()<3 or inliers.mean()<.75:return out
    X=np.c_[np.ones(inliers.sum()),t[inliers]-center];intercept,drift=np.linalg.lstsq(X,y[inliers],rcond=None)[0]
    errs=[abs(q['offset']-(intercept+drift*(q['t']-center))) for q in test]
    out.update(center=center,offset=float(intercept),drift=float(drift),holdoutErrors=errs,trainInliers=int(inliers.sum()),span=float(np.ptp(t[inliers])))
    out['accepted']=bool(max(errs)<=tol and abs(drift)<=.001 and out['span']>=600)
    return out

def at(clock,t):return clock['offset']+clock['drift']*(t-clock['center']) if clock.get('accepted') else None

def read_windows(path,windows):
    out=[[] for _ in windows];j=0;last=-1
    with gzip.open(path,'rt') as f:
        for line in f:
            q=json.loads(line);t=q['t']
            if q['frame']!=last+1:raise ValueError('bad frame clock')
            last=q['frame']
            while j<len(windows) and t>windows[j][1]+1e-8:j+=1
            if j==len(windows):break
            if t>=windows[j][0]-1e-8:out[j].append(dict(t=t,frame=last,candidates=q['ball']))
    return out

def shortlist(A,B,cal,off,cap=18):
    # Cheap epipolar screen of independent local image models. Predictions
    # only rank pairs, all accepted fits use actual pixels and capture clocks.
    picked=[]
    for a in A:
        for b in B:
            lo=max(a['start'],b['start']-off);hi=min(a['end'],b['end']-off)
            if hi-lo<.105:continue
            picked.append((a,b,lo,hi))
    if not picked:return []
    ts=np.array([np.linspace(lo,hi,3) for _,_,lo,hi in picked])
    aa=np.array([predict(np.asarray(a['coef']),tt,a['center']) for (a,b,lo,hi),tt in zip(picked,ts)])
    bb=np.array([predict(np.asarray(b['coef']),tt+off,b['center']) for (a,b,lo,hi),tt in zip(picked,ts)])
    ra=rays(cal[0],aa.reshape(-1,2)).reshape(-1,3,3);rb=rays(cal[1],bb.reshape(-1,2)).reshape(-1,3,3)
    cross=np.cross(ra,rb);den=np.linalg.norm(cross,axis=2)
    sep=np.abs(cross@(cal[0]['C']-cal[1]['C']))/np.maximum(den,1e-9)
    score=np.median(sep,axis=1)+.4*np.max(sep,axis=1)
    order=np.argsort(score);out=[];seen=set()
    for i in order:
        if np.min(den[i])<.012 or np.max(sep[i])>.45 or np.median(sep[i])>.22:continue
        a,b,_,_=picked[i]
        # Distinct tracks, not hundreds of overlapping duplicates.
        k=(a['id'],b['id'])
        if k in seen:continue
        seen.add(k);out.append((a,b))
        if len(out)>=cap:break
    return out

def evaluate(A,B,cal,off,cap=18):
    hs=[]
    for a,b in shortlist(A,B,cal,off,cap):
        h=joint_fit(a,b,cal,off,threshold=3.5)
        if h:hs.append(h)
    # Distinct measured A frames; same-frame alternatives cannot inflate score.
    best={}
    for h in hs:
        for o in h['observations']:
            k=o['frame'];quality=max(0,1-h['reprojectionMean']/5)
            best[k]=max(best.get(k,0),quality)
    return float(sum(best.values())),hs

def scan(A,B,cal,center=0,radius=.24):
    offsets=np.round(center+np.arange(-round(radius/.02),round(radius/.02)+1)*.02,6)
    curve=[]
    for off in offsets:
        q,hs=evaluate(A,B,cal,float(off));curve.append(dict(offset=float(off),score=q,hypotheses=len(hs)))
    ranked=sorted(curve,key=lambda q:-q['score']);top=ranked[0];second=next((q for q in ranked[1:] if abs(q['offset']-top['offset'])>=.039),ranked[-1])
    accepted=top['score']>=5 and top['score']>=second['score']*1.25 and top['offset'] not in (float(offsets[0]),float(offsets[-1]))
    return dict(offset=top['offset'],score=top['score'],runner=second['score'],accepted=bool(accepted),curve=curve)

def run(ad,bd,out):
    out.mkdir(parents=True,exist_ok=True)
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(ROOT/'calibration.json')]
    audio=[];ap=ad/'panasonic-audio.npz';bp=bd/'gopro-audio.npz'
    if ap.exists() and bp.exists():
        with np.load(ap) as a,np.load(bp) as b:
            for t in range(40,4300,180):
                q=audio_curve(a['rms'],b['rms'],t)
                if q:audio.append(q)
    ac=fit_clock(audio)
    print('CLOCK_AUDIO '+json.dumps(dict(anchors=audio,model=ac)),flush=True)
    starts=[10+350*i for i in range(12)]
    centers=[at(ac,t) or 0 for t in starts]
    aw=[(t,t+1.2) for t in starts];bw=[(t+d-.32,t+d+1.52) for t,d in zip(starts,centers)]
    ar=read_windows(ad/'panasonic-ball.jsonl.gz',aw);br=read_windows(bd/'gopro-ball.jsonl.gz',bw)
    banks=[];visual=[]
    for t,d,a,b in zip(starts,centers,ar,br):
        A=generate(a,budget=10);B=generate(b,budget=10)
        ca,cb=chain(A),chain(B)
        s=scan(A,B,cal,d,.24)
        row=dict(t=t+.6,**s,trackletsA=len(A),trackletsB=len(B),longestA=max((len(q['observations']) for q in ca['chains']),default=0),longestB=max((len(q['observations']) for q in cb['chains']),default=0))
        visual.append(row);banks.append((A,B,ca,cb))
        print('CLOCK_VISUAL_WINDOW '+json.dumps({k:v for k,v in row.items() if k!='curve'}),flush=True)
    vc=fit_clock(visual,tol=.03)
    # Do not silently substitute zero or a locally maximized offset. Audio
    # alone is a proposed clock; require independent visual consistency.
    if ac.get('accepted') and vc.get('accepted') and max(abs(at(ac,t)-at(vc,t)) for t in starts)<=.035:
        chosen={**ac,'source':'audio_visual_agreement'}
    elif vc.get('accepted') and not ac.get('accepted'):
        chosen={**vc,'source':'visual_holdout_only'}
    else:chosen=dict(accepted=False,source='unresolved',clockCertified=False)
    rows=[];tracksOut=[]
    for t,(A,B,ca,cb),v in zip(starts,banks,visual):
        d=at(chosen,t+.6)
        if d is None:rows.append(dict(t=t,status='clock_unresolved',published=0));continue
        score,hs=evaluate(A,B,cal,d,cap=96)
        for h in hs:h['chainPair']=[ca['mapping'][h['monoA']],cb['mapping'][h['monoB']]]
        tracks,amb=assemble(hs,require_chain=True)
        for i,tr in enumerate(tracks):tr['id']=f'window-{t}-{i}';[o.update(trackId=tr['id']) for o in tr['observations']]
        tracksOut.extend(tracks)
        rows.append(dict(t=t,status='advisory',offset=d,score=score,tracks=len(tracks),published=sum(len(q['observations']) for q in tracks),longest=max((len(q['observations']) for q in tracks),default=0),ambiguous=amb,contacts=surface_contacts(tracks)))
    report=dict(audio=audio,audioModel=ac,visual=visual,visualModel=vc,chosen=chosen,fusion=rows,clockCertified=False,confirmedPoints=0,score=None,limitations=['12 fixed 1.2s windows, not full match independent tracking. Visual search within +/-240ms of audio model or nominal zero; offsets outside this range unresolved.','Clock fit validates interleaved accepted windows only; unaccepted windows are not certified. Visual tracklets and audio are not independent ball identity proof.','Stereo published only when an advisory clock passes held-out checks. No inferred positions become observations; no score.'])
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    (out/'tracks.json').write_text(json.dumps(tracksOut,allow_nan=False))
    print('SOURCE_CLOCK_TRACK_FIRST '+json.dumps(report,allow_nan=False),flush=True)
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
