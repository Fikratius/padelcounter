"""New native-resolution Panasonic motion proposals, paired against existing
GoPro selected image tracks. Offline diagnostic; not real SWOOSH images."""
import argparse,bisect,json,math
from collections import Counter
from pathlib import Path
import cv2 as cv
import numpy as np
from stereo import ROOT,load,pair
from terminal_ray_recovery import records
from source_clock_track_first import at
from joint_neural_lag_ab import inverse
from direct_pair_beam import beam
from first_point_pair_filter import grade

def candidates(prev,im,nxt):
    h,w=im.shape[:2];sx=1500/w;sy=810/h
    hsv=cv.cvtColor(im,cv.COLOR_BGR2HSV)
    color=cv.inRange(hsv,(19,40,90),(95,255,255))
    bright=cv.inRange(hsv,(0,0,155),(179,110,255))
    local=cv.morphologyEx(hsv[:,:,2],cv.MORPH_TOPHAT,cv.getStructuringElement(cv.MORPH_ELLIPSE,(17,17)))
    color=cv.bitwise_or(color,cv.bitwise_and(bright,cv.inRange(local,20,255)))
    def diff(a):
        b=cv.absdiff(a,im);x,y,z=cv.split(b);return cv.max(cv.max(x,y),z)
    motion=cv.min(diff(prev),diff(nxt))
    mask=cv.bitwise_and(color,cv.inRange(motion,12,255))
    roi=np.zeros_like(mask);cv.fillConvexPoly(roi,np.int32([(int(.30*w),0),(int(.70*w),0),(w-1,h-1),(0,h-1)]),255)
    mask&=roi
    results=[]
    for cnt in cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
        x,y,a,b=cv.boundingRect(cnt)
        if a*b<4 or a*b>1100 or max(a,b)>45 or not .2<=a/b<=5:continue
        yy,xx=np.where(mask[y:y+b,x:x+a]>0)
        if len(xx)<3:continue
        v=hsv[y+yy,x+xx]
        q=.45*np.mean((v[:,0]>=19)&(v[:,0]<=95)&(v[:,1]>=40))+.35*min(1,float(motion[y+yy,x+xx].mean())/55)+.20*min(1,len(xx)/35)
        results.append((float(q),[float((x+xx.mean()+.5)*sx-.5),float((y+yy.mean()+.5)*sy-.5),len(xx)*sx*sy]))
    tiles={}
    for q,p in sorted(results,reverse=True):
        tiles.setdefault((int(p[0]/250),int(p[1]/202.5)),[]).append((q,p))
    keep=[]
    for i in range(12):
        keep.extend(sorted([v[i] for v in tiles.values() if len(v)>i],reverse=True))
        if len(keep)>=96:break
    return keep[:96]

def main(a):
    wins=[(1,12.5,15),(2,35.8,37.7),(3,56.8,59.6),(5,71,74),(12,194.8,197),(20,355.4,357.6),(52,1019.6,1021.7)]
    cv.setNumThreads(2)
    clock=load(a.archive/'source-manifest.json')['clock']
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(a.calibration)]
    inside=lambda t:any(s-.1<=t<=e+.1 for _,s,e in wins)
    B=[]
    for r in records(a.gopro):
        if r['t']>1022.2:break
        if inside(inverse(r['t'],clock)):B.append(r)
    bt=[inverse(r['t'],clock) for r in B]
    raw={}
    for r in records(a.rawa):
        if r['t']>1022:break
        if inside(r['t']):raw[r['frame']]=r
    base={}
    for r in records(a.archive/'source-and-virtual.jsonl.gz'):
        if r['t']>1022:break
        p=(r['modes']['rate-aware'].get('source') or {}).get('p')
        if inside(r['t']) and p:base[r['frame']]=p
    cap=cv.VideoCapture(str(a.video));assert cap.get(cv.CAP_PROP_FPS)==50
    result=[]
    try:
        for ident,s,e in wins:
            rows=[];native={};c=Counter()
            start=round(s*50);end=round(e*50)
            cap.set(cv.CAP_PROP_POS_FRAMES,start-1);cache=[]
            for n in range(start-1,end+2):
                ok,im=cap.read();assert ok and abs(cap.get(cv.CAP_PROP_POS_FRAMES)-n-1)<.1
                cache.append(im)
                if len(cache)<3:continue
                fr=n-1;t=fr/50;cs=candidates(*cache);cache.pop(0)
                native[fr]=[p for _,p in cs]
                c['frames']+=1;c['nativeProposals']+=len(cs)
                old=raw.get(fr,{}).get('ball',[])
                c['novelProposals']+=sum(not any(math.dist(p[:2],x[:2])<=1.5 for x in old) for _,p in cs)
                j=bisect.bisect_left(bt,t);js=[k for k in (j-1,j) if 0<=k<len(bt)]
                if not js:continue
                k=min(js,key=lambda k:abs(bt[k]-t));b=B[k];dt=bt[k]-t
                if abs(dt)>.010 or len(b['ball'])!=1:rows.append((t,[]));continue
                c['goproSelectedFrames']+=1
                # No model-predicted pixels. Pair the independently extracted
                # image proposals with GoPro's archived selected image point.
                ps=pair([p for _,p in cs],b['ball'],cal,fr,b['frame'],dt)
                by={tuple(p[:2]):(i,q,p) for i,(q,p) in enumerate(cs)}
                for p in ps:
                    i,q,_=by[tuple(p['a'])]
                    p.update(rawIndices=[i,b.get('sourceIndex',0)],neuralCue=(q-.45)*2,readyAt=max(n/50,inverse(b['readyAt'],clock)),nativeResolutionProposal=True,identityCertified=False,calibrationCertified=False)
                # Keep only proposals with a distinct native pixel and a
                # physical ray pair; prior archive anchors enter separately.
                ps=[p for p in ps if p['sep']<=.10]
                if fr in base:
                    p=dict(base[fr],rawIndices=[-1,-1],neuralCue=1.0,sep=base[fr]['sep'])
                    ps=[p] # conservative: do not replace archive positions
                else:
                    ps=sorted(ps,key=lambda p:-p['neuralCue']+4*p['sep'])[:24]
                c['pairProposals']+=len(ps);rows.append((t,ps))
            selected,fragments=beam(rows,width=24);other,_=beam(rows,width=48)
            # Diagnostic only, offline full-window readiness. Require two
            # searches agree and an existing measured anchor within fragment.
            keep=[]
            for f in fragments:
                if sum(p['frame'] in base for p in f)<2:continue
                for p in f:
                    q=other.get(p['frame'])
                    if p['frame'] in base or not q or p['rawIndices']!=q['rawIndices']:continue
                    keep.append(dict(p,readyAt=max(e+.05,p['readyAt']),scoreEligible=False))
            c['newAgreementPairs']=len(keep)
            report=dict(id=ident,start=s,end=e,counts=dict(c),nativeCandidates=native,paths=keep)
            result.append(report)
            print(ident,dict(c),flush=True)
    finally:cap.release()
    # Read historical pixel coordinates only after detection and pairing.
    refs={}
    for name in ['real13/anchors.json','real15/anchors.json']:
        refs.update(load(ROOT/name))
    for w in result:
        mark=refs.get(str(w['id']))
        if not mark:continue
        q=Counter();n=Counter()
        for fr,x,y in mark['1']:
            if not w['start']<=fr/50<=w['end']:continue
            for counts,bank in [(q,raw.get(fr,{}).get('ball',[])),(n,w['nativeCandidates'].get(fr,[]))]:
                counts['marked']+=1;counts['within5']+=any(math.dist(p[:2],(x,y))<=5 for p in bank);counts['within15']+=any(math.dist(p[:2],(x,y))<=15 for p in bank)
        w['pixelAvailability']={'archived':dict(q),'native':dict(n)}
        old={k:p for k,p in base.items() if w['start']<=k/50<=w['end']}
        w['baselineMarks']=grade(old,mark);w['addedMarks']=grade({**old,**{p['frame']:p for p in w['paths']}},mark)
        print(w['id'],'grade',w['pixelAvailability'],w['baselineMarks'],w['addedMarks'],flush=True)
    a.out.write_text(json.dumps(dict(windows=result,scoreEligible=False,limitations=['Actual native Panasonic pixels; no new GoPro decode.','Nominated evaluation windows, full-window beam selection is offline.','Color/contrast/motion proposals and archived GoPro track, not a learned identity or sensor proof.','Reference pixels only evaluated after selection.']),separators=(',',':')))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('video','archive','calibration','rawa','gopro','out'):p.add_argument(k,type=Path)
    main(p.parse_args())
