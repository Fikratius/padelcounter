"""Extra high-resolution far-half crop, experimental on original Panasonic.
Does not infer missing players or assume a fixed number of detections."""
import argparse,gzip,json,os
from pathlib import Path
import cv2 as cv
import numpy as np
from players import YoloPlayerProposals
from player_tracklets import PlayerTracklets

def iou(a,b):
    x,y,w,h=a;u,v,k,l=b
    i=max(0,min(x+w,u+k)-max(x,u))*max(0,min(y+h,v+l)-max(y,v))
    return i/max(1e-8,w*h+k*l-i)
def merge(base,extra):
    out=list(base)
    for p in sorted(extra,key=lambda q:-q['score']):
        if any(iou(p['box'],q['box'])>.25 or np.linalg.norm(np.asarray(p['xy'])-q['xy'])<.40 for q in out):continue
        out.append(p)
    return out
def extra_far(det,im,full):
    H,W=im.shape[:2];sx=W/1500;sy=H/810
    x0,y0,x1,y1=380,100,1120,445
    ox,oy=int(x0*sx),int(y0*sy)
    crop=im[oy:int(y1*sy),ox:int(x1*sx)]
    r=det.model.predict(crop,device=det.device,classes=[0],imgsz=960,conf=.25,verbose=False)[0]
    out=[]
    for (a,b,c,d),score in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.conf.cpu().tolist()):
        x,y,x2,y2=(a+ox)/sx,(b+oy)/sy,(c+ox)/sx,(d+oy)/sy
        w,h=x2-x,y2-y;xy=det.position(x+w/2,y2-2)
        if xy is None or xy[1]<=10.15:continue
        roi=full[max(0,int(y+h*.18)):min(810,int(y+h*.52)),max(0,int(x+w*.24)):min(1500,int(x+w*.76))]
        if roi.size<30:continue
        hist=cv.calcHist([cv.cvtColor(roi,cv.COLOR_BGR2HSV)],[0,1,2],None,[8,3,3],[0,180,0,256,0,256]).ravel()
        if hist.sum()<=0:continue
        out.append(dict(side=1,xy=xy,appearance=np.sqrt(hist/hist.sum()).tolist(),box=[x,y,w,h],score=score,source='yolo_far_crop_unvalidated'))
    return out
def run(a):
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
    det=YoloPlayerProposals(json.loads(a.calibration.read_text())[0],a.weights,'mps')
    cap=cv.VideoCapture(str(a.video));fps=cap.get(cv.CAP_PROP_FPS);assert fps==50
    a.out.mkdir(parents=True,exist_ok=True);summary=[]
    try:
        for ident,s,e in a.window:
            s,e=float(s),float(e);start=round(s*fps);end=round(e*fps)
            assert cap.set(cv.CAP_PROP_POS_FRAMES,start)
            tracker=PlayerTracklets();rows=[];counts=dict(baseTwo=0,cropTwo=0,baseFarTwo=0,cropFarTwo=0,extraDetections=0,overFour=0)
            for i in range(start,end+1):
                assert cap.grab() and abs(cap.get(cv.CAP_PROP_POS_FRAMES)-i-1)<.5
                if (i-start)%10:continue
                ok,im=cap.retrieve();assert ok
                full=cv.resize(im,(1500,810));base=det.detect(full);q=merge(base,extra_far(det,im,full))
                counts['baseTwo']+=len(base)==4 and sum(p['side']==1 for p in base)==2
                counts['cropTwo']+=len(q)==4 and sum(p['side']==1 for p in q)==2
                counts['baseFarTwo']+=sum(p['side']==1 for p in base)==2
                counts['cropFarTwo']+=sum(p['side']==1 for p in q)==2
                counts['extraDetections']+=len(q)-len(base);counts['overFour']+=len(q)>4
                rows.append(dict(frame=i,t=i/fps,players=tracker.step(i/fps,q)))
            with gzip.open(a.out/f'players-{ident}.jsonl.gz','wt') as f:
                for r in rows:f.write(json.dumps(r,allow_nan=False)+'\n')
            q=dict(id=ident,start=s,end=e,samples=len(rows),**counts)
            summary.append(q);print(json.dumps(q),flush=True)
    finally:cap.release()
    (a.out/'report.json').write_text(json.dumps(dict(windows=summary,identityCertified=False,scoreEligible=False),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('video','weights','calibration','out'):p.add_argument(k,type=Path)
    p.add_argument('--window',nargs=3,action='append',required=True);run(p.parse_args())
