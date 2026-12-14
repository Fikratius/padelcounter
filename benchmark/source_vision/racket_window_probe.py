"""Independent generic COCO racket proposals on native-resolution player crops.
The detector sees pixels and player ROIs, not the ball track or winner label.
A box is not a measured racket-head segment or a verified contact.
"""
import argparse,gzip,json,os,math
from pathlib import Path
import cv2 as cv
import numpy as np

def load(p):
    with gzip.open(p,'rt') as f:return list(map(json.loads,f))

def box_distance(uv,b):
    x,y=uv;a,c,d,e=b
    return math.hypot(max(a-x,0,x-d),max(c-y,0,y-e))

def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union>0 else 0.

def run(video,weights,players,archive,out,hz=25):
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
    from ultralytics import YOLO
    model=YOLO(str(weights));cls=[int(k) for k,v in model.names.items() if v=='tennis racket']
    if len(cls)!=1:raise ValueError('racket class not available')
    cap=cv.VideoCapture(str(video));fps=cap.get(cv.CAP_PROP_FPS)
    if not cap.isOpened():raise ValueError('video unavailable')
    stride=max(1,round(fps/hz));out.mkdir(parents=True,exist_ok=True)
    windows=[(36,675.,678.4),(52,1018.5,1021.4)]
    raw={};start=min(s for _,s,e in windows);end=max(e for _,s,e in windows)
    with gzip.open(archive/'source-and-virtual.jsonl.gz','rt') as f:
        for l in f:
            r=json.loads(l)
            if r['t']>end:break
            if r['t']>=start and any(s<=r['t']<=e for _,s,e in windows):
                p=(r['modes']['rate-aware'].get('source') or {}).get('p')
                if p:raw[r['frame']]=p
    reports=[]
    try:
        for ident,s,e in windows:
            people=load(players/f'players-{ident}.jsonl.gz');begin=round(s*fps);stop=round(e*fps)
            if not cap.set(cv.CAP_PROP_POS_FRAMES,begin):raise ValueError('seek failed')
            rows=[];crop_count=0
            for n in range(begin,stop+1):
                if not cap.grab():raise ValueError('decode failed')
                if abs(cap.get(cv.CAP_PROP_POS_FRAMES)-(n+1))>.5:raise ValueError('frame index mismatch')
                if (n-begin)%stride:continue
                ok,img=cap.retrieve()
                if not ok:raise ValueError('decode failed')
                H,W=img.shape[:2];sx=W/1500;sy=H/810
                pr=min(people,key=lambda r:abs(r['t']-n/fps));crops=[];meta=[]
                if abs(pr['t']-n/fps)<=.11:
                    for p in pr['players']:
                        x,y,w,h=p['box'];a=max(0,int((x-.9*h)*sx));b=max(0,int((y-.7*h)*sy));d=min(W,int((x+w+.9*h)*sx));e2=min(H,int((y+h+.2*h)*sy))
                        if d-a<32 or e2-b<32:continue
                        crops.append(img[b:e2,a:d]);meta.append((a,b,p.get('persistentId'),p['side']))
                proposals=[]
                if crops:
                    crop_count+=len(crops)
                    # No location filter involving the ball.
                    pred=model.predict(crops,classes=cls,imgsz=640,conf=.15,device='mps',verbose=False)
                    for q,(a,b,ident2,side) in zip(pred,meta):
                        for bb,conf in zip(q.boxes.xyxy.cpu().tolist(),q.boxes.conf.cpu().tolist()):
                            box=[(bb[0]+a)/sx,(bb[1]+b)/sy,(bb[2]+a)/sx,(bb[3]+b)/sy]
                            proposals.append(dict(box=box,score=conf,roiPlayerId=ident2,roiSide=side))
                keep=[]
                for p in sorted(proposals,key=lambda x:-x['score']):
                    if not any(iou(p['box'],q['box'])>.45 for q in keep):keep.append(p)
                pair=raw.get(n)
                # Compare only after independent pixel detector has finished.
                if pair:
                    for p in keep:p['ballBoxDistance']=box_distance(pair['a'],p['box'])
                rows.append(dict(frame=n,t=n/fps,ballUV=pair['a'] if pair else None,rackets=keep,confirmed=False))
            with gzip.open(out/f'rackets-{ident}.jsonl.gz','wt') as f:
                for r in rows:f.write(json.dumps(r,allow_nan=False)+'\n')
            q=dict(id=ident,frames=len(rows),crops=crop_count,proposalFrames=sum(bool(r['rackets']) for r in rows),proposals=sum(len(r['rackets']) for r in rows),pairedBallFrames=sum(r['ballUV'] is not None for r in rows),nearBallFrames=sum(any(p.get('ballBoxDistance',1e6)<=4 for p in r['rackets']) for r in rows),confirmedContacts=0)
            reports.append(q);print('RACKET_WINDOW',json.dumps(q),flush=True)
    finally:cap.release()
    (out/'report.json').write_text(json.dumps(dict(model='YOLOv8n COCO tennis racket proxy',sampleHz=fps/stride,windows=reports,certified=False,scoreEligible=False),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('video','weights','players','archive','out'):p.add_argument(k,type=Path)
    p.add_argument('--hz',type=float,default=25);a=p.parse_args();run(a.video,a.weights,a.players,a.archive,a.out,a.hz)
