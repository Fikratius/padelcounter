"""Independent racket proposals on real Panasonic crops; no target ball in detection."""
import argparse,os,json,gzip,math
from pathlib import Path
import cv2 as cv
import numpy as np
from players import YoloPlayerProposals
from player_far_crop_ab import extra_far,merge
from formation_epoch_audit import shirt
from racket_window_probe import box_distance,iou
from terminal_ray_recovery import records
def run(a):
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
    from ultralytics import YOLO
    det=YoloPlayerProposals(json.loads(a.calibration.read_text())[0],a.weights,'mps')
    model=YOLO(str(a.weights));cls=[int(k) for k,v in model.names.items() if v=='tennis racket']
    wins=[('serve',177.2,178.1),('return',178.8,179.6),('last_hit',194.8,195.8)]
    raw={}
    for r in records(a.archive/'source-and-virtual.jsonl.gz'):
        if r['t']>max(e for _,s,e in wins):break
        if any(s<=r['t']<=e for _,s,e in wins):
            p=(r['modes']['rate-aware'].get('source') or {}).get('p')
            if p:raw[r['frame']]=p
    cap=cv.VideoCapture(str(a.video));fps=cap.get(cv.CAP_PROP_FPS);assert fps==50
    result=[]
    try:
        for ident,s,e in wins:
            rows=[];people=[];start=round(s*fps);cap.set(cv.CAP_PROP_POS_FRAMES,start)
            for n in range(start,round(e*fps)+1):
                assert cap.grab() and abs(cap.get(cv.CAP_PROP_POS_FRAMES)-n-1)<.5
                if (n-start)%2:continue
                ok,im=cap.retrieve();assert ok
                H,W=im.shape[:2];sx=W/1500;sy=H/810;full=cv.resize(im,(1500,810))
                if (n-start)%6==0:
                    people=merge(det.detect(full),extra_far(det,im,full))
                crops=[];meta=[]
                for p in people:
                    x,y,w,h=p['box'];k,_=shirt(full,p['box'])
                    u=max(0,int((x-.9*h)*sx));v=max(0,int((y-.7*h)*sy));U=min(W,int((x+w+.9*h)*sx));V=min(H,int((y+h+.2*h)*sy))
                    if U-u<32 or V-v<32:continue
                    crops.append(im[v:V,u:U]);meta.append((u,v,p,k))
                proposals=[]
                if crops:
                    pred=model.predict(crops,classes=cls,imgsz=640,conf=.15,device='mps',verbose=False)
                    for q,(u,v,p,k) in zip(pred,meta):
                        for b,c in zip(q.boxes.xyxy.cpu().tolist(),q.boxes.conf.cpu().tolist()):
                            box=[(b[0]+u)/sx,(b[1]+v)/sy,(b[2]+u)/sx,(b[3]+v)/sy]
                            proposals.append(dict(box=box,score=c,shirtCue=k,side=p['side'],playerXY=p['xy']))
                keep=[]
                for p in sorted(proposals,key=lambda q:-q['score']):
                    if not any(iou(p['box'],q['box'])>.45 for q in keep):keep.append(p)
                b=raw.get(n)
                for p in keep:
                    if b:p['distancePx']=box_distance(b['a'],p['box'])
                rows.append(dict(t=n/fps,frame=n,ballUV=b['a'] if b else None,rackets=keep,confirmed=False))
            near=[dict(t=r['t'],**p) for r in rows for p in r['rackets'] if p.get('distancePx',1e6)<=4]
            q=dict(id=ident,start=s,end=e,frames=len(rows),proposalFrames=sum(bool(r['rackets']) for r in rows),ballFrames=sum(r['ballUV'] is not None for r in rows),near=near,rows=rows,confirmed=False,scoreEligible=False)
            result.append(q);print(json.dumps({k:v for k,v in q.items() if k!='rows'}),flush=True)
    finally:cap.release()
    a.out.write_text(json.dumps(dict(windows=result,limitations=['Generic tennis-racket detector on padel player crops.','Player boxes refreshed at 8.33Hz, reused up to 80ms.','Bounding-box proximity cannot prove head contact or player ownership.','Original source camera, not actual SWOOSH.']),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('video','weights','calibration','archive','out'):p.add_argument(k,type=Path)
    run(p.parse_args())
