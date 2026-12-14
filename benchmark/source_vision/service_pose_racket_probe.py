"""Independent image detections: pose and generic racket on player crops.
No ball-conditioned detections; no 3D joints from a monocular image."""
import argparse,os,json,gzip,math,bisect
from pathlib import Path
import cv2 as cv
import numpy as np
from racket_window_probe import box_distance,iou
from terminal_ray_recovery import records

WINDOWS=[('prep',61.2,62.2,-1),('serve_64',63.5,64.7,-1),('departure_66',66.4,67.4,-1),('departure_100',100.1,101.1,-1),('serve_177',177.2,178.2,1)]
def run(a):
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
    from ultralytics import YOLO
    pose=YOLO(str(a.pose));racket=YOLO(str(a.racket));cls=[int(k) for k,v in racket.names.items() if v=='tennis racket']
    people=list(records(a.players));pt=[r['t'] for r in people];raw={}
    for r in records(a.archive/'source-and-virtual.jsonl.gz'):
        if r['t']>179:break
        if any(s<=r['t']<=e for _,s,e,_ in WINDOWS):
            p=(r['modes']['rate-aware'].get('source') or {}).get('p')
            if p:raw[r['frame']]=p
    cap=cv.VideoCapture(str(a.video));fps=cap.get(cv.CAP_PROP_FPS);assert fps==50
    result=[]
    try:
        for ident,s,e,side in WINDOWS:
            rows=[];start=round(s*fps);cap.set(cv.CAP_PROP_POS_FRAMES,start)
            for n in range(start,round(e*fps)+1):
                assert cap.grab() and abs(cap.get(cv.CAP_PROP_POS_FRAMES)-n-1)<.5
                if (n-start)%2:continue
                ok,img=cap.retrieve();assert ok
                H,W=img.shape[:2];sx=W/1500;sy=H/810;t=n/fps
                j=bisect.bisect_left(pt,t);pr=min((people[k] for k in (j-1,j) if 0<=k<len(pt)),key=lambda p:abs(p['t']-t))
                crops=[];meta=[]
                if abs(pr['t']-t)<=.21:
                    for p in pr['players']:
                        if p['side']!=side or abs(p['xy'][1]-10)<5.5:continue
                        x,y,w,h=p['box'];u=max(0,int((x-1.0*h)*sx));v=max(0,int((y-.7*h)*sy));U=min(W,int((x+w+1.0*h)*sx));V=min(H,int((y+h+.35*h)*sy))
                        if U-u<32 or V-v<32:continue
                        crops.append(img[v:V,u:U]);meta.append((u,v,p))
                poses=[];rackets=[]
                if crops:
                    pp=pose.predict(crops,imgsz=640,conf=.2,device='mps',verbose=False)
                    rr=racket.predict(crops,classes=cls,imgsz=640,conf=.12,device='mps',verbose=False)
                    for q,r,(u,v,p) in zip(pp,rr,meta):
                        # Match a pose to its independently detected player ROI;
                        # refuse competing persons with similar overlap.
                        x,y,w,h=p['box'];ref=[x,y,x+w,y+h]
                        rank=[]
                        for k,b in enumerate(q.boxes.xyxy.cpu().tolist()):
                            b=[(b[0]+u)/sx,(b[1]+v)/sy,(b[2]+u)/sx,(b[3]+v)/sy];rank.append((iou(b,ref),k,b))
                        rank.sort(reverse=True)
                        if rank and rank[0][0]>=.2 and (len(rank)==1 or rank[0][0]-rank[1][0]>=.12):
                            k=rank[0][1];joints=q.keypoints.data[k].cpu().tolist()
                            joints=[[(a+u)/sx,(b+v)/sy,c] for a,b,c in joints]
                            poses.append(dict(tracklet=p.get('trackletId'),xy=p['xy'],side=side,joints=joints,roiAge=abs(pr['t']-t)))
                        for b,c in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.conf.cpu().tolist()):
                            box=[(b[0]+u)/sx,(b[1]+v)/sy,(b[2]+u)/sx,(b[3]+v)/sy]
                            rackets.append(dict(box=box,score=c,roiTracklet=p.get('trackletId')))
                keep=[]
                for p in sorted(rackets,key=lambda q:-q['score']):
                    if not any(iou(p['box'],q['box'])>.45 for q in keep):keep.append(p)
                b=raw.get(n)
                for p in keep:
                    if b:p['distancePx']=box_distance(b['a'],p['box'])
                    wrists=[(box_distance(j[:2],p['box']),q['tracklet']) for q in poses for j in (q['joints'][9],q['joints'][10]) if j[2]>=.5]
                    wrists.sort(key=lambda q:q[0])
                    p['wristDistancePx']=wrists[0][0] if wrists else None
                    p['wristTracklet']=wrists[0][1] if wrists else None
                rows.append(dict(frame=n,t=t,poses=poses,rackets=keep,ballUV=b['a'] if b else None,confirmed=False))
            near=[dict(t=r['t'],**p) for r in rows for p in r['rackets'] if p.get('distancePx',1e6)<=4]
            q=dict(id=ident,start=s,end=e,frames=len(rows),poseFrames=sum(bool(r['poses']) for r in rows),hipsFeetFrames=sum(any(all(p['joints'][j][2]>=.5 for j in [11,12,15,16]) for p in r['poses']) for r in rows),racketFrames=sum(bool(r['rackets']) for r in rows),ballFrames=sum(r['ballUV'] is not None for r in rows),near=near,rows=rows,confirmed=False,scoreEligible=False)
            result.append(q);print(json.dumps({k:v for k,v in q.items() if k!='rows'}),flush=True)
    finally:cap.release()
    a.out.write_text(json.dumps(dict(windows=result,limitations=['Actual Panasonic image crops, generic COCO pose and tennis-racket models; no product imagery.','2D hip/ankle keypoints are not surveyed 3D waist/feet.','Racket box and wrist proximity do not prove a contact.','Archived player boxes selected retrospectively; not a runtime latency measurement.']),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('video','pose','racket','players','archive','out'):p.add_argument(k,type=Path)
    run(p.parse_args())
