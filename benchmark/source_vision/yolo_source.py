"""Run pinned external YOLOv8n Padel on real PadelVic windows.

Research only. The weights are downloaded outside the repository and hash
checked before loading. No training and no reference coordinates in inference.
"""
import argparse,hashlib,time,json
from pathlib import Path
import cv2 as cv
import numpy as np
from stereo import load,dump
HASH='daf1e042edb1a7dcfec797ace3a05210f27132e8d678cf9a869b56fb360e295c'
def run(video,weights,raw_path,out,clips,device):
    import torch,ultralytics
    if hashlib.sha256(Path(weights).read_bytes()).hexdigest()!=HASH:raise ValueError('unexpected weights')
    torch.set_num_threads(2);cv.setNumThreads(1)
    raw=load(raw_path);w,h=raw['size'];cw,ch=raw['calibration_size']
    cap=cv.VideoCapture(str(video))
    if not cap.isOpened() or abs(cap.get(cv.CAP_PROP_FPS)-raw['fps'])>.01 or (int(cap.get(cv.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv.CAP_PROP_FRAME_HEIGHT)))!=(w,h):
        raise ValueError('unexpected camera format')
    model=ultralytics.YOLO(str(weights))
    if model.names!={0:'ball'}:raise ValueError('unexpected model classes')
    model.predict(np.zeros((ch,cw,3),np.uint8),imgsz=1280,conf=.25,classes=[0],device=device,verbose=False)
    torch.set_num_threads(2)
    result={k:raw[k] for k in ('camera','fps','size','calibration_size')};result.update(segments=[],weightsSha256=HASH,model='yolov8n_padel',device=device)
    start=time.perf_counter();count=0
    try:
        for s in raw['segments']:
            if clips and s['id'] not in clips:continue
            first=s['frames'][0]['frame']
            if not cap.set(cv.CAP_PROP_POS_FRAMES,first) or abs(cap.get(cv.CAP_PROP_POS_FRAMES)-first)>.01:raise ValueError('seek mismatch')
            rows=[]
            for f in s['frames']:
                ok,im=cap.read()
                if not ok or int(cap.get(cv.CAP_PROP_POS_FRAMES))!=f['frame']+1:raise ValueError('wrong source frame')
                # Use original decoded image, resized exactly as classical
                # source calibration. YOLO outputs these calibration pixels.
                im=cv.resize(im,(cw,ch),interpolation=cv.INTER_AREA)
                boxes=model.predict(im,imgsz=1280,conf=.25,classes=[0],device=device,verbose=False)[0].boxes
                detections=[]
                for xywh,conf in zip(boxes.xywh.cpu().tolist(),boxes.conf.cpu().tolist()):
                    x,y,bw,bh=map(float,xywh)
                    detections.append(dict(x=x,y=y,w=bw,h=bh,confidence=float(conf)))
                rows.append(dict(frame=f['frame'],t=f['t'],detections=sorted(detections,key=lambda x:-x['confidence'])[:3]))
                count+=1
                if count%25==0:print('YOLO_SOURCE_PROGRESS '+json.dumps(dict(camera=raw['camera'],frames=count,seconds=time.perf_counter()-start)),flush=True)
            result['segments'].append(dict(id=s['id'],split=s['split'],frames=rows))
    finally:cap.release()
    if not result['segments']:raise ValueError('no selected windows')
    result['seconds']=time.perf_counter()-start
    Path(out).parent.mkdir(parents=True,exist_ok=True);dump(out,result)
    print('YOLO_SOURCE '+json.dumps(dict(camera=raw['camera'],frames=count,withDetection=sum(bool(f['detections']) for s in result['segments'] for f in s['frames']),seconds=result['seconds'])),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('video');p.add_argument('weights');p.add_argument('raw');p.add_argument('out');p.add_argument('--clips',type=int,nargs='*',default=[]);p.add_argument('--device',default='cpu');a=p.parse_args();run(a.video,a.weights,a.raw,a.out,a.clips,a.device)
