"""Run the existing trained Temporal CNN on every archived proposal at every
frame of original source video. No winner or reference labels are read.
All valid crop scores are retained; crop failures are explicit nulls."""
import argparse,base64,gzip,hashlib,itertools,json,math
from pathlib import Path
import cv2 as cv
import numpy as np
import torch
from ball_appearance_train import Encoder
from ball_appearance_crops import crop

def records(p):
    with gzip.open(p,'rt') as f:
        for l in f:yield json.loads(l)

def write(f,q):f.write(json.dumps(q,separators=(',',':'),allow_nan=False)+'\n')

def extract(video,archive,weight,cam,start,end,out):
    torch.set_num_threads(2);cv.setNumThreads(1)
    meta=json.loads((archive/f'{cam}-manifest.json').read_text())
    total=meta['decoded'];fps=meta['fps'];w,h=meta['calibration_size']
    if not 0<=start<end<=total:raise ValueError('bad shard')
    model=Encoder(9);model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True));model.eval()
    weightHash=hashlib.sha256(weight.read_bytes()).hexdigest()
    cap=cv.VideoCapture(str(video))
    if not cap.isOpened() or abs(cap.get(cv.CAP_PROP_FPS)-fps)>.01 or int(cap.get(cv.CAP_PROP_FRAME_COUNT))!=total or [int(cap.get(cv.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))]!=meta['source_size']:raise ValueError('wrong recording')
    lo=max(0,start-1);hi=min(total,end+1)
    if lo and not cap.set(cv.CAP_PROP_POS_FRAMES,lo):raise ValueError('seek failed')
    if abs(cap.get(cv.CAP_PROP_POS_FRAMES)-lo)>.1:raise ValueError('wrong seek')
    src=iter(itertools.islice(records(archive/f'{cam}-ball.jsonl.gz'),start,end))
    out.mkdir(parents=True,exist_ok=True)
    imgs={};seams={};pending=[];batch=[];refs=[];n=nc=ns=0
    with gzip.open(out/'scored.jsonl.gz','wt',compresslevel=3) as dest:
        def drain():
            nonlocal n,ns
            if batch:
                x=torch.from_numpy(np.asarray(batch,np.uint8).transpose(0,3,1,2).copy()).float()/255
                with torch.inference_mode():
                    prob,z=model(x);prob=prob.sigmoid().numpy();z=z.numpy()
                for (p,i),s,e in zip(refs,prob,z,strict=True):
                    p['scores'][i]=round(float(s),6)
                    p['emb'][i]=base64.b64encode(np.clip(np.rint(e*127),-127,127).astype(np.int8).tobytes()).decode()
                    ns+=1
                batch.clear();refs.clear()
            for p in pending:
                if p['frame']!=start+n:raise ValueError('shard output clock')
                write(dest,p);n+=1
            pending.clear()
        def add(f):
            nonlocal nc
            row=next(src)
            if row['frame']!=f or abs(row['t']-f/fps)>1e-8:raise ValueError('archive mismatch')
            cs=row['ball'];p=dict(frame=f,t=row['t'],readyAt=(min(total-1,f+1))/fps,ball=cs,scores=[None]*len(cs),emb=[None]*len(cs));pending.append(p);nc+=len(cs)
            if f-1 in imgs and f+1 in imgs:
                for i,c in enumerate(cs):
                    x,y=c[:2]
                    if not (13<=x<w-13 and 13<=y<h-13):continue
                    a=crop(imgs[f],[x,y]);b=crop(imgs[f-1],[x,y]);d=crop(imgs[f+1],[x,y])
                    batch.append(np.concatenate([a,cv.absdiff(a,b),cv.absdiff(a,d)],axis=2));refs.append((p,i))
            if len(batch)>=512 or len(pending)>=64:drain()
        try:
            for i in range(lo,hi):
                ok,im=cap.read()
                if not ok or abs(cap.get(cv.CAP_PROP_POS_FRAMES)-(i+1))>.1:raise ValueError('decode mismatch')
                pts=cap.get(cv.CAP_PROP_POS_MSEC)/1000
                if not math.isfinite(pts) or abs(pts-i/fps)>.004:raise ValueError(f'PTS mismatch {i} {pts}')
                im=cv.resize(im,(w,h),interpolation=cv.INTER_AREA);imgs[i]=im
                if i in (start-1,start,end-1,end):seams[str(i)]=hashlib.sha256(im.tobytes()).hexdigest()
                if i==0 and start==0:add(0)
                if start<=i-1<end and i-1>0:add(i-1)
                for k in list(imgs):
                    if k<i-1:del imgs[k]
                if i==total-1 and end==total:add(i)
                if (i-lo+1)%5000==0:print('FULL_CNN_PROGRESS '+json.dumps(dict(camera=cam,start=start,decoded=i-lo+1,scored=ns)),flush=True)
            drain()
        finally:cap.release()
    if n!=end-start:raise ValueError('incomplete inference')
    m=dict(camera=cam,start=start,end=end,frames=n,total=total,fps=fps,candidates=nc,scored=ns,unscored=nc-ns,weightHash=weightHash,boundary=seams)
    (out/'manifest.json').write_text(json.dumps(m,indent=2));print('FULL_CNN_SHARD '+json.dumps(m),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('archive',type=Path);p.add_argument('weight',type=Path);p.add_argument('camera');p.add_argument('part',type=int);p.add_argument('parts',type=int);p.add_argument('out',type=Path);a=p.parse_args()
    total=json.loads((a.archive/f'{a.camera}-manifest.json').read_text())['decoded']
    extract(a.video,a.archive,a.weight,a.camera,total*a.part//a.parts,total*(a.part+1)//a.parts,a.out)
