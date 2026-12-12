"""Frozen, label-blind 2D comparison; 300 uniformly spaced targets per match.
Temporal inputs are contiguous original frames; no InpaintNet or ensemble.
"""
import argparse, hashlib, importlib.util, json, shutil, time, zipfile
from pathlib import Path
import cv2 as cv
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from padeltracker_compare import evaluate_video

def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def center(hm,weighted):
    mask=(hm>0.5).astype('uint8')
    if not mask.any():return None
    if weighted:
        count,labels=cv.connectedComponents(mask);best=None;score=-1
        for k in range(1,count):
            yy,xx=np.where(labels==k);w=hm[yy,xx];s=float(w.sum())
            if s>score:best=(float((xx*w).sum()/s),float((yy*w).sum()/s));score=s
        return best
    cs,_=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    x,y,w,h=max([cv.boundingRect(c) for c in cs],key=lambda r:r[2]*r[3]);return x+w/2,y+h/2

def sequence(cap,start,count):
    cap.set(cv.CAP_PROP_POS_FRAMES,int(start));imgs=[]
    for _ in range(count):
        ok,img=cap.read()
        if not ok:raise ValueError('decode failed at '+str(start+len(imgs)))
        imgs.append(img)
    return imgs

def main():
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('output',type=Path);p.add_argument('--samples',type=int,default=300)
    p.add_argument('--assets',type=Path,default=Path('/tmp'))
    p.add_argument('--threads',type=int,default=2)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(a.threads);cv.setNumThreads(2)
    from ultralytics import YOLO
    yolo=YOLO('yolov8n.pt')
    models={};errors={};meta={'yolov8n_coco':{'sha256':digest('yolov8n.pt'),'size':1280,'confidence':0.25}}
    try:
        cfg=OmegaConf.load(a.assets/'wasb/src/configs/model/wasb.yaml')
        m=module('wasb_hrnet',a.assets/'wasb/src/models/hrnet.py').HRNet(cfg)
        ck=torch.load(a.assets/'wasb.pt',map_location='cpu',weights_only=True)
        m.load_state_dict(ck['model_state_dict']);models['wasb_tennis']=m.eval()
        meta['wasb_tennis']={'sha256':digest(a.assets/'wasb.pt'),'config':OmegaConf.to_container(cfg)}
    except Exception as e:errors['wasb_tennis']=repr(e)
    seq_len=3;bg_mode=''
    try:
        with zipfile.ZipFile(a.assets/'tracknet.zip') as archive:
            with archive.open('ckpts/TrackNet_best.pt') as src, (a.output/'tracknet.pt').open('wb') as dst:
                shutil.copyfileobj(src,dst)
        ck=torch.load(a.output/'tracknet.pt',map_location='cpu',weights_only=True);seq_len=ck['param_dict']['seq_len'];bg_mode=ck['param_dict']['bg_mode']
        dims={'':seq_len*3,'subtract':seq_len,'subtract_concat':seq_len*4,'concat':(seq_len+1)*3}
        m=module('tracknet_model',a.assets/'tracknet/model.py').TrackNet(dims[bg_mode],seq_len);m.load_state_dict(ck['model']);models['tracknetv3_detector']=m.eval();meta['tracknetv3_detector']={'sha256':digest(a.output/'tracknet.pt'),'seq_len':seq_len,'bg_mode':bg_mode}
        (a.output/'tracknet.pt').unlink();del ck
    except Exception as e:errors['tracknetv3_detector']=repr(e);seq_len=3
    print('MODEL_SETUP '+json.dumps({'models':meta,'errors':errors}),flush=True)
    if errors:raise SystemExit(2)
    rows=[]
    with zipfile.ZipFile(a.archive) as z:
        for gender,expected in [('M',53953),('F',45934)]:
            stem='2022_BCN_Final'+gender+'_1';video=a.output/(stem+'.mp4')
            with z.open(stem+'.mp4') as f,video.open('wb') as g:shutil.copyfileobj(f,g,1024*1024)
            cap=cv.VideoCapture(str(video));n=int(cap.get(cv.CAP_PROP_FRAME_COUNT));assert n==expected,(n,expected)
            assert (int(cap.get(cv.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv.CAP_PROP_FRAME_HEIGHT)))==(1920,1080)
            targets=np.linspace(8,n-2,a.samples,dtype=int).tolist();median=None
            if seq_len>9:raise ValueError('not enough context for first target')
            if 'tracknetv3_detector' in models and bg_mode:
                bg=[sequence(cap,int(k),1)[0][...,::-1] for k in np.linspace(0,n-1,31,dtype=int)]
                median=np.median(bg,axis=0);del bg
            predictions={k:[] for k in ['color_motion','yolov8n_coco',*models]};seconds={k:0. for k in predictions};start=time.perf_counter()
            for i,k in enumerate(targets):
                imgs=sequence(cap,k-max(seq_len,3)+1,max(seq_len,3));img=imgs[-1]
                t=time.perf_counter();mask=cv.inRange(cv.cvtColor(img,cv.COLOR_BGR2HSV),(18,75,105),(48,255,255));motion=cv.threshold(cv.absdiff(cv.cvtColor(img,cv.COLOR_BGR2GRAY),cv.cvtColor(imgs[-2],cv.COLOR_BGR2GRAY)),15,255,cv.THRESH_BINARY)[1];mask=cv.bitwise_and(mask,cv.dilate(motion,np.ones((3,3),np.uint8)));cs,_=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE);cand=[]
                for c in cs:
                    x,y,w,h=cv.boundingRect(c);area=cv.contourArea(c)
                    if 2<=w<=35 and 2<=h<=35 and .45<=w/h<=2.2 and 2<=area<=600:cand.append((area,x+w/2,y+h/2))
                if cand:
                    _,x,y=max(cand);predictions['color_motion'].append({'frame':k,'x':x,'y':y})
                seconds['color_motion']+=time.perf_counter()-t
                t=time.perf_counter();r=yolo.predict(img,imgsz=1280,conf=.25,classes=[32],device='cpu',verbose=False)[0]
                if len(r.boxes):
                    j=int(r.boxes.conf.argmax());x1,y1,x2,y2=r.boxes.xyxy[j].tolist();predictions['yolov8n_coco'].append({'frame':k,'x':(x1+x2)/2,'y':(y1+y2)/2})
                seconds['yolov8n_coco']+=time.perf_counter()-t
                for name,m in models.items():
                    t=time.perf_counter();frames=[]
                    if name=='wasb_tennis':
                        for im in imgs[-3:]:
                            rgb=im[...,::-1];small=cv.warpAffine(rgb,np.float32([[512/1920,0,0],[0,288/1080,0]]),(512,288));v=small.astype('float32')/255.;v=(v-np.array([.485,.456,.406]))/np.array([.229,.224,.225]);frames.append(v.transpose(2,0,1))
                    else:
                        for im in imgs[-seq_len:]:
                            rgb=im[...,::-1];small=np.array(Image.fromarray(rgb).resize((512,288))).transpose(2,0,1)
                            if bg_mode in ('subtract','subtract_concat'):
                                diff=np.sum(np.abs(rgb-median),2).astype('uint8');diff=np.array(Image.fromarray(diff).resize((512,288)))[None];small=diff if bg_mode=='subtract' else np.concatenate([small,diff])
                            frames.append(small.astype('float32')/255.)
                        if bg_mode=='concat':frames.insert(0,np.array(Image.fromarray(median.astype('uint8')).resize((512,288))).transpose(2,0,1).astype('float32')/255.)
                    x=torch.from_numpy(np.concatenate(frames).astype('float32'))[None]
                    with torch.inference_mode():
                        out=m(x);hm=(out[0].sigmoid() if name=='wasb_tennis' else out)[0,-1].numpy()
                    xy=center(hm,name=='wasb_tennis')
                    if xy:predictions[name].append({'frame':k,'x':xy[0]*1920/512,'y':xy[1]*1080/288})
                    seconds[name]+=time.perf_counter()-t
                if i%20==0:print('PROGRESS',stem,i+1,len(targets),round(time.perf_counter()-start,1),seconds,flush=True)
            result={'sampled':targets,'predictions':predictions,'seconds':seconds,'wallSeconds':time.perf_counter()-start,'videoFrames':n}
            (a.output/(stem+'-predictions.json')).write_text(json.dumps(result));cap.release()
            # Ground truth is loaded only after predictions have been saved.
            labels=json.loads(z.read('labels/'+stem+'_ball.json'));evaluation=evaluate_video(labels,result,stem,expected)
            row={'matchId':stem,'timing':seconds,**evaluation};rows.append(row);print('RESULT '+json.dumps(row),flush=True)
            (a.output/'comparison.json').write_text(json.dumps({'models':meta,'modelErrors':errors,'rows':rows,'threads':a.threads,'limitations':[f'{a.samples} uniform target frames per match, not all frames','Development data; no independent held-out match','2D only; no match score inference','TrackNetV3 detector only: no InpaintNet, no temporal ensemble','Original V1 labels; filename-based alignment, visual spot check required','Precision withheld: negative-frame completeness not assumed']},indent=2))
            video.unlink()
    if errors:raise SystemExit(2)
if __name__=='__main__':main()
