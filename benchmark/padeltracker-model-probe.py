"""Full archive acquisition + measured classical/YOLO ball detection.
Original v1 labels used with original v1 videos. No tuning on either match.
Run inference first; read annotation files only for evaluation.
"""
import argparse,hashlib,json,math,re,shutil,time,zipfile
from pathlib import Path
import cv2 as cv
import numpy as np
from ball_metrics import evaluate

def run_video(video,limit,step,yolo=None):
    cap=cv.VideoCapture(str(video))
    if not cap.isOpened():raise ValueError('cannot decode '+video.name)
    fps=cap.get(cv.CAP_PROP_FPS);width=int(cap.get(cv.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    if abs(fps-30)>.01 or (width,height)!=(1920,1080):raise ValueError('unexpected video format')
    n=0;prev=None;sampled=[];baseline=[];neural=[];start=time.perf_counter();base_time=0.;yolo_time=0.
    try:
        while True:
            ok,img=cap.read()
            if not ok:break
            tick=time.perf_counter();grey=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
            if n%step==0 and (limit<=0 or len(sampled)<limit):
                sampled.append(n)
                hsv=cv.cvtColor(img,cv.COLOR_BGR2HSV)
                mask=cv.inRange(hsv,(18,75,105),(48,255,255))
                if prev is not None:
                    motion=cv.threshold(cv.absdiff(grey,prev),15,255,cv.THRESH_BINARY)[1]
                    mask=cv.bitwise_and(mask,cv.dilate(motion,np.ones((3,3),np.uint8)))
                else:mask[:]=0
                cs,_=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
                candidates=[]
                for c in cs:
                    x,y,w,h=cv.boundingRect(c);a=cv.contourArea(c)
                    if 2<=w<=35 and 2<=h<=35 and .45<=w/h<=2.2 and 2<=a<=600:candidates.append((a,x+w/2,y+h/2))
                if candidates:
                    _,x,y=max(candidates);baseline.append({'frame':n,'x':x,'y':y})
                base_time+=time.perf_counter()-tick
                if yolo is not None:
                    tick=time.perf_counter();r=yolo.predict(img,imgsz=1280,conf=.25,classes=[32],device='cpu',verbose=False)[0]
                    if len(r.boxes):
                        j=int(r.boxes.conf.argmax());x1,y1,x2,y2=r.boxes.xyxy[j].tolist()
                        neural.append({'frame':n,'x':(x1+x2)/2,'y':(y1+y2)/2})
                    yolo_time+=time.perf_counter()-tick
            prev=grey;n+=1
            if limit>0 and len(sampled)>=limit:break
    finally:cap.release()
    return {'decodedFrames':n,'sampled':sampled,'fps':fps,'width':width,'height':height,'wallSeconds':time.perf_counter()-start,'baselineSeconds':base_time,'yoloSeconds':yolo_time,'predictions':{'color_motion':baseline,**({'yolov8n_coco':neural} if yolo is not None else {})}}

def evaluate_video(labels,result,match_id,expected_frames):
    imgs=labels['images'];by_index={}
    for i in imgs:
        m=re.fullmatch(r'frame_(\d+)\.png',Path(i['file_name']).name,re.I)
        if not m:raise ValueError('unrecognized frame naming convention')
        k=int(m[1])
        if k in by_index:raise ValueError('duplicate frame index')
        by_index[k]=i['id']
    # Accept only a complete contiguous sequence; zero or one-based numbering
    # follows the original extracted filename sequence. No fit to predictions.
    first=min(by_index)
    if first not in (0,1) or set(by_index)!=set(range(first,first+expected_frames)):raise ValueError('unverified video/label clock')
    sample_ids={by_index[k+first] for k in result['sampled']}
    sub={**labels,'images':[i for i in imgs if i['id'] in sample_ids],'annotations':[a for a in labels['annotations'] if a['image_id'] in sample_ids]}
    rows={}
    for name,p in result['predictions'].items():
        pred={'matchId':match_id,'clockId':'v1-frame-index','frames':[{'image_id':by_index[q['frame']+first],'x':q['x'],'y':q['y']} for q in p]}
        rows[name]=[evaluate(sub,pred,match_id=match_id,clock_id='v1-frame-index',tolerance=t,complete_labels=False) for t in (5,10,15)]
    return {'frameNumberOffset':first,'clockBasis':'contiguous original frame filenames; needs visual spot check','metrics':rows}

def main():
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('output',type=Path);p.add_argument('--limit',type=int,default=300);p.add_argument('--step',type=int,default=30);p.add_argument('--yolo',action='store_true');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    yolo=None;model={}
    if a.yolo:
        from ultralytics import YOLO
        import torch
        torch.set_num_threads(2);yolo=YOLO('yolov8n.pt');model={'name':'YOLOv8n COCO','weightsSha256':hashlib.sha256(Path('yolov8n.pt').read_bytes()).hexdigest(),'class':32,'confidence':.25,'imageSize':1280,'device':'cpu'}
    rows=[]
    with zipfile.ZipFile(a.archive) as z:
        for gender,expected in [('M',53953),('F',45934)]:
            stem='2022_BCN_Final'+gender+'_1';video=Path('/tmp')/(stem+'.mp4')
            row={'matchId':stem,'expectedFrames':expected}
            try:
                with z.open(stem+'.mp4') as f,video.open('wb') as g:shutil.copyfileobj(f,g,1024*1024)
                row['videoBytes']=video.stat().st_size
                r=run_video(video,a.limit,a.step,yolo)
                row.update({k:v for k,v in r.items() if k not in ('predictions','sampled')});row['sampledFrames']=len(r['sampled'])
                # Save prediction journal before reading labels.
                (a.output/(stem+'-predictions.json')).write_text(json.dumps(r))
                labels=json.loads(z.read('labels/'+stem+'_ball.json'))
                row.update(evaluate_video(labels,r,stem,expected));row['status']='evaluated'
            except Exception as e:row.update(status='blocked',reason=str(e))
            finally:video.unlink(missing_ok=True)
            rows.append(row);print('PADEL_MATCH '+json.dumps(row),flush=True)
    report={'rows':rows,'model':model,'sampleLimit':a.limit,'sampleStep':a.step,'limitations':['Original v1 archive, not v2 labels.','Sparse sample, not all frames unless limit=0 and step=1.','No training or model selection; both matches are development data.','Unlabelled frames not counted as negatives; precision and F1 withheld.','No 3D or scoring inference from single camera.']}
    (a.output/'full-archive-model-report.json').write_text(json.dumps(report,indent=2))
    print('PADEL_MODEL_REPORT '+json.dumps(report),flush=True)
    if not all(r['status']=='evaluated' for r in rows):raise SystemExit(2)
if __name__=='__main__':main()
