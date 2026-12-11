"""Bounded public research-source acquisition and 2D pixel smoke test.
No score labels, no invented 3D. Does not publish video files.
"""
import json, hashlib, subprocess, sys, time
from pathlib import Path
import cv2 as cv
import numpy as np

def inspect(video,limit=900):
    cap=cv.VideoCapture(str(video))
    if not cap.isOpened(): raise ValueError('not a decodable video')
    fps=float(cap.get(cv.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps<=0: raise ValueError('invalid fps')
    n=0; hits=0; total=0; prev=None; start=time.perf_counter(); frames=[]
    try:
        while n<limit:
            ok,img=cap.read()
            if not ok:break
            hsv=cv.cvtColor(img,cv.COLOR_BGR2HSV)
            grey=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
            # Yellow-green moving blobs: deliberately a baseline, not a trained detector.
            mask=cv.inRange(hsv,(18,75,105),(48,255,255))
            candidates=[]
            if prev is not None:
                motion=cv.threshold(cv.absdiff(grey,prev),15,255,cv.THRESH_BINARY)[1]
                mask=cv.bitwise_and(mask,cv.dilate(motion,np.ones((3,3),np.uint8)))
                cs,_=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
                for c in cs:
                    x,y,w,h=cv.boundingRect(c);a=cv.contourArea(c)
                    if 2<=w<=35 and 2<=h<=35 and .45<=w/h<=2.2 and 2<=a<=600:
                        candidates.append({'uv':[x+w/2,y+h/2],'area':a})
                candidates.sort(key=lambda c:c['area'],reverse=True)
            prev=grey
            if candidates:hits+=1
            total+=len(candidates);frames.append({'t':n/fps,'frame':n,'pixelCandidates':candidates[:8]});n+=1
    finally:cap.release()
    if not n:raise ValueError('no decoded frames')
    return {'fps':fps,'decodedFrames':n,'durationSeconds':n/fps,'framesWith2dCandidates':hits,'total2dCandidatesBeforeCap':total,'processingSeconds':time.perf_counter()-start,'frames':frames,'status':'decoded_2d_unvalidated','calibration':None,'scoreEligible':False}

def main():
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    data=json.loads(Path('benchmark/video-catalog.json').read_text()); rows=[]
    for src in data['sources']:
        if 'videoUrl' not in src:
            rows.append({'id':src['id'],'status':'not_downloaded','reason':'7.1 GB archive; no verified clipped file available locally'})
            continue
        target=out/'source.tmp.mp4'
        try:
            subprocess.run(['curl','--fail','--location','--silent','--show-error','--connect-timeout','8','--max-time','35','--max-filesize','50000000',src['videoUrl'],'-o',str(target)],check=True,timeout=40)
            r=inspect(target)
            r['sha256']=hashlib.sha256(target.read_bytes()).hexdigest()
            frame_path=out/(src['id']+'-2d.json')
            frame_path.write_text(json.dumps({'id':src['id'],'frames':r.pop('frames'),'calibration':None,'status':'unvalidated_pixels'},indent=2))
            rows.append({'id':src['id'],**r})
        except Exception as e:
            rows.append({'id':src['id'],'status':'blocked','reason':str(e)})
        finally:target.unlink(missing_ok=True)
    result={'sources':rows,'limitations':['Derived sample may contain tracking overlays. No independent ball truth or score.','No metric 3D without validated synchronized views/calibration.','A nonempty candidate frame is not a successful ball detection.','No full new match replay.']}
    (out/'external-video-report.json').write_text(json.dumps(result,indent=2))
    print('EXTERNAL_VIDEO '+json.dumps(result))
if __name__=='__main__':main()
