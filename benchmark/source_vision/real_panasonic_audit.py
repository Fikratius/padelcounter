"""Real Panasonic pixel and PCM pilot. Development labels seed a bounded ROI,
never provide the held-out target to the detector. No simulated B0224 claim."""
import json,sys,subprocess,math
from pathlib import Path
import cv2 as cv
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
def main(video,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    ref={}
    for s in ('real13','real15'):
        ref.update(json.loads((ROOT/'research/padelvic-pilot'/s/'anchors.json').read_text()))
    cap=cv.VideoCapture(video)
    if not cap.isOpened():raise RuntimeError('source decode failed')
    fps=cap.get(cv.CAP_PROP_FPS);width=int(cap.get(cv.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    if abs(fps-50)>.01 or (width,height)!=(3626,1960):raise RuntimeError('unexpected original video format')
    cases=[];skipped=[];decoded=0
    try:
        for ident,group in ref.items():
            ms=group['1'];todo=[]
            for j in range(2,len(ms)):
                target=ms[j];end=target[0];start=end-6
                prior=[p for p in ms[:j] if p[0]<start]
                if len(prior)<2:continue
                a,b=prior[-2:]
                if start-b[0]>5 or b[0]-a[0]>8:continue
                todo.append((target,a,b,start,end))
            if not todo:continue
            low=min(q[3] for q in todo);high=max(q[4] for q in todo)
            if not cap.set(cv.CAP_PROP_POS_FRAMES,low) or abs(cap.get(cv.CAP_PROP_POS_FRAMES)-low)>.01:raise RuntimeError('seek mismatch')
            frames={}
            for f in range(low,high+1):
                ok,im=cap.read()
                if not ok or int(cap.get(cv.CAP_PROP_POS_FRAMES))!=f+1:raise RuntimeError('frame mismatch')
                frames[f]=cv.resize(im,(1500,810),interpolation=cv.INTER_AREA)
                decoded+=1
            for target,a,b,start,end in todo:
                vel=(np.array(b[1:])-a[1:])/(b[0]-a[0]);guess=np.array(b[1:])+vel*(start-b[0])
                for width2 in (1280,640):
                    scale=width2/1500;hh=round(810*scale)
                    c0=guess*scale;v=vel*scale*fps
                    # ROI and proposal bounds fixed using two earlier anchors only.
                    c1=c0+v*6/fps
                    x0=max(0,math.floor(min(c0[0],c1[0])-24));y0=max(0,math.floor(min(c0[1],c1[1])-24))
                    x1=min(width2,math.ceil(max(c0[0],c1[0])+24));y1=min(hh,math.ceil(max(c0[1],c1[1])+24))
                    if x1-x0<16 or y1-y0<16 or x1-x0>220 or y1-y0>220:
                        skipped.append(dict(id=ident,frame=end,width=width2,reason='prior ROI size'));continue
                    stack=[]
                    for f in range(start,end+1):
                        im=cv.resize(frames[f],(width2,hh),interpolation=cv.INTER_AREA)
                        # Use actual luminance, not colour-selected truth pixels.
                        stack.append(cv.cvtColor(im[y0:y1,x0:x1],cv.COLOR_BGR2GRAY).astype(np.float32))
                    stack=np.stack(stack);res=stack-np.median(stack,axis=0)
                    noise=max(1.,1.4826*float(np.median(np.abs(res-np.median(res)))))
                    cx,cy=c0-[x0,y0]
                    proposals=[dict(x=float(cx+dx),y=float(cy+dy),vx=float(v[0]+dvx),vy=float(v[1]+dvy))
                               for dx in (-6,-4,-2,0,2,4,6) for dy in (-6,-4,-2,0,2,4,6)
                               for dvx in (-50,-25,0,25,50) for dvy in (-50,-25,0,25,50)]
                    samples=[dict(t=i/fps,width=x1-x0,height=y1-y0,pixels=p.ravel().tolist()) for i,p in enumerate(res)]
                    # Do not place the target in the detector payload.
                    inp=dict(frames=samples,proposals=proposals,noise=noise)
                    result=json.loads(subprocess.run(['node',str(ROOT/'benchmark/source_vision/real_small_ball_grade.js')],input=json.dumps(inp),text=True,capture_output=True,check=True).stdout)
                    truth=np.array(target[1:])*scale-[x0,y0]
                    row=dict(id=ident,frame=end,width=width2,noise=noise,priorFrames=[a[0],b[0]],targetInsideROI=bool(0<=truth[0]<x1-x0 and 0<=truth[1]<y1-y0))
                    for mode in ('sequence','single'):
                        q=result[mode]
                        err=float(np.linalg.norm(np.array(q['xy'])-truth)) if q else None
                        row[mode]=dict(errorPx=err,status='missing' if q is None else 'correct' if err<=2 else 'wrong')
                    cases.append(row)
    finally:cap.release()
    totals={}
    for width2 in (1280,640):
        rows=[r for r in cases if r['width']==width2]
        totals[str(width2)]=dict(tested=len(rows),insideROI=sum(r['targetInsideROI'] for r in rows),
            **{mode:{s:sum(r[mode]['status']==s for r in rows) for s in ('correct','wrong','missing')} for mode in ('sequence','single')})
    # PCM availability and unclassified transients from an actual eight-second
    # development interval. No inferred material, clock or mic certification.
    (out/'panasonic-pixel-partial.json').write_text(json.dumps(dict(decodedFrames=decoded,cases=cases,skipped=skipped,totals=totals,limitations=['Earlier human marks seed ROI; no B0224 equivalence or measured diameter.']),indent=2))
    print('REAL_PANASONIC_PIXELS '+json.dumps(dict(decodedFrames=decoded,totals=totals,skipped=len(skipped))),flush=True)
    import imageio_ffmpeg
    p=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-v','error','-ss','192','-i',video,'-t','8','-map','0:a:0','-vn','-ac','1','-ar','16000','-f','f32le','pipe:1'],capture_output=True,timeout=120)
    audio=dict(available=p.returncode==0 and bool(p.stdout),exit=p.returncode,glassClassVerified=False)
    if not audio['available']:audio['reason']=p.stderr.decode(errors='replace')[-600:]
    if audio['available']:
        a=np.frombuffer(p.stdout,dtype='<f4');n=len(a)//160*160
        rms=np.sqrt(np.mean(a[:n].reshape(-1,160)**2,axis=1))
        rise=np.maximum(0,np.diff(np.log(np.maximum(1e-8,rms)),prepend=np.log(max(1e-8,float(rms[0]))))) if len(rms) else np.array([])
        peaks=[];th=max(.5,float(np.median(rise)+6*1.4826*np.median(np.abs(rise-np.median(rise))))) if len(rise) else .5
        for i in range(1,len(rise)-1):
            if rise[i]>=th and rise[i]>=max(rise[i-1],rise[i+1]) and (not peaks or i-peaks[-1]>=4):peaks.append(i)
        features=[]
        for i in peaks:
            x=a[max(0,i*160-80):i*160+240].astype(float)
            if len(x)<32:continue
            z=(x-x.mean())*np.hanning(len(x));e=np.abs(np.fft.rfft(z))**2;freq=np.fft.rfftfreq(len(x),1/16000)
            features.append(dict(relativeTime=i/100,centroid=float((freq@e)/max(1e-20,e.sum())),rms=float(np.sqrt(np.mean(z*z)))))
        audio.update(decodedSamples=len(a),windowStartNominal=192,transients=features,clockCertified=False)
    report=dict(decodedFrames=decoded,cases=cases,skipped=skipped,totals=totals,audio=audio,limitations=['Earlier human marks seed local motion search; held-out target mark used only for grading, not full-frame autonomous detection.','Real Panasonic pixels downsampled preserving aspect ratio; no optical equivalence to B0224 and no measured ball diameter labels.','Overlapping development windows, not independent trials.','Single-frame baseline uses same proposal bank and threshold; compare false detections separately.','PCM transient timing nominal, material labels and microphone calibration unavailable.','No camera profile or scoring change.'])
    (out/'panasonic-real-audit.json').write_text(json.dumps(report,indent=2))
    print('REAL_PANASONIC_AUDIT '+json.dumps(dict(decodedFrames=decoded,totals=totals,skipped=len(skipped),audio={**audio,'transients':len(audio.get('transients',[]))})),flush=True)
if __name__=='__main__':main(*sys.argv[1:3])
