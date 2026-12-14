"""Stream original media to compressed candidate journals; no raw frames published."""
import argparse,gzip,json,math,subprocess,time
from pathlib import Path
import cv2 as cv
import numpy as np
from pixels import candidates
from players import PlayerProposals,YoloPlayerProposals
ROOT=Path(__file__).resolve().parents[2]/'research/padelvic-pilot'

def line(out,x):out.write(json.dumps(x,separators=(',',':'),allow_nan=False)+'\n')
def audio(path,out):
    import imageio_ffmpeg
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-v','error','-i',str(path),'-map','0:a:0','-vn','-ac','1','-ar','10000','-f','s16le','pipe:1']
    p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    parts=[];carry=b''
    try:
        while True:
            data=p.stdout.read(200000)
            if not data:break
            data=carry+data;n=len(data)//200*200;carry=data[n:]
            x=np.frombuffer(data[:n],dtype='<i2').astype(np.float32).reshape(-1,100)
            if len(x):parts.append(np.sqrt(np.mean(x*x,axis=1)))
    finally:p.stdout.close();code=p.wait()
    if code or not parts:return {'available':False,'exit':code}
    rms=np.concatenate(parts);np.savez_compressed(out,rms=rms,hz=100)
    return {'available':True,'samples':len(rms),'hz':100}

def run(path,cam,out,limit=0,player_hz=2.,player_weights=None,player_device="cpu"):
    out.mkdir(parents=True,exist_ok=True)
    height=810 if cam=='panasonic' else 1000
    cap=cv.VideoCapture(str(path))
    if not cap.isOpened():raise ValueError('not decodable video')
    fps=float(cap.get(cv.CAP_PROP_FPS));w=int(cap.get(cv.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    if not math.isfinite(fps) or fps<=0 or h<=0 or abs(w/h-1500/height)/(1500/height)>.025:raise ValueError('source aspect incompatible with archived calibration')
    cal=json.loads((ROOT/'calibration.json').read_text())
    detector=None;player_detector_status='not_requested'
    if cam=='panasonic' and player_hz>0:
        try:
            detector=YoloPlayerProposals(cal[0],player_weights,player_device) if player_weights else PlayerProposals(cal[0])
            player_detector_status='yolo_unvalidated' if player_weights else 'hog_unvalidated'
        except (AttributeError,cv.error) as e:
            player_detector_status='unavailable: '+str(e);print('PLAYER_DETECTOR_DISABLED '+player_detector_status,flush=True)
    stride=max(1,round(fps/player_hz)) if detector else 1
    n=0;rows=0;nonempty=0;retained=0;precap=0;pts_prev=None;pts_ok=True;pts_error=0.;start=time.perf_counter();window=[];players=0;complete_players=0
    with gzip.open(out/(cam+'-ball.jsonl.gz'),'wt',compresslevel=3) as ball,gzip.open(out/(cam+'-players.jsonl.gz'),'wt',compresslevel=3) as people:
        try:
            while not limit or n<limit:
                ok,im=cap.read()
                if not ok:break
                pts=float(cap.get(cv.CAP_PROP_POS_MSEC))/1000
                pts_ok=pts_ok and math.isfinite(pts) and (pts_prev is None or pts>pts_prev)
                if math.isfinite(pts):pts_error=max(pts_error,abs(pts-n/fps))
                pts_prev=pts
                im=cv.resize(im,(1500,height),interpolation=cv.INTER_AREA)
                if detector and n%stride==0:
                    try:q=detector.detect(im)
                    except (AttributeError,cv.error,TypeError) as e:
                        player_detector_status='disabled_after_error: '+str(e);print('PLAYER_DETECTOR_DISABLED '+player_detector_status,flush=True);detector=None;q=[]
                    line(people,dict(frame=n,t=n/fps,players=q));players+=1
                    complete_players+=len(q)==4 and sum(p['side']==-1 for p in q)==2
                window.append(im)
                if n==0:line(ball,dict(frame=0,t=0.,ball=[]));rows+=1
                if len(window)==3:
                    q,raw=candidates(*window);line(ball,dict(frame=n-1,t=(n-1)/fps,ball=q));rows+=1
                    retained+=len(q);nonempty+=bool(q);precap+=raw;window.pop(0)
                n+=1
                if n%5000==0:print('CAMERA_PROGRESS '+json.dumps({'camera':cam,'frames':n,'seconds':n/fps,'elapsed':time.perf_counter()-start}),flush=True)
            if n>1:line(ball,dict(frame=n-1,t=(n-1)/fps,ball=[]));rows+=1
        finally:cap.release()
    if not n or rows!=n:raise ValueError('candidate timeline incomplete')
    meta=dict(camera=cam,fps=fps,decoded=n,source_size=[w,h],calibration_size=[1500,height],duration=n/fps,clock='nominal_frame_index',decoder_pts_monotonic=bool(pts_ok),max_nominal_pts_difference=pts_error,nonempty=nonempty,retained=retained,precap=precap,player_samples=players,complete_player_samples=complete_players,player_detector_status=player_detector_status,limited=bool(limit),elapsed=time.perf_counter()-start)
    if not limit:meta['audio']=audio(path,out/(cam+'-audio.npz'))
    else:meta['audio']={'available':False,'reason':'bounded test'}
    (out/(cam+'-manifest.json')).write_text(json.dumps(meta,indent=2));print('FULL_CAMERA '+json.dumps(meta),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('camera',choices=['panasonic','gopro']);p.add_argument('output',type=Path);p.add_argument('--limit',type=int,default=0);p.add_argument('--player-hz',type=float,default=2);p.add_argument('--player-weights',type=Path);p.add_argument('--player-device',default='cpu');a=p.parse_args();run(a.video,a.camera,a.output,a.limit,a.player_hz,a.player_weights,a.player_device)
