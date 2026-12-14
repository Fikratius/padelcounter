"""Standalone player observations for existing ball journals; no score labels."""
import argparse,gzip,json,os,time
from pathlib import Path
import cv2 as cv
from players import YoloPlayerProposals
from player_tracklets import PlayerTracklets

def run(video,weights,out,device='cpu',hz=2,limit=0):
    if hz<=0:raise ValueError('positive sample rate required')
    if device=='mps':os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
    cal=json.loads((Path(__file__).resolve().parents[2]/'research/padelvic-pilot/calibration.json').read_text())[0]
    tracker=PlayerTracklets(); d=YoloPlayerProposals(cal,weights,device); c=cv.VideoCapture(str(video))
    if not c.isOpened():raise ValueError('video unavailable')
    fps=c.get(cv.CAP_PROP_FPS); total=int(c.get(cv.CAP_PROP_FRAME_COUNT)); stride=max(1,round(fps/hz)); n=0; samples=0; four=0; both=0; start=time.monotonic()
    out.mkdir(parents=True,exist_ok=True)
    partial=out/'panasonic-players.partial.jsonl.gz'
    try:
        with gzip.open(partial,'wt') as f:
            while not limit or n<limit:
                if not c.grab():break
                if n%stride==0:
                    ok,im=c.retrieve()
                    if not ok:raise ValueError('sample decode failed')
                    q=tracker.step(n/fps,d.detect(cv.resize(im,(1500,810)))); f.write(json.dumps(dict(frame=n,t=n/fps,players=q),allow_nan=False)+'\n'); samples+=1; four+=len(q)==4; both+=len(q)==4 and sum(p['side']==-1 for p in q)==2
                    if samples%100==0:print('PLAYER_PROGRESS',samples,n,flush=True)
                n+=1
    finally:c.release()
    if not n or not limit and n!=total:raise ValueError('incomplete video decode')
    partial.replace(out/'panasonic-players.jsonl.gz')
    report=dict(decoded=n,sourceFrames=total,samples=samples,four=four,twoEach=both,fps=fps,stride=stride,device=str(d.model.predictor.device),limited=bool(limit),elapsed=time.monotonic()-start,identityCertified=False,tracklets=tracker.report())
    (out/'player-report.json').write_text(json.dumps(report,indent=2)); print('PLAYER_REPORT',json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('weights',type=Path);p.add_argument('out',type=Path);p.add_argument('--device',default='cpu');p.add_argument('--hz',type=float,default=2);p.add_argument('--limit',type=int,default=0);a=p.parse_args();run(a.video,a.weights,a.out,a.device,a.hz,a.limit)
