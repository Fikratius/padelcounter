"""Targeted offline player diagnostic. No reference winner or score input."""
import argparse,gzip,json,os,time
from pathlib import Path
from collections import Counter
import cv2 as cv
from players import YoloPlayerProposals
from player_tracklets import PlayerTracklets
from player_fusion import fuse

def formation(ps):
    return len(ps)==4 and sum(p['side']==-1 for p in ps)==2

def run(video,weights,out,windows,hz=10,device='mps'):
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
    cal=json.loads((Path(__file__).resolve().parents[2]/'research/padelvic-pilot/calibration.json').read_text())[0]
    detector=YoloPlayerProposals(cal,weights,device)
    cap=cv.VideoCapture(str(video));fps=cap.get(cv.CAP_PROP_FPS)
    if not cap.isOpened() or fps<=0:raise ValueError('video unavailable')
    stride=max(1,round(fps/hz));out.mkdir(parents=True,exist_ok=True)
    reports=[]
    try:
        for ident,start,end in windows:
            tracker=PlayerTracklets();rows=[];begin=round(start*fps);stop=round(end*fps)
            if not cap.set(cv.CAP_PROP_POS_FRAMES,begin):raise ValueError('seek failed')
            for n in range(begin,stop+1):
                if not cap.grab():raise ValueError('decode failed')
                if abs(cap.get(cv.CAP_PROP_POS_FRAMES)-(n+1))>.5:raise ValueError('frame index mismatch')
                if (n-begin)%stride:continue
                ok,im=cap.retrieve()
                if not ok:raise ValueError('retrieve failed')
                ps=tracker.step(n/fps,detector.detect(cv.resize(im,(1500,810))))
                rows.append(dict(frame=n,t=n/fps,players=ps))
            fused,report=fuse(rows,anchor_bank=True)
            with gzip.open(out/f'players-{ident}.jsonl.gz','wt') as f:
                for r in fused:f.write(json.dumps(r,allow_nan=False)+'\n')
            q=dict(id=ident,start=start,end=end,samples=len(rows),four=sum(len(r['players'])==4 for r in rows),twoEach=sum(formation(r['players']) for r in rows),tracklets=tracker.report(),localAssociation=report)
            reports.append(q);print('WINDOW',json.dumps(q),flush=True)
    finally:cap.release()
    (out/'report.json').write_text(json.dumps(dict(fps=fps,hz=fps/stride,windows=reports,identityCertified=False,teamMappingAcrossWindows=False,scoreEligible=False),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('weights',type=Path);p.add_argument('out',type=Path);p.add_argument('--window',nargs=3,action='append',required=True);p.add_argument('--hz',type=float,default=10);a=p.parse_args()
    run(a.video,a.weights,a.out,[(int(i),float(s),float(e)) for i,s,e in a.window],a.hz)
