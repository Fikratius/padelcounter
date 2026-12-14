"""Extract OSNet SportsMOT features on exactly the existing measured boxes."""
import argparse,gzip,json,os
from pathlib import Path
import cv2 as cv
from player_embedding import SportsPlayerEmbedding

def run(video,journal,out,device):
    if device=='mps':os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
    m=SportsPlayerEmbedding(device); cap=cv.VideoCapture(str(video));rows=list(map(json.loads,gzip.open(journal,'rt')));out.mkdir(parents=True,exist_ok=True); count=0
    try:
        with gzip.open(out/'embedded.partial.jsonl.gz','wt') as f:
            previous=-100
            for i,r in enumerate(rows):
                frame=r['frame']
                if frame-previous>50 or i==0:cap.set(cv.CAP_PROP_POS_FRAMES,frame)
                else:
                    for _ in range(frame-previous-1):
                        if not cap.grab():raise RuntimeError('decode failed')
                if int(cap.get(cv.CAP_PROP_POS_FRAMES))!=frame:raise ValueError('frame mismatch')
                ok,im=cap.read()
                if not ok:raise RuntimeError('decode failed')
                r['players']=m.describe(cv.resize(im,(1500,810)),r['players']);count+=len(r['players']);f.write(json.dumps(r,allow_nan=False)+'\n');previous=frame
                if (i+1)%50==0:print('OSNET',i+1,count,flush=True)
    finally:cap.release()
    (out/'embedded.partial.jsonl.gz').replace(out/'embedded.jsonl.gz');print('OSNET_DONE',len(rows),count,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('journal',type=Path);p.add_argument('out',type=Path);p.add_argument('--device',default='cpu');a=p.parse_args();run(a.video,a.journal,a.out,a.device)
