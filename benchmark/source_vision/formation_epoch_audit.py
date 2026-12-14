"""Sparse original-image clothing cue census, not biometric identity.
Inspect current pair formation independently of expected score or teams."""
import argparse,json,os
from pathlib import Path
import cv2 as cv
import numpy as np
from players import YoloPlayerProposals
from player_far_crop_ab import extra_far,merge

def shirt(im,box):
    x,y,w,h=box
    a=im[max(0,int(y+h*.22)):min(im.shape[0],int(y+h*.49)),max(0,int(x+w*.28)):min(im.shape[1],int(x+w*.72))]
    if a.size<60:return None,{}
    hsv=cv.cvtColor(a,cv.COLOR_BGR2HSV);H,S,V=hsv.transpose(2,0,1)
    masks={'red':((H<=6)|(H>=170))&(S>=100)&(V>=65),
           'orange':(H>=7)&(H<=24)&(S>=100)&(V>=80),
           'white':(S<=65)&(V>=145),'black':V<=75}
    f={k:float(v.mean()) for k,v in masks.items()}
    ranked=sorted(f,key=lambda k:-f[k]);k=ranked[0]
    return (k if f[k]>=.35 and f[k]-f[ranked[1]]>=.14 else None),f
def run(a):
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
    det=YoloPlayerProposals(json.loads(a.calibration.read_text())[0],a.weights,'mps')
    cap=cv.VideoCapture(str(a.video));fps=cap.get(cv.CAP_PROP_FPS);total=cap.get(cv.CAP_PROP_FRAME_COUNT)/fps
    ts=sorted(set([float(t) for t in range(0,int(total),60)]+[709.,2810.,2207.,177.6])) if not a.window else list(np.arange(*a.window))
    out=[]
    try:
        for t in ts:
            fr=round(t*fps);cap.set(cv.CAP_PROP_POS_FRAMES,fr)
            ok,im=cap.read()
            if not ok or abs(cap.get(cv.CAP_PROP_POS_FRAMES)-fr-1)>.5:raise ValueError('frame mismatch')
            full=cv.resize(im,(1500,810));ps=merge(det.detect(full),extra_far(det,im,full))
            obs=[]
            for p in ps:
                k,f=shirt(full,p['box'])
                obs.append(dict(xy=p['xy'],side=p['side'],shirtCue=k,scores=f,box=p['box'],confidence=p['score']))
            # Only unique four-color formations, not a forced four-player output.
            good=[q for q in obs if q['shirtCue'] is not None]
            formation=None
            if len(good)==4 and len({q['shirtCue'] for q in good})==4 and sum(q['side']==-1 for q in good)==2:
                formation=[sorted(q['shirtCue'] for q in good if q['side']==s) for s in (-1,1)]
            r=dict(t=t,frame=fr,observations=obs,formation=formation,confirmed=False)
            out.append(r);print(t,formation,flush=True)
    finally:cap.release()
    a.out.write_text(json.dumps(dict(samples=out,scoreEligible=False,limitations=['Sparse source-image color cues, not identity proof.','No true product-view pixels.','A different pair composition may indicate a new game or session; cannot infer exact score/reset time.']),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('video','weights','calibration','out'):p.add_argument(k,type=Path)
    p.add_argument('--window',type=float,nargs=3,metavar=('START','END','STEP'));run(p.parse_args())
