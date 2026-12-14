"""Controlled tiny-target stress test, using real weak-negative backgrounds.
Synthetic diameter is known, unlike the archived color-mask area. The results
measure simulated target recognition, NOT real ball recall at that diameter.
"""
import json,sys
from pathlib import Path
import cv2 as cv
import numpy as np
import torch
from ball_appearance_train import read,tensor,Encoder,groups,predict

def render(background,diameter,seed,contrast=1.,blur=.65,velocity=(2.,1.)):
    rng=np.random.default_rng(seed)
    h,w=background.shape[:2];offset=rng.uniform(-.45,.45,2)
    yy,xx=np.mgrid[:h,:w].astype(np.float32);cx=(w-1)/2+offset[0];cy=(h-1)/2+offset[1]
    # Supersampled circular target, convolved with a nominal PSF and exposure
    # smear. The same background is used in three frames. Not real sensor data.
    col=np.array([40.,190.,205.],np.float32)
    bg=background.astype(np.float32);frames=[]
    for step in (-1,0,1):
        alpha=np.zeros((h,w),np.float32)
        for exposure in np.linspace(-.30,.30,5):
            for a in (-.375,-.125,.125,.375):
                for b in (-.375,-.125,.125,.375):
                    alpha+=((xx+a-cx-(step+exposure)*velocity[0])**2+(yy+b-cy-(step+exposure)*velocity[1])**2<=(diameter/2)**2)
        alpha=cv.GaussianBlur(alpha/80,(0,0),blur)*contrast
        frames.append(np.clip(bg*(1-alpha[...,None])+col*alpha[...,None],0,255).astype(np.uint8))
    return frames[1],np.stack([cv.absdiff(frames[1],frames[0]),cv.absdiff(frames[1],frames[2])])

def run(a,b,weights,out):
    torch.set_num_threads(2);d=read([a,b]);out.mkdir(parents=True,exist_ok=True)
    stats={m:{str(k):dict(n=0,accepted=0,pairedRankWins=0,backgroundAccepted=0) for k in (2,3,4,6,8,10)} for m in ('single','temporal')}
    for g,tr,te in groups(d):
        # Held-out backgrounds only. Fix samples once for both modes.
        rng=np.random.default_rng(900+int(g));neg=te[d['y'][te]==0]
        if not len(neg):continue
        neg=rng.choice(neg,min(80,len(neg)),replace=False)
        for k in (2,3,4,6,8,10):
            patches=[];diff=[]
            for j,i in enumerate(neg):
                p,t=render(d['patch'][i],k,seed=int(g)*10000+j,contrast=.70,blur=.65)
                patches.append(p);diff.append(t)
            positive=dict(patch=np.asarray(patches),temporal=np.asarray(diff))
            # Matched unchanged background with original temporal context.
            negative=dict(patch=d['patch'][neg],temporal=d['temporal'][neg])
            for mode in ('single','temporal'):
                x=tensor(positive,mode);y=tensor(negative,mode);model=Encoder(x.shape[1])
                model.load_state_dict(torch.load(weights/f'{mode}-heldout-{g}.pt',map_location='cpu',weights_only=True));model.eval()
                s=predict(model,x);q=predict(model,y);z=stats[mode][str(k)]
                z['n']+=len(s);z['accepted']+=int(np.sum(s>=.5));z['pairedRankWins']+=int(np.sum(s>q));z['backgroundAccepted']+=int(np.sum(q>=.5))
    report=dict(results=stats,limitations=['Rendered balls with known nominal diameter on real weak-negative image patches from held-out rallies; this is a simulation, not real diameter-labeled recall.','Fixed color, blur, contrast and motion are simplified, not calibrated for OV9281. Background temporal context differs from stationary background in rendered sequence.','No held-out backgrounds used for model training or threshold tuning. The threshold is uncalibrated.'])
    (out/'stress.json').write_text(json.dumps(report,indent=2));print('BALL_DIAMETER_STRESS '+json.dumps(report),flush=True)
if __name__=='__main__':run(*map(Path,sys.argv[1:5]))
