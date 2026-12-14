"""Grouped cross-validation of tiny appearance embeddings. The 7 historical
rallies are the ONLY supervision. All models for a held-out rally are trained
without either view of that rally. No test threshold tuning."""
import json,sys,math,random
from pathlib import Path
import numpy as np
import cv2 as cv
import torch
from torch import nn
from torch.nn import functional as F
from stereo import ROOT,load

class Encoder(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.body=nn.Sequential(nn.Conv2d(channels,16,3,padding=1),nn.GroupNorm(4,16),nn.SiLU(),nn.Conv2d(16,24,3,stride=2,padding=1),nn.GroupNorm(4,24),nn.SiLU(),nn.Conv2d(24,32,3,stride=2,padding=1),nn.GroupNorm(4,32),nn.SiLU(),nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Linear(288,32))
        self.head=nn.Linear(32,1)
    def forward(self,x):
        z=self.body(x);return self.head(z).squeeze(1),F.normalize(z,dim=1)

def read(files):
    arr=[]
    for f in files:
        with np.load(f) as q:
            d={k:q[k] for k in q.files if k!='camera'};d['camera']=np.repeat(str(q['camera']),len(d['y']));arr.append(d)
    return {k:np.concatenate([q[k] for q in arr]) for k in arr[0]}

def tensor(d,mode):
    x=d['patch'].astype(np.float32)/255
    if mode=='temporal':x=np.concatenate([x,*[d['temporal'][:,i].astype(np.float32)/255 for i in range(2)]],axis=-1)
    return torch.from_numpy(x.transpose(0,3,1,2).copy())

def fit(x,y,train,seed=42,epochs=12):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    p=train[y[train]==1];n=train[y[train]==0]
    if len(p)<8 or len(n)<32:raise ValueError('insufficient weak supervision')
    m=Encoder(x.shape[1]);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
    # First balanced batches, then mine high-scoring training negatives.
    # Held-out crops never participate in mining or gradient updates.
    for epoch in range(epochs):
        m.train()
        if epoch>=4:
            with torch.no_grad():s=torch.cat([m(x[i])[0] for i in np.array_split(n,max(1,math.ceil(len(n)/256)))]).numpy()
            hard=n[np.argsort(-s)[:max(32,len(n)//5)]]
        else:hard=n
        for _ in range(max(8,math.ceil(len(p)/16))):
            i=np.r_[rng.choice(p,16,replace=True),rng.choice(n,16,replace=True),rng.choice(hard,16,replace=True)]
            a=x[i].clone();b=torch.tensor(y[i],dtype=torch.float32)
            if rng.random()<.5:a=a.flip(-1)
            a=(a*(.85+.30*rng.random())+torch.randn_like(a)*.008).clamp(0,1)
            logits,z=m(a);loss=F.binary_cross_entropy_with_logits(logits,b)
            # Contrastive term draws positive embeddings together without
            # assuming which specific negative object is present.
            zp=z[b==1];zn=z[b==0];center=F.normalize(zp.mean(0),dim=0)
            loss=loss+.10*((1-zp@center).mean()+F.relu(zn@center-.25).mean())
            opt.zero_grad();loss.backward();opt.step()
    m.eval();return m

def predict(m,x):
    with torch.no_grad():
        return torch.cat([m(q)[0].sigmoid() for q in x.split(256)]).numpy() if len(x) else np.array([])

def groups(d):
    return [(g,np.flatnonzero(d['group']!=g),np.flatnonzero(d['group']==g)) for g in sorted(set(d['group']))]

def grade(d,s,idx,threshold=.5,margin=.1):
    # Candidate labels are weak. Frame ranking is graded separately against
    # actual historical points using the original 15 px evaluation rule.
    y=d['y'][idx];p=s[idx];sel=p>=threshold
    out=dict(positive=int(np.sum(y==1)),negative=int(np.sum(y==0)),unknown=int(np.sum(y==-1)),tp=int(np.sum(sel&(y==1))),fp=int(np.sum(sel&(y==0))),fn=int(np.sum(~sel&(y==1))))
    # Area-equivalent diameter of the mask, NOT measured ball diameter.
    diam=2*np.sqrt(d['area'][idx]/np.pi)
    out['maskDiameterBins']={}
    for lo,hi in [(0,2),(2,4),(4,6),(6,10),(10,100)]:
        k=(diam>=lo)&(diam<hi)
        out['maskDiameterBins'][f'{lo}-{hi}']=dict(positive=int(np.sum(k&(y==1))),tp=int(np.sum(k&(y==1)&sel)),negative=int(np.sum(k&(y==0))),fp=int(np.sum(k&(y==0)&sel)))
    ref={**load(ROOT/'real13/anchors.json'),**load(ROOT/'real15/anchors.json')}
    table={}
    for i in idx:table.setdefault((str(d['camera'][i]),int(d['group'][i]),int(d['frame'][i])),[]).append(i)
    correct=wrong=missing=0
    held=set(d['group'][idx])
    for g in held:
        for cam,key in [('panasonic','1'),('gopro','2')]:
            for fr,x,z in ref[str(g)][key]:
                cs=sorted(table.get((cam,g,fr),[]),key=lambda i:-s[i])
                if not cs or s[cs[0]]<threshold or any(s[cs[0]]-s[j]<margin and math.dist(d['uv'][cs[0]],d['uv'][j])>5 for j in cs[1:]):missing+=1
                elif math.dist(d['uv'][cs[0]],(x,z))<=15:correct+=1
                else:wrong+=1
    out['markedFrames']=dict(correct=correct,wrong=wrong,missing=missing)
    return out

def run(a,b,out):
    torch.set_num_threads(2);torch.manual_seed(42);out.mkdir(parents=True,exist_ok=True)
    d=read([a,b]);y=d['y'];report=dict(modes={},limitations=['Seven historical rallies, leave-one-rally-out on both cameras, not a held-out match.','Weak candidate labels: <=3px positive, >=20px negative, intermediate ignored in training. No semantic reflection/shoe/racket labels.','Area-equivalent diameter bins are proxies, not true measured 2–10px ball diameters.','Temporal patches use the same pixel location in three consecutive frames; not yet a full moving-object sequence encoder.','Balanced training scores are uncalibrated. Fixed threshold/margin, no automatic scoring.'])
    for mode in ('single','temporal'):
        x=tensor(d,mode);s=np.full(len(y),np.nan);folds=[]
        for g,tr,te in groups(d):
            assert not set(d['group'][tr])&set(d['group'][te])
            m=fit(x,y,tr,seed=42+int(g));s[te]=predict(m,x[te]);folds.append(dict(heldOutRally=int(g),trainPositive=int(np.sum(y[tr]==1)),testPositive=int(np.sum(y[te]==1)),testNegative=int(np.sum(y[te]==0))))
            torch.save(m.state_dict(),out/f'{mode}-heldout-{g}.pt')
        if not np.all(np.isfinite(s)):raise ValueError('missing out-of-fold predictions')
        report['modes'][mode]=dict(folds=folds,**grade(d,s,np.arange(len(y))))
        np.savez_compressed(out/f'{mode}-oof.npz',score=s,camera=d['camera'],group=d['group'],frame=d['frame'],index=d['index'],uv=d['uv'])
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False));print('BALL_APPEARANCE '+json.dumps(report,allow_nan=False),flush=True)
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
