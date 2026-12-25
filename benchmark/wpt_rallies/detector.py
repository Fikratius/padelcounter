"""Learn a small candidate classifier and a centre offset on the women's final only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..track_recovery.train import source, dump, sha
from .extract import K

VIDEO_F = 'ae0df5e0c3852d087f2972087198d1170f63b48edd3f2e92e5c917d9b66b93ad'
SEED = 52769
TRAIN = 34000
VALID = 36747


def read(path):
    m = json.loads((path/'complete.json').read_bytes())
    x,p = [np.load(path/(k+'.npy'),mmap_mode='r') for k in ('patches','positions')]
    if x.shape!=(m['n'],K,16,16,5) or p.shape!=(m['n'],K,2) or m['mask']!=[512,256]:
        raise ValueError('incomplete or unmasked cache')
    return x,p,m


class Ball(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(5,10,4,stride=2,padding=1),nn.ReLU(),
                                 nn.Conv2d(10,12,3,stride=2,padding=1),nn.ReLU(),
                                 nn.Flatten(),nn.Linear(192,24),nn.ReLU(),nn.Linear(24,3))

    def forward(self,x):
        raw = (x.float()-128.)/52.
        arr = torch.cat((raw[...,:3],raw[...,:2]-raw[...,3:]),-1)
        return self.net(arr.permute(0,3,1,2))


def restore(weights):
    w = json.loads(weights.read_text())
    if w['schema']!='swoosh-wpt-ball-v1' or w['source']!=VIDEO_F:
        raise ValueError('unknown model')
    net = Ball()
    net.load_state_dict({k:torch.tensor(v) for k,v in w['state'].items()})
    return net.eval()


@torch.no_grad()
def detect(net,x,p):
    y = np.empty((*x.shape[:2],3),np.float32)
    for i in range(0,len(x),128):
        batch=torch.from_numpy(x[i:i+128].copy()).flatten(0,1)
        raw=net(batch).numpy().reshape(-1,K,3)
        y[i:i+len(raw)] = raw
    y[...,1:] = p+np.clip(y[...,1:]*8,-12,12)
    return y


def fit(folder,labels,output):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(SEED)
    x,p,m = read(folder)
    if m['sha256']!=VIDEO_F:
        raise ValueError('training restricted to FinalF')
    truth,_ = source(labels,'F')
    offset = truth[:TRAIN,None]-p[:TRAIN]
    d = np.linalg.norm(offset,axis=2)
    pos = np.flatnonzero(d<=11)
    neg = np.flatnonzero(d>=20)
    pool = np.concatenate([pos,rng.choice(neg,3*len(pos),replace=False)])
    xb = torch.from_numpy(x[:TRAIN].reshape(-1,16,16,5)[pool])
    target = torch.from_numpy(offset.reshape(-1,2)[pool]/8.)
    positive = torch.from_numpy(d.ravel()[pool]<=11)
    net = Ball()
    opt = torch.optim.AdamW(net.parameters(),lr=.003)
    ids = np.arange(VALID,len(x),4)
    ids = ids[np.isfinite(truth[ids,0])]
    best = -1
    log=[]
    for epoch in range(1,8):
        net.train()
        for b in torch.randperm(len(pool)).split(384):
            y = net(xb[b])
            use = positive[b]
            loss = nn.functional.binary_cross_entropy_with_logits(y[:,0],use.float())
            if use.any():
                loss = loss+nn.functional.smooth_l1_loss(y[use,1:],target[b][use])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        scores = detect(net.eval(),x[ids],p[ids])
        z = scores[np.arange(len(ids)),scores[:,:,0].argmax(1),1:]
        distance = np.linalg.norm(z-truth[ids],axis=1)
        hits = int((distance<=10).sum())
        log.append(dict(epoch=epoch,hits=hits,windows=len(ids)))
        print(log[-1],flush=True)
        if hits>best:
            state = {k:t.tolist() for k,t in net.state_dict().items()}
            chosen,best = epoch,hits
    output.mkdir(parents=True,exist_ok=False)
    weights=output/'detector.json'
    weights.write_text(json.dumps(dict(schema='swoosh-wpt-ball-v1',source=VIDEO_F,state=state),
                                  separators=(',',':'),allow_nan=False)+'\n')
    dump(output/'fit.json',dict(seed=SEED,source=VIDEO_F,labels=sha(labels),trainEnd=TRAIN,validationStart=VALID,
         every=4,positives=len(pos),negatives=len(pool)-len(pos),selection=log,epoch=chosen,
         detectorSha256=sha(weights),scoreEligible=False))


def infer(folder,weights,output):
    torch.set_num_threads(1)
    x,p,_ = read(folder)
    out = detect(restore(weights),x,p)
    np.save(output,out)


if __name__=='__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('mode',choices=('fit','infer'))
    a.add_argument('folder',type=Path)
    a.add_argument('input',type=Path)
    a.add_argument('output',type=Path)
    opts=a.parse_args()
    (fit if opts.mode=='fit' else infer)(opts.folder,opts.input,opts.output)
