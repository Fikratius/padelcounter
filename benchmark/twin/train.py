"""Train the shared ball detector on temporal luma crops from all four streams."""
import argparse
from collections import Counter
import copy
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import torch
from .detector import SCHEMA, BallNet, best, scores, tracks
from .proposals import DEADLINE


@dataclass
class Clip:
    row: dict
    meta: dict
    samples: dict
    visible: np.ndarray
    positive: np.ndarray
    reasons: list

    def predict(self,net):
        self.prob = scores(net,self.samples['patches'])
        self.chosen = best(self.samples,self.prob)
        self.conf = np.zeros_like(self.visible,dtype=float)
        self.correct = np.zeros_like(self.visible)
        use = self.chosen>=0
        self.conf[use] = self.prob[self.chosen[use]]
        self.correct[use] = self.positive[self.chosen[use]]

    def export(self,threshold):
        frames = tracks(self.samples,self.meta,self.prob,self.chosen,threshold)
        return dict(id=self.row['id'],fps=self.meta['fps'],mount=self.row['mount'],
                    kind=self.row['kind'],split=self.row['split'],winner=self.row['winner'],
                    frames=frames,synthetic=True,confirmed=False,scoreEligible=False)


def load_clip(corpus,crops,row):
    folder = corpus/row['id']
    meta = json.loads((folder/'video.json').read_text())
    with np.load(crops/(row['id']+'.npz'),allow_pickle=False) as archive:
        samples = dict(archive)
    truth = json.loads((folder/'truth.json').read_text())
    if (truth['scene']['seed']!=row['seed'] or truth['scene']['winner']!=row['winner']
            or any(meta[key]!=row[key] for key in ('fps','mount','count'))):
        raise ValueError('inconsistent manifest')
    labels = [r for frame in zip(*truth['channels'],strict=True) for r in frame]
    if len(labels)!=len(samples['available']) or len(labels)!=4*meta['count']:
        raise ValueError('frame count mismatch')
    gt = np.array([label[:4] for label in labels],float)
    visible = np.isfinite(gt[:,0]) & (gt[:,3]>=.40)
    idx = samples['index']
    error = np.linalg.norm(gt[idx,:2]-samples['xy'],axis=-1)
    positive = visible[idx] & (error<=np.maximum(3.,.55*gt[idx,2]))
    return Clip(row,meta,samples,visible,positive,[r[4] for r in labels])


def measure(clips,threshold,cam=None):
    sl = slice(None) if cam is None else slice(cam,None,4)
    predicted = correct = visible = proposed = available = frames = 0
    reasons = Counter()
    for c in clips:
        hits = c.conf[sl]>=threshold
        predicted += int(hits.sum())
        correct += int((hits & c.correct[sl]).sum())
        visible += int(c.visible[sl].sum())
        frames += len(hits)
        available += int(c.samples['available'][sl].sum())
        matched = np.zeros_like(c.visible)
        matched[c.samples['index'][c.positive]] = True
        proposed += int(matched[sl].sum())
        reasons.update(c.reasons[sl])
    return dict(frames=frames,available=available,visible=visible,proposed=proposed,
                detected=predicted,correct=correct,precision=correct/max(1,predicted),
                recall=correct/max(1,visible),f1=2*correct/max(1,visible+predicted),
                proposal_recall=proposed/max(1,visible),visibility=dict(reasons))


def validate(group,net):
    for c in group:
        c.predict(net)
    conf = np.concatenate([c.conf for c in group])
    good = np.concatenate([c.correct for c in group])
    n = sum(int(c.visible.sum()) for c in group)
    candidates = []
    for threshold in np.arange(1,100)/100.:
        hits = conf>=threshold
        candidates.append((float(2*(hits&good).sum()/max(1,n+hits.sum())),float(threshold)))
    return max(candidates)


def train(corpus,crops,out,seed=502,epochs=8,resume=None,continuation=None,guard=None,pseudo=None):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rows = [json.loads(line) for line in (corpus/'index.jsonl').read_text().splitlines()]
    if any(len({r[key] for r in rows})!=len(rows) for key in ('seed','id')):
        raise ValueError('duplicate scene across splits')
    groups = {k:[] for k in ('train','val','test')}
    for row in rows:
        groups[row['split']].append(load_clip(corpus,crops,row))
    if epochs<1 or not all(groups.values()):
        raise ValueError('need positive epochs and three distinct splits')
    out.mkdir(parents=True,exist_ok=True)
    net = BallNet()
    if resume is not None:
        previous = torch.load(resume,map_location='cpu',weights_only=True)
        if previous['schema'] != SCHEMA:
            raise ValueError('incompatible Twin checkpoint')
        net.load_state_dict(previous['model'],strict=True)
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt,lambda _: 1.0)
    start_epoch = 0
    step = 0
    loss = torch.nn.BCEWithLogitsLoss()
    x = torch.from_numpy(np.concatenate([c.samples['patches'] for c in groups['train']]))
    y = torch.from_numpy(np.concatenate([c.positive for c in groups['train']]))
    if pseudo is not None:
        import hashlib
        manifest = json.loads((pseudo/'manifest.json').read_text())
        target = pseudo/'candidates.npz'
        if manifest.get('trainingEligible') is not True or manifest.get('split') != 'train':
            raise ValueError('pseudo labels require reviewed training-only admission')
        if hashlib.sha256(target.read_bytes()).hexdigest() != manifest['sha256']:
            raise ValueError('pseudo dataset hash mismatch')
        with np.load(target,allow_pickle=False) as data:
            px,py = data['patches'],data['y']
            if px.shape[1:] != tuple(x.shape[1:]) or len(px)!=len(py) or not np.isin(py,[0,1]).all():
                raise ValueError('invalid pseudo patches')
            # Bound reconstructed data to 10% of original training patches.
            rng=np.random.default_rng(seed)
            ids=rng.permutation(len(py))[:len(x)//10]
            x=torch.cat((x,torch.from_numpy(px[ids])))
            y=torch.cat((y,torch.from_numpy(py[ids].astype(bool))))
    pos,neg = torch.where(y)[0],torch.where(~y)[0]
    if not len(pos) or not len(neg):
        raise ValueError('no matched positives or negatives')
    print('train luma patches',len(x),'positive',len(pos),'negative',len(neg),flush=True)
    baseline = validate(groups['val'],net)
    print('untrained validation F1',baseline[0],flush=True)
    history = []
    best_f1 = baseline[0] if resume is not None else -1.
    if resume is not None:
        state = dict(schema=SCHEMA,model=copy.deepcopy(net.state_dict()),epoch=0,
                     threshold=baseline[1],scoreEligible=False)
        torch.save(state,out/'ball.pt')
    if continuation is not None:
        saved = torch.load(continuation,map_location="cpu",weights_only=True)
        net.load_state_dict(saved["model"],strict=True)
        opt.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"])
        start_epoch,step = saved["epoch"],saved["step"]
        state,best_f1 = saved["best"],saved["best_f1"]
        torch.save(state,out/"ball.pt")
    for epoch in range(start_epoch+1,start_epoch+epochs+1):
        net.train()
        samples = torch.cat([pos, neg[torch.randperm(len(neg))[:4*len(pos)]]])
        total = 0.
        for batch in samples[torch.randperm(len(samples))].split(256):
            if guard is not None: guard()
            crops_t = x[batch]
            if torch.rand(())<.5:
                crops_t = crops_t.flip(-1)
            opt.zero_grad(set_to_none=True)
            error = loss(net(crops_t),y[batch].float())
            error.backward()
            opt.step()
            scheduler.step()
            step += 1
            total += error.item()*len(batch)
        f1,threshold = validate(groups['val'],net)
        history.append(dict(epoch=epoch,loss=total/len(samples),val_f1=f1,threshold=threshold))
        print(history[-1],flush=True)
        if f1>best_f1:
            best_f1 = f1
            state = dict(schema=SCHEMA,model=copy.deepcopy(net.state_dict()),epoch=epoch,
                         threshold=threshold,scoreEligible=False)
            torch.save(state,out/'ball.pt')
        torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),rng=torch.get_rng_state(),epoch=epoch,step=step,best=state,best_f1=best_f1),out/'continuation.pt')
    net.load_state_dict(state['model'])
    cut = state['threshold']
    report = dict(schema=SCHEMA,seed=seed,deadline=DEADLINE,threshold=cut,best_epoch=state['epoch'],
                  untrained_validation_f1=baseline[0],train_patches=len(x),positives=len(pos),
                  history=history,synthetic=True,confirmed=False,scoreEligible=False,splits={})
    with (out/'tracks.jsonl').open('w') as tracks_out:
        for name,group in groups.items():
            for c in group:
                c.predict(net)
                print(json.dumps(c.export(cut),allow_nan=False),file=tracks_out)
            report['splits'][name] = dict(episodes=len(group),all=measure(group,cut),
                  cameras={f'C{k+1}':measure(group,cut,k) for k in range(4)})
            print(name,report['splits'][name]['all'],flush=True)
    (out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('corpus','crops','out'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--seed',type=int,default=502)
    parser.add_argument('--epochs',type=int,default=8)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--pseudo',type=Path)
    parser.add_argument('--continuation',type=Path)
    train(**vars(parser.parse_args()))
