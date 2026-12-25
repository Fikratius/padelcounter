"""Train on FinalF, write an immutable selection, measure FinalM separately.
PadelTracker100 v2, Bada-Nerín et al., DOI 10.5281/zenodo.17020011 (CC BY 4.0).
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

if __package__:
    from .model import features, linear, predict, H, STEPS, SCALE, HISTORY, SPAN, SCHEMA
else:
    from model import features, linear, predict, H, STEPS, SCALE, HISTORY, SPAN, SCHEMA

SHA = '5d278d17a33f852ea2524377700b6c6b6389dc70c67c64ec6d790d3464331b46'
SEED = 4127


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def dump(file, data):
    file.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf8')


def source(file, game):
    if sha(file) != SHA:
        raise ValueError('Expected unmodified PadelTracker100 v2 labels.zip')
    with zipfile.ZipFile(file) as z:
        c = json.load(z.open('2022_BCN_Final'+game+'_1_ball.json'))
    frames = {item['id']: int(Path(item['file_name']).stem.split('_')[-1]) for item in c['images']}
    if (len(set(frames.values())) != len(c['images']) or
            any((i['width'], i['height']) != (1920, 1080) for i in c['images'])):
        raise ValueError('ambiguous frame IDs or wrong resolution')
    balls = {a['id'] for a in c['categories'] if a['name'].casefold() == 'ball'}
    indexed = collections.defaultdict(list)
    for row in c['annotations']:
        if row['category_id'] in balls:
            indexed[frames[row['image_id']]].append(row)
    xy = np.full((max(frames.values())+1, 2), np.nan, np.float32)
    for idx, labels in indexed.items():
        if len(labels) != 1 or labels[0].get('attributes', {}).get('occluded'):
            continue
        x, y, w, h = labels[0]['bbox']
        if w > 0 and h > 0 and 0 <= x+w/2 < 1920 and 0 <= y+h/2 < 1080:
            xy[idx] = x+w/2, y+h/2
    return xy, dict(game='Final'+game, images=len(frames), multiBall=sum(len(v)>1 for v in indexed.values()),
                    validCentres=int(np.isfinite(xy).all(1).sum()))


def windows(xy, start, stop):
    w = np.lib.stride_tricks.sliding_window_view(xy[start:stop], SPAN, axis=0).transpose(0,2,1)
    keep = np.isfinite(w).all((1,2))
    r = w[keep]
    return r[:, :HISTORY].copy(), r[:, [HISTORY-1+h for h in STEPS]].copy(), np.where(keep)[0]+start+HISTORY-1


def metrics(pred, y):
    dist = np.linalg.norm(pred-y, axis=-1)
    return {str(h):dict(n=len(d), within10=int((d <= 10).sum()), within25=int((d <= 25).sum()),
                        medianPx=round(float(np.median(d)),3), p90Px=round(float(np.quantile(d,.9)),3))
            for h, d in zip(STEPS, dist.T)}


def primary(d):
    # Predefined selection criterion. One vote per horizon per eligible window.
    return float(np.minimum(np.linalg.norm(d, axis=2), 40.).mean())


def fit(file, out):
    import torch
    from torch import nn
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    xy, stats = source(file, 'F')
    split = int(len(xy)*.8)
    x, y, ti = windows(xy, 0, split)
    xv, yv, vi = windows(xy, split, len(xy))
    assert ti.max()+max(STEPS) < vi.min()-HISTORY+1
    stats.update(splitFrame=split, trainWindows=len(ti), valWindows=len(vi))
    base = {f'linear{k}':primary(linear(xv,k)-yv) for k in (1,2,3,4)}
    runs = []
    best = float('inf')
    for variant, noise in [('raw',0.),('jitter',1.5)]:
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        model = nn.Sequential(nn.Linear(16,64), nn.SiLU(), nn.Linear(64,48),
                              nn.SiLU(), nn.Linear(48,6))
        opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.002)
        log = []
        best_idx = -1
        for epoch in range(1,31):
            model.train()
            if epoch in (19,26):
                for g in opt.param_groups:
                    g['lr'] *= .35
            # Independent random perturbations to the history only. Do not jitter the targets.
            a, b = x.copy(), y.copy()
            flip = rng.random(len(x)) < .5
            for u in (a,b):
                u[flip,:,0] = 1920 - u[flip,:,0]
            if noise:
                a += rng.normal(size=a.shape).astype('f')*rng.uniform(0,noise,(len(x),1,1)).astype('f')
            inp = torch.from_numpy(features(a))
            truth = torch.from_numpy(((b-linear(a))/(SCALE*H)).reshape(-1,6))
            for idx in torch.randperm(len(inp)).split(512):
                err = model(inp[idx])-truth[idx]
                loss = torch.sqrt(.0004+err.square().view(-1,3,2).sum(-1)).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
            model.eval()
            with torch.no_grad():
                pred = linear(xv)+model(torch.from_numpy(features(xv))).numpy().reshape(-1,3,2)*SCALE*H
            value = primary(pred-yv)
            if not log or value < min(log):
                best_idx = epoch
            log.append(value)
            if value < best:
                best = value
                layers = [dict(weight=m.weight.detach().tolist(),bias=m.bias.detach().tolist(),
                               activation='identity' if m.out_features==6 else 'silu')
                          for m in model if isinstance(m,nn.Linear)]
                chosen = dict(schema=SCHEMA, experimental=True,scoreEligible=False,
                              source='PadelTracker100 v2. Bada-Nerín et al., CC BY 4.0. doi:10.5281/zenodo.17020011',
                              train='FinalF',selection='FinalF last 20% by time',labelsSha256=SHA,
                              variant=variant,epoch=epoch,seed=SEED,layers=layers)
                assert np.allclose(predict(chosen,xv),pred,atol=.001)
        runs.append(dict(name=variant,bestEpoch=best_idx,validationMeanClippedPx=log))
        print(variant, 'best',min(log),'epoch',best_idx,flush=True)
    out.mkdir(parents=True,exist_ok=True)
    model_path = out/'search.json'
    model_path.write_text(json.dumps(chosen,separators=(',',':'),allow_nan=False)+'\n')
    dump(out/'training.json',dict(input=stats, seed=SEED, numpy=np.__version__, torch=torch.__version__,
         baselines=base, selectedBaseline=min(base,key=base.get), validation=runs,
         selected=dict(variant=chosen['variant'],epoch=chosen['epoch'],loss=best),
         weightsSha256=sha(model_path),validationMetrics=metrics(predict(chosen,xv),yv)))
    print(stats,base,chosen['variant'],chosen['epoch'],sha(model_path),flush=True)


def evaluate(file, out):
    train = json.loads((out/'training.json').read_text())
    model_path = out/'search.json'
    if sha(model_path)!=train['weightsSha256']:
        raise ValueError('weights do not match frozen selection')
    model = json.loads(model_path.read_text())
    xy, info = source(file,'M')
    x,y,idx = windows(xy,0,len(xy))
    info['windows'] = len(idx)
    rng = np.random.default_rng(SEED+99)
    # Speed stratification from history only. Future coordinates are never used as features.
    speed = np.linalg.norm(x[:,-1]-x[:,-3],axis=1)/2
    masks = dict(all=np.ones(len(x),bool), moving=speed>=5, fast=speed>=20)
    result = {}
    for name, a in [('clean',x),('noise2px',x+rng.normal(0,2,x.shape).astype('f'))]:
        outputs = {f'linear{k}':linear(a,k) for k in (1,2,3,4)}
        outputs['learned'] = predict(model,a)
        result[name] = {section:{method:metrics(p[mask],y[mask]) for method,p in outputs.items()}
                        for section,mask in masks.items()}
        for method in (train['selectedBaseline'],'learned'):
            print(name,method,result[name]['all'][method],flush=True)
    dump(out/'evaluation.json',dict(test=info,trainedOn='FinalF',weightsSha256=sha(model_path),
          deterministicNoiseSeed=SEED+99,primaryBaseline=train['selectedBaseline'],evidence='annotated coordinates',
          overlappingWindows=True,physicalCapture=False,scoreEligible=False,results=result))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['train','test'])
    p.add_argument('labels',type=Path)
    p.add_argument('--out',type=Path,default=Path(__file__).parent)
    args=p.parse_args()
    (fit if args.stage=='train' else evaluate)(args.labels,args.out)
