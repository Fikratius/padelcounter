"""Memory-bounded Twin BallNet inference. Retain tracks, never a match of crops.

Only the pixel directory, validation-independent model and delivery clocks
are read. Keep three frames of temporal context *across* inference batches.
"""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .detector import BallNet, SCHEMA, scores
from .players import Formation
from .proposals import candidates, decode


def channel(root, k, meta, clock, net, threshold, batch=4096):
    history = deque(maxlen=3)
    formation = Formation(meta)
    result = np.full((meta['count'],3),[-1.,-1.,0.],dtype=np.float64)
    scale = [meta['width'],meta['height']]
    ids, dots, crops = [], [], []

    def flush():
        if not crops:
            return
        prob = scores(net,np.asarray(crops,np.uint8))
        # A tick never straddles batches. As in detector.best, ties pick the
        # first proposal in extraction order, not the brighter camera.
        idx = np.asarray(ids)
        order = np.argsort(-prob,kind='stable')
        _, first = np.unique(idx[order],return_index=True)
        chosen = order[first]
        take = chosen[prob[chosen] >= threshold]
        result[idx[take],:2] = np.asarray(dots,np.float32)[take]/scale
        result[idx[take],2] = prob[take]
        ids.clear()
        dots.clear()
        crops.clear()

    for i,frame in decode(root,k,meta,clock):
        if frame is None:
            history.clear()
            continue
        formation.push(k,i,frame)
        for x,y,crop in candidates(frame,history):
            ids.append(i)
            dots.append((x,y))
            crops.append(crop)
        history.append(frame)
        if len(crops)>=batch:
            flush()
        if (i+1)%30000==0:
            print(f'C{k+1} processed {i+1} frames',flush=True)
    flush()
    return result, dict(formation.output)


def worker(args):
    root,k,meta,clock,model = args
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    state = torch.load(model,map_location='cpu',weights_only=True)
    if state['schema'] != SCHEMA:
        raise ValueError('incompatible detector')
    net = BallNet()
    net.load_state_dict(state['model'])
    return channel(root,k,meta,clock,net,state['threshold'])


def infer(root, model, workers=2):
    meta = json.loads((root/'video.json').read_text())
    clocks = json.loads((root/'clock.json').read_text())
    if len(clocks)!=4 or [c['name'] for c in meta['cameras']]!=['C1','C2','C3','C4']:
        raise ValueError('expected four camera clocks')
    jobs = [(root,k,meta,clock,model) for k,clock in enumerate(clocks)]
    if workers==1:
        results = list(map(worker,jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(worker,jobs))
    # Merge across views before suppressing overlapping silhouettes.
    formation = Formation(meta)
    for _, proposals in results:
        for key,rows in proposals.items():
            formation.output[key].extend(rows)
    tracks = np.stack([r for r,_ in results],axis=1).round(7).tolist()
    return (dict(id=root.name, fps=meta['fps'], mount=meta['mount'], frames=tracks,
                 synthetic=meta['synthetic'], confirmed=False, scoreEligible=False),
            formation.rows())


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for field in ('pixels','model','out','feet'):
        ap.add_argument(field,type=Path)
    ap.add_argument('--workers',type=int,choices=(1,2,3,4),default=2)
    args = ap.parse_args()
    if args.out.exists() or args.feet.exists() or args.out.resolve()==args.feet.resolve():
        ap.error('expected distinct fresh outputs')
    record,feet = infer(args.pixels,args.model,args.workers)
    for file,value in ((args.out,record),(args.feet,feet)):
        with file.open('x') as f:
            print(json.dumps(value,allow_nan=False),file=f)
