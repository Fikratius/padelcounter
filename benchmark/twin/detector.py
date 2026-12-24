"""Tiny temporal patch detector. Inference uses only C1..4.mp4, video.json and clock.json."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from .proposals import extract

SCHEMA = 'swoosh-twin-ball-v1'


class BallNet(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(3,12,3,2,1), nn.BatchNorm2d(12), nn.ReLU(),
            nn.Conv2d(12,20,3,2,1), nn.BatchNorm2d(20), nn.ReLU(),
            nn.Conv2d(20,24,3,2,1), nn.BatchNorm2d(24), nn.ReLU(),
            nn.Flatten(), nn.Linear(96,1))

    def forward(self,x):
        return super().forward(x.float()/127.5-1.).flatten()


@torch.no_grad()
def scores(net, crops):
    net.eval()
    if not len(crops):
        return np.empty(0,np.float32)
    return torch.cat([net(x).sigmoid() for x in torch.from_numpy(crops).split(512)]).numpy()


def best(samples, confidence):
    """Choose one proposal per captured image, irrespective of label availability."""
    idx = samples['index']
    order = np.argsort(-confidence,kind='stable')
    keys, first = np.unique(idx[order],return_index=True)
    by_frame = np.full(len(samples['available']),-1,np.int32)
    by_frame[keys] = order[first]
    return by_frame


def top_candidates(samples, meta, confidence, k=3, threshold=.1):
    """Shadow export only: retain ranked alternatives without changing tracks."""
    if k < 1 or not 0 <= threshold <= 1:
        raise ValueError('invalid candidate settings')
    result = [[] for _ in samples['available']]
    for i in np.argsort(-confidence, kind='stable'):
        j = int(samples['index'][i])
        if not samples['available'][j] or len(result[j]) >= k or confidence[i] < threshold:
            continue
        x,y = samples['xy'][i]/[meta['width'],meta['height']]
        result[j].append([float(x),float(y),float(confidence[i])])
    return [result[i:i+4] for i in range(0,len(result),4)]


def tracks(samples, meta, confidence, chosen, threshold):
    result = np.full((len(chosen),3),[-1.,-1.,0.],np.float64)
    ids = np.flatnonzero((chosen>=0) & samples['available'])
    selected = ids[confidence[chosen[ids]]>=threshold]
    result[selected,:2] = samples['xy'][chosen[selected]]/[meta['width'],meta['height']]
    result[selected,2] = confidence[chosen[selected]]
    return result.reshape(-1,4,3).round(7).tolist()


def infer(root, model, feet_out=None, candidates_out=None):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    state = torch.load(model,map_location='cpu',weights_only=True)
    if state['schema']!=SCHEMA:
        raise ValueError('incompatible detector')
    net = BallNet()
    net.load_state_dict(state['model'])
    root = Path(root)
    meta = json.loads((root/'video.json').read_text())
    observer = None
    if feet_out is not None:
        from .players import Formation
        observer = Formation(meta)
    samples = extract(root,observer)
    if observer is not None:
        feet_out.write_text(json.dumps(observer.rows(),allow_nan=False)+'\n')
    prob = scores(net,samples['patches'])
    if candidates_out is not None:
        candidates_out.write_text(json.dumps(dict(frames=top_candidates(samples,meta,prob),scoreEligible=False),allow_nan=False))
    frames = tracks(samples,meta,prob,best(samples,prob),state['threshold'])
    return dict(id=root.name, fps=meta['fps'], mount=meta['mount'], frames=frames,
                synthetic=meta['synthetic'], confirmed=False, scoreEligible=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode',type=Path)
    parser.add_argument('model',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--feet',type=Path,help='also export observed player positions in the same pass')
    parser.add_argument('--candidates',type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(infer(args.episode,args.model,args.feet,args.candidates),allow_nan=False)+'\n')
