"""Offline decisions for presegmented detector tracks. No game clock or score input."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .event_model import SCHEMA, EventNet, predict


def decide_segment(net,frames,mount,fps,window,threshold):
    """Keep the original forecast for diagnostics, veto a completely blind final window."""
    pred = predict(net,frames,mount,fps,window,threshold)
    age = None
    if len(frames):
        seen = np.flatnonzero((np.asarray(frames)[:,:,2]>0).any(1))
        if len(seen):
            age = int(len(frames)-1-seen[-1])
    stale = age is not None and age>=window*(fps//50)
    return dict(pred,unfiltered=pred['winner'],lastSeenAgeSeconds=None if age is None else age/fps,
                winner=None if stale else pred['winner'],
                reviewReason='blind_final_window' if stale else pred['reviewReason'])


def apply_model(path,weights,out):
    torch.set_num_threads(1)
    cfg = torch.load(weights,map_location='cpu',weights_only=True)
    if cfg['schema']!=SCHEMA or cfg['scoreEligible']:
        raise ValueError('incompatible event model')
    net = EventNet()
    net.load_state_dict(cfg['model'])
    net.eval()
    if out.resolve() in (path.resolve(),weights.resolve()):
        raise ValueError('output would overwrite input')
    with path.open() as inp, out.open('w') as stream:
        for line in inp:
            r = json.loads(line)
            pred = decide_segment(net,r['frames'],r['mount'],r['fps'],cfg['window'],cfg['threshold'])
            print(json.dumps(dict(id=r['id'],**pred),allow_nan=False),file=stream)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path)
    parser.add_argument('weights',type=Path)
    parser.add_argument('out',type=Path)
    apply_model(**vars(parser.parse_args()))
