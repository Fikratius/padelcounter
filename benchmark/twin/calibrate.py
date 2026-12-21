"""Fit per-axis localization RMS by confidence and optics on matched validation detections."""
import argparse
import json
import math
from pathlib import Path


def fit(corpus,tracks):
    sq = {key:[] for key in ('mesh','direct','mesh_high','direct_high')}
    index = {x['id'] for x in map(json.loads,(corpus/'index.jsonl').read_text().splitlines()) if x['split']=='val'}
    for r in map(json.loads,tracks.read_text().splitlines()):
        if r['split']!='val':
            continue
        if r['id'] not in index:
            raise ValueError('track is duplicated or not a validation episode')
        index.remove(r['id'])
        root = corpus/r['id']
        spec = json.loads((root/'video.json').read_text())
        labels = json.loads((root/'truth.json').read_text())['channels']
        for i,frame in enumerate(r['frames']):
            for k,(u,v,p) in enumerate(frame):
                x,y,d,a,_ = labels[k][i]
                if not p or a<.4:
                    continue
                err = math.hypot(u*spec['width']-x,v*spec['height']-y)
                if err<=max(3.,.55*d):
                    key = ('mesh' if k<2 else 'direct')+('_high' if p>.99 else '')
                    sq[key].append(err**2)
    if index:
        raise ValueError('incomplete validation tracks')
    return dict(schema='twin-sigma-v1',split='val',high=.99,
                groups={k:dict(n=len(v),sigmaPx=math.sqrt(sum(v)/(2*len(v))) if len(v)>=100 else 1.)
                        for k,v in sq.items()})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('corpus','tracks','out'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(fit(args.corpus,args.tracks),indent=2,allow_nan=False)+'\n')
