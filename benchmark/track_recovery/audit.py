"""Check near-strike errors without exposing annotations to the model."""
import csv
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

if __package__:
    from .train import source, windows, predict, linear, metrics, sha, dump, STEPS, H
else:
    from train import source, windows, predict, linear, metrics, sha, dump, STEPS, H


def validate(labels, out):
    config = json.loads((out/'training.json').read_text())
    if sha(out/'search.json') != config['weightsSha256']:
        raise ValueError('weights mismatch')
    model = json.loads((out/'search.json').read_text())
    xy, _ = source(labels, 'M')
    x, y, t = windows(xy, 0, len(xy))
    # Observations are frozen before consulting any shot annotation.
    forecast = predict(model, x)
    baseline = linear(x, int(config['selectedBaseline'][-1]))
    with zipfile.ZipFile(labels) as z:
        recs = csv.DictReader(io.TextIOWrapper(z.open('2022_BCN_FinalM_1_shots.csv')), delimiter=';')
        shots = {int(Path(r['file_name']).stem.split('_')[1]) for r in recs if r['has_shot']=='1'}
    in_window = np.isin(t[:,None]+np.arange(0,7), list(shots)).any(axis=1)
    # Non-overlapping rows sample the same game, not additional matches.
    unique, until = [], -1
    for i, frame in enumerate(t):
        if frame - 7 > until:
            unique.append(i)
            until = frame + 6
    # A full-history least squares line is an additional smoothing control.
    times = np.arange(-7,1, dtype=np.float32)
    mean = x.mean(1, keepdims=True)
    u = times-times.mean()
    slope = ((x-mean)*u[None,:,None]).sum(1,keepdims=True) / np.sum(u*u)
    ls = mean + (H-times.mean())*slope
    pred = dict(learned=forecast,linear=baseline,leastSquares8=ls,
                stationary=np.repeat(x[:,-1:],3,axis=1))
    subsets = {'all':slice(None),'disjoint':unique,'nearShot':in_window}
    report = {'weightsSha256':config['weightsSha256'],'sameGameAsEvaluation':True,
              'scoreEligible':False,'subsets':{name:{k:metrics(q[ind],y[ind]) for k,q in pred.items()}
                                               for name,ind in subsets.items()}}
    dump(out/'audit.json', report)
    for name, part in report['subsets'].items():
        print(name, part['learned']['3']['n'], {k:round(100*v['3']['within10']/v['3']['n'],2)
                                              for k,v in part.items()})


if __name__=='__main__':
    validate(Path(sys.argv[1]),Path(__file__).parent)
