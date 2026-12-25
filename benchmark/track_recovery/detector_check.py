"""Offline ablation with sparse measurements from the repository. No refitting."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from .train import dump, linear, predict, sha, source, windows, STEPS
else:
    from train import dump, linear, predict, sha, source, windows, STEPS

DIR = Path(__file__).parent
CSV = DIR.parent/'padeltracker100-results'/'frames.csv'


def score(proposals, ref, eligible):
    result = {}
    for k, step in enumerate(STEPS):
        coords = proposals[:, k]
        legal = np.all((coords >= 0) & (coords < [1920, 1080]), axis=1)
        error = np.linalg.norm(coords-ref[:,k], axis=-1)
        result[str(step)] = dict(windows=eligible, withHint=int(legal.sum()),
                                 within10=int(((error <= 10) & legal).sum()))
    return result


def compare(labels):
    lock = json.loads((DIR/'training.json').read_text())
    if sha(DIR/'search.json') != lock['weightsSha256']:
        raise ValueError('unexpected weights')
    model = json.loads((DIR/'search.json').read_text())
    xy, _ = source(labels, 'M')
    x, y, t = windows(xy, 0, len(xy))
    with CSV.open(newline='') as f:
        measurements = [r for r in csv.DictReader(f) if r['match']=='M']
    rows = {int(r['frame']):r for r in measurements}
    if len(rows) != len(measurements):
        raise ValueError('duplicate frame')
    ids = [k for k,i in enumerate(t) if i in rows]
    keys = [rows[t[k]] for k in ids]
    for k, r in zip(ids, keys):
        if (r['status'] != 'positive' or not np.allclose(x[k,-1],
                [float(r['gt_x']),float(r['gt_y'])], rtol=0, atol=.01)):
            raise ValueError('V1/V2 ground truth mismatch')
    results = {}
    for name in ('annotated','tracknetv3_detector','tracknet_then_color'):
        trial = x[ids].copy()
        if name!='annotated':
            for k, row in enumerate(keys):
                method = 'tracknetv3_detector'
                if not row[method+'_x'] and name=='tracknet_then_color':
                    method = 'color_motion'
                trial[k,-1] = [float(row[method+suffix] or 'nan') for suffix in ('_x','_y')]
        keep = np.all((trial>=0) & (trial<[1920,1080]),axis=(1,2))
        data, ref = trial[keep], y[ids][keep]
        results[name] = dict(measuredLast=int(keep.sum()),
            linear=score(linear(data, int(lock['selectedBaseline'][-1])), ref, len(keys)),
            learned=score(predict(model, data), ref, len(keys)))
        print(name, int(keep.sum()), {k:v['3'] for k,v in results[name].items() if k!='measuredLast'})
    dump(DIR/'detector-check.json',dict(game='FinalM',scoreEligible=False,
        sparseRows=len(rows),eligible=len(keys),weightsSha256=lock['weightsSha256'],
        framesSha256=sha(CSV),priorAnnotatedPositions=7,detectorPositions=1,
        offlineOnly=True,modelSelection=False,results=results))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('labels', type=Path)
    compare(p.parse_args().labels)
