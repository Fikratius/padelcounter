"""Recompute PadelTracker100 metrics independently from frame journals and V2 labels."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from itertools import permutations
from math import dist, isfinite
from pathlib import Path
from statistics import median
from zipfile import ZipFile

TOLERANCES = (5, 10, 15)
LENGTHS = {'M': 53953, 'F': 45934}
DETECTORS = ('color_motion','yolov8n_coco','wasb_tennis','tracknetv3_detector')
CHECKSUM = '8f8e6ab3fd520c7bbeae9eff9b396265'


def load(labels_file, folder, require_four):
    with labels_file.open('rb') as stream:
        if hashlib.file_digest(stream, 'md5').hexdigest() != CHECKSUM:
            raise ValueError('expected the original Zenodo V2 labels ZIP')
    data = []
    sources = []
    models = None
    with ZipFile(labels_file) as archive:
        for sex, count in LENGTHS.items():
            match = f'2022_BCN_Final{sex}_1'
            raw = archive.read(match + '_ball.json')
            labels = json.loads(raw)
            idx = {i['id']: int(Path(i['file_name']).stem.split('_')[-1]) for i in labels['images']}
            valid = set(idx.values())
            if len(valid) != len(labels['images']) or not valid <= set(range(count)):
                raise ValueError('invalid label clock')
            ball, = [c['id'] for c in labels['categories'] if c['name'].lower() == 'ball']
            centers = defaultdict(list)
            for ann in labels['annotations']:
                if ann['category_id'] == ball:
                    x,y,w,h = ann['bbox']
                    centers[idx[ann['image_id']]].append((x+w/2, y+h/2))
            journal = (folder / (match + '-predictions.json')).read_bytes()
            shots = {int(Path(r['file_name']).stem.split('_')[-1]):r['category']
                     for r in csv.DictReader(archive.read(match+'_shots.csv').decode().splitlines(), delimiter=';')}
            run = json.loads(journal)
            targets = run['sampled']
            if len(set(targets)) != len(targets) or not set(targets) <= set(range(count)):
                raise ValueError('invalid prediction clock')
            if require_four:
                expected = [8 + (count-10)*i//299 for i in range(300)]
                if targets != expected or run['videoFrames'] != count:
                    raise ValueError('different targets or video length')
            preds = {}
            for model, records in run['predictions'].items():
                preds[model] = {r['frame']:(r['x'],r['y']) for r in records}
                if len(preds[model]) != len(records) or not preds[model].keys() <= set(targets):
                    raise ValueError('duplicate or off-target predictions')
                if not all(isfinite(x) and isfinite(y) and 0<=x<1920 and 0<=y<1080 for x,y in preds[model].values()):
                    raise ValueError('invalid coordinates')
            if models is None:
                models = list(preds)
            if set(preds) != set(models) or (require_four and set(preds) != set(DETECTORS)):
                raise ValueError('missing detector')
            sources.append(dict(match=match, ballSHA256=hashlib.sha256(raw).hexdigest(),
                                predictionsSHA256=hashlib.sha256(journal).hexdigest(),
                                lastBallFrame=max(centers), videoFrames=count,
                                missingImageIDs=sorted(set(range(count))-valid)))
            for k in targets:
                refs = centers.get(k, [])
                status = 'missing' if k not in valid else ('unknown' if not refs else ('positive' if len(refs)==1 else 'ambiguous'))
                ref = refs[0] if status=='positive' else (None,None)
                previous = centers.get(k-1, [])
                displacement = dist(ref,previous[0]) if status=='positive' and len(previous)==1 else None
                row = dict(match=sex, frame=k, status=status, gt_x=ref[0], gt_y=ref[1],
                           displacementPx=displacement, shotWindow=shots.get(k))
                for name,p in preds.items():
                    row[name+'_x'],row[name+'_y'] = p.get(k, (None,None))
                    row[name] = dist(ref,p[k]) if status=='positive' and k in p else None
                data.append(row)
    return data, models, sources


def analyze(data, models):
    pos = [r for r in data if r['status']=='positive']
    unknown = [r for r in data if r['status']=='unknown']
    counts = {s:sum(r['status']==s for r in data) for s in ('positive','unknown','missing','ambiguous')}
    stats = {}
    for m in models:
        distances = [r[m] for r in pos if r[m] is not None]
        hits = [sum(e<=t for e in distances) for t in TOLERANCES]
        unique = sum(r[m] is not None and r[m]<=10 and not any(r[o] is not None and r[o]<=10 for o in models if o!=m) for r in pos)
        stats[m] = dict(hits=hits, noCenter=len(pos)-len(distances), wrongAt10=len(distances)-hits[1],
                        beyond200=sum(e>200 for e in distances),
                        medianPx=median(distances) if distances else None, onlyAt10=unique,
                        predictionsWithoutBallLabel=sum(r[m+'_x'] is not None for r in unknown))
    pairs = []
    for first,second in permutations(models,2):
        gain = sum(r[first] is None and r[second] is not None and r[second]<=10 for r in pos)
        extra_wrong = sum(r[first] is None and r[second] is not None and r[second]>10 for r in pos)
        extra_unknown = sum(r[first+'_x'] is None and r[second+'_x'] is not None for r in unknown)
        pairs.append(dict(first=first,backup=second,extraHits=gain,extraWrong=extra_wrong,extraUnknown=extra_unknown,
                          totalHits=stats[first]['hits'][1]+gain))
    oracle = sum(any(r[m] is not None and r[m]<=10 for m in models) for r in pos)
    return dict(counts=counts, models=stats, fallbackAt10=pairs, anyCorrectAt10=oracle)


def audit(folder,labels,require_four=True):
    data,models,sources = load(labels,folder,require_four)
    results = {'sources':sources, 'tolerances':list(TOLERANCES)}
    for sex in ('M','F','all'):
        group = [r for r in data if sex=='all' or r['match']==sex]
        results[sex] = analyze(group,models)
    groups = {'under20px': lambda r:r['displacementPx'] is not None and r['displacementPx']<20,
              'atLeast20px':lambda r:r['displacementPx'] is not None and r['displacementPx']>=20,
              'noPrevious':lambda r:r['displacementPx'] is None,
              'shotWindow':lambda r:r['shotWindow'] not in (None,'0'),
              'outsideShotWindow':lambda r:r['shotWindow']=='0',
              'noShotLabel':lambda r:r['shotWindow'] is None}
    results['subgroups'] = {}
    for label,select in groups.items():
        group = [r for r in data if r['status']=='positive' and select(r)]
        results['subgroups'][label] = dict(n=len(group), hitsAt10={m:sum(r[m] is not None and r[m]<=10 for r in group) for m in models})
    if require_four:
        benchmark = json.loads((folder/'comparison.json').read_text())
        if benchmark['modelErrors'] or {r['matchId'] for r in benchmark['rows']} != {s['match'] for s in sources}:
            raise ValueError('incomplete run')
        times = defaultdict(float)
        for row in benchmark['rows']:
            sex = row['matchId'][-3]
            got = results[sex]
            for m in models:
                times[m] += row['timing'][m]
                for i,x in enumerate(row['metrics'][m]['thresholds']):
                    actual = (x['tolerancePx'],x['positiveFrames'],x['matched'],x['comparedCenters'],x['unknownLabelPredictions'])
                    expected = (TOLERANCES[i],got['counts']['positive'],got['models'][m]['hits'][i],
                                got['counts']['positive']-got['models'][m]['noCenter'],got['models'][m]['predictionsWithoutBallLabel'])
                    if actual != expected:
                        raise ValueError((sex,m,actual,expected))
        results['msPerTarget'] = {m:1000*v/len(data) for m,v in times.items()}
    with (folder/'frames.csv').open('w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys());w.writeheader();w.writerows(data)
    (folder/'audit.json').write_text(json.dumps(results,indent=2)+'\n')
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('labels',type=Path)
    parser.add_argument('--pilot',action='store_true',help='allow older two-model sampling plans')
    a=parser.parse_args()
    r=audit(a.folder,a.labels,not a.pilot)
    print(json.dumps(r['all'],indent=2))
