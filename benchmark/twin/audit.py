"""Post-inference evaluation only. Never called by the detector or score engine."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .event_model import EventNet, metrics, predict


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False,ensure_ascii=False)+'\n')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def pixel_check(root, frames, interval=None):
    """Match decoded detections with the projected sphere separately in each view."""
    meta,src = read(root/'video.json'),read(root/'truth.json')
    gt = np.array([[p[:4] for p in channel] for channel in src['channels']],float).transpose(1,0,2)
    positions = np.asarray(frames)
    if positions.shape!=(meta['count'],4,3):
        raise ValueError('incompatible camera tracks')
    pixels = positions[:,:,:2]*[meta['width'],meta['height']]
    dist = np.linalg.norm(pixels-gt[:,:,:2],axis=2)
    seen = (gt[:,:,3]>=.4) & np.isfinite(gt[:,:,0])
    detected = positions[:,:,2]>0.
    correct = seen & detected & (dist<=np.maximum(3.,.55*gt[:,:,2]))
    ball = np.array([p is not None for p in src['scene']['xyz']])
    if interval is not None:
        sl = slice(*interval)
        seen,detected,correct,ball,gt = (a[sl] for a in (seen,detected,correct,ball,gt))
    def counts(mask):
        return dict(visible=int((seen&mask).sum()),predicted=int((detected&mask).sum()),
                    matched=int((correct&mask).sum()))
    result = dict(total=counts(np.ones_like(seen)),through_mesh=counts(np.arange(4)<2),
                  direct=counts(np.arange(4)>=2),partial=counts(seen&(gt[:,:,3]<.85)),
                  small=counts(seen&(gt[:,:,2]<=4)),large=counts(seen&(gt[:,:,2]>4)),
                  ticks=len(seen),ticksWithSource=int(ball.sum()),ticksVisible=int(seen.any(1).sum()),
                  ticksRecovered=int(correct.any(1).sum()),ticksWithTwoViews=int((correct.sum(1)>=2).sum()),
                  detectionsDuringSourceGaps=int(detected[~ball].sum()))
    return result


def pari_report(root,name='pari',suffix=''):
    """Compare each interval between ledger updates only after all predictions."""
    clip = root/name
    row, = rows(root/(name+'-tracks.jsonl'))
    prefix=name+suffix
    game = read(root/(prefix+'.check.json'))
    scene = read(clip/'truth.json')['scene']
    if game['predictionSha256']!=sha(root/(prefix+'.pred.json')):
        raise ValueError('PARI score check belongs to a different prediction')
    data = pixel_check(clip,row['frames'])
    data['scoreCheck'] = prefix+'.check.json'
    data['reconstruction'] = scene['coverage']
    data['updates'] = []
    feet = read(root/(name+'-feet.json'))
    # Post-hoc coverage only. No renderer labels are provided to serviceWindows.
    diagnostics = root/(name+'.verification.json')
    if diagnostics.exists():
        report=read(diagnostics)
        if report['tracksSHA256']!=sha(root/(name+'-tracks.jsonl')) or report['posesSHA256']!=sha(root/(name+'-feet.json')):
            raise ValueError('re-run the verification with the current detector observations')
        data['serviceCoverage']=[]
        windows = report['startWindows']
        if 'departures' in report:
            windows = [dict(t=a['t'], attempts=[dict(a, stage='departure')])
                       for a in report['departures']]
        for w in windows:
            first=round((w['t']-scene['start'])*row['fps'])
            points=scene['xyz'][first:first+int(.73*row['fps'])+1]
            for attempt in w['attempts']:
                if attempt['stage']=='formation':
                    continue
                data['serviceCoverage'].append(dict(t=w['t'],side=attempt['side'],stage=attempt['stage'],
                    sourcePositions=sum(v is not None for v in points),
                    positionsOnReceivingSide=sum(v is not None and (v[1]-10)*attempt['side']<0 for v in points),
                    observedArrivalFrames=attempt['arrivalFrames']))
    data['hashes']={str(path.relative_to(root)):sha(path) for path in
        [root/(name+'-tracks.jsonl'),root/(name+'-feet.json'),root/'ball/ball.pt',
         clip/'video.json',clip/'clock.json',*(clip/f'C{i}.mp4' for i in range(1,5))]}
    previous = 0
    for update in game['rows']:
        if update['event'] is None:
            continue
        end = round((update['scoreUpdate']-scene['start'])*row['fps'])
        part = pixel_check(clip,row['frames'],(previous,end))
        data['updates'].append(dict(event=update['event'],firstTick=previous,stopTick=end,
            score=update['referenceScore'],observedFour=sum(len(v)==4 for t,v in feet if previous<=t<end),
            matched=update['matched'],correct=update['correct'],**part))
        previous = end
    return data


def outage_test(root, held):
    torch.set_num_threads(1)
    cfg = torch.load(root/'event/event_model.pt',map_location='cpu',weights_only=True)
    net = EventNet()
    net.load_state_dict(cfg['model'])
    net.eval()
    truth = [r['winner'] for r in held]
    report = {}
    for lost in [(),(0,),(1,),(2,),(3,),(0,1),(2,3),(0,1,2,3)]:
        results = []
        for rec in held:
            x = np.asarray(rec['frames'],np.float32)
            x[:,lost,:] = [-1.,-1.,0.]
            results.append(predict(net,x,rec['mount'],rec['fps'],cfg['window'],cfg['threshold'])['winner'])
        report[','.join(f'C{k+1}' for k in lost) or 'none'] = metrics(truth,results)
    return report


def audit(root,out):
    out.mkdir(exist_ok=True,parents=True)
    corpus = root/'corpus'
    index = rows(corpus/'index.jsonl')
    tracks = rows(root/'ball/tracks.jsonl')
    predictions = rows(root/'event/predictions.jsonl')
    if not [r['id'] for r in tracks]==[r['id'] for r in predictions]==[r['id'] for r in index]:
        raise ValueError('predictions and manifest do not match')
    total,views = Counter(),Counter()
    for r in index:
        clip = corpus/r['id']
        spec = read(clip/'video.json')
        for k,cam in enumerate(spec['cameras']):
            if cam['name']!=f'C{k+1}' or cam['mesh']!=(k<2):
                raise ValueError('swapped camera order')
            views[cam['name']] += spec['count']
        total.update(p[4] for a in read(clip/'truth.json')['channels'] for p in a)
    test = [r for r in tracks if r['split']=='test']
    report = dict(physicalCapture=False,scoreEligible=False,episodes=len(index),
                  videoFiles=4*len(index),frames=sum(views.values()),perView=dict(views),
                  split=dict(Counter(r['split'] for r in index)),orientation=dict(Counter(r['mount'] for r in index)),
                  kinds=dict(Counter(r['kind'] for r in index)),fps=dict(Counter(r['fps'] for r in index)),
                  stress=sum(r['stress'] for r in index),visibility=dict(total),
                  simulatedSeconds=sum(r['count']/r['fps'] for r in index),
                  weights={p:sha(root/p) for p in ('ball/ball.pt','event/event_model.pt')},
                  ablations=outage_test(root,test))
    event = read(root/'event/metrics.json')
    detector = read(root/'ball/metrics.json')
    if report['ablations']['none']!=event['splits']['test']['decision']:
        raise ValueError('reloaded event weights disagree')
    cases = []
    summary = {}
    for r,d,row in zip(tracks,predictions,index,strict=True):
        if r['split']!='test':
            continue
        data = pixel_check(corpus/r['id'],r['frames'])
        for key,val in data.items():
            if isinstance(val,dict):
                summary.setdefault(key,Counter()).update(val)
            else:
                summary[key]=summary.get(key,0)+val
        cases.append(dict(id=r['id'],kind=r['kind'],mount=r['mount'],stress=row['stress'],
                          truth=r['winner'],prediction=d['winner'],review=d['reviewReason'],
                          correct=r['winner']==d['winner'],**data['total']))
    expected = detector['splits']['test']['all']
    if summary['total']!=dict(visible=expected['visible'],predicted=expected['detected'],matched=expected['correct']):
        raise ValueError('exported ball tracks disagree')
    report['test'] = summary
    write(out/'audit.json',report)
    write(out/'detector.json',detector)
    write(out/'event.json',event)
    with (out/'rallies.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=cases[0].keys())
        w.writeheader()
        w.writerows(cases)
    with (out/'index.jsonl').open('w') as f:
        for row in index:
            print(json.dumps({k:v for k,v in row.items() if k!='seconds'}),file=f)
    for name in ('pari','next','control','holdout'):
        if (root/(name+'.refined.check.json')).exists():
            write(out/(name+'-pixels.json'),pari_report(root,name,'.refined'))
        elif (root/(name+'.check.json')).exists():
            write(out/(name+'-pixels.json'),pari_report(root,name))
    print(len(index),'episodes',report['frames'],'frames',summary['total'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    audit(**vars(parser.parse_args()))
