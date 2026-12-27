"""Transfer weak, silent court-only timing supervision between two PLAI recordings.

Train on contiguous five-minute sections of 152, using only approximate stop
times from visual review. Model, threshold and folds are frozen before loading
219. No point values, winner identities, overlay data or target counts.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from benchmark.plai_ball import drive, ends, joint, pixels
from benchmark.plai_blind.replay import probe, save, sha
from benchmark.plai_blind.verify import _align
from benchmark.plai_input.intake import private_path
from .plai_silent import PINS, TRAIN, TEST

FROZEN = Path(__file__).resolve().parents[1]/'research/plai-referee-dec27/stops-152.json'
FROZEN_SHA = 'd17f67fed3e1e367e24d9c52e01dda7bb674466d3359b6eb2f94b94eddf5e43a'
LONG_FROZEN = FROZEN.with_name('stops-152-extended.json')
LONG_SHA = 'e2642701f99430d45268fdc58816c0243579ae2cd5001becc2059c740a303c50'
SOURCE = TRAIN[0]
BLOCKS = ((600,900),(900,1200))
# Pool the final two sections because of a long off-court break.
EXTENDED = tuple((i,i+300) for i in range(600,1800,300)) + ((1800,2400),)
VERSION = 'plai-court-stops-v1'


def signals(stream):
    scores,mini,cuts,hz = stream
    if (hz!=30 or len(cuts) or abs(len(mini)-len(scores)/5)>1 or
            not np.isfinite(scores).all()):
        raise ValueError('requires one continuous 30 Hz recording')
    power = joint.power(mini)
    cleaned,speed = drive.moving(scores,hz)
    # 6 Hz per-half activity plus observed ball speed and support. No clocks,
    # absolute event index, court colours, kit labels or team priors.
    count = min(len(mini),len(speed)//5)
    vmax = speed[:count*5].reshape(-1,5)
    features = [power[:count],vmax.max(1), (vmax>12).mean(1), (vmax>0).mean(1)]
    y,x = np.indices((90,160))
    court = (abs(x-80)<(y*.42+21))&(y>=20)&(y<78)
    # Motion of foreground pixels and their area by depth. Compute in batches.
    for band in (court&(y<43),court&(y>=43)&(y<63),court&(y>=63)):
        view = mini[:count,:,:,0][:,band].astype(np.int16)
        base = np.median(view[::30],axis=0)
        features.extend([(np.abs(np.diff(view,axis=0,prepend=view[:1]))>10).sum(axis=1),
                         (np.abs(view-base)>24).sum(axis=1)])
    return np.column_stack(features).astype(float),cleaned


def features(raw):
    """Normalize within camera. Each example has 6 s lead-in and 6 s follow-up."""
    x = np.log1p(raw)
    center = np.median(x,axis=0)
    scale = np.maximum(.25,np.quantile(x,.90,axis=0)-np.quantile(x,.10,axis=0))
    z = np.clip((x-center)/scale,-3.,3.)
    running = np.vstack((np.zeros(z.shape[1]),np.cumsum(z,axis=0)))
    frames = np.arange(36,len(z)-36,3)
    parts = []
    for left,right in ((0,6),(6,18),(18,36)):
        pre = (running[frames-left]-running[frames-right])/(right-left)
        post = (running[frames+right]-running[frames+left])/(right-left)
        parts.extend([pre,post,pre-post])
    return frames/6.,np.column_stack(parts)


def peaks(t,y,threshold):
    # Local maxima on a half-second grid. Separate genuine restarts.
    return t[find_peaks(y,height=threshold,distance=12)[0]]


def _quality(pred,times):
    pairs = _align([dict(t=x) for x in times],[dict(t=x) for x in pred],2.)
    matched = sum(i is not None and j is not None for i,j in pairs)
    return dict(weakEnds=len(times),detections=len(pred),withinTwoSeconds=matched)


def fit(raw,rows, *, extended=False):
    """Fixed ridge, no hyperparameter search on the evaluation recording."""
    blocks = EXTENDED if extended else BLOCKS
    t,x = features(raw)
    times = np.asarray([r['t'] for r in rows],float)
    if (not np.isfinite(times).all() or np.any(np.diff(times)<=0)
            or np.any(times<blocks[0][0]) or np.any(times>=blocks[-1][1])):
        raise ValueError('unordered or out-of-block training annotations')
    parts = []
    for begin,end in blocks:
        use = (t>=begin+6)&(t<end-6)
        local = times[(times>=begin+6)&(times<end-6)]
        if len(local)<5 or use.sum()<300:
            raise ValueError('not enough independently reviewed stops')
        distance = np.abs(t[use,None]-local).min(axis=1)
        parts.append((x[use],t[use],local,distance))

    def solve(groups):
        a,b = (np.concatenate([part[k] for part in groups]) for k in (0,3))
        # Positive-unlabelled contrast. The reference does not enumerate
        # every point. Use the entire population, never assign a negative.
        p,n = a[b<=1],a
        delta = p.mean(0)-n.mean(0)
        w = np.linalg.solve(np.cov(a.T)+.25*np.eye(a.shape[1]),delta)
        if delta@w<1e-6:
            raise ValueError('unidentifiable motion')
        w /= delta@w
        bias = -float(n.mean(0)@w)
        # Anchor the operating point only to the training positives.
        # Each label has about one second of timing uncertainty.
        strength = [np.max((z@w+bias)[np.abs(clock-t)<=1])
                    for z,clock,lbl,_ in groups for t in lbl]
        threshold = np.quantile(strength,.2)
        return w,bias,float(threshold)

    folds = []
    for i,(z,clock,lbl,_) in enumerate(parts):
        w,b,threshold = solve(parts[:i]+parts[i+1:])
        folds.append(_quality(peaks(clock,z@w+b,threshold),lbl))
    w,b,threshold = solve(parts)
    return dict(schema=VERSION,sourceSha256=PINS[SOURCE][0],weakStops=len(rows),
                folds=folds,weights=w.tolist(),bias=b,threshold=threshold,
                winnerLabels=False,referenceVerified=False,scoreEligible=False,
                audioUsed=False,overlayMasked=True,wallMasked=True)


def infer(raw,model):
    if (model.get('schema')!=VERSION or model.get('sourceSha256')!=PINS[SOURCE][0]
            or model.get('winnerLabels') is not False):
        raise ValueError('invalid transfer model')
    t,x = features(raw)
    logits = x@np.array(model['weights'])+model['bias']
    if not np.isfinite(logits).all() or not np.isfinite(model['threshold']):
        raise ValueError('non-finite model')
    return peaks(t,logits,model['threshold'])


def read(path,source):
    path = private_path(path)
    if sha(path)!=PINS[source][0]:
        raise ValueError('wrong video')
    duration,n = probe(path)
    data = pixels.extract(path,duration,n)
    if sha(path)!=PINS[source][0] or len(data[0])!=n:
        raise ValueError('changed or incomplete video')
    return data,duration


def predict(stream,duration,model,digest):
    from . import plai_score as ps
    if hashlib.sha256((json.dumps(model,sort_keys=True,separators=(',',':'))+'\n').encode()).hexdigest()!=digest:
        raise ValueError('model changed after fit')
    raw,cleaned = signals(stream)
    stops = infer(raw,model)
    scores,mini,cuts,hz = stream
    windows = []
    observed = np.flatnonzero(cleaned[:,:,0].max(axis=1)>-100)
    for t in stops:
        end = round(t*hz)
        # Travel is estimated on the last observed flight, never on an
        # interpolated position at the model's predicted stop.
        hit = observed[(observed<=end)&(observed>=end-2*hz)]
        last = int(hit[-1]) if len(hit) else end
        windows.append((last-3*hz,last,0))
    votes = ps.classify(windows,hz,mini,cuts,json.loads(ps.WEIGHTS.read_bytes()))
    stats = joint.combine(votes,windows,cleaned,joint.power(mini),hz)
    votes = drive.classify(votes,windows,cleaned,hz)
    for t,row in zip(stops,votes,strict=True):
        row.update(t=float(t))
    rules = dict(format='golden',setsToWin=2)
    appearance = ends.analyse(mini,cuts,hz)
    change = not appearance['fixedEndsLikely']
    points = ps.project(votes,rules,[],change_ends=change)
    card = ps.scorecard.build(points,rules,change_ends=change)
    progress = ps.score_progress(points,rules)
    return dict(schema='plai-blind-prediction-v1',method='plai-transfer-v1',points=points,
                scorecard=card,projectedFromZero=progress,rules=rules,videoSha256=PINS[TEST][0],
                duration=duration,videoPackets=len(scores),samples=len(scores),
                modelSha256=digest,appearance=appearance,changeEnds=change,cuts=[],
                flight=dict(**stats,openTail=False),continuous=True,mask=list(ps.MASK),
                wallMask=list(ps.WALL),overlayMasked=True,audioUsed=False,
                manual=False,referenceProvided=False,sourceIdentityVerified=True,
                teamMappingVerified=False,zeroStart=False,complete=False,estimated=True,
                heldOut=False,scoreEligible=False,scoreCertified=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--extended',action='store_true')
    p.add_argument('--training-video',type=Path)
    p.add_argument('--visual-stops',type=Path)
    p.add_argument('evaluation_video',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    if bool(a.training_video)!=bool(a.visual_stops):
        p.error('supply both training inputs or use the frozen model')
    out = private_path(a.out)
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    if a.training_video:
        rows = json.loads(private_path(a.visual_stops).read_bytes())
        training,_ = read(a.training_video,SOURCE)
        raw,_ = signals(training)
        del training
        model = fit(raw,rows,extended=a.extended)
    else:
        weights,pin = (LONG_FROZEN,LONG_SHA) if a.extended else (FROZEN,FROZEN_SHA)
        if sha(weights)!=pin:
            raise ValueError('changed training artifact')
        model = json.loads(weights.read_bytes())
    seal = save(model,out/'fit.json')
    print(json.dumps(dict(frozen=seal,weakStops=model['weakStops'],folds=model['folds'])),flush=True)
    evaluation,duration = read(a.evaluation_video,TEST)
    doc = predict(evaluation,duration,model,seal)
    from .plai_score import _summary
    summary = _summary(doc,save(doc,out/'transfer.json'))
    save({'forecasts':{'transfer':summary}},out/'manifest.json')
    print(json.dumps(summary))


if __name__=='__main__':
    main()
