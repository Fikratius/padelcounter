"""Second, low-resolution detector for the four rendered net cameras.

Learn from isolated synthetic physics episodes. A model uses only luma patches,
temporal differences and displacement. At inference no original view, renderer
truth, timing of rallies or identity of the receiver is available.
"""
import argparse
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from benchmark.twin.proposals import decode

FIRST = 117600
COUNT = 56


def training_clip(args):
    from benchmark.twin.physics import KINDS, make_episode
    from benchmark.twin.render import render_episode
    i, root = args
    cv2.setNumThreads(1)
    clip = make_episode(FIRST+i, KINDS[i%len(KINDS)], 100)
    # Use the original dynamics and player contacts, sampled at 30 Hz.
    ix = np.rint(np.arange(0,len(clip['xyz'])-1,100/30)).astype(int)
    for name in ('xyz', 'feet'):
        clip[name] = [clip[name][j] for j in ix]
    for e in clip['events']:
        e['frame'] = round(e['t']*30)
    clip['fps'] = 30
    render_episode(root/str(i), clip, mount=1, width=640, workers=1)


def render(root):
    root.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(training_clip, [(i, root) for i in range(COUNT)]))


def candidates(frame, history):
    if len(history) < 2:
        return
    delta = cv2.subtract(frame,history[0])
    foreground = cv2.bitwise_and(cv2.inRange(delta,19,255),cv2.inRange(frame,94,255))
    shapes = cv2.findContours(foreground,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    options = []
    for shape in shapes:
        x,y,w,h = cv2.boundingRect(shape)
        if max(w,h)>53 or max(w,h)>5*min(w,h):
            continue
        box = np.s_[y:y+h,x:x+w]
        peak = cv2.minMaxLoc(delta[box])[1]
        if peak < 24:
            continue
        area = cv2.countNonZero(foreground[box])
        quality = peak * (.7+.3*min(w,h)/max(w,h)) * min(1.,.56+.14*area)
        options.append((quality,x,y,w,h,area))
    for strength,x,y,w,h,area in sorted(options,reverse=True)[:5]:
        u,v = x+(w-1)*.5,y+(h-1)*.5
        n = max(11, (int(max(w,h)*2.7)//2)*2+1)
        patch = cv2.getRectSubPix(frame,(n,n),(u,v))
        past = cv2.getRectSubPix(history[0],(n,n),(u,v))
        recent = cv2.getRectSubPix(history[-1],(n,n),(u,v))
        small = cv2.resize(patch,(9,9),interpolation=cv2.INTER_LINEAR)
        old = cv2.resize(past,(9,9),interpolation=cv2.INTER_LINEAR)
        diff = cv2.resize(cv2.subtract(patch,recent),(7,7),interpolation=cv2.INTER_LINEAR)
        features = [w,h,area,area/(w*h),strength,cv2.minMaxLoc(patch)[1],
                    cv2.minMaxLoc(cv2.subtract(patch,past))[1]]
        yield u,v,np.concatenate((features,small.ravel(),old.ravel(),diff.ravel())).astype(np.float32)


def measurements(root,k,meta,clocks):
    frames=deque(maxlen=3)
    for i,frame in decode(root,k,meta,clocks):
        if frame is None:
            frames.clear()
            continue
        for u,v,ft in candidates(frame,frames):
            yield i,u,v,ft
        frames.append(frame)


def training_data(root):
    cv2.setNumThreads(1)
    meta=json.loads((root/'video.json').read_text())
    clocks=json.loads((root/'clock.json').read_text())
    truth=json.loads((root/'truth.json').read_text())
    if (truth['scene']['seed'] != FIRST+int(root.name) or
            not FIRST <= truth['scene']['seed'] < FIRST+COUNT or
            not truth['scene']['synthetic'] or truth['scene']['scoreEligible']):
        raise ValueError('Expected isolated synthetic training episodes')
    inputs, labels=[], []
    for k in range(4):
        for i,u,v,ft in measurements(root,k,meta,clocks[k]):
            x,y,d,vis,_=truth['channels'][k][i]
            labels.append(vis>=.25 and (x-u)**2+(y-v)**2<=max(1.5,d*.36)**2)
            inputs.append(ft)
    return np.stack(inputs),np.array(labels,dtype=np.uint8)


def extract_training(root,out):
    with ProcessPoolExecutor(max_workers=2) as pool:
        data=list(pool.map(training_data,[root/str(i) for i in range(COUNT)]))
    x,y=map(np.concatenate,zip(*data))
    with out.open('xb') as f:
        np.savez_compressed(f,x=x,y=y)
    print('synthetic samples',x.shape,len(y),int(y.sum()),flush=True)


def learn(path):
    from sklearn.ensemble import HistGradientBoostingClassifier
    with np.load(path,allow_pickle=False) as d:
        x,y=d['x'],d['y']
    if x.shape != (len(y),218) or not np.isfinite(x).all() or set(y)!={0,1}:
        raise ValueError('Invalid patch archive')
    return HistGradientBoostingClassifier(max_iter=90,learning_rate=.16,max_leaf_nodes=23,
        l2_regularization=.3,random_state=21,early_stopping=False).fit(x,y)


def channel(args):
    root,k,net=args
    cv2.setNumThreads(1)
    meta=json.loads((root/'video.json').read_bytes())
    clock=json.loads((root/'clock.json').read_bytes())[k]
    if (meta['width'],meta['height'],meta['fps'],meta['mount'])!=(640,400,30,1):
        raise ValueError('Expected 640x400 quartet at 30 Hz')
    data=np.zeros((meta['count'],3))
    data[:,:2]=-1
    batch=[]

    def flush():
        if not batch:
            return
        patch=np.stack([a[3] for a in batch])
        prob=net.predict_proba(patch)[:,1]
        for j in np.flatnonzero(prob>=.11):
            t,x,y,_=batch[j]
            if data[t,2]<prob[j]:
                data[t]=(x/640,y/400,prob[j])
        batch.clear()
    for item in measurements(root,k,meta,clock):
        batch.append(item)
        if len(batch)>=16000:
            flush()
    flush()
    print('C'+str(k+1),int((data[:,2]>.85).sum()),'high-probability detections',flush=True)
    return data


def predict(root, archive, out, workers=4):
    from .plai_quartet import FILES
    if root.name!='pixels' or {p.name for p in root.iterdir()}!=set(FILES):
        raise ValueError('Pass isolated pixel input')
    model=learn(archive)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data=np.stack(list(pool.map(channel,[(root,k,model) for k in range(4)])),axis=1)
    with out.open('xb') as f:
        np.save(f,data,allow_pickle=False)


def supplement(record, meta, extra):
    """Fill holes only. A weak candidate needs recent local motion support."""
    if (record.get('id') != 'pixels' or record.get('scoreEligible') is not False
            or record.get('supportFilter') != 'past-normalised-v1'
            or record['fps'] != 30 or record['mount'] != 1
            or (meta['width'], meta['height'], meta['fps'], meta['mount']) != (640, 400, 30, 1)):
        raise ValueError('Expected filtered 30 Hz quartet')
    old = np.asarray(record['frames'], dtype=float)
    for d in (old, extra):
        if (d.shape != (meta['count'], 4, 3) or not np.isfinite(d).all()
                or np.any(abs(d[:,:,2]-.5) > .5)
                or np.any(abs(d[:,:,:2][d[:,:,2] > 0]-.5) > .5)):
            raise ValueError('Invalid candidate')
    p = extra[:,:,2]
    accept = p >= .74
    for previous in (old, extra):
        for lag in (1, 2):
            delta = (extra[lag:,:,:2]-previous[:-lag,:,:2])*[640,400]
            distance = np.linalg.norm(delta, axis=2)
            accept[lag:] |= ((previous[:-lag,:,2] >= .8) & (p[lag:] >= .28)
                             & (distance >= .5) & (distance < 40*lag))
    additions = accept & (old[:,:,2] == 0)
    merged = np.where(additions[:,:,None], extra, old)
    return dict(record, frames=merged.tolist(), lumaAdditions=int(additions.sum()))


def merge(sensors, detections, output, *, fast_arcs=False, racket_pixels=None):
    import shutil
    import subprocess

    from .plai_rig_pixels import ROOT
    meta = json.loads((sensors/'pixels'/'video.json').read_bytes())
    record = json.loads((sensors/'tracks.jsonl').read_bytes())
    result = supplement(record, meta, np.load(detections, allow_pickle=False))
    if racket_pixels is not None:
        from .plai_racket import refine_quartet

        result, changes = refine_quartet(racket_pixels, meta, result)
        (sensors/'racket.json').write_text(json.dumps(changes))
    if fast_arcs:
        result['fastArcSupport'] = True
    with (sensors/'optical.jsonl').open() as src:
        start = json.loads(next(src))['start']
    if not np.isfinite(start) or start < 0:
        raise ValueError('Invalid subclip clock')
    output.mkdir(parents=True, exist_ok=False)
    (output/'pixels').mkdir()
    for key in ('pixels/clock.json', 'pixels/video.json', 'feet.json'):
        shutil.copyfile(sensors/key, output/key)
    (output/'tracks.jsonl').write_text(json.dumps(result, allow_nan=False))
    with (output/'optical.jsonl').open('xb') as stream:
        subprocess.run(['node', ROOT/'benchmark/twin/net-stream.js', output, str(start),
                        '1', '0', 'masked-rig'], stdout=stream, check=True)
    print(result['lumaAdditions'], 'additional detections before temporal filtering')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='task', required=True)
    for name, keys in [('train', ['episodes', 'archive']),
                       ('predict', ['pixels', 'archive', 'output']),
                       ('merge', ['sensors', 'detections', 'output'])]:
        cmd = commands.add_parser(name)
        for key in keys:
            cmd.add_argument(key, type=Path)
    args = cli.parse_args()
    if args.task == 'train':
        render(args.episodes)
        extract_training(args.episodes, args.archive)
    elif args.task == 'predict':
        predict(args.pixels, args.archive, args.output)
    else:
        merge(args.sensors, args.detections, args.output)
