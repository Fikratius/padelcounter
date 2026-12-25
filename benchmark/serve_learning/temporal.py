"""Causal serve-window cues from evolving player formations, not awards."""
import hashlib
import json
import math
from collections import deque
from pathlib import Path

if __package__:
    from .predict import geometry
else:
    from predict import geometry

DIR = Path(__file__).parent
FILE = DIR / 'temporal-weights.json'
LOCK = DIR / 'temporal-selection.json'


def temporal_features(history):
    # Limit dependence on cuts: do not characterize motion across jumps,
    # rearranged roles or missing players.
    for left, right in zip(history, list(history)[1:]):
        if max(abs(left[k]-right[k]) for k in (0,2,3,4)) > 1.25:
            return None
    mean = lambda seq: tuple(sum(v)/3 for v in zip(*seq))
    front, end = mean(list(history)[:3]), mean(list(history)[-3:])
    change = tuple(y-x for x,y in zip(front,end))
    return (*end, *change, *(abs(v) for v in change))


class TemporalServe:
    """Push 30 Hz samples in order. A dropped frame breaks the history."""
    def __init__(self, model=None):
        self.model = model or json.loads(FILE.read_text())
        if self.model['schema'] != 'temporal-serve-v1' or self.model['scoreEligible'] is not False:
            raise ValueError('wrong model')
        self.history = deque(maxlen=self.model['steps'])
        self.last = None
        self.armed = True
        self.fired = -100
        self.hits = 0

    def features(self, frame, values):
        if type(frame) is not int or frame < 0 or (self.last is not None and self.last>=frame):
            raise ValueError('invalid frame')
        if self.last != frame-1 or values is None:
            self.history.clear()
            self.hits = 0
            self.armed = True
        self.last = frame
        if values is None:
            return None
        self.history.append(values)
        if len(self.history) < self.history.maxlen:
            return None
        return temporal_features(self.history)

    def observe(self, frame, geom):
        ft = self.features(frame,geom)
        if ft is None:
            self.hits=0
            self.armed=True
            return
        score = self.model['bias']+sum(a*b for a,b in zip(ft,self.model['weights'], strict=True))
        prob = 1/(1+math.exp(-max(-40,min(40,score))))
        if prob < self.model['threshold']:
            self.hits=0
            self.armed=True
            return
        self.hits+=1
        if self.hits>=self.model['confirm'] and self.armed and frame-self.fired>=45:
            self.armed=False
            self.fired=frame
            return dict(kind='serve_window_candidate', frame=frame, strength=prob,
                        confirmed=False,scoreEligible=False)

    def push(self, frame, players):
        return self.observe(frame,geometry(players))


def frame_features(rows, steps):
    s=TemporalServe(dict(schema='temporal-serve-v1',steps=steps,scoreEligible=False))
    return [(i,s.features(i,g),y) for i,g,y in rows]


def grade_times(rows, times):
    from train import grade, windows
    w=windows(rows)
    return dict(windows=len(w), proposed=len(times),inside=grade(w,times,None),
                onset200=grade(w,times,6),onset500=grade(w,times,15))


def evaluate(rows, weights):
    s=TemporalServe(weights)
    ts=[i for i,g,_ in rows if s.observe(i,g)]
    return {**grade_times(rows,ts),'ticks':ts}


def hashes():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [FILE,Path(__file__),DIR/'train.py',DIR/'predict.py']}


def run(archive,stage):
    from train import load, save, SPLIT, SKIP
    if stage=='test':
        if hashes()!=json.loads(LOCK.read_text())['sha256']:
            raise ValueError('Stale model or training code')
        result=evaluate(load(archive,'M'),json.loads(FILE.read_text()))
        save(DIR/'temporal-replay.json',dict(game='FinalM',developmentReplay=True,
             scoreEligible=False,sha256=hashes(),result=result))
        print(result)
        return
    import numpy as np
    rows=load(archive,'F')
    val=[r for r in rows if r[0]>=SPLIT+SKIP]
    tr=[r for r in rows if r[0]<SPLIT]
    choices=[]
    for steps in (6,9,12,15):
        ix=[(v, c=='serve') for i,v,c in frame_features(tr,steps) if v is not None]
        x, y=map(np.asarray,zip(*ix))
        mu=x.mean(0)
        sd=x.std(0).clip(.01)
        mat=np.column_stack((np.ones(len(y)),(x-mu)/sd))
        wt=np.where(y,.5/y.mean(),.5/(1-y.mean()))
        reg=np.diag([0.]+[.02]*x.shape[1])
        w=np.zeros(mat.shape[1])
        for _ in range(30):
            prob=1/(1+np.exp(-np.clip(mat@w,-40,40)))
            grad=mat.T@(wt*(prob-y))/len(y)+reg@w
            curvature=(mat.T*(wt*prob*(1-prob)))@mat/len(y)+reg
            move=np.linalg.solve(curvature,grad)
            w-=move
            if np.max(np.abs(move))<1e-9:
                break
        coef=w[1:]/sd
        md=dict(schema='temporal-serve-v1',scoreEligible=False,steps=steps,train='FinalF',
                source='Roberto Bada-Nerín et al. PadelTracker100 v2, CC BY 4.0, DOI 10.5281/zenodo.17020011',
                bias=float(w[0]-mu@coef),weights=coef.tolist(),usableTrainingFrames=len(y))
        for threshold in (.55,.7,.85,.95):
            for confirm in (1,3):
                model=dict(md,threshold=threshold,confirm=confirm)
                q=evaluate(val,model)
                criterion=(q['inside']['f1']+q['onset500']['f1'])/2
                choices.append((criterion,q['onset200']['f1'],model,q))
    _,_,winner,report=max(choices,key=lambda r:r[:2])
    save(FILE,winner)
    save(LOCK,dict(selection='mean F1 for inside and onset500, then onset200',split=SPLIT,
                   purgeFrames=SKIP,trainedOn='FinalF',sha256=hashes(),validation=report,
                   trials=[dict(meanF1=a,onset200F1=b,steps=m['steps'],threshold=m['threshold'],
                                confirm=m['confirm']) for a,b,m,_ in choices]))
    print(winner['steps'],winner['threshold'],winner['confirm'],report)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['train','test'])
    p.add_argument('archive',type=Path)
    a=p.parse_args()
    run(a.archive,a.stage)
