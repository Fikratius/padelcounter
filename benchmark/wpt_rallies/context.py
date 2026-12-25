"""Offline development pass. Use player motion as an independent visual cue.
No scoreboard or labelled data enter replay. Design informed by the FinalM error analysis.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from ..track_recovery.train import dump,sha
from .detector import read,VIDEO_F
from .recheck import scan
from .rallies import HERE, align


def contextual(m,background):
    yy,xx=np.indices((90,160))
    court=(abs(xx-80)<(yy*.43+23))&(yy>=19)&(yy<78)
    if not len(m):
        return None
    if len(m)<32:
        m=np.concatenate([np.repeat(m[:1],32-len(m),axis=0),m])
    dy=np.abs(m.astype(np.int16)-background)
    fg=((dy[...,0]>25)|(dy[...,1]>23)|(dy[...,2]>32))&court
    mot=(np.abs(m[1:,:,:,0].astype(np.int16)-m[:-1,:,:,0])>22)&court
    out={}
    for name,mask in (('N',(yy>=43)&court),('F',(yy<43)&court)):
        y,x=np.nonzero(mask)
        fg1=fg[:,y,x]
        motion=mot[:,y,x]
        den=fg1.sum(1).clip(min=1)
        cy=(fg1*y).sum(1)/den
        cx=(fg1*x).sum(1)/den
        sx=np.sqrt((fg1*((x-cx[:,None])**2)).sum(1)/den)
        for i in (4,9,16):
            a={'xspread':np.median(sx[-i:]),'middle':np.median(np.abs(cx[-i:]-80)),
               'depth':np.median(cy[-i:]),'forward':np.median(cy[-i:])-np.median(cy[-2*i:-i]),
               'converge':np.median(sx[-i:])-np.median(sx[-2*i:-i]),
               'motion':motion[-i:].sum(1).mean(),'relativeMotion':motion[-i:].sum(1).mean()/max(1,motion[-20:].sum(1).mean()),
               'present':float(np.median(den[-i:]))}
            out.update({name+str(i)+'_'+k:round(float(v),4) for k,v in a.items()})
    return out

def formation(m,background):
    yy,xx=np.indices((90,160))
    court=(abs(xx-80)<(yy*.43+23))&(yy>=19)&(yy<78)
    d=np.abs(m.astype(np.int16)-background)
    f=((d[...,0]>25)|(d[...,1]>23)|(d[...,2]>32))&court
    s=gaussian_filter(f.mean(0),1.75)
    return s/max(1e-6,np.linalg.norm(s))


def describe(folder,raw):
    mini=np.load(folder/'mini.npy',mmap_mode='r')
    background=np.median(mini[::90],axis=0).astype(np.int16)
    result=[]
    prior=None
    for row in raw:
        i,j=row['start']//5+1,row['end']//5
        if i>=j:
            raise ValueError('short clip')
        fd=formation(mini[i:min(i+4,j)],background)
        if prior is not None:
            result[-1]['repeatSimilarity']=round(float(np.sum(fd*prior)),5)
        prior=fd
        feat=contextual(mini[max(i,j-35):j],background)
        result.append(dict(row,context=feat,repeatSimilarity=None))
    return result


def fit(folder,output):
    from .fit_outcome import TARGET
    if read(folder)[-1]['sha256']!=VIDEO_F:
        raise ValueError('training allowed only on FinalF')
    base=json.loads((HERE/'weights/side.json').read_bytes())
    raw,_,_=scan(folder,'red-bottom',base)
    rows=describe(folder,raw)
    labels=json.loads(TARGET.read_bytes())
    pairs=align(rows,labels)
    # Keep the same training cohort for the ablation of player-only evidence.
    train=[(rows[i],labels[j]) for i,j in pairs if rows[i]['nearTeam'] is not None
           and rows[i]['winner'] is not None]
    keys=list(train[0][0]['context'])
    x=np.array([[row['context'][k] for k in keys] for row,_ in train],dtype='f')
    y=np.array([int(row['nearTeam']==label['winner']) for row,label in train])
    if not np.isfinite(x).all():
        raise ValueError('invalid feature')

    from sklearn.ensemble import ExtraTreesClassifier
    from .detector import SEED
    estimator=ExtraTreesClassifier(n_estimators=192,min_samples_leaf=4,max_depth=5,random_state=SEED,
                                    n_jobs=1,class_weight='balanced').fit(x,y)
    def export(tree,i):
        if tree.children_left[i]<0:
            v=tree.value[i,0]
            return round(float(v[1]/v.sum()),7)
        return [int(tree.feature[i]),float(tree.threshold[i]),
                export(tree,tree.children_left[i]),export(tree,tree.children_right[i])]
    trees=[export(t.tree_,0) for t in estimator.estimators_]
    out=dict(schema='wpt-player-motion-v1',keys=keys,trees=trees,mode='forest',trainingVideo=VIDEO_F,
             trainingLabels=sha(TARGET),samples=len(train),developmentOnly=True,scoreEligible=False)
    output.write_text(json.dumps(out,allow_nan=False,separators=(',',':'))+'\n')


def vote(f,model):
    def tree(t):
        while isinstance(t,list):
            i,threshold,left,right=t
            t=left if np.float32(f[model['keys'][i]])<=float(threshold) else right
        return t
    return round(float(np.mean([tree(t) for t in model['trees']])),6)


def revise(folder,model_path,source,out):
    doc=json.loads(source.read_bytes())
    model=json.loads(model_path.read_bytes())
    meta=read(folder)[-1]
    if doc['videoSha256']!=meta['sha256'] or model['schema']!='wpt-player-motion-v1':
        raise ValueError('wrong video or weights')
    if out.exists():
        raise FileExistsError('keep each revision separate')
    new=[]
    for row in describe(folder,doc['clips']):
        value=vote(row.pop('context'),model)
        team=row['nearTeam']
        guess=None if team is None else (team if value>=.5 else 1-team)
        row['ballWinner']=row['winner']
        row['ballVote']=row['nearVote']
        row['nearVote']=value
        row['winner']=guess
        row['agreement']=bool(guess is not None and guess==row['ballWinner'])
        # A short clip followed by nearly identical starting positions is a
        # possible repeat. Do not silently suppress longer ambiguous rallies.
        repeat=(row['repeatSimilarity'] or 0)>.9 and row['end']-row['start']<=6*30
        row['skipReason']='cutaway' if row['skip'] else 'possible_retry' if repeat else None
        row['skip']=row['skip'] or repeat
        new.append(row)
    doc.update(method='player-motion',playerSha256=sha(model_path),parentSha256=sha(source),clips=new)
    dump(out,doc)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['fit','revise'])
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--model',type=Path,default=HERE/'weights/context.json')
    p.add_argument('--source',type=Path,default=HERE/'recheck.json')
    a=p.parse_args()
    if a.mode=='fit':
        fit(a.folder,a.out)
    else:
        revise(a.folder,a.model,a.source,a.out)
