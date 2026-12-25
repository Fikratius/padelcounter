"""Select a side estimator on FinalF before writing any FinalM predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from ..track_recovery.train import dump, sha
from .detector import VIDEO_F, read, SEED
from .rallies import HERE, align, clips, estimate

TARGET = HERE.parent/'wpt_train_reference'/'training.json'


def fit_model(x,y):
    net = ExtraTreesClassifier(n_estimators=96,min_samples_leaf=4,max_depth=5,
             random_state=SEED,n_jobs=1,class_weight='balanced').fit(x,y)
    def export(t,i):
        if t.children_left[i] < 0:
            v=t.value[i,0]
            return round(float(v[1]/v.sum()),7)
        return [int(t.feature[i]),float(t.threshold[i]),export(t,t.children_left[i]),export(t,t.children_right[i])]
    return [export(tree.tree_,0) for tree in net.estimators_]


def fit(folder,output):
    if read(folder)[-1]['sha256']!=VIDEO_F:
        raise ValueError('only FinalF is for training')
    rows=list(clips(folder,'red-bottom'))
    labels=json.loads(TARGET.read_bytes())
    pairs=align(rows,labels)
    data=[(rows[i],int(rows[i]['nearTeam']==labels[j]['winner']),j//15) for i,j in pairs
          if rows[i]['nearTeam'] is not None and rows[i]['features'] is not None]
    keys=sorted(data[0][0]['features'])
    x=np.array([[row['features'][k] for k in keys] for row,_,_ in data],dtype='f')
    y,groups=map(np.array,zip(*[(target,g) for _,target,g in data]))
    scores={k:[] for k in ('forest','geometric','blend')}
    for group in np.unique(groups):
        train=groups!=group
        forest=fit_model(x[train],y[train])
        for mode,runs in scores.items():
            correct=0
            for i in np.flatnonzero(~train):
                q=estimate(data[i][0]['features'],dict(keys=keys,trees=forest,mode=mode))
                correct+=int((q>=.5)==y[i])
            runs.append(int(correct))
    mode=max(scores,key=lambda k:sum(scores[k]))
    trees=fit_model(x,y)
    out=dict(schema='wpt-rally-side-v1',keys=keys,trees=trees,mode=mode,trainingVideo=VIDEO_F,
             detectorSha256=sha(output/'detector.json'),trainingLabels=sha(TARGET),scoreEligible=False)
    (output/'side.json').write_text(json.dumps(out,allow_nan=False,separators=(',',':'))+'\n')
    report=dict(cuts=len(rows),labels=len(labels),aligned=len(pairs),used=len(y),nearWins=int(y.sum()),
                validation='five chronological blocks of labels, same detector, development only',
                correct=scores,selected=mode,sideSha256=sha(output/'side.json'))
    dump(output/'selection.json',report)
    print(report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    fit(args.folder,args.out)
