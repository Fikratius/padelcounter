"""Held-out appearance retrieval across temporal gaps, not physical ReID.
Known historical positive anchors simulate an already acquired ball. No
training, threshold tuning, clock alignment or winner inference is done here.
"""
import json,sys
from pathlib import Path
import numpy as np
import torch
from ball_appearance_train import read,tensor,Encoder,groups

def evaluate(a,b,weights,out):
    torch.set_num_threads(2);d=read([a,b]);out.mkdir(parents=True,exist_ok=True)
    stats={}
    for mode in ('single','temporal'):
        x=tensor(d,mode);rows=[]
        for g,tr,te in groups(d):
            m=Encoder(x.shape[1]);m.load_state_dict(torch.load(weights/f'{mode}-heldout-{g}.pt',map_location='cpu',weights_only=True));m.eval()
            with torch.no_grad():
                r=[m(x[i]) for i in np.array_split(te,max(1,(len(te)+255)//256))]
                prob=torch.cat([q[0].sigmoid() for q in r]).numpy();emb=torch.cat([q[1] for q in r]).numpy()
            # Embeddings from different folds are never compared.
            for cam,fps in [('panasonic',50),('gopro',60000/1001)]:
                ids=np.flatnonzero(d['camera'][te]==cam);frames=d['frame'][te];ys=d['y'][te]
                for fr in sorted(set(frames[ids])):
                    cand=ids[frames[ids]==fr];pos=cand[ys[cand]==1];neg=cand[ys[cand]==0]
                    if not len(pos) or not len(neg):continue
                    # Select up to three prior marked times, not repeated
                    # crops of the same frame; gap is 80–500 ms.
                    times=sorted(set(frames[ids[(ys[ids]==1)&((fr-frames[ids])/fps>=.08)&((fr-frames[ids])/fps<=.5)]]))
                    if len(times)<2:continue
                    anchors=[]
                    for at in times[-3:]:
                        ix=ids[(ys[ids]==1)&(frames[ids]==at)]
                        q=emb[ix].mean(axis=0);anchors.append(q/max(1e-8,np.linalg.norm(q)))
                    e=np.mean(anchors,axis=0);e=e/max(1e-8,np.linalg.norm(e))
                    sim=emb@e;ix=np.r_[pos,neg];ranked=ix[np.argsort(-sim[ix])]
                    cls=ix[np.argsort(-prob[ix])];mix=ix[np.argsort(-(prob[ix]+.5*sim[ix]))]
                    # Unknown-annulus candidates are excluded: this is
                    # weak-label retrieval, not actual top-one detector recall.
                    rows.append(dict(group=int(g),camera=cam,frame=int(fr),gap=float((fr-times[-1])/fps),candidates=len(ix),embeddingCorrect=bool(ys[ranked[0]]==1),classifierCorrect=bool(ys[cls[0]]==1),combinedCorrect=bool(ys[mix[0]]==1),bestPositive=float(np.max(sim[pos])),bestNegative=float(np.max(sim[neg]))))
        stats[mode]=dict(queries=len(rows),embeddingTop1=sum(q['embeddingCorrect'] for q in rows),classifierTop1=sum(q['classifierCorrect'] for q in rows),combinedTop1=sum(q['combinedCorrect'] for q in rows),rows=rows)
    report=dict(results=stats,limitations=['Oracle earlier weak-positive anchors, held-out historical rallies; not a full identity or occlusion benchmark.','Only same-camera temporal retrieval, 80–500ms, with at least two previous marked times. Unknown candidates excluded.','No synchronized cross-camera labels, no actual SWOOSH sensor recordings. Cross-camera similarity remains disabled.','No threshold calibration, no scoring, no model updates.'])
    (out/'report.json').write_text(json.dumps(report,indent=2));print('REID_APPEARANCE '+json.dumps({k:{j:v for j,v in q.items() if j!='rows'} for k,q in stats.items()}),flush=True)
if __name__=='__main__':evaluate(*map(Path,sys.argv[1:5]))
