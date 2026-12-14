"""Out-of-fold learned candidate scores participate in 2D MHT expansion.
Sparse marked frames only. No synchronized stereo or actual product footage.
No label coordinates used before grading. Motion is image-space, not 3D.
"""
import json,sys,math
from pathlib import Path
import numpy as np
from ball_appearance_train import read,tensor,Encoder,groups,grade
import torch

def mht(frames,weight=.8,beam=24,margin=.45,details=False):
    states=[];out={};last=None;serial=0
    for fr,t,cs in frames:
        if last is not None and t-last>.12:states=[]
        expansions=[]
        for c in cs:
            # Seeds are competing hypotheses. No hard neural rejection.
            serial+=1
            q=dict(id=serial,p=c['uv'],v=None,t=t,last=t,rank=0.,path=[],ids=[])
            expansions.append((q,c,0.,None))
        for s in states:
            dt=t-s['last']
            if dt>.12:continue
            expansions.append((s,None,-1.2*(t-last)/.02,s['v']))
            for c in cs:
                v=(c['uv']-s['p'])/dt
                if np.linalg.norm(v)>2400:continue
                if s['v'] is None:cost=.1
                else:
                    err=np.linalg.norm(c['uv']-s['p']-s['v']*dt)
                    # Allow an uncertain impulse with a cost, not a
                    # classified surface contact. Position stays continuous.
                    cost=min(.5*(err/(2+45*dt))**2,4.0+err/(4+400*dt))
                    if cost>7:continue
                expansions.append((s,c,-cost,v))
        ranked=[]
        for s,c,delta,v in expansions:
            if c is None:
                ranked.append({**s,'rank':s['rank']+delta,'ids':[],'path':s['path'][-3:]+[(fr,None)]});continue
            score=float(np.clip(c['score'],.02,.98))
            neural=weight*np.clip(np.log(score/(1-score)),-2,2)
            # Same-camera model, distinct times. Descriptors are auxiliary.
            sim=0.
            if s.get('emb') is not None and s['id']!=0 and s['last']<t:sim=.15*float(np.dot(s['emb'],c['emb'])) if weight else 0.
            ranked.append({**s,'p':c['uv'],'v':v,'last':t,'rank':s['rank']+1+delta+neural+sim,'emb':c['emb'],'ids':[c['i']],'path':s['path'][-3:]+[(fr,c['i'])]})
        ranked.sort(key=lambda s:-s['rank'])
        states=[];keys=set();families=set()
        def add(s):
            k=(tuple(s['path'][-4:]),tuple(np.round(s['v']/25).astype(int)) if s['v'] is not None else ())
            if k not in keys and len(states)<beam:keys.add(k);states.append(s)
        for s in ranked:
            k=tuple(s['ids'])
            if k not in families:families.add(k);add(s)
            if len(states)>=beam//2:break
        for s in ranked:
            add(s)
            if len(states)>=beam:break
        states.sort(key=lambda s:-s['rank']);last=t
        if not states or not states[0]['ids']:continue
        top=states[0];rival=next((s for s in states if s['ids']!=top['ids'] and (not s['ids'] or np.linalg.norm(s['p']-top['p'])>5)),None)
        if top['rank']<1 or rival is not None and top['rank']-rival['rank']<margin:continue
        out[fr]=dict(index=top['ids'][0],trackId=top['id'],rank=float(top['rank'])) if details else top['ids'][0]
    return out

def run(a,b,weights,out):
    torch.set_num_threads(2);d=read([a,b]);out.mkdir(parents=True,exist_ok=True)
    x=tensor(d,'temporal');scores=np.zeros(len(d['y']));emb=np.zeros((len(scores),32))
    for g,tr,te in groups(d):
        m=Encoder(x.shape[1]);m.load_state_dict(torch.load(weights/f'temporal-heldout-{g}.pt',map_location='cpu',weights_only=True));m.eval()
        with torch.no_grad():
            for ix in np.array_split(te,max(1,(len(te)+255)//256)):
                q,z=m(x[ix]);scores[ix]=q.sigmoid().numpy();emb[ix]=z.numpy()
    baseline=grade(d,scores,np.arange(len(scores)))['markedFrames']
    from stereo import ROOT,load
    ref={**load(ROOT/'real13/anchors.json'),**load(ROOT/'real15/anchors.json')}
    results={}
    for name,w in [('motion_only',0.),('neural_motion',.8)]:
        total=dict(correct=0,wrong=0,missing=0);rows=[]
        for g in sorted(set(d['group'])):
            for cam,key,fps in [('panasonic','1',50),('gopro','2',60000/1001)]:
                ids=np.flatnonzero((d['group']==g)&(d['camera']==cam));fs=[]
                for fr in sorted(set(d['frame'][ids])):
                    ix=ids[d['frame'][ids]==fr]
                    # Candidate cap absent: every extracted candidate enters
                    # hypothesis expansion, bounded only by beam afterwards.
                    fs.append((int(fr),fr/fps,[dict(i=int(i),uv=d['uv'][i],score=scores[i],emb=emb[i]) for i in ix]))
                chosen=mht(fs,weight=w);q=dict(correct=0,wrong=0,missing=0)
                for fr,u,v in ref[str(g)][key]:
                    i=chosen.get(fr)
                    k='missing' if i is None else 'correct' if math.dist(d['uv'][i],(u,v))<=15 else 'wrong';q[k]+=1;total[k]+=1
                rows.append(dict(group=int(g),camera=cam,**q))
        results[name]=dict(total=total,rows=rows)
    report=dict(baseline=baseline,results=results,limitations=['Historical seven rallies, same out-of-fold weights, no threshold tuning. Only sparse marked image times have stored crops. No 3D or full-rally tracking.','Image-space velocity and provisional impulse cost; separate from 3D IMM engine. Scores uncalibrated. No score or certified identity.','Temporal CNN uses adjacent frames, hence retrospective offline availability. No cross-camera descriptor comparisons.'])
    (out/'report.json').write_text(json.dumps(report,indent=2));print('NEURAL_MHT_REAL '+json.dumps(report),flush=True)
if __name__=='__main__':run(*map(Path,sys.argv[1:5]))
