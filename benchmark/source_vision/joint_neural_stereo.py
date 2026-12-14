"""Experimental joint source-view association: neural ranking at the pair
proposal and path selection stages. Scores are uncalibrated appearance cues.
No reference labels in search. No new virtual-camera pixel evidence.
"""
import argparse,json,math,bisect
from pathlib import Path
from collections import defaultdict
import numpy as np
from stereo import ROOT,load,rays
from terminal_ray_recovery import records
from source_clock_track_first import at
from mono_tracks import generate,predict
from mono_stereo import joint_fit,relation,key
from candidate_funnel_audit import stereo_index,marks_grade

def bank(r):
    rank=sorted(range(len(r['ball'])),key=lambda i:-(r['scores'][i] if r['scores'][i] is not None else .5))
    ids=list(dict.fromkeys(rank[:12]+list(range(min(4,len(rank))))))
    return dict(frame=r['frame'],t=r['t'],candidates=[r['ball'][i] for i in ids],scores=[r['scores'][i] if r['scores'][i] is not None else .5 for i in ids],rawIndices=ids)
def read_windows(p,wins):
    out={i:[] for i,s,e in wins};end=max(e for i,s,e in wins)
    for r in records(p):
        if r['t']>end:break
        for i,s,e in wins:
            if s<=r['t']<=e:out[i].append(bank(r))
    return out

def cue(score):
    s=np.clip(score,.02,.98)
    return float(np.clip(np.log(s/(1-s)),-2,2))
def annotate(tracks,rows):
    idx={r['frame']:r for r in rows}
    for t in tracks:
        t['neural']=float(np.mean([cue(idx[p['frame']]['scores'][p['index']]) for p in t['observations']]))
def shortlist(A,B,cal,off,cap,weight):
    picked=[(a,b,max(a['start'],b['start']-off),min(a['end'],b['end']-off)) for a in A for b in B if min(a['end'],b['end']-off)-max(a['start'],b['start']-off)>=.105]
    if not picked:return []
    ts=np.array([np.linspace(lo,hi,3) for _,_,lo,hi in picked])
    aa=np.array([predict(np.asarray(a['coef']),tt,a['center']) for (a,b,lo,hi),tt in zip(picked,ts)])
    bb=np.array([predict(np.asarray(b['coef']),tt+off,b['center']) for (a,b,lo,hi),tt in zip(picked,ts)])
    ra=rays(cal[0],aa.reshape(-1,2)).reshape(-1,3,3);rb=rays(cal[1],bb.reshape(-1,2)).reshape(-1,3,3)
    cross=np.cross(ra,rb);den=np.linalg.norm(cross,axis=2)
    sep=abs(cross@(cal[0]['C']-cal[1]['C']))/np.maximum(den,1e-9)
    geom=np.median(sep,axis=1)+.4*np.max(sep,axis=1)
    neural=np.array([(a['neural']+b['neural'])/2 for a,b,_,_ in picked])
    valid=(np.min(den,axis=1)>=.012)&(np.max(sep,axis=1)<=.45)&(np.median(sep,axis=1)<=.22)
    ids=np.flatnonzero(valid)
    # Reserve one quarter for geometry alone, avoiding a neural hard gate.
    ranked=ids[np.argsort(geom[ids]-weight*.06*neural[ids])]
    reserve=ids[np.argsort(geom[ids])]
    out=list(dict.fromkeys([*ranked[:cap-cap//4],*reserve[:cap//4],*ranked]))[:cap]
    return [(picked[i][0],picked[i][1]) for i in out]

def evaluate(A,B,cal,off,cap,weight,rows):
    idx=[{r['frame']:r for r in x} for x in rows];hs=[]
    for a,b in shortlist(A,B,cal,off,cap,weight):
        h=joint_fit(a,b,cal,off,threshold=3.5)
        if not h:continue
        for o in h['observations']:
            p=o['source'];u=idx[0][p['frame']];v=idx[1][p['gopro_frame']]
            i,j=p['monoIndexA'],p['monoIndexB']
            p['neuralCue']=(cue(u['scores'][i])+cue(v['scores'][j]))/2
            p['rawIndices']=[u['rawIndices'][i],v['rawIndices'][j]]
        h['neural']=float(np.mean([o['source']['neuralCue'] for o in h['observations']]))
        h['score']+=weight*.25*len(h['observations'])*h['neural'];hs.append(h)
    return hs

def assemble_neural(hs,weight,margin=.20):
    groups=[]
    for h in sorted(hs,key=lambda q:(-q['score'],q['start'])):
        obs={o['frame']:o for o in h['observations']}
        matches=[]
        for i,g in enumerate(groups):
            if h['start']>g['end'] or h['end']<g['start']:continue
            if any(key(obs[k])!=key(g['map'][k]) for k in obs.keys()&g['map'].keys()):continue
            if any(relation(h,q) for q in g['members']):matches.append(i)
        if len(matches)==1:
            g=groups[matches[0]];g['map'].update(obs);g['members'].append(h);g['start']=min(g['start'],h['start']);g['end']=max(g['end'],h['end'])
        else:groups.append(dict(map=obs,members=[h],start=h['start'],end=h['end']))
    for g in groups:
        g['score']=sum(.85-.035*min(q['reprojectionMean'] for q in g['members'])+weight*.25*o['source']['neuralCue'] for o in g['map'].values())
    groups.sort(key=lambda q:q['end']);ends=[g['end'] for g in groups];dp=[0.];parent=[]
    for i,g in enumerate(groups):
        k=bisect.bisect_left(ends,g['start']-1e-8,0,i)
        val=g['score']+dp[k];yes=val>dp[-1];dp.append(val if yes else dp[-1]);parent.append((yes,k))
    picked=[];i=len(groups)
    while i:
        yes,k=parent[i-1]
        if yes:picked.append(groups[i-1]);i=k
        else:i-=1
    result=[];amb=0
    for g in reversed(picked):
        conflict=False
        for other in groups:
            if other is g or other['score']<g['score']*(1-margin):continue
            common=g['map'].keys()&other['map'].keys()
            if len(common)<max(4,.6*len(g['map'])):continue
            different=sum(np.linalg.norm(np.asarray(g['map'][k]['source']['xyz'])-np.asarray(other['map'][k]['source']['xyz']))>.25 for k in common)
            if different>=.5*len(common):conflict=True;break
        if conflict:amb+=1;continue
        result.append(dict(observations=[o for _,o in sorted(g['map'].items())],score=g['score']))
    return result,amb

def run(a):
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(a.calibration)]
    clock=load(a.archive/'source-manifest.json')['clock']
    wins=[(10,156.4,158.0),(20,355.8,357.5)]
    wb=[(i,s+at(clock,s)-.10,e+at(clock,e)+.10) for i,s,e in wins]
    ra=read_windows(a.rawa,wins);rb=read_windows(a.rawb,wb)
    result=[]
    for i,s,e in wins:
        A,B=ra[i],rb[i];off=at(clock,(s+e)/2)
        aa,bb=generate(A,budget=10),generate(B,budget=10)
        annotate(aa,A);annotate(bb,B)
        variants={};paths={}
        for name,cap,weight in [('geometry64',64,0),('geometry256',256,0),('neural64',64,1),('neural256',256,1)]:
            hs=evaluate(aa,bb,cal,off,cap,weight,(A,B));tr,amb=assemble_neural(hs,weight)
            paths[name]=[o['source'] for h in tr for o in h['observations']]
            variants[name]=dict(hypotheses=len(hs),pairs=len(paths[name]),ambiguous=amb,oracle=stereo_index(hs),selected=stereo_index(tr))
        # Historical anchors used only after all choices have been made.
        ref=load(ROOT/'real13/anchors.json')[str(i)]
        for q in variants.values():
            for k in ('oracle','selected'):q[k]=[marks_grade(ref[str(j+1)],ix) for j,ix in enumerate(q[k])]
        r=dict(id=i,variants=variants,paths=paths,confirmed=False);result.append(r)
        print(i,json.dumps(variants),flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(windows=result,scoreEligible=False,limitations=['Offline development windows, not held-out matches.','Uncalibrated archived neural scores, fixed approximate clock and calibration.','Independent 2D tracks remain a proposal stage.','No embedding cross-view matching or certified identity.']),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','calibration','rawa','rawb','out'):p.add_argument(k,type=Path)
    run(p.parse_args())
