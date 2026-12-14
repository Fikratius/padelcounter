"""Bounded independent 2D fragment graph. Only measured pixels are published.
Overlap links and model-only gap links are separate. No identity certification.
"""
import math
from collections import defaultdict
import numpy as np
from mono_tracks import predict
from mono_identity import compatible
from contact_image_links import contact_edge,physical_candidates

def observations(h):return {o['frame']:o for o in h['observations']}
def endpoint(h,t):
    c=np.asarray(h['coef']);d=t-h['center']
    return predict(c,np.array(t),h['center']),c[1]+d*c[2]

def edge(a,b,allow_gap):
    A,B=observations(a),observations(b);common=A.keys()&B.keys()
    if common:
        if len(common)<3 or not compatible(a,b):return None
        return ('measured_overlap',0.,0.)
    dt=b['start']-a['end']
    if not allow_gap or not 0<dt<=.10+1e-8:return None
    if len(A)<5 or len(B)<5:return None
    pa,va=endpoint(a,b['start']);pb,vb=endpoint(b,a['end'])
    qa=np.array(a['observations'][-1]['uv']);qb=np.array(b['observations'][0]['uv'])
    error=max(np.linalg.norm(pa-qb),np.linalg.norm(pb-qa))
    vgap=np.linalg.norm(va-vb);limit=4+80*dt
    if error>limit or vgap>max(65,.22*max(np.linalg.norm(va),np.linalg.norm(vb))):return None
    return ('model_gap',float(dt),float(1.5+error/limit))

def metrics(obs,links):
    if not obs:return dict(measured=0,span=0.,maxGap=0.,longestObservedRun=0,longestObservedSeconds=0.,missingFrames=0,modelLinks=0,contactLinks=0,density=0.)
    best=run=1;start=obs[0]['t'];longest=0.;gaps=[]
    for a,b in zip(obs,obs[1:]):
        gaps.append(b['t']-a['t'])
        if b['frame']==a['frame']+1:
            run+=1;best=max(best,run);longest=max(longest,b['t']-start)
        else:run=1;start=b['t']
    slots=obs[-1]['frame']-obs[0]['frame']+1
    return dict(measured=len(obs),span=obs[-1]['t']-obs[0]['t'],maxGap=max(gaps,default=0.),longestObservedRun=best,longestObservedSeconds=longest,missingFrames=slots-len(obs),modelLinks=sum(q['kind']=='model_gap' for q in links),contactLinks=sum(q['kind']=='contact_hypothesis' for q in links),density=len(obs)/slots)

def build(tracklets,*,allow_gap=False,allow_contact=False,calibration=None,identity_scores=None,beam=4,max_span=8.,max_paths=24):
    if not 1<=beam<=8 or not .3<=max_span<=20 or not 1<=max_paths<=64:raise ValueError('invalid graph budget')
    ts=sorted(tracklets,key=lambda t:(t['end'],t['start'],t['id']))
    maps=[observations(t) for t in ts];states=[];links_count=defaultdict(int)
    def weight(h):
        return max(.2,h['score']) if identity_scores is None else float(identity_scores[h['id']])-.38
    # Index predecessor fragments by measured endpoint. Each edge must add
    # at least two fresh measurements, never inflate length using duplicates.
    for i,b in enumerate(ts):
        B=maps[i];opts=[dict(obs=B,members=[b['id']],links=[],rank=len(B)*weight(b))]
        for j in range(i-1,-1,-1):
            a=ts[j]
            if a['end']<b['start']-.10-1e-8:break
            if a['end']>=b['end']-1e-8 or b['start']<a['start']-1e-8:continue
            e=edge(a,b,allow_gap)
            if e:
                kind,dt,penalty=e;link=dict(kind=kind,fromT=a['end'],toT=b['start'],gap=dt)
            elif allow_contact:
                link=contact_edge(a,b)
                if link is None:continue
                kind=link['kind'];dt=link['gap'];penalty=link['penalty']
            else:continue
            links_count[kind]+=1
            for h in states[j]:
                if b['end']-min(q['t'] for q in h['obs'].values())>max_span+1e-8:continue
                common=h['obs'].keys()&B.keys()
                if any(h['obs'][k]['index']!=B[k]['index'] for k in common):continue
                if kind=='measured_overlap' and len(common)<3:continue
                if kind=='contact_hypothesis' and any(q['kind']=='contact_hypothesis' and abs(q['t']-link['t'])<.075 for q in h['links']):continue
                fresh=B.keys()-h['obs'].keys()
                if len(fresh)<2:continue
                q=dict(obs={**h['obs'],**B},members=h['members']+[b['id']],links=h['links']+[{**link,'fromTrack':a['id'],'toTrack':b['id']}],rank=h['rank']+len(fresh)*weight(b)-penalty)
                opts.append(q)
        opts.sort(key=lambda q:-q['rank']);keep=[];seen=set()
        for h in opts:
            key=tuple((k,v['index']) for k,v in sorted(h['obs'].items()))
            if key in seen:continue
            seen.add(key);keep.append(h)
            if len(keep)>=beam:break
        states.append(keep)
    candidates=sorted((h for s in states for h in s),key=lambda q:-q['rank'])
    chosen=[];seen=set()
    for h in candidates:
        key=tuple((k,v['index']) for k,v in sorted(h['obs'].items()))
        if key in seen:continue
        seen.add(key)
        # Discard redundant subpaths but retain conflicting alternatives.
        if any(len(set(h['obs'])&set(q['obs']))>=.85*len(h['obs']) and all(h['obs'][k]['index']==q['obs'][k]['index'] for k in h['obs'].keys()&q['obs'].keys()) for q in chosen):continue
        chosen.append(h)
        if len(chosen)>=max_paths:break
    out=[];byid={t['id']:t for t in ts};physical_cache={}
    for i,h in enumerate(chosen):
        obs=[q for _,q in sorted(h['obs'].items())];m=metrics(obs,h['links'])
        # Report ambiguity if comparable overlapping histories disagree.
        rivals=0
        for other in chosen:
            if other is h or other['rank']<h['rank']*.8:continue
            common=h['obs'].keys()&other['obs'].keys()
            if len(common)>=max(5,.6*len(obs)) and sum(h['obs'][k]['index']!=other['obs'][k]['index'] for k in common)>=.25*len(common):rivals+=1
        ls=[]
        for link in h['links']:
            q=dict(link)
            if calibration is not None and q['kind']=='contact_hypothesis':
                k=(q['fromTrack'],q['toTrack'])
                if k not in physical_cache:physical_cache[k]=physical_candidates(byid[k[0]],byid[k[1]],q,calibration)
                q['surfaceAlternatives']=physical_cache[k]
            ls.append(q)
        out.append(dict(id=f'path-{i+1}',observations=obs,members=h['members'],links=ls,rank=h['rank'],metrics=m,rivals=rivals,identityCertified=False,confirmed=False))
    return dict(paths=out,edges=dict(links_count),localReserve=tracklets if allow_contact else [],identityCertified=False)

def summary(paths):
    if not paths:return dict(paths=0,longestSpan=0.,longestObservedSeconds=0.,longestObservedRun=0,leading=None)
    return dict(paths=len(paths),longestSpan=max(p['metrics']['span'] for p in paths),longestObservedSeconds=max(p['metrics']['longestObservedSeconds'] for p in paths),longestObservedRun=max(p['metrics']['longestObservedRun'] for p in paths),leading=paths[0]['metrics'],leadingRivals=paths[0]['rivals'])
