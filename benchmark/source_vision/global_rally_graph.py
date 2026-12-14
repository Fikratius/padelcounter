"""Offline whole-interval multiple-hypothesis source association.
All archived candidate pixels enter geometric pairing. Beam pruning is
explicit. Breaks are not inferred ball motion; no reference winners used."""
import argparse,bisect,json,math,gzip
from pathlib import Path
from collections import Counter
import numpy as np
from stereo import ROOT,load,pair
from source_clock_track_first import at
from joint_neural_stereo import cue
from joint_neural_lag_ab import inverse
from terminal_ray_recovery import records
from first_point_pair_filter import grade

def read_all(path,wins):
    out={i:[] for i,s,e in wins};end=max(e for i,s,e in wins)
    for r in records(path):
        if r['t']>end:break
        for i,s,e in wins:
            if s<=r['t']<=e:out[i].append(r)
    return out

def raw_pairs(A,B,cal,clock,players):
    bt=[r['t'] for r in B];pt=[r['t'] for r in players];rows=[];counts=Counter()
    for a in A:
        t=a['t'];target=t+at(clock,t);j=bisect.bisect_left(bt,target)
        ns=[k for k in (j-1,j) if 0<=k<len(B)]
        b=B[min(ns,key=lambda k:abs(bt[k]-target))] if ns else None
        counts['panasonicCandidates']+=len(a['ball'])
        ps=[]
        if b is not None and abs(b['t']-target)<=.010:
            counts['goproCandidatesOnPairedFrames']+=len(b['ball'])
            counts['cartesianPairs']+=len(a['ball'])*len(b['ball'])
            ps=pair(a['ball'],b['ball'],cal,a['frame'],b['frame'],b['t']-target)
            ia={tuple(p[:2]):i for i,p in enumerate(a['ball'])};ib={tuple(p[:2]):i for i,p in enumerate(b['ball'])}
            k=bisect.bisect_left(pt,t);ns=[l for l in (k-1,k) if 0<=l<len(pt)]
            people=players[min(ns,key=lambda l:abs(pt[l]-t))] if ns else None
            if people and abs(people['t']-t)>.12:people=None
            for p in ps:
                i,j=ia[tuple(p['a'])],ib[tuple(p['b'])]
                p.update(rawIndices=[i,j],neuralCue=(cue(a['scores'][i] if a['scores'][i] is not None else .5)+cue(b['scores'][j] if b['scores'][j] is not None else .5))/2,readyAt=max(t,a['readyAt'],inverse(b['readyAt'],clock)))
                p['playerDistance']=min((math.dist(q['xy'],p['xyz'][:2]) for q in people['players']),default=100.) if people else 100.
                p['footCue']=int(p['xyz'][2]<.30 and p['playerDistance']<.55)
        counts['geometricPairs']+=len(ps);rows.append((t,ps))
    return rows,dict(counts)

def global_beam(rows,width=48,weight=.7):
    # State: score, linked path node, last position, velocity, last clock.
    # A null transition preserves the global history; explicit restart
    # never claims identity across the missing interval.
    active=[(0.,None,None,None,-1e9)];counts=Counter()
    for t,ps in rows:
        if not ps:continue
        X=np.array([p['xyz'] for p in ps]);reward=np.array([1.0+weight*p['neuralCue']-5*p['sep']-.25*p.get('footCue',0) for p in ps])
        scores=np.array([q[0] for q in active]);best=active[int(np.argmax(scores))]
        nxt=[(q[0]-.10,q[1],q[2],q[3],q[4]) for q in active]
        # Every geometric candidate considered, including the ones discarded
        # by previous neural shortlists. Restart cost applies once per gap.
        for j,p in enumerate(ps):
            if reward[j]>0:
                nxt.append((best[0]+float(reward[j])-2.6,(p,best[1],'restart'),X[j],None,t))
        for sc,node,x,v,last in active:
            dt=t-last
            if x is None or not .009<dt<=.32:continue
            D=X-x;V=D/dt;speed=np.linalg.norm(V,axis=1)
            possible=np.where(speed<=45)[0];counts['transitionsTested']+=len(ps)
            if not len(possible):continue
            if v is None:
                cost=.2+np.zeros(len(ps));mode=np.full(len(ps),'initial',dtype=object)
            else:
                guess=x+v*dt+np.array([0,0,-4.905*dt*dt]);err=np.linalg.norm(X-guess,axis=1)
                cost=err/(.16+1.5*dt);mode=np.full(len(ps),'flight',dtype=object)
                # Surface/near-player contact is an alternative, not a label.
                boundary=(np.minimum.reduce([X[:,0],10-X[:,0],X[:,1],20-X[:,1],X[:,2],np.abs(X[:,1]-10)])<.35)
                near=np.array([p['playerDistance']<1.6 for p in ps])
                change=np.linalg.norm(V-v,axis=1)
                impulse=(boundary|near)&(change<=45)&(dt<=.12)
                alt=1.4+.03*change
                choose=impulse&(alt<cost)
                cost=np.where(choose,alt,cost);mode[choose]='possible_impact'
            value=sc+reward-cost-.20*max(0,dt/.02-1)-np.where(speed<.35,.65,0)
            for j in possible:
                if value[j]<sc-2.5:continue
                nxt.append((float(value[j]),(ps[j],node,str(mode[j])),X[j],V[j],t))
        nxt.sort(key=lambda q:-q[0]);active=[];seen=set()
        for q in nxt:
            if q[1] is None:key=('empty',)
            else:
                p=q[1][0];key=(p['frame'],tuple(p['rawIndices']),tuple(np.round(q[3]/3)) if q[3] is not None else ())
            if key in seen:continue
            seen.add(key);active.append(q)
            if len(active)>=width:break
        counts['pruned']+=len(nxt)-len(active)
    histories=[]
    for sc,node,*_ in active[:8]:
        path=[]
        while node is not None:
            p,node,mode=node;path.append(dict(p,transition=mode))
        path.reverse()
        if path:histories.append(dict(score=sc,path=path))
    # Remove tiny isolated fragments, preserving explicit unknown gaps.
    for h in histories:
        parts=[]
        for p in h['path']:
            if not parts or p['transition']=='restart':parts.append([])
            parts[-1].append(p)
        h['path']=[p for f in parts if len(f)>=5 for p in f]
        h['fragments']=[dict(start=f[0]['frame']/50,end=f[-1]['frame']/50,n=len(f)) for f in parts if len(f)>=5]
    return histories,dict(counts)

def summary(path,old,marks):
    ix={p['frame']:p for p in path};common=ix.keys()&old.keys()
    return dict(pairs=len(ix),newOnly=len(ix.keys()-old.keys()),common=len(common),commonWithin25cm=sum(math.dist(ix[k]['xyz'],old[k]['xyz'])<=.25 for k in common),marks=grade(ix,marks) if marks else None)

def run(a):
    wins=[(5,60,75),(10,140,160),(12,176.5,197.5),(20,341,359)]
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(a.calibration)]
    clock=load(a.archive/'source-manifest.json')['clock']
    A=read_all(a.rawa,wins);B=read_all(a.rawb,[(i,s+at(clock,s)-.03,e+at(clock,e)+.03) for i,s,e in wins])
    players=list(records(a.players));old={}
    for row in records(a.archive/'source-and-virtual.jsonl.gz'):
        if row['t']>359:break
        p=(row['modes']['rate-aware'].get('source') or {}).get('p')
        if p:old[p['frame']]=p
    results=[]
    for i,s,e in wins:
        rows,counts=raw_pairs(A[i],B[i],cal,clock,players);before={k:p for k,p in old.items() if s<=k/50<=e}
        marks=load(ROOT/'real13/anchors.json').get(str(i))
        variants={}
        for name,w,weight in [('narrow',32,.7),('wide',64,.5)]:
            hs,c=global_beam(rows,w,weight)
            variants[name]=dict(histories=hs,counts=c,summary=summary(hs[0]['path'] if hs else [],before,marks))
        x={p['frame']:p for p in variants['narrow']['histories'][0]['path']};y={p['frame']:p for p in variants['wide']['histories'][0]['path']}
        agree=[p for k,p in x.items() if k in y and p['gopro_frame']==y[k]['gopro_frame'] and p['rawIndices']==y[k]['rawIndices']]
        # Conservative archive extension requires identical selection by
        # both global searches; no overwrite of existing source pairs.
        merged={**{p['frame']:p for p in agree},**before}
        r=dict(id=i,start=s,end=e,counts=counts,baseline=summary(list(before.values()),before,marks),variants=variants,agreement=summary(agree,before,marks),merged=summary(list(merged.values()),before,marks),agreementPath=agree)
        results.append(r);print(i,json.dumps({k:v for k,v in r.items() if k not in ('variants','agreementPath')}),flush=True)
    a.out.write_text(json.dumps(dict(windows=results,scoreEligible=False,limitations=['Bounded global beam, not exhaustive global optimum. All raw pixels enter pairing; geometric gate and beam prune.','Source player positions and virtual rays not actual product images.','Multiple paths share data; agreement is not identity certification.','Clip boundaries nominated; no independent segmentation or score.']),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','calibration','rawa','rawb','players','out'):p.add_argument(k,type=Path)
    run(p.parse_args())
