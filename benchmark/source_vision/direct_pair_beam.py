"""Experimental joint association before committing to a 2D track.
Original measured pixels only; offline fixed windows, no scoring evidence.
"""
import argparse,json,math,bisect,gzip
from pathlib import Path
from collections import Counter
import numpy as np
from stereo import load,pair,ROOT
from joint_neural_stereo import bank,cue
from joint_neural_lag_ab import read,inverse
from source_clock_track_first import at
from terminal_ray_recovery import records

def candidates(A,B,cal,clock,cap=24):
    bt=[r['t'] for r in B];out=[]
    for a in A:
        t=a['t'];target=t+at(clock,t);j=bisect.bisect_left(bt,target)
        ns=[k for k in (j-1,j) if 0<=k<len(B)]
        if not ns:continue
        b=B[min(ns,key=lambda k:abs(bt[k]-target))]
        dt=b['t']-target
        if abs(dt)>.010:continue
        x=a['candidates'];y=b['candidates']
        ia={tuple(p[:2]):i for i,p in enumerate(x)};ib={tuple(p[:2]):i for i,p in enumerate(y)}
        rows=pair(x,y,cal,a['frame'],b['frame'],dt)
        for p in rows:
            i,j=ia[tuple(p['a'])],ib[tuple(p['b'])]
            p['neuralCue']=(cue(a['scores'][i])+cue(b['scores'][j]))/2
            p['rawIndices']=[a['rawIndices'][i],b['rawIndices'][j]]
            p['rank']=p['neuralCue']-p['sep']*6
        ranked=sorted(rows,key=lambda p:-p['rank'])
        keep=ranked[:cap-4]
        for p in rows:
            if len(keep)>=cap:break
            if p not in keep:keep.append(p)
        out.append((t,keep))
    return out

def beam(rows,width=48,footPenalty=0):
    # All states represent actual sequences of measured candidate pairs.
    # A gap can terminate a fragment; no fabricated point is inserted.
    active=[];finished=[]
    for t,ps in rows:
        nxt=[]
        for score,path,v in active:
            dt=t-path[-1]['frame']/50
            if dt>.10+1e-8:
                finished.append((score,path,v));continue
            nxt.append((score-.22,path,v))
            for p in ps:
                delta=np.asarray(p['xyz'])-path[-1]['xyz']
                vel=delta/dt
                if np.linalg.norm(vel)>45:continue
                err=0 if v is None else float(np.linalg.norm(delta-v*dt-np.array([0,0,-4.905*dt*dt])))
                if err>.35+2*dt:continue
                penalty=min(2.,err/.10)
                # Penalize mismatched motion, but leave a separate new path
                # available at genuine impacts.
                nxt.append((score+1+.30*p['neuralCue']-4*p['sep']-footPenalty*p.get('footCue',0)-penalty-.25*max(0,dt/.02-1),path+[p],vel))
        for p in ps:nxt.append((1+.30*p['neuralCue']-4*p['sep']-footPenalty*p.get('footCue',0),[p],None))
        nxt.sort(key=lambda q:-q[0])
        # Prevent nearly identical histories from consuming the entire beam.
        seen=set();active=[]
        for q in nxt:
            p=q[1][-1];k=(p['frame'],tuple(p['rawIndices']),tuple(np.round(q[2]/3)) if q[2] is not None else ())
            if k in seen:continue
            seen.add(k);active.append(q)
            if len(active)>=width:break
    finished.extend(active)
    valid=[q for q in finished if len(q[1])>=6 and np.median([p['neuralCue'] for p in q[1]])>=0]
    valid.sort(key=lambda q:-q[0])
    selected={};fragments=[]
    for score,path,v in valid:
        if any(p['frame'] in selected for p in path):continue
        # Reject a spatially different, near-equal hypothesis on this interval.
        by={p['frame']:p for p in path}
        ambiguous=False
        for sc,other,_ in valid:
            if other is path or sc<.9*score:continue
            common=[p for p in other if p['frame'] in by]
            if len(common)>=.7*len(path) and sum(math.dist(p['xyz'],by[p['frame']]['xyz'])>.30 for p in common)>.5*len(common):
                ambiguous=True;break
        if ambiguous:continue
        fragments.append(path)
        for p in path:selected[p['frame']]=p
    return selected,fragments

def main():
    p=argparse.ArgumentParser()
    for k in ('archive','calibration','rawa','rawb','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(a.calibration)]
    clock=load(a.archive/'source-manifest.json')['clock']
    # Four serve windows plus two historical terminal controls.
    wins=[(4,63.4,64.7),(17,294.2,295.6),(20,347.3,348.8),(36,664.2,665.4),(110,156.4,158.0),(120,355.8,357.5)]
    wb=[(i,s+at(clock,s)-.10,e+at(clock,e)+.10) for i,s,e in wins]
    ra=read(a.rawa,wins);rb=read(a.rawb,wb)
    old={}
    for r in records(a.archive/'source-and-virtual.jsonl.gz'):
        if r['t']>max(e for i,s,e in wins):break
        if any(s<=r['t']<=e for i,s,e in wins):
            p=(r['modes']['rate-aware'].get('source') or {}).get('p')
            if p:old[r['frame']]=p
    from joint_path_continuity import grade
    ref=load(ROOT/'real13/anchors.json')
    result=[]
    for i,s,e in wins:
        rows=candidates(ra[i],rb[i],cal,clock)
        sel,fragments=beam(rows)
        ready=max([r['readyAt'] for r in ra[i]]+[inverse(r['readyAt'],clock) for r in rb[i]])
        paths=[dict(p,readyAt=ready,identityCertified=False,calibrationCertified=False,recovery='direct_pair_beam_advisory') for fr,p in sorted(sel.items())]
        common=[p for p in paths if p['frame'] in old]
        summary=dict(id=i,start=s,end=e,frames=len(rows),candidatePairs=sum(len(x) for t,x in rows),selected=len(paths),newOnly=sum(p['frame'] not in old for p in paths),common=len(common),commonWithin25cm=sum(math.dist(p['xyz'],old[p['frame']]['xyz'])<=.25 for p in common),fragments=[len(x) for x in fragments])
        if i in (110,120):summary['marks']=grade(ref[str(i-100)],paths)
        result.append(dict(**summary,paths=paths));print(json.dumps(summary),flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(windows=result,scoreEligible=False,limitations=['Offline nominated windows, not real-time MHT.','Approximate source calibration and time.','Common position agreement is not truth.','Historical pixel marks only grade terminal controls.']),indent=2))
if __name__=='__main__':main()
