"""Soft player-foot context for original-camera candidates.
Persistent shoe-like fragments are advisory clutter, not a hard pixel mask.
A real ball close to feet remains possible. No certified identity."""
import argparse,bisect,json,math
from pathlib import Path
import numpy as np
from terminal_ray_recovery import records
from stereo import ROOT,load
from joint_neural_lag_ab import read
from source_clock_track_first import at
from direct_pair_beam import candidates,beam
from joint_path_continuity import grade

def foot_context(p,ps):
    if not ps or abs(ps['t']-p['frame']/50)>.12 or not -.05<=p['xyz'][2]<=.35:return False
    u,v=p['a']
    for q in ps['players']:
        x,y,w,h=q['box']
        if x-.08*w<=u<=x+1.08*w and y+.82*h<=v<=y+1.05*h and math.dist(q['xy'],p['xyz'][:2])<=.85:return True
    return False

def annotate(rows,players):
    times=[q['t'] for q in players]
    for t,ps in rows:
        k=bisect.bisect_left(times,t)
        q=min((players[j] for j in (k-1,k) if 0<=j<len(players)),key=lambda x:abs(x['t']-t),default=None)
        for p in ps:p['footCue']=int(foot_context(p,q))
    return rows

def attached(path):
    if len(path)<6 or (path[-1]['frame']-path[0]['frame'])/50<.12:return False
    if sum(p.get('footCue',0) for p in path)<.8*len(path):return False
    speed=[math.dist(a['xyz'],b['xyz'])/((b['frame']-a['frame'])/50) for a,b in zip(path,path[1:])]
    return np.median(speed)<=2.5 and np.median([p['xyz'][2] for p in path])<=.30

def main():
    p=argparse.ArgumentParser()
    for k in ('archive','calibration','rawa','rawb','players','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(a.calibration)]
    clock=load(a.archive/'source-manifest.json')['clock']
    wins=[(4,63.4,64.7),(17,294.2,295.6),(20,347.3,348.8),(36,664.2,665.4),(110,156.4,158.0),(120,355.8,357.5)]
    wb=[(i,s+at(clock,s)-.10,e+at(clock,e)+.10) for i,s,e in wins]
    ra=read(a.rawa,wins);rb=read(a.rawb,wb);players=list(records(a.players))
    ref=load(ROOT/'real13/anchors.json');result=[]
    for i,s,e in wins:
        rows=annotate(candidates(ra[i],rb[i],cal,clock),players);variants={}
        for name,pen in [('base',0),('soft',.65)]:
            sel,frag=beam(rows,footPenalty=pen)
            flagged=[p for p in frag if attached(p)]
            kept=[p for f in frag if not attached(f) for p in f]
            q=dict(selected=len(sel),attachedFragments=len(flagged),attachedPairs=sum(map(len,flagged)),retained=len(kept),paths=kept,flaggedIntervals=[[f[0]['frame']/50,f[-1]['frame']/50] for f in flagged])
            if i>=100:q['marks']=grade(ref[str(i-100)],kept)
            variants[name]=q
        r=dict(id=i,start=s,end=e,variants=variants)
        result.append(r);print(i,json.dumps({k:{a:b for a,b in v.items() if a!='paths'} for k,v in variants.items()}),flush=True)
    a.out.write_text(json.dumps(dict(windows=result,scoreEligible=False,limitations=['Same development windows; visually identified footwear in point20 motivates the feature.','No independent generalization or full-match clutter labels.','Original camera player boxes, not actual SWOOSH camera imagery.']),indent=2))
if __name__=='__main__':main()
