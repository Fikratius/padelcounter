"""Nearest-exposure timing diagnostics, not hardware synchronization proof."""
from bisect import bisect_left
from statistics import median
import argparse,json
from pathlib import Path
from .physical_capture import validate

def audit(times,max_skew_ns=2_000_000):
    if len(times)!=4 or any(len(t)<2 or any(b<=a for a,b in zip(t,t[1:])) for t in times):raise ValueError('invalid timelines')
    lo=max(t[0] for t in times);hi=min(t[-1] for t in times)
    ticks=[t for t in times[0] if lo<=t<=hi];used=[-1]*4;skews=[];unmatched=0
    for t in ticks:
        indices=[]
        for seq in times:
            j=bisect_left(seq,t);choices=[k for k in (j-1,j) if 0<=k<len(seq)];indices.append(min(choices,key=lambda k:abs(seq[k]-t)))
        stamps=[seq[j] for seq,j in zip(times,indices)];skew=max(stamps)-min(stamps)
        if skew>max_skew_ns or any(j<=u for j,u in zip(indices,used)):unmatched+=1;continue
        used=indices;skews.append(skew)
    return {'referenceTicks':len(ticks),'matched':len(skews),'unmatched':unmatched,'medianSkewNs':median(skews) if skews else None,'maxSkewNs':max(skews) if skews else None,'thresholdNs':max_skew_ns,'syncCertified':False}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();validate(a.root);m=json.loads((a.root/'capture.json').read_text());times=[[r['capture_ns'] for r in json.loads((a.root/c['timestamps']['path']).read_text())] for c in m['cameras']];print(json.dumps(audit(times),indent=2))
