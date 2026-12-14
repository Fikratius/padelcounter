"""Reproduce the direct/temporal virtual match lanes and serve follow-up."""
import argparse,gzip,json
from pathlib import Path
from collections import Counter
from continuous_match_understanding import behavior,serve_scan,timeline
from serve_continuation import refine
def main():
    p=argparse.ArgumentParser()
    for k in ('players','rays','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    states,beh=behavior(list(map(json.loads,gzip.open(a.players,'rt'))))
    r=json.loads(a.rays.read_text());o={}
    for name in ('direct','assisted'):
        ball=r[name];serves,c=serve_scan(ball,states);events=timeline(ball,states,beh,serves,4388.04)
        o[name]=dict(ballSamples=len(ball),serveScan=c,events=events,counts=Counter(e['kind'] for e in events),serves=serves)
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'virtual-understanding.json').write_text(json.dumps(o,indent=2,allow_nan=False))
    q=refine(o['direct']['serves'],r['direct'])
    (a.out/'serve-refined.json').write_text(json.dumps(dict(candidates=q,counts=Counter(e['continuation']['status'] for e in q),scoreEligible=False),indent=2))
if __name__=='__main__':main()
