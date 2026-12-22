"""Compare paired independent match evaluations; never promote on training metrics."""
import json
import argparse
from pathlib import Path

def evaluate(baseline,candidate):
    def index(rows):
        out={}
        for r in rows:
            if r.get('split')!='test' or r.get('independentReference') is not True or r.get('fullMatch') is not True: raise ValueError('independent full test match required')
            k=r['match_id']
            if k in out: raise ValueError('duplicate match')
            out[k]=r
        return out
    a,b=index(baseline),index(candidate)
    if len(a)<2 or a.keys()!=b.keys(): raise ValueError('need same two or more held-out matches')
    gains=[]
    for k in a:
        x,y=a[k],b[k]
        if any(x[f]!=y[f] for f in ('reference_sha256','video_sha256','rig_sha256','referencePoints')): raise ValueError('incompatible evaluation')
        if x['referencePoints']<=0: raise ValueError('empty reference')
        def errors(r): return sum(r[f] for f in ('missed','extra','wrongWinner'))
        gains.append(errors(x)-errors(y))
    return dict(eligible=min(gains)>=0 and sum(gains)>0,matchGains=dict(zip(a,gains)),scoreCertified=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('baseline','candidate','out'):p.add_argument(k,type=Path)
    a=p.parse_args();a.out.write_text(json.dumps(evaluate(json.loads(a.baseline.read_text()),json.loads(a.candidate.read_text())),indent=2))
