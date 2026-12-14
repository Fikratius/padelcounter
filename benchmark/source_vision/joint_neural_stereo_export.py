"""Diagnostic replacement of absent source observations only.
No reference labels consumed, and no inferred points published as measured.
"""
import argparse,json,gzip
from pathlib import Path
from collections import Counter
from terminal_ray_recovery import records

def run(base,report,out,variant):
    q=json.loads(report.read_text())
    additions={}
    for w in q['windows']:
        for p in w['paths'][variant]:
            fr=p['frame']
            if fr in additions:raise ValueError('duplicate leading candidate')
            additions[fr]=dict(p,readyAt=max(p.get('readyAt',0),fr/50+.30),identityCertified=False,calibrationCertified=False,recovery='joint_neural_stereo_advisory')
    # Window-wide path assembly uses future evidence. Make all rows available
    # only at the end of their corresponding search window.
    for w in q['windows']:
        paths=w['paths'][variant]
        if paths:
            ready=max(p['frame']/50 for p in paths)+.5
            for p in paths:additions[p['frame']]['readyAt']=max(additions[p['frame']]['readyAt'],ready)
    out.mkdir(parents=True,exist_ok=True)
    stats=Counter()
    with gzip.open(out/'source-and-virtual.jsonl.gz','wt',compresslevel=3) as f:
        for i,r in enumerate(records(base/'source-and-virtual.jsonl.gz')):
            if i!=r['frame']:raise ValueError('archive frame gap')
            m=r['modes']['rate-aware']
            if i in additions:
                if m.get('source'):stats['preservedExisting']+=1
                else:m['source']={'p':additions[i]};stats['added']+=1
            stats['frames']+=1
            f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    m=json.loads((base/'source-manifest.json').read_text())
    if stats['frames']!=m['frames']:raise ValueError('incomplete replay')
    m.update(sourceCoverageCertified=False,calibrationCertified=False,jointNeuralDiagnostic=True)
    (out/'source-manifest.json').write_text(json.dumps(m,indent=2))
    (out/'export-report.json').write_text(json.dumps(dict(counts=dict(stats),variant=variant,scoreEligible=False),indent=2))
    print(dict(stats),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('base','report','out'):p.add_argument(k,type=Path)
    p.add_argument('--variant',default='neural64')
    a=p.parse_args();run(a.base,a.report,a.out,a.variant)
