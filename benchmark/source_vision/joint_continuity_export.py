"""Reproduce the continuity-filtered diagnostic full replay, preserving all
previous baseline observations and their archived availability times."""
import argparse,gzip,json
from pathlib import Path
from terminal_ray_recovery import records

def run(src,report,out,variant='0'):
    q=json.loads(report.read_text())
    keep={p['frame'] for w in q['windows'] for p in w['variants'][variant]['paths']}
    out.mkdir(parents=True,exist_ok=True)
    removed=retained=frames=0
    with gzip.open(out/'source-and-virtual.jsonl.gz','wt',compresslevel=3) as f:
        for i,r in enumerate(records(src/'source-and-virtual.jsonl.gz')):
            if i!=r['frame']:raise ValueError('frame gap')
            m=r['modes']['rate-aware'];p=(m.get('source') or {}).get('p')
            if p and p.get('recovery')=='joint_neural_stereo_advisory':
                if i not in keep:m['source']=None;removed+=1
                else:retained+=1
            f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
            frames+=1
    m=json.loads((src/'source-manifest.json').read_text())
    if frames!=m['frames']:raise ValueError('incomplete replay')
    m.update(continuityFilterDiagnostic=True,sourceCoverageCertified=False)
    (out/'source-manifest.json').write_text(json.dumps(m,indent=2))
    print(dict(frames=frames,removed=removed,retained=retained),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('src','report','out'):p.add_argument(k,type=Path)
    p.add_argument('--variant',default='0');a=p.parse_args()
    run(a.src,a.report,a.out,a.variant)
