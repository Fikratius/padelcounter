"""Experimental full archive: fill only empty source slots with filtered pairs."""
import argparse,json,gzip,math
from pathlib import Path
from terminal_ray_recovery import records
def run(a):
    manifest=json.loads((a.base/'source-manifest.json').read_text())
    patches={}
    for file in a.filters:
        r=json.loads(file.read_text())
        for p in r['lanes']['one_mono']['paths']:
            k=p['frame']
            if k in patches or not r['start']<=k/50<=r['end'] or p['readyAt']<k/50:raise ValueError('bad patch')
            patches[k]=dict(p,identityCertified=False,calibrationCertified=False,scoreEligible=False,recovery='two_widths_one_mono_advisory')
    a.out.mkdir(parents=True,exist_ok=True);n=0;added=0
    with gzip.open(a.out/'source-and-virtual.jsonl.gz','wt',compresslevel=3) as f:
        for i,r in enumerate(records(a.base/'source-and-virtual.jsonl.gz')):
            if i!=r['frame']:raise ValueError('source clock')
            if i in patches:
                m=r['modes']['rate-aware']
                if m.get('source'):raise ValueError('overwrite')
                m['source']={'p':patches[i]};added+=1
            f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n');n+=1
    assert n==manifest['frames'] and added==len(patches)
    manifest.update(firstPointRecoveryDiagnostic=True,sourceCoverageCertified=False)
    (a.out/'source-manifest.json').write_text(json.dumps(manifest,indent=2))
    q=dict(frames=n,added=added,scoreEligible=False);(a.out/'patch-report.json').write_text(json.dumps(q,indent=2));print(q,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path);p.add_argument('out',type=Path);p.add_argument('filters',type=Path,nargs='+');run(p.parse_args())
