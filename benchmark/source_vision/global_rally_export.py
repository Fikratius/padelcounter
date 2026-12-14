"""Conservative whole-window association export, with honest offline readiness."""
import argparse,json,math,gzip
from pathlib import Path
from terminal_ray_recovery import records
from stereo import ROOT,load
from global_rally_graph import read_all,summary
from first_point_pair_filter import mono
from source_clock_track_first import at
from joint_neural_lag_ab import inverse
def main(a):
    g=load(a.graph);wins=[(w['id'],w['start'],w['end']) for w in g['windows']]
    manifest=load(a.base/'source-manifest.json');clock=manifest['clock']
    A=read_all(a.rawa,wins);B=read_all(a.rawb,[(i,s+at(clock,s)-.03,e+at(clock,e)+.03) for i,s,e in wins])
    old={}
    for r in records(a.base/'source-and-virtual.jsonl.gz'):
        if r['t']>max(e for i,s,e in wins):break
        p=(r['modes']['rate-aware'].get('source') or {}).get('p')
        if p:old[p['frame']]=p
    patches={};reports=[]
    for w in g['windows']:
        i,s,e=w['id'],w['start'],w['end']
        before={k:p for k,p in old.items() if s<=k/50<=e}
        new=[p for p in w['agreementPath'] if p['frame'] not in before]
        ma=mono(a.monoa,{p['frame'] for p in new}) if new else {}
        mb=mono(a.monob,{p['gopro_frame'] for p in new}) if new else {}
        ready=max([e]+[r['readyAt'] for r in A[i]]+[inverse(r['readyAt'],clock) for r in B[i]])
        # Preserve a clip-level availability bound, including discarded raw
        # candidates. Future-selected points are not causal measurements.
        for h in [h for v in w['variants'].values() for h in v['histories']]:
            for p in h['path']:p['rawReadyAt']=p['readyAt'];p['readyAt']=ready
        for p in w['agreementPath']:p['rawReadyAt']=p['readyAt'];p['readyAt']=ready
        kept=[]
        for p in new:
            if not ((p['frame'] in ma and math.dist(p['a'],ma[p['frame']])<=2) or (p['gopro_frame'] in mb and math.dist(p['b'],mb[p['gopro_frame']])<=2)):continue
            q=dict(p,rawReadyAt=p.get('rawReadyAt',p['readyAt']),readyAt=ready,identityCertified=False,calibrationCertified=False,scoreEligible=False,recovery='offline_whole_window_agreement_one_mono')
            patches[q['frame']]=q;kept.append(q)
        marks=load(ROOT/'real13/anchors.json').get(str(i))
        r=dict(id=i,start=s,end=e,readyAt=ready,added=len(kept),baseline=w['baseline'],filtered=summary(list(before.values())+kept,before,marks),paths=kept)
        reports.append(r);print(i,json.dumps({k:v for k,v in r.items() if k!='paths'}),flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    added=0;n=0
    with gzip.open(a.out/'source-and-virtual.jsonl.gz','wt',compresslevel=3) as f:
        for i,r in enumerate(records(a.base/'source-and-virtual.jsonl.gz')):
            assert i==r['frame'];n+=1
            if i in patches:
                m=r['modes']['rate-aware'];assert not m.get('source')
                m['source']={'p':patches[i]};added+=1
            f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    assert n==manifest['frames'] and added==len(patches)
    manifest.update(globalRallyOfflineDiagnostic=True,sourceCoverageCertified=False)
    (a.out/'source-manifest.json').write_text(json.dumps(manifest,indent=2))
    (a.report/'filtered.json').write_text(json.dumps(dict(frames=n,added=added,windows=reports,scoreEligible=False),indent=2))
    (a.report/'graph-ready.json').write_text(json.dumps(g,separators=(',',':')))
    print('export',added,n,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('graph','base','rawa','rawb','monoa','monob','out','report'):p.add_argument(k,type=Path)
    main(p.parse_args())
