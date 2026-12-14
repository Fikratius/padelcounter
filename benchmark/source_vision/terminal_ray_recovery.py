"""Diagnostic recovery of measured pairs across a ballistic-fit gap.
Require same local 2D track IDs as preceding stereo anchors.
No winner input, no extrapolated or transported XYZ treated as measured.
"""
import argparse,gzip,json,bisect
from pathlib import Path
from collections import Counter
import numpy as np
from stereo import ROOT,load,pair
from source_clock_track_first import at

def records(p):
    with gzip.open(p,'rt') as f:yield from map(json.loads,f)

def recover(base,a,b,cal,clock,start,end):
    aa={r['frame']:r for r in a};bb={r['frame']:r for r in b};bt=[r['t'] for r in b]
    anchors=[(r['t'],r['modes']['rate-aware']['source']['p']) for r in base if start-.35<=r['t']<start and r['modes']['rate-aware'].get('source')]
    ids=Counter((aa[p['frame']]['trackId'],bb[p['gopro_frame']]['trackId']) for t,p in anchors if p['frame'] in aa and p['gopro_frame'] in bb and aa[p['frame']]['ball'] and bb[p['gopro_frame']]['ball'])
    if not ids:return {},dict(reason='no_anchor_track')
    key,n=ids.most_common(1)[0]
    if n<3 or None in key:return {},dict(reason='insufficient_anchor_track',anchors=n)
    extra={};c=Counter();audit=[]
    for r in base:
        t=r['t']
        if not start<=t<=end:continue
        c['frames']+=1
        if r['modes']['rate-aware'].get('source'):c['alreadyPresent']+=1;continue
        x=aa.get(r['frame']);off=at(clock,t)
        if not x or not x['ball'] or x['trackId']!=key[0] or off is None:c['missingAnchorTrackA']+=1;continue
        j=bisect.bisect_left(bt,t+off);ns=[k for k in (j-1,j) if 0<=k<len(b)]
        if not ns:c['missingB']+=1;continue
        y=b[min(ns,key=lambda k:abs(bt[k]-t-off))];dt=y['t']-t-off
        if abs(dt)>.010 or not y['ball'] or y['trackId']!=key[1]:c['missingAnchorTrackB']+=1;continue
        c['pairedPixels']+=1
        ps=pair(x['ball'],y['ball'],cal,x['frame'],y['frame'],dt)
        if len(ps)!=1:c['geometryRejected']+=1;continue
        p=ps[0];audit.append(dict(t=t,xyz=p['xyz'],sep=p['sep'],clockResidual=dt))
        # Source ray gap remains a heuristic. Reject implausibly low angle or poor geometry.
        if p['sep']>.09 or p['angle']<.05:c['qualityRejected']+=1;continue
        extra[r['frame']]=dict(p,readyAt=t+.30,recovery='anchored_raw_pair_advisory',identityCertified=False)
        c['recovered']+=1
    return extra,dict(anchorTrackIds=list(key),anchorPairs=n,counts=dict(c),rawPairAudit=audit)

def run(archive,a,b,out,start,end):
    m=load(archive/'source-manifest.json');clock=m['clock']
    if not clock.get('accepted'):raise ValueError('no clock')
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(ROOT/'calibration.json')]
    ar=[r for r in records(a) if start-.5<=r['t']<=end+.5]
    br=[r for r in records(b) if start-.7<=r['t']<=end+.7]
    base=[r for r in records(archive/'source-and-virtual.jsonl.gz') if start-.5<=r['t']<=end]
    extra,report=recover(base,ar,br,cal,clock,start,end)
    out.mkdir(parents=True,exist_ok=True)
    with gzip.open(out/'source-and-virtual.jsonl.gz','wt',compresslevel=3) as f:
        for i,r in enumerate(records(archive/'source-and-virtual.jsonl.gz')):
            if i in extra:
                mode=r['modes']['rate-aware']
                assert not mode.get('source')
                mode['source']={'p':extra[i]}
            f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    assert i+1==m['frames']
    m.update(sourceCoverageCertified=False,terminalRecoveryDiagnostic=True)
    (out/'source-manifest.json').write_text(json.dumps(m,indent=2))
    report.update(start=start,end=end,confirmed=False,scoreEligible=False)
    (out/'recovery-report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','a','b','out'):p.add_argument(k,type=Path)
    p.add_argument('--start',type=float,required=True);p.add_argument('--end',type=float,required=True);a=p.parse_args()
    run(a.archive,a.a,a.b,a.out,a.start,a.end)
