"""Reuse the existing track-first clock gate and flight fit on full neural
source tracks. Do not silently use zero offset if clock gate fails."""
import gzip,json,sys,itertools
from collections import deque
from pathlib import Path
import numpy as np
from stereo import ROOT,load
from source_clock_track_first import run as clock_run,at,evaluate
from mono_tracks import generate
from mono_stereo import assemble
from full_neural_inference import records,write

def fuse(a,b,out):
    out.mkdir(parents=True,exist_ok=True)
    clock_run(a,b,out/'clock')
    clock=load(out/'clock/report.json')['chosen']
    am=load(a/'panasonic-manifest.json');bm=load(b/'gopro-manifest.json')
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(ROOT/'calibration.json')]
    ar=records(a/'panasonic-ball.jsonl.gz');br=records(b/'gopro-ball.jsonl.gz')
    q=deque();nxt=next(br,None);frames=0;positions=0;fitWindows=0;rejected=0
    # Short chunks reuse existing independent tracklet generator and joint
    # fit. Only measured stereo pairs are projected. No interpolation.
    with gzip.open(out/'source-and-virtual.jsonl.gz','wt',compresslevel=3) as f:
        while True:
            aa=list(itertools.islice(ar,100))
            if not aa:break
            picked={}
            d=at(clock,(aa[0]['t']+aa[-1]['t'])/2)
            if d is not None:
                lo=aa[0]['t']+d-.15;hi=aa[-1]['t']+d+.15
                while q and q[0]['t']<lo:q.popleft()
                while nxt is not None and nxt['t']<=hi:
                    if nxt['t']>=lo:q.append(nxt)
                    nxt=next(br,None)
                if q:
                    A=generate([dict(frame=x['frame'],t=x['t'],candidates=x['ball']) for x in aa],budget=8)
                    B=generate([dict(frame=x['frame'],t=x['t'],candidates=x['ball']) for x in q],budget=8)
                    _,hs=evaluate(A,B,cal,d,cap=32);tracks,amb=assemble(hs);rejected+=amb;fitWindows+=bool(tracks)
                    for tr in tracks:
                        for o in tr['observations']:
                            if o['frame'] in picked:raise ValueError('overlapping selected stereo')
                            picked[o['frame']]=o['source']
            for row in aa:
                if row['frame']!=frames:raise ValueError('frame gap')
                p=picked.get(frames);positions+=p is not None
                # Latest virtual replay consumes this envelope. These are
                # source hypotheses, not verified or real virtual pixels.
                source={'p':{**p,'readyAt':row['t']+.30}} if p else None
                write(f,dict(frame=frames,t=row['t'],modes={'rate-aware':{'source':source,'observations':[]}}));frames+=1
            if frames%20000==0:print('NEURAL_FUSION_PROGRESS '+json.dumps(dict(frames=frames,positions=positions)),flush=True)
    if frames!=am['decoded']:raise ValueError('incomplete fusion')
    manifest=dict(frames=frames,duration=am['duration'],sourceDelay=.30,clockCertified=False,clock=clock,sourceCoverageCertified=False)
    (out/'source-manifest.json').write_text(json.dumps(manifest,indent=2))
    report=dict(frames=frames,positions=positions,fitWindows=fitWindows,suppressedAmbiguous=rejected,clock=clock,status='advisory_fusion' if clock.get('accepted') else 'blocked_clock',identityCertified=False,limitations=['Clock pilot uses held-out sampled windows; no synchronization certificate.','Two-second chunks, no linking across chunk boundaries. Source positions are measured-pair hypotheses.','No zero-offset fallback. No scoring.'])
    (out/'fusion-report.json').write_text(json.dumps(report,indent=2));print('FULL_NEURAL_FUSION '+json.dumps(report),flush=True)
if __name__=='__main__':fuse(*map(Path,sys.argv[1:4]))
