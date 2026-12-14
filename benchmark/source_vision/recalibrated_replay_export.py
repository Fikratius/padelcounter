"""Offline diagnostic re-triangulation of the archived measured source pairs.
No winner labels; no promotion of approximate calibration to certified geometry.
"""
import argparse,gzip,json
from pathlib import Path
from collections import Counter
import numpy as np
from stereo import load,pair
from terminal_ray_recovery import recover,records
from players import PlayerProposals

def recalc(p,cal):
    q=pair([p['a']],[p['b']],cal,p['frame'],p['gopro_frame'],p['clockResidual'])
    if len(q)!=1:return None
    # Invalidate flight coefficients and source ranking metadata tied to
    # the previous geometry. Preserve original pixel/time provenance.
    return dict(q[0],readyAt=p['readyAt'],identityCertified=False,calibrationCertified=False,recovery='recalibrated_original_pair_advisory')

def run(a):
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(a.calibration)]
    manifest=load(a.archive/'source-manifest.json');clock=manifest['clock']
    # Fixed window chosen by prior diagnostic. Only recover actual pairs.
    ar=[r for r in records(a.a) if 676.8<=r['t']<=678.2]
    br=[r for r in records(a.b) if 676.6<=r['t']<=678.4]
    base=[r for r in records(a.archive/'source-and-virtual.jsonl.gz') if 676.8<=r['t']<=677.70]
    added,recovery=recover(base,ar,br,cal,clock,677.30,677.70)
    a.out.mkdir(parents=True,exist_ok=True)
    stats=Counter();windows={36:Counter(),52:Counter()};shifts=[]
    with gzip.open(a.out/'source-and-virtual.jsonl.gz','wt',compresslevel=3) as f:
        for i,r in enumerate(records(a.archive/'source-and-virtual.jsonl.gz')):
            assert r['frame']==i
            mode=r['modes']['rate-aware'];p=(mode.get('source') or {}).get('p')
            q=recalc(p,cal) if p else added.get(i)
            stats['frames']+=1;stats['oldPairs']+=bool(p);stats['newPairs']+=bool(q)
            if p and not q:stats['rejectedOldPairs']+=1
            if q and not p:stats['newRecoveredPairs']+=1
            if q and p:shifts.append(float(np.linalg.norm(np.asarray(q['xyz'])-p['xyz'])))
            for ident,(s,e) in [(36,(677.06,677.70)),(52,(1020.38,1021.14))]:
                if s<=r['t']<=e:
                    windows[ident]['old']+=bool(p);windows[ident]['new']+=bool(q)
                    if q:windows[ident]['negativeHeight']+=q['xyz'][2]<0
            mode['source']={'p':q} if q else None
            mode.pop('sourceAlternatives',None);mode['observations']=[]
            f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    assert stats['frames']==manifest['frames']
    pp=PlayerProposals(cal[0]);pc=Counter()
    with gzip.open(a.out/'panasonic-players.jsonl.gz','wt',compresslevel=3) as f:
        for r in records(a.players):
            out=[]
            for p in r['players']:
                pc['input']+=1
                if not p.get('box'):pc['missingBox']+=1;continue
                x,y,w,h=p['box'];q=pp.position(x+w/2,y+h-2)
                if q is None:pc['rejected']+=1;continue
                pc['retained']+=1
                pc['sideChanged']+=int((-1 if q[1]<10 else 1)!=p['side'])
                out.append(dict(p,xy=q,side=-1 if q[1]<10 else 1))
            f.write(json.dumps(dict(frame=r['frame'],t=r['t'],players=out),separators=(',',':'),allow_nan=False)+'\n')
    manifest.update(calibrationCertified=False,sourceCoverageCertified=False,recalibratedDiagnostic=True)
    (a.out/'source-manifest.json').write_text(json.dumps(manifest,indent=2))
    report=dict(counts=dict(stats),windows={i:dict(q) for i,q in windows.items()},recovery36=recovery,playerCounts=dict(pc),medianXYZShift=float(np.median(shifts)),scoreEligible=False,calibrationCertified=False,limitations=['Only already-selected source pairs and fixed recovery window, not full raw detector refusion.','Original ball IDs not certified.','New geometry chosen on static landmarks, not match score.'])
    (a.out/'recalibration-export-report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','calibration','a','b','players','out'):p.add_argument(k,type=Path)
    run(p.parse_args())
