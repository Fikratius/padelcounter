"""Independent 2D-first pipeline with an explicit input candidate budget.
The raw detector ranking is pre-existing; labels never affect truncation.
Budget sweeps are development experiments, not certified ball recall.
"""
import json,sys,math
from pathlib import Path
import numpy as np
from stereo import ROOT,load,dump
from mono_stereo import main
def prepare(d,cap):
    out={**d,'segments':[]}
    for s in d['segments']:
        out['segments'].append({**s,'frames':[{**f,'candidates':f['candidates'][:cap]} for f in s['frames']]})
    return out
def raw_diagnostics(A,B):
    refs={**load(ROOT/'real13/anchors.json'),**load(ROOT/'real15/anchors.json')}
    report={}
    for cam,d in [('1',A),('2',B)]:
        idx={str(s['id']):{r['frame']:np.asarray(r['candidates'],float).reshape(-1,3) for r in s['frames']} for s in d['segments']}
        distance=[];rank=[];area=[];all_area=[];counts=[];caps={}
        for rid,ref in refs.items():
            if rid not in idx:continue
            for f,x,y in ref[cam]:
                cs=idx[rid].get(f,np.empty((0,3)))
                if not len(cs):continue
                ds=np.linalg.norm(cs[:,:2]-[x,y],axis=1);i=int(ds.argmin())
                distance.append(float(ds[i]));rank.append(i+1);area.append(float(cs[i,2]));all_area.extend(cs[:,2]);counts.append(len(cs))
                for cap in (12,24,36,48,96):
                    q=caps.setdefault(str(cap),{str(r):0 for r in (3,5,15)})
                    for r in (3,5,15):q[str(r)]+=int(np.min(ds[:cap])<=r)
        report[cam]={'marks':len(distance),'caps':caps,'medianNearestRank':float(np.median(rank)),'medianNearestArea':float(np.median(area)),'medianAllArea':float(np.median(all_area)),'meanCandidates':float(np.mean(counts))}
    return report
def run(a,b,out,cap):
    A,B=load(a),load(b)
    parent=Path(out).parent;parent.mkdir(parents=True,exist_ok=True)
    pa,pb=parent/'panasonic-budget.json',parent/'gopro-budget.json'
    dump(pa,prepare(A,cap));dump(pb,prepare(B,cap))
    # Model stage is complete before opening annotations for raw diagnostics.
    main(pa,pb,out)
    diag=raw_diagnostics(A,B);dump(str(out)+'.raw-audit.json',diag);print('MONO_BUDGET_RAW '+json.dumps({'cap':cap,'diagnostics':diag}),flush=True)
if __name__=='__main__':run(*sys.argv[1:4],int(sys.argv[4]))
