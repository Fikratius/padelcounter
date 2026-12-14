"""Paired source-window replay with classical, neural and hybrid proposals."""
import sys,json,math
from pathlib import Path
from stereo import ROOT,load,dump
from detector_fusion import prepare
from mono_stereo import main

def run(a,b,pa,pb,out):
    A,B,YA,YB=map(load,(a,b,pa,pb))
    root=Path(out);root.mkdir(parents=True,exist_ok=True)
    preds={}
    for mode in ('classical','neural','hybrid'):
        x,y=prepare(A,YA,mode),prepare(B,YB,mode)
        ap,bp=root/(mode+'-panasonic.json'),root/(mode+'-gopro.json')
        dump(ap,x);dump(bp,y)
        target=root/(mode+'-tracks.json')
        main(ap,bp,target)
        preds[mode]=(x,y,load(str(target)+'.audit.json'))
    # Audit only after all candidate pipelines and trajectories have been saved.
    refs={**load(ROOT/'real13/anchors.json'),**load(ROOT/'real15/anchors.json')}
    report={'modes':{},'fullMatchPass':False,'verifiedPoints':0,'limitations':['Same real source windows, same prior clock offsets.','Coordinates are calibration pixels, not WPT pixels.','No verified absence labels or independently confirmed contacts.','External model is research-only pending licensing and held-out verification.']}
    for mode,(x,y,track) in preds.items():
        stats={}
        for cam,d in [('1',x),('2',y)]:
            idx={str(s['id']):{f['frame']:f for f in s['frames']} for s in d['segments']}
            q=dict(marks=0,top1At5=0,top1At15=0,oracleAt5=0,oracleAt15=0,missing=0)
            for rid,ref in refs.items():
                if rid not in idx:continue
                for f,u,v in ref[cam]:
                    q['marks']+=1
                    cs=idx[rid][f]['candidates']
                    if not cs:q['missing']+=1;continue
                    ds=[math.dist((u,v),p[:2]) for p in cs]
                    for tol in (5,15):
                        q['top1At'+str(tol)]+=int(ds[0]<=tol)
                        q['oracleAt'+str(tol)]+=int(min(ds)<=tol)
            stats[cam]=q
        report['modes'][mode]={'raw':stats,'track':track}
    dump(root/'integration-audit.json',report)
    print('INTEGRATED_VISION '+json.dumps({k:{'raw':v['raw'],'trackTotal':v['track']['total'],'net':[{q:r[q] for q in ('id','variant','published','tracks','nearNetControl','contacts')} for r in v['track']['rows'] if r['id']==2]} for k,v in report['modes'].items()}),flush=True)
if __name__=='__main__':run(*sys.argv[1:6])
