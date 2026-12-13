"""Label-free visual clock scan; estimates are advisory, not certified.
Choose offsets using multi-frame motion support, not known points or anchors.
"""
import json,sys,bisect,math
from pathlib import Path
import numpy as np
from stereo import ROOT,load,dump,reconstruct

def objective(frames):
    # A static coincidence cannot establish synchronization. Measure
    # supported moving trajectories with at least three consistent positions.
    values=[]
    for f in frames:
        a=[c for c in f['candidates'] if c['motionSupport']>=.5]
        values.append(max((min(2,c['motionSupport'])*(1-.5*c['sep']/.135) for c in a),default=0))
    return float(np.mean(values)) if values else 0.

def scan(a,b,ta,tb,cal,ia,ib,offsets):
    res=[]
    for off in offsets:
        f,_=reconstruct(a,b,ta,tb,cal,off,50,ia,ib)
        res.append(dict(offset=off,objective=objective(f),frames=f))
    ranked=sorted(res,key=lambda r:-r['objective'])
    best=ranked[0];second=next((x for x in ranked[1:] if abs(x['offset']-best['offset'])>=.035),ranked[1])
    # Don't label weak/boundary maxima as valid estimates. An adjacent
    # maximum is expected for two cameras of different frame rates.
    accepted=best['objective']>=.04 and best['objective']>=second['objective']*1.12 and best['offset'] not in (offsets[0],offsets[-1])
    return best,accepted,[{k:v for k,v in x.items() if k!='frames'} for x in res],second

def archive(out):
    cal=[{k:np.asarray(v) for k,v in x.items()} for x in load(ROOT/'calibration.json')]
    refined=load(ROOT/'real15/refined.json');rows=[];pred={}
    offsets=[round(i*.02,3) for i in range(-6,7)]
    for folder,ids in [('real13',[10,12,17,20]),('real15',[22,36,52])]:
        for rid in ids:
            data=[{int(k):v for k,v in load(ROOT/f'{folder}/cand-{rid}-{c}.json').items()} for c in (1,2)]
            ks=[list(range(min(x),max(x)+1)) for x in data]
            a,b=[[x.get(k,[]) for k in keys] for x,keys in zip(data,ks)]
            ta=[k/50 for k in ks[0]];tb=[k/(60000/1001) for k in ks[1]]
            best,accepted,curve,second=scan(a,b,ta,tb,cal,*ks,offsets)
            prior=load(ROOT/f'real13/stereo-{rid}.json')['offset'] if folder=='real13' else refined[str(rid)]['offset']
            base,_=reconstruct(a,b,ta,tb,cal,0,50,*ks)
            historical,_=reconstruct(a,b,ta,tb,cal,prior,50,*ks)
            rows.append(dict(id=rid,split=folder,estimatedOffset=best['offset'],accepted=accepted,priorOffset=prior,objective=best['objective'],runnerUp=second['objective'],curve=curve))
            pred[str(rid)]={'zero':base,'prior':historical,'visual_best':best['frames'],'visual_policy':best['frames'] if accepted else base}
    dump(out,{'rows':rows,'predictions':pred,'clockCertified':False})
    # Audit only after all offsets and their candidate streams are saved.
    refs={k:load(ROOT/f'{k}/anchors.json') for k in ('real13','real15')}
    totals={k:0 for k in ('marks','zero','prior','visual_best','visual_policy')}
    for r in rows:
        gt=refs[r['split']][str(r['id'])]
        r['marks']=sum(map(len,gt.values()));totals['marks']+=r['marks']
        for mode,fs in pred[str(r['id'])].items():
            idx={1:{},2:{}}
            for f in fs:
                for p in f['candidates']:
                    for cam,fr,uv in ((1,p['frame'],p['a']),(2,p['gopro_frame'],p['b'])):
                        idx[cam].setdefault(fr,[]).append(uv)
            n=sum(any(math.dist((x,y),p)<=15 for p in idx[int(cam)].get(fr,[])) for cam,marks in gt.items() for fr,x,y in marks)
            r[mode]=n;totals[mode]+=n
    report={'rows':rows,'total':totals,'acceptedWindows':sum(r['accepted'] for r in rows),'limitations':['Visual motion score is not a calibrated time offset.','0.02s scan spacing; historical offsets may be fitted to these anchors.','Known 2D marks used only after predictions; no winners or score used.','Rejected windows fall back to zero for comparison only; never certified.']}
    dump(str(out)+'.audit.json',report);print('VISUAL_CLOCK '+json.dumps(report),flush=True)

if __name__=='__main__':archive(sys.argv[1])
