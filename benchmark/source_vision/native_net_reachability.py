"""Generate uncertain source-camera anchor states from actual selected
ray timestamps around stable net hypotheses. No score input."""
import argparse,json,math,gzip
from collections import Counter
from pathlib import Path
import numpy as np
from stereo import load
from surface_pixel_audit import project
def records(p):
    with gzip.open(p,'rt') as f:
        for l in f:yield json.loads(l)
def main(a):
    survey=load(a.survey);seeds=[r for r in survey['results'] if r['status']=='net_contact_hypothesis'];clock=load(a.archive/'source-manifest.json')['clock']
    cal=load(a.calibration);tracks=[]
    for c,path in enumerate((a.a,a.b)):
        ids={r['trackPair'][c] for r in seeds};bank={i:[] for i in ids}
        for r in records(path):
            if r['trackId'] not in ids or len(r['ball'])!=1:continue
            t=r['t'] if c==0 else (r['t']-clock['offset']+clock['drift']*clock['center'])/(1+clock['drift'])
            bank[r['trackId']].append([t,*r['ball'][0][:2]])
        tracks.append({k:np.asarray(v) for k,v in bank.items()})
    out=[]
    for r in seeds:
        tn=r['contactTime'];cut=r['t']+r['radius'];pair=r['trackPair'];s=r['side']
        models=[r['models']['net']]+[v['net'] for v in r['variants']]
        for sc in r['scales']:
            n=sc['models'].get('net')
            if n and n['testRms']<=3.5 and abs(n['t']-models[0]['t'])<=.06 and math.dist(n['xyz'],models[0]['xyz'])<=.25:models.append(n)
        # Last time with measured original observations from both cameras.
        # They need not be simultaneous; model evaluation uses actual t.
        last=[]
        for c,tid in enumerate(pair):
            tr=tracks[c][tid];w=tr[(tr[:,0]>tn+.08)&(tr[:,0]<=cut)]
            if len(w)<4:break
            last.append(w)
        if len(last)!=2:
            out.append({'t':tn,'status':'no_joint_suffix'});continue
        anchor=min(w[-1,0] for w in last);states=[]
        for n in models:
            d=anchor-(r['t']+n['t']);p=np.array(n['xyz'])+d*np.array(n['post'])+np.array([0,0,-4.905*d*d]);v=np.array(n['post'])+np.array([0,0,-9.81*d])
            states.append({'xyz':p.tolist(),'velocity':v.tolist()})
        # Verify the latest measured rays are compatible with the nominal
        # model. They may overlap training; not independent truth.
        errors=[]
        for c,w in enumerate(last):
            n=models[0];d=w[:,0]-(r['t']+n['t'])
            p=np.array(n['xyz'])+d[:,None]*np.array(n['post'])+np.column_stack([d*0,d*0,-4.905*d*d])
            err=np.linalg.norm(project(cal[c],p)-w[:,1:],axis=1)
            errors.append(float(np.sqrt(np.mean(err**2))))
        out.append({'t':tn,'anchor':float(anchor),'side':s,'states':states,'suffixRms':errors,'status':'conditional_state' if max(errors)<=4 else 'suffix_inconsistent','trackPair':pair})
    a.out.write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('survey','archive','calibration','a','b','out'):p.add_argument(k,type=Path)
    main(p.parse_args())
