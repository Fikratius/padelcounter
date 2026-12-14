"""Measure stereo retention on original pixel windows, not archived proposals.

Budget per image identity, independent image trajectory support and broad 3D
temporal search. No anchor coordinates or score labels enter inference.
"""
import json,sys,bisect,math
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
from stereo import ROOT,load,dump,pair,rank
from continuous_track import solve,surface_contacts

def image_support(rows):
    t=np.asarray([r['t'] for r in rows]);pts=[np.asarray(r['candidates'],float).reshape(-1,3)[:,:2] for r in rows]
    trees=[cKDTree(p) if len(p) else None for p in pts]
    scores=[]
    for i,C in enumerate(pts):
        best=np.zeros(len(C))
        if not len(C):scores.append(best);continue
        for direction in (-1,1):
            # Two observed endpoints and several supporting intermediate or
            # extrapolated positions. No synthetic image points are emitted.
            for gap in (3,5,7):
                j=i+direction*gap
                if not 0<=j<len(t) or not len(pts[j]):continue
                dt=t[j]-t[i]
                vel=(pts[j][None,:,:]-C[:,None,:])/dt
                speed=np.linalg.norm(vel,axis=2)
                ii,jj=np.where((speed>=45)&(speed<=2300))
                if not len(ii):continue
                v=vel[ii,jj];start=C[ii]
                support=np.zeros(len(ii));n=0
                for d in (-2,-1,1,2,4,6):
                    k=i+direction*d
                    if k==j or not 0<=k<len(t) or trees[k] is None:continue
                    delta=t[k]-t[i];err,_=trees[k].query(start+v*delta,k=1)
                    tol=2.2+20*abs(delta)+220*delta*delta
                    support+=np.maximum(0,1-err/tol);n+=1
                if n<3:continue
                q=support/n
                np.maximum.at(best,ii,q)
        scores.append(best)
    return scores

def diverse(rows,budget,score_key,max_per_view=3):
    chosen=[];a=defaultdict(int);b=defaultdict(int);seen=set()
    # Quotas stop a single 2D candidate from consuming the stereo beam.
    for cap in (max_per_view,2*max_per_view,100000):
        for r in sorted(rows,key=lambda x:-x[score_key]):
            ka,kb=tuple(r['a']),tuple(r['b']);key=(ka,kb)
            if key in seen or a[ka]>=cap or b[kb]>=cap:continue
            if any(np.linalg.norm(np.asarray(r['xyz'])-np.asarray(p['xyz']))<.10 and (ka==tuple(p['a']) or kb==tuple(p['b'])) for p in chosen):continue
            chosen.append(r);seen.add(key);a[ka]+=1;b[kb]+=1
            if len(chosen)>=budget:return chosen
    return chosen

def pools(a,b,cal,offset):
    sa,sb=image_support(a),image_support(b);ta=[r['t'] for r in a];tb=[r['t'] for r in b]
    step=float(np.median(np.diff(tb)));out=[]
    for i,r in enumerate(a):
        target=r['t']+offset;j=bisect.bisect_left(tb,target)
        ns=[k for k in (j-1,j) if 0<=k<len(b)]
        if not ns:out.append([]);continue
        k=min(ns,key=lambda k:abs(tb[k]-target));dt=tb[k]-target
        if abs(dt)>step*.55:out.append([]);continue
        A,B=r['candidates'],b[k]['candidates']
        ra={tuple(p[:2]):j for j,p in enumerate(A)};rb={tuple(p[:2]):j for j,p in enumerate(B)}
        cs=pair(A,B,cal,r['frame'],b[k]['frame'],dt)
        for c in cs:
            ia,ib=ra[tuple(c['a'])],rb[tuple(c['b'])]
            u,v=sa[i][ia],sb[k][ib]
            motion=.6*min(u,v)+.4*max(u,v)
            visual=.5*(math.exp(-ia/18)+math.exp(-ib/18))
            geometry=1-c['sep']/.135
            c['imageSupport']=float(motion);c['imageRank']=float(visual)
            c['prescore']=float(.55*motion+.30*visual+.15*geometry)
        out.append(cs)
    return out,ta

def temporal(rows,times,budget=128):
    p=[diverse(row,budget,'prescore',max_per_view=4) for row in rows]
    xyz=[np.asarray([q['xyz'] for q in r],float).reshape(-1,3) for r in p]
    trees=[cKDTree(x) if len(x) else None for x in xyz]
    for i,C in enumerate(xyz):
        support=np.zeros(len(C))
        for g in (2,3,5):
            if i<g or i+g>=len(xyz) or not len(C) or trees[i-g] is None or trees[i+g] is None:continue
            d1=times[i]-times[i-g];d2=times[i+g]-times[i]
            if not 0<d1<=.15 or not 0<d2<=.15:continue
            P=xyz[i-g]
            # Bounded by physical reach; vectorized nearest future support.
            lists=trees[i-g].query_ball_point(C,42*d1)
            ci=np.repeat(np.arange(len(C)),[len(q) for q in lists])
            if not len(ci):continue
            pi=np.concatenate(lists).astype(int);vel=(C[ci]-P[pi])/d1
            speed=np.linalg.norm(vel,axis=1);ok=speed>=1.2
            ci=ci[ok];vel=vel[ok]
            if not len(ci):continue
            guess=C[ci]+vel*d2;guess[:,2]-=4.905*d2*(d1+d2)
            err,_=trees[i+g].query(guess,k=1)
            q=np.maximum(0,1-err/(.18+1.6*max(d1,d2)))
            best=np.zeros(len(C));np.maximum.at(best,ci,q);support+=best
        for j,c in enumerate(p[i]):
            c['wideSupport']=float(support[j]/3)
            c['finalscore']=float(.62*c['prescore']+.38*c['wideSupport'])
            c['score']=float(.50+.49*c['finalscore']);c['smooth']=2
    return p

def evaluate(inpA,inpB,out):
    A,B=load(inpA),load(inpB);cal=[{k:np.asarray(v) for k,v in x.items()} for x in load(ROOT/'calibration.json')]
    refined=load(ROOT/'real15/refined.json');result=[]
    for s in A['segments']:
        rid,folder=s['id'],s['split'];a=s['frames'];b=next(q['frames'] for q in B['segments'] if q['id']==rid)
        off=load(ROOT/f'real13/stereo-{rid}.json')['offset'] if folder=='real13' else refined[str(rid)]['offset'] if folder=='real15' else 0
        raw,t=pools(a,b,cal,off);wide=temporal(raw,t)
        # 48 original raw candidates per camera vs full 96 in diversity mode.
        variants={'old8':rank(raw,t,A['fps'],cap=8),'diverse8':[diverse(r,8,'finalscore') for r in wide],'diverse24':[diverse(r,24,'finalscore') for r in wide]}
        for name,cs in variants.items():
            fs=[dict(t=q['t'],frame=q['frame'],candidates=c) for q,c in zip(a,cs)]
            tr=solve(fs,tol=.30,min_support=6,candidate_cap=24 if name=='diverse24' else 8)
            result.append(dict(id=rid,split=folder,variant=name,offset=off,frames=fs,tracks=tr['tracklets'],contacts=surface_contacts(tr['tracklets']),suppressedAmbiguous=tr['suppressedAmbiguous']))
        print('DIVERSITY_WINDOW '+json.dumps({'id':rid,'pairs':sum(map(len,raw)),'wide':sum(map(len,wide))}),flush=True)
    dump(out,result)
    refs={k:load(ROOT/f'{k}/anchors.json') for k in ('real13','real15')};totals={};rows=[]
    for s in result:
        ref=refs.get(s['split'],{}).get(str(s['id']));obs=[o for tr in s['tracks'] for o in tr['observations']]
        row={k:v for k,v in s.items() if k not in ('frames','tracks')}
        row.update(published=len(obs),tracks=len(s['tracks']),longest=max((len(t['observations']) for t in s['tracks']),default=0))
        if ref:
            idxs=[]
            for cs in ([p for f in s['frames'] for p in f['candidates']],[o['source'] for o in obs]):
                idx={1:defaultdict(list),2:defaultdict(list)}
                for c in cs:
                    idx[1][c['frame']].append(c['a']);idx[2][c['gopro_frame']].append(c['b'])
                idxs.append(idx)
            row.update(marks=0,oracle=0,correct=0,wrong=0,missing=0)
            for cam,ms in ref.items():
                for fr,x,y in ms:
                    row['marks']+=1
                    if any(math.dist((x,y),p)<=15 for p in idxs[0][int(cam)][fr]):row['oracle']+=1
                    qs=idxs[1][int(cam)][fr]
                    if any(math.dist((x,y),p)<=15 for p in qs):row['correct']+=1
                    elif qs:row['wrong']+=1
                    else:row['missing']+=1
            q=totals.setdefault(s['variant'],dict(marks=0,oracle=0,correct=0,wrong=0,missing=0,published=0,tracks=0))
            for k in q:q[k]+=row[k]
        else:
            row['nearNetControl']=[dict(t=o['t'],xyz=o['source']['xyz'],trackId=o['trackId']) for o in obs if abs(o['t']-36.9)<=.5 and abs(o['source']['xyz'][1]-10)<1]
        rows.append(row)
    report=dict(total=totals,rows=rows,limitations=['Actual original pixels, historical per-window offsets; no independent synchronization.','All methods use full 96 raw candidates for this comparison.','Diverse 24 is offline; not the production 8-candidate engine.','Contacts are geometrically supported hypotheses only, no verified awards.'])
    dump(str(out)+'.audit.json',report);print('DIVERSITY_AB '+json.dumps(report),flush=True)
if __name__=='__main__':evaluate(*sys.argv[1:4])
