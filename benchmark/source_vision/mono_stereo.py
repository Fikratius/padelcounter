"""Fuse independent 2D track hypotheses, not isolated pixel candidates.
Asynchronous camera observations fit one gravitational flight in calibrated
world coordinates. No interpolation is reported as an observed ball.
"""
import bisect,math,json,sys
from collections import defaultdict
import numpy as np
import cv2 as cv
from scipy.optimize import least_squares
from mono_tracks import generate,predict,same_track
from stereo import ROOT,load,dump,rays,pair
from continuous_track import surface_contacts
from contact_bridge import bridges
from uncertainty import estimate
from async_rays import triangulate

G=np.array([0.,0.,-9.81])
def trajectory(coef,t,center):
    x=np.asarray(t)-center
    return coef[:3]+x[...,None]*coef[3:]+.5*x[...,None]**2*G
def projection(cal,xyz):
    return cv.projectPoints(np.asarray(xyz,float).reshape(-1,3),cal['r'],cal['t'],cal['K'],cal['D'])[0].reshape(-1,2)

def joint_fit(a,b,cal,offset,*,threshold=5.0):
    lo=max(a['start'],b['start']-offset);hi=min(a['end'],b['end']-offset)
    if hi-lo<.085:return None
    aa=[q for q in a['observations'] if lo-.025<=q['t']<=hi+.025]
    bb=[q for q in b['observations'] if lo-.025<=q['t']-offset<=hi+.025]
    if min(len(aa),len(bb))<5:return None
    center=(lo+hi)/2
    # Coarse epipolar gate with three time-aligned *predictions*. They are
    # only a proposal filter and are not published as measurements.
    tt=np.linspace(lo,hi,3)
    ua=predict(np.asarray(a['coef']),tt,a['center'])
    ub=predict(np.asarray(b['coef']),tt+offset,b['center'])
    ra,rb=rays(cal[0],ua),rays(cal[1],ub)
    n=np.cross(ra,rb);den=np.linalg.norm(n,axis=1)
    if np.min(den)<.012:return None
    sep=np.abs(n@(cal[0]['C']-cal[1]['C']))/den
    if np.median(sep)>.22 or np.max(sep)>.45:return None
    # Solve ray constraints for 6 flight parameters using original capture
    # timestamps in each camera. Use orthogonal ray residual for initialization.
    times=[np.array([q['t'] for q in aa]),np.array([q['t']-offset for q in bb])]
    uv=[np.array([q['uv'] for q in aa]),np.array([q['uv'] for q in bb])]
    mats=[];rhs=[]
    for c,t,p in zip(cal,times,uv):
        u=rays(c,p);z=t-center
        M=np.eye(3)[None,:,:]-u[:,:,None]*u[:,None,:]
        mats.append(np.concatenate([M,z[:,None,None]*M],axis=2).reshape(-1,6))
        R=c['C']-.5*z[:,None]**2*G
        rhs.append(np.einsum('nij,nj->ni',M,R).reshape(-1))
    X=np.concatenate(mats);Y=np.concatenate(rhs)
    coef,_,rank,_=np.linalg.lstsq(X,Y,rcond=None)
    if rank<6 or not np.isfinite(coef).all():return None
    def physical(q):
        xyz=trajectory(q,np.array([lo,center,hi]),center)
        speed=np.linalg.norm(q[3:])
        return 1.2<=speed<=42 and np.all(xyz>=np.array([-.25,-.25,-.15])) and np.all(xyz<=np.array([10.25,20.25,7.]))
    if not physical(coef):return None
    def residual(q):
        return np.concatenate([(projection(c,trajectory(q,t,center))-p).ravel() for c,t,p in zip(cal,times,uv)])
    e=np.abs(residual(coef))
    if np.median(e)>threshold*2:return None
    sol=least_squares(residual,coef,loss='soft_l1',f_scale=2.5,max_nfev=15)
    coef=sol.x
    if not physical(coef):return None
    errors=[np.linalg.norm(projection(c,trajectory(coef,t,center))-p,axis=1) for c,t,p in zip(cal,times,uv)]
    if any(np.median(e)>threshold or np.quantile(e,.9)>threshold*2 for e in errors):return None
    goodA=[q for q,e in zip(aa,errors[0]) if e<=threshold*1.5]
    goodB=[q for q,e in zip(bb,errors[1]) if e<=threshold*1.5]
    if min(len(goodA),len(goodB))<5:return None
    # Publish only pairs of actual measured rays close in source time.
    # Joint model provides association evidence, not fabricated 3D samples.
    bt=[q['t'] for q in goodB];obs=[]
    for p in goodA:
        target=p['t']+offset;j=bisect.bisect_left(bt,target)
        ns=[k for k in (j-1,j) if 0<=k<len(bt)]
        if not ns:continue
        k=min(ns,key=lambda k:abs(bt[k]-target));q=goodB[k];dt=q['t']-target
        if abs(dt)>.010:continue
        cs=pair([p['uv']],[q['uv']],cal,p['frame'],q['frame'],dt)
        if not cs:continue
        c=cs[0]
        if np.linalg.norm(np.asarray(c['xyz'])-trajectory(coef,p['t'],center))>.38:continue
        c.update(monoA=a['id'],monoB=b['id'],monoIndexA=p['index'],monoIndexB=q['index'],flightCoef=coef.tolist(),flightCenter=center)
        obs.append(dict(frame=p['frame'],t=p['t'],source=c,confirmed=False))
    if len(obs)<5 or obs[-1]['t']-obs[0]['t']<.075:return None
    err=float(np.mean([np.mean(e) for e in errors]))
    score=len(obs)*(.85-.035*err)+.25*(a['score']+b['score'])
    return dict(observations=obs,score=float(score),start=obs[0]['t'],end=obs[-1]['t'],center=center,coef=coef.tolist(),reprojectionMean=err,monoA=a['id'],monoB=b['id'],identityCertified=False)

def stereo_hypotheses(A,B,cal,offset,threshold):
    out=[]
    by_window=defaultdict(list)
    for b in B:by_window[round(b['windowStart']/.10)].append(b)
    for a in A:
        k=round((a['windowStart']+offset)/.10)
        for j in range(k-3,k+4):
            for b in by_window.get(j,[]):
                if min(a['end'],b['end']-offset)-max(a['start'],b['start']-offset)<.085:continue
                s=joint_fit(a,b,cal,offset,threshold=threshold)
                if s:out.append(s)
    return out

def key(o):return (o['source']['monoIndexA'],o['source']['gopro_frame'],o['source']['monoIndexB'])
def relation(a,b):
    A={q['frame']:q for q in a['observations']};B={q['frame']:q for q in b['observations']}
    common=A.keys()&B.keys()
    if len(common)<3:return False
    same=sum(key(A[k])==key(B[k]) for k in common)
    if same<max(3,.8*len(common)):return False
    # Do not stitch different hypotheses just because of one common pixel.
    t=np.mean([A[k]['t'] for k in common])
    ca,cb=np.asarray(a['coef']),np.asarray(b['coef'])
    va=ca[3:]+G*(t-a['center']);vb=cb[3:]+G*(t-b['center'])
    return np.linalg.norm(va-vb)<6 and np.linalg.norm(trajectory(ca,t,a['center'])-trajectory(cb,t,b['center']))<.18

def assemble(hypotheses,require_chain=False,cal=None):
    # Link only with several shared measured pairs and consistent velocities.
    # No union through a transitive conflicting measurement.
    hs=sorted(hypotheses,key=lambda q:(-q['score'],q['start']))
    groups=[]
    for h in hs:
        obs={o['frame']:o for o in h['observations']}
        matches=[]
        for i,g in enumerate(groups):
            if require_chain and (h.get('chainPair') is None or h['chainPair']!=g.get('chainPair')):continue
            if h['start']>g['end'] or h['end']<g['start']:continue
            if any(key(obs[k])!=key(g['map'][k]) for k in obs.keys()&g['map'].keys()):continue
            if any(relation(h,q) for q in g['members']):matches.append(i)
        if len(matches)==1:
            g=groups[matches[0]];g['map'].update(obs);g['members'].append(h);g['start']=min(g['start'],h['start']);g['end']=max(g['end'],h['end'])
        else:
            groups.append(dict(map=obs,members=[h],start=h['start'],end=h['end'],chainPair=h.get('chainPair')))
    for g in groups:
        g['score']=len(g['map'])*(.85-.035*min(q['reprojectionMean'] for q in g['members']))
    # Non-overlapping choices; abstain where comparably strong paths conflict.
    groups.sort(key=lambda q:q['end'])
    ends=[g['end'] for g in groups];dp=[0.];parent=[]
    for i,g in enumerate(groups):
        k=bisect.bisect_left(ends,g['start']-1e-8,0,i)
        val=g['score']+dp[k]
        if val>dp[-1]:dp.append(val);parent.append((True,k))
        else:dp.append(dp[-1]);parent.append((False,i))
    picked=[];i=len(groups)
    while i:
        yes,k=parent[i-1]
        if yes:picked.append(groups[i-1])
        i=k
    picked.reverse();result=[];ambiguous=0
    for g in picked:
        conflict=False
        for other in groups:
            if other is g or other['score']<g['score']*.80:continue
            common=g['map'].keys()&other['map'].keys()
            if len(common)<max(4,.6*len(g['map'])):continue
            different=sum(np.linalg.norm(np.asarray(g['map'][k]['source']['xyz'])-np.asarray(other['map'][k]['source']['xyz']))>.25 for k in common)
            if different>=.5*len(common):conflict=True;break
        if conflict:ambiguous+=1;continue
        tid=f'mono-stereo-{len(result)+1}'
        rows=[{**o,'trackId':tid,'identityCertified':False} for _,o in sorted(g['map'].items())]
        if cal is not None:
            # Apply optics diagnostics only to selected tracks, not thousands of
            # proposals. Preserve raw stereo measurements; compensated positions
            # remain advisory, with explicitly assumed uncertainty.
            for o in rows:
                c={**o['source']};o['source']=c
                ta=o['t'];tb=ta+c['clockResidual'];coef=c.get('flightCoef');center=c.get('flightCenter')
                c['uncertainty']=estimate(c['a'],c['b'],cal,ta,tb,coef=coef,center=center)
                c['modelAssistedEstimate']=triangulate(c['a'],c['b'],cal,ta,tb,coef,center) if coef is not None else None
        result.append(dict(id=tid,observations=rows,start=g['start'],end=g['end'],score=float(g['score']),chainPair=g['chainPair'],identityCertified=False))
    return result,ambiguous

def main(ap,bp,out):
    A,B=load(ap),load(bp);cal=[{k:np.asarray(v) for k,v in x.items()} for x in load(ROOT/'calibration.json')]
    refined=load(ROOT/'real15/refined.json');result=[]
    for s in A['segments']:
        rid,folder=s['id'],s['split'];a=s['frames'];b=next(q['frames'] for q in B['segments'] if q['id']==rid)
        off=load(ROOT/f'real13/stereo-{rid}.json')['offset'] if folder=='real13' else refined[str(rid)]['offset'] if folder=='real15' else 0
        # Independent stage has no access to the opposite camera/calibration.
        ma,mb=generate(a),generate(b)
        for name,threshold in [('strict',3.5),('moderate',5.)]:
            hs=stereo_hypotheses(ma,mb,cal,off,threshold)
            tracks,amb=assemble(hs,cal=cal)
            result.append(dict(id=rid,split=folder,variant=name,offset=off,monoA=ma,monoB=mb,hypotheses=hs,tracks=tracks,suppressedAmbiguous=amb,contacts=surface_contacts(tracks),bridges=bridges(tracks)))
        print('MONO_WINDOW '+json.dumps({'id':rid,'monoA':len(ma),'monoB':len(mb),'stereo':[len(q['hypotheses']) for q in result[-2:]],'tracks':[len(q['tracks']) for q in result[-2:]]}),flush=True)
    dump(out,result)
    refs={k:load(ROOT/f'{k}/anchors.json') for k in ('real13','real15')};totals={};rows=[]
    for s in result:
        ref=refs.get(s['split'],{}).get(str(s['id']));obs=[o for tr in s['tracks'] for o in tr['observations']]
        row={k:v for k,v in s.items() if k not in ('monoA','monoB','hypotheses','tracks')}
        row.update(monoTracksA=len(s['monoA']),monoTracksB=len(s['monoB']),hypotheses=len(s['hypotheses']),published=len(obs),tracks=len(s['tracks']),longest=max((len(t['observations']) for t in s['tracks']),default=0),longestSeconds=max((t['end']-t['start'] for t in s['tracks']),default=0))
        sigmas=[o['source']['uncertainty']['maxSigma'] for o in obs if o['source'].get('uncertainty')]
        row['opticsDiagnostics']={'observations':len(sigmas),'medianMaxSigma':float(np.median(sigmas)) if sigmas else None,'assumedPixelSigma':.5,'assumedClockSigmaSeconds':.002,'certified':False}
        if ref:
            indexes=[]
            mono={1:defaultdict(list),2:defaultdict(list)}
            for cam,trs in [(1,s['monoA']),(2,s['monoB'])]:
                for tr in trs:
                    for p in tr['observations']:mono[cam][p['frame']].append(p['uv'])
            for cs in ([o['source'] for h in s['hypotheses'] for o in h['observations']],[o['source'] for o in obs]):
                idx={1:defaultdict(list),2:defaultdict(list)}
                for c in cs:idx[1][c['frame']].append(c['a']);idx[2][c['gopro_frame']].append(c['b'])
                indexes.append(idx)
            row.update(marks=0,monoOracle=0,stereoOracle=0,correct=0,wrong=0,missing=0)
            for cam,marks in ref.items():
                for fr,x,y in marks:
                    c=int(cam);row['marks']+=1
                    if any(math.dist((x,y),p)<=15 for p in mono[c][fr]):row['monoOracle']+=1
                    if any(math.dist((x,y),p)<=15 for p in indexes[0][c][fr]):row['stereoOracle']+=1
                    ps=indexes[1][c][fr]
                    if any(math.dist((x,y),p)<=15 for p in ps):row['correct']+=1
                    elif ps:row['wrong']+=1
                    else:row['missing']+=1
            q=totals.setdefault(s['variant'],dict(marks=0,monoOracle=0,stereoOracle=0,correct=0,wrong=0,missing=0,published=0,tracks=0))
            for k in q:q[k]+=row[k]
        else:
            row['nearNetControl']=[dict(t=o['t'],xyz=o['source']['xyz'],trackId=o['trackId']) for o in obs if abs(o['t']-36.9)<=.5 and abs(o['source']['xyz'][1]-10)<1]
        rows.append(row)
    report=dict(total=totals,rows=rows,limitations=['Independent 2D hypotheses before stereo; real raw pixels from eight original windows.','Historical clock offsets not independently certified.','No invented observations during occlusion; 3D model used for association only.','Per-view anchors do not prove complete ball identity; no FIP points.'])
    dump(str(out)+'.audit.json',report);print('MONO_STEREO_AB '+json.dumps(report),flush=True)
if __name__=='__main__':main(*sys.argv[1:4])
