"""Offline 8 Hz reconstruction for the masked PLAI 079 montage.

Pixels and original presentation times supply all observations. A range prior
trained on projected, unlabelled 3D tracks from another recording helps bridge
short arcs that do not contain five clean consecutive exposures. All proposed
depths and interpolations are for simulation only.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import plai_sparse_scene as sparse
from .plai_flash_scene import physical, project


def patches(frame, prior, following, bg, candidates):
    """Local luminance/chroma and motion shape, independent of rally times."""
    import cv2
    result = []
    for score,x,y in candidates:
        crops = [cv2.getRectSubPix(f, (23,23), (x-.5,y-.5)).astype(float)
                 for f in (frame,prior,following,bg)]
        (b,g,r) = crops[0].transpose(2,0,1)
        past, future, base = [f[:,:,1] for f in crops[1:]]
        motion = g-np.maximum(past,future)
        bright = np.minimum(motion,g-base)
        features = [score]
        for field in (g,r,b,g-b,g-r,bright,g-base,abs(g-base),abs(past-future)):
            for win in (field[10:13,10:13],field[8:15,8:15],field):
                features.extend([win.max(),win.mean(),win.std()])
        for channel in (g, bright, g-b):
            features.extend(cv2.resize(channel[5:18,5:18],(5,5),interpolation=cv2.INTER_AREA).ravel())
        result.append(np.array(features, np.float32))
    return result


def observe(video):
    import cv2
    cv2.setNumThreads(1)
    cam, rms = sparse.geometry()
    sample = [f for i,f in enumerate(sparse._decode(video)) if i%20==0]
    for i,following in enumerate(sparse._decode(video)):
        if i%480==0:
            k=i//20
            bg=np.median(np.stack(sample[k:k+24]),axis=0).astype('uint8')
            dots, features, people=[[]],[[]],[sparse._people(cam,following,bg)]
            prior,current=None,following
            continue
        if prior is not None:
            row=sparse._dots(prior,current,following,bg)
            dots.append(row)
            features.append(patches(current,prior,following,bg,row))
        people.append(sparse._people(cam,following,bg))
        prior,current=current,following
        if i%480==479:
            yield cam,rms,dots+[[]],features+[[]],people


def learn_appearance(clips):
    """The existing conservative gravity fits provide appearance supervision."""
    from sklearn.ensemble import ExtraTreesClassifier
    x, y = [], []
    for cam, dots, patches_, anchors in clips:
        if not anchors:
            continue
        centres = project(cam,np.asarray(list(anchors.values())))
        for k,px in zip(anchors,centres):
            for feature,(_,u,v) in zip(patches_[k],dots[k]):
                gap=math.dist(px,(u,v))
                if gap<.2 or gap>8:
                    x.append(feature)
                    y.append(gap<.2)
    if min(sum(y),len(y)-sum(y))<10:
        raise ValueError('Insufficient dynamic anchors')
    return ExtraTreesClassifier(n_estimators=96,random_state=197,
                                min_samples_leaf=2,n_jobs=1,class_weight='balanced').fit(x,y)


def trajectories(ts, dots, features, classifier):
    """Choose one observation per frame supported by a coherent triplet."""
    flat = [x for row in features for x in row]
    if not flat:
        return {}
    probs = iter(classifier.predict_proba(flat)[:,1])
    rows = [[(u,v,float(next(probs))) for _,u,v in row] for row in dots]
    choices = {}
    for i, row in enumerate(rows):
        for j in range(i+1,min(i+3,len(ts))):
            for k in range(j+1,min(i+4,len(ts))):
                a,b=ts[j]-ts[i],ts[k]-ts[j]
                for p in row:
                    for q in rows[j]:
                        dx,dy=(q[0]-p[0])/a,(q[1]-p[1])/a
                        v0=math.hypot(dx,dy)
                        if v0<25+.10*q[1] or v0>1700:
                            continue
                        for r in rows[k]:
                            ux,uy=(r[0]-q[0])/b,(r[1]-q[1])/b
                            v1=math.hypot(ux,uy)
                            if v1<22+.09*q[1] or v1>1700:
                                continue
                            speed=max(v0,v1)
                            if speed<47+.18*q[1]:
                                continue
                            fall=(.12*max(0,q[1])+14)*9.81*(a+b)/2
                            err=math.hypot(dx-ux,dy-uy+fall)/(50+.62*speed)
                            if err>1.1:
                                continue
                            quality=(p[2]+q[2]+r[2])/3
                            score=quality-.19*err-.07*(k-i-2)
                            if score<.30:
                                continue
                            for f, candidate in zip((i,j,k),(p,q,r)):
                                if score>choices.get(f,(-1,))[0]:
                                    choices[f]=(score,candidate[:2])
    return {f:choices[f][1] for f in sorted(choices)}


def features_at(camera, times, pixels, centre, left, right):
    """Metric priors use only local bearings and changes over physical time."""
    rays=camera.rays(pixels)
    u,v=rays[centre].T
    result=[abs(u),v]
    for j in (left,right):
        dt=times[j]-times[centre]
        du=(rays[j]-rays[centre])/np.where(dt==0,1,dt)[:,None]
        du[(abs(dt)>.28) | ~np.isfinite(du).all(1)]=0
        result.extend([np.sign(u)*du[:,0],du[:,1],np.linalg.norm(du,axis=1)])
    return np.column_stack(result)


def depth_model(camera, source):
    """Reproject archived unlabelled trajectories into this court pose."""
    from sklearn.ensemble import ExtraTreesRegressor
    if (source.get('source')!='PLAI' or source.get('offline') is not True or
            source.get('synthetic') is not True or source.get('scoreEligible') is not False
            or source.get('physicalCapture') is not False):
        raise ValueError('Expected offline source tracks')
    pts=np.asarray([t for t,_ in source['positions']])
    xyz=np.asarray([p if p is not None else [np.nan]*3 for _,p in source['positions']])
    if len(pts)<12 or not np.all(np.abs(np.diff(pts)-1/30)<.005):
        raise ValueError('Expected an independent 30 Hz training scene')
    ok=np.isfinite(xyz).all(1) & (((xyz-camera.center)@camera.rotation[2])>1)
    px=np.full((len(pts),2),np.nan)
    px[ok]=project(camera,xyz[ok])
    idx=np.flatnonzero(ok&(px[:,0]>0)&(px[:,0]<960)&(px[:,1]>0)&(px[:,1]<540))
    if len(idx)<500:
        raise ValueError('Insufficient range examples')
    step=np.random.default_rng(23).choice([3,4,4,4,7,8],(2,len(idx)))
    left=(idx-step[0]).clip(0)
    right=(idx+step[1]).clip(max=len(pts)-1)
    features=features_at(camera,pts,px,idx,left,right)
    return ExtraTreesRegressor(n_estimators=40,min_samples_leaf=5,n_jobs=1,
                               random_state=715).fit(features,np.linalg.norm(xyz[idx]-camera.center,axis=1))


def distances(cam, ts, pixels, anchors, model):
    """Bound depth on each observed ray, penalizing departures from gravity."""
    from scipy.optimize import lsq_linear
    keys=np.array(sorted(pixels),dtype=int)
    idx=np.arange(len(keys))
    xy=np.array([pixels[i] for i in keys])
    times=ts[keys]
    if not len(keys):
        return {}
    prior=model.predict(features_at(cam,times,xy,idx,(idx-1).clip(0),(idx+1).clip(max=len(keys)-1)))
    rays=np.c_[cam.rays(xy), np.ones(len(xy))]@cam.rotation
    rays/=np.linalg.norm(rays,axis=1)[:,None]
    fixed=np.isin(keys,list(anchors))
    for j in np.flatnonzero(fixed):
        prior[j]=math.dist(cam.center,anchors[keys[j]])
    # A finite viewing ray intersects an interval of the boxed court.
    with np.errstate(divide='ignore'):
        lo=([.034,.034,.034]-cam.center)/rays
        hi=([9.966,19.966,7.9]-cam.center)/rays
    lower=np.maximum(1.,np.minimum(lo,hi).max(1))
    upper=np.maximum(lo,hi).min(1)
    valid=upper>lower+.005
    keep={}
    index=np.flatnonzero(valid)
    for group in np.split(index,1+np.flatnonzero(np.diff(times[index])>.28)):
        if len(group)<3:
            continue
        t=times[group]
        dirs=rays[group]
        dt=np.diff(t)
        n=len(group)
        eye=np.eye(n)
        v=(eye[1:]-eye[:-1])/dt[:,None]
        acc=np.diff(v,axis=0)
        grav=-4.905*(dt[:-1]+dt[1:])
        weight=np.where(fixed[group],1/.05,1/1.55)
        mat1=np.diag(weight)
        mat2=np.vstack([v*w[None,:] for w in dirs.T])/17.
        mat3=np.vstack([acc*w[None,:] for w in dirs.T])
        change=np.r_[np.zeros(2*(n-2)),grav]
        strength=np.ones(n-2)
        for _ in range(4):
            reg=np.tile(strength,3)
            mat=np.vstack([mat1,mat2,mat3*reg[:,None]])
            rhs=np.r_[mat1@prior[group],np.zeros(len(mat2)),change*reg]
            distance=lsq_linear(mat,rhs,bounds=(lower[group],upper[group]),method='bvls').x
            residual=np.linalg.norm((mat3@distance-change).reshape(3,-1),axis=0)
            strength=np.minimum(1.,3/np.maximum(.001,residual))
        xyz=cam.center+distance[:,None]*dirs
        for index_,p in zip(group,xyz):
            k=keys[index_]
            # Do not manufacture a contact by clipping an invalid estimate.
            if k in anchors:
                keep[k]=anchors[k]
            elif min(min(p-[.033,.033,.033]),min([9.967,19.967,8]-p))>.002:
                keep[k]=p.tolist()
    return keep | anchors


def expand(ts, keep):
    """Gravity interpolation limited to one absent source exposure."""
    if np.shape(ts)!=(480,) or not np.isfinite(ts).all():
        raise ValueError('Invalid timestamps')
    ticks=np.rint(ts*30).astype(int)
    if (np.any(abs(ts*30-ticks)>.04) or ticks[0]!=0 or ticks[-1]>=1800
            or not np.all(np.isin(np.diff(ticks),[3,4]))):
        raise ValueError('Invalid original timestamp grid')
    provenance=[None]*1800
    out=[None]*1800
    keys=sorted(keep)
    for i in keys:
        out[ticks[i]]=keep[i]
        provenance[ticks[i]]='observed_ray'
    for a,b in zip(keys,keys[1:]):
        dt=ts[b]-ts[a]
        start,end=np.asarray(keep[a]),np.asarray(keep[b])
        if (b-a>2 or math.dist(start,end)>32*dt or
                b-a==2 and (a-1 not in keep or b+1 not in keep)):
            continue
        if b-a==2:
            speed=(end-start)/dt
            v0=(start-keep[a-1])/(ts[a]-ts[a-1])
            v1=(keep[b+1]-end)/(ts[b+1]-ts[b])
            if max(math.dist(speed,v0),math.dist(speed,v1))>6:
                continue
        u=np.linspace(0,1,ticks[b]-ticks[a]+1)[:,None]
        span=start+u*(end-start)
        span[:,2]+=4.905*dt**2*u[:,0]*(1-u[:,0])
        if not physical(span):
            continue
        for j,p in enumerate(span[1:-1],ticks[a]+1):
            out[j]=p.tolist()
            provenance[j]='between_adjacent_rays' if b-a==1 else 'one_missed_exposure'
    return [[i/30,p] for i,p in enumerate(out)],provenance


def stabilize(ts, people):
    """Suppress isolated silhouette jumps; interpolate small same-half gaps."""
    from benchmark.twin.pari import sample_people
    paths=np.asarray(sample_people([(t,[[x,20-y] for x,y in xy]) for t,xy in zip(ts,people)],ts))
    out=[[] for _ in ts]
    for lane in paths.transpose(1,0,2):
        ids=np.flatnonzero(lane[:,1]!=10.)
        for j,i in enumerate(ids):
            k=ids[max(j-2,0):j+3]
            k=k[np.abs(ts[k]-ts[i])<.28]
            if len(k)<2:
                continue
            centre=np.median(lane[k],axis=0)
            if math.dist(centre,lane[i])>1.5:
                continue
            out[i].append((.5*centre+.5*lane[i]).tolist())
    return out


def recover(data, clips, source, check=None):
    if len(data)!=3 or len(clips)!=3:
        raise ValueError('Expected three separate clips')
    times=[]
    anchors=[]
    for (camera,_,dots,patch,people),clip in zip(data,clips):
        stamps=np.asarray(clip['ptsMs'])
        if (stamps.shape!=(480,) or stamps.dtype.kind not in 'iu' or
                not np.all((np.diff(stamps)>=99)&(np.diff(stamps)<=135))
                or len(dots)!=480 or len(people)!=480 or len(patch)!=480):
            raise ValueError('Invalid sparse clip')
        times.append((stamps-stamps[0])/1000)
        anchors.append(sparse.recover(camera,times[-1],dots)[0])
    appearance=learn_appearance([(cam,dots,features,known)
                                for (cam,_,dots,features,_),known in zip(data,anchors)])
    depth=depth_model(data[0][0],source)
    for (cam,rms,dots,ft,people),ts,clip,known in zip(data,times,clips,anchors):
        xy=trajectories(ts,dots,ft,appearance)
        for k,p in known.items():
            xy[k]=project(cam,np.array([p]))[0]
        if check is not None:
            # Suppress all fitted ranges together. This checks agreement with
            # sparse inferred depths, not accuracy against surveyed ground truth.
            hidden=distances(cam,ts,xy,{},depth)
            check.extend((math.dist(hidden[k],p), (hidden[k][1]-10)*(p[1]-10)<0)
                         if k in hidden else (None,None) for k,p in known.items())
        positions=distances(cam,ts,xy,known,depth)
        grid,provenance=expand(ts,positions)
        people=stabilize(ts,people)
        for k in positions:
            provenance[round(ts[k]*30)]='gravity_anchor' if k in known else 'bearing_with_depth_prior'
        stats=dict(sourceFrames=len(ts),renderFrames=len(grid),sourcePositions=len(positions),
                   gravityAnchors=len(known),estimatedDepths=len(positions)-len(known),
                   modelledPositions=provenance.count('one_missed_exposure')+
                                      provenance.count('between_adjacent_rays'),
                   oneMissedExposure=provenance.count('one_missed_exposure'),
                   renderedPositions=sum(p is not None for _,p in grid),
                   peopleCounts=[sum(len(row)==n for row in people) for n in range(5)])
        yield dict(source='PLAI',montageSha256=sparse.MONTAGE,intakeSha256=sparse.INTAKE,
                   start=0,end=60,offset=clip['ptsMs'][0]/1000.,physicalCapture=False,
                   synthetic=True,offline=True,scoreEligible=False,audioUsed=False,
                   calibrationCertified=False,landmarkRmsPx=round(rms,4),
                   people=[[float(t),p] for t,p in zip(ts,people)],positions=grid,
                   provenance=provenance,coverage=stats)


def run(video, intake, prior, output, check=False):
    sparse._pin(video,sparse.MONTAGE)
    sparse._pin(intake,sparse.INTAKE)
    clips=json.loads(intake.read_bytes())['clips']
    hidden=[] if check else None
    scenes=list(recover(list(observe(video)),clips,json.loads(prior.read_bytes()),hidden))
    sparse._pin(video,sparse.MONTAGE)
    sparse._pin(intake,sparse.INTAKE)
    output.mkdir(parents=True,exist_ok=False)
    for i,scene in enumerate(scenes):
        with (output/f'079-{i}-30hz.json').open('x') as f:
            json.dump(scene,f,separators=(',',':'),allow_nan=False)
    if check:
        errors=[d for d,_ in hidden if d is not None]
        result=dict(anchors=len(hidden), recovered=len(errors), independentTruth=False,
                    medianM=float(np.median(errors)) if errors else None,
                    p90M=float(np.percentile(errors,90)) if errors else None,
                    oppositeHalf=sum(bool(value) for _,value in hidden))
        (output/'consistency.json').write_text(json.dumps(result,indent=2))
    return [scene['coverage'] for scene in scenes]


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('video','intake','prior','output'):
        cli.add_argument(name,type=Path)
    cli.add_argument('--check', action='store_true', help='Withhold inferred anchor depths for comparison')
    print(json.dumps(run(**vars(cli.parse_args()))))
