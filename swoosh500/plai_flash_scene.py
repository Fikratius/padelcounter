"""Offline monocular PLAI 219 scenes for the synthetic 2+2 renderer only.

Accept measured masked source centres and optional 2D contact hypotheses, not
point outcomes. Gravity constrains scale on well-conditioned free arcs. At
candidate bounces jointly solve the flights entering and leaving a common
floor contact. Keep observed timestamps and rays only. The camera pose and
depth estimates remain uncertified and cannot be passed to the live judge.
"""
import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from benchmark.source_vision.plai_ballistic import Camera, compatible, fit, physical

# Approximate manual landmarks in a masked 960x540 frame. Before Camera's
# scene conversion X grows to the viewer's right. Y grows towards far glass.
# The search polygon in plai_geometry_experimental is not a metric pose.
LANDMARKS = [
 (0,20,0,377,77), (10,20,0,572,77),
 (0,16.95,0,363,92.5), (5,16.95,0,475.5,92.5), (10,16.95,0,589,93),
 (5,10,0,476,154), (10,10,0,649,154),
 (0,3.05,0,121,356), (5,3.05,0,480,354), (10,3.05,0,821,346),
 (5,10,.88,476,126), (10,10,.92,655,125),
 (0,20,3,361,8),(10,20,3,581,8)
]

# Fitted once by robust least squares, principal point fixed at image centre.
# f and c are in the 1920x1080 input basis. The pose is specific to this video.
POSE = {'C': [4.947963750501742, -0.03266473528548993, 4.109952424630725],
 'R': [[0.9998510552643051, -0.016729307619048013, 0.004242352347811639],
       [-0.007524683817324059, -0.6437654945559474, -0.7651858383115736],
       [0.015532109332122991, 0.7650399455490697, -0.6437954918248272]],
 'f': 729.4277604192251,
 'c': [960, 540],
 'k1': -0.1015253228469502,
 'k2': 0.06075280306871927,
 'calibration_certified': False}


def project(camera, xyz):
    q = (xyz-camera.center)@camera.rotation.T
    if np.any(q[:,2]<=0):
        raise ValueError("Behind camera")
    uv = q[:,:2]/q[:,2:]
    rr = np.sum(uv**2,axis=1,keepdims=True)
    return camera.c + camera.f*uv*(1+camera.k1*rr+camera.k2*rr**2)


def landmark_rms(camera):
    points = np.array(LANDMARKS)
    xyz = points[:,:3].copy()
    xyz[:,0] = 10-xyz[:,0]
    return float(np.sqrt(np.mean(np.sum((project(camera,xyz)-points[:,3:])**2,axis=1))))


def blocks(frames,xy, *, jitter=2.4):
    """Split at gaps and changes in screen velocity before applying gravity."""
    dt = np.diff(frames)
    velocity = np.diff(xy,axis=0)/dt[:,None]
    speed = np.linalg.norm(velocity,axis=1)
    changes = np.linalg.norm(np.diff(velocity,axis=0),axis=1)
    large = changes > (jitter + .21 * np.maximum(speed[:-1],speed[1:]) + .5*(dt[:-1]+dt[1:]-2))
    cut = ((dt>2) | (speed>60))
    cut[1:] |= large
    yield from np.split(np.arange(len(frames)),1+np.flatnonzero(cut))


def gravity(camera,frames,ts,xy,uv):
    for ids in blocks(frames,xy):
        if len(ids)<10:
            continue
        for i in range(0,len(ids)-9,2):
            for n in sorted({min(len(ids)-i,k) for k in (26,22,18,15,12,10)},reverse=True):
                indices=ids[i:i+n]
                if math.dist(xy[indices[-1]],xy[indices[0]])<70:
                    continue
                arc=fit(camera,ts[indices],uv[indices])
                if arc is not None:
                    xyz,rms,sigma=arc
                    yield indices,xyz,rms,sigma
                    break


def search_short_arcs(camera, frames, ts, xy, uv):
    """Rescue undersampled far-court flights on a jittery source.

    Widen proposal generation only. A distant ball can travel much less
    than 70 pixels in 1/3 second. Inspect every possible window up to the
    ballistic solver's time limit. A frame gap or an impossible pixel
    speed still splits the search. Only emit original ray indices.
    """
    for segment in blocks(frames, xy, jitter=6.0):
        for i in range(len(segment) - 9):
            for length in range(min(26, len(segment) - i), 9, -1):
                ix = segment[i : i + length]
                if ts[ix[-1]] - ts[ix[0]] > 0.86:
                    continue
                if math.dist(xy[ix[-1]], xy[ix[0]]) < 20:
                    continue
                arc = fit(camera, ts[ix], uv[ix])
                if arc is not None:
                    yield ix, *arc
                    break


def contact(camera,t,uv):
    """Estimate one bounce from both image arcs, assuming a common floor hit."""
    if len(t)<8 or min(np.sum(t<-.004),np.sum(t>.004))<3 or min(-t[0],t[-1])<.117:
        return
    # q=(P0 - C) + min(0,t)*V0 + max(0,t)*V1 - 4.905 t² ez
    # P0 sits at ball radius. Use a linear perspective solve, then reweight by depth.
    r=camera.rotation
    project=r[None,:2,:]-uv[:,:,None]*r[None,2:,:]
    offset=np.zeros((len(t),3))
    offset[:,2]=.035-4.905*t*t
    b=-np.einsum('ijk,ik->ij',project,offset-camera.center)
    design=np.concatenate((project[:,:,:2],project*np.minimum(t,0.)[:,None,None],
                           project*np.maximum(t,0.)[:,None,None]),axis=2)
    depth=np.ones(len(t))
    for _ in range(2):
        mat=(design/depth[:,None,None]).reshape(-1,8)
        params,_,rank,_=np.linalg.lstsq(mat,(b/depth[:,None]).ravel(),rcond=None)
        if rank<8:
            return
        impact=np.r_[params[:2],.035]
        v0,v1=params[2:5],params[5:]
        world=impact+np.minimum(t,0.)[:,None]*v0+np.maximum(t,0.)[:,None]*v1
        world[:,2]-=4.905*t*t
        q=(world-camera.center)@r.T
        depth=q[:,2]
        if depth.min()<1 or depth.max()>24:
            return
    if not(-17<v0[2]<-.5 and .3<-v1[2]/v0[2]<.99):
        return
    # A legal floor rebound must roughly preserve horizontal direction.
    speed=np.linalg.norm(v0[:2])
    if (max(np.linalg.norm(v0),np.linalg.norm(v1))>38 or
        np.linalg.norm(v1[:2]-.83*v0[:2])>1.2+.19*speed):
        return
    errors=camera.f*np.linalg.norm(q[:,:2]/depth[:,None]-uv,axis=1)
    rms=float(np.sqrt(np.mean(errors**2)))
    if rms>1.2 or errors.max()>3:
        return
    # Preserve the measured bearing. No contact position is published unless
    # the source camera actually saw a dot at that time.
    xyz=camera.center+(np.c_[uv,np.ones(len(t))]*depth[:,None])@r
    if (not physical(xyz) or not physical(np.insert(world,np.searchsorted(t,0),impact,axis=0))):
        return
    # Test depth conditioning under an assumed half-pixel centre error.
    inv=np.linalg.pinv(mat)
    dz=r[2,:2]@inv[:2]+np.minimum(t,0.)[:,None]*(r[2]@inv[2:5])+np.maximum(t,0.)[:,None]*(r[2]@inv[5:])
    sigma=max(.55,rms)/camera.f*np.linalg.norm(dz,axis=1)
    if sigma.max()>1.15 or (sigma/depth).max()>.15:
        return
    return xyz,rms,float(sigma.max()),impact


def rebounds(camera,frames,ts,uv,events):
    m={frame:i for i,frame in enumerate(frames)}
    for event in events:
        support=event['supportFrames']
        if (event.get('scoreEligible') is not False or event.get('provenance')!='source_floor_candidate'
                or event['bounceSide'] not in ('near','far',None)
                or not abs(event['frame']-event['t']*30)<.51
                or support!=sorted(set(support)) or not support
                or any(i not in m or abs(i-event['frame'])>8 for i in support)):
            raise ValueError("Not a supported source impact")
        if event['bounceSide'] is None:
            continue
        obs=[m[i] for i in event['supportFrames']]
        tau=np.interp(event['t']*30,frames[obs],ts[obs])
        choices=[]
        for delta in [0.,-.011,.011,-.022,.022]:
            r=contact(camera,ts[obs]-tau-delta,uv[obs])
            if r is not None:
                xyz,rms,sigma,impact=r
                if (impact[1]<10)==(event['bounceSide']=='near'):
                    choices.append((rms+.1*abs(delta),xyz,rms,sigma))
        if choices:
            _,xyz,rms,sigma=min(choices,key=lambda p:p[0])
            yield obs,xyz,rms,sigma


def merge(ts,arcs):
    """Require agreement of similarly supported fits, and viable joins."""
    candidates={}
    for indices,path,rms,sigma in arcs:
        for i,point in zip(indices,path):
            candidates.setdefault(i,[]).append((len(indices),rms+sigma,point))
    proposed={}
    for i,options in candidates.items():
        n,_,p=min(options,key=lambda row:(-row[0],row[1]))
        if all(math.dist(other,p) <= .8 for m,_,other in options if m>=.75*n):
            proposed[i]=p
    times=sorted(proposed)
    valid={}
    for j,i in enumerate(times):
        if all(compatible(proposed[i],proposed[h],abs(ts[h]-ts[i]))
               for h in times[max(0,j-4):j+5] if h!=i and abs(ts[h]-ts[i])<.15):
            valid[i]=proposed[i]
    # Drop abrupt unsupported turns at joins between disjoint solutions.
    times=list(valid)
    rejected=set()
    for a,b,c in zip(times,times[1:],times[2:]):
        if max(ts[b]-ts[a],ts[c]-ts[b])>.071:
            continue
        v=(valid[b]-valid[a])/(ts[b]-ts[a])
        w=(valid[c]-valid[b])/(ts[c]-ts[b])
        near_floor=(valid[b][2]<.25 and v[2]<0<w[2] and
                    np.linalg.norm(w[:2]-v[:2])<4)
        if not near_floor and np.linalg.norm(v-w)>5:
            rejected.add(b)
    # Leave a gap instead of rendering a teleport where adjacent fits disagree.
    keep={}
    recent=[]
    for i in valid:
        if i in rejected:
            continue
        if recent and ts[i]-ts[recent[-1]]>.071:
            recent=[]
        recent.append(i)
        if len(recent)>=4:
            for h in recent[-4:]:
                keep[h]=valid[h].tolist()
    return keep


def reconstruct(pts, tracks, bounces):
    """Use presentation timestamps from video, never audio or label clocks."""
    t = np.asarray(pts,dtype=float)
    if (len(t)<2 or not np.isfinite(t).all() or t[0]<0 or
            not np.all((np.diff(t)>.015)&(np.diff(t)<.055))):
        raise ValueError("Invalid video presentation times")
    previous = -1
    for item in tracks:
        i,x,y=item['frame'],item['x'],item['y']
        if (type(i) is not int or not previous<i<len(t)
                or item.get('scoreEligible') is not False or item['provenance']!='source_candidate'
                or not 0<=x<960 or not 0<=y<540 or (x<337 and y<153) or (x>=623 and y<83)
                or not abs(item['t']-i/30)<1e-6):
            raise ValueError("Not an ordered masked source observation")
        previous=i
    camera=Camera(POSE)
    frames=np.array([p['frame'] for p in tracks],dtype=int)
    xy=np.array([[p['x'],p['y']] for p in tracks]).reshape(-1,2)
    ts=t[frames]
    uv=camera.rays(xy)
    free=list(gravity(camera,frames,ts,xy,uv))
    ground=list(rebounds(camera,frames,ts,uv,bounces))
    keep=merge(ts,free+ground)
    by_frame={frames[i]:p for i,p in keep.items()}
    indices=list(keep)
    if keep:
        error=np.linalg.norm(project(camera,np.array(list(keep.values())))-xy[indices],axis=1)
        if not error.max()<.1:
            raise ValueError("Unstable inverse distortion")
    coverage={'dots': len(tracks),'gravityWindows': len(free),
                  'acceptedContactFits': len(ground),'contactCandidates': len(bounces),
                  'sourcePositions': len(keep),'sourceFrames': len(t)}
    return {'source': 'PLAI','start': 0,'end': math.ceil((t[-1]+1/30)*50)/50,
                'physicalCapture': False,'synthetic': True,'offline': True,'scoreEligible': False,
                'calibrationCertified': False,'landmarkRmsPx': round(landmark_rms(camera),4),
                'coverage': coverage,'positions': [[s,by_frame.get(i)] for i,s in enumerate(t)]}


def timestamps(video):
    # Lock camera placement to the recording on which landmarks were obtained.
    with video.open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    if digest!='4c876f5263ac353c921136c7cb80b699bf52a72791cea74e8c4180b5bd041086':
        raise ValueError("Expected native PLAI 219")
    out=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
                                 '-show_entries','packet=pts_time','-of','json',str(video)])
    return sorted(float(p['pts_time']) for p in json.loads(out)['packets'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['video','track','bounces','output']:
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    scene=reconstruct(timestamps(args.video),
                      list(map(json.loads,args.track.read_text().splitlines())),
                      list(map(json.loads,args.bounces.read_text().splitlines())))
    with args.output.open('x') as f:
        json.dump(scene,f,allow_nan=False,separators=(',',':'))
    print(scene['coverage'])
