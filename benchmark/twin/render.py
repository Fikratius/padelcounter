"""Rasterise moving 3D scenes into four independent monochrome H.264 streams."""
import argparse
import json
import math
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import av
import cv2
import numpy as np
from .actors import Actors
from .court import background, shade_floor
from .optics import Rig
from .physics import KINDS, make_episode


def dump(path, value):
    path.write_text(json.dumps(value, separators=(',', ':'), allow_nan=False))


def frame_ball(img, depth, mask, cam, ball, velocity, tone, shake=(0.,0.)):
    """Integrate sphere coverage along the global exposure, with fractional occlusion."""
    if ball is None:
        return [None,None,0.,0.,'no_source']
    uv,d=cam.project(ball)
    x,y=uv
    sx,sy=shake
    if d<.05 or not (0<=x+sx<cam.w and 0<=y+sy<cam.h):
        return [None,None,0.,0.,'fov']
    # First-order image ellipse of a sphere, including radial lens distortion.
    q=(ball-cam.o)@cam.basis[:,:2]/d
    outer=np.outer(q,q)
    jac=np.diag([cam.fx,-cam.fy])@((1+cam.k1*(q@q))*np.eye(2)+2*cam.k1*outer)
    cov=(.0325/d)**2*jac@(np.eye(2)+outer)@jac.T
    a,b,c=cov[0,0],cov[0,1],cov[1,1]
    r=(a*c-b*b)**.25
    delta=cam.project(ball+velocity*cam.exposure)[0]-uv
    if not np.all(np.isfinite(delta)) or np.linalg.norm(delta)>cam.w:
        return [None,None,0.,0.,'smear']
    w=int(math.ceil(1+math.sqrt(max(a,c))+max(abs(delta))))
    i,j=int(x)-w,int(y)-w
    yy,xx=np.ogrid[j:j+2*w+1,i:i+2*w+1]
    alpha=0.
    steps=min(9,1+int(np.linalg.norm(delta)))
    for dt in (np.arange(steps)+.5)/steps-.5:
        dx,dy=xx-x-dt*delta[0],yy-y-dt*delta[1]
        dist=np.sqrt(c*dx*dx-2*b*dx*dy+a*dy*dy)/r
        alpha=alpha+np.clip(r+.5-dist,0.,1.)/steps
    area=max(.01,alpha.sum())
    roi=np.s_[max(0,-j):cam.h-j,max(0,-i):cam.w-i]
    alpha=alpha[roi]
    yy,xx=yy[roi[0]],xx[:,roi[1]]
    i,j=max(0,i),max(0,j)
    b,c=i+alpha.shape[1],j+alpha.shape[0]
    blocked=depth[j:c,i:b] < d-.015
    clear=alpha*~blocked
    opening=mask[j:c,i:b]/255.
    inside=(xx+sx>=0)&(xx+sx<cam.w)&(yy+sy>=0)&(yy+sy<cam.h)
    fraction=float((clear*opening*inside).sum()/area)
    region=img[j:c,i:b]
    colour=np.clip(tone+np.clip((y-yy)/r,-1,1)*18,0,255)
    region[:]=np.uint8(region*(1-clear)+colour*clear)
    why='visible'
    if fraction<.4:
        why='rim' if (alpha*inside).sum()/area<.5 else 'actor' if clear.sum()/area<.5 else 'mesh' if cam.mesh else 'rim'
    elif fraction<.85:
        why='partial'
    return [round(float(x+sx),3),round(float(y+sy),3),round(float(2*r),3),round(fraction,3),why]


def space_time(scene):
    pts=scene['xyz']
    xyz=np.array([p if p is not None else (np.nan,)*3 for p in pts])
    feet=np.array(scene['feet'],dtype=float)
    if len(pts)!=len(feet) or len(pts)<2 or feet.shape!=(len(pts),4,2):
        raise ValueError('invalid per-frame scene')
    vel=np.gradient(xyz,axis=0)*scene['fps']
    vel[~np.isfinite(vel)]=0
    speed=np.gradient(feet,axis=0)*scene['fps']
    speed[(feet[:,:,1]==10)|(np.linalg.norm(speed,axis=-1)>10)]=0
    return xyz,vel,feet,speed


def render_view(root, scene, cam, motion, stress=False):
    fps=scene['fps']
    seed=scene['seed']
    rnd=np.random.default_rng([seed,cam.i,901])
    common=np.random.default_rng([seed,901])
    actors=Actors(seed)
    xyz,vel,feet,speeds=motion
    tone=common.uniform(176,249)
    contacts=[q for q in scene['events'] if q.get('player') is not None and q['kind'] in ('hit','serve')]
    shocks=[q['t'] for q in scene['events'] if q['kind'] in ('net','tape')]
    bg,glass=background(cam,seed)
    xtras=common.integers(1,4)
    for _ in range(xtras):
        spare=np.array([common.uniform(.35,9.65),common.choice([.12,19.88,9.86,10.14]),.033])
        if (spare[1]-10)*cam.side>0:
            uv,d=cam.project(spare)
            if d>.45 and max(abs(uv))<cam.w*2:
                cv2.circle(bg,tuple(np.rint(uv).astype(int)),max(1,round(.0325*cam.fy/d)),int(tone),-1,cv2.LINE_AA)
    normal=cam.mask(with_tape=True)
    masks={0:normal}
    reflection=bg.copy()
    # Dust and flare are optical effects. They are never labelled as balls.
    attenuation=np.full_like(bg,255)
    for _ in range(int(rnd.integers(1,7))):
        centre=tuple(map(int,rnd.random(2)*[cam.w,cam.h]))
        cv2.circle(attenuation,centre,int(rnd.uniform(.003,.026)*cam.w),int(rnd.uniform(120,235)),-1)
    attenuation=cv2.GaussianBlur(attenuation,(15,15),3.)
    flare=np.zeros_like(bg)
    if rnd.random()<(.75 if stress else .35):
        p=tuple(map(int,rnd.uniform((0,0),(cam.w,cam.h*.6))))
        for r in range(10,0,-1):
            cv2.circle(flare,p,r*cam.w//37,int(88*(1-r/11)**2),-1,cv2.LINE_AA)
    static=cv2.add(flare,np.uint8(rnd.uniform(0,2.4,bg.shape)))
    depth=np.empty(bg.shape,np.float32)
    flicker=common.uniform(.005,.045)
    hz=common.uniform(47.,61.)
    crf=int(rnd.integers(19,30 if stress else 25))
    blackout=int(rnd.integers(8,len(feet)-6))
    outage=stress and cam.i==seed%4
    noise_level=rnd.uniform(.6,2.8)
    # Independent random tiles avoid expensive per-pixel Python loops.
    noise=rnd.normal(0,noise_level,(cam.h+96,cam.w+96)).astype(np.int16)
    blur=rnd.uniform(.25,.68) if not stress else rnd.uniform(.45,1.05)
    labels=[]
    clock=[]
    tmp=root/(cam.name+'.part.mp4')
    with av.open(str(tmp),'w') as container:
        stream=container.add_stream('libx264',rate=fps)
        codec=stream.codec_context
        codec.width,codec.height=cam.w,cam.h
        codec.pix_fmt='yuv420p'
        codec.thread_count=1
        codec.options={'preset':'ultrafast','crf':str(crf),'tune':'zerolatency','g':str(fps)}
        for i in range(len(xyz)):
            jitter=rnd.uniform(-.00018,.00018)
            skew=cam.clock_skew+jitter
            t=i/fps+skew
            vibration=sum(math.exp(-9*(t-a))*math.sin(87*(t-a)) for a in shocks if 0<t-a<.6)
            shift=round((.0055 if stress else .003)*vibration*1000)
            if cam.mesh and shift not in masks:
                masks[shift]=cam.mask(shift*.001,with_tape=True)
            mask,tape=masks[shift] if cam.mesh else normal
            v=vel[i]
            ball=xyz[i]+skew*v if np.isfinite(xyz[i]).all() else None
            body=feet[i]+speeds[i]*skew
            swing={q['player']:(q['t'],np.array(q['xyz'])) for q in contacts if abs(t-q['t'])<.45}
            # Back-glass virtual image, recomputed at 10 Hz. Only the glass
            # receives it and it can never generate a positive label.
            if i%max(1,fps//10)==0:
                mirrored=bg.copy()
                def reflected(arr):
                    a=arr.copy()
                    a[...,1]=20+20*cam.side-a[...,1]
                    return cam.project(a)
                actors.draw(mirrored,reflected,body,speeds[i],t,swing,cam.side,ball,None)
                blend=cv2.addWeighted(bg,.78,mirrored,.22,0)
                cv2.copyTo(blend,glass,reflection)
            img=reflection.copy()
            if ball is not None and cam.side*(ball[1]-10)>0:
                shade_floor(img,cam,ball,.04,47)
                pp,dd=reflected(ball)
                if dd>.5 and 0<=pp[0]<cam.w and 0<=pp[1]<cam.h and glass[int(pp[1]),int(pp[0])]:
                    cv2.circle(img,tuple(map(int,pp)),max(1,int(cam.fy*.0325/dd)),121,-1,cv2.LINE_AA)
            depth.fill(np.inf)
            actors.draw(img,cam.project,body,speeds[i],t,swing,cam.side,ball,depth)
            sx,sy=(cam.fx*.008*vibration,cam.fy*.012*vibration) if abs(vibration)>.06 else (0.,0.)
            label=frame_ball(img,depth,mask,cam,ball,v,tone,(sx,sy))
            cv2.multiply(img,mask,dst=img,scale=1/255.)
            if cam.mesh:
                cv2.add(img,tape,dst=img)
            cv2.multiply(img,attenuation,dst=img,scale=1/255.)
            cv2.add(img,static,dst=img)
            if blur>.42:
                cv2.GaussianBlur(img,(3,3),blur,dst=img)
            gain=cam.gain*(1+flicker*math.sin(2*math.pi*hz*t))
            y0,x0=rnd.integers(0,96,2)
            img=cv2.addWeighted(img,gain,noise[y0:y0+cam.h,x0:x0+cam.w],1.,0,dtype=cv2.CV_8U)
            if abs(vibration)>.06:
                img=cv2.warpAffine(img,np.float32([[1,0,sx],[0,1,sy]]),(cam.w,cam.h),borderMode=cv2.BORDER_REPLICATE)
            dropped=bool((outage and blackout<=i<blackout+int(.16*fps)) or rnd.random()<(.014 if stress else .001))
            delay=float(rnd.uniform(.015,.055)+(.31 if stress and i%79 in (0,1) else 0))
            if dropped:
                img.fill(0)
                label=[None,None,0.,0.,'lost']
            labels.append(label)
            clock.append([round(t,7),round(t+delay,7),not dropped])
            frame=av.VideoFrame.from_ndarray(img,format='gray')
            frame.pts=i
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    tmp.replace(root/(cam.name+'.mp4'))
    return labels,clock,{**cam.spec(),'crf':crf,'blur':blur,'noise':noise_level,'outage':outage}


def _render_channel(job):
    cv2.setNumThreads(1)
    return render_view(*job)


def render_episode(root,scene,mount=1,width=1280,stress=False,workers=1):
    root=Path(root)
    root.mkdir(exist_ok=False,parents=True)
    seed=int(scene['seed'])
    rnd=np.random.default_rng([seed,872])
    cfg=Rig(mount=mount,width=width,height=width*5//8,pitch=rnd.uniform(.045,.049),
            wire=rnd.uniform(.0028,.0038),phase_x=rnd.uniform(-.011,.011),
            phase_z=rnd.uniform(-.011,.011),pupil=rnd.uniform(.0011,.002))
    specs,channels,clocks=[],[],[]
    motion=space_time(scene)
    jobs=[(root,scene,cam,motion,stress) for cam in cfg.channels(seed,True)]
    if workers==1:
        views=map(_render_channel,jobs)
    else:
        with ProcessPoolExecutor(max_workers=min(4,workers)) as pool:
            views=list(pool.map(_render_channel,jobs))
    for labels,clock,spec in views:
        channels.append(labels)
        clocks.append(clock)
        specs.append(spec)
    dump(root/'truth.json',dict(scene=scene,channels=channels))
    dump(root/'clock.json',clocks)
    dump(root/'video.json',dict(fps=scene['fps'],count=len(scene['xyz']),mount=mount,cameras=specs,
                                width=width,height=cfg.height,synthetic=True,physicalCapture=False))
    return root


def worker(job):
    cv2.setNumThreads(1)
    folder,seed,kind,fps,mount,width,stress=job
    start=time.monotonic()
    clip=make_episode(seed,kind,fps)
    root=render_episode(folder,clip,mount,width,stress)
    return dict(id=root.name,seed=seed,kind=kind,fps=fps,mount=mount,stress=stress,
                winner=clip['winner'],count=len(clip['xyz']),seconds=round(time.monotonic()-start,2))


def jobs(out,count,width,seed):
    # Each complete scene belongs to a single split before any pixels are extracted.
    for i in range(count):
        seed_i=seed+i
        kind=KINDS[i%len(KINDS)]
        draw=np.random.default_rng([seed_i,441])
        fps=100 if draw.random()<.1 else 50
        yield (out/f'e{seed_i:06d}',seed_i,kind,fps,int(draw.choice([-1,1])),width,bool(draw.random()<.2))


def main():
    a=argparse.ArgumentParser()
    a.add_argument('out',type=Path)
    a.add_argument('--count',type=int,default=40)
    a.add_argument('--width',type=int,choices=(640,960,1280),default=1280)
    a.add_argument('--seed',type=int,default=8100)
    a.add_argument('--workers',type=int,default=2)
    args=a.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (args.out/'index.jsonl').open('x') as out:
        for i,rec in enumerate(pool.map(worker,jobs(args.out,args.count,args.width,args.seed))):
            rec['split']='test' if i>=args.count-args.count//5 else 'val' if i>=args.count-2*(args.count//5) else 'train'
            print(json.dumps(rec),file=out,flush=True)
            print(rec,flush=True)


if __name__=='__main__':
    main()
