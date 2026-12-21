"""Procedural indoor court. Analytic ray intersections for fixed geometry, in metres."""
import cv2
import numpy as np


def stripes(x, period, half):
    return np.abs(x-period*np.rint(x/period)) < half


def background(cam, seed):
    rng = np.random.default_rng([seed, 4])
    scale=2 if cam.w>=960 else 1
    w,h = cam.w//scale,cam.h//scale
    # Compute the static geometry at sensor resolution. Ray lengths to
    # the side/back walls also give a mask for the moving reflections.
    u,v = np.meshgrid(np.arange(w,dtype='f'),np.arange(h,dtype='f'))
    dx,dy,dz = (np.float32(q) for q in cam.unproject(u*scale,v*scale))
    ox,oy,oz = cam.o
    def intersect(d, x, upper):
        return np.where(d>0,upper-x,-x)/np.where(np.abs(d)<1e-6,1e-6,d)
    tx,ty,tz = intersect(dx,ox,10.),intersect(dy,oy,20.),intersect(dz,oz,8.)
    t = np.minimum(np.minimum(tx,ty),tz)
    x,y,z = ox+t*dx,oy+t*dy,oz+t*dz
    floor=(t==tz)&(dz<0)
    side=t==tx
    # Staggered roof trusses, lamps and diffusers beyond the transparent fence.
    s=np.where(side,y,x)
    light=rng.uniform(.65,1.3)
    amb=rng.uniform(37,94)
    roof=np.float32(48+14*np.cos(s*1.6)+8*np.cos(5*z))
    roof[stripes(s,2.5,.075)|stripes(z,1.35,.055)]=24
    roof[(z>4)&stripes(z,1.35,.035)]=96
    ceiling=(t==tz)&(dz>0)
    roof[ceiling]=np.where((stripes(x,1.25,.04)|stripes(y,2.5,.075))[ceiling],22,74)
    lamps=((stripes(s-1.25,2.5,.68)&(np.abs(z-5.7)<.12))|
           (ceiling&stripes(x,5.,.65)&stripes(y,3.8,.22)))
    roof[lamps]=255
    roof+=cv2.GaussianBlur(np.float32(lamps)*135,(0,0),max(2,w/140))
    walls=~(floor|ceiling)
    # Centre court openings and side fence, glazed back and rear corners.
    glass=walls&(z<3)&(~side|((y<4)|(y>16)))
    fence=walls&(z<4)&~glass
    img=roof.copy()
    img[glass]=(56+24*np.sin(s*.9)+12*np.cos(z*4))[glass]
    img[fence]=(62+8*np.sin(3*s)+13*np.cos(z*2))[fence]
    img[(glass|fence)&(z<.45)]=32
    img[glass&stripes(s,2.,.018)]=114
    img[glass&stripes(z-.17,2.6,.02)&stripes(s-.08,1.84,.025)]=195
    img[fence&(stripes(z,.052,.003)|stripes(s,.052,.003))]=30
    img[walls&((np.abs(z-4.)<.04)|((z<4.)&stripes(s,2.,.055)))]=16
    img[walls&((np.abs(z-3.)<.023)|(z<.055))]=24
    # Diffuse highlights in back glass and separate playing surface.
    glow=32*np.exp(-((z-2.42)/.24)**2)*np.cos(2.4*s)**10
    img[glass]+=glow[glass]
    turf=amb+6*np.cos(1.9*x)+5*np.sin(y*.95)+4*stripes(x,1.8,.46)
    img[floor]=turf[floor]
    img[floor&(((x<.02)|(x>9.98))|((y<.02)|(y>19.98)))]=160
    # The reflected foreground is composited only inside glazing.
    reflection=np.uint8(glass)*255
    irng=np.random.default_rng([seed,cam.i,10])
    img*=light
    img+=irng.standard_normal(img.shape,dtype=np.float32)*np.where(floor,5.,1.7)
    image=cv2.resize(np.uint8(np.clip(img,0,255)),(cam.w,cam.h))
    # Subpixel far lines should remain continuous even near the horizon.
    ys=10+cam.side*np.linspace(.12,7.15,150)
    for path in (np.column_stack((np.linspace(0,10,150),ys*0+10+cam.side*6.95,ys*0)),
                 np.column_stack((ys*0+5,ys,ys*0))):
        uv,d=cam.project(path)
        for i in range(len(d)-1):
            if min(d[i:i+2])>.25:
                cv2.line(image,tuple(np.rint(uv[i]*16).astype(int)),tuple(np.rint(uv[i+1]*16).astype(int)),
                         212,max(1,round(.05*cam.fx/d[i])),cv2.LINE_AA,4)
    return image,cv2.resize(reflection,(cam.w,cam.h))


def shade_floor(image, cam, xyz, r, value):
    uv,z=cam.project(np.array([[xyz[0],xyz[1],0.]]))
    if z[0]<.25:
        return
    x,y=map(int,uv[0])
    size=max(1,int(cam.fx*r/z[0]))
    cv2.ellipse(image,(x,y),(size,max(1,int(size*min(.65,.76/z[0])))),0,0,360,value,-1,cv2.LINE_AA)
