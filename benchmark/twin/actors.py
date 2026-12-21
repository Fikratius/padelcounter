"""Procedural padel players for the one-sided rig, metre-scale court XYZ.

Render camera-independent articulated poses using projected tapered capsules
and panels. Depth is piecewise constant within each short part. The racket
is a thin, perforated 3D paddle. No player or contact labels are drawn.
"""
from math import sin, cos, pi, hypot, exp, sqrt
from random import Random

import cv2
import numpy as np


def elbows(a, b, hand):
    """Two equal arm segments bent out and down about the wrist axis."""
    v = b - a
    d = max(.001, float(np.linalg.norm(v)))
    v /= d
    wrist = a + v * min(d, .655)
    bend = np.array([.56 * hand, -.30, -1.])
    bend -= (bend @ v) * v
    elbow = (a + wrist) * .5 + bend * (sqrt(max(.001, .33**2-(min(d,.655)*.5)**2)) /
                                        max(.001, np.linalg.norm(bend)))
    return elbow, wrist


_RING = np.array([(cos(a), sin(a)) for a in np.arange(20)*pi/10])
_HOLES = np.array([(i/4, j/4) for i in range(-3,4) for j in range(-3,4)
                   if i*i+j*j <= 10])
_PADDLE_HALF_DEPTH = .019
_BALL_RADIUS = .0325


class Actors:
    def __init__(self, seed):
        rng = Random(int(seed))
        self._posed = [None] * 4
        self.styles = []
        for i in range(4):
            self.styles.append((rng.uniform(.93, 1.10), rng.randint(87, 206),
                                rng.randint(24, 211), rng.randint(25, 100),
                                rng.uniform(0, 2*pi), rng.random()<.38,
                                -1 if rng.random()<.85 else 1, rng.randint(35, 177)))

    def _pose(self, i, xy, vel, t, swing, side, ball):
        scale, skin, shirt, shorts, phase, cap, hand, blade = self.styles[i]
        x, y = xy
        speed = min(1., hypot(*vel) / 3.8)
        phase += 12.2*t
        stride = sin(phase)*speed
        swing_dt = t - swing[0] if swing is not None else 0
        reach = exp(-(.5*swing_dt/.090)**2) if swing is not None else 0
        aim = (float(ball[0]) if ball is not None else 5.)
        yaw = max(-.61, min(.61, .068*(aim-x) + .027*vel[0]))
        yaw += hand*.40*reach*sin(8*swing_dt)
        c, s = cos(yaw), sin(yaw)
        axes = np.array([[side*c,s,0.], [s,-side*c,0.], [0.,0.,1.]])*scale
        origin = np.array([x,y,0.])
        points, commands, shadows = [], [], []

        def poly(v, tone, bias=0):
            k = len(points)
            points.extend(v)
            commands.append((k,len(points),tone,bias,0.,0.))

        def limb(a, b, r, r2, tone):
            k = len(points)
            points.extend((a,b))
            commands.append((k,k+2,tone,.5*(r+r2),r,r2))

        def shadow(cc, w, h):
            k = len(points)
            points.extend((cc[0]+u*w, cc[1]+v*h, .001) for u,v in _RING[::2])
            shadows.append((k,len(points)))

        hip = .91 - .054*speed - .023*cos(2*phase)*speed
        if swing is not None:
            contact = (np.asarray(swing[1])-origin) @ axes.T/(scale*scale)
            hip -= reach*max(0.,min(.19,(.78-contact[2])*.35))
        lean = .132+.056*speed
        shift = lift = 0.
        if swing is not None:
            # At impact the front face is tangent to the ball. Work in the
            # player's local frame, where +y points towards the other team.
            contact[1] -= _BALL_RADIUS/scale + _PADDLE_HALF_DEPTH
            overhead = contact[2] > 1.86
            span = .32 if overhead else .57
            dx = contact[0] - hand*.208
            shift = (dx - max(-span,min(span,dx))) * reach
            lean += max(0.,contact[1]-lean-.26)*reach
            # With a forward-facing paddle, the arm alone covers the y gap.
            # Use the remaining reach in the xz plane to solve the required
            # shoulder height. Bend the knees or jump, never stretch the arm.
            dy = contact[1]-lean
            radius = .265 + sqrt(max(0.,.65**2-dy*dy))
            dz = sqrt(max(0.,radius**2-(dx-shift)**2))
            excess = contact[2]-(hip+.485)
            if overhead:
                # Centre a ballistic jump on contact. Shoe shadows stay put.
                lift = max(0.,excess-dz-4.905*swing_dt**2/scale)
                contact[2] -= lift
            else:
                hip -= min(.35,max(0.,-excess-dz))*reach
        neck = hip+.567
        shadow((-.07, -.15),.53,.29)
        for h in (-1,1):
            # Feet, shin, knee and thigh share joints. Flex both knees on a low shot.
            travel = .24*h*stride
            lateral = min(1.,max(-1.,vel[0]/3.8))*side
            forward = min(1.,max(-1.,vel[1]/3.8))*(-side)
            ax = h*(.258+.054*speed)+travel*lateral
            ay = .077*h+travel*forward
            az = .082+.142*speed*max(0.,cos(phase)*h)
            a = (ax,ay,az)
            knee = (.5*(ax+h*.138),.5*ay+.14+(.90-hip)*.68,.54*hip+.38*az)
            base = (h*.102+.32*shift,0.,hip)
            cuff = tuple(.52*u+.48*v for u,v in zip(base,knee))
            sock = tuple(.63*u+.37*v for u,v in zip(a,knee))
            shadow((ax,ay+.04),.12,.18)
            limb(a,knee,.038,.057,skin-6)
            limb(a,sock,.042,.049,211)
            limb(knee,cuff,.065,.09,skin)
            limb(cuff,base,.108,.102,shorts)
            heel = (ax,ay-.042,az-.038)
            toe = (ax+h*.054,ay+.135,az-.047)
            limb(heel,toe,.057,.057,199)
            limb(a,toe,.049,.043,139)
            limb((toe[0],toe[1],toe[2]-.017),toe,.03,.025,223)
        # Shirt and shorts, tapered around the pelvis and shoulders.
        torso_start=len(points)
        def panel(l1,r1,l2,r2,z,b,tone,f=.10):
            poly([(l1,f+lean*z,hip+z),(r1,f+lean*z,hip+z),(r2,f+lean*(b+z),hip+z+b),
                  (l2,f+lean*(b+z),hip+z+b)],tone)
        panel(-.202,.202,-.176,.176,-.165,.221,shorts,.068)
        panel(-.185,.185,-.218,.218,.019,.488,shirt)
        panel(-.185,-.138,-.218,-.148,.019,.488,int(shirt*.74),.108)
        panel(.158,.185,.165,.218,.019,.488,min(shirt+13,232),.108)
        panel(-.193,.193,-.195,.195,.32,.022,238 if shirt<120 else 48,.121)
        limb((0.,lean-.04,.509+hip),(0.,lean+.012,neck+.05),.062,.056,skin-22)
        limb((-.108,lean,.49+hip),(.108,lean,.49+hip),.05,.05,shirt)
        # Head, brows, nose, jaw, hair and optional cap.
        z, f = neck+.134, lean+.063
        limb((0.,f,z-.033),(0.,f-.01,z+.018),.087,.10,skin)
        limb((0.,f+.018,z-.076),(0.,f+.035,z-.033),.057,.072,skin+4)
        limb((-.046,f-.028,z+.059),(.046,f-.028,z+.059),.07,.07,40 if not cap else 205)
        if cap:
            poly([(-.105,f,z+.05),(.105,f,z+.05),(.11,f+.132,z+.04),
                  (0.,f+.183,z+.038),(-.11,f+.132,z+.04)],186,.05)
        for h in (-1,1):
            limb((h*.023,f+.099,z+.008),(h*.047,f+.095,z+.013),.009,.008,42)
        limb((0.,f+.100,z-.009),(0.,f+.109,z-.033),.009,.012,skin-21)
        limb((-.022,f+.099,z-.056),(.022,f+.099,z-.056),.005,.005,skin-49)
        if shift:
            for idx in range(torso_start,len(points)):
                a,b,h=points[idx]
                points[idx]=(a+shift*min(1.,.32+1.4*(h-hip)),b,h)

        for h in (-1,1):
            shoulder = np.array([shift+h*.208,lean,neck-.082])
            wrist = np.array([.14*h,.49+.07*h*stride,hip+.151-h*.05*stride])
            if h == hand:
                shaft = np.array([.18*h,.38,.91])
                if swing is not None:
                    # Accelerate to the impact, then rotate through the follow-through.
                    reach_vec = contact-shoulder
                    reach_vec[1] = 0.
                    length = np.linalg.norm(reach_vec)
                    toward = reach_vec/length if length>.001 else np.array([0.,0.,1.])
                    path = np.array([-hand*.52*sin(9*swing_dt),-.45*(1-cos(10*swing_dt)),
                                     .29*sin(9*swing_dt)])
                    shaft = shaft*(1-reach)+(toward+path)*reach
                    shaft /= max(.001,np.linalg.norm(shaft))
                    wrist = (1-reach)*wrist+reach*(contact+path-shaft*.265)
            else:
                wrist += np.array([h*.25,-.11,.16])*reach
            elbow, wrist = elbows(shoulder,wrist,h)
            seam = shoulder*.47+elbow*.53
            limb(shoulder,seam,.082,.070,shirt)
            limb(seam,elbow,.054,.042,skin-9)
            limb(elbow,wrist,.048,.033,skin)
            limb(.85*wrist+.15*elbow,wrist,.038,.037,208)
            if h == hand:
                centre = wrist+shaft*.265
                edge = np.array([shaft[2],0.,-shaft[0]])
                edge /= max(.001,np.linalg.norm(edge))
                limb(wrist-shaft*.076,centre,.021,.029,40)
                k = len(points)
                basis = np.stack((.128*edge,.151*shaft))
                points.extend(centre + _RING@basis)
                points.extend(centre + _HOLES@basis)
                commands.append((k,k+len(_RING),blade,_PADDLE_HALF_DEPTH,-1.,0.))
            limb(wrist,wrist+np.array([0.,.044,.009]),.044,.043,skin)

        world = np.asarray(points)@axes+origin
        if lift:
            world[:,2] += lift*scale
            for k,j in shadows:
                world[k:j,2] = .001
        return world, commands, shadows, scale

    def draw(self,img,project,feet,velocities,t,swings,half,ball,depth):
        """Mutate img and optional depth. Times in seconds, velocities in m/s."""
        queue = []
        height,width = img.shape
        for i,xy in enumerate(feet):
            if (xy[1]-10)*half<=0:
                continue
            swing = swings.get(i) if swings is not None else None
            key = (t, half, *xy, *velocities[i], ball[0] if ball is not None else None,
                   None if swing is None else (swing[0],*swing[1]))
            cached = self._posed[i]
            if cached is None or cached[0] != key:
                cached = key, self._pose(i,xy,velocities[i],t,swing,half,ball)
                self._posed[i] = cached
            points, cmds, shadows, scale = cached[1]
            uv,z = project(points)
            if np.max(z)<=.05:
                continue
            uv = np.asarray(uv)
            if not np.all(np.isfinite(uv[z>.05])):
                continue
            screen = np.clip(np.rint(np.where((z>.05)[:,None],uv,0)),-8192,8192).astype(np.int32)
            if (screen[:,0].max()< -60 or screen[:,0].min()>width+60 or
                    screen[:,1].max()< -60 or screen[:,1].min()>height+60):
                continue
            if depth is not None:
                for k,j in shadows:
                    if np.all(z[k:j]>.05):
                        self._shade(img,screen[k:j])
            z = z.tolist()
            pixels = screen.tolist()
            for k,j,tone,bias,r,r2 in cmds:
                if z[k]<=.05 or z[j-1]<=.05:
                    continue
                d = .5*(z[k]+z[j-1])-bias*scale
                queue.append((d,screen,pixels,z,scale,k,j,tone,r,r2))
        for d,uv,pixels,z,scale,k,j,tone,r,r2 in sorted(queue,key=lambda p:-p[0]):
            if r>0:
                a,b = pixels[k],pixels[k+1]
                unit = scale*width*.333
                ra = min(512,max(.55,unit*r/z[k]))
                rb = min(512,max(.55,unit*r2/z[k+1]))
                self._limb(img,depth,a,b,ra,rb,int(tone),float(max(d,.02)))
            elif r<0:
                self._paddle(img,depth,uv[k:j],uv[j:j+len(_HOLES)],tone,float(d),width*scale*.333/max(.05,d))
            else:
                cv2.fillConvexPoly(img,uv[k:j],int(tone),cv2.LINE_AA)
                if depth is not None:
                    cv2.fillConvexPoly(depth,uv[k:j],float(max(.02,d)))

    @staticmethod
    def _shade(img,polygon):
        x,y,w,h = cv2.boundingRect(polygon)
        l,t=max(0,x),max(0,y)
        tile = img[t:y+h,l:x+w] if x+w>0 and y+h>0 else None
        if tile is None or not tile.size:
            return
        mask = np.full(tile.shape,255,np.uint8)
        cv2.fillConvexPoly(mask,polygon-np.array([l,t],np.int32),187,cv2.LINE_AA)
        cv2.multiply(tile,mask,dst=tile,scale=1/255.)

    @staticmethod
    def _limb(img,depth,a,b,r,s,tone,d):
        ax,ay = a
        bx,by = b
        # A round-capped line is sufficient for narrow segments. Avoid
        # constructing a polygon for sub-pixel changes in radius.
        if abs(r-s)<1.9 or max(r,s)<8:
            width = max(1,round(r+s)-1)
            cv2.line(img,a,b,tone,width,cv2.LINE_AA)
            if depth is not None:
                cv2.line(depth,a,b,d,width,cv2.LINE_8)
            if width>=8:
                shift = width//4
                cv2.line(img,(ax-shift,ay),(bx-shift,by),int(tone*.80),
                         max(1,width//5),cv2.LINE_AA)
            return
        dx,dy = bx-ax,by-ay
        length = max(1.,hypot(dx,dy))
        nx,ny = -dy/length,dx/length
        p = np.array([[ax+nx*r,ay+ny*r],[bx+nx*s,by+ny*s],
                      [bx-nx*s,by-ny*s],[ax-nx*r,ay-ny*r]],np.int32)
        ra,rb = int(r+.5),int(s+.5)
        for dst,color,mode in ((img,tone,cv2.LINE_AA),(depth,d,cv2.LINE_8)):
            if dst is None:
                continue
            cv2.fillConvexPoly(dst,p,color,mode)
            cv2.circle(dst,(ax,ay),ra,color,-1,mode)
            cv2.circle(dst,(bx,by),rb,color,-1,mode)
        if r>3:
            cv2.line(img,(ax-int(.48*r),ay),(bx-int(.48*s),by),int(tone*.77),
                     max(1,int(.5*r)),cv2.LINE_AA)
            cv2.line(img,(ax+int(.38*r),ay),(bx+int(.38*s),by),min(238,tone+12),
                     max(1,int(.36*r)),cv2.LINE_AA)

    @staticmethod
    def _paddle(img,depth,hull,holes,tone,d,ppm):
        x,y,w,h = cv2.boundingRect(hull)
        left,top = max(x-2,0),max(y-2,0)
        right,bottom = min(x+w+2,img.shape[1]),min(y+h+2,img.shape[0])
        if left>=right or top>=bottom:
            return
        crop = img[top:bottom,left:right]
        mask = np.zeros(crop.shape,np.uint8)
        offset = np.array([left,top],np.int32)
        cv2.fillConvexPoly(mask,hull-offset,255)
        if ppm>.5/.007:
            for a,b in holes-offset:
                cv2.circle(mask,(int(a),int(b)),max(1,round(ppm*.007)),0,-1)
        cv2.polylines(mask,[hull-offset],True,255,1)
        used = mask!=0
        crop[used] = tone
        cv2.polylines(crop,[hull-offset],True,24,1,cv2.LINE_AA)
        if depth is not None:
            depth[top:bottom,left:right][used] = d
