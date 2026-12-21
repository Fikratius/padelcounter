"""Camera geometry in court coordinates. Lens and sensor ranges are simulated priors."""
from dataclasses import dataclass, asdict
from math import cos, sin, tan, radians
import cv2
import numpy as np


@dataclass(frozen=True)
class Rig:
    mount: int = 1
    width: int = 1280
    height: int = 800
    baseline: float = .12
    gap: float = .015
    depth: float = .060
    z: float = .76
    yaw: float = 25.
    hfov: float = 110.
    vfov: float = 90.
    pitch: float = .047
    wire: float = .0032
    phase_x: float = 0.
    phase_z: float = 0.
    pupil: float = .0015

    def __post_init__(self):
        if self.mount not in (-1, 1) or self.width * 5 != self.height * 8 or self.width % 16:
            raise ValueError('one-sided 16:10 mount required')
        if not (0 < self.gap < .1 and 0 < self.depth < .15 and .65 < self.z < .825
                and 0 < self.wire < self.pitch and 0 < self.pupil < .01):
            raise ValueError('invalid mechanical dimensions')

    def channels(self, seed=0, randomize=False):
        return [Camera(self, i, seed, randomize) for i in range(4)]


class Camera:
    def __init__(self, rig, index, seed, randomize):
        self.rig = rig
        self.i = index
        self.name = f'C{index+1}'
        self.mesh = index < 2
        k = -1 if index % 2 == 0 else 1
        self.side = s = -rig.mount if self.mesh else rig.mount
        self.id = f'{s}:{index%2}'
        self.w, self.h = rig.width, rig.height
        self.fx = self.w / (2*tan(radians(rig.hfov/2)))
        self.fy = self.h / (2*tan(radians(rig.vfov/2)))
        self.o = np.array([5+k*rig.baseline/2, 10+rig.mount*(rig.gap+(0 if self.mesh else rig.depth)), rig.z])
        rng = np.random.default_rng([seed, index, 31])
        self.yaw_bias = rng.uniform(-.16, .16) if randomize else 0.
        self.tilt = rng.uniform(-.25, .25) if randomize else 0.
        self.k1 = rng.uniform(-.022, .004) if randomize else 0.
        ang = radians(k*rig.yaw+self.yaw_bias)
        tilt = radians(self.tilt)
        self.f = np.array([sin(ang)*cos(tilt), s*cos(ang)*cos(tilt), sin(tilt)])
        self.r = np.array([s*cos(ang), -sin(ang), 0.])
        self.up = np.cross(self.r, self.f)
        self.basis = np.stack((self.r, self.up, self.f), axis=1)
        self.clock_skew = rng.uniform(-.0015, .0015) if randomize else 0.
        self.gain = rng.uniform(.86, 1.12) if randomize else 1.
        self.exposure = rng.uniform(.00035, .0028) if randomize else .0008
        self.aperture_angle = rng.uniform(1.47, 2.25) if randomize else 2.

    def spec(self):
        return dict(rig=asdict(self.rig), name=self.name, id=self.id, mesh=self.mesh, side=self.side,
                    o=self.o.tolist(), f=self.f.tolist(), r=self.r.tolist(), up=self.up.tolist(),
                    fx=self.fx, fy=self.fy, k1=self.k1, tilt=self.tilt, yaw_bias=self.yaw_bias,
                    clock_skew=self.clock_skew, gain=self.gain, exposure=self.exposure,
                    aperture_angle=self.aperture_angle)

    def project(self, xyz):
        v = (np.asarray(xyz)-self.o) @ self.basis
        d = v[..., 2]
        uv = v[..., :2]/np.maximum(.001, d[..., None])
        if self.k1:
            # Extend monotonically beyond the calibrated FOV. A raw negative
            # cubic folds far off-axis points back onto the sensor.
            uv *= 1+self.k1*np.minimum((uv*uv).sum(axis=-1, keepdims=True), 6.)
        return uv*(self.fx, -self.fy)+(self.w*.5, self.h*.5), d

    def unproject(self, u, v):
        """Unnormalised ray with unit forward depth."""
        x, y = (u-self.w*.5)/self.fx, (self.h*.5-v)/self.fy
        a, b = x, y
        if self.k1:
            for _ in range(8):
                k = 1+self.k1*np.minimum(a*a+b*b,6.)
                a, b = x/k, y/k
        return tuple(self.f[i]+self.r[i]*a+self.up[i]*b for i in range(3))

    def transmission(self, u, v, shift=0., with_tape=False):
        """Fractional pupil transmission through net and port. Tape is a finite strip."""
        x, y, z = self.unproject(u, v)
        cfg = self.rig
        # Flat housing port attenuates only oblique rays beyond its radius.
        radius = np.sqrt(((u-self.w*.5)/self.fx)**2+((v-self.h*.5)/self.fy)**2)
        port = np.clip((self.aperture_angle-radius)*12+.5, 0., 1.)
        if not self.mesh:
            return (port, port*0) if with_tape else port
        t = (10-self.o[1])/np.where(np.abs(y) < 1e-6, 1e-6, y)
        dx, height = self.o[0]-5+x*t, self.o[2]+z*t-shift
        def wire(distance):
            a = np.abs(distance-np.rint(distance/cfg.pitch)*cfg.pitch)
            # Approximate finite-aperture edge spread, not a sharp wire stencil.
            return np.clip(.5+(a-.5*cfg.wire)/(2*cfg.pupil), 0., 1.)
        mesh = wire(dx-cfg.phase_x)*wire(height-cfg.z-cfg.phase_z)
        tape = np.clip(.5+(np.abs(height-.8525)-.0275)/(2*cfg.pupil), 0., 1.)
        tr = np.where(height < .825, mesh, 1.)*tape
        on_net = (t>0)&(np.abs(dx)<5)&(height>=0)
        transmission = port*np.where(on_net, tr, 1.)
        return (transmission, port*(1-tape)*on_net) if with_tape else transmission

    def mask(self, shift=0., with_tape=False):
        # The lens is 15 mm from the net. Its defocused mask varies slowly.
        u,v = np.meshgrid(np.arange(self.w//4,dtype='f')*4+1.5,np.arange(self.h//4,dtype='f')*4+1.5)
        tr,tape = self.transmission(u,v,shift,True)
        def resize(a):
            return cv2.resize(np.uint8(a),(self.w,self.h),interpolation=cv2.INTER_LINEAR)
        return (resize(tr*255),resize(tape*221)) if with_tape else resize(tr*255)
