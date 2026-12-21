"""Seeded padel scenes in metres. Only the renderer and label writer see truth.

An inverse ballistic solve plans a player's shot. Between impulses a ball of
finite radius follows gravity plus linear drag. Rebounds are integrated from
the arriving velocity, including wall contacts between two floor bounces.
Coefficients and planned strokes are simulation priors, not hardware data.
"""
import math
import numpy as np

KINDS = ("double_bounce", "net", "glass", "lob", "side_wall", "blocked",
         "serve_fault", "let", "volley", "smash")
R = .0325
G = 9.81


def _q(t, k):
    return -math.expm1(-k * t) / k


def _advance(p, v, t, k):
    q = _q(t, k)
    return ((p[0] + v[0] * q, p[1] + v[1] * q, p[2] + v[2] * q - G * (t - q) / k),
            (v[0] * (1-k*q), v[1] * (1-k*q), v[2] * (1-k*q) - G*q))


def _floor_time(p, v, k):
    # Positive descending root, including the case of starting on the floor.
    t = (v[2] + math.sqrt(v[2]**2 + 2*G*max(0., p[2]-R))) / G
    for _ in range(5):
        h, w = _advance(p, v, t, k)
        if abs(h[2]-R) < 1e-10:
            break
        t -= (h[2]-R)/w[2]
    return t


def _to_plane(x, vx, goal, k):
    if abs(vx) < 1e-10:
        return math.inf
    a = k*(goal-x)/vx
    return -math.log1p(-a)/k if 0 < a < 1 else math.inf


class _Play:
    def __init__(self, rng, fps):
        self.u = rng.uniform
        self.fps = fps
        self.drag = self.u(.14, .31)
        self.rebound = self.u(.65, .76)
        self.grip = self.u(.80, .93)
        self.glass = self.u(.61, .81)
        self.events = []
        self.segments = []
        self.time = 0.

    def event(self, kind, player=None):
        self.events.append(dict(kind=kind, t=self.time, frame=round(self.time*self.fps),
                                side=-1 if self.p[1] < 10 else 1, xyz=self.p, player=player))

    def advance(self, t):
        if t < 0:
            raise ValueError("negative flight time")
        if t == 0:
            return
        self.segments.append((self.time, self.p, self.v))
        self.p, self.v = _advance(self.p, self.v, t, self.drag)
        self.time += t

    def aim(self, target, dt):
        q = _q(dt, self.drag)
        self.v = ((target[0]-self.p[0])/q, (target[1]-self.p[1])/q,
                  (target[2]-self.p[2]+G*(dt-q)/self.drag)/q)
        if (self.p[1]-10)*(target[1]-10) < 0:
            c = _to_plane(self.p[1], self.v[1], 10., self.drag)
            self.advance(c)
            if self.p[2] < .88 + .04 * ((self.p[0]-5)/5)**2 + R:
                raise ValueError("planned shot would hit net")
            self.event("crossing")
            self.events[-1]["side"] = -1 if target[1] < 10 else 1
            dt -= c
        self.advance(dt)
        self.p = target  # remove floating-point roundoff at the impact

    def reflect(self, axis):
        x, y, z = self.p
        if axis == 2:
            kind, normal, tangent = "floor", self.rebound, self.grip
        elif axis == 1 and abs(y-10) < .1:
            kind, normal, tangent = "net", self.u(.07, .19), self.u(.32, .62)
        elif (axis == 0 and min(y,20-y)>4) or z>3:
            kind, normal, tangent = "fence", self.u(.27, .54), .74
        else:
            kind = "back_glass" if axis == 1 else "side_glass"
            normal, tangent = self.glass, self.u(.84, .96)
        self.event(kind)
        self.v = tuple(v * (-normal if j == axis else tangent) for j, v in enumerate(self.v))

    def fly_until(self, deadline, stop_at_floor=False):
        for _ in range(24):
            left = deadline - self.time
            if left < 1e-9:
                return
            floor = _floor_time(self.p, self.v, self.drag)
            if floor < .038:  # dead ball settles rather than chattering
                self.p = (*self.p[:2], R)
                self.v = (0., 0., 0.)
                self.segments.append((self.time, self.p, None))
                self.time = deadline
                return
            times = [_to_plane(self.p[i], self.v[i], L-R if self.v[i]>0 else R, self.drag)
                     for i,L in enumerate((10,20))] + [floor]
            axis = int(np.argmin(times))
            # A smash that returns over the net after glass requires a
            # different play grammar. Exclude it from double-bounce labels.
            if _to_plane(self.p[1], self.v[1], 10., self.drag) < min(left,times[axis]):
                raise ValueError("unplanned net crossing after rebound")
            if left < times[axis]:
                self.advance(left)
                return
            self.advance(times[axis])
            self.reflect(axis)
            if axis == 2 and stop_at_floor:
                return
        raise RuntimeError("excessive contact count")

    def serve(self, kind):
        self.p = (self.u(2.4, 4.15), self.u(1.7, 2.55), self.u(1.1, 1.35))
        self.v = (self.u(-.18, .18), self.u(0, .35), self.u(-1.5, -.5))
        self.advance(_floor_time(self.p, self.v, self.drag))
        self.reflect(2)
        self.events[-1]["kind"] = "serve_bounce"
        self.advance(self.u(.21, .32))
        self.event("serve", 0)
        if kind == "serve_fault":
            self.aim((self.u(4., 6.), 10-R, self.u(.18, .77)), self.u(.43, .61))
            self.reflect(1)
            return
        if kind == "let":
            x = self.u(4.8, 5.7)
            self.aim((x, 10., .88+.04*((x-5)/5)**2+self.u(.002,.021)), self.u(.55,.70))
            self.event("tape")
            # Tape clips the underside of the ball. Retain forward motion.
            self.v = (self.u(2., 4.), self.u(6., 9.), self.u(.25, 1.0))
            self.fly_until(self.time+1., True)
            return
        self.aim((self.u(6.0, 7.65), self.u(14.55, 16.35), R), self.u(.92,1.10))
        self.reflect(2)
        self.advance(self.u(.16, .235))
        self.event("hit", 3)

    def finish(self, kind):
        """Return point winner and the index of the decisive event."""
        u = self.u
        if kind in ("serve_fault","let"):
            winner = None
        elif kind == "net":
            self.aim((u(2.,8.),10+R,u(.15,.80)),u(.42,.64))
            self.reflect(1)
            self.fly_until(self.time+1., True)
            winner = -1
        elif kind in ("glass","side_wall"):
            goal = ((u(1.5,8.5),R,u(.42,2.1)) if kind=="glass"
                    else (R if u(0,1)<.5 else 10-R,u(1.1,3.85),u(.55,1.95)))
            self.aim(goal,u(1.03,1.36))
            self.reflect(1 if kind=="glass" else 0)
            winner = -1
        else:
            if kind in ("volley","smash"):
                high = kind=="smash"
                self.aim((u(6.,8.2),u(5.5,7.3),u(2.1,2.58) if high else u(1.1,1.7)),
                         u(1.04,1.34) if high else u(.73,1.01))
                self.event("hit",1)
                self.aim((u(2.,7.5),u(15.6,17.55),R),u(.48,.62) if high else u(.73,.88))
                winner = -1
            else:
                if kind=="lob":
                    self.aim((u(2.,7.9),u(1.35,2.97),R),u(1.72,1.98))
                elif kind=="blocked":
                    self.aim((u(7.25,8.62),u(3.35,4.62),R),u(1.1,1.28))
                else:
                    self.aim((u(2.5,7.65),u(3.48,6.4),R),u(.95,1.19))
                winner = 1
            self.reflect(2)
            self.fly_until(self.time+1.85,True)
            if self.events[-1]["kind"] != "floor":
                raise ValueError("missing terminal bounce")
        terminal = len(self.events)-1
        self.fly_until(max(2.52, self.time+u(.24,.45)))
        return winner, terminal

    def sample(self):
        ticks = np.arange(1+int(self.time*self.fps))/self.fps
        xyz = np.empty((len(ticks),3))
        for j,(at,p,v) in enumerate(self.segments):
            until = self.segments[j+1][0] if j+1<len(self.segments) else self.time+1
            index = slice(math.ceil(at*self.fps), math.ceil(until*self.fps))
            if v is None:
                xyz[index] = p
                continue
            s = ticks[index]-at
            q = -np.expm1(-self.drag*s)/self.drag
            xyz[index] = p + q[:,None]*v
            xyz[index,2] -= G*(s-q)/self.drag
        return ticks, xyz

    def players(self,ticks,kind):
        u=self.u
        shots=[e for e in self.events if e["kind"] in ("serve","hit")]
        def stance(e):
            x,y,z=e["xyz"]
            reach=u(.39,.75) if z<2 else u(.15,.39)
            return [x+(-1 if x>5 else 1)*reach,
                    min(19.65,max(.35,y+e["side"]*u(.2,.52)))]
        server = stance(shots[0])
        receiver = stance(shots[1]) if len(shots)>1 else [u(6.7,8.3),u(17.5,18.55)]
        partner = stance(shots[2]) if len(shots)>2 else [u(6.35,8.25),u(5.9,7.35)]
        initial = np.array([server,partner,[u(1.79,3.9),u(17.,18.7)],receiver])
        initial[3,1]=min(19.2,max(17.45,initial[3,1]+u(-.35,.35)))
        initial[3,0]+=u(-.55,.55)
        initial[1]+=np.array([u(-.77,.77),u(-.47,.47)])
        ready=initial.copy()
        ready[1]=partner
        ready[3]=receiver
        if kind=="blocked":
            landing=next(e["xyz"] for e in self.events if e["kind"]=="floor" and e["side"]<0)
            ready[1]=[5+.60*(landing[0]-5),10+.60*(landing[1]-10)]
        if len(shots)>1:
            ready[0,1]+=u(1.2,2.85)
            ready[2,1]-=u(.3,1.15)
        def smooth(start,end):
            d=np.clip((ticks-start)/(end-start),0.,1.)
            return (d*d*(3-2*d))[:,None]
        players=np.zeros((len(ticks),4,2))
        for j in range(4):
            finish=shots[1]["t"] if j==3 and len(shots)>1 else min(ticks[-1],shots[0]["t"]+1.47)
            phase=smooth(shots[0]["t"],finish)
            drift=np.array([u(-.95,.95),(-1 if j<2 else 1)*u(-1.82,.4)])
            if kind=="blocked" and j==1:
                drift[:]=0.
            move_after=max(finish, next((e["t"] for e in shots if e["player"]==j),0.))
            tail=smooth(move_after, max(ticks[-1],move_after+1.2))
            players[:,j]=initial[j]+(ready[j]-initial[j])*phase+drift*tail
        return np.clip(players,[.35,.35],[9.65,19.65])


def make_episode(seed:int, kind:str, fps:int) -> dict:
    """Return world-space scene and private training labels at 50 or 100 Hz."""
    if kind not in KINDS or fps not in (50,100):
        raise ValueError("unknown scenario or unsupported frame rate")
    rng = np.random.default_rng(seed)
    for _ in range(30):
        play = _Play(rng,fps)
        try:
            play.serve(kind)
            winner, terminal = play.finish(kind)
        except ValueError:
            continue
        if play.time <= 6. and all(R-1e-7<=x<=10-R+1e-7 and R-1e-7<=y<=20-R+1e-7 and z>=R-1e-7
                                 for x,y,z in (p for _,p,_ in play.segments)):
            break
    else:
        raise RuntimeError("failed to sample a feasible episode")
    ticks,xyz = play.sample()
    feet = play.players(ticks,kind)
    mirror_x,mirror_y = rng.random(2)<.5
    if mirror_x:
        xyz[:,0]=10-xyz[:,0]
        feet[:,:,0]=10-feet[:,:,0]
    if mirror_y:
        xyz[:,1]=20-xyz[:,1]
        feet=feet[:,[2,3,0,1]]
        feet[:,:,1]=20-feet[:,:,1]
        winner = -winner if winner else None
    for e in play.events:
        x,y,z=e["xyz"]
        e["xyz"]=[10-x if mirror_x else x,20-y if mirror_y else y,z]
        if mirror_y:
            e["side"]*=-1
            if e["player"] is not None:
                e["player"]=(e["player"]+2)%4
        e["frame"]=min(e["frame"],len(ticks)-1)
    return dict(seed=int(seed),kind=kind,fps=fps,xyz=xyz.tolist(),feet=feet.tolist(),
                events=play.events,winner=winner,terminal=terminal,
                physics=dict(drag=play.drag,bounce=play.rebound,grip=play.grip,glass=play.glass),
                scoreEligible=False,synthetic=True)
